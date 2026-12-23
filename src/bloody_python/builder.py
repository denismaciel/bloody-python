"""Build Blood staticlib, compile CPython abi3/3.14t bridge, and package PEP 427 wheels."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .codegen import GeneratedSources, generate_all
from .inspect import ModuleSpec, inspect_blood_package


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    dist_name: str
    version: str
    description: str
    requires_python: str
    dependencies: tuple[str, ...]
    optional_dependencies: tuple[tuple[str, tuple[str, ...]], ...]
    blood_package: str
    blood_dir: Path
    blood_workspace: Path | None
    py_module: str  # e.g. "blood_demo" or "mypkg._native"
    python_source: Path | None  # e.g. root / "python" for mixed Python+Blood layout
    rt_prefix: str
    include_functions: list[str] | None
    gil_release: str = "auto"
    gil_release_functions: list[str] | None = None
    gil_keep_functions: list[str] | None = None

    @property
    def module_parts(self) -> list[str]:
        return self.py_module.split(".")

    @property
    def ext_stem(self) -> str:
        return self.module_parts[-1]

    @property
    def ext_rel_dir(self) -> Path:
        parts = self.module_parts[:-1]
        return Path(*parts) if parts else Path()


@dataclass(frozen=True)
class BuildArtifact:
    spec: ModuleSpec
    extension_path: Path
    pyi_path: Path
    python_tag: str
    abi_tag: str
    platform_tag: str
    free_threaded: bool


def _find_blood_workspace(blood_dir: Path, stop_at: Path) -> Path | None:
    cur = blood_dir.resolve()
    stop = stop_at.resolve()
    while True:
        if (cur / "workspace.blood").is_file():
            return cur
        if cur == stop or cur.parent == cur:
            return None
        cur = cur.parent


def load_project_config(project_root: Path) -> ProjectConfig:
    root = project_root.resolve()
    pyproject_path = root / "pyproject.toml"
    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)

    proj = data.get("project", {})
    blood_cfg = data.get("tool", {}).get("blood", {})

    dist_name = proj["name"]
    version = proj.get("version", "0.1.0")
    description = proj.get("description", "")
    requires_python = proj.get("requires-python", ">=3.11")
    dependencies = tuple(proj.get("dependencies", ()))
    opt_deps_raw = proj.get("optional-dependencies", {})
    optional_dependencies = tuple(
        (str(extra), tuple(deps)) for extra, deps in sorted(opt_deps_raw.items())
    )

    blood_dir = (root / blood_cfg.get("path", ".")).resolve()
    blood_package = blood_cfg.get("package") or _read_blood_package_name(blood_dir)
    if "workspace" in blood_cfg:
        blood_workspace: Path | None = (root / blood_cfg["workspace"]).resolve()
    else:
        blood_workspace = _find_blood_workspace(blood_dir, root)

    py_module = blood_cfg.get("module") or re.sub(r"[^a-zA-Z0-9_]", "_", dist_name)
    py_src_raw = blood_cfg.get("python-source")
    python_source = (root / py_src_raw).resolve() if py_src_raw else None
    rt_prefix = blood_cfg.get("rt-prefix") or re.sub(r"[^a-zA-Z0-9_]", "_", py_module)
    include_functions = blood_cfg.get("functions")
    gil_release = blood_cfg.get("gil-release", "auto")
    gil_release_functions = blood_cfg.get("gil-release-functions")
    gil_keep_functions = blood_cfg.get("gil-keep-functions")

    return ProjectConfig(
        root=root,
        dist_name=dist_name,
        version=version,
        description=description,
        requires_python=requires_python,
        dependencies=dependencies,
        optional_dependencies=optional_dependencies,
        blood_package=blood_package,
        blood_dir=blood_dir,
        blood_workspace=blood_workspace,
        py_module=py_module,
        python_source=python_source,
        rt_prefix=rt_prefix,
        include_functions=include_functions,
        gil_release=gil_release,
        gil_release_functions=gil_release_functions,
        gil_keep_functions=gil_keep_functions,
    )


def _read_blood_package_name(blood_dir: Path) -> str:
    manifest = blood_dir / "package.blood"
    text = manifest.read_text(encoding="utf-8")
    m = re.search(r'name\s*:\s*"([^"]+)"', text)
    if not m:
        raise ValueError(f"Could not find package name in {manifest}")
    return m.group(1)


def _is_free_threaded() -> bool:
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def _wheel_tags(free_threaded: bool) -> tuple[str, str, str, str]:
    plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    if free_threaded:
        maj, min_ = sys.version_info.major, sys.version_info.minor
        py_tag = f"cp{maj}{min_}"
        abi_tag = f"cp{maj}{min_}t"
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        return py_tag, abi_tag, plat, ext_suffix

    ext_suffix = ".pyd" if sys.platform == "win32" else ".abi3.so"
    return "cp311", "abi3", plat, ext_suffix


def _write_if_changed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def _sync_tree(src_dir: Path, dst_dir: Path, *, skip_subtrees: set[str] | None = None) -> None:
    """Copy directory tree into staging workspace, preserving unchanged file mtimes."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    ignore_names = {
        ".blood",
        ".bloody-python-build",
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    } | (skip_subtrees or set())

    expected: set[Path] = set()
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d not in ignore_names and not d.endswith(".egg-info")]
        rel_root = Path(root).relative_to(src_dir)
        for fname in files:
            if fname.endswith((".so", ".a", ".o", ".whl", ".pyc")):
                continue
            src_file = Path(root) / fname
            rel_file = rel_root / fname
            dst_file = dst_dir / rel_file
            expected.add(rel_file)
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if dst_file.exists() and src_file.read_bytes() == dst_file.read_bytes():
                continue
            shutil.copy2(src_file, dst_file)

    for root, dirs, files in os.walk(dst_dir):
        dirs[:] = [d for d in dirs if d not in (".blood", "bpy_abi")]
        rel_root = Path(root).relative_to(dst_dir)
        for fname in files:
            rel_file = rel_root / fname
            if rel_file not in expected and rel_file.name != "workspace.blood":
                (dst_dir / rel_file).unlink()


def _augment_workspace_manifest(original_text: str, extra_member: str = "bpy_abi") -> str:
    """Insert `extra_member` into an existing `Workspace { members: [...] }` manifest."""
    m = re.search(r"members\s*:\s*\[([^\]]*)\]", original_text, flags=re.DOTALL)
    if not m:
        raise ValueError("Could not parse `members: [...]` in workspace.blood")
    inner = m.group(1).strip()
    if f'"{extra_member}"' in inner:
        return original_text
    sep = ", " if inner and not inner.endswith(",") else ""
    new_inner = f'{inner}{sep}"{extra_member}"'
    return original_text[: m.start(1)] + new_inner + original_text[m.end(1) :]


def _extract_grants_block(pkg_text: str) -> tuple[str, str | None]:
    """If standalone package.blood defines `grants: [...]`, hoist it for staged workspace.blood."""
    m = re.search(r"\bgrants\s*:\s*\[", pkg_text)
    if not m:
        return pkg_text, None
    depth = 0
    end = m.end() - 1
    for i in range(m.end() - 1, len(pkg_text)):
        if pkg_text[i] == "[":
            depth += 1
        elif pkg_text[i] == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    grants_clause = pkg_text[m.start() : end]
    stripped = pkg_text[: m.start()] + pkg_text[end:]
    return stripped, grants_clause


def _stage_blood_workspace(
    cfg: ProjectConfig,
    ws_dir: Path,
    generated: GeneratedSources,
) -> None:
    """Stage either a single Blood package or an entire Blood workspace + generated `bpy_abi`."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    abi_dir = ws_dir / "bpy_abi"

    if cfg.blood_workspace is not None:
        # Full Blood workspace mode: mirror members, package.lock, grants, and cached pkgs.
        _sync_tree(cfg.blood_workspace, ws_dir, skip_subtrees={"bpy_abi"})
        orig_ws = (cfg.blood_workspace / "workspace.blood").read_text(encoding="utf-8")
        _write_if_changed(ws_dir / "workspace.blood", _augment_workspace_manifest(orig_ws, "bpy_abi"))
        src_pkgs_cache = cfg.blood_workspace / ".blood" / "pkgs"
        if src_pkgs_cache.is_dir() and not (ws_dir / ".blood" / "pkgs").exists():
            shutil.copytree(src_pkgs_cache, ws_dir / ".blood" / "pkgs")
    else:
        staged_pkg_dir = ws_dir / cfg.blood_package
        _sync_tree(cfg.blood_dir, staged_pkg_dir)
        pkg_manifest = staged_pkg_dir / "package.blood"
        pkg_text = pkg_manifest.read_text(encoding="utf-8")
        stripped_pkg, grants_clause = _extract_grants_block(pkg_text)
        if grants_clause is not None:
            _write_if_changed(pkg_manifest, stripped_pkg)
            ws_manifest = (
                "Workspace {\n"
                f'    members: ["{cfg.blood_package}", "bpy_abi"]\n'
                f"    {grants_clause}\n"
                "}\n"
            )
        else:
            ws_manifest = f'Workspace {{ members: ["{cfg.blood_package}", "bpy_abi"] }}\n'
        _write_if_changed(ws_dir / "workspace.blood", ws_manifest)

        # Forward package.lock and cached .blood/pkgs if present.
        lock_file = cfg.blood_dir / "package.lock"
        if lock_file.is_file():
            shutil.copy2(lock_file, ws_dir / "package.lock")
        src_pkgs_cache = cfg.blood_dir / ".blood" / "pkgs"
        if src_pkgs_cache.is_dir() and not (ws_dir / ".blood" / "pkgs").exists():
            shutil.copytree(src_pkgs_cache, ws_dir / ".blood" / "pkgs")

    _write_if_changed(abi_dir / "package.blood", generated.abi_package_blood)
    _write_if_changed(abi_dir / "src" / "bpy_abi.blood", generated.abi_src_blood)


def _find_c_compiler() -> str:
    for env_key in ("BLOODY_PYTHON_CC", "CC"):
        val = os.environ.get(env_key)
        if val:
            return val
    for candidate in ("cc", "clang", "gcc"):
        found = shutil.which(candidate)
        if found:
            return found
    raise RuntimeError("No C compiler found (set CC or install cc/clang/gcc)")


def build_extension(
    project_root: Path,
    *,
    release: bool = True,
    out_dir: Path | None = None,
) -> BuildArtifact:
    """Inspect Blood package, generate shims, build Blood staticlib, and link CPython extension."""
    cfg = load_project_config(project_root)
    free_threaded = _is_free_threaded()
    py_tag, abi_tag, plat_tag, ext_suffix = _wheel_tags(free_threaded)

    spec = inspect_blood_package(
        package_dir=cfg.blood_dir,
        blood_package=cfg.blood_package,
        py_module=cfg.py_module,
        rt_prefix=cfg.rt_prefix,
        include_functions=cfg.include_functions,
        gil_release=cfg.gil_release,
        gil_release_functions=cfg.gil_release_functions,
        gil_keep_functions=cfg.gil_keep_functions,
    )
    if not spec.functions and not spec.classes and not spec.consts:
        raise RuntimeError(
            f"No exportable public Blood items found in {cfg.blood_dir} (package '{cfg.blood_package}')"
        )

    generated: GeneratedSources = generate_all(spec, free_threaded=free_threaded)

    profile = "release" if release else "dev"
    mode_tag = "ft" if free_threaded else "abi3"
    stage_dir = cfg.root / ".bloody-python-build" / f"{profile}-{mode_tag}"
    ws_dir = stage_dir / "ws"
    _stage_blood_workspace(cfg, ws_dir, generated)

    staticlib_path = stage_dir / f"lib{cfg.ext_stem}_blood.a"
    header_path = stage_dir / "blood_abi.h"

    blood_cmd = [
        "blood",
        "build",
        "bpy_abi",
        "--release" if release else "--dev",
        "--emit",
        "staticlib",
        "--emit-header",
        str(header_path),
        "--rt-prefix",
        cfg.rt_prefix,
        "-o",
        str(staticlib_path),
    ]
    proc = subprocess.run(blood_cmd, cwd=ws_dir, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blood build failed:\n$ {' '.join(blood_cmd)}\n{proc.stdout}\n{proc.stderr}"
        )

    bridge_c_path = stage_dir / "_bridge.c"
    version_script_path = stage_dir / "exports.map"
    _write_if_changed(bridge_c_path, generated.bridge_c)
    _write_if_changed(version_script_path, generated.version_script)

    target_dir = out_dir or (stage_dir / "out")
    target_dir.mkdir(parents=True, exist_ok=True)
    ext_path = target_dir / f"{cfg.ext_stem}{ext_suffix}"
    pyi_path = target_dir / f"{cfg.ext_stem}.pyi"
    pyi_path.write_text(generated.pyi_stub, encoding="utf-8")

    cc = _find_c_compiler()
    py_include = sysconfig.get_path("include")
    if not py_include:
        raise RuntimeError("Could not determine Python include directory via sysconfig")

    cc_cmd = [
        cc,
        "-shared",
        "-fPIC",
        "-O3" if release else "-O1",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-unused-function",
        "-Wno-cast-function-type",
        f"-I{py_include}",
        f"-I{stage_dir}",
        str(bridge_c_path),
        str(staticlib_path),
        "-o",
        str(ext_path),
    ]
    if sys.platform == "darwin":
        cc_cmd.extend(["-undefined", "dynamic_lookup", "-lm", "-lpthread"])
    else:
        cc_cmd.extend([f"-Wl,--version-script={version_script_path}", "-lm", "-lpthread", "-ldl"])

    cc_proc = subprocess.run(cc_cmd, cwd=stage_dir, capture_output=True, text=True, check=False)
    if cc_proc.returncode != 0:
        raise RuntimeError(
            f"C extension link failed:\n$ {' '.join(cc_cmd)}\n{cc_proc.stdout}\n{cc_proc.stderr}"
        )

    return BuildArtifact(
        spec=spec,
        extension_path=ext_path,
        pyi_path=pyi_path,
        python_tag=py_tag,
        abi_tag=abi_tag,
        platform_tag=plat_tag,
        free_threaded=free_threaded,
    )


def _norm_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _record_hash(data: bytes) -> tuple[str, int]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}", len(data)


def _dist_info_files(
    cfg: ProjectConfig,
    py_tag: str,
    abi_tag: str,
    plat_tag: str,
) -> dict[str, bytes]:
    dist_norm = _norm_dist_name(cfg.dist_name)
    dist_info = f"{dist_norm}-{cfg.version}.dist-info"

    meta_lines = [
        "Metadata-Version: 2.1",
        f"Name: {cfg.dist_name}",
        f"Version: {cfg.version}",
    ]
    if cfg.description:
        meta_lines.append(f"Summary: {cfg.description}")
    if cfg.requires_python:
        meta_lines.append(f"Requires-Python: {cfg.requires_python}")
    for dep in cfg.dependencies:
        meta_lines.append(f"Requires-Dist: {dep}")
    for extra, deps in cfg.optional_dependencies:
        meta_lines.append(f"Provides-Extra: {extra}")
        for dep in deps:
            if ";" in dep:
                req, marker = dep.split(";", 1)
                meta_lines.append(f'Requires-Dist: {req.strip()}; ({marker.strip()}) and extra == "{extra}"')
            else:
                meta_lines.append(f'Requires-Dist: {dep}; extra == "{extra}"')
    metadata = ("\n".join(meta_lines) + "\n").encode("utf-8")

    wheel_txt = (
        "Wheel-Version: 1.0\n"
        "Generator: bloody-python 0.3.0\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {py_tag}-{abi_tag}-{plat_tag}\n"
    ).encode("utf-8")

    return {
        f"{dist_info}/METADATA": metadata,
        f"{dist_info}/WHEEL": wheel_txt,
    }


def _collect_python_sources(python_source: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for root, dirs, fnames in os.walk(python_source):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fname in fnames:
            if fname.endswith((".pyc", ".so", ".pyd")):
                continue
            full = Path(root) / fname
            rel = full.relative_to(python_source).as_posix()
            files[rel] = full.read_bytes()
    return files


def _write_wheel(wheel_path: Path, files: dict[str, bytes], dist_info_dir: str) -> None:
    record_rows: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload in sorted(files.items()):
            zf.writestr(arcname, payload)
            h, size = _record_hash(payload)
            record_rows.append(f"{arcname},{h},{size}")
        record_arcname = f"{dist_info_dir}/RECORD"
        record_rows.append(f"{record_arcname},,")
        zf.writestr(record_arcname, ("\n".join(record_rows) + "\n").encode("utf-8"))


def build_wheel_file(
    project_root: Path,
    wheel_directory: Path,
    *,
    release: bool = True,
) -> str:
    cfg = load_project_config(project_root)
    art = build_extension(project_root, release=release)

    dist_norm = _norm_dist_name(cfg.dist_name)
    dist_info = f"{dist_norm}-{cfg.version}.dist-info"
    wheel_name = f"{dist_norm}-{cfg.version}-{art.python_tag}-{art.abi_tag}-{art.platform_tag}.whl"
    wheel_path = wheel_directory / wheel_name

    files: dict[str, bytes] = {}
    if cfg.python_source is not None:
        files.update(_collect_python_sources(cfg.python_source))

    rel_dir = cfg.ext_rel_dir
    ext_arc = (rel_dir / art.extension_path.name).as_posix()
    pyi_arc = (rel_dir / art.pyi_path.name).as_posix()
    files[ext_arc] = art.extension_path.read_bytes()
    files[pyi_arc] = art.pyi_path.read_bytes()
    if cfg.ext_rel_dir != Path():
        py_typed_arc = (rel_dir / "py.typed").as_posix()
        files.setdefault(py_typed_arc, b"")

    files.update(_dist_info_files(cfg, art.python_tag, art.abi_tag, art.platform_tag))
    _write_wheel(wheel_path, files, dist_info)
    return wheel_name


def build_editable_wheel_file(
    project_root: Path,
    wheel_directory: Path,
    *,
    release: bool = True,
) -> str:
    cfg = load_project_config(project_root)

    if cfg.python_source is not None:
        # Maturin-style editable install: place native .so + .pyi inside python/<pkg>/ and add .pth to python/.
        target_pkg_dir = cfg.python_source / cfg.ext_rel_dir
        art = build_extension(project_root, release=release, out_dir=target_pkg_dir)
        pth_target = cfg.python_source.resolve()
    else:
        editable_dir = cfg.root / ".bloody-python-build" / "editable"
        art = build_extension(project_root, release=release, out_dir=editable_dir)
        pth_target = editable_dir.resolve()

    dist_norm = _norm_dist_name(cfg.dist_name)
    dist_info = f"{dist_norm}-{cfg.version}.dist-info"
    wheel_name = f"{dist_norm}-{cfg.version}-{art.python_tag}-{art.abi_tag}-{art.platform_tag}.whl"
    wheel_path = wheel_directory / wheel_name

    pth_name = f"_{dist_norm}_bloody_python_editable.pth"
    files: dict[str, bytes] = {
        pth_name: (str(pth_target) + "\n").encode("utf-8"),
    }
    files.update(_dist_info_files(cfg, art.python_tag, art.abi_tag, art.platform_tag))
    _write_wheel(wheel_path, files, dist_info)
    return wheel_name


def build_sdist_file(project_root: Path, sdist_directory: Path) -> str:
    cfg = load_project_config(project_root)
    dist_norm = _norm_dist_name(cfg.dist_name)
    sdist_stem = f"{dist_norm}-{cfg.version}"
    sdist_name = f"{sdist_stem}.tar.gz"
    sdist_path = sdist_directory / sdist_name

    ignore_names = {
        ".blood",
        ".bloody-python-build",
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    }

    with tarfile.open(sdist_path, "w:gz") as tf:
        for root, dirs, files in os.walk(cfg.root):
            dirs[:] = [d for d in dirs if d not in ignore_names and not d.endswith(".egg-info")]
            for fname in files:
                if fname.endswith((".so", ".a", ".o", ".whl", ".pyc")):
                    continue
                full = Path(root) / fname
                rel = full.relative_to(cfg.root)
                tf.add(full, arcname=f"{sdist_stem}/{rel}")

    return sdist_name
