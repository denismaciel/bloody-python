"""CLI for bloody-python (Maturin-style build, develop, and stubgen commands)."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .builder import build_extension, build_wheel_file, load_project_config
from .codegen import generate_pyi_stub
from .inspect import inspect_blood_package


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bloody-python", description="Build Python extensions from Blood packages")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a PEP 427 wheel into dist/")
    p_build.add_argument("--path", type=Path, default=Path.cwd())
    p_build.add_argument("--out", type=Path, default=None)
    p_build.add_argument("--dev", action="store_true", help="Build with Blood --dev instead of --release")

    p_dev = sub.add_parser("develop", help="Build extension + .pyi stub directly into the project directory")
    p_dev.add_argument("--path", type=Path, default=Path.cwd())
    p_dev.add_argument("--dev", action="store_true", help="Build with Blood --dev instead of --release")

    p_stub = sub.add_parser("stubgen", help="Generate .pyi stub from Blood package")
    p_stub.add_argument("--path", type=Path, default=Path.cwd())
    p_stub.add_argument("-o", "--out", type=Path, default=None)

    p_verify = sub.add_parser(
        "verify", help="Run `blood check` and `blood test` (contracts + pkg/verify proofs)"
    )
    p_verify.add_argument("--path", type=Path, default=Path.cwd())
    p_verify.add_argument("--release", action="store_true", help="Run Blood tests with --release")

    args = parser.parse_args(argv)
    root = args.path.resolve()

    if args.cmd == "build":
        out_dir = (args.out or (root / "dist")).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        whl = build_wheel_file(root, out_dir, release=not args.dev)
        print(f"Built wheel: {out_dir / whl}")
        return 0

    if args.cmd == "develop":
        cfg = load_project_config(root)
        base_dir = cfg.python_source if cfg.python_source is not None else root
        out_dir = base_dir / cfg.ext_rel_dir
        art = build_extension(root, release=not args.dev, out_dir=out_dir)
        print(f"Built extension: {art.extension_path}")
        print(f"Generated stub:  {art.pyi_path}")
        return 0

    if args.cmd == "stubgen":
        cfg = load_project_config(root)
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
        stub = generate_pyi_stub(spec)
        if args.out:
            args.out.write_text(stub, encoding="utf-8")
            print(f"Wrote stub: {args.out}")
        else:
            print(stub, end="")
        return 0

    if args.cmd == "verify":
        cfg = load_project_config(root)
        check_proc = subprocess.run(["blood", "check"], cwd=cfg.blood_dir, check=False)
        if check_proc.returncode != 0:
            return check_proc.returncode
        test_cmd = ["blood", "test"]
        if args.release:
            test_cmd.append("--release")
        test_proc = subprocess.run(test_cmd, cwd=cfg.blood_dir, check=False)
        return test_proc.returncode

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
