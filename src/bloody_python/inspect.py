"""Inspect Blood packages via `blood --json map --sig --docs` and `blood --json show`."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SUPPORTED_SCALARS = frozenset(
    {
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
        "f32",
        "f64",
        "bool",
    }
)

SLICE_SCALARS = frozenset(
    {
        "u8",
        "i8",
        "u16",
        "i16",
        "u32",
        "i32",
        "u64",
        "i64",
        "f32",
        "f64",
    }
)


@dataclass(frozen=True)
class TypeRef:
    kind: Literal[
        "scalar",
        "refined",
        "str",
        "slice",
        "mut_slice",
        "bytes_owned",
        "unit",
        "option",
        "vec",
        "map",
        "set",
        "tuple",
        "data_struct",
        "enum",
        "handle_class",
    ]
    name: str  # canonical display name
    inner: TypeRef | None = None
    key: TypeRef | None = None  # for map
    val: TypeRef | None = None  # for map
    elements: tuple[TypeRef, ...] = ()  # for tuple
    blood_path: str = ""  # qualified path for structs/enums/classes/refined

    def uses_pack(self) -> bool:
        if self.kind in ("vec", "map", "set", "tuple", "data_struct", "enum"):
            return True
        if self.kind == "option":
            assert self.inner is not None
            return self.inner.kind != "handle_class"
        return False

    def is_optional_handle(self) -> bool:
        return self.kind == "option" and self.inner is not None and self.inner.kind == "handle_class"

    def blood_type_str(self) -> str:
        if self.kind == "scalar":
            return self.name
        if self.kind == "refined":
            return self.blood_path or self.name
        if self.kind == "str":
            return "str"
        if self.kind in ("slice", "mut_slice"):
            assert self.inner is not None
            return f"[{self.inner.blood_type_str()}]"
        if self.kind == "bytes_owned":
            return "std.bytes.Bytes"
        if self.kind == "unit":
            return "()"
        if self.kind == "option":
            assert self.inner is not None
            return f"Option<{self.inner.blood_type_str()}>"
        if self.kind == "vec":
            assert self.inner is not None
            return f"Vec<{self.inner.blood_type_str()}>"
        if self.kind == "map":
            assert self.key is not None and self.val is not None
            return f"Map<{self.key.blood_type_str()}, {self.val.blood_type_str()}>"
        if self.kind == "set":
            assert self.inner is not None
            return f"Set<{self.inner.blood_type_str()}>"
        if self.kind == "tuple":
            return "(" + ", ".join(e.blood_type_str() for e in self.elements) + ")"
        if self.kind in ("data_struct", "enum", "handle_class"):
            return self.blood_path or self.name
        raise ValueError(f"Unknown TypeRef kind: {self.kind}")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    ty: TypeRef
    mutates: bool = False  # True for `mut x: [T]` or `mut x: Handle`


@dataclass(frozen=True)
class FieldSpec:
    name: str
    ty: TypeRef


@dataclass(frozen=True)
class DataStructSpec:
    name: str
    blood_path: str
    fields: list[FieldSpec]
    doc: str = ""


@dataclass(frozen=True)
class EnumVariantSpec:
    name: str
    tag: int
    fields: list[FieldSpec]  # empty for unit variant


@dataclass(frozen=True)
class EnumSpec:
    name: str
    blood_path: str
    variants: list[EnumVariantSpec]
    doc: str = ""

    @property
    def is_unit_only(self) -> bool:
        return all(len(v.fields) == 0 for v in self.variants)


@dataclass(frozen=True)
class ErrorSpec:
    raw_name: str  # as written in fails { ... }, e.g. "OutOfRange"
    py_name: str  # e.g. "OutOfRange"
    blood_path: str  # e.g. "demo.OutOfRange"
    fields: list[FieldSpec] = field(default_factory=list)


@dataclass(frozen=True)
class ConstSpec:
    name: str
    blood_path: str
    ty: TypeRef
    doc: str = ""


@dataclass(frozen=True)
class FnSpec:
    blood_path: str
    py_name: str
    params: list[ParamSpec]
    return_type: TypeRef
    fails: list[str] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)
    doc: str = ""
    exprs: int = 0
    cc: int = 1
    release_gil: bool = True


@dataclass(frozen=True)
class MethodSpec:
    blood_path: str
    py_name: str
    mutates: bool  # True if receiver is `mut self: T`
    is_static: bool  # True for factory/static methods (no self receiver)
    params: list[ParamSpec]
    return_type: TypeRef
    fails: list[str] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)
    doc: str = ""
    exprs: int = 0
    cc: int = 1
    release_gil: bool = False


@dataclass(frozen=True)
class ClassSpec:
    name: str
    blood_path: str
    constructor: FnSpec | None
    methods: list[MethodSpec]
    doc: str = ""


@dataclass(frozen=True)
class ModuleSpec:
    blood_package: str
    py_module: str  # full Python module name, e.g. "blood_demo" or "mypkg._native"
    py_init_name: str  # last dotted component for PyInit_<name>
    rt_prefix: str
    consts: list[ConstSpec]
    functions: list[FnSpec]
    classes: list[ClassSpec]
    data_structs: list[DataStructSpec]
    enums: list[EnumSpec]
    errors: list[ErrorSpec]


_FN_SIG_RE = re.compile(
    r"^(?:pub\s+)?fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_.]*)\s*"
    r"(?P<generics><[^>]*>)?\s*"
    r"\((?P<params>[^)]*)\)"
    r"(?:\s*->\s*(?P<ret>[^\{]+?))?"
    r"\s*$"
)
_CONST_SIG_RE = re.compile(r"^(?:pub\s+)?const\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[^=]+?)(?:\s*=.*)?$")
_REFINED_SIG_RE = re.compile(
    r"^(?:pub\s+)?type\s+(?P<name>[A-Za-z_][A-Za-z0-9_.]*)\s*=\s*(?P<base>[A-Za-z0-9_]+)\s+where\s+(?P<pred>.+)$"
)
_PACK_IMPL_RE = re.compile(
    r"^impl\s+(?:(?:r#)?std\.)?(?:r#)?bind\.(?:r#)?Pack\s+for\s+(?P<target>(?:(?:r#)?[A-Za-z_][A-Za-z0-9_]*\.)*(?:r#)?[A-Za-z_][A-Za-z0-9_]*)\s*$"
)
_FIELD_RE = re.compile(r"^\s*(pub\s+)?(priv\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,=]+?)(?:\s*=\s*[^,]+)?\s*,?\s*$")


def _split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch in "([{<":
            depth += 1
            buf.append(ch)
        elif ch in ")]}>":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_type(
    raw: str,
    blood_package: str,
    data_structs: set[str],
    enums: set[str],
    handle_classes: set[str],
    *,
    is_return: bool,
    is_mut_param: bool = False,
    refined_types: dict[str, tuple[str, str]] | None = None,
) -> TypeRef | None:
    t = raw.strip()
    for prefix, short in (("std.Option<", "Option<"), ("std.Vec<", "Vec<"), ("std.Map<", "Map<"), ("std.Set<", "Set<")):
        if t.startswith(prefix) and t.endswith(">"):
            t = short + t[len(prefix) :]

    if t in SUPPORTED_SCALARS:
        if is_mut_param:
            return None
        return TypeRef("scalar", t)
    if t == "str":
        if is_mut_param:
            return None
        return TypeRef("str", "str")
    if t.startswith("[") and t.endswith("]") and ";" not in t:
        elem_raw = t[1:-1].strip()
        if is_return or elem_raw not in SLICE_SCALARS:
            return None
        elem = TypeRef("scalar", elem_raw)
        kind = "mut_slice" if is_mut_param else "slice"
        return TypeRef(kind, t, inner=elem)
    if t in ("std.bytes.Bytes", "Bytes"):
        if not is_return or is_mut_param:
            return None
        return TypeRef("bytes_owned", "std.bytes.Bytes")
    if t == "()":
        if not is_return or is_mut_param:
            return None
        return TypeRef("unit", "()")

    if t.startswith("Option<") and t.endswith(">"):
        if is_mut_param:
            return None
        inner_raw = t[len("Option<") : -1].strip()
        inner = parse_type(
            inner_raw, blood_package, data_structs, enums, handle_classes, is_return=is_return, refined_types=refined_types
        )
        if inner is None or inner.kind in ("slice", "mut_slice", "bytes_owned", "unit", "refined"):
            return None
        if inner.kind == "handle_class" and not is_return:
            return None
        return TypeRef("option", f"Option<{inner.name}>", inner=inner)

    if t.startswith("Vec<") and t.endswith(">"):
        if is_mut_param:
            return None
        inner_raw = t[len("Vec<") : -1].strip()
        inner = parse_type(
            inner_raw, blood_package, data_structs, enums, handle_classes, is_return=is_return, refined_types=refined_types
        )
        if inner is None or inner.kind in ("slice", "mut_slice", "bytes_owned", "unit", "handle_class", "refined"):
            return None
        return TypeRef("vec", f"Vec<{inner.name}>", inner=inner)

    if t.startswith("Map<") and t.endswith(">"):
        if is_mut_param:
            return None
        parts = _split_top_level(t[len("Map<") : -1])
        if len(parts) != 2:
            return None
        kty = parse_type(
            parts[0], blood_package, data_structs, enums, handle_classes, is_return=is_return, refined_types=refined_types
        )
        vty = parse_type(
            parts[1], blood_package, data_structs, enums, handle_classes, is_return=is_return, refined_types=refined_types
        )
        if kty is None or vty is None:
            return None
        if kty.kind not in ("scalar", "str") or vty.kind in (
            "slice", "mut_slice", "bytes_owned", "unit", "handle_class", "refined"
        ):
            return None
        return TypeRef("map", f"Map<{kty.name}, {vty.name}>", key=kty, val=vty)

    if t.startswith("Set<") and t.endswith(">"):
        if is_mut_param:
            return None
        inner_raw = t[len("Set<") : -1].strip()
        inner = parse_type(
            inner_raw, blood_package, data_structs, enums, handle_classes, is_return=is_return, refined_types=refined_types
        )
        if inner is None or inner.kind not in ("scalar", "str"):
            return None
        return TypeRef("set", f"Set<{inner.name}>", inner=inner)

    if t.startswith("(") and t.endswith(")") and t != "()":
        if is_mut_param:
            return None
        parts = _split_top_level(t[1:-1])
        if len(parts) < 2:
            return None
        elems: list[TypeRef] = []
        for p in parts:
            ety = parse_type(
                p, blood_package, data_structs, enums, handle_classes, is_return=is_return, refined_types=refined_types
            )
            if ety is None or ety.kind in ("slice", "mut_slice", "bytes_owned", "unit", "handle_class", "tuple", "refined"):
                return None
            elems.append(ety)
        return TypeRef("tuple", "(" + ", ".join(e.name for e in elems) + ")", elements=tuple(elems))

    short = t.split(".")[-1]
    if refined_types and short in refined_types and (t == short or t == f"{blood_package}.{short}"):
        if is_mut_param:
            return None
        base_scalar, _ = refined_types[short]
        return TypeRef(
            "refined",
            short,
            inner=TypeRef("scalar", base_scalar),
            blood_path=f"{blood_package}.{short}",
        )
    if short in data_structs and (t == short or t == f"{blood_package}.{short}"):
        if is_mut_param:
            return None
        return TypeRef("data_struct", short, blood_path=f"{blood_package}.{short}")
    if short in enums and (t == short or t == f"{blood_package}.{short}"):
        if is_mut_param:
            return None
        return TypeRef("enum", short, blood_path=f"{blood_package}.{short}")
    if short in handle_classes and (t == short or t == f"{blood_package}.{short}"):
        return TypeRef("handle_class", short, blood_path=f"{blood_package}.{short}")

    return None


def _parse_fields_block(
    body: str,
    blood_package: str,
    data_structs: set[str],
    enums: set[str],
    handle_classes: set[str],
    *,
    allow_priv: bool = False,
) -> list[FieldSpec] | None:
    fields: list[FieldSpec] = []
    # Support both newline-separated and single-line comma-separated fields.
    lines_clean = [ln.split("//", 1)[0].strip() for ln in body.splitlines()]
    joined = ", ".join(ln.rstrip(",") for ln in lines_clean if ln)
    if not joined.strip():
        return []
    for raw_field in _split_top_level(joined):
        m = _FIELD_RE.match(raw_field)
        if not m:
            return None
        if m.group(2) and not allow_priv:
            return None
        fname = m.group(3)
        ftype_raw = m.group(4).strip()
        fty = parse_type(ftype_raw, blood_package, data_structs, enums, handle_classes, is_return=True)
        if fty is None or fty.kind in ("slice", "mut_slice", "bytes_owned", "unit", "handle_class", "tuple"):
            return None
        fields.append(FieldSpec(name=fname, ty=fty))
    return fields


def _parse_struct_fields(
    struct_text: str,
    blood_package: str,
    data_structs: set[str],
    enums: set[str],
    handle_classes: set[str],
) -> list[FieldSpec] | None:
    brace_open = struct_text.find("{")
    brace_close = struct_text.rfind("}")
    if brace_open < 0 or brace_close <= brace_open:
        return None
    return _parse_fields_block(
        struct_text[brace_open + 1 : brace_close],
        blood_package,
        data_structs,
        enums,
        handle_classes,
    )


def _parse_enum_variants(
    enum_text: str,
    blood_package: str,
    data_structs: set[str],
    enums: set[str],
    handle_classes: set[str],
) -> list[EnumVariantSpec] | None:
    brace_open = enum_text.find("{")
    brace_close = enum_text.rfind("}")
    if brace_open < 0 or brace_close <= brace_open:
        return None
    body = enum_text[brace_open + 1 : brace_close]
    # Strip line comments before splitting top-level comma-separated variants.
    cleaned = "\n".join(ln.split("//", 1)[0] for ln in body.splitlines())
    raw_variants = _split_top_level(cleaned)
    if not raw_variants:
        return None

    variants: list[EnumVariantSpec] = []
    for tag, rv in enumerate(raw_variants):
        rv = rv.strip()
        if not rv:
            continue
        if "{" in rv and rv.endswith("}"):
            vname, vbody = rv.split("{", 1)
            vname = vname.strip()
            vbody = vbody[:-1]
            vfields = _parse_fields_block(
                vbody, blood_package, data_structs, enums, handle_classes, allow_priv=False
            )
            if vfields is None:
                return None
            variants.append(EnumVariantSpec(name=vname, tag=tag, fields=vfields))
        elif "(" in rv:
            # Positional tuple-style enum variants not yet supported in this pass.
            return None
        else:
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", rv):
                return None
            variants.append(EnumVariantSpec(name=rv, tag=tag, fields=[]))
    return variants


def _extract_raw_fn(sig: str) -> tuple[str, list[str], str, list[str], list[str], str] | None:
    contract_parts = re.split(r"\s+(?=(?:requires|ensures)\b)", sig.strip(), maxsplit=1)
    sig_clean = contract_parts[0].strip()
    contracts = contract_parts[1].strip() if len(contract_parts) > 1 else ""
    needs: list[str] = []
    fails: list[str] = []

    def _extract_clause(pattern: str, target: list[str], s: str) -> str:
        m = re.search(pattern, s)
        if not m:
            return s
        target.extend(item.strip() for item in _split_top_level(m.group(1)) if item.strip())
        return (s[: m.start()] + " " + s[m.end() :]).strip()

    sig_clean = _extract_clause(r"\bneeds\s*\{([^}]*)\}", needs, sig_clean)
    sig_clean = _extract_clause(r"\bfails\s*\{([^}]*)\}", fails, sig_clean)

    m = _FN_SIG_RE.match(sig_clean)
    if not m or m.group("generics"):
        return None

    fn_name = m.group("name")
    raw_params = _split_top_level(m.group("params").strip()) if m.group("params").strip() else []
    raw_ret = (m.group("ret") or "()").strip()
    return fn_name, raw_params, raw_ret, needs, fails, contracts


def _parse_param(
    rp: str,
    blood_package: str,
    data_structs: set[str],
    enums: set[str],
    handle_classes: set[str],
    refined_types: dict[str, tuple[str, str]] | None = None,
) -> ParamSpec | None:
    rp = rp.strip()
    if rp.startswith("move ") or ":" not in rp:
        return None
    mutates = rp.startswith("mut ")
    if mutates:
        rp = rp[len("mut ") :].strip()
    pname, ptype_raw = rp.split(":", 1)
    pty = parse_type(
        ptype_raw,
        blood_package,
        data_structs,
        enums,
        handle_classes,
        is_return=False,
        is_mut_param=mutates,
        refined_types=refined_types,
    )
    if pty is None:
        return None
    return ParamSpec(name=pname.strip(), ty=pty, mutates=mutates)


def _should_release_gil(
    *,
    policy: str,
    py_name: str,
    params: list[ParamSpec],
    return_type: TypeRef,
    needs: list[str],
    exprs: int,
    cc: int,
    force_release: set[str],
    force_keep: set[str],
) -> bool:
    if py_name in force_keep:
        return False
    if py_name in force_release:
        return True
    if policy == "always":
        return True
    if policy == "never":
        return False
    if needs:
        return True
    if any(p.ty.kind in ("slice", "mut_slice", "vec", "map", "set") for p in params):
        return True
    if return_type.kind in ("bytes_owned", "vec", "map", "set"):
        return True
    if exprs >= 20 or cc >= 3:
        return True
    return False


def _is_supported_needs(needs: list[str]) -> bool:
    return all(n.startswith("std.sys.") for n in needs)


def _is_exported_pub(entry: dict) -> bool:
    """Return True only for explicitly `pub` declarations.

    `blood --json map --sig` currently reports `"visibility": "pub"` for
    package-private items (bare `fn`/`struct`/`enum`/`const` without `pub` or
    `priv`), while omitting the leading `pub ` keyword in `sig`.
    """
    if entry.get("visibility") != "pub":
        return False
    return entry.get("sig", "").lstrip().startswith("pub ")


def _blood_show_texts(package_dir: Path, symbols: list[str]) -> dict[str, str]:
    if not symbols:
        return {}
    proc = subprocess.run(
        ["blood", "--json", "show", *symbols],
        cwd=package_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    data = json.loads(proc.stdout)
    items = data.get("items")
    if items is None and "name" in data:
        items = [data]
    out: dict[str, str] = {}
    for item in items or []:
        out[item["name"]] = item.get("text", "")
    return out


def inspect_blood_package(
    package_dir: Path,
    blood_package: str,
    py_module: str,
    rt_prefix: str | None = None,
    include_functions: list[str] | None = None,
    gil_release: str = "auto",
    gil_release_functions: list[str] | None = None,
    gil_keep_functions: list[str] | None = None,
) -> ModuleSpec:
    """Run `blood --json map --sig --docs` (+ `blood --json show`) to build ModuleSpec."""
    proc = subprocess.run(
        ["blood", "--json", "map", "--sig", "--docs"],
        cwd=package_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"blood map failed in {package_dir} (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )

    sigs = json.loads(proc.stdout).get("sigs", [])

    pub_structs: dict[str, dict] = {}
    pub_enums: dict[str, dict] = {}
    pub_consts: list[dict] = []
    refined_types: dict[str, tuple[str, str]] = {}  # short_name -> (base_scalar, predicate)
    pack_types: set[str] = set()
    method_entries: dict[str, list[dict]] = {}

    for entry in sigs:
        kind = entry.get("kind")
        is_pub = _is_exported_pub(entry)
        name = entry.get("name", "")
        parts = name.split(".")
        if parts[0] != blood_package:
            continue
        if kind == "struct" and is_pub and len(parts) == 2:
            pub_structs[parts[1]] = entry
        elif kind == "enum" and is_pub and len(parts) == 2:
            pub_enums[parts[1]] = entry
        elif kind == "const" and is_pub and len(parts) == 2:
            pub_consts.append(entry)
        elif kind == "refined" and is_pub and len(parts) == 2:
            rm = _REFINED_SIG_RE.match(entry.get("sig", "").strip())
            if rm and rm.group("base") in SUPPORTED_SCALARS:
                refined_types[parts[1]] = (rm.group("base"), rm.group("pred").strip())
        elif kind == "impl":
            m = _PACK_IMPL_RE.match(entry.get("sig", "").strip())
            if m:
                target = m.group("target").replace("r#", "")
                tparts = target.split(".")
                if len(tparts) == 1 or ".".join(tparts[:-1]) == blood_package:
                    pack_types.add(tparts[-1])
        elif kind == "fn" and is_pub and len(parts) == 3:
            method_entries.setdefault(parts[1], []).append(entry)

    # Fetch source definitions for Pack structs, Pack enums, and all pub structs (for error payloads).
    show_syms = sorted(
        {f"{blood_package}.{s}" for s in pub_structs}
        | {f"{blood_package}.{e}" for e in pub_enums if e in pack_types}
    )
    texts = _blood_show_texts(package_dir, show_syms)

    handle_class_names: set[str] = {
        sname for sname in pub_structs if sname in method_entries and sname not in pack_types
    }
    tentative_data_structs = {s for s in pub_structs if s in pack_types}
    tentative_enums = {e for e in pub_enums if e in pack_types}

    # Parse Pack enums.
    enum_names: set[str] = set()
    parsed_enums: list[EnumSpec] = []
    for ename in sorted(tentative_enums):
        etext = texts.get(f"{blood_package}.{ename}", "")
        variants = _parse_enum_variants(
            etext, blood_package, tentative_data_structs, tentative_enums, handle_class_names
        )
        if variants:
            enum_names.add(ename)
            parsed_enums.append(
                EnumSpec(
                    name=ename,
                    blood_path=f"{blood_package}.{ename}",
                    variants=variants,
                    doc=pub_enums[ename].get("doc", "").strip(),
                )
            )

    # Parse Pack data structs.
    data_struct_names: set[str] = set()
    parsed_data_structs: list[DataStructSpec] = []
    for sname in sorted(tentative_data_structs):
        stext = texts.get(f"{blood_package}.{sname}", "")
        fields = _parse_struct_fields(
            stext, blood_package, tentative_data_structs, enum_names, handle_class_names
        )
        if fields is not None and len(fields) > 0:
            data_struct_names.add(sname)
            parsed_data_structs.append(
                DataStructSpec(
                    name=sname,
                    blood_path=f"{blood_package}.{sname}",
                    fields=fields,
                    doc=pub_structs[sname].get("doc", "").strip(),
                )
            )

    # Parse module constants (`pub const NAME: T = ...`).
    consts: list[ConstSpec] = []
    for entry in pub_consts:
        m = _CONST_SIG_RE.match(entry.get("sig", "").strip())
        if not m:
            continue
        cname = m.group("name")
        cty = parse_type(
            m.group("ty"), blood_package, data_struct_names, enum_names, handle_class_names, is_return=True
        )
        if cty is None or cty.kind not in ("scalar", "str"):
            continue
        consts.append(
            ConstSpec(
                name=cname,
                blood_path=entry["name"],
                ty=cty,
                doc=entry.get("doc", "").strip(),
            )
        )

    force_release = set(gil_release_functions or [])
    force_keep = set(gil_keep_functions or [])
    seen_errors: set[str] = set()
    error_order: list[str] = []

    def _record_errors(fails: list[str]) -> None:
        for err in fails:
            if err not in seen_errors:
                seen_errors.add(err)
                error_order.append(err)

    # Parse top-level functions.
    functions: list[FnSpec] = []
    for entry in sigs:
        if entry.get("kind") != "fn" or not _is_exported_pub(entry):
            continue
        full_name = entry["name"]
        parts = full_name.split(".")
        if len(parts) != 2 or parts[0] != blood_package:
            continue
        py_name = parts[1]
        if include_functions is not None and py_name not in include_functions:
            continue

        raw = _extract_raw_fn(entry.get("sig", ""))
        if raw is None:
            continue
        _, raw_params, raw_ret, needs, fails, contracts = raw
        if not _is_supported_needs(needs):
            continue

        params: list[ParamSpec] = []
        ok = True
        for rp in raw_params:
            ps = _parse_param(
                rp, blood_package, data_struct_names, enum_names, handle_class_names, refined_types
            )
            if ps is None:
                ok = False
                break
            params.append(ps)
        if not ok:
            continue

        ret_ty = parse_type(
            raw_ret,
            blood_package,
            data_struct_names,
            enum_names,
            handle_class_names,
            is_return=True,
            refined_types=refined_types,
        )
        if ret_ty is None:
            continue

        exprs = int(entry.get("exprs", 0))
        cc = int(entry.get("cc", 1))
        doc_base = entry.get("doc", "").strip()
        if contracts:
            doc_base = f"{doc_base}\n\nBlood contract: {contracts}" if doc_base else f"Blood contract: {contracts}"
        functions.append(
            FnSpec(
                blood_path=full_name,
                py_name=py_name,
                params=params,
                return_type=ret_ty,
                fails=fails,
                needs=needs,
                doc=doc_base,
                exprs=exprs,
                cc=cc,
                release_gil=_should_release_gil(
                    policy=gil_release,
                    py_name=py_name,
                    params=params,
                    return_type=ret_ty,
                    needs=needs,
                    exprs=exprs,
                    cc=cc,
                    force_release=force_release,
                    force_keep=force_keep,
                ),
            )
        )
        _record_errors(fails)

    # Parse handle classes (constructors, instance methods, and static/factory methods).
    classes: list[ClassSpec] = []
    for cname in sorted(handle_class_names):
        ctor: FnSpec | None = None
        methods: list[MethodSpec] = []
        for entry in method_entries.get(cname, []):
            full_name = entry["name"]
            mname = full_name.split(".")[-1]
            raw = _extract_raw_fn(entry.get("sig", ""))
            if raw is None:
                continue
            _, raw_params, raw_ret, needs, fails, contracts = raw
            if not _is_supported_needs(needs):
                continue

            exprs = int(entry.get("exprs", 0))
            cc = int(entry.get("cc", 1))
            doc = entry.get("doc", "").strip()
            if contracts:
                doc = f"{doc}\n\nBlood contract: {contracts}" if doc else f"Blood contract: {contracts}"

            ret_ty = parse_type(
                raw_ret,
                blood_package,
                data_struct_names,
                enum_names,
                handle_class_names,
                is_return=True,
                refined_types=refined_types,
            )
            if ret_ty is None:
                continue

            # Primary constructor: `Type.new(...) -> Type`
            if mname == "new" and ret_ty.kind == "handle_class" and ret_ty.name == cname:
                params = []
                ok = True
                for rp in raw_params:
                    ps = _parse_param(
                        rp, blood_package, data_struct_names, enum_names, handle_class_names, refined_types
                    )
                    if ps is None:
                        ok = False
                        break
                    params.append(ps)
                if not ok:
                    continue
                ctor = FnSpec(
                    blood_path=full_name,
                    py_name=f"{cname}.new",
                    params=params,
                    return_type=ret_ty,
                    fails=fails,
                    needs=needs,
                    doc=doc,
                    exprs=exprs,
                    cc=cc,
                    release_gil=_should_release_gil(
                        policy=gil_release,
                        py_name=f"{cname}.new",
                        params=params,
                        return_type=ret_ty,
                        needs=needs,
                        exprs=exprs,
                        cc=cc,
                        force_release=force_release,
                        force_keep=force_keep,
                    ),
                )
                _record_errors(fails)
                continue

            # Check whether first param is receiver `self: C` or `mut self: C`.
            is_instance = False
            mutates = False
            if raw_params and ":" in raw_params[0]:
                recv_raw = raw_params[0].strip()
                if not recv_raw.startswith("move "):
                    r_mut = recv_raw.startswith("mut ")
                    r_clean = recv_raw[4:].strip() if r_mut else recv_raw
                    _, r_ty = r_clean.split(":", 1)
                    if r_ty.strip().split(".")[-1] == cname:
                        is_instance = True
                        mutates = r_mut

            method_raw_params = raw_params[1:] if is_instance else raw_params
            params = []
            ok = True
            for rp in method_raw_params:
                ps = _parse_param(
                    rp, blood_package, data_struct_names, enum_names, handle_class_names, refined_types
                )
                if ps is None:
                    ok = False
                    break
                params.append(ps)
            if not ok:
                continue

            methods.append(
                MethodSpec(
                    blood_path=full_name,
                    py_name=mname,
                    mutates=mutates,
                    is_static=not is_instance,
                    params=params,
                    return_type=ret_ty,
                    fails=fails,
                    needs=needs,
                    doc=doc,
                    exprs=exprs,
                    cc=cc,
                    release_gil=_should_release_gil(
                        policy=gil_release,
                        py_name=f"{cname}.{mname}",
                        params=params,
                        return_type=ret_ty,
                        needs=needs,
                        exprs=exprs,
                        cc=cc,
                        force_release=force_release,
                        force_keep=force_keep,
                    ),
                )
            )
            _record_errors(fails)

        if ctor is not None or methods:
            classes.append(
                ClassSpec(
                    name=cname,
                    blood_path=f"{blood_package}.{cname}",
                    constructor=ctor,
                    methods=methods,
                    doc=pub_structs[cname].get("doc", "").strip(),
                )
            )

    # Build rich ErrorSpecs (extracting pub fields from local error structs).
    errors: list[ErrorSpec] = []
    for err in error_order:
        py_name = err.split(".")[-1]
        bpath = err if "." in err else f"{blood_package}.{err}"
        efields: list[FieldSpec] = []
        if bpath in texts:
            parsed = _parse_struct_fields(
                texts[bpath], blood_package, data_struct_names, enum_names, handle_class_names
            )
            if parsed:
                efields = parsed
        errors.append(ErrorSpec(raw_name=err, py_name=py_name, blood_path=bpath, fields=efields))

    py_init_name = py_module.split(".")[-1]
    prefix = rt_prefix or re.sub(r"[^a-zA-Z0-9_]", "_", py_module)
    return ModuleSpec(
        blood_package=blood_package,
        py_module=py_module,
        py_init_name=py_init_name,
        rt_prefix=prefix,
        consts=consts,
        functions=functions,
        classes=classes,
        data_structs=parsed_data_structs,
        enums=parsed_enums,
        errors=errors,
    )
