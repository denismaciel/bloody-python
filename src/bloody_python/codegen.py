"""Code generators for Blood C-ABI shim, CPython abi3/3.14t C bridge, and .pyi stubs."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .inspect import (
    ClassSpec,
    ConstSpec,
    DataStructSpec,
    EnumSpec,
    EnumVariantSpec,
    ErrorSpec,
    FieldSpec,
    FnSpec,
    MethodSpec,
    ModuleSpec,
    ParamSpec,
    TypeRef,
)

_C_SCALAR_MAP = {
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "f32": "float",
    "f64": "double",
    "bool": "bool",
}

# PEP 3118 struct format chars accepted for zero-copy typed slices.
_SLICE_FORMAT_SPEC = {
    "u8": ("B", 1),
    "i8": ("b", 1),
    "u16": ("H", 2),
    "i16": ("h", 2),
    "u32": ("I", 4),
    "i32": ("i", 4),
    "u64": ("Q", 8),
    "i64": ("q", 8),
    "f32": ("f", 4),
    "f64": ("d", 8),
}


@dataclass(frozen=True)
class GeneratedSources:
    abi_package_blood: str
    abi_src_blood: str
    bridge_c: str
    version_script: str
    pyi_stub: str


def _c_symbol(fn: FnSpec) -> str:
    return f"__bpy_{fn.py_name}"


def _c_const_symbol(c: ConstSpec) -> str:
    return f"__bpy_const_{c.name}"


def _c_cls_new_symbol(cls: ClassSpec) -> str:
    return f"__bpy_cls_{cls.name}_new"


def _c_cls_drop_symbol(cls: ClassSpec) -> str:
    return f"__bpy_cls_{cls.name}_drop"


def _c_cls_method_symbol(cls: ClassSpec, m: MethodSpec) -> str:
    return f"__bpy_cls_{cls.name}_{m.py_name}"


def _c_string_literal(s: str) -> str:
    return json.dumps(s)


def _is_raw_scalar_vec(ty: TypeRef) -> bool:
    """True when Vec<T> can bypass bind.Pack varints via raw contiguous slice copy."""
    return (
        ty.kind == "vec"
        and ty.inner is not None
        and ty.inner.kind == "scalar"
        and ty.inner.name in _SLICE_FORMAT_SPEC
    )


def _needs_mem_service_ret(ret: TypeRef) -> bool:
    return ret.kind in ("str", "bytes_owned") or _is_raw_scalar_vec(ret) or ret.uses_pack()


def _collect_raw_scalar_vec_elems(spec: ModuleSpec) -> list[str]:
    elems: set[str] = set()
    for fn in spec.functions:
        if _is_raw_scalar_vec(fn.return_type):
            assert fn.return_type.inner is not None
            elems.add(fn.return_type.inner.name)
    for cls in spec.classes:
        for m in cls.methods:
            if _is_raw_scalar_vec(m.return_type):
                assert m.return_type.inner is not None
                elems.add(m.return_type.inner.name)
    return sorted(elems)


def _is_direct_fast_path(fn: FnSpec) -> bool:
    """True when top-level fn can be exported directly with zero status wrapper."""
    if fn.fails:
        return False
    if fn.return_type.kind not in ("scalar", "unit"):
        return False
    if any(p.ty.kind not in ("scalar", "slice", "mut_slice") for p in fn.params):
        return False
    return True


def _py_type_str(ty: TypeRef, *, is_param: bool) -> str:
    if ty.kind == "scalar":
        if ty.name == "bool":
            return "bool"
        if ty.name in ("f32", "f64"):
            return "float"
        return "int"
    if ty.kind == "refined":
        assert ty.inner is not None
        return _py_type_str(ty.inner, is_param=is_param)
    if ty.kind == "str":
        return "str"
    if ty.kind == "slice":
        assert ty.inner is not None
        if ty.inner.name == "u8":
            return "bytes | bytearray | memoryview"
        return "Buffer"
    if ty.kind == "mut_slice":
        assert ty.inner is not None
        if ty.inner.name == "u8":
            return "bytearray | memoryview"
        return "Buffer"
    if ty.kind == "bytes_owned":
        return "bytes"
    if ty.kind == "unit":
        return "None"
    if ty.kind == "option":
        assert ty.inner is not None
        return f"{_py_type_str(ty.inner, is_param=is_param)} | None"
    if ty.kind == "vec":
        assert ty.inner is not None
        inner_s = _py_type_str(ty.inner, is_param=is_param)
        return f"Sequence[{inner_s}]" if is_param else f"list[{inner_s}]"
    if ty.kind == "map":
        assert ty.key is not None and ty.val is not None
        ks = _py_type_str(ty.key, is_param=is_param)
        vs = _py_type_str(ty.val, is_param=is_param)
        return f"Mapping[{ks}, {vs}]" if is_param else f"dict[{ks}, {vs}]"
    if ty.kind == "set":
        assert ty.inner is not None
        inner_s = _py_type_str(ty.inner, is_param=is_param)
        return f"Iterable[{inner_s}]" if is_param else f"set[{inner_s}]"
    if ty.kind == "tuple":
        inner_s = ", ".join(_py_type_str(e, is_param=is_param) for e in ty.elements)
        return f"tuple[{inner_s}]"
    if ty.kind in ("data_struct", "enum", "handle_class"):
        return ty.name
    raise ValueError(f"Unknown TypeRef kind: {ty.kind}")


def _any_pack_used(spec: ModuleSpec) -> bool:
    if spec.data_structs or spec.enums:
        return True
    if any(e.fields for e in spec.errors):
        return True
    for fn in spec.functions:
        if (fn.return_type.uses_pack() and not _is_raw_scalar_vec(fn.return_type)) or any(
            p.ty.uses_pack() for p in fn.params
        ):
            return True
    for cls in spec.classes:
        if cls.constructor and any(p.ty.uses_pack() for p in cls.constructor.params):
            return True
        for m in cls.methods:
            if (m.return_type.uses_pack() and not _is_raw_scalar_vec(m.return_type)) or any(
                p.ty.uses_pack() for p in m.params
            ):
                return True
    return False


# ---------------------------------------------------------------------------
# 1. Blood C-ABI shim generation (`bpy_abi`)
# ---------------------------------------------------------------------------


def generate_abi_package(spec: ModuleSpec) -> str:
    return (
        "Package {\n"
        '    name: "bpy_abi"\n'
        "    ffi: Ffi {\n"
        '        symbols: ["__bpy_*"]\n'
        "    }\n"
        "    deps: [\n"
        f'        Dep {{ name: "{spec.blood_package}" }}\n'
        "    ]\n"
        "}\n"
    )


def _emit_blood_param_decls(params: list[ParamSpec]) -> list[str]:
    decls: list[str] = []
    for p in params:
        if p.ty.kind == "str":
            decls.append(f"{p.name}_raw: [u8]")
        elif p.ty.kind == "refined":
            assert p.ty.inner is not None
            decls.append(f"{p.name}_raw: {p.ty.inner.blood_type_str()}")
        elif p.ty.uses_pack():
            decls.append(f"{p.name}_pack: [u8]")
        elif p.ty.kind == "handle_class":
            decls.append(f"{p.name}_handle: u64")
        elif p.ty.kind == "mut_slice":
            decls.append(f"mut {p.name}: {p.ty.blood_type_str()}")
        else:
            decls.append(f"{p.name}: {p.ty.blood_type_str()}")
    return decls


def _emit_blood_ret_out_params(ret: TypeRef, has_fails: bool) -> list[str]:
    out: list[str] = []
    if _needs_mem_service_ret(ret):
        out.extend(["mut out_ptr: u64", "mut out_len: u64"])
    elif ret.kind == "handle_class" or ret.is_optional_handle():
        out.append("mut out_val: u64")
    elif ret.kind == "refined":
        assert ret.inner is not None
        out.append(f"mut out_val: {ret.inner.blood_type_str()}")
    elif ret.kind != "unit":
        out.append(f"mut out_val: {ret.blood_type_str()}")
    if has_fails:
        out.extend(["mut err_ptr: u64", "mut err_len: u64"])
    return out


def _emit_blood_pack_expr(ty: TypeRef, expr: str, buf_var: str, indent: str) -> list[str]:
    if ty.kind == "tuple":
        out: list[str] = []
        for idx, elem in enumerate(ty.elements):
            out.append(f"{indent}bind.Pack.pack({expr}.{idx}, mut {buf_var})")
        return out
    return [f"{indent}bind.Pack.pack({expr}, mut {buf_var})"]


def _emit_blood_unpack_param(p: ParamSpec, indent: str) -> list[str]:
    lines: list[str] = [
        f"{indent}let _r_{p.name} = try {{ bind.reader({p.name}_pack)? }} "
        f"catch {{ bind.TooLarge {{ .. }} => {{ return -2 }} }}"
    ]
    if p.ty.kind == "tuple":
        elem_vars: list[str] = []
        for idx, elem in enumerate(p.ty.elements):
            v = f"_{p.name}_t{idx}"
            ebty = elem.blood_type_str()
            lines.append(
                f"{indent}let {v} = try {{ let _v: {ebty} = bind.Pack.unpack({p.name}_pack, mut _r_{p.name})?; _v }} "
                f"catch {{ std.Malformed {{ .. }} => {{ return -2 }} }}"
            )
            elem_vars.append(v)
        lines.append(f"{indent}let {p.name} = ({', '.join(elem_vars)})")
    elif p.ty.kind == "set":
        assert p.ty.inner is not None
        ebty = p.ty.inner.blood_type_str()
        lines += [
            f"{indent}let _items_{p.name} = try {{ let _v: Vec<{ebty}> = bind.Pack.unpack({p.name}_pack, mut _r_{p.name})?; _v }} "
            f"catch {{ std.Malformed {{ .. }} => {{ return -2 }} }}",
            f"{indent}let {p.name} = Set.new<{ebty}>()",
            f"{indent}for _it in move _items_{p.name} {{ let _ = {p.name}.insert(move _it) }}",
        ]
    elif p.ty.kind == "map":
        assert p.ty.key is not None and p.ty.val is not None
        kbty = p.ty.key.blood_type_str()
        vbty = p.ty.val.blood_type_str()
        lines += [
            f"{indent}let _n_{p.name} = try {{ let _v: u64 = bind.Pack.unpack({p.name}_pack, mut _r_{p.name})?; _v }} "
            f"catch {{ std.Malformed {{ .. }} => {{ return -2 }} }}",
            f"{indent}let {p.name} = Map.new<{kbty}, {vbty}>()",
            f"{indent}let _i_{p.name}: u64 = 0u64",
            f"{indent}while _i_{p.name} < _n_{p.name} {{",
            f"{indent}    let _k = try {{ let _v: {kbty} = bind.Pack.unpack({p.name}_pack, mut _r_{p.name})?; _v }} "
            f"catch {{ std.Malformed {{ .. }} => {{ return -2 }} }}",
            f"{indent}    let _val = try {{ let _v: {vbty} = bind.Pack.unpack({p.name}_pack, mut _r_{p.name})?; _v }} "
            f"catch {{ std.Malformed {{ .. }} => {{ return -2 }} }}",
            f"{indent}    let _ = {p.name}.insert(move _k, move _val)",
            f"{indent}    _i_{p.name} = _i_{p.name} + 1u64",
            f"{indent}}}",
        ]
    else:
        bty = p.ty.blood_type_str()
        lines.append(
            f"{indent}let {p.name} = try {{ let _v: {bty} = bind.Pack.unpack({p.name}_pack, mut _r_{p.name})?; _v }} "
            f"catch {{ std.Malformed {{ .. }} => {{ return -2 }} }}"
        )
    return lines


def _emit_blood_ret_store(ret: TypeRef, res_var: str, indent: str) -> list[str]:
    if ret.kind == "str":
        return [
            f"{indent}let _res_bytes = std.bytes.of_str({res_var})",
            f"{indent}out_ptr = BpyMem.dup_bytes(_res_bytes)",
            f"{indent}out_len = _res_bytes.len()",
        ]
    if ret.kind == "bytes_owned":
        return [
            f"{indent}let _res_bytes = {res_var}.view_of()",
            f"{indent}out_ptr = BpyMem.dup_bytes(_res_bytes)",
            f"{indent}out_len = _res_bytes.len()",
        ]
    if _is_raw_scalar_vec(ret):
        assert ret.inner is not None
        ename = ret.inner.name
        return [
            f"{indent}let _res_slice = {res_var}.view_linear()",
            f"{indent}out_ptr = BpyMem.dup_{ename}(_res_slice)",
            f"{indent}out_len = _res_slice.len()",
        ]
    if ret.uses_pack():
        return [
            f"{indent}let _out_buf = std.buf.new<u8>()",
            *_emit_blood_pack_expr(ret, res_var, "_out_buf", indent),
            f"{indent}let _res_bytes = _out_buf.view_of()",
            f"{indent}out_ptr = BpyMem.dup_bytes(_res_bytes)",
            f"{indent}out_len = _res_bytes.len()",
        ]
    if ret.kind == "handle_class":
        return [f"{indent}out_val = std.hot.box_new_shared<{ret.blood_path}>(move {res_var})"]
    if ret.is_optional_handle():
        assert ret.inner is not None
        return [
            f"{indent}out_val = match {res_var} {{ .Some(v) => std.hot.box_new_shared<{ret.inner.blood_path}>(move v), .None => 0u64 }}"
        ]
    if ret.kind != "unit":
        return [f"{indent}out_val = {res_var}"]
    return []


def _emit_blood_catch_arms(
    fails: list[str],
    err_map: dict[str, tuple[int, ErrorSpec]],
    restore_stmts: list[str],
) -> str:
    arms: list[str] = []
    restore_prefix = "".join(f"{s}; " for s in restore_stmts)
    for raw_err in fails:
        code, espec = err_map[raw_err]
        if espec.fields:
            fnames = ", ".join(f.name for f in espec.fields)
            pack_stmts = "; ".join(f"bind.Pack.pack({f.name}, mut _eb)" for f in espec.fields)
            arms.append(
                f"{espec.blood_path} {{ {fnames} }} => {{ "
                f"let _eb = std.buf.new<u8>(); {pack_stmts}; "
                f"let _ev = _eb.view_of(); err_ptr = BpyMem.dup_bytes(_ev); err_len = _ev.len(); "
                f"{restore_prefix}return {code} }}"
            )
        else:
            arms.append(f"{espec.blood_path} {{ .. }} => {{ {restore_prefix}return {code} }}")
    return ", ".join(arms)


def _emit_blood_wrapped_call(
    *,
    call_target: str,
    params: list[ParamSpec],
    ret: TypeRef,
    fails: list[str],
    needs: list[str],
    err_map: dict[str, tuple[int, ErrorSpec]],
    receiver: tuple[str, str, bool] | None = None,  # (blood_type, handle_var, mutates)
) -> list[str]:
    """Emit body of a status-returning Blood @export function, leasing all handle params safely."""
    lines: list[str] = []
    # 1. Decode non-handle params first (so invalid UTF-8 / malformed pack / refinement fails before leasing handles).
    for p in params:
        if p.ty.kind == "str":
            lines.append(
                f"    let {p.name} = try {{ std.bytes.to_str({p.name}_raw)? }} "
                f"catch {{ std.Malformed {{ .. }} => {{ return -1 }} }}"
            )
        elif p.ty.kind == "refined":
            lines.append(
                f"    let {p.name} = match {p.ty.blood_path}.check({p.name}_raw) "
                f"{{ .Some(_v) => _v, .None => {{ return -5 }} }}"
            )
        elif p.ty.uses_pack():
            lines.extend(_emit_blood_unpack_param(p, "    "))

    # 2. Collect all handle leases (receiver first, then handle params).
    leases: list[tuple[str, str, str, bool]] = []  # (var_name, blood_type, handle_expr, mutates)
    if receiver is not None:
        r_btype, r_hvar, r_mut = receiver
        leases.append(("_self", r_btype, r_hvar, r_mut))
    for p in params:
        if p.ty.kind == "handle_class":
            leases.append((f"_h_{p.name}", p.ty.blood_path, f"{p.name}_handle", p.mutates))

    # Build call arg expressions.
    call_args: list[str] = []
    if receiver is not None:
        call_args.append("mut _self" if receiver[2] else "_self")
    for p in params:
        if p.ty.kind == "handle_class":
            call_args.append(f"mut _h_{p.name}" if p.mutates else f"_h_{p.name}")
        elif p.ty.kind == "mut_slice":
            call_args.append(f"mut {p.name}")
        else:
            call_args.append(p.name)

    call_expr = f"{call_target}({', '.join(call_args)})"

    # Nest `match std.hot.try_box_lease(...)` blocks; restore in reverse order on success or failure.
    restore_stmts_rev: list[str] = []
    indent = "    "
    for vname, btype, hexpr, _ in leases:
        lvar = f"_lease{vname}"
        lines.append(f"{indent}match std.hot.try_box_lease<{btype}>({hexpr}, std.hot.box_key<{btype}>()) {{")
        lines.append(f"{indent}    .Claimed {{ value }} => {{")
        lines.append(f"{indent}        let ({lvar}, {vname}) = value")
        restore_stmts_rev.insert(0, f"std.hot.box_restore(move {lvar}, move {vname})")
        indent += "        "

    has_host = bool(needs)
    inner_indent = indent + "    " if has_host else indent
    if has_host:
        lines.append(f"{indent}provide {{ std.sys.Host }} {{")

    if fails:
        catch_body = _emit_blood_catch_arms(fails, err_map, restore_stmts_rev)
        if ret.kind == "unit":
            lines.append(f"{inner_indent}try {{ {call_expr}? }} catch {{ {catch_body} }}")
        else:
            lines.append(f"{inner_indent}let _res = try {{ {call_expr}? }} catch {{ {catch_body} }}")
    else:
        if ret.kind == "unit":
            lines.append(f"{inner_indent}{call_expr}")
        else:
            lines.append(f"{inner_indent}let _res = {call_expr}")

    lines.extend(_emit_blood_ret_store(ret, "_res", inner_indent))

    if has_host:
        lines.append(f"{indent}}}")

    for stmt in restore_stmts_rev:
        lines.append(f"{indent}{stmt}")
    lines.append(f"{indent}0")

    # Close nested lease matches, restoring outer leases if an inner lease failed!
    for idx in range(len(leases) - 1, -1, -1):
        indent = indent[:-8]
        outer_restores = [
            f"std.hot.box_restore(move _lease{leases[j][0]}, move {leases[j][0]})"
            for j in range(idx - 1, -1, -1)
        ]
        rp = "".join(f"{s}; " for s in outer_restores)
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}    .Invalid => {{ {rp}-3 }}")
        lines.append(f"{indent}    .Busy => {{ {rp}-4 }}")
        lines.append(f"{indent}}}")

    return lines


def generate_abi_blood(spec: ModuleSpec) -> str:
    err_map: dict[str, tuple[int, ErrorSpec]] = {
        e.raw_name: (i + 1, e) for i, e in enumerate(spec.errors)
    }

    raw_vec_elems = _collect_raw_scalar_vec_elems(spec)
    lines: list[str] = [
        "// Generated by bloody-python. Do not edit.",
        "namespace bpy_abi;",
        "",
        "extern service BpyMem {",
        '    fn dup_bytes(data: [u8]) -> u64 = "__bpy_dup_bytes";',
        *[f'    fn dup_{e}(data: [{e}]) -> u64 = "__bpy_dup_{e}";' for e in raw_vec_elems],
        "}",
        "",
    ]

    # Module constants.
    for c in spec.consts:
        sym = _c_const_symbol(c)
        lines.append(f'@export("{sym}")')
        if c.ty.kind == "str":
            lines.append(
                f"pub fn bpy_const_{c.name}(mut out_ptr: u64, mut out_len: u64) needs {{ BpyMem }} {{"
            )
            lines.append(f"    let _b = std.bytes.of_str({c.blood_path})")
            lines.append("    out_ptr = BpyMem.dup_bytes(_b)")
            lines.append("    out_len = _b.len()")
            lines.append("}")
        else:
            lines.append(f"pub fn bpy_const_{c.name}() -> {c.ty.blood_type_str()} {{")
            lines.append(f"    {c.blood_path}")
            lines.append("}")
        lines.append("")

    # Top-level functions.
    for fn in spec.functions:
        sym = _c_symbol(fn)
        direct = _is_direct_fast_path(fn)
        needs_mem = _needs_mem_service_ret(fn.return_type) or any(
            err_map[e][1].fields for e in fn.fails
        )
        b_params = _emit_blood_param_decls(fn.params)
        if not direct:
            b_params.extend(_emit_blood_ret_out_params(fn.return_type, bool(fn.fails)))

        needs_clause = " needs { BpyMem }" if (not direct and needs_mem) else ""
        ret_sig = fn.return_type.blood_type_str() if direct else "i32"

        lines.append(f'@export("{sym}")')
        lines.append(f"pub fn bpy_{fn.py_name}({', '.join(b_params)}) -> {ret_sig}{needs_clause} {{")
        if direct:
            call_args = [f"mut {p.name}" if p.ty.kind == "mut_slice" else p.name for p in fn.params]
            call_expr = f"{fn.blood_path}({', '.join(call_args)})"
            if fn.needs:
                lines.append(f"    provide {{ std.sys.Host }} {{ {call_expr} }}")
            else:
                lines.append(f"    {call_expr}")
        else:
            lines.extend(
                _emit_blood_wrapped_call(
                    call_target=fn.blood_path,
                    params=fn.params,
                    ret=fn.return_type,
                    fails=fn.fails,
                    needs=fn.needs,
                    err_map=err_map,
                )
            )
        lines.append("}")
        lines.append("")

    # Handle classes.
    for cls in spec.classes:
        btype = cls.blood_path

        if cls.constructor is not None:
            ctor = cls.constructor
            sym = _c_cls_new_symbol(cls)
            needs_mem = any(err_map[e][1].fields for e in ctor.fails)
            b_params = _emit_blood_param_decls(ctor.params) + _emit_blood_ret_out_params(
                ctor.return_type, bool(ctor.fails)
            )
            needs_clause = " needs { BpyMem }" if needs_mem else ""
            lines.append(f'@export("{sym}")')
            lines.append(
                f"pub fn bpy_cls_{cls.name}_new({', '.join(b_params)}) -> i32{needs_clause} {{"
            )
            lines.extend(
                _emit_blood_wrapped_call(
                    call_target=ctor.blood_path,
                    params=ctor.params,
                    ret=ctor.return_type,
                    fails=ctor.fails,
                    needs=ctor.needs,
                    err_map=err_map,
                )
            )
            lines.append("}")
            lines.append("")

        drop_sym = _c_cls_drop_symbol(cls)
        lines.append(f'@export("{drop_sym}")')
        lines.append(f"pub fn bpy_cls_{cls.name}_drop(handle: u64) -> bool {{")
        lines.append(f"    std.hot.try_box_drop<{btype}>(handle)")
        lines.append("}")
        lines.append("")

        for m in cls.methods:
            sym = _c_cls_method_symbol(cls, m)
            needs_mem = _needs_mem_service_ret(m.return_type) or any(
                err_map[e][1].fields for e in m.fails
            )
            b_params = ([] if m.is_static else ["handle: u64"]) + _emit_blood_param_decls(m.params)
            b_params.extend(_emit_blood_ret_out_params(m.return_type, bool(m.fails)))
            needs_clause = " needs { BpyMem }" if needs_mem else ""

            lines.append(f'@export("{sym}")')
            lines.append(
                f"pub fn bpy_cls_{cls.name}_{m.py_name}({', '.join(b_params)}) -> i32{needs_clause} {{"
            )
            lines.extend(
                _emit_blood_wrapped_call(
                    call_target=m.blood_path,
                    params=m.params,
                    ret=m.return_type,
                    fails=m.fails,
                    needs=m.needs,
                    err_map=err_map,
                    receiver=None if m.is_static else (btype, "handle", m.mutates),
                )
            )
            lines.append("}")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. CPython C Bridge generation (`_bridge.c`, per-module state, kwargs, abi3/3.14t)
# ---------------------------------------------------------------------------

_COMMON_C_HELPERS = r"""
/* --- Kwargs binding helpers (zero overhead on positional METH_FASTCALL calls) --- */

static int bpy_bind_fastcall(
    const char *fn_name,
    const char *const *param_names,
    Py_ssize_t expected,
    PyObject *const *args,
    Py_ssize_t nargs,
    PyObject *kwnames,
    PyObject **bound
) {
    if (__builtin_expect(kwnames == NULL, 1)) {
        if (__builtin_expect(nargs != expected, 0)) {
            PyErr_Format(PyExc_TypeError, "%s() takes exactly %zd argument(s) (%zd given)", fn_name, expected, nargs);
            return -1;
        }
        for (Py_ssize_t i = 0; i < expected; i++) bound[i] = args[i];
        return 0;
    }
    Py_ssize_t nkw = PyTuple_Size(kwnames);
    if (nargs > expected) {
        PyErr_Format(PyExc_TypeError, "%s() takes %zd positional argument(s) but %zd were given", fn_name, expected, nargs);
        return -1;
    }
    for (Py_ssize_t i = 0; i < expected; i++) bound[i] = NULL;
    for (Py_ssize_t i = 0; i < nargs; i++) bound[i] = args[i];
    for (Py_ssize_t j = 0; j < nkw; j++) {
        PyObject *k = PyTuple_GetItem(kwnames, j);
        Py_ssize_t idx = -1;
        for (Py_ssize_t i = 0; i < expected; i++) {
            if (PyUnicode_CompareWithASCIIString(k, param_names[i]) == 0) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument %R", fn_name, k);
            return -1;
        }
        if (bound[idx] != NULL) {
            PyErr_Format(PyExc_TypeError, "%s() got multiple values for argument '%s'", fn_name, param_names[idx]);
            return -1;
        }
        bound[idx] = args[nargs + j];
    }
    for (Py_ssize_t i = 0; i < expected; i++) {
        if (bound[i] == NULL) {
            PyErr_Format(PyExc_TypeError, "%s() missing required argument: '%s'", fn_name, param_names[i]);
            return -1;
        }
    }
    return 0;
}

static int bpy_bind_tuple_kwds(
    const char *fn_name,
    const char *const *param_names,
    Py_ssize_t expected,
    PyObject *args,
    PyObject *kwds,
    PyObject **bound
) {
    Py_ssize_t nargs = PyTuple_Size(args);
    if (kwds == NULL || PyDict_Size(kwds) == 0) {
        if (nargs != expected) {
            PyErr_Format(PyExc_TypeError, "%s() takes exactly %zd argument(s) (%zd given)", fn_name, expected, nargs);
            return -1;
        }
        for (Py_ssize_t i = 0; i < expected; i++) bound[i] = PyTuple_GetItem(args, i);
        return 0;
    }
    if (nargs > expected) {
        PyErr_Format(PyExc_TypeError, "%s() takes %zd positional argument(s) but %zd were given", fn_name, expected, nargs);
        return -1;
    }
    for (Py_ssize_t i = 0; i < expected; i++) bound[i] = NULL;
    for (Py_ssize_t i = 0; i < nargs; i++) bound[i] = PyTuple_GetItem(args, i);
    PyObject *k = NULL, *v = NULL;
    Py_ssize_t pos = 0;
    while (PyDict_Next(kwds, &pos, &k, &v)) {
        Py_ssize_t idx = -1;
        for (Py_ssize_t i = 0; i < expected; i++) {
            if (PyUnicode_CompareWithASCIIString(k, param_names[i]) == 0) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument %R", fn_name, k);
            return -1;
        }
        if (bound[idx] != NULL) {
            PyErr_Format(PyExc_TypeError, "%s() got multiple values for argument '%s'", fn_name, param_names[idx]);
            return -1;
        }
        bound[idx] = v;
    }
    for (Py_ssize_t i = 0; i < expected; i++) {
        if (bound[i] == NULL) {
            PyErr_Format(PyExc_TypeError, "%s() missing required argument: '%s'", fn_name, param_names[i]);
            return -1;
        }
    }
    return 0;
}

static int bpy_lock_handles(pthread_mutex_t **locks, size_t n) {
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i + 1; j < n; j++) {
            if (locks[i] == locks[j]) return -1;
        }
    }
    for (size_t i = 1; i < n; i++) {
        pthread_mutex_t *key = locks[i];
        size_t j = i;
        while (j > 0 && (uintptr_t)locks[j - 1] > (uintptr_t)key) {
            locks[j] = locks[j - 1];
            j--;
        }
        locks[j] = key;
    }
    for (size_t i = 0; i < n; i++) pthread_mutex_lock(locks[i]);
    return 0;
}

static void bpy_unlock_handles(pthread_mutex_t **locks, size_t n) {
    for (size_t i = n; i > 0; i--) pthread_mutex_unlock(locks[i - 1]);
}

/* --- Zero-copy typed buffer validation (PEP 3118) --- */

static int bpy_get_typed_buffer(
    PyObject *obj,
    Py_buffer *view,
    char expected_fmt,
    size_t expected_itemsize,
    int writable
) {
    if (expected_fmt == 'B' && expected_itemsize == 1) {
        int flags = writable ? PyBUF_WRITABLE : PyBUF_SIMPLE;
        return PyObject_GetBuffer(obj, view, flags);
    }
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) < 0) return -1;
    if (view->ndim != 1) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_ValueError, "Expected a 1D contiguous buffer");
        return -1;
    }
    if ((size_t)view->itemsize != expected_itemsize) {
        Py_ssize_t got = view->itemsize;
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError, "Buffer itemsize mismatch: expected %zu bytes, got %zd", expected_itemsize, got);
        return -1;
    }
    const char *fmt = view->format ? view->format : "B";
    if (fmt[0] == '@' || fmt[0] == '=' || fmt[0] == '<') fmt++;
    int ok = (fmt[0] == expected_fmt && fmt[1] == '\0');
    /* On LP64 platforms, array('l')/'L' are 8-byte signed/unsigned ints identical to 'q'/'Q'. */
    if (!ok && expected_itemsize == 8 && fmt[1] == '\0') {
        if (expected_fmt == 'q' && fmt[0] == 'l') ok = 1;
        if (expected_fmt == 'Q' && fmt[0] == 'L') ok = 1;
    }
    if (!ok) {
        PyErr_Format(PyExc_TypeError, "Buffer format mismatch: expected '%c', got '%s'", expected_fmt, view->format ? view->format : "B");
        PyBuffer_Release(view);
        return -1;
    }
    return 0;
}
"""

_PACK_C_HELPERS = r"""
/* --- Compact Blood bind.Pack wire codec (LEB128 varint + ZigZag + IEEE-754 LE) --- */

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} bpy_buf;

static void bpy_buf_free(bpy_buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static int bpy_buf_reserve(bpy_buf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap * 2 : 64;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *p = (uint8_t *)realloc(b->data, ncap);
    if (!p) {
        PyErr_NoMemory();
        return -1;
    }
    b->data = p;
    b->cap = ncap;
    return 0;
}

static int bpy_put_u8(bpy_buf *b, uint8_t v) {
    if (bpy_buf_reserve(b, 1) < 0) return -1;
    b->data[b->len++] = v;
    return 0;
}

static int bpy_put_bytes(bpy_buf *b, const void *src, size_t n) {
    if (!n) return 0;
    if (bpy_buf_reserve(b, n) < 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static inline int bpy_put_uvarint(bpy_buf *b, uint64_t v) {
    if (__builtin_expect(v < 0x80u && b->len < b->cap, 1)) {
        b->data[b->len++] = (uint8_t)v;
        return 0;
    }
    if (__builtin_expect(b->len + 10 > b->cap, 0)) {
        if (bpy_buf_reserve(b, 10) < 0) return -1;
    }
    uint8_t *p = b->data + b->len;
    while (v >= 0x80u) {
        *p++ = (uint8_t)((v & 0x7Fu) | 0x80u);
        v >>= 7;
    }
    *p++ = (uint8_t)v;
    b->len = (size_t)(p - b->data);
    return 0;
}

static inline int bpy_put_svarint(bpy_buf *b, int64_t v) {
    uint64_t zz = ((uint64_t)v << 1) ^ (uint64_t)(v >> 63);
    return bpy_put_uvarint(b, zz);
}

static int bpy_put_f32(bpy_buf *b, float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint8_t tmp[4] = {
        (uint8_t)(bits & 0xFFu),
        (uint8_t)((bits >> 8) & 0xFFu),
        (uint8_t)((bits >> 16) & 0xFFu),
        (uint8_t)((bits >> 24) & 0xFFu),
    };
    return bpy_put_bytes(b, tmp, 4);
}

static int bpy_put_f64(bpy_buf *b, double v) {
    uint64_t bits;
    memcpy(&bits, &v, 8);
    uint8_t tmp[8] = {
        (uint8_t)(bits & 0xFFu),
        (uint8_t)((bits >> 8) & 0xFFu),
        (uint8_t)((bits >> 16) & 0xFFu),
        (uint8_t)((bits >> 24) & 0xFFu),
        (uint8_t)((bits >> 32) & 0xFFu),
        (uint8_t)((bits >> 40) & 0xFFu),
        (uint8_t)((bits >> 48) & 0xFFu),
        (uint8_t)((bits >> 56) & 0xFFu),
    };
    return bpy_put_bytes(b, tmp, 8);
}

static int bpy_put_pystr(bpy_buf *b, PyObject *obj) {
    Py_ssize_t slen = 0;
    const char *sptr = PyUnicode_AsUTF8AndSize(obj, &slen);
    if (!sptr) return -1;
    if (bpy_put_uvarint(b, (uint64_t)slen) < 0) return -1;
    return bpy_put_bytes(b, sptr, (size_t)slen);
}

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
} bpy_rd;

static int bpy_get_u8(bpy_rd *r, uint8_t *out) {
    if (r->pos >= r->len) {
        PyErr_SetString(PyExc_ValueError, "Truncated bind.Pack stream");
        return -1;
    }
    *out = r->data[r->pos++];
    return 0;
}

static inline int bpy_get_uvarint(bpy_rd *r, uint64_t *out) {
    size_t pos = r->pos;
    size_t len = r->len;
    if (__builtin_expect(pos >= len, 0)) {
        PyErr_SetString(PyExc_ValueError, "Truncated bind.Pack stream");
        return -1;
    }
    const uint8_t *data = r->data;
    uint8_t b0 = data[pos++];
    if (__builtin_expect(b0 < 0x80u, 1)) {
        r->pos = pos;
        *out = (uint64_t)b0;
        return 0;
    }
    uint64_t acc = (uint64_t)(b0 & 0x7Fu);
    unsigned shift = 7;
    for (unsigned i = 1; i < 10; i++) {
        if (__builtin_expect(pos >= len, 0)) {
            PyErr_SetString(PyExc_ValueError, "Truncated bind.Pack stream");
            return -1;
        }
        uint8_t byte = data[pos++];
        acc |= (uint64_t)(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0) {
            r->pos = pos;
            *out = acc;
            return 0;
        }
        shift += 7;
    }
    PyErr_SetString(PyExc_ValueError, "Varint overflow in bind.Pack stream");
    return -1;
}

static inline int bpy_get_svarint(bpy_rd *r, int64_t *out) {
    uint64_t zz = 0;
    if (bpy_get_uvarint(r, &zz) < 0) return -1;
    *out = (int64_t)((zz >> 1) ^ (uint64_t)-(int64_t)(zz & 1u));
    return 0;
}

static int bpy_get_f32(bpy_rd *r, float *out) {
    if (r->len - r->pos < 4) {
        PyErr_SetString(PyExc_ValueError, "Truncated f32 in bind.Pack stream");
        return -1;
    }
    const uint8_t *p = r->data + r->pos;
    r->pos += 4;
    uint32_t bits = ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    memcpy(out, &bits, 4);
    return 0;
}

static int bpy_get_f64(bpy_rd *r, double *out) {
    if (r->len - r->pos < 8) {
        PyErr_SetString(PyExc_ValueError, "Truncated f64 in bind.Pack stream");
        return -1;
    }
    const uint8_t *p = r->data + r->pos;
    r->pos += 8;
    uint64_t bits = ((uint64_t)p[0])
                  | ((uint64_t)p[1] << 8)
                  | ((uint64_t)p[2] << 16)
                  | ((uint64_t)p[3] << 24)
                  | ((uint64_t)p[4] << 32)
                  | ((uint64_t)p[5] << 40)
                  | ((uint64_t)p[6] << 48)
                  | ((uint64_t)p[7] << 56);
    memcpy(out, &bits, 8);
    return 0;
}

static PyObject *bpy_get_pystr(bpy_rd *r) {
    uint64_t slen = 0;
    if (bpy_get_uvarint(r, &slen) < 0) return NULL;
    if (slen > r->len - r->pos) {
        PyErr_SetString(PyExc_ValueError, "Truncated str in bind.Pack stream");
        return NULL;
    }
    PyObject *s = PyUnicode_FromStringAndSize((const char *)(r->data + r->pos), (Py_ssize_t)slen);
    r->pos += (size_t)slen;
    return s;
}
"""


def _type_c_id(ty: TypeRef) -> str:
    if ty.kind == "scalar":
        return ty.name
    if ty.kind == "str":
        return "str"
    if ty.kind == "option":
        assert ty.inner is not None
        return f"opt_{_type_c_id(ty.inner)}"
    if ty.kind == "vec":
        assert ty.inner is not None
        return f"vec_{_type_c_id(ty.inner)}"
    if ty.kind == "map":
        assert ty.key is not None and ty.val is not None
        return f"map_{_type_c_id(ty.key)}_{_type_c_id(ty.val)}"
    if ty.kind == "set":
        assert ty.inner is not None
        return f"set_{_type_c_id(ty.inner)}"
    if ty.kind == "tuple":
        return "tup_" + "_".join(_type_c_id(e) for e in ty.elements)
    if ty.kind == "data_struct":
        return f"struct_{ty.name}"
    if ty.kind == "enum":
        return f"enum_{ty.name}"
    raise ValueError(f"Cannot pack type: {ty}")


def _collect_pack_types(spec: ModuleSpec) -> list[TypeRef]:
    ordered: list[TypeRef] = []
    seen: set[str] = set()
    ds_map = {ds.name: ds for ds in spec.data_structs}
    en_map = {en.name: en for en in spec.enums}

    def visit(ty: TypeRef) -> None:
        if ty.kind in ("slice", "mut_slice", "bytes_owned", "unit", "handle_class"):
            return
        if ty.is_optional_handle():
            return
        cid = _type_c_id(ty)
        if cid in seen:
            return
        if ty.kind in ("option", "vec", "set"):
            assert ty.inner is not None
            visit(ty.inner)
        elif ty.kind == "map":
            assert ty.key is not None and ty.val is not None
            visit(ty.key)
            visit(ty.val)
        elif ty.kind == "tuple":
            for e in ty.elements:
                visit(e)
        elif ty.kind == "data_struct":
            for f in ds_map[ty.name].fields:
                visit(f.ty)
        elif ty.kind == "enum":
            for v in en_map[ty.name].variants:
                for f in v.fields:
                    visit(f.ty)
        seen.add(cid)
        ordered.append(ty)

    for en in spec.enums:
        visit(TypeRef("enum", en.name, blood_path=en.blood_path))
    for ds in spec.data_structs:
        visit(TypeRef("data_struct", ds.name, blood_path=ds.blood_path))
    for err in spec.errors:
        for f in err.fields:
            visit(f.ty)
    for fn in spec.functions:
        for p in fn.params:
            if p.ty.uses_pack():
                visit(p.ty)
        if fn.return_type.uses_pack():
            visit(fn.return_type)
    for cls in spec.classes:
        if cls.constructor:
            for p in cls.constructor.params:
                if p.ty.uses_pack():
                    visit(p.ty)
        for m in cls.methods:
            for p in m.params:
                if p.ty.uses_pack():
                    visit(p.ty)
            if m.return_type.uses_pack():
                visit(m.return_type)
    return ordered


def _emit_pack_unpack_fns(
    ty: TypeRef,
    ds_map: dict[str, DataStructSpec],
    en_map: dict[str, EnumSpec],
) -> list[str]:
    cid = _type_c_id(ty)
    lines: list[str] = []

    # --- PACK: (bpy_state*, bpy_buf*, PyObject*) -> int ---
    lines.append(f"static int bpy_pack_{cid}(bpy_state *st, bpy_buf *b, PyObject *obj) {{")
    lines.append("    (void)st;")
    if ty.kind == "scalar":
        if ty.name == "bool":
            lines.append("    int v = PyObject_IsTrue(obj);")
            lines.append("    if (v < 0) return -1;")
            lines.append("    return bpy_put_u8(b, (uint8_t)(v ? 1 : 0));")
        elif ty.name == "u8":
            lines.append("    unsigned long long v = PyLong_AsUnsignedLongLong(obj);")
            lines.append("    if (v == (unsigned long long)-1 && PyErr_Occurred()) return -1;")
            lines.append('    if (v > UINT8_MAX) { PyErr_SetString(PyExc_OverflowError, "out of u8 range"); return -1; }')
            lines.append("    return bpy_put_u8(b, (uint8_t)v);")
        elif ty.name in ("u16", "u32", "u64"):
            lines.append("    unsigned long long v = PyLong_AsUnsignedLongLong(obj);")
            lines.append("    if (v == (unsigned long long)-1 && PyErr_Occurred()) return -1;")
            if ty.name == "u16":
                lines.append('    if (v > UINT16_MAX) { PyErr_SetString(PyExc_OverflowError, "out of u16 range"); return -1; }')
            elif ty.name == "u32":
                lines.append('    if (v > UINT32_MAX) { PyErr_SetString(PyExc_OverflowError, "out of u32 range"); return -1; }')
            lines.append("    return bpy_put_uvarint(b, (uint64_t)v);")
        elif ty.name in ("i8", "i16", "i32", "i64"):
            lines.append("    long long v = PyLong_AsLongLong(obj);")
            lines.append("    if (v == -1 && PyErr_Occurred()) return -1;")
            if ty.name == "i8":
                lines.append('    if (v < INT8_MIN || v > INT8_MAX) { PyErr_SetString(PyExc_OverflowError, "out of i8 range"); return -1; }')
            elif ty.name == "i16":
                lines.append('    if (v < INT16_MIN || v > INT16_MAX) { PyErr_SetString(PyExc_OverflowError, "out of i16 range"); return -1; }')
            elif ty.name == "i32":
                lines.append('    if (v < INT32_MIN || v > INT32_MAX) { PyErr_SetString(PyExc_OverflowError, "out of i32 range"); return -1; }')
            lines.append("    return bpy_put_svarint(b, (int64_t)v);")
        elif ty.name == "f32":
            lines.append("    double v = PyFloat_AsDouble(obj);")
            lines.append("    if (v == -1.0 && PyErr_Occurred()) return -1;")
            lines.append("    return bpy_put_f32(b, (float)v);")
        elif ty.name == "f64":
            lines.append("    double v = PyFloat_AsDouble(obj);")
            lines.append("    if (v == -1.0 && PyErr_Occurred()) return -1;")
            lines.append("    return bpy_put_f64(b, v);")
    elif ty.kind == "str":
        lines.append("    return bpy_put_pystr(b, obj);")
    elif ty.kind == "option":
        assert ty.inner is not None
        inner_cid = _type_c_id(ty.inner)
        lines.append("    if (obj == Py_None) return bpy_put_u8(b, 0);")
        lines.append("    if (bpy_put_u8(b, 1) < 0) return -1;")
        lines.append(f"    return bpy_pack_{inner_cid}(st, b, obj);")
    elif ty.kind in ("vec", "set"):
        assert ty.inner is not None
        inner_cid = _type_c_id(ty.inner)
        if ty.kind == "vec" and ty.inner.kind == "scalar" and ty.inner.name in _SLICE_FORMAT_SPEC:
            fmt_char, itemsize = _SLICE_FORMAT_SPEC[ty.inner.name]
            c_elem = _C_SCALAR_MAP[ty.inner.name]
            if ty.inner.name == "u8":
                buf_put = "if (bpy_put_bytes(b, raw, (size_t)n) < 0) { PyBuffer_Release(&view); return -1; }"
            elif ty.inner.name in ("u16", "u32", "u64"):
                buf_put = (
                    "for (size_t i = 0; i < (size_t)n; i++) "
                    "{ if (bpy_put_uvarint(b, (uint64_t)raw[i]) < 0) { PyBuffer_Release(&view); return -1; } }"
                )
            elif ty.inner.name in ("i8", "i16", "i32", "i64"):
                buf_put = (
                    "for (size_t i = 0; i < (size_t)n; i++) "
                    "{ if (bpy_put_svarint(b, (int64_t)raw[i]) < 0) { PyBuffer_Release(&view); return -1; } }"
                )
            elif ty.inner.name == "f32":
                buf_put = (
                    "for (size_t i = 0; i < (size_t)n; i++) "
                    "{ if (bpy_put_f32(b, raw[i]) < 0) { PyBuffer_Release(&view); return -1; } }"
                )
            else:
                buf_put = (
                    "for (size_t i = 0; i < (size_t)n; i++) "
                    "{ if (bpy_put_f64(b, raw[i]) < 0) { PyBuffer_Release(&view); return -1; } }"
                )
            lines += [
                "    if (PyList_Check(obj)) {",
                "        Py_ssize_t n = PyList_Size(obj);",
                "        if (bpy_put_uvarint(b, (uint64_t)n) < 0) return -1;",
                "        for (Py_ssize_t i = 0; i < n; i++) {",
                f"            if (bpy_pack_{inner_cid}(st, b, PyList_GetItem(obj, i)) < 0) return -1;",
                "        }",
                "        return 0;",
                "    }",
                "    if (PyTuple_Check(obj)) {",
                "        Py_ssize_t n = PyTuple_Size(obj);",
                "        if (bpy_put_uvarint(b, (uint64_t)n) < 0) return -1;",
                "        for (Py_ssize_t i = 0; i < n; i++) {",
                f"            if (bpy_pack_{inner_cid}(st, b, PyTuple_GetItem(obj, i)) < 0) return -1;",
                "        }",
                "        return 0;",
                "    }",
                "    {",
                "        Py_buffer view;",
                f"        if (bpy_get_typed_buffer(obj, &view, '{fmt_char}', {itemsize}, 0) == 0) {{",
                f"            size_t n = (size_t)(view.len / {itemsize});",
                f"            const {c_elem} *raw = (const {c_elem} *)view.buf;",
                "            if (bpy_put_uvarint(b, (uint64_t)n) < 0) { PyBuffer_Release(&view); return -1; }",
                f"            {buf_put}",
                "            PyBuffer_Release(&view);",
                "            return 0;",
                "        }",
                "        PyErr_Clear();",
                "    }",
                "    PyObject *tup = PySequence_Tuple(obj);",
                "    if (!tup) return -1;",
                "    Py_ssize_t n = PyTuple_Size(tup);",
                "    if (bpy_put_uvarint(b, (uint64_t)n) < 0) { Py_DECREF(tup); return -1; }",
                "    for (Py_ssize_t i = 0; i < n; i++) {",
                f"        if (bpy_pack_{inner_cid}(st, b, PyTuple_GetItem(tup, i)) < 0) {{ Py_DECREF(tup); return -1; }}",
                "    }",
                "    Py_DECREF(tup);",
                "    return 0;",
            ]
        else:
            lines += [
                "    if (PyList_Check(obj)) {",
                "        Py_ssize_t n = PyList_Size(obj);",
                "        if (bpy_put_uvarint(b, (uint64_t)n) < 0) return -1;",
                "        for (Py_ssize_t i = 0; i < n; i++) {",
                f"            if (bpy_pack_{inner_cid}(st, b, PyList_GetItem(obj, i)) < 0) return -1;",
                "        }",
                "        return 0;",
                "    }",
                "    if (PyTuple_Check(obj)) {",
                "        Py_ssize_t n = PyTuple_Size(obj);",
                "        if (bpy_put_uvarint(b, (uint64_t)n) < 0) return -1;",
                "        for (Py_ssize_t i = 0; i < n; i++) {",
                f"            if (bpy_pack_{inner_cid}(st, b, PyTuple_GetItem(obj, i)) < 0) return -1;",
                "        }",
                "        return 0;",
                "    }",
                "    PyObject *tup = PySequence_Tuple(obj);",
                "    if (!tup) return -1;",
                "    Py_ssize_t n = PyTuple_Size(tup);",
                "    if (bpy_put_uvarint(b, (uint64_t)n) < 0) { Py_DECREF(tup); return -1; }",
                "    for (Py_ssize_t i = 0; i < n; i++) {",
                f"        if (bpy_pack_{inner_cid}(st, b, PyTuple_GetItem(tup, i)) < 0) {{ Py_DECREF(tup); return -1; }}",
                "    }",
                "    Py_DECREF(tup);",
                "    return 0;",
            ]
    elif ty.kind == "map":
        assert ty.key is not None and ty.val is not None
        kcid = _type_c_id(ty.key)
        vcid = _type_c_id(ty.val)
        lines += [
            "    if (!PyDict_Check(obj)) {",
            '        PyErr_SetString(PyExc_TypeError, "Expected dict");',
            "        return -1;",
            "    }",
            "    Py_ssize_t n = PyDict_Size(obj);",
            "    if (bpy_put_uvarint(b, (uint64_t)n) < 0) return -1;",
            "    PyObject *k = NULL, *v = NULL;",
            "    Py_ssize_t pos = 0;",
            "    while (PyDict_Next(obj, &pos, &k, &v)) {",
            f"        if (bpy_pack_{kcid}(st, b, k) < 0) return -1;",
            f"        if (bpy_pack_{vcid}(st, b, v) < 0) return -1;",
            "    }",
            "    return 0;",
        ]
    elif ty.kind == "tuple":
        arity = len(ty.elements)
        lines += [
            "    PyObject *tup = PyTuple_Check(obj) ? Py_NewRef(obj) : PySequence_Tuple(obj);",
            "    if (!tup) return -1;",
            f"    if (PyTuple_Size(tup) != {arity}) {{",
            "        Py_DECREF(tup);",
            f'        PyErr_Format(PyExc_ValueError, "Expected tuple of length {arity}");',
            "        return -1;",
            "    }",
        ]
        for idx, elem in enumerate(ty.elements):
            lines.append(
                f"    if (bpy_pack_{_type_c_id(elem)}(st, b, PyTuple_GetItem(tup, {idx})) < 0) {{ Py_DECREF(tup); return -1; }}"
            )
        lines.append("    Py_DECREF(tup);")
        lines.append("    return 0;")
    elif ty.kind == "data_struct":
        ds = ds_map[ty.name]
        lines.append(f"    if (PyObject_TypeCheck(obj, (PyTypeObject *)st->type_{ds.name})) {{")
        lines.append(f"        PyBlood_{ds.name} *s = (PyBlood_{ds.name} *)obj;")
        for f in ds.fields:
            lines.append(f"        if (bpy_pack_{_type_c_id(f.ty)}(st, b, s->f_{f.name}) < 0) return -1;")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append("    if (PyDict_Check(obj)) {")
        for f in ds.fields:
            lines.append(f'        PyObject *v_{f.name} = PyDict_GetItemString(obj, "{f.name}");')
            lines.append(
                f'        if (!v_{f.name}) {{ PyErr_SetString(PyExc_KeyError, "{f.name}"); return -1; }}'
            )
            lines.append(f"        if (bpy_pack_{_type_c_id(f.ty)}(st, b, v_{f.name}) < 0) return -1;")
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f'    PyErr_SetString(PyExc_TypeError, "Expected {ds.name} or dict");')
        lines.append("    return -1;")
    elif ty.kind == "enum":
        en = en_map[ty.name]
        if en.is_unit_only:
            lines.append(f"    if (!PyObject_TypeCheck(obj, (PyTypeObject *)st->type_{en.name})) {{")
            lines.append(f'        PyErr_SetString(PyExc_TypeError, "Expected {en.name}");')
            lines.append("        return -1;")
            lines.append("    }")
            lines.append(f"    return bpy_put_uvarint(b, (uint64_t)((PyBlood_{en.name} *)obj)->tag);")
        else:
            for v in en.variants:
                lines.append(
                    f"    if (PyObject_TypeCheck(obj, (PyTypeObject *)st->type_{en.name}_{v.name})) {{"
                )
                lines.append(f"        if (bpy_put_uvarint(b, {v.tag}u) < 0) return -1;")
                if v.fields:
                    lines.append(f"        PyBlood_{en.name}_{v.name} *s = (PyBlood_{en.name}_{v.name} *)obj;")
                    for f in v.fields:
                        lines.append(
                            f"        if (bpy_pack_{_type_c_id(f.ty)}(st, b, s->f_{f.name}) < 0) return -1;"
                        )
                lines.append("        return 0;")
                lines.append("    }")
            lines.append(f'    PyErr_SetString(PyExc_TypeError, "Expected {en.name} variant");')
            lines.append("    return -1;")
    lines.append("}")
    lines.append("")

    # --- UNPACK: (bpy_state*, bpy_rd*) -> PyObject* ---
    lines.append(f"static PyObject *bpy_unpack_{cid}(bpy_state *st, bpy_rd *r) {{")
    lines.append("    (void)st;")
    if ty.kind == "scalar":
        if ty.name == "bool":
            lines.append("    uint8_t v = 0; if (bpy_get_u8(r, &v) < 0) return NULL;")
            lines.append("    return PyBool_FromLong(v ? 1 : 0);")
        elif ty.name == "u8":
            lines.append("    uint8_t v = 0; if (bpy_get_u8(r, &v) < 0) return NULL;")
            lines.append("    return PyLong_FromUnsignedLong((unsigned long)v);")
        elif ty.name in ("u16", "u32", "u64"):
            lines.append("    uint64_t v = 0; if (bpy_get_uvarint(r, &v) < 0) return NULL;")
            lines.append("    return PyLong_FromUnsignedLongLong((unsigned long long)v);")
        elif ty.name in ("i8", "i16", "i32", "i64"):
            lines.append("    int64_t v = 0; if (bpy_get_svarint(r, &v) < 0) return NULL;")
            lines.append("    return PyLong_FromLongLong((long long)v);")
        elif ty.name == "f32":
            lines.append("    float v = 0.0f; if (bpy_get_f32(r, &v) < 0) return NULL;")
            lines.append("    return PyFloat_FromDouble((double)v);")
        elif ty.name == "f64":
            lines.append("    double v = 0.0; if (bpy_get_f64(r, &v) < 0) return NULL;")
            lines.append("    return PyFloat_FromDouble(v);")
    elif ty.kind == "str":
        lines.append("    return bpy_get_pystr(r);")
    elif ty.kind == "option":
        assert ty.inner is not None
        inner_cid = _type_c_id(ty.inner)
        lines.append("    uint8_t tag = 0; if (bpy_get_u8(r, &tag) < 0) return NULL;")
        lines.append("    if (tag == 0) return Py_NewRef(Py_None);")
        lines.append(f"    return bpy_unpack_{inner_cid}(st, r);")
    elif ty.kind == "vec":
        assert ty.inner is not None
        inner_cid = _type_c_id(ty.inner)
        lines += [
            "    uint64_t n = 0; if (bpy_get_uvarint(r, &n) < 0) return NULL;",
            "    PyObject *lst = PyList_New((Py_ssize_t)n);",
            "    if (!lst) return NULL;",
            "    for (uint64_t i = 0; i < n; i++) {",
            f"        PyObject *item = bpy_unpack_{inner_cid}(st, r);",
            "        if (!item) { Py_DECREF(lst); return NULL; }",
            "        PyList_SetItem(lst, (Py_ssize_t)i, item);",
            "    }",
            "    return lst;",
        ]
    elif ty.kind == "set":
        assert ty.inner is not None
        inner_cid = _type_c_id(ty.inner)
        lines += [
            "    uint64_t n = 0; if (bpy_get_uvarint(r, &n) < 0) return NULL;",
            "    PyObject *s = PySet_New(NULL);",
            "    if (!s) return NULL;",
            "    for (uint64_t i = 0; i < n; i++) {",
            f"        PyObject *item = bpy_unpack_{inner_cid}(st, r);",
            "        if (!item) { Py_DECREF(s); return NULL; }",
            "        int rc = PySet_Add(s, item); Py_DECREF(item);",
            "        if (rc < 0) { Py_DECREF(s); return NULL; }",
            "    }",
            "    return s;",
        ]
    elif ty.kind == "map":
        assert ty.key is not None and ty.val is not None
        kcid = _type_c_id(ty.key)
        vcid = _type_c_id(ty.val)
        lines += [
            "    uint64_t n = 0; if (bpy_get_uvarint(r, &n) < 0) return NULL;",
            "    PyObject *d = PyDict_New();",
            "    if (!d) return NULL;",
            "    for (uint64_t i = 0; i < n; i++) {",
            f"        PyObject *k = bpy_unpack_{kcid}(st, r);",
            "        if (!k) { Py_DECREF(d); return NULL; }",
            f"        PyObject *v = bpy_unpack_{vcid}(st, r);",
            "        if (!v) { Py_DECREF(k); Py_DECREF(d); return NULL; }",
            "        int rc = PyDict_SetItem(d, k, v); Py_DECREF(k); Py_DECREF(v);",
            "        if (rc < 0) { Py_DECREF(d); return NULL; }",
            "    }",
            "    return d;",
        ]
    elif ty.kind == "tuple":
        arity = len(ty.elements)
        lines.append(f"    PyObject *tup = PyTuple_New({arity});")
        lines.append("    if (!tup) return NULL;")
        for idx, elem in enumerate(ty.elements):
            lines.append(f"    PyObject *e{idx} = bpy_unpack_{_type_c_id(elem)}(st, r);")
            lines.append(f"    if (!e{idx}) {{ Py_DECREF(tup); return NULL; }}")
            lines.append(f"    PyTuple_SetItem(tup, {idx}, e{idx});")
        lines.append("    return tup;")
    elif ty.kind == "data_struct":
        ds = ds_map[ty.name]
        lines.append(
            f"    PyBlood_{ds.name} *obj = (PyBlood_{ds.name} *)PyType_GenericAlloc((PyTypeObject *)st->type_{ds.name}, 0);"
        )
        lines.append("    if (!obj) return NULL;")
        for f in ds.fields:
            lines.append(f"    obj->f_{f.name} = bpy_unpack_{_type_c_id(f.ty)}(st, r);")
            lines.append(f"    if (!obj->f_{f.name}) {{ Py_DECREF(obj); return NULL; }}")
        lines.append("    return (PyObject *)obj;")
    elif ty.kind == "enum":
        en = en_map[ty.name]
        lines.append("    uint64_t tag = 0; if (bpy_get_uvarint(r, &tag) < 0) return NULL;")
        if en.is_unit_only:
            lines.append("    switch (tag) {")
            for v in en.variants:
                lines.append(f"        case {v.tag}: return Py_NewRef(st->enum_{en.name}_{v.name});")
            lines.append(
                f'        default: PyErr_Format(PyExc_ValueError, "Invalid {en.name} tag: %llu", (unsigned long long)tag); return NULL;'
            )
            lines.append("    }")
        else:
            lines.append("    switch (tag) {")
            for v in en.variants:
                lines.append(f"        case {v.tag}: {{")
                lines.append(
                    f"            PyBlood_{en.name}_{v.name} *obj = (PyBlood_{en.name}_{v.name} *)PyType_GenericAlloc((PyTypeObject *)st->type_{en.name}_{v.name}, 0);"
                )
                lines.append("            if (!obj) return NULL;")
                for f in v.fields:
                    lines.append(f"            obj->f_{f.name} = bpy_unpack_{_type_c_id(f.ty)}(st, r);")
                    lines.append(f"            if (!obj->f_{f.name}) {{ Py_DECREF(obj); return NULL; }}")
                lines.append("            return (PyObject *)obj;")
                lines.append("        }")
            lines.append(
                f'        default: PyErr_Format(PyExc_ValueError, "Invalid {en.name} tag: %llu", (unsigned long long)tag); return NULL;'
            )
            lines.append("    }")
    lines.append("}")
    lines.append("")
    return lines


def _emit_value_record_type(
    c_prefix: str,
    py_qualname: str,
    display_name: str,
    fields: list[FieldSpec],
    doc: str,
    *,
    include_to_dict: bool,
) -> list[str]:
    """Emit a Limited-ABI PyType_Spec for a value record (data struct or payload enum variant)."""
    nfields = len(fields)
    lines: list[str] = [
        f"typedef struct {{",
        "    PyObject_HEAD",
    ]
    for f in fields:
        lines.append(f"    PyObject *f_{f.name};")
    lines.append(f"}} PyBlood_{c_prefix};")
    lines.append("")

    # dealloc
    lines += [
        f"static void {c_prefix}_dealloc(PyObject *self_obj) {{",
    ]
    if fields:
        lines.append(f"    PyBlood_{c_prefix} *self = (PyBlood_{c_prefix} *)self_obj;")
        for f in fields:
            lines.append(f"    Py_XDECREF(self->f_{f.name});")
    lines += [
        "    PyTypeObject *tp = Py_TYPE(self_obj);",
        "    ((freefunc)PyType_GetSlot(tp, Py_tp_free))(self_obj);",
        "    Py_DECREF(tp);",
        "}",
        "",
    ]

    # tp_new (supports positional AND keyword arguments!)
    if nfields > 0:
        pnames = ", ".join(_c_string_literal(f.name) for f in fields)
        lines.append(f"static const char *const {c_prefix}_pnames[{nfields}] = {{{pnames}}};")
    lines += [
        f"static PyObject *{c_prefix}_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {{",
    ]
    if nfields > 0:
        lines.append(f"    PyObject *bound[{nfields}];")
        lines.append(
            f'    if (bpy_bind_tuple_kwds("{display_name}", {c_prefix}_pnames, {nfields}, args, kwds, bound) < 0) return NULL;'
        )
    else:
        lines.append(
            f'    if (bpy_bind_tuple_kwds("{display_name}", NULL, 0, args, kwds, NULL) < 0) return NULL;'
        )
    lines += [
        f"    PyBlood_{c_prefix} *obj = (PyBlood_{c_prefix} *)PyType_GenericAlloc(type, 0);",
        "    if (!obj) return NULL;",
    ]
    for idx, f in enumerate(fields):
        lines.append(f"    obj->f_{f.name} = Py_NewRef(bound[{idx}]);")
    lines += [
        "    return (PyObject *)obj;",
        "}",
        "",
    ]

    # Getters
    if fields:
        for f in fields:
            lines += [
                f"static PyObject *{c_prefix}_get_{f.name}(PyObject *self_obj, void *closure) {{",
                "    (void)closure;",
                f"    return Py_NewRef(((PyBlood_{c_prefix} *)self_obj)->f_{f.name});",
                "}",
            ]
        lines.append(f"static PyGetSetDef {c_prefix}_getset[] = {{")
        for f in fields:
            lines.append(f'    {{"{f.name}", {c_prefix}_get_{f.name}, NULL, NULL, NULL}},')
        lines.append("    {NULL, NULL, NULL, NULL, NULL}")
        lines.append("};")
        lines.append("")

    # to_dict
    if include_to_dict:
        lines += [
            f"static PyObject *{c_prefix}_to_dict(PyObject *self_obj, PyObject *Py_UNUSED(ignored)) {{",
            f"    PyBlood_{c_prefix} *self = (PyBlood_{c_prefix} *)self_obj;",
            "    PyObject *d = PyDict_New();",
            "    if (!d) return NULL;",
        ]
        for f in fields:
            lines.append(
                f'    if (PyDict_SetItemString(d, "{f.name}", self->f_{f.name}) < 0) {{ Py_DECREF(d); return NULL; }}'
            )
        lines += [
            "    return d;",
            "}",
            f"static PyMethodDef {c_prefix}_methods[] = {{",
            f'    {{"to_dict", {c_prefix}_to_dict, METH_NOARGS, "Convert {display_name} to a Python dict."}},',
            "    {NULL, NULL, 0, NULL}",
            "};",
            "",
        ]

    # repr
    if fields:
        fmt_parts = ", ".join(f"{f.name}=%R" for f in fields)
        val_parts = ", ".join(f"self->f_{f.name}" for f in fields)
        lines += [
            f"static PyObject *{c_prefix}_repr(PyObject *self_obj) {{",
            f"    PyBlood_{c_prefix} *self = (PyBlood_{c_prefix} *)self_obj;",
            f'    return PyUnicode_FromFormat("{display_name}({fmt_parts})", {val_parts});',
            "}",
            "",
        ]
    else:
        lines += [
            f"static PyObject *{c_prefix}_repr(PyObject *self_obj) {{",
            "    (void)self_obj;",
            f'    return PyUnicode_FromString("{display_name}()");',
            "}",
            "",
        ]

    # richcompare
    lines += [
        f"static PyObject *{c_prefix}_richcompare(PyObject *self_obj, PyObject *other_obj, int op) {{",
        "    if (op != Py_EQ && op != Py_NE) return Py_NewRef(Py_NotImplemented);",
        "    if (Py_TYPE(self_obj) != Py_TYPE(other_obj)) return PyBool_FromLong(op == Py_NE);",
    ]
    if fields:
        lines += [
            f"    PyBlood_{c_prefix} *a = (PyBlood_{c_prefix} *)self_obj;",
            f"    PyBlood_{c_prefix} *b = (PyBlood_{c_prefix} *)other_obj;",
            "    int eq = 1;",
        ]
        for f in fields:
            lines += [
                "    if (eq) {",
                f"        int r = PyObject_RichCompareBool(a->f_{f.name}, b->f_{f.name}, Py_EQ);",
                "        if (r < 0) return NULL;",
                "        eq = r;",
                "    }",
            ]
        lines.append("    return PyBool_FromLong(op == Py_EQ ? eq : !eq);")
    else:
        lines.append("    return PyBool_FromLong(op == Py_EQ);")
    lines += ["}", ""]

    # hash (value-type semantics matching richcompare; raises TypeError if any field is unhashable)
    lines += [
        f"static Py_hash_t {c_prefix}_hash(PyObject *self_obj) {{",
        "    Py_uhash_t h = (Py_uhash_t)(uintptr_t)Py_TYPE(self_obj) * 0x9E3779B97F4A7C15ULL;",
    ]
    if fields:
        lines.append(f"    PyBlood_{c_prefix} *self = (PyBlood_{c_prefix} *)self_obj;")
        for f in fields:
            lines += [
                f"    Py_hash_t fh_{f.name} = PyObject_Hash(self->f_{f.name});",
                f"    if (fh_{f.name} == -1) return -1;",
                f"    h ^= (Py_uhash_t)fh_{f.name} + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);",
            ]
    lines += [
        "    Py_hash_t res = (Py_hash_t)h;",
        "    return res == -1 ? -2 : res;",
        "}",
        "",
        # slots & spec
        f"static PyType_Slot {c_prefix}_slots[] = {{",
        f"    {{Py_tp_dealloc, (void *){c_prefix}_dealloc}},",
        f"    {{Py_tp_new, (void *){c_prefix}_new}},",
        f"    {{Py_tp_repr, (void *){c_prefix}_repr}},",
        f"    {{Py_tp_hash, (void *){c_prefix}_hash}},",
        f"    {{Py_tp_richcompare, (void *){c_prefix}_richcompare}},",
    ]
    if fields:
        lines.append(f"    {{Py_tp_getset, (void *){c_prefix}_getset}},")
    if include_to_dict:
        lines.append(f"    {{Py_tp_methods, (void *){c_prefix}_methods}},")
    if doc:
        lines.append(f"    {{Py_tp_doc, (void *){_c_string_literal(doc)}}},")
    lines += [
        "    {0, NULL}",
        "};",
        f"static PyType_Spec {c_prefix}_spec = {{",
        f'    .name = "{py_qualname}",',
        f"    .basicsize = (int)sizeof(PyBlood_{c_prefix}),",
        "    .itemsize = 0,",
        "    .flags = Py_TPFLAGS_DEFAULT,",
        f"    .slots = {c_prefix}_slots,",
        "};",
        "",
    ]
    return lines


def _emit_enum_types(en: EnumSpec, py_module: str) -> list[str]:
    lines: list[str] = [f"/* --- Enum: {en.name} --- */"]
    if en.is_unit_only:
        vnames = ", ".join(_c_string_literal(f"{en.name}.{v.name}") for v in en.variants)
        lines += [
            "typedef struct {",
            "    PyObject_HEAD",
            "    int32_t tag;",
            f"}} PyBlood_{en.name};",
            f"static const char *const enum_{en.name}_names[{len(en.variants)}] = {{{vnames}}};",
            f"static void enum_{en.name}_dealloc(PyObject *self_obj) {{",
            "    PyTypeObject *tp = Py_TYPE(self_obj);",
            "    ((freefunc)PyType_GetSlot(tp, Py_tp_free))(self_obj);",
            "    Py_DECREF(tp);",
            "}",
            f"static PyObject *enum_{en.name}_repr(PyObject *self_obj) {{",
            f"    int32_t t = ((PyBlood_{en.name} *)self_obj)->tag;",
            f"    return PyUnicode_FromString((t >= 0 && t < {len(en.variants)}) ? enum_{en.name}_names[t] : \"{en.name}.?\");",
            "}",
            f"static Py_hash_t enum_{en.name}_hash(PyObject *self_obj) {{",
            f"    return (Py_hash_t)(((PyBlood_{en.name} *)self_obj)->tag + 1);",
            "}",
            f"static PyObject *enum_{en.name}_richcompare(PyObject *a, PyObject *b, int op) {{",
            "    if (op != Py_EQ && op != Py_NE) return Py_NewRef(Py_NotImplemented);",
            "    if (Py_TYPE(a) != Py_TYPE(b)) return PyBool_FromLong(op == Py_NE);",
            f"    int eq = ((PyBlood_{en.name} *)a)->tag == ((PyBlood_{en.name} *)b)->tag;",
            "    return PyBool_FromLong(op == Py_EQ ? eq : !eq);",
            "}",
            f"static PyType_Slot enum_{en.name}_slots[] = {{",
            f"    {{Py_tp_dealloc, (void *)enum_{en.name}_dealloc}},",
            f"    {{Py_tp_repr, (void *)enum_{en.name}_repr}},",
            f"    {{Py_tp_hash, (void *)enum_{en.name}_hash}},",
            f"    {{Py_tp_richcompare, (void *)enum_{en.name}_richcompare}},",
        ]
        if en.doc:
            lines.append(f"    {{Py_tp_doc, (void *){_c_string_literal(en.doc)}}},")
        lines += [
            "    {0, NULL}",
            "};",
            f"static PyType_Spec enum_{en.name}_spec = {{",
            f'    .name = "{py_module}.{en.name}",',
            f"    .basicsize = (int)sizeof(PyBlood_{en.name}),",
            "    .itemsize = 0,",
            "    .flags = Py_TPFLAGS_DEFAULT,",
            f"    .slots = enum_{en.name}_slots,",
            "};",
            "",
        ]
        return lines

    # Payload enum: abstract base class + one subclass per variant.
    lines += [
        f"static PyType_Slot enum_{en.name}_base_slots[] = {{",
    ]
    if en.doc:
        lines.append(f"    {{Py_tp_doc, (void *){_c_string_literal(en.doc)}}},")
    lines += [
        "    {0, NULL}",
        "};",
        f"static PyType_Spec enum_{en.name}_base_spec = {{",
        f'    .name = "{py_module}.{en.name}",',
        "    .basicsize = (int)sizeof(PyObject),",
        "    .itemsize = 0,",
        "    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,",
        f"    .slots = enum_{en.name}_base_slots,",
        "};",
        "",
    ]
    for v in en.variants:
        lines.extend(
            _emit_value_record_type(
                c_prefix=f"{en.name}_{v.name}",
                py_qualname=f"{py_module}.{en.name}.{v.name}",
                display_name=f"{en.name}.{v.name}",
                fields=v.fields,
                doc="",
                include_to_dict=False,
            )
        )
    return lines


def _emit_c_arg_decls_and_parse(
    params: list[ParamSpec],
    cleanup: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Parse from `bound[i]` into C args, returning (pre_decls, parse, c_args, handle_obj_vars)."""
    pre_decls: list[str] = []
    parse: list[str] = []
    c_args: list[str] = []
    handle_obj_vars: list[str] = []

    for idx, p in enumerate(params):
        arg = f"bound[{idx}]"
        ty = p.ty
        if ty.kind in ("slice", "mut_slice"):
            assert ty.inner is not None
            fmt_char, itemsize = _SLICE_FORMAT_SPEC[ty.inner.name]
            writable = 1 if ty.kind == "mut_slice" else 0
            c_elem = _C_SCALAR_MAP[ty.inner.name]
            const_qual = "" if writable else "const "
            pre_decls.append(f"    Py_buffer {p.name}_buf;")
            pre_decls.append(f"    int {p.name}_buf_ok = 0;")
            parse.append(
                f"    if (bpy_get_typed_buffer({arg}, &{p.name}_buf, '{fmt_char}', {itemsize}, {writable}) < 0) goto cleanup;"
            )
            parse.append(f"    {p.name}_buf_ok = 1;")
            cleanup.append(f"    if ({p.name}_buf_ok) PyBuffer_Release(&{p.name}_buf);")
            c_args.extend(
                [
                    f"({const_qual}{c_elem} *){p.name}_buf.buf",
                    f"(size_t)({p.name}_buf.len / {itemsize})",
                ]
            )
        elif ty.uses_pack():
            cid = _type_c_id(ty)
            pre_decls.append(f"    bpy_buf {p.name}_pack = {{NULL, 0, 0}};")
            parse.append(f"    if (bpy_pack_{cid}(st, &{p.name}_pack, {arg}) < 0) goto cleanup;")
            cleanup.append(f"    bpy_buf_free(&{p.name}_pack);")
            c_args.extend([f"(const uint8_t *){p.name}_pack.data", f"(size_t){p.name}_pack.len"])
        elif ty.kind == "handle_class":
            hvar = f"{p.name}_hobj"
            parse.append(f"    if (!PyObject_TypeCheck({arg}, (PyTypeObject *)st->type_{ty.name})) {{")
            parse.append(f'        PyErr_SetString(PyExc_TypeError, "{p.name} must be a {ty.name}");')
            parse.append("        goto cleanup;")
            parse.append("    }")
            parse.append(f"    PyBlood_{ty.name} *{hvar} = (PyBlood_{ty.name} *){arg};")
            handle_obj_vars.append(hvar)
            c_args.append(f"{hvar}->handle")
        elif ty.kind == "str":
            parse.append(f"    Py_ssize_t {p.name}_len = 0;")
            parse.append(f"    const char *{p.name}_ptr = PyUnicode_AsUTF8AndSize({arg}, &{p.name}_len);")
            parse.append(f"    if (!{p.name}_ptr) goto cleanup;")
            c_args.extend([f"(const uint8_t *){p.name}_ptr", f"(size_t){p.name}_len"])
        elif ty.kind in ("scalar", "refined"):
            btype = ty.inner.name if ty.kind == "refined" and ty.inner is not None else ty.name
            if btype in ("i8", "i16", "i32", "i64"):
                parse.append(f"    long long _{p.name}_ll = PyLong_AsLongLong({arg});")
                parse.append(f"    if (_{p.name}_ll == -1 && PyErr_Occurred()) goto cleanup;")
                if btype == "i8":
                    parse.append(
                        f'    if (_{p.name}_ll < INT8_MIN || _{p.name}_ll > INT8_MAX) {{ PyErr_SetString(PyExc_OverflowError, "{p.name} out of i8 range"); goto cleanup; }}'
                    )
                elif btype == "i16":
                    parse.append(
                        f'    if (_{p.name}_ll < INT16_MIN || _{p.name}_ll > INT16_MAX) {{ PyErr_SetString(PyExc_OverflowError, "{p.name} out of i16 range"); goto cleanup; }}'
                    )
                elif btype == "i32":
                    parse.append(
                        f'    if (_{p.name}_ll < INT32_MIN || _{p.name}_ll > INT32_MAX) {{ PyErr_SetString(PyExc_OverflowError, "{p.name} out of i32 range"); goto cleanup; }}'
                    )
                parse.append(f"    {_C_SCALAR_MAP[btype]} {p.name} = ({_C_SCALAR_MAP[btype]})_{p.name}_ll;")
            elif btype in ("u8", "u16", "u32", "u64"):
                parse.append(f"    unsigned long long _{p.name}_ull = PyLong_AsUnsignedLongLong({arg});")
                parse.append(
                    f"    if (_{p.name}_ull == (unsigned long long)-1 && PyErr_Occurred()) goto cleanup;"
                )
                if btype == "u8":
                    parse.append(
                        f'    if (_{p.name}_ull > UINT8_MAX) {{ PyErr_SetString(PyExc_OverflowError, "{p.name} out of u8 range"); goto cleanup; }}'
                    )
                elif btype == "u16":
                    parse.append(
                        f'    if (_{p.name}_ull > UINT16_MAX) {{ PyErr_SetString(PyExc_OverflowError, "{p.name} out of u16 range"); goto cleanup; }}'
                    )
                elif btype == "u32":
                    parse.append(
                        f'    if (_{p.name}_ull > UINT32_MAX) {{ PyErr_SetString(PyExc_OverflowError, "{p.name} out of u32 range"); goto cleanup; }}'
                    )
                parse.append(f"    {_C_SCALAR_MAP[btype]} {p.name} = ({_C_SCALAR_MAP[btype]})_{p.name}_ull;")
            elif btype in ("f32", "f64"):
                parse.append(f"    double _{p.name}_d = PyFloat_AsDouble({arg});")
                parse.append(f"    if (_{p.name}_d == -1.0 && PyErr_Occurred()) goto cleanup;")
                parse.append(f"    {_C_SCALAR_MAP[btype]} {p.name} = ({_C_SCALAR_MAP[btype]})_{p.name}_d;")
            elif btype == "bool":
                parse.append(f"    int _{p.name}_b = PyObject_IsTrue({arg});")
                parse.append(f"    if (_{p.name}_b < 0) goto cleanup;")
                parse.append(f"    bool {p.name} = _{p.name}_b != 0;")
            c_args.append(p.name)
        else:
            raise ValueError(f"Unsupported param type: {ty}")

    return pre_decls, parse, c_args, handle_obj_vars


def _emit_c_scalar_return_expr(ret: TypeRef, var_name: str) -> str:
    if ret.kind == "unit":
        return "Py_NewRef(Py_None)"
    if ret.kind == "refined":
        assert ret.inner is not None
        return _emit_c_scalar_return_expr(ret.inner, var_name)
    assert ret.kind == "scalar"
    if ret.name in ("i8", "i16", "i32", "i64"):
        return f"PyLong_FromLongLong((long long){var_name})"
    if ret.name in ("u8", "u16", "u32", "u64"):
        return f"PyLong_FromUnsignedLongLong((unsigned long long){var_name})"
    if ret.name in ("f32", "f64"):
        return f"PyFloat_FromDouble((double){var_name})"
    if ret.name == "bool":
        return f"PyBool_FromLong({var_name} ? 1 : 0)"
    raise ValueError(f"Unexpected scalar return type: {ret}")


def _emit_c_status_error_check(
    spec: ModuleSpec,
    label: str,
    *,
    has_out_buf: bool,
    has_fails: bool,
) -> list[str]:
    lines = ["    if (__builtin_expect(rc != 0, 0)) {"]
    if has_out_buf:
        lines.append("        if (out_ptr) free((void *)(uintptr_t)out_ptr);")
    lines += [
        "        if (rc == -1) {",
        '            PyErr_SetString(PyExc_UnicodeDecodeError, "Invalid UTF-8 input");',
        "        } else if (rc == -2) {",
        '            PyErr_SetString(PyExc_ValueError, "Invalid bind.Pack payload");',
        "        } else if (rc == -3) {",
        '            PyErr_SetString(PyExc_ValueError, "Handle is closed or invalid");',
        "        } else if (rc == -4) {",
        '            PyErr_SetString(PyExc_RuntimeError, "Handle is busy or poisoned");',
        "        } else if (rc == -5) {",
        f'            PyErr_SetString(PyExc_ValueError, "{label}: argument violates Blood refined type constraint");',
    ]
    if has_fails:
        for i, err in enumerate(spec.errors, start=1):
            lines.append(f"        }} else if (rc == {i}) {{")
            if err.fields:
                lines.append("            if (err_ptr) {")
                lines.append(
                    "                bpy_rd erd = {(const uint8_t *)(uintptr_t)err_ptr, (size_t)err_len, 0};"
                )
                lines.append(f"                bpy_raise_err_{err.py_name}(st, &erd);")
                lines.append("                free((void *)(uintptr_t)err_ptr);")
                lines.append("                err_ptr = 0;")
                lines.append("            } else {")
                lines.append(
                    f'                PyErr_SetString(st->err_{err.py_name}, "{label} failed with {err.py_name}");'
                )
                lines.append("            }")
            else:
                lines.append(
                    f'            PyErr_SetString(st->err_{err.py_name}, "{label} failed with {err.py_name}");'
                )
    lines += [
        "        } else {",
        '            PyErr_Format(st->blood_error, "Unknown Blood error code: %d", rc);',
        "        }",
    ]
    if has_fails:
        lines.append("        if (err_ptr) free((void *)(uintptr_t)err_ptr);")
    lines += [
        "        goto cleanup;",
        "    }",
    ]
    return lines


def _emit_c_locked_call(
    *,
    handle_vars: list[str],
    release_gil: bool,
    call_stmt: str,
    rt: str,
) -> list[str]:
    """Emit Blood call with optional GIL release and deadlock-free per-handle locking."""
    lines: list[str] = []
    if handle_vars:
        n = len(handle_vars)
        lock_init = ", ".join(f"&{hv}->lock" for hv in handle_vars)
        lines.append(f"    pthread_mutex_t *_hlocks[{n}] = {{{lock_init}}};")
        if n > 1:
            lines += [
                "    for (size_t _i = 0; _i < " + str(n) + "; _i++) {",
                "        for (size_t _j = _i + 1; _j < " + str(n) + "; _j++) {",
                "            if (_hlocks[_i] == _hlocks[_j]) {",
                '                PyErr_SetString(PyExc_RuntimeError, "Handle is busy (aliased in same call)");',
                "                goto cleanup;",
                "            }",
                "        }",
                "    }",
            ]
        closed_cond = " || ".join(f"{hv}->handle == 0" for hv in handle_vars)
        if release_gil:
            lines.append("    Py_BEGIN_ALLOW_THREADS")
        if n == 1:
            lines.append("    pthread_mutex_lock(_hlocks[0]);")
        else:
            lines.append(f"    bpy_lock_handles(_hlocks, {n});")
        lines.append(f"    if (__builtin_expect({closed_cond}, 0)) {{")
        lines.append("        rc = -3;")
        lines.append("    } else {")
        lines.append("        bpy_ensure_thread();")
        lines.append(f"        {call_stmt}")
        lines.append(f"        trap_code = {rt}_last_trap_code();")
        lines.append("    }")
        if n == 1:
            lines.append("    pthread_mutex_unlock(_hlocks[0]);")
        else:
            lines.append(f"    bpy_unlock_handles(_hlocks, {n});")
        if release_gil:
            lines.append("    Py_END_ALLOW_THREADS")
        return lines

    if release_gil:
        lines.append("    Py_BEGIN_ALLOW_THREADS")
    lines.append("    bpy_ensure_thread();")
    lines.append(f"    {call_stmt}")
    lines.append(f"    trap_code = {rt}_last_trap_code();")
    if release_gil:
        lines.append("    Py_END_ALLOW_THREADS")
    return lines


def _emit_c_decode_out(ret: TypeRef, cls_drop_map: dict[str, str]) -> list[str]:
    if ret.kind == "str":
        return [
            "    py_res = PyUnicode_FromStringAndSize((const char *)(uintptr_t)out_ptr, (Py_ssize_t)out_len);",
            "    if (out_ptr) free((void *)(uintptr_t)out_ptr);",
        ]
    if ret.kind == "bytes_owned":
        return [
            "    py_res = PyBytes_FromStringAndSize((const char *)(uintptr_t)out_ptr, (Py_ssize_t)out_len);",
            "    if (out_ptr) free((void *)(uintptr_t)out_ptr);",
        ]
    if _is_raw_scalar_vec(ret):
        assert ret.inner is not None
        c_elem = _C_SCALAR_MAP[ret.inner.name]
        elem_expr = _emit_c_scalar_return_expr(ret.inner, "_arr[_i]")
        return [
            "    {",
            f"        const {c_elem} *_arr = (const {c_elem} *)(uintptr_t)out_ptr;",
            "        PyObject *_lst = PyList_New((Py_ssize_t)out_len);",
            "        if (_lst) {",
            "            for (uint64_t _i = 0; _i < out_len; _i++) {",
            f"                PyObject *_item = {elem_expr};",
            "                if (!_item) { Py_DECREF(_lst); _lst = NULL; break; }",
            "                PyList_SetItem(_lst, (Py_ssize_t)_i, _item);",
            "            }",
            "        }",
            "        py_res = _lst;",
            "    }",
            "    if (out_ptr) free((void *)(uintptr_t)out_ptr);",
        ]
    if ret.uses_pack():
        cid = _type_c_id(ret)
        return [
            "    {",
            "        bpy_rd rd = {(const uint8_t *)(uintptr_t)out_ptr, (size_t)out_len, 0};",
            f"        py_res = bpy_unpack_{cid}(st, &rd);",
            "    }",
            "    if (out_ptr) free((void *)(uintptr_t)out_ptr);",
        ]
    if ret.kind == "handle_class":
        drop_sym = cls_drop_map[ret.name]
        return [
            f"    PyBlood_{ret.name} *hobj = (PyBlood_{ret.name} *)PyType_GenericAlloc((PyTypeObject *)st->type_{ret.name}, 0);",
            f"    if (!hobj) {{ bpy_ensure_thread(); {drop_sym}(out_val); goto cleanup; }}",
            "    hobj->handle = out_val;",
            "    pthread_mutex_init(&hobj->lock, NULL);",
            "    hobj->lock_inited = 1;",
            "    py_res = (PyObject *)hobj;",
        ]
    if ret.is_optional_handle():
        assert ret.inner is not None
        cname = ret.inner.name
        drop_sym = cls_drop_map[cname]
        return [
            "    if (out_val == 0) {",
            "        py_res = Py_NewRef(Py_None);",
            "    } else {",
            f"        PyBlood_{cname} *hobj = (PyBlood_{cname} *)PyType_GenericAlloc((PyTypeObject *)st->type_{cname}, 0);",
            f"        if (!hobj) {{ bpy_ensure_thread(); {drop_sym}(out_val); goto cleanup; }}",
            "        hobj->handle = out_val;",
            "        pthread_mutex_init(&hobj->lock, NULL);",
            "        hobj->lock_inited = 1;",
            "        py_res = (PyObject *)hobj;",
            "    }",
        ]
    return [f"    py_res = {_emit_c_scalar_return_expr(ret, 'out_val')};"]


def _emit_rich_error_raisers(spec: ModuleSpec) -> list[str]:
    lines: list[str] = []
    for err in spec.errors:
        if not err.fields:
            continue
        lines.append(f"static void bpy_raise_err_{err.py_name}(bpy_state *st, bpy_rd *r) {{")
        for f in err.fields:
            lines.append(f"    PyObject *v_{f.name} = NULL;")
        for f in err.fields:
            lines.append(f"    v_{f.name} = bpy_unpack_{_type_c_id(f.ty)}(st, r);")
            lines.append(f"    if (!v_{f.name}) goto fail;")
        fmt = ", ".join(f"{f.name}=%R" for f in err.fields)
        vals = ", ".join(f"v_{f.name}" for f in err.fields)
        lines += [
            f'    PyObject *msg = PyUnicode_FromFormat("{err.py_name}({fmt})", {vals});',
            "    if (!msg) goto fail;",
            f"    PyObject *exc = PyObject_CallFunctionObjArgs(st->err_{err.py_name}, msg, NULL);",
            "    Py_DECREF(msg);",
            "    if (!exc) goto fail;",
        ]
        for f in err.fields:
            lines.append(
                f'    if (PyObject_SetAttrString(exc, "{f.name}", v_{f.name}) < 0) {{ Py_DECREF(exc); goto fail; }}'
            )
        lines += [
            f"    PyErr_SetObject(st->err_{err.py_name}, exc);",
            "    Py_DECREF(exc);",
            "fail:",
        ]
        for f in err.fields:
            lines.append(f"    Py_XDECREF(v_{f.name});")
        lines.append("}")
        lines.append("")
    return lines


def _emit_handle_class_c(cls: ClassSpec, spec: ModuleSpec, cls_drop_map: dict[str, str]) -> list[str]:
    rt = spec.rt_prefix
    drop_sym = _c_cls_drop_symbol(cls)
    lines: list[str] = [
        f"/* --- Opaque handle class: {cls.name} --- */",
        f"static void cls_{cls.name}_dealloc(PyObject *self_obj) {{",
        f"    PyBlood_{cls.name} *self = (PyBlood_{cls.name} *)self_obj;",
        "    if (self->handle != 0) {",
        "        bpy_ensure_thread();",
        f"        {drop_sym}(self->handle);",
        "        self->handle = 0;",
        "    }",
        "    if (self->lock_inited) {",
        "        pthread_mutex_destroy(&self->lock);",
        "        self->lock_inited = 0;",
        "    }",
        "    PyTypeObject *tp = Py_TYPE(self_obj);",
        "    ((freefunc)PyType_GetSlot(tp, Py_tp_free))(self_obj);",
        "    Py_DECREF(tp);",
        "}",
        "",
        f"static PyObject *cls_{cls.name}_repr(PyObject *self_obj) {{",
        f"    PyBlood_{cls.name} *self = (PyBlood_{cls.name} *)self_obj;",
        "    if (self->handle == 0) {",
        f'        return PyUnicode_FromString("<{cls.name} closed>");',
        "    }",
        f'    return PyUnicode_FromFormat("<{cls.name} handle=0x%llx>", (unsigned long long)self->handle);',
        "}",
        "",
        f"static PyObject *cls_{cls.name}_close(PyObject *self_obj, PyObject *Py_UNUSED(ignored)) {{",
        f"    PyBlood_{cls.name} *self = (PyBlood_{cls.name} *)self_obj;",
        "    Py_BEGIN_ALLOW_THREADS",
        "    pthread_mutex_lock(&self->lock);",
        "    if (self->handle != 0) {",
        "        bpy_ensure_thread();",
        f"        {drop_sym}(self->handle);",
        "        self->handle = 0;",
        "    }",
        "    pthread_mutex_unlock(&self->lock);",
        "    Py_END_ALLOW_THREADS",
        "    return Py_NewRef(Py_None);",
        "}",
        "",
        f"static PyObject *cls_{cls.name}_enter(PyObject *self_obj, PyObject *Py_UNUSED(ignored)) {{",
        f"    PyBlood_{cls.name} *self = (PyBlood_{cls.name} *)self_obj;",
        "    if (self->handle == 0) {",
        f'        PyErr_SetString(PyExc_ValueError, "{cls.name} handle is closed");',
        "        return NULL;",
        "    }",
        "    return Py_NewRef(self_obj);",
        "}",
        "",
        f"static PyObject *cls_{cls.name}_exit(PyObject *self_obj, PyObject *const *args, Py_ssize_t nargs) {{",
        "    (void)args; (void)nargs;",
        f"    PyObject *r = cls_{cls.name}_close(self_obj, NULL);",
        "    if (!r) return NULL;",
        "    Py_DECREF(r);",
        "    return Py_NewRef(Py_False);",
        "}",
        "",
    ]

    # Constructor (tp_new with kwargs!)
    if cls.constructor is not None:
        ctor = cls.constructor
        new_sym = _c_cls_new_symbol(cls)
        nargs = len(ctor.params)
        has_fails = bool(ctor.fails)
        cleanup: list[str] = []
        pre_decls, parse, c_args, h_vars = _emit_c_arg_decls_and_parse(ctor.params, cleanup)
        c_args.append("&out_val")
        if has_fails:
            c_args.extend(["&err_ptr", "&err_len"])

        if nargs > 0:
            pnames = ", ".join(_c_string_literal(p.name) for p in ctor.params)
            lines.append(f"static const char *const cls_{cls.name}_new_pnames[{nargs}] = {{{pnames}}};")
        lines += [
            f"static PyObject *cls_{cls.name}_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {{",
            "    bpy_state *st = (bpy_state *)PyType_GetModuleState(type);",
            "    PyObject *py_res = NULL;",
            *pre_decls,
        ]
        if nargs > 0:
            lines.append(f"    PyObject *bound[{nargs}];")
            lines.append(
                f'    if (bpy_bind_tuple_kwds("{cls.name}", cls_{cls.name}_new_pnames, {nargs}, args, kwds, bound) < 0) goto cleanup;'
            )
        else:
            lines.append(
                f'    if (bpy_bind_tuple_kwds("{cls.name}", NULL, 0, args, kwds, NULL) < 0) goto cleanup;'
            )
        lines += [
            *parse,
            "    uint64_t out_val = 0;",
            "    int32_t rc = 0;",
            "    int32_t trap_code = 0;",
        ]
        if has_fails:
            lines.append("    uint64_t err_ptr = 0;")
            lines.append("    uint64_t err_len = 0;")
        lines.extend(
            _emit_c_locked_call(
                handle_vars=h_vars,
                release_gil=ctor.release_gil,
                call_stmt=f"rc = {new_sym}({', '.join(c_args)});",
                rt=rt,
            )
        )
        lines += [
            "    if (__builtin_expect(trap_code != 0, 0)) {",
            *(["        if (err_ptr) free((void *)(uintptr_t)err_ptr);"] if has_fails else []),
            "        bpy_raise_trap_if_any(st);",
            "        goto cleanup;",
            "    }",
            *_emit_c_status_error_check(spec, f"{cls.name}.new", has_out_buf=False, has_fails=has_fails),
            f"    PyBlood_{cls.name} *obj = (PyBlood_{cls.name} *)PyType_GenericAlloc(type, 0);",
            "    if (!obj) {",
            "        bpy_ensure_thread();",
            f"        {drop_sym}(out_val);",
            "        goto cleanup;",
            "    }",
            "    obj->handle = out_val;",
            "    pthread_mutex_init(&obj->lock, NULL);",
            "    obj->lock_inited = 1;",
            "    py_res = (PyObject *)obj;",
            "cleanup:",
            *cleanup,
            "    return py_res;",
            "}",
            "",
        ]

    # Instance & class/factory methods (METH_FASTCALL | METH_KEYWORDS!)
    for m in cls.methods:
        sym = _c_cls_method_symbol(cls, m)
        nargs = len(m.params)
        has_out_buf = _needs_mem_service_ret(m.return_type)
        has_fails = bool(m.fails)
        cleanup = []
        pre_decls, parse, c_args, h_vars = _emit_c_arg_decls_and_parse(m.params, cleanup)
        all_h_vars = h_vars if m.is_static else ["self", *h_vars]

        if nargs > 0:
            pnames = ", ".join(_c_string_literal(p.name) for p in m.params)
            lines.append(
                f"static const char *const cls_{cls.name}_{m.py_name}_pnames[{nargs}] = {{{pnames}}};"
            )

        lines.append(
            f"static PyObject *cls_{cls.name}_{m.py_name}(PyObject *self_obj, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {{"
        )
        if m.is_static:
            lines.append("    bpy_state *st = (bpy_state *)PyType_GetModuleState((PyTypeObject *)self_obj);")
        else:
            lines.append("    bpy_state *st = (bpy_state *)PyType_GetModuleState(Py_TYPE(self_obj));")
            lines.append(f"    PyBlood_{cls.name} *self = (PyBlood_{cls.name} *)self_obj;")
        lines += [
            "    PyObject *py_res = NULL;",
            *pre_decls,
        ]
        if nargs > 0:
            lines.append(f"    PyObject *bound[{nargs}];")
            lines.append(
                f'    if (bpy_bind_fastcall("{cls.name}.{m.py_name}", cls_{cls.name}_{m.py_name}_pnames, {nargs}, args, nargs, kwnames, bound) < 0) goto cleanup;'
            )
        else:
            lines.append(
                f'    if (bpy_bind_fastcall("{cls.name}.{m.py_name}", NULL, 0, args, nargs, kwnames, NULL) < 0) goto cleanup;'
            )
        lines += [
            *parse,
            "    int32_t rc = 0;",
            "    int32_t trap_code = 0;",
        ]
        call_args = ([] if m.is_static else ["self->handle"]) + c_args
        if has_out_buf:
            lines.append("    uint64_t out_ptr = 0;")
            lines.append("    uint64_t out_len = 0;")
            call_args.extend(["&out_ptr", "&out_len"])
        elif m.return_type.kind == "handle_class" or m.return_type.is_optional_handle():
            lines.append("    uint64_t out_val = 0;")
            call_args.append("&out_val")
        elif m.return_type.kind != "unit":
            base_ret = m.return_type.inner.name if m.return_type.kind == "refined" and m.return_type.inner else m.return_type.name
            c_ret_ty = _C_SCALAR_MAP[base_ret]
            lines.append(f"    {c_ret_ty} out_val = 0;")
            call_args.append("&out_val")
        if has_fails:
            lines.append("    uint64_t err_ptr = 0;")
            lines.append("    uint64_t err_len = 0;")
            call_args.extend(["&err_ptr", "&err_len"])

        lines.extend(
            _emit_c_locked_call(
                handle_vars=all_h_vars,
                release_gil=m.release_gil,
                call_stmt=f"rc = {sym}({', '.join(call_args)});",
                rt=rt,
            )
        )

        lines.append("    if (__builtin_expect(trap_code != 0, 0)) {")
        if has_out_buf:
            lines.append("        if (out_ptr) free((void *)(uintptr_t)out_ptr);")
        if has_fails:
            lines.append("        if (err_ptr) free((void *)(uintptr_t)err_ptr);")
        lines += [
            "        bpy_raise_trap_if_any(st);",
            "        goto cleanup;",
            "    }",
            *_emit_c_status_error_check(
                spec, f"{cls.name}.{m.py_name}", has_out_buf=has_out_buf, has_fails=has_fails
            ),
            *_emit_c_decode_out(m.return_type, cls_drop_map),
            "cleanup:",
            *cleanup,
            "    return py_res;",
            "}",
            "",
        ]

    lines.append(f"static PyMethodDef cls_{cls.name}_methods[] = {{")
    for m in cls.methods:
        doc_c = _c_string_literal(m.doc) if m.doc else "NULL"
        flags = (
            "METH_CLASS | METH_FASTCALL | METH_KEYWORDS"
            if m.is_static
            else "METH_FASTCALL | METH_KEYWORDS"
        )
        lines.append(f'    {{"{m.py_name}", (PyCFunction)cls_{cls.name}_{m.py_name}, {flags}, {doc_c}}},')
    lines += [
        f'    {{"close", cls_{cls.name}_close, METH_NOARGS, "Release the underlying Blood {cls.name} handle immediately."}},',
        f'    {{"__enter__", cls_{cls.name}_enter, METH_NOARGS, NULL}},',
        f'    {{"__exit__", (PyCFunction)cls_{cls.name}_exit, METH_FASTCALL, NULL}},',
        "    {NULL, NULL, 0, NULL}",
        "};",
        "",
        f"static PyType_Slot cls_{cls.name}_slots[] = {{",
        f"    {{Py_tp_dealloc, (void *)cls_{cls.name}_dealloc}},",
        f"    {{Py_tp_repr, (void *)cls_{cls.name}_repr}},",
        f"    {{Py_tp_methods, (void *)cls_{cls.name}_methods}},",
    ]
    if cls.constructor is not None:
        lines.append(f"    {{Py_tp_new, (void *)cls_{cls.name}_new}},")
    if cls.doc:
        lines.append(f"    {{Py_tp_doc, (void *){_c_string_literal(cls.doc)}}},")
    lines += [
        "    {0, NULL}",
        "};",
        f"static PyType_Spec cls_{cls.name}_spec = {{",
        f'    .name = "{spec.py_module}.{cls.name}",',
        f"    .basicsize = (int)sizeof(PyBlood_{cls.name}),",
        "    .itemsize = 0,",
        "    .flags = Py_TPFLAGS_DEFAULT,",
        f"    .slots = cls_{cls.name}_slots,",
        "};",
        "",
    ]
    return lines


def generate_bridge_c(spec: ModuleSpec, free_threaded: bool = False) -> str:
    rt = spec.rt_prefix
    use_pack = _any_pack_used(spec)
    ds_map = {ds.name: ds for ds in spec.data_structs}
    en_map = {en.name: en for en in spec.enums}
    cls_drop_map = {cls.name: _c_cls_drop_symbol(cls) for cls in spec.classes}

    lines: list[str] = [
        "/* Generated by bloody-python. Do not edit. */",
        "#define PY_SSIZE_T_CLEAN",
    ]
    if not free_threaded:
        lines.append("#define Py_LIMITED_API 0x030B0000")

    lines += [
        "#include <Python.h>",
        "#include <pthread.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        '#include "blood_abi.h"',
        "",
        "uint8_t *__bpy_dup_bytes(const uint8_t *ptr, size_t len) {",
        "    uint8_t *out = (uint8_t *)malloc(len ? len : 1);",
        "    if (out && len) memcpy(out, ptr, len);",
        "    return out;",
        "}",
        *[
            f"uint8_t *__bpy_dup_{e}(const {_C_SCALAR_MAP[e]} *ptr, size_t len) {{\n"
            f"    size_t nbytes = len * sizeof({_C_SCALAR_MAP[e]});\n"
            "    uint8_t *out = (uint8_t *)malloc(nbytes ? nbytes : 1);\n"
            "    if (out && nbytes) memcpy(out, ptr, nbytes);\n"
            "    return out;\n"
            "}"
            for e in _collect_raw_scalar_vec_elems(spec)
        ],
        "",
        "static pthread_key_t bpy_thread_key;",
        "static pthread_once_t bpy_thread_key_once = PTHREAD_ONCE_INIT;",
        "static _Thread_local int bpy_thread_registered = 0;",
        "",
        "static void bpy_thread_destructor(void *arg) {",
        "    (void)arg;",
        f"    {rt}_thread_leave();",
        "}",
        "static void bpy_init_thread_key(void) {",
        "    pthread_key_create(&bpy_thread_key, bpy_thread_destructor);",
        "}",
        "static inline void bpy_ensure_thread(void) {",
        "    if (__builtin_expect(!bpy_thread_registered, 0)) {",
        "        pthread_once(&bpy_thread_key_once, bpy_init_thread_key);",
        f"        {rt}_thread_enter();",
        "        pthread_setspecific(bpy_thread_key, (void *)1);",
        "        bpy_thread_registered = 1;",
        "    }",
        "}",
        "",
        "/* Per-module state (subinterpreter-safe, zero process-global PyObject* state). */",
        "typedef struct {",
        "    PyObject *blood_error;",
        "    PyObject *blood_trap_error;",
    ]
    state_fields: list[str] = ["blood_error", "blood_trap_error"]
    for err in spec.errors:
        fname = f"err_{err.py_name}"
        lines.append(f"    PyObject *{fname};")
        state_fields.append(fname)
    for ds in spec.data_structs:
        fname = f"type_{ds.name}"
        lines.append(f"    PyObject *{fname};")
        state_fields.append(fname)
    for en in spec.enums:
        fname = f"type_{en.name}"
        lines.append(f"    PyObject *{fname};")
        state_fields.append(fname)
        if en.is_unit_only:
            for v in en.variants:
                ef = f"enum_{en.name}_{v.name}"
                lines.append(f"    PyObject *{ef};")
                state_fields.append(ef)
        else:
            for v in en.variants:
                vf = f"type_{en.name}_{v.name}"
                lines.append(f"    PyObject *{vf};")
                state_fields.append(vf)
    for cls in spec.classes:
        fname = f"type_{cls.name}"
        lines.append(f"    PyObject *{fname};")
        state_fields.append(fname)
    lines += [
        "} bpy_state;",
        "",
        "static PyObject *bpy_raise_trap_if_any(bpy_state *st) {",
        f"    if (__builtin_expect({rt}_last_trap_code() != 0, 0)) {{",
        f"        const char *msg = {rt}_last_trap_msg();",
        '        PyErr_SetString(st->blood_trap_error, (msg && msg[0]) ? msg : "Blood runtime trap");',
        "        return NULL;",
        "    }",
        "    return Py_None;",
        "}",
        "",
    ]

    # Forward-declare handle class structs so functions/methods can accept any handle class as param.
    for cls in spec.classes:
        lines += [
            "typedef struct {",
            "    PyObject_HEAD",
            "    uint64_t handle;",
            "    pthread_mutex_t lock;",
            "    int lock_inited;",
            f"}} PyBlood_{cls.name};",
        ]
    lines.append("")

    lines.append(_COMMON_C_HELPERS)

    # Emit DataStruct and Enum PyType_Specs before pack/unpack helpers.
    for en in spec.enums:
        lines.extend(_emit_enum_types(en, spec.py_module))
    for ds in spec.data_structs:
        lines.extend(
            _emit_value_record_type(
                c_prefix=ds.name,
                py_qualname=f"{spec.py_module}.{ds.name}",
                display_name=ds.name,
                fields=ds.fields,
                doc=ds.doc,
                include_to_dict=True,
            )
        )

    if use_pack:
        lines.append(_PACK_C_HELPERS)
        for ty in _collect_pack_types(spec):
            lines.extend(_emit_pack_unpack_fns(ty, ds_map, en_map))

    lines.extend(_emit_rich_error_raisers(spec))

    for cls in spec.classes:
        lines.extend(_emit_handle_class_c(cls, spec, cls_drop_map))

    # Top-level METH_FASTCALL | METH_KEYWORDS functions.
    for fn in spec.functions:
        sym = _c_symbol(fn)
        direct = _is_direct_fast_path(fn)
        nargs = len(fn.params)
        has_fails = bool(fn.fails)
        cleanup: list[str] = []
        pre_decls, parse, c_args, h_vars = _emit_c_arg_decls_and_parse(fn.params, cleanup)

        if nargs > 0:
            pnames = ", ".join(_c_string_literal(p.name) for p in fn.params)
            lines.append(f"static const char *const py_{fn.py_name}_pnames[{nargs}] = {{{pnames}}};")

        lines += [
            f"static PyObject *py_{fn.py_name}(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {{",
            "    bpy_state *st = (bpy_state *)PyModule_GetState(self);",
            "    PyObject *py_res = NULL;",
            *pre_decls,
        ]
        if nargs > 0:
            lines.append(f"    PyObject *bound[{nargs}];")
            lines.append(
                f'    if (bpy_bind_fastcall("{fn.py_name}", py_{fn.py_name}_pnames, {nargs}, args, nargs, kwnames, bound) < 0) goto cleanup;'
            )
        else:
            lines.append(
                f'    if (bpy_bind_fastcall("{fn.py_name}", NULL, 0, args, nargs, kwnames, NULL) < 0) goto cleanup;'
            )
        lines.extend(parse)

        if direct:
            lines.append("    int32_t trap_code = 0;")
            if fn.return_type.kind != "unit":
                c_ret_ty = _C_SCALAR_MAP[fn.return_type.name]
                lines.append(f"    {c_ret_ty} c_res;")
            if fn.release_gil:
                lines.append("    Py_BEGIN_ALLOW_THREADS")
            lines.append("    bpy_ensure_thread();")
            if fn.return_type.kind == "unit":
                lines.append(f"    {sym}({', '.join(c_args)});")
            else:
                lines.append(f"    c_res = {sym}({', '.join(c_args)});")
            lines.append(f"    trap_code = {rt}_last_trap_code();")
            if fn.release_gil:
                lines.append("    Py_END_ALLOW_THREADS")
            lines += [
                "    if (__builtin_expect(trap_code != 0, 0)) {",
                "        bpy_raise_trap_if_any(st);",
                "        goto cleanup;",
                "    }",
                f"    py_res = {_emit_c_scalar_return_expr(fn.return_type, 'c_res')};",
            ]
        else:
            has_out_buf = _needs_mem_service_ret(fn.return_type)
            lines.append("    int32_t rc = 0;")
            lines.append("    int32_t trap_code = 0;")
            if has_out_buf:
                lines.append("    uint64_t out_ptr = 0;")
                lines.append("    uint64_t out_len = 0;")
                c_args.extend(["&out_ptr", "&out_len"])
            elif fn.return_type.kind == "handle_class" or fn.return_type.is_optional_handle():
                lines.append("    uint64_t out_val = 0;")
                c_args.append("&out_val")
            elif fn.return_type.kind != "unit":
                base_ret = fn.return_type.inner.name if fn.return_type.kind == "refined" and fn.return_type.inner else fn.return_type.name
                c_ret_ty = _C_SCALAR_MAP[base_ret]
                lines.append(f"    {c_ret_ty} out_val = 0;")
                c_args.append("&out_val")
            if has_fails:
                lines.append("    uint64_t err_ptr = 0;")
                lines.append("    uint64_t err_len = 0;")
                c_args.extend(["&err_ptr", "&err_len"])

            lines.extend(
                _emit_c_locked_call(
                    handle_vars=h_vars,
                    release_gil=fn.release_gil,
                    call_stmt=f"rc = {sym}({', '.join(c_args)});",
                    rt=rt,
                )
            )

            lines.append("    if (__builtin_expect(trap_code != 0, 0)) {")
            if has_out_buf:
                lines.append("        if (out_ptr) free((void *)(uintptr_t)out_ptr);")
            if has_fails:
                lines.append("        if (err_ptr) free((void *)(uintptr_t)err_ptr);")
            lines += [
                "        bpy_raise_trap_if_any(st);",
                "        goto cleanup;",
                "    }",
                *_emit_c_status_error_check(
                    spec, fn.py_name, has_out_buf=has_out_buf, has_fails=has_fails
                ),
                *_emit_c_decode_out(fn.return_type, cls_drop_map),
            ]

        lines.append("cleanup:")
        lines.extend(cleanup)
        lines.append("    return py_res;")
        lines.append("}")
        lines.append("")

    # Method table & module lifecycle (exec, traverse, clear, free).
    lines.append("static PyMethodDef bpy_methods[] = {")
    for fn in spec.functions:
        doc_c = _c_string_literal(fn.doc) if fn.doc else "NULL"
        lines.append(
            f'    {{"{fn.py_name}", (PyCFunction)py_{fn.py_name}, METH_FASTCALL | METH_KEYWORDS, {doc_c}}},'
        )
    lines.append("    {NULL, NULL, 0, NULL}")
    lines.append("};")
    lines.append("")

    lines += [
        "static int bpy_set_match_args(PyObject *tp, const char *const *names, Py_ssize_t n) {",
        "    PyObject *t = PyTuple_New(n);",
        "    if (!t) return -1;",
        "    for (Py_ssize_t i = 0; i < n; i++) {",
        "        PyObject *s = PyUnicode_FromString(names[i]);",
        "        if (!s) { Py_DECREF(t); return -1; }",
        "        PyTuple_SetItem(t, i, s);",
        "    }",
        '    int rc = PyObject_SetAttrString(tp, "__match_args__", t);',
        "    Py_DECREF(t);",
        "    return rc;",
        "}",
        "",
        "static int bpy_exec(PyObject *m) {",
        "    bpy_state *st = (bpy_state *)PyModule_GetState(m);",
        f'    st->blood_error = PyErr_NewException("{spec.py_module}.BloodError", PyExc_Exception, NULL);',
        '    if (!st->blood_error || PyModule_AddObjectRef(m, "BloodError", st->blood_error) < 0) return -1;',
        f'    st->blood_trap_error = PyErr_NewException("{spec.py_module}.BloodTrapError", st->blood_error, NULL);',
        '    if (!st->blood_trap_error || PyModule_AddObjectRef(m, "BloodTrapError", st->blood_trap_error) < 0) return -1;',
    ]
    for err in spec.errors:
        lines.append(
            f'    st->err_{err.py_name} = PyErr_NewException("{spec.py_module}.{err.py_name}", st->blood_error, NULL);'
        )
        lines.append(
            f'    if (!st->err_{err.py_name} || PyModule_AddObjectRef(m, "{err.py_name}", st->err_{err.py_name}) < 0) return -1;'
        )
    for en in spec.enums:
        if en.is_unit_only:
            lines.append(f"    st->type_{en.name} = PyType_FromModuleAndSpec(m, &enum_{en.name}_spec, NULL);")
            lines.append(
                f'    if (!st->type_{en.name} || PyModule_AddObjectRef(m, "{en.name}", st->type_{en.name}) < 0) return -1;'
            )
            for v in en.variants:
                lines += [
                    f"    {{ PyBlood_{en.name} *ev = (PyBlood_{en.name} *)PyType_GenericAlloc((PyTypeObject *)st->type_{en.name}, 0);",
                    "      if (!ev) return -1;",
                    f"      ev->tag = {v.tag};",
                    f"      st->enum_{en.name}_{v.name} = (PyObject *)ev;",
                    f'      if (PyObject_SetAttrString(st->type_{en.name}, "{v.name}", st->enum_{en.name}_{v.name}) < 0) return -1; }}',
                ]
        else:
            lines.append(
                f"    st->type_{en.name} = PyType_FromModuleAndSpec(m, &enum_{en.name}_base_spec, NULL);"
            )
            lines.append(
                f'    if (!st->type_{en.name} || PyModule_AddObjectRef(m, "{en.name}", st->type_{en.name}) < 0) return -1;'
            )
            for v in en.variants:
                lines.append(
                    f"    st->type_{en.name}_{v.name} = PyType_FromModuleAndSpec(m, &{en.name}_{v.name}_spec, st->type_{en.name});"
                )
                lines.append(f"    if (!st->type_{en.name}_{v.name}) return -1;")
                if v.fields:
                    lines.append(
                        f"    if (bpy_set_match_args(st->type_{en.name}_{v.name}, {en.name}_{v.name}_pnames, {len(v.fields)}) < 0) return -1;"
                    )
                lines.append(
                    f'    if (PyObject_SetAttrString(st->type_{en.name}, "{v.name}", st->type_{en.name}_{v.name}) < 0) return -1;'
                )
    for ds in spec.data_structs:
        lines.append(f"    st->type_{ds.name} = PyType_FromModuleAndSpec(m, &{ds.name}_spec, NULL);")
        lines.append(f"    if (!st->type_{ds.name}) return -1;")
        lines.append(
            f"    if (bpy_set_match_args(st->type_{ds.name}, {ds.name}_pnames, {len(ds.fields)}) < 0) return -1;"
        )
        lines.append(
            f'    if (PyModule_AddObjectRef(m, "{ds.name}", st->type_{ds.name}) < 0) return -1;'
        )
    for cls in spec.classes:
        lines.append(f"    st->type_{cls.name} = PyType_FromModuleAndSpec(m, &cls_{cls.name}_spec, NULL);")
        lines.append(
            f'    if (!st->type_{cls.name} || PyModule_AddObjectRef(m, "{cls.name}", st->type_{cls.name}) < 0) return -1;'
        )

    # Module constants.
    if spec.consts:
        lines.append("    bpy_ensure_thread();")
        for c in spec.consts:
            sym = _c_const_symbol(c)
            if c.ty.kind == "str":
                lines += [
                    "    { uint64_t cp = 0, cl = 0;",
                    f"      {sym}(&cp, &cl);",
                    "      PyObject *cv = PyUnicode_FromStringAndSize((const char *)(uintptr_t)cp, (Py_ssize_t)cl);",
                    "      if (cp) free((void *)(uintptr_t)cp);",
                    f'      if (!cv || PyModule_AddObjectRef(m, "{c.name}", cv) < 0) {{ Py_XDECREF(cv); return -1; }}',
                    "      Py_DECREF(cv); }",
                ]
            else:
                c_ty = _C_SCALAR_MAP[c.ty.name]
                lines += [
                    f"    {{ {c_ty} raw = {sym}();",
                    f"      PyObject *cv = {_emit_c_scalar_return_expr(c.ty, 'raw')};",
                    f'      if (!cv || PyModule_AddObjectRef(m, "{c.name}", cv) < 0) {{ Py_XDECREF(cv); return -1; }}',
                    "      Py_DECREF(cv); }",
                ]

    lines += [
        "    return 0;",
        "}",
        "",
        "static int bpy_traverse(PyObject *m, visitproc visit, void *arg) {",
        "    bpy_state *st = (bpy_state *)PyModule_GetState(m);",
        *[f"    Py_VISIT(st->{f});" for f in state_fields],
        "    return 0;",
        "}",
        "",
        "static int bpy_clear(PyObject *m) {",
        "    bpy_state *st = (bpy_state *)PyModule_GetState(m);",
        *[f"    Py_CLEAR(st->{f});" for f in state_fields],
        "    return 0;",
        "}",
        "",
        "static void bpy_free(void *m) {",
        "    bpy_clear((PyObject *)m);",
        "}",
        "",
        "static PyModuleDef_Slot bpy_slots_base[] = {",
        "    {Py_mod_exec, bpy_exec},",
    ]
    if free_threaded:
        lines += [
            "#ifdef Py_MOD_GIL_NOT_USED",
            "    {Py_mod_gil, Py_MOD_GIL_NOT_USED},",
            "#endif",
            "#ifdef Py_MOD_PER_INTERPRETER_GIL_SUPPORTED",
            "    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},",
            "#endif",
        ]
    lines += [
        "    {0, NULL}",
        "};",
        "",
        "/* Python 3.12+ adds slot 3 (Py_mod_multiple_interpreters = 2 -> PER_INTERPRETER_GIL_SUPPORTED). */",
        "static PyModuleDef_Slot bpy_slots_312[] = {",
        "    {Py_mod_exec, bpy_exec},",
        "    {3, (void *)2},",
        "    {0, NULL}",
        "};",
        "",
        "static struct PyModuleDef bpy_moduledef = {",
        "    PyModuleDef_HEAD_INIT,",
        f'    .m_name = "{spec.py_module}",',
        f'    .m_doc = "Blood native extension module {spec.py_module} (generated by bloody-python)",',
        "    .m_size = sizeof(bpy_state),",
        "    .m_methods = bpy_methods,",
        "    .m_slots = bpy_slots_base,",
        "    .m_traverse = bpy_traverse,",
        "    .m_clear = bpy_clear,",
        "    .m_free = bpy_free,",
        "};",
        "",
        f"PyMODINIT_FUNC PyInit_{spec.py_init_name}(void) {{",
        *(
            []
            if free_threaded
            else [
                "    const char *ver = Py_GetVersion();",
                "    int maj = 0, min = 0;",
                '    if (ver && sscanf(ver, "%d.%d", &maj, &min) == 2 && (maj > 3 || (maj == 3 && min >= 12))) {',
                "        bpy_moduledef.m_slots = bpy_slots_312;",
                "    }",
            ]
        ),
        "    return PyModuleDef_Init(&bpy_moduledef);",
        "}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Linker version script & PEP 484 .pyi stubs
# ---------------------------------------------------------------------------


def generate_version_script(spec: ModuleSpec) -> str:
    return (
        "{\n"
        "  global:\n"
        f"    PyInit_{spec.py_init_name};\n"
        "  local:\n"
        "    *;\n"
        "};\n"
    )


def generate_pyi_stub(spec: ModuleSpec) -> str:
    lines: list[str] = [
        "# Generated by bloody-python. Do not edit.",
        "from __future__ import annotations",
        "from collections.abc import Buffer, Iterable, Mapping, Sequence",
        "from typing import Any, ClassVar",
        "",
        "class BloodError(Exception): ...",
        "class BloodTrapError(BloodError): ...",
    ]
    for err in spec.errors:
        if err.fields:
            lines.append(f"class {err.py_name}(BloodError):")
            for f in err.fields:
                lines.append(f"    {f.name}: {_py_type_str(f.ty, is_param=False)}")
        else:
            lines.append(f"class {err.py_name}(BloodError): ...")
    lines.append("")

    for c in spec.consts:
        lines.append(f"{c.name}: {_py_type_str(c.ty, is_param=False)}")
    if spec.consts:
        lines.append("")

    for en in spec.enums:
        lines.append(f"class {en.name}:")
        if en.doc:
            lines.append(f"    {json.dumps(en.doc)}")
        if en.is_unit_only:
            for v in en.variants:
                lines.append(f"    {v.name}: ClassVar[{en.name}]")
        else:
            for v in en.variants:
                lines.append(f"    class {v.name}({en.name}):")
                if v.fields:
                    margs = ", ".join(json.dumps(f.name) for f in v.fields)
                    lines.append(f"        __match_args__: ClassVar[tuple[str, ...]]")
                    for f in v.fields:
                        lines.append("        @property")
                        lines.append(f"        def {f.name}(self) -> {_py_type_str(f.ty, is_param=False)}: ...")
                    ip = ", ".join(f"{f.name}: {_py_type_str(f.ty, is_param=True)}" for f in v.fields)
                    lines.append(f"        def __init__(self, {ip}) -> None: ...")
                else:
                    lines.append("        def __init__(self) -> None: ...")
        lines.append("")

    for ds in spec.data_structs:
        lines.append(f"class {ds.name}:")
        if ds.doc:
            lines.append(f"    {json.dumps(ds.doc)}")
        lines.append("    __match_args__: ClassVar[tuple[str, ...]]")
        for f in ds.fields:
            lines.append("    @property")
            lines.append(f"    def {f.name}(self) -> {_py_type_str(f.ty, is_param=False)}: ...")
        ip = ", ".join(f"{f.name}: {_py_type_str(f.ty, is_param=True)}" for f in ds.fields)
        lines.append(f"    def __init__(self, {ip}) -> None: ...")
        lines.append("    def to_dict(self) -> dict[str, Any]: ...")
        lines.append("")

    for cls in spec.classes:
        lines.append(f"class {cls.name}:")
        if cls.doc:
            lines.append(f"    {json.dumps(cls.doc)}")
        if cls.constructor is not None:
            cparams = ", ".join(
                f"{p.name}: {_py_type_str(p.ty, is_param=True)}" for p in cls.constructor.params
            )
            lines.append(f"    def __init__(self, {cparams}) -> None: ...")
        for m in cls.methods:
            mparams = ", ".join(f"{p.name}: {_py_type_str(p.ty, is_param=True)}" for p in m.params)
            ret = _py_type_str(m.return_type, is_param=False)
            if m.is_static:
                lines.append("    @classmethod")
                sep = ", " if mparams else ""
                hdr = f"    def {m.py_name}(cls{sep}{mparams}) -> {ret}:"
            else:
                sep = ", " if mparams else ""
                hdr = f"    def {m.py_name}(self{sep}{mparams}) -> {ret}:"
            if m.doc:
                lines.append(hdr)
                lines.append(f"        {json.dumps(m.doc)}")
                lines.append("        ...")
            else:
                lines.append(hdr + " ...")
        lines.append("    def close(self) -> None: ...")
        lines.append(f"    def __enter__(self) -> {cls.name}: ...")
        lines.append("    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool: ...")
        lines.append("")

    for fn in spec.functions:
        params = ", ".join(f"{p.name}: {_py_type_str(p.ty, is_param=True)}" for p in fn.params)
        ret = _py_type_str(fn.return_type, is_param=False)
        if fn.doc:
            lines.append(f"def {fn.py_name}({params}) -> {ret}:")
            lines.append(f"    {json.dumps(fn.doc)}")
            lines.append("    ...")
        else:
            lines.append(f"def {fn.py_name}({params}) -> {ret}: ...")
    lines.append("")
    return "\n".join(lines)


def generate_all(spec: ModuleSpec, free_threaded: bool = False) -> GeneratedSources:
    return GeneratedSources(
        abi_package_blood=generate_abi_package(spec),
        abi_src_blood=generate_abi_blood(spec),
        bridge_c=generate_bridge_c(spec, free_threaded=free_threaded),
        version_script=generate_version_script(spec),
        pyi_stub=generate_pyi_stub(spec),
    )
