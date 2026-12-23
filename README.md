# bloody-python

PyO3 + Maturin-style toolkit for invoking [Blood](https://github.com/anomalyco/blood) libraries from Python via generated CPython `cp311-abi3` / free-threaded (`3.14t`) / PEP 684 subinterpreter-safe native extensions.

## Features

- **Zero Python boilerplate in Blood**: inspects unmodified pure-Blood packages or full Blood workspaces (`workspace.blood`, `package.lock`, `grants`, `.blood/pkgs`) via `blood --json map --sig --docs` and `blood --json show`.
- **Mixed Python + Blood packages**: Maturin-style `[tool.blood] module = "pkg._native"` + `python-source = "python"` packaging (`pkg/__init__.py` + `pkg/_native.abi3.so` + `pkg/_native.pyi` + `py.typed`).
- **Keyword arguments everywhere**: `METH_FASTCALL | METH_KEYWORDS` on all functions, constructors, data structs, enum variants, and class methods—zero overhead on positional calls (~41 ns/call).
- **Opaque handle classes (`PyType_FromSpec` + `std.hot`)**: stateful Blood structs with `T.new`, factory `@classmethod`s, `self`/`mut self` methods, passing/returning handles across functions (`Counter`, `Option<Counter>`), deadlock-free per-handle `pthread_mutex_t` thread safety, same-call aliasing detection, `close()`, and `with` context-manager cleanup.
- **Refined types, contracts & `verify` CLI**: Blood refined scalar types (`pub type Percent = u64 where self <= 100u64`) validate automatically across FFI (raising Python `ValueError` on violation), `requires`/`ensures` contracts surface in `.pyi` and C docstrings, and `bloody-python verify` runs `blood check` + `blood test` (including `pkg/verify` proofs).
- **Enums, structs & collections**:
  - Unit enums (`Color.Red`, hashable singletons) and payload enums (`Shape.Circle(radius=2.0)`, `Shape.Rect(w=3.0, h=4.0)`) with `__hash__` and `__match_args__` for Python `match`/`case`.
  - `@derive(bind.Pack)` structs (`Stats`) as immutable, hashable Python value classes (`@property`, `__repr__`, `__eq__`, `__hash__`, `__match_args__`, `to_dict()`, accepting instances or `dict`s).
  - `Option<T>`, `Vec<T>` (direct raw-memory returns for `Vec<scalar>` + PEP 3118 buffer / `tuple` fast paths on input), `Map<K, V>` (`dict`), `Set<T>` (`set`), tuples `(A, B)`, and `pub const` module constants.
- **PEP 621 dependency metadata**: emits `Requires-Dist` and `Provides-Extra` from `[project.dependencies]` / `[project.optional-dependencies]` into wheel `METADATA`.
- **Zero-copy typed & mutable buffers**: read-only `[T]` and writable in-place `mut [T]` (`u8..u64`, `i8..i64`, `f32`, `f64`) via PEP 3118 `PyObject_GetBuffer` (`bytes`, `bytearray`, `array.array`, `memoryview`, NumPy).
- **Rich typed exceptions + safe traps**: Blood `fails { OutOfRange { pub value: i64 } }` raises `OutOfRange("OutOfRange(value=93)")` with `.value == 93`; runtime traps raise `BloodTrapError` without crashing Python.
- **Host capability auto-`provide`**: `needs { std.sys.* }` auto-wires `provide { std.sys.Host }`.
- **Auto-GIL release + Free-threaded `3.14t` + PEP 684 subinterpreters**: per-module state (`PyModule_GetState`, zero process-global `PyObject*`), auto-GIL leaf skip, `Py_MOD_GIL_NOT_USED` on `3.14t`, and `Py_MOD_PER_INTERPRETER_GIL_SUPPORTED` on Python 3.12+.

## Usage

In your Blood project's `pyproject.toml`:

```toml
[build-system]
requires = ["bloody-python"]
build-backend = "bloody_python"

[project]
name = "blood-demo"
version = "0.3.0"
requires-python = ">=3.11"

[tool.blood]
package = "demo"
module = "blood_demo._native"
python-source = "python"
rt-prefix = "blood_demo"
gil-release = "auto"
```

## Quickstart

```sh
# Run Blood typecheck + tests + pkg/verify proofs
uv run --python 3.12 --with-editable . bloody-python verify --path examples/demo

# Build the mixed Python + Blood demo wheel
uv run --python 3.12 --with-editable . bloody-python build --path examples/demo

# Run tests against the single cp311-abi3 wheel on any Python 3.11–3.15
uv run --no-project --python 3.14 --with pytest --with examples/demo/dist/blood_demo-0.3.0-cp311-abi3-*.whl \
  pytest -s examples/demo/tests/test_demo.py
```
