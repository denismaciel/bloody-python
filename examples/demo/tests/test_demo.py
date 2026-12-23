"""Comprehensive end-to-end tests for bloody-python v0.3."""

from __future__ import annotations

import array
import concurrent.futures
import math
import time

import pytest

import blood_demo


def test_mixed_python_package_and_constants() -> None:
    assert blood_demo.MAX_FIB == 92
    assert blood_demo.VERSION_TAG == "blood-demo-v0.3"
    assert blood_demo.py_banner() == "blood-demo-v0.3 (max_fib=92)"
    # Package-private Blood helpers must not leak into the native module.
    assert not hasattr(blood_demo._native, "internal_add")
    assert not hasattr(blood_demo._native, "demo.internal_add")


def test_scalars_and_kwargs() -> None:
    assert blood_demo.add(2, 3) == 5
    assert blood_demo.add(b=10, a=7) == 17
    assert blood_demo.add(7, b=10) == 17
    assert blood_demo.divmod_i64(17, 5) == (3, 2)
    assert blood_demo.divmod_i64(b=5, a=17) == (3, 2)
    assert blood_demo.fib(n=10) == 55

    with pytest.raises(TypeError, match="unexpected keyword"):
        blood_demo.add(a=1, c=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="multiple values"):
        blood_demo.add(1, a=2)  # type: ignore[misc]
    with pytest.raises(TypeError, match="missing required"):
        blood_demo.add(a=1)  # type: ignore[call-arg]


def test_rich_error_payloads() -> None:
    assert issubclass(blood_demo.OutOfRange, blood_demo.BloodError)
    assert issubclass(blood_demo.EmptyInput, blood_demo.BloodError)

    with pytest.raises(blood_demo.OutOfRange) as exc_info:
        blood_demo.fib(93)
    assert exc_info.value.value == 93
    assert "value=93" in str(exc_info.value)

    with pytest.raises(blood_demo.EmptyInput):
        blood_demo.fuzzy_score("", "foobar")


def test_blood_trap_recovery() -> None:
    with pytest.raises(blood_demo.BloodTrapError, match="integer_overflow"):
        blood_demo.add((1 << 63) - 1, 1)
    assert blood_demo.add(10, 20) == 30


def test_unit_and_payload_enums_with_match_case() -> None:
    # Unit enum: singletons, equality, hashing, dict/set keys.
    assert blood_demo.color_hex(blood_demo.Color.Red) == "#ff0000"
    assert blood_demo.next_color(blood_demo.Color.Green) == blood_demo.Color.Blue
    assert blood_demo.next_color(blood_demo.Color.Blue) is blood_demo.Color.Red
    assert repr(blood_demo.Color.Green) == "Color.Green"
    palette = {blood_demo.Color.Red: 1, blood_demo.Color.Blue: 2}
    assert palette[blood_demo.Color.Red] == 1

    # Payload enum: kwargs constructors, isinstance, equality, Python match/case.
    dot = blood_demo.Shape.Dot()
    circ = blood_demo.Shape.Circle(radius=2.0)
    rect = blood_demo.Shape.Rect(h=4.0, w=3.0)
    assert isinstance(circ, blood_demo.Shape)
    assert math.isclose(blood_demo.shape_area(dot), 0.0)
    assert math.isclose(blood_demo.shape_area(circ), math.pi * 4.0)
    assert math.isclose(blood_demo.shape_area(rect), 12.0)

    built = blood_demo.make_shape(kind=2, size=5.0)
    assert built == blood_demo.Shape.Rect(5.0, 10.0)
    match built:
        case blood_demo.Shape.Rect(w, h):
            assert (w, h) == (5.0, 10.0)
        case _:
            pytest.fail(f"Unexpected match result: {built!r}")


def test_maps_sets_vecs_options_and_structs() -> None:
    assert blood_demo.find_first(b"banana", ord("n")) == 2
    assert blood_demo.find_first(b"banana", ord("z")) is None
    assert blood_demo.greet(name="Blood") == "Hello, Blood!"
    assert blood_demo.greet(None) == "Hello, world!"

    assert blood_demo.filter_positive(range(-3, 4)) == [1, 2, 3]
    assert blood_demo.join_words(["blood", "py"], sep=":") == "blood:py"
    assert blood_demo.unique_positive({-2, 0, 3, 7, -1}) == {3, 7}
    assert blood_demo.word_counts({"a": 1, "b": 5}, bonus=10) == {"a": 11, "b": 15}

    st = blood_demo.describe([2.0, 4.0, 6.0, 8.0])
    assert st == blood_demo.Stats(count=4, min=2.0, max=8.0, mean=5.0)
    match st:
        case blood_demo.Stats(count, lo, hi, mean):
            assert (count, lo, hi, mean) == (4, 2.0, 8.0, 5.0)
        case _:
            pytest.fail("Expected Stats match")
    assert blood_demo.scale_stats(st, factor=2.0) == blood_demo.Stats(4, 4.0, 16.0, 10.0)
    assert blood_demo.scale_stats({"count": 1, "min": 2.0, "max": 2.0, "mean": 2.0}, 3.0).mean == 6.0


def test_zero_copy_typed_and_mutable_buffers() -> None:
    a = array.array("d", [1.0, 2.0, 3.0, 4.0])
    b = array.array("d", [10.0, 20.0, 30.0, 40.0])
    assert blood_demo.dot_product(a, b) == 300.0

    # Zero-copy in-place mutation of f64 array!
    blood_demo.scale_inplace(a, factor=2.5)
    assert list(a) == [2.5, 5.0, 7.5, 10.0]

    # Zero-copy in-place mutation of bytearray!
    raw = bytearray(b"hello")
    blood_demo.xor_inplace(raw, 0x20)
    assert raw == bytearray(b"HELLO")

    # Wrong buffer format is cleanly rejected.
    ints = array.array("i", [1, 2, 3])
    with pytest.raises(TypeError, match="Buffer"):
        blood_demo.dot_product(ints, b)

    # Read-only bytes cannot be passed to mut [u8].
    with pytest.raises((TypeError, BufferError)):
        blood_demo.xor_inplace(b"immutable", 1)  # type: ignore[arg-type]


def test_handle_classes_passing_returning_and_factories() -> None:
    c1 = blood_demo.Counter(start=10, label="hits")
    c2 = blood_demo.Counter.from_label(label="bonus")
    assert c2.value() == 0
    assert c2.inc(delta=7) == 7
    assert c1.add_from(other=c2) == 17
    assert c1.value() == 17

    merged = blood_demo.merge_counters(c1, c2)
    assert merged.label() == "hits+bonus"
    assert merged.value() == 24

    # Optional handle return.
    assert blood_demo.maybe_counter("neg", -1) is None
    opt_c = blood_demo.maybe_counter("pos", 42)
    assert isinstance(opt_c, blood_demo.Counter)
    assert opt_c.value() == 42

    # Aliasing same handle twice in one call is safely rejected by std.hot lease!
    with pytest.raises(RuntimeError, match="busy"):
        c1.add_from(c1)
    # And c1 is still intact afterwards!
    assert c1.value() == 17

    c1.close()
    c2.close()
    merged.close()
    opt_c.close()


def test_host_capability_and_multithreaded_gil_release() -> None:
    t1 = blood_demo.clock_now_ns()
    time.sleep(0.002)
    t2 = blood_demo.clock_now_ns()
    assert t2 > t1

    limit = 200_000
    expected = blood_demo.sum_primes(limit)
    t0 = time.perf_counter()
    for _ in range(4):
        assert blood_demo.sum_primes(limit) == expected
    seq_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(blood_demo.sum_primes, [limit] * 4))
    par_s = time.perf_counter() - t1

    assert results == [expected] * 4
    print(f"\n[GIL release] 4x sum_primes({limit}): seq={seq_s*1000:.1f}ms, par={par_s*1000:.1f}ms ({seq_s/par_s:.2f}x)")
    assert par_s < seq_s * 0.85


def test_value_struct_and_enum_hashing() -> None:
    s1 = blood_demo.Stats(count=4, min=1.0, max=4.0, mean=2.5)
    s2 = blood_demo.Stats(count=4, min=1.0, max=4.0, mean=2.5)
    assert hash(s1) == hash(s2)
    assert {s1, s2} == {s1}

    r1 = blood_demo.Shape.Rect(w=3.0, h=4.0)
    r2 = blood_demo.Shape.Rect(w=3.0, h=4.0)
    d1 = blood_demo.Shape.Dot()
    assert hash(r1) == hash(r2)
    shapes = {r1: "rect", d1: "dot"}
    assert shapes[r2] == "rect"


def test_vec_buffer_and_tuple_fast_paths() -> None:
    arr = array.array("d", [2.0, 4.0, 6.0, 8.0])
    st = blood_demo.describe(arr)
    assert st == blood_demo.Stats(count=4, min=2.0, max=8.0, mean=5.0)
    assert blood_demo.filter_positive((-3, -1, 0, 2, 5, 9)) == [2, 5, 9]
    i64_arr = array.array("q", [-5, 0, 7, -2, 11])
    assert blood_demo.filter_positive(i64_arr) == [7, 11]


def test_shared_handle_multithreaded_and_deadlock_free() -> None:
    c1 = blood_demo.Counter("a", 0)
    c2 = blood_demo.Counter("b", 0)

    def worker(tid: int) -> None:
        for _ in range(200):
            if tid % 2 == 0:
                c1.inc(1)
                m = blood_demo.merge_counters(c1, c2)
            else:
                c2.inc(1)
                m = blood_demo.merge_counters(c2, c1)
            m.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(worker, i) for i in range(4)]
        for f in futs:
            f.result()

    assert c1.value() == 400
    assert c2.value() == 400
    c1.close()
    c2.close()


def test_refined_type_validation_and_contract_doc() -> None:
    assert blood_demo.apply_discount(1000, 25) == 750
    assert blood_demo.apply_discount(1000, 0) == 1000
    assert blood_demo.apply_discount(1000, 100) == 0
    with pytest.raises(ValueError, match="refined type"):
        blood_demo.apply_discount(1000, 101)
    assert "ensures" in (blood_demo._native.apply_discount.__doc__ or "")
