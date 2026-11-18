"""The vector loops of the IEEE 754 ufuncs match the scalar loops bit for bit,
including the floating-point flags."""
import pytest

import numpy as np
from numpy.testing import IS_WASM

UNARY = ["round_ties_away", "round_ties_zero", "logb", "get_payload", "set_payload",
         "set_payload_signaling", "isnormal", "issubnormal", "issignaling"]
BINARY = ["maximum_magnitude", "minimum_magnitude", "maximum_magnitude_number",
          "minimum_magnitude_number", "total_order", "total_order_mag",
          "signaling_less", "signaling_less_equal", "signaling_greater",
          "signaling_greater_equal", "signaling_equal", "signaling_not_equal",
          "ieee_remainder", "augmented_add", "augmented_subtract",
          "augmented_multiply"]
UINT = {np.float32: np.uint32, np.float64: np.uint64}
FLAGS = ("divide", "over", "under", "invalid", "inexact")


def sample(dtype, n, rng, payload=False):
    fi = np.finfo(dtype)
    bits = rng.integers(0, np.iinfo(UINT[dtype]).max, n, dtype=UINT[dtype],
                        endpoint=True).view(dtype)
    nice = (rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4, n)).astype(dtype)
    ints = (rng.integers(-2**20, 2**20, n) / 2.0 ** rng.integers(0, 3, n)).astype(dtype)
    x = np.where(rng.random(n) < 0.3, bits, np.where(rng.random(n) < 0.5, nice, ints))
    special = np.array([0, -0.0, np.inf, -np.inf, np.nan, fi.max, -fi.max,
                        fi.smallest_normal, fi.smallest_subnormal, 0.5, -2.5], dtype)
    mask = rng.random(n) < 0.05
    x[mask] = rng.choice(special, mask.sum())
    if payload:
        p = rng.integers(-2, 2 ** (fi.nmant - 1) + 2, n).astype(dtype)
        x = np.where(rng.random(n) < 0.7, p, x)
    return x.astype(dtype)


def same(a, b):
    if a.dtype == np.bool:
        return np.array_equal(a, b)
    an, bn = np.isnan(a), np.isnan(b)
    ut = UINT[a.dtype.type]
    return np.array_equal(an, bn) and np.array_equal(a.view(ut)[~an], b.view(ut)[~bn])


def raised(func, args):
    out = []
    for flag in FLAGS:
        kw = {"all": "ignore", "inexact": "ignore", flag: "raise"}
        try:
            with np.errstate(**kw):
                func(*args)
            out.append(False)
        except FloatingPointError:
            out.append(True)
    return out


def call(func, args):
    with np.errstate(all="ignore"):
        res = func(*args)
    return res if isinstance(res, tuple) else (res,)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", UNARY + BINARY)
def test_vector_matches_scalar(name, dtype):
    func = getattr(np, name)
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    n = 1037
    args = [sample(dtype, 2 * n, rng, payload="payload" in name)]
    if name in BINARY:
        y = sample(dtype, 2 * n, rng)
        if name == "ieee_remainder":
            y = np.where(rng.random(2 * n) < 0.5,
                         (rng.standard_normal(2 * n) * 7).astype(dtype), y)
        args.append(y)
    contig = [a[::2].copy() for a in args]
    strided = [a[::2] for a in args]
    for rc, rs in zip(call(func, contig), call(func, strided)):
        assert same(rc, rs)
    if IS_WASM:
        return
    for start in range(0, n - 16, 16):
        block = [a[start:start + 16].copy() for a in contig]
        assert raised(func, block) == raised(func, [np.repeat(a, 2)[::2] for a in block])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", BINARY)
def test_overlapping_operands(name, dtype):
    func = getattr(np, name)
    if func.nout == 2:
        pytest.skip("two outputs")
    rng = np.random.default_rng(5)
    base = (rng.standard_normal(301) * 5).astype(dtype)
    with np.errstate(all="ignore"):
        ref = func(base[:-1].copy(), base[1:].copy())
        if ref.dtype == dtype:
            # an overlapping out behaves as if the inputs were copied first
            a = base.copy()
            func(a[:-1], a[1:], out=a[1:])
            assert same(a[1:], ref)
            a = base.copy()
            func(a[1:], a[:-1], out=a[:-1])
            assert same(a[:-1], func(base[1:].copy(), base[:-1].copy()))
            acc = func.accumulate(base)
            expect = base.copy()
            for i in range(300):
                expect[i + 1] = func(expect[i], base[i + 1])
            assert same(acc, expect)
        a = base.copy()
        r = func(a, a)
        assert same(r, func(base, base.copy()))
