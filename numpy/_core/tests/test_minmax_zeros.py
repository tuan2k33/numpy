"""IEEE 754-2019 ordering of signed zeros in minimum, maximum, fmin, fmax."""
import pytest

import numpy as np
from numpy.testing import assert_array_equal

FLOATS = [np.float16, np.float32, np.float64, np.longdouble]
LENGTHS = [1, 3, 8, 17, 64, 131]
# (ufunc, expected sign bit of the result for the zero pair)
OPS = [(np.maximum, False), (np.fmax, False), (np.minimum, True), (np.fmin, True)]
ZEROS = [(-0.0, 0.0), (0.0, -0.0), (0.0, 0.0), (-0.0, -0.0)]


def expected_signbit(a, b, negative_wins):
    sa, sb = np.signbit(a), np.signbit(b)
    return (sa or sb) if negative_wins else (sa and sb)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("ufunc,negative_wins", OPS)
@pytest.mark.parametrize("a,b", ZEROS)
def test_binary_zero_pairs(dtype, n, ufunc, negative_wins, a, b):
    x = np.full(n, a, dtype)
    y = np.full(n, b, dtype)
    res = ufunc(x, y)
    assert_array_equal(np.signbit(res), expected_signbit(a, b, negative_wins))
    assert_array_equal(res, 0)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("ufunc,negative_wins", OPS)
def test_scalar_and_strided(dtype, ufunc, negative_wins):
    for a, b in ZEROS:
        res = ufunc(dtype(a), dtype(b))
        assert np.signbit(res) == expected_signbit(a, b, negative_wins)
    x = np.zeros(40, dtype)
    y = np.zeros(40, dtype)
    x[::2] = -0.0
    y[1::2] = -0.0
    res = ufunc(x[::2], y[::2])
    assert_array_equal(np.signbit(res), expected_signbit(-0.0, 0.0, negative_wins))
    res = ufunc(x[::-1], y)
    ref = [expected_signbit(p, q, negative_wins) for p, q in zip(x[::-1], y)]
    assert_array_equal(np.signbit(res), ref)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("ufunc,negative_wins", OPS)
def test_reduce_and_accumulate(dtype, n, ufunc, negative_wins):
    for pos in range(0, n, max(1, n // 5)):
        base = np.full(n, 0.0 if negative_wins else -0.0, dtype)
        base[pos] = -0.0 if negative_wins else 0.0
        assert np.signbit(ufunc.reduce(base)) == negative_wins
        acc = ufunc.accumulate(base)
        assert_array_equal(np.signbit(acc[pos:]), negative_wins)
    only = np.full(n, 0.0 if negative_wins else -0.0, dtype)
    assert np.signbit(ufunc.reduce(only)) == (not negative_wins)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("ufunc,negative_wins", OPS)
def test_at(dtype, ufunc, negative_wins):
    start = 0.0 if negative_wins else -0.0
    a = np.full(4, start, dtype)
    ufunc.at(a, [1, 1, 3], np.array([-start, start, -start], dtype))
    assert_array_equal(np.signbit(a), [not negative_wins, negative_wins,
                                       not negative_wins, negative_wins])


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("ufunc,negative_wins", OPS)
def test_nan_and_values_unchanged(dtype, ufunc, negative_wins):
    vals = np.array([-np.inf, -2, -0.5, -0.0, 0.0, 0.5, 2, np.inf, np.nan], dtype)
    for n in (1, 9, 70):
        x = np.tile(vals, n)
        for y in (x[::-1], np.roll(x, 3)):
            res = ufunc(x, y)
            fn = np.maximum if ufunc in (np.maximum, np.fmax) else np.minimum
            with np.errstate(invalid="ignore"):
                ref = fn(x.astype(np.float64), y.astype(np.float64))
            if ufunc in (np.fmax, np.fmin):
                ref = np.where(np.isnan(x), y, np.where(np.isnan(y), x, ref))
            assert_array_equal(res.astype(np.float64), ref)


@pytest.mark.parametrize("dtype", FLOATS)
def test_min_max_functions(dtype):
    a = np.array([0.0, -0.0, 0.0] * 30, dtype)
    assert np.signbit(a.min()) and not np.signbit(a.max())
    assert np.signbit(np.nanmin(a)) and not np.signbit(np.nanmax(a))
    b = np.array([-0.0, 0.0, -0.0] * 30, dtype)
    assert np.signbit(b.min()) and not np.signbit(b.max())
    assert np.signbit(np.amin(b[::-1])) and not np.signbit(np.amax(b[::-1]))


@pytest.mark.parametrize("zero", [-0.0, 0.0])
@pytest.mark.parametrize("ufunc,negative_wins", OPS)
def test_float16_exhaustive(ufunc, negative_wins, zero):
    x = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    for a, b in ((x, np.full_like(x, zero)), (np.full_like(x, zero), x)):
        res = ufunc(a, b)
        z = (a == 0) & (b == 0)
        both = np.signbit(a) & np.signbit(b)
        either = np.signbit(a) | np.signbit(b)
        assert_array_equal(np.signbit(res)[z], (either if negative_wins else both)[z])
        nz = ~z & ~np.isnan(a) & ~np.isnan(b)
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        ref = np.minimum(a64, b64) if negative_wins else np.maximum(a64, b64)
        assert_array_equal(res.astype(np.float64)[nz], ref[nz])
