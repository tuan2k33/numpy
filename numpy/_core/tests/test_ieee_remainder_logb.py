"""IEEE 754 remainder and logB."""
import math

import pytest

import numpy as np
from numpy.testing import assert_array_equal

FLOATS = [np.float16, np.float32, np.float64, np.longdouble]


def same(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b and math.copysign(1, a) == math.copysign(1, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_remainder_matches_math(dtype):
    rng = np.random.default_rng(7)
    x = (rng.standard_normal(20000) * 10.0 ** rng.integers(-6, 7, 20000)).astype(dtype)
    y = (rng.standard_normal(20000) * 10.0 ** rng.integers(-6, 7, 20000)).astype(dtype)
    got = np.ieee_remainder(x, y)
    # math.remainder is exact on float64, and exact results fit in dtype
    ref = [math.remainder(float(a), float(b)) for a, b in zip(x, y)]
    assert all(same(g, r) for g, r in zip(got.tolist(), ref))
    assert (np.abs(got) <= np.abs(y) / 2).all()


def test_remainder_float16_exhaustive_divisors():
    x = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    x = x[np.isfinite(x)]
    for d in (1.0, 0.75, 3.0, 1e-3, 1000.0):
        got = np.ieee_remainder(x, np.float16(d))
        ref = [math.remainder(float(a), float(np.float16(d))) for a in x.tolist()]
        assert all(same(g, r) for g, r in zip(got.tolist(), ref))


@pytest.mark.parametrize("dtype", FLOATS)
def test_remainder_ties_and_specials(dtype):
    x = np.array([5, 7, -7, 6, 1, 3, -0.0, 0.0, 2.5], dtype)
    y = np.array([3, 3, 3, 4, 2, 2, 1, -1, np.inf], dtype)
    res = np.ieee_remainder(x, y)
    for r, e in zip(res.tolist(), [-1, 1, -1, -2, 1, -1, -0.0, 0.0, 2.5]):
        assert same(r, e)
    with np.errstate(invalid="raise"):
        for a, b in ((1, 0), (np.inf, 1), (np.inf, np.inf)):
            with pytest.raises(FloatingPointError):
                np.ieee_remainder(dtype(a), dtype(b))
    assert np.isnan(np.ieee_remainder(dtype(np.nan), dtype(1)))


@pytest.mark.parametrize("dtype", FLOATS)
def test_logb_values(dtype):
    fi = np.finfo(dtype)
    x = np.array([1, 0.75, 8, -1000, fi.smallest_normal, fi.smallest_subnormal,
                  fi.max, np.inf, -np.inf], dtype)
    expected = [0, -1, 3, 9, fi.minexp, fi.minexp - fi.nmant, fi.maxexp - 1,
                np.inf, np.inf]
    assert_array_equal(np.logb(x), np.array(expected, dtype))
    assert np.logb(x).dtype == dtype
    assert np.isnan(np.logb(dtype(np.nan)))
    with np.errstate(divide="raise"):
        for z in (0.0, -0.0):
            with pytest.raises(FloatingPointError):
                np.logb(dtype(z))
    with np.errstate(divide="ignore"):
        assert np.logb(dtype(0)) == -np.inf


def test_logb_float16_exhaustive():
    x = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    x = x[np.isfinite(x) & (x != 0)]
    got = np.logb(x).astype(np.float64)
    ref = np.array([math.frexp(v)[1] - 1 for v in x.astype(np.float64).tolist()])
    assert_array_equal(got, ref)


def test_integer_input():
    assert_array_equal(np.logb(np.array([1, 8, 1000], np.int64)), [0.0, 3.0, 9.0])
    assert np.ieee_remainder(np.int32(7), np.int32(2)).dtype == np.float64
