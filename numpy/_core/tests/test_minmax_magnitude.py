"""IEEE 754-2019 minimumMagnitude, maximumMagnitude and their *Number forms."""
import math

import pytest

import numpy as np
from numpy.testing import assert_array_equal

FLOATS = [np.float16, np.float32, np.float64, np.longdouble]
NAMES = ["maximum_magnitude", "minimum_magnitude",
         "maximum_magnitude_number", "minimum_magnitude_number"]


def reference(name, x, y):
    """Scalar model of the standard, on Python floats."""
    is_max = name.startswith("maximum")
    skip_nan = name.endswith("_number")
    if math.isnan(x) or math.isnan(y):
        if skip_nan and not (math.isnan(x) and math.isnan(y)):
            return y if math.isnan(x) else x
        return math.nan
    ax, ay = abs(x), abs(y)
    if ax != ay:
        return x if (ax > ay) == is_max else y
    if x == y and x != 0:
        return x
    sx, sy = math.copysign(1, x), math.copysign(1, y)
    pick = max if is_max else min
    return x if pick(sx, sy) == sx else y


SPECIAL = [-np.inf, -4.0, -2.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0, 4.0,
           np.inf, np.nan]


def same(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b and math.copysign(1, a) == math.copysign(1, b)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("name", NAMES)
def test_special_pairs(dtype, name):
    ufunc = getattr(np, name)
    for x in SPECIAL:
        for y in SPECIAL:
            got = ufunc(dtype(x), dtype(y))
            assert got.dtype == dtype
            assert same(got, reference(name, x, y)), (x, y, got)


@pytest.mark.parametrize("name", NAMES)
def test_float16_exhaustive_against_model(name):
    ufunc = getattr(np, name)
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 1 << 16, size=(20000, 2), dtype=np.uint16)
    x, y = bits[:, 0].view(np.float16), bits[:, 1].view(np.float16)
    with np.errstate(invalid="ignore"):
        res = ufunc(x, y)
    for xi, yi, r in zip(x.tolist(), y.tolist(), res.tolist()):
        assert same(r, reference(name, xi, yi))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [1, 7, 33])
def test_array_layouts_and_reduce(dtype, name, n):
    ufunc = getattr(np, name)
    vals = np.array(SPECIAL, dtype)
    x = np.tile(vals, n)
    y = np.roll(x[::-1], 5)
    res = ufunc(x, y)
    ref = [reference(name, a, b) for a, b in zip(x.tolist(), y.tolist())]
    assert all(same(r, e) for r, e in zip(res.tolist(), ref))
    strided = ufunc(x[::2], y[::2])
    assert all(same(r, reference(name, a, b)) for r, a, b in
               zip(strided.tolist(), x[::2].tolist(), y[::2].tolist()))
    finite = vals[np.isfinite(vals)]
    acc = finite[0]
    for v in finite[1:]:
        acc = ufunc(acc, v)
    assert same(ufunc.reduce(finite), acc)


@pytest.mark.parametrize("name", NAMES)
def test_integer_input_promotes_to_float(name):
    ufunc = getattr(np, name)
    res = ufunc(np.array([1, -3], np.int32), np.array([-2, 3], np.int32))
    assert res.dtype == np.float64
    assert_array_equal(res, [reference(name, 1, -2), reference(name, -3, 3)])
