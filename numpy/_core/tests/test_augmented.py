import math
from fractions import Fraction

import pytest

import numpy as np
from numpy.testing import assert_array_equal

OPS = {
    "augmented_add": (np.augmented_add, lambda a, b: a + b),
    "augmented_subtract": (np.augmented_subtract, lambda a, b: a - b),
    "augmented_multiply": (np.augmented_multiply, lambda a, b: a * b),
}
FLOATS = [np.float16, np.float32, np.float64]


def _fr(x):
    return Fraction(float(x))


def round_ties_zero(value, dtype):
    """Round an exact Fraction to `dtype`: nearest, ties toward zero."""
    if value == 0:
        return dtype(0)
    approx = dtype(float(value))
    with np.errstate(all="ignore"):
        cands = [approx, np.nextafter(approx, dtype(np.inf)),
                 np.nextafter(approx, dtype(-np.inf))]
    best = None
    for c in cands:
        if not np.isfinite(c):
            continue
        key = (abs(_fr(c) - value), abs(_fr(c)))
        if best is None or key < best[0]:
            best = (key, c)
    return best[1]


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view(f"u{a.dtype.itemsize}").tobytes()


def check_error(h, t, exact, dtype):
    # t is the exact error; it is rounded only when that is not representable
    # (an underflowing product)
    err = exact - _fr(h)
    assert float(t) == float(dtype(float(err))), (h, t, exact)


def check(name, x, y, dtype):
    ufunc, op = OPS[name]
    h, t = ufunc(x, y)
    assert h.dtype == dtype and t.dtype == dtype
    exact = op(_fr(x), _fr(y))
    exp_h = round_ties_zero(exact, dtype)
    assert bits(np.asarray(h)) == bits(np.asarray(exp_h)), (name, x, y, h, exp_h)
    check_error(h, t, exact, dtype)


def samples(dtype, n, seed):
    rng = np.random.default_rng(seed)
    info = np.finfo(dtype)
    emax = max(2, info.nmant // 2)
    a = (rng.standard_normal(n).astype(dtype)
         * dtype(2.0) ** rng.integers(-emax, emax, n).astype(dtype))
    b = (rng.standard_normal(n).astype(dtype)
         * dtype(2.0) ** rng.integers(-emax, emax, n).astype(dtype))
    # near cancellation and near halfway cases
    c = np.nextafter(-a, dtype(np.inf))
    return a, b, c


class TestAugmented:
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_halfway_sum_rounds_toward_zero(self, dtype):
        eps = dtype(np.finfo(dtype).eps)
        x = dtype(1) + eps            # odd last bit
        y = eps / dtype(2)            # exact sum is halfway
        h, t = np.augmented_add(x, y)
        assert h == x and t == y      # the ordinary sum rounds to even, upward
        assert x + y > x
        h, t = np.augmented_add(-x, -y)
        assert h == -x and t == -y
        # an even last bit: both roundings agree
        h, t = np.augmented_add(dtype(1), y)
        assert h == 1 and t == y

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_halfway_product(self, dtype):
        info = np.finfo(dtype)
        k = info.nmant // 2 + 1
        x = dtype(1) + dtype(2.0) ** -k
        check("augmented_multiply", x, x, dtype)
        x2 = dtype(1) + dtype(2.0) ** -(k - 1)
        check("augmented_multiply", x2, x2, dtype)

    @pytest.mark.parametrize("name", sorted(OPS))
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_random(self, name, dtype):
        a, b, c = samples(dtype, 400, seed=3)
        with np.errstate(all="ignore"):
            for x, y in zip(a, b):
                check(name, x, y, dtype)
            for x, y in zip(a, c):
                check(name, x, y if name != "augmented_subtract" else -y, dtype)

    def test_float16_dense(self):
        rng = np.random.default_rng(0)
        allh = np.arange(2**16, dtype=np.uint16).view(np.float16)
        allh = allh[np.isfinite(allh)]
        xs = rng.choice(allh, 4000)
        ys = rng.choice(allh, 4000)
        for name in OPS:
            ufunc, op = OPS[name]
            h, t = ufunc(xs, ys)
            for x, y, hh, tt in zip(xs, ys, h, t):
                exact = op(_fr(x), _fr(y))
                if abs(exact) > 65519:  # overflow
                    continue
                assert bits(np.asarray(hh)) == bits(
                    np.asarray(round_ties_zero(exact, np.float16)))
                check_error(hh, tt, exact, np.float16)

    @pytest.mark.parametrize("name", sorted(OPS))
    def test_special_values(self, name):
        ufunc, _ = OPS[name]
        nan, inf = np.nan, np.inf
        with np.errstate(all="ignore"):
            for x, y in [(nan, 1.0), (1.0, nan), (inf, 1.0), (-inf, 2.0),
                         (1.0, inf)]:
                h, t = ufunc(x, y)
                if np.isnan(h):
                    assert np.isnan(t)
                else:
                    assert h == t and np.isinf(h)
        with np.errstate(invalid="raise"):
            with pytest.raises(FloatingPointError):
                OPS[name][0](inf, 0.0 if name == "augmented_multiply" else inf
                             if name == "augmented_subtract" else -inf)

    def test_zero_results(self):
        h, t = np.augmented_add(1.0, -1.0)
        assert h == 0 and t == 0
        h, t = np.augmented_multiply(0.0, 5.0)
        assert h == 0 and t == 0
        h, t = np.augmented_multiply(-0.0, 5.0)
        assert np.signbit(h) and t == 0

    def test_overflow_gives_the_ordinary_result(self):
        big = np.finfo(np.float64).max
        with np.errstate(over="ignore"):
            h, t = np.augmented_add(big, big)
        assert np.isinf(h) and np.isinf(t)

    def test_ufunc_properties(self):
        for name in OPS:
            uf = OPS[name][0]
            assert uf.nin == 2 and uf.nout == 2 and uf.nargs == 4
            assert uf.__module__ == "numpy" and uf.__name__ == name
            with pytest.raises((ValueError, TypeError)):
                uf.reduce(np.ones(3))
            with pytest.raises(TypeError):
                uf(1j, 1j)

    def test_dtypes_broadcasting_out(self):
        h, t = np.augmented_add(np.int8(1), np.int8(2))
        assert h.dtype == np.float16
        h, t = np.augmented_add(np.int32(1), 2)
        assert h.dtype == np.float64
        x = np.arange(6.0).reshape(2, 3)
        y = np.array([0.1, 0.2, 0.3])
        h, t = np.augmented_add(x, y)
        assert h.shape == t.shape == (2, 3)
        oh, ot = np.empty((2, 3)), np.empty((2, 3))
        r = np.augmented_add(x, y, out=(oh, ot))
        assert r[0] is oh and r[1] is ot
        assert_array_equal(oh, h)
        assert_array_equal(ot, t)
        h2, t2 = np.augmented_add(x[:, ::2], y[::2])
        assert h2.shape == (2, 2)

    def test_compensated_sum_use_case(self):
        # the pair carries the exact sum
        rng = np.random.default_rng(1)
        x = rng.standard_normal(100) * 1e8
        y = rng.standard_normal(100)
        h, t = np.augmented_add(x, y)
        for xi, yi, hi, ti in zip(x, y, h, t):
            assert Fraction(float(hi)) + Fraction(float(ti)) == \
                Fraction(float(xi)) + Fraction(float(yi))
            assert math.isfinite(hi)
