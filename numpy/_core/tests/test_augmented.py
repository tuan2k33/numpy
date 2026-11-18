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
ALL_FLOATS = FLOATS + [np.longdouble]


def _fr(x):
    return Fraction(*np.asarray(x)[()].as_integer_ratio())


def round_ties_zero(value, dtype):
    """Round an exact Fraction to `dtype`: nearest, ties toward zero."""
    info = np.finfo(dtype)
    p, emin, emax = info.nmant + 1, info.minexp, info.maxexp - 1
    neg = value < 0
    a = abs(value)
    if a == 0:
        return -dtype(0) if neg else dtype(0)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    shift = max(e, emin) - p + 1
    n, r = divmod(a, Fraction(2) ** shift)
    if 2 * r > Fraction(2) ** shift:
        n += 1
    if n * Fraction(2) ** shift > (2 - Fraction(2) ** (1 - p)) * Fraction(2) ** emax:
        res = dtype(np.inf)
    else:
        res = np.ldexp(dtype(int(n)), shift).astype(dtype)
    return -res if neg else res


def augmented_model(name, x, y, dtype):
    """IEEE 754-2019 augmented operation on Fractions, as a (h, t) pair."""
    ufunc, op = OPS[name]
    with np.errstate(all="ignore"):
        plain = (dtype(x) + dtype(y) if name == "augmented_add" else
                 dtype(x) - dtype(y) if name == "augmented_subtract" else
                 dtype(x) * dtype(y))
    if not (np.isfinite(x) and np.isfinite(y)):
        return plain, plain
    exact = op(_fr(x), _fr(y))
    if exact == 0:
        return plain, plain
    h = round_ties_zero(exact, dtype)
    if not np.isfinite(h):
        return h, h
    w = exact - _fr(h)
    if w == 0:
        return h, np.copysign(dtype(0), h)
    return h, round_ties_zero(w, dtype)


def bits(a):
    """Sign and exact value of every element (NaNs compare equal)."""
    a = np.atleast_1d(np.asarray(a))
    return [("nan",) if np.isnan(v) else
            (bool(np.signbit(v)), str(v) if np.isinf(v) else _fr(v))
            for v in a]


def check_error(h, t, exact, dtype):
    err = exact - _fr(h)
    exp = np.copysign(dtype(0), h) if err == 0 else round_ties_zero(err, dtype)
    assert bits(np.asarray(t)) == bits(np.asarray(exp)), (h, t, exact)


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
            with np.errstate(over="ignore"):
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


class TestAugmentedStandard:
    """Edge cases of IEEE 754-2019 section 9.5, against `augmented_model`."""

    def check_all(self, name, xs, ys, dtype):
        ufunc = OPS[name][0]
        with np.errstate(all="ignore"):
            h, t = ufunc(np.array(xs, dtype), np.array(ys, dtype))
        for x, y, hh, tt in zip(np.array(xs, dtype), np.array(ys, dtype), h, t):
            eh, et = augmented_model(name, x, y, dtype)
            assert bits(np.asarray(hh)) == bits(np.asarray(eh)), (name, x, y, hh, eh)
            assert bits(np.asarray(tt)) == bits(np.asarray(et)), (name, x, y, tt, et)

    @pytest.mark.parametrize("dtype", ALL_FLOATS)
    @pytest.mark.parametrize("name", sorted(OPS))
    def test_overflow_midpoint_stays_at_max(self, name, dtype):
        info = np.finfo(dtype)
        big = info.max
        half_ulp = (big - np.nextafter(big, dtype(0))) / 2
        if name == "augmented_multiply":
            # max + half ulp = (2**(p+1) - 1) * 2**(emax - p), split into
            # two factors that fit in p bits
            p = info.nmant + 1
            n = 2 ** (p + 1) - 1
            f = next(d for d in range(3, 1 << 20, 2) if n % d == 0)
            a, b = dtype(n // f), dtype(f)
            assert _fr(a) * _fr(b) == n
            scale = info.maxexp - 1 - p
            xs, ys = [np.ldexp(a, scale), -np.ldexp(a, scale)], [b, b]
        else:
            other = -half_ulp if name == "augmented_subtract" else half_ulp
            xs, ys = [big, -big], [other, -other]
        with np.errstate(all="raise"):
            h, t = OPS[name][0](np.array(xs, dtype), np.array(ys, dtype))
        assert (np.abs(h) == big).all() and (np.abs(t) == half_ulp).all()
        self.check_all(name, xs, ys, dtype)
        with np.errstate(over="raise"):
            with pytest.raises(FloatingPointError):
                OPS[name][0](dtype(xs[0]), dtype(ys[0]) * 2)

    @pytest.mark.parametrize("dtype", ALL_FLOATS)
    def test_tail_zero_takes_sign_of_head(self, dtype):
        xs = [-0.0, -3.0, 2.0, -0.5, 1.0]
        ys = [-0.0, 0.0, -0.5, 0.25, -1.0]
        self.check_all("augmented_add", xs, ys, dtype)
        self.check_all("augmented_multiply", xs, ys, dtype)
        h, t = np.augmented_add(dtype(-3), dtype(0))
        assert np.signbit(t)
        h, t = np.augmented_multiply(dtype(-3), dtype(0.5))
        assert np.signbit(t)

    @pytest.mark.parametrize("dtype", ALL_FLOATS)
    def test_underflowing_products(self, dtype):
        info = np.finfo(dtype)
        rng = np.random.default_rng(13)
        n = 300
        tiny = info.smallest_normal
        p = info.nmant + 1
        mags = rng.uniform(-1, 1, n) * 2.0 ** rng.integers(-p - 2, p + 2, n)
        xs = np.array(mags, dtype) * tiny
        ys = np.array(rng.uniform(-2, 2, n), dtype)
        xs = np.concatenate([xs, xs * dtype(2) ** p])
        ys = np.concatenate([ys, ys / dtype(2) ** p])
        self.check_all("augmented_multiply", xs, ys, dtype)

    @pytest.mark.parametrize("dtype", ALL_FLOATS)
    def test_tail_midpoint_on_subnormal_grid(self, dtype):
        # x * y = h + (odd/2) * smallest_subnormal: the tail is a midpoint
        info = np.finfo(dtype)
        sub = info.smallest_subnormal
        p = info.nmant + 1
        xs, ys = [], []
        for odd in (1, 3, 5, 7):
            x = np.ldexp(dtype(1) + dtype(odd) * dtype(2.0) ** (1 - p), 0)
            y = sub * dtype(2) ** (p - 2) * dtype(1.5)
            xs += [x, -x]
            ys += [y, y]
        self.check_all("augmented_multiply", xs, ys, dtype)

    def test_fp_ieee_cases(self):
        # cases from the fp-ieee Haskell package test suite
        f32 = [("0x1.b8508p-130", "-0x1.93994p-4", "-0x1.5b17p-133", "-0x0p+0"),
               ("0x1.5433bcp-126", "-0x1.69a04p-1", "-0x1.e091e8p-127", "-0x0p+0"),
               ("0x1.c7363p-128", "-0x1.c5d164p-1", "-0x1.937b98p-128", "-0x0p+0"),
               ("-0x1.a31946p0", "-0x1p-127", "0x1.a31944p-127", "0x0p+0"),
               ("0x1.cp1", "0x1.24924ap-1", "0x1p1", "0x1.8p-24"),
               ("0x1.cp1", "-0x1.24924ap-1", "-0x1p1", "-0x1.8p-24")]
        f64 = [("-0x1.3deed726aad4p-1023", "0x1.e179bde0a1dd2p-1",
                "-0x1.2afa79f9d38c6p-1023", "0x0p+0"),
               ("-0x1.8eb0e02044f68p-1022", "-0x1.c93b83a5751c8p-2",
                "0x1.640b37f1b9d02p-1023", "-0x0p+0"),
               ("0x1.b877a1cd61478p-1023", "-0x1.7a77bb9df06dap-1",
                "-0x1.459753aa4d2bep-1023", "-0x0p+0"),
               ("-0x1.d25f2402fe726p-1", "-0x1.0b42f4e9eb842p-1",
                "0x1.e6e335433c1f9p-2", "-0x1.bb70c80f1834p-58")]
        for dtype, cases in ((np.float32, f32), (np.float64, f64)):
            for x, y, eh, et in cases:
                h, t = np.augmented_multiply(dtype(float.fromhex(x)),
                                             dtype(float.fromhex(y)))
                assert bits(np.asarray(h)) == bits(np.asarray(dtype(float.fromhex(eh))))
                assert bits(np.asarray(t)) == bits(np.asarray(dtype(float.fromhex(et))))
        h, t = np.augmented_add(-0.0, -0.0)
        assert np.signbit(h) and np.signbit(t)

    @pytest.mark.parametrize("dtype", ALL_FLOATS)
    @pytest.mark.parametrize("name", sorted(OPS))
    def test_random_against_model(self, name, dtype):
        a, b, c = samples(dtype, 300, seed=21)
        self.check_all(name, a, b, dtype)
        self.check_all(name, a, c if name != "augmented_subtract" else -c, dtype)
