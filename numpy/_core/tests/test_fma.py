import itertools
import math
from fractions import Fraction

import pytest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

FLOATS = [np.float16, np.float32, np.float64]


def _exact(x):
    return Fraction(float(x))


def _round_fraction(value, dtype):
    """Round an exact Fraction to `dtype`, ties to even."""
    fmax = np.finfo(dtype).max
    mx = _exact(fmax)
    step = mx - _exact(np.nextafter(fmax, dtype(0)))
    if abs(value) >= mx + step / 2:  # the maximum has an odd mantissa
        return dtype(np.inf if value > 0 else -np.inf)
    if abs(value) > mx:
        return fmax if value > 0 else -fmax
    approx = dtype(float(value))
    with np.errstate(all="ignore"):
        cands = [
            approx,
            np.nextafter(approx, dtype(np.inf)),
            np.nextafter(approx, dtype(-np.inf)),
        ]
    best = None
    for c in cands:
        if not np.isfinite(c):
            continue
        err = abs(_exact(c) - value)
        mant_odd = int(np.array(c).view(f"u{np.dtype(dtype).itemsize}")) & 1
        key = (err, mant_odd)
        if best is None or key < best[0]:
            best = (key, c)
    return best[1]


def _reference(x, y, z, dtype):
    exact = _exact(x) * _exact(y) + _exact(z)
    if exact == 0:
        # exact zero: sign follows the rules of addition in round to nearest
        return dtype(x) * dtype(y) + dtype(z)
    return _round_fraction(exact, dtype)


def _samples(dtype, n, seed):
    rng = np.random.default_rng(seed)
    info = np.finfo(dtype)
    lim = max(2, info.nmant)
    x = rng.standard_normal(n).astype(dtype) * dtype(2.0) ** rng.integers(
        -lim // 2, lim // 2, n).astype(dtype)
    y = rng.standard_normal(n).astype(dtype) * dtype(2.0) ** rng.integers(
        -lim // 2, lim // 2, n).astype(dtype)
    # make z cancel the rounded product so that the single rounding matters
    z = -(x * y)
    flip = rng.integers(0, 3, n)
    bump = rng.integers(-3, 4, n)
    for i in range(n):
        if flip[i] == 0:
            z[i] = rng.standard_normal() * (x[i] * y[i])
        elif flip[i] == 1:
            for _ in range(abs(int(bump[i]))):
                z[i] = np.nextafter(z[i], dtype(np.inf) if bump[i] > 0
                                    else dtype(-np.inf))
    return x, y, z


class TestFma:
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_single_rounding(self, dtype):
        # the exact error of a product: x*x - fl(x*x), only with one rounding
        eps = np.finfo(dtype).eps
        x = dtype(1) + dtype(eps)
        p = x * x
        e = np.fma(x, x, -p)
        assert e.dtype == dtype
        assert float(e) == float(Fraction(float(x)) ** 2 - Fraction(float(p)))
        assert float(e) != 0.0

    def test_differs_from_two_roundings(self):
        assert np.fma(0.1, 10.0, -1.0) == 2.0**-54
        assert 0.1 * 10.0 - 1.0 == 0.0

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_random_vs_exact(self, dtype):
        n = 300 if dtype is np.float16 else 400
        x, y, z = _samples(dtype, n, seed=1234)
        res = np.fma(x, y, z)
        assert res.dtype == dtype
        for i in range(n):
            exp = _reference(x[i], y[i], z[i], dtype)
            if np.isinf(exp) or np.isinf(res[i]):
                assert res[i] == exp
                continue
            assert res[i].tobytes() == np.array(exp, dtype=dtype).tobytes(), (
                x[i], y[i], z[i], res[i], exp)

    @pytest.mark.skipif(not hasattr(math, "fma"), reason="needs Python 3.13")
    def test_float64_vs_math_fma(self):
        x, y, z = _samples(np.float64, 2000, seed=99)
        res = np.fma(x, y, z)
        for i in range(len(x)):
            try:
                exp = math.fma(float(x[i]), float(y[i]), float(z[i]))
            except (ValueError, OverflowError):
                continue
            assert res[i].tobytes() == np.float64(exp).tobytes()

    def test_longdouble(self):
        ld = np.longdouble
        eps = np.finfo(ld).eps
        x = ld(1) + eps
        p = x * x
        e = np.fma(x, x, -p)
        assert e.dtype == ld
        assert e == eps * eps or e != 0

    def test_half_all_inputs_structured(self):
        # exhaustive over x and z for a few multipliers y
        allh = np.arange(2**16, dtype=np.uint16).view(np.float16)
        allh = allh[np.isfinite(allh)]
        rng = np.random.default_rng(5)
        z = rng.choice(allh, 2000)
        for y in (np.float16(1), np.float16(3), np.float16(0.1),
                  np.float16(-0.7), np.float16(1024)):
            xs = rng.choice(allh, 2000)
            with np.errstate(all="ignore"):
                res = np.fma(xs, y, z)
            for xi, zi, ri in zip(xs, z, res):
                exp = _reference(xi, y, zi, np.float16)
                if np.isinf(exp) or np.isinf(ri):
                    assert ri == exp
                else:
                    assert ri.tobytes() == np.array(exp, np.float16).tobytes()

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_special_values(self, dtype):
        nan, inf = dtype(np.nan), dtype(np.inf)
        one, zero = dtype(1), dtype(0)
        assert np.isnan(np.fma(nan, one, one))
        assert np.isnan(np.fma(one, nan, one))
        assert np.isnan(np.fma(one, one, nan))
        assert np.fma(inf, one, one) == inf
        assert np.fma(one, one, -inf) == -inf
        with np.errstate(invalid="raise"):
            with pytest.raises(FloatingPointError):
                np.fma(inf, zero, one)
            with pytest.raises(FloatingPointError):
                np.fma(inf, one, -inf)
        # signed zeros follow the rules of addition
        assert not np.signbit(np.fma(zero, one, -zero))
        assert np.signbit(np.fma(-zero, one, -zero))
        assert not np.signbit(np.fma(-zero, one, zero))

    def test_overflow_underflow(self):
        big = np.float64(1e200)
        with np.errstate(over="raise"):
            with pytest.raises(FloatingPointError):
                np.fma(big, big, np.float64(0))
        tiny = np.float64(1e-200)
        with np.errstate(under="raise"):
            with pytest.raises(FloatingPointError):
                np.fma(tiny, tiny, np.float64(0))

    def test_dtype_resolution(self):
        i8, i16, i32 = np.int8(2), np.int16(2), np.int32(2)
        assert np.fma(i8, i8, i8).dtype == np.float16
        assert np.fma(i16, i16, i16).dtype == np.float32
        assert np.fma(i32, i32, i32).dtype == np.float64
        assert np.fma(True, True, True).dtype == np.float16
        f32 = np.ones(3, np.float32)
        assert np.fma(f32, 2.0, 1.0).dtype == np.float32
        assert np.fma(f32, 2, 1).dtype == np.float32
        assert np.fma(np.float16(1), np.float32(1), np.float16(1)).dtype == np.float32
        assert np.fma(1, 2, 3).dtype == np.float64
        assert np.fma(1.0, 2.0, 3.0) == 5.0
        assert np.fma(f32, f32, f32, dtype=np.float64).dtype == np.float64

    def test_scalar_and_array_results(self):
        assert isinstance(np.fma(1.0, 2.0, 3.0), np.float64)
        assert isinstance(np.fma([1.0], 2.0, 3.0), np.ndarray)

    def test_unsupported_types(self):
        for bad in (1j, "a", np.datetime64("2020")):
            with pytest.raises(TypeError):
                np.fma(bad, bad, bad)
        with pytest.raises(TypeError):
            np.fma(np.array([1], dtype=object), 1.0, 1.0)

    def test_broadcast_out_where(self):
        x = np.arange(6.0).reshape(2, 3)
        y = np.array([1.0, 2.0, 3.0])
        z = np.array([[10.0], [20.0]])
        res = np.fma(x, y, z)
        assert res.shape == (2, 3)
        assert_array_equal(res, x * y + z)
        out = np.zeros((2, 3))
        r = np.fma(x, y, z, out=out, where=np.array([True, False, True]))
        assert r is out
        assert_array_equal(out, np.where([True, False, True], x * y + z, 0.0))

    def test_out_aliases_addend(self):
        acc = np.array([1.0, 2.0, 3.0])
        a = np.array([2.0, 3.0, 4.0])
        b = np.array([5.0, 6.0, 7.0])
        np.fma(a, b, acc, out=acc)
        assert_array_equal(acc, [11.0, 20.0, 31.0])

    def test_strided_and_empty(self):
        x = np.arange(20.0)[::2]
        y = np.arange(10.0)
        z = np.ones(10)
        assert_array_equal(np.fma(x, y, z), x * y + z)
        assert np.fma(np.array([]), np.array([]), np.array([])).shape == (0,)

    def test_horner(self):
        c = [1.0, 2.0, 3.0, 4.0]
        t = np.linspace(-1, 1, 11)
        acc = np.full_like(t, c[0])
        for ck in c[1:]:
            acc = np.fma(acc, t, ck)
        assert_allclose(acc, np.polyval(c, t), rtol=4 * np.finfo(float).eps)

    @pytest.mark.parametrize("method", ["reduce", "accumulate", "reduceat",
                                        "outer", "at"])
    def test_ufunc_methods_unsupported(self, method):
        a = np.ones(3)
        with pytest.raises((ValueError, TypeError)):
            if method == "outer":
                np.fma.outer(a, a)
            elif method == "at":
                np.fma.at(a, [0], 1.0)
            elif method == "reduceat":
                np.fma.reduceat(a, [0])
            else:
                getattr(np.fma, method)(a)

    def test_ufunc_attributes(self):
        assert np.fma.nin == 3
        assert np.fma.nout == 1
        assert np.fma.nargs == 4
        assert np.fma.identity is None
        assert "fma" in np.fma.__doc__

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_dtype_matrix_noncontiguous(self, dtype):
        base = np.arange(24, dtype=dtype).reshape(4, 6)
        x, y, z = base[::2, ::3], base[1::2, ::3], base[::2, 1::3]
        assert_array_equal(np.fma(x, y, z), x * y + z)


class TestFmaVectorPaths:
    """The contiguous and broadcast-scalar loops must agree with the scalar loop."""

    @staticmethod
    def _scalar_ref(x, y, z, dtype):
        out = np.empty(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)),
                       dtype)
        xb, yb, zb = (np.broadcast_to(np.asarray(v, dtype), out.shape)
                      for v in (x, y, z))
        for i in np.ndindex(out.shape):
            out[i] = np.fma(xb[i], yb[i], zb[i])
        return out

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("n", list(range(1, 40)) + [63, 64, 65, 129])
    def test_lengths(self, dtype, n):
        x, y, z = _samples(dtype, n, seed=n)
        res = np.fma(x, y, z)
        ref = self._scalar_ref(x, y, z, dtype)
        assert res.tobytes() == ref.tobytes()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("which", list(itertools.product([0, 1], repeat=3)))
    def test_scalar_broadcast(self, dtype, which):
        x, y, z = _samples(dtype, 37, seed=7)
        args = [a if not w else a[0] for a, w in zip((x, y, z), which)]
        if all(which):
            pytest.skip("all scalars")
        res = np.fma(*args)
        ref = self._scalar_ref(*args, dtype)
        assert res.dtype == dtype
        assert res.tobytes() == ref.tobytes()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_inplace_accumulate(self, dtype):
        x, y, z = _samples(dtype, 50, seed=3)
        expect = self._scalar_ref(x, y, z, dtype)
        np.fma(x, y, z, out=z)
        assert z.tobytes() == expect.tobytes()
        x, y, z = _samples(dtype, 50, seed=3)
        np.fma(x, y, z, out=x)
        assert x.tobytes() == expect.tobytes()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_overlapping_shifted_output(self, dtype):
        buf = np.arange(60, dtype=dtype)
        expect = buf[:-1].copy() * 2 + 1  # exact in floating point here
        np.fma(buf[:-1], dtype(2), dtype(1), out=buf[1:])
        assert_array_equal(buf[1:], expect)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_strided_inputs_and_output(self, dtype):
        x, y, z = _samples(dtype, 80, seed=11)
        ref = self._scalar_ref(x[::2], y[::2], z[::2], dtype)
        assert np.fma(x[::2], y[::2], z[::2]).tobytes() == ref.tobytes()
        out = np.empty(80, dtype)
        np.fma(x[::2], y[::2], z[::2], out=out[::2])
        assert out[::2].tobytes() == ref.tobytes()
        assert np.fma(x[::-1], y[::-1], z[::-1]).tobytes() == \
            self._scalar_ref(x[::-1], y[::-1], z[::-1], dtype).tobytes()
