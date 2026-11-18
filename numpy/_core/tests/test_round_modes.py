import math
import struct

import pytest

import numpy as np
from numpy.testing import assert_array_equal

MODES = ["ties_even", "ties_away", "ties_zero",
         "toward_positive", "toward_negative", "toward_zero"]
UFUNC = {
    "ties_even": np.rint,
    "ties_away": np.round_ties_away,
    "ties_zero": np.round_ties_zero,
    "toward_positive": np.ceil,
    "toward_negative": np.floor,
    "toward_zero": np.trunc,
}
ALIASES = {
    "half_even": "ties_even", "half_away": "ties_away", "half_zero": "ties_zero",
    "half_down": "ties_zero", "ceil": "toward_positive",
    "floor": "toward_negative", "trunc": "toward_zero",
}
FLOATS = [np.float16, np.float32, np.float64, np.longdouble]

#            +2.5  +2.1  +2.6  -2.1  -2.6  -2.5
VALUES = [2.5, 2.1, 2.6, -2.1, -2.6, -2.5]
TABLE = {
    "ties_even":       [2, 2, 3, -2, -3, -2],
    "ties_away":       [3, 2, 3, -2, -3, -3],
    "ties_zero":       [2, 2, 3, -2, -3, -2],
    "toward_positive": [3, 3, 3, -2, -2, -2],
    "toward_negative": [2, 2, 2, -3, -3, -3],
    "toward_zero":     [2, 2, 2, -2, -2, -2],
}


def reference(x, mode):
    """Round the Python float `x` (exactly representable) to an integral value."""
    if math.isnan(x) or math.isinf(x):
        return x
    t = math.trunc(x)
    frac = abs(x - t)  # exact
    sign = -1 if x < 0 else 1
    if mode == "ties_even":
        r = round(x)
    elif mode == "ties_away":
        r = t + sign * (frac >= 0.5)
    elif mode == "ties_zero":
        r = t + sign * (frac > 0.5)
    elif mode == "toward_positive":
        r = math.ceil(x)
    elif mode == "toward_negative":
        r = math.floor(x)
    else:
        r = t
    res = float(r)
    return math.copysign(0.0, x) if res == 0 else res


def bits(a):
    a = np.ascontiguousarray(a)
    if a.dtype == np.longdouble and a.dtype.itemsize > 8:
        # padding bytes are undefined; the values tested here fit in a double
        a = a.astype(np.float64)
    return a.view(f"u{a.dtype.itemsize}").tobytes()


class TestTable:
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_ufunc_table(self, mode, dtype):
        x = np.array(VALUES, dtype=dtype)
        assert_array_equal(UFUNC[mode](x), np.array(TABLE[mode], dtype=dtype))

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_round_function_table(self, mode, dtype):
        x = np.array(VALUES, dtype=dtype)
        res = np.round(x, mode=mode)
        assert res.dtype == dtype
        assert_array_equal(res, np.array(TABLE[mode], dtype=dtype))
        assert bits(res) == bits(UFUNC[mode](x))
        assert_array_equal(x.round(mode=mode), res)
        assert_array_equal(np.around(x, mode=mode), res)

    @pytest.mark.parametrize("alias", sorted(ALIASES))
    def test_aliases(self, alias):
        x = np.array(VALUES)
        assert_array_equal(np.round(x, mode=alias),
                           np.round(x, mode=ALIASES[alias]))

    def test_ties_zero_differs_from_toward_zero(self):
        assert np.round_ties_zero(2.6) == 3.0
        assert np.trunc(2.6) == 2.0
        assert np.round_ties_zero(-2.6) == -3.0

    def test_default_is_ties_even(self):
        x = np.array([0.5, 1.5, 2.5, 3.5, -0.5])
        assert_array_equal(np.round(x), np.round(x, mode="ties_even"))
        assert_array_equal(np.round(x), [0.0, 2.0, 2.0, 4.0, -0.0])


class TestExactness:
    @pytest.mark.parametrize("mode", MODES)
    def test_float16_exhaustive(self, mode):
        allh = np.arange(2**16, dtype=np.uint16).view(np.float16)
        with np.errstate(invalid="ignore"):  # signaling NaNs
            res = np.round(allh, mode=mode)
            direct = UFUNC[mode](allh)
        nan = np.isnan(allh)
        assert np.isnan(res[nan]).all()
        assert np.isnan(direct[nan]).all()
        ref = np.array([reference(float(v), mode) for v in allh[~nan]],
                       dtype=np.float16)
        assert bits(res[~nan]) == bits(ref)
        assert bits(direct[~nan]) == bits(ref)

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_random_and_halfway(self, mode, dtype):
        rng = np.random.default_rng(7)
        info = np.finfo(dtype)
        big = 2.0 ** (info.nmant + 1)
        x = np.concatenate([
            (rng.standard_normal(3000)
             * 10.0 ** rng.integers(-3, 8, 3000)).astype(dtype),
            np.arange(-50, 50, dtype=dtype) + dtype(0.5),
            rng.integers(-10**6, 10**6, 500).astype(dtype) + dtype(0.5),
            np.array([big, -big, big / 2, 2 * big, 0.49999997, 0.5000001, -0.49999997,
                      -0.5000001, 1e-30, -1e-30, info.max, -info.max,
                      info.smallest_subnormal, -info.smallest_subnormal],
                     dtype=dtype),
        ])
        with np.errstate(all="raise"):
            res = UFUNC[mode](x)
        ref = np.array([reference(float(v), mode) for v in x], dtype=dtype)
        assert bits(res) == bits(ref)

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_special_values(self, mode, dtype):
        x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=dtype)
        with np.errstate(all="raise"):
            res = UFUNC[mode](x)
        assert bits(res[:4]) == bits(x[:4])
        assert np.isnan(res[4])
        # the sign of a zero result follows the sign of the input
        y = np.array([0.3, -0.3, 0.5, -0.5, 0.4, -0.4], dtype=dtype)
        r = UFUNC[mode](y)
        for xv, rv in zip(y, r):
            if rv == 0:
                assert np.signbit(rv) == np.signbit(xv)

    @pytest.mark.parametrize("mode", ["ties_away", "ties_zero"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_signaling_nan(self, mode, dtype):
        if dtype is np.float64:
            snan = np.frombuffer(struct.pack("<Q", 0x7FF0000000000001), np.float64)
        else:
            snan = np.frombuffer(struct.pack("<I", 0x7F800001), np.float32)
        with np.errstate(invalid="raise"):
            with pytest.raises(FloatingPointError):
                UFUNC[mode](snan)

    @pytest.mark.parametrize("mode", ["ties_away", "ties_zero"])
    def test_no_spurious_flags(self, mode):
        x = np.array([1.5, -2.5, 1e300, 0.1, 2.0**52])
        with np.errstate(all="raise"):
            UFUNC[mode](x)


class TestDecimals:
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("decimals", [-2, -1, 1, 2, 3])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_float_matches_scaling_core(self, mode, decimals, dtype):
        rng = np.random.default_rng(decimals + 10)
        x = (rng.standard_normal(500) * 1000).astype(dtype)
        p = dtype(10.0 ** abs(decimals))
        if decimals > 0:
            ref = UFUNC[mode](x * p) / p
        else:
            ref = UFUNC[mode](x / p) * p
        res = np.round(x, decimals, mode=mode)
        assert res.dtype == dtype
        assert bits(res) == bits(ref)

    def test_known_artefacts_of_the_scaling_core_are_kept(self):
        # x * 10**d is rounded before rounding to an integer: not corrected
        assert np.round(2.675, 2) == 2.68
        assert np.round(6.35, 1) == 6.4
        assert np.round(2.675, 2, mode="ties_even") == 2.68

    @pytest.mark.parametrize("mode", MODES)
    def test_integers(self, mode):
        a = np.array([25, 15, 5, -5, -15, -25, 21, 29, -21, -29])
        expect = {
            "ties_even":       [20, 20, 0, 0, -20, -20, 20, 30, -20, -30],
            "ties_away":       [30, 20, 10, -10, -20, -30, 20, 30, -20, -30],
            "ties_zero":       [20, 10, 0, 0, -10, -20, 20, 30, -20, -30],
            "toward_positive": [30, 20, 10, 0, -10, -20, 30, 30, -20, -20],
            "toward_negative": [20, 10, 0, -10, -20, -30, 20, 20, -30, -30],
            "toward_zero":     [20, 10, 0, 0, -10, -20, 20, 20, -20, -20],
        }[mode]
        res = np.round(a, -1, mode=mode)
        assert res.dtype == a.dtype
        assert_array_equal(res, expect)
        assert_array_equal(np.round(a, 2, mode=mode), a)
        assert_array_equal(np.round(a, mode=mode), a)

    @pytest.mark.parametrize("mode", MODES)
    def test_complex(self, mode):
        z = np.array([2.5 + 2.6j, -2.5 - 2.1j])
        res = np.round(z, mode=mode)
        assert_array_equal(res.real, UFUNC[mode](z.real))
        assert_array_equal(res.imag, UFUNC[mode](z.imag))


class TestInterface:
    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="mode must be one of"):
            np.round(np.ones(2), mode="nearest")
        with pytest.raises(ValueError, match="mode must be one of"):
            np.ones(2).round(mode="nearest")
        with pytest.raises(TypeError, match="mode must be a string"):
            np.ones(2).round(mode=1)

    def test_mode_is_keyword_only(self):
        with pytest.raises(TypeError):
            np.ones(2).round(0, None, "ties_even")

    @pytest.mark.parametrize("mode", MODES)
    def test_out(self, mode):
        x = np.array(VALUES)
        out = np.empty_like(x)
        res = np.round(x, out=out, mode=mode)
        assert res is out
        assert_array_equal(out, TABLE[mode])
        out2 = np.empty_like(x)
        x.round(0, out2, mode=mode)
        assert_array_equal(out2, TABLE[mode])

    @pytest.mark.parametrize("mode", MODES)
    def test_scalar_and_list(self, mode):
        assert np.round(2.5, mode=mode) == TABLE[mode][0]
        assert np.round(np.float32(-2.6), mode=mode) == TABLE[mode][4]
        assert_array_equal(np.round(VALUES, mode=mode), TABLE[mode])
        assert np.float64(2.5).round(mode=mode) == TABLE[mode][0]

    def test_python_round_unchanged(self):
        assert round(np.float64(2.5)) == 2

    def test_ufunc_dtypes_and_out(self):
        for uf in (np.round_ties_away, np.round_ties_zero):
            assert uf(np.int8(3)).dtype == np.float16
            assert uf(np.int16(3)).dtype == np.float32
            assert uf(np.int32(3)).dtype == np.float64
            assert uf(True).dtype == np.float16
            out = np.empty(3)
            uf(np.array([0.5, 1.5, 2.5]), out=out)
            assert out.dtype == np.float64
            assert np.isnan(uf(np.nan))
            with pytest.raises(TypeError):
                uf(1j)
            with pytest.raises(TypeError):
                uf("a")
            assert uf.nin == 1 and uf.nout == 1
            assert uf.__module__ == "numpy"

    def test_where_and_strides(self):
        x = np.arange(-6, 6) / 2
        out = np.full(12, 99.0)
        np.round_ties_away(x, out=out, where=x > 0)
        expect = [reference(float(v), "ties_away") if v > 0 else 99.0 for v in x]
        assert_array_equal(out, expect)
        s = x[::2]
        assert_array_equal(np.round_ties_zero(s), [reference(float(v), "ties_zero")
                                                   for v in s])


def test_masked_round_mode():
    x = np.ma.array([0.5, 1.5, -2.5, 2.7], mask=[0, 0, 1, 0])
    r = np.ma.round(x, mode="ties_away")
    assert isinstance(r, np.ma.MaskedArray)
    assert_array_equal(r.mask, [False, False, True, False])
    assert_array_equal(r.compressed(), [1.0, 2.0, 3.0])
    assert_array_equal(x.round(mode="toward_negative").compressed(), [0.0, 1.0, 2.0])
    assert_array_equal(np.round(x, mode="toward_zero").compressed(), [0.0, 1.0, 2.0])
    out = np.ma.empty(4)
    np.ma.round(x, out=out, mode="toward_positive")
    assert_array_equal(out.mask, x.mask)
    assert_array_equal(out.compressed(), [1.0, 2.0, 3.0])
