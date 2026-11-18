"""IEEE 754 compareSignaling* and the NaN payload operations."""
import operator

import pytest

import numpy as np
from numpy.testing import assert_array_equal

FLOATS = [np.float16, np.float32, np.float64, np.longdouble]
SIGNALING = {
    "signaling_less": operator.lt, "signaling_less_equal": operator.le,
    "signaling_greater": operator.gt, "signaling_greater_equal": operator.ge,
    "signaling_equal": operator.eq, "signaling_not_equal": operator.ne,
}
UINT = {np.float16: np.uint16, np.float32: np.uint32, np.float64: np.uint64}


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("name", sorted(SIGNALING))
def test_signaling_values_match_quiet(name, dtype):
    vals = np.array([-np.inf, -1, -0.0, 0.0, 0.5, np.inf], dtype)
    x, y = np.meshgrid(vals, vals)
    with np.errstate(invalid="raise"):
        got = getattr(np, name)(x, y)
    assert got.dtype == np.bool
    assert_array_equal(got, SIGNALING[name](x, y))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("name", sorted(SIGNALING))
def test_signaling_raises_on_any_nan(name, dtype):
    ufunc = getattr(np, name)
    for x, y in ((np.nan, 1.0), (1.0, np.nan), (np.nan, np.nan)):
        with np.errstate(invalid="raise"):
            with pytest.raises(FloatingPointError):
                ufunc(dtype(x), dtype(y))
        with np.errstate(invalid="ignore"):
            assert ufunc(dtype(x), dtype(y)) == (name == "signaling_not_equal")
    arr = np.ones(50, dtype)
    arr[37] = np.nan
    with np.errstate(invalid="raise"):
        with pytest.raises(FloatingPointError):
            ufunc(arr, dtype(0))
    # the quiet comparisons stay quiet
    with np.errstate(invalid="raise"):
        SIGNALING[name](arr, dtype(0))
        np.equal(arr, dtype(0))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_payload_roundtrip(dtype):
    nman = np.finfo(dtype).nmant
    payloads = np.array([0, 1, 2, 3, 2 ** (nman - 1) - 1, 2 ** (nman - 2)], dtype)
    with np.errstate(all="raise"):
        q = np.set_payload(payloads)
        s = np.set_payload_signaling(payloads)
        assert np.isnan(q).all() and not np.issignaling(q).any()
        assert_array_equal(np.get_payload(q), payloads)
        assert_array_equal(np.issignaling(s)[1:], True)
        assert_array_equal(np.get_payload(s)[1:], payloads[1:])
        assert not np.signbit(q).any()
    # payload 0 is not a signaling NaN (that would be infinity)
    assert np.set_payload_signaling(dtype(0)) == 0
    assert not np.signbit(np.set_payload_signaling(dtype(0)))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_payload_invalid_and_non_nan(dtype):
    nman = np.finfo(dtype).nmant
    bad = np.array([-1, 0.5, 2 ** (nman - 1), np.inf, np.nan, -0.25], dtype)
    for f in (np.set_payload, np.set_payload_signaling):
        with np.errstate(all="raise"):
            r = f(bad)
        assert_array_equal(r, 0)
        assert not np.signbit(r).any()
    x = np.array([0.0, -1.0, np.inf, -np.inf, np.finfo(dtype).max], dtype)
    assert_array_equal(np.get_payload(x), -1)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_get_payload_bits(dtype):
    ut = UINT[dtype]
    nman = np.finfo(dtype).nmant
    nexp = np.finfo(dtype).nexp
    exp = ut(((1 << nexp) - 1) << nman)
    rng = np.random.default_rng(9)
    man = rng.integers(1, 1 << nman, 2000, dtype=np.uint64).astype(ut)
    sign = (rng.integers(0, 2, 2000).astype(ut) << ut(nman + nexp))
    nans = (sign | exp | man).view(dtype)
    with np.errstate(all="raise"):
        got = np.get_payload(nans)
    assert_array_equal(got, (man & ut((1 << (nman - 1)) - 1)).astype(np.float64))


def test_payload_types():
    assert np.get_payload(np.float32(1)).dtype == np.float32
    assert np.set_payload(np.float16(3)).dtype == np.float16
    assert np.set_payload(3).dtype == np.float64
    with pytest.raises(TypeError):
        np.get_payload(np.longdouble(1))
