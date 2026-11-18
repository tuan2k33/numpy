"""IEEE 754 isNormal, isSubnormal and isSignaling."""
import pytest

import numpy as np
from numpy.testing import assert_array_equal

BITS = {np.float16: (np.uint16, 10, 5), np.float32: (np.uint32, 23, 8),
        np.float64: (np.uint64, 52, 11)}


def make(dtype, sign, exp, man):
    ut, nman, _ = BITS[dtype]
    return np.array((sign << (nman + BITS[dtype][2])) | (exp << nman) | man,
                    ut).view(dtype)


def classify(dtype, bits):
    """Reference class of raw bit patterns."""
    ut, nman, nexp = BITS[dtype]
    bits = bits.astype(np.uint64)
    e = (bits >> nman) & ((1 << nexp) - 1)
    m = bits & ((1 << nman) - 1)
    emax = (1 << nexp) - 1
    quiet = (m >> (nman - 1)) & 1
    normal = (e != 0) & (e != emax)
    subnormal = (e == 0) & (m != 0)
    signaling = (e == emax) & (m != 0) & (quiet == 0)
    return normal, subnormal, signaling


def test_float16_exhaustive():
    bits = np.arange(1 << 16, dtype=np.uint16)
    x = bits.view(np.float16)
    normal, subnormal, signaling = classify(np.float16, bits)
    with np.errstate(all="raise"):
        assert_array_equal(np.isnormal(x), normal)
        assert_array_equal(np.issubnormal(x), subnormal)
        assert_array_equal(np.issignaling(x), signaling)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_random_bits(dtype):
    ut = BITS[dtype][0]
    rng = np.random.default_rng(3)
    bits = rng.integers(0, np.iinfo(ut).max, size=200_000, dtype=ut,
                        endpoint=True)
    nman, nexp = BITS[dtype][1:]
    # force many special exponents
    bits[::3] |= ut(((1 << nexp) - 1) << nman)
    bits[1::3] &= ~ut(((1 << nexp) - 1) << nman)
    x = bits.view(dtype)
    normal, subnormal, signaling = classify(dtype, bits)
    with np.errstate(all="raise"):
        assert_array_equal(np.isnormal(x), normal)
        assert_array_equal(np.issubnormal(x), subnormal)
        assert_array_equal(np.issignaling(x), signaling)
    assert_array_equal(np.isnormal(x[::-7]), normal[::-7])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64,
                                   np.longdouble])
def test_special_values(dtype):
    fi = np.finfo(dtype)
    x = np.array([0.0, -0.0, fi.smallest_subnormal, -fi.smallest_subnormal,
                  fi.smallest_normal, -fi.smallest_normal, 1.0, fi.max,
                  np.inf, -np.inf, np.nan, -np.nan], dtype)
    with np.errstate(all="raise"):
        assert_array_equal(np.isnormal(x), [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
        assert_array_equal(np.issubnormal(x), [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        assert_array_equal(np.issignaling(x), [0] * 12)
        for f in (np.isnormal, np.issubnormal, np.issignaling):
            assert f(x).dtype == np.bool
            assert isinstance(f(dtype(1)), np.bool)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_signaling_payloads(dtype):
    nman = BITS[dtype][1]
    emax = (1 << BITS[dtype][2]) - 1
    for sign in (0, 1):
        for man in (1, 2, (1 << (nman - 1)) - 1):
            snan = make(dtype, sign, emax, man)
            qnan = make(dtype, sign, emax, man | (1 << (nman - 1)))
            with np.errstate(all="raise"):
                assert np.issignaling(snan) and not np.issignaling(qnan)
                assert not np.isnormal(snan) and not np.issubnormal(snan)


def test_longdouble_signaling():
    fi = np.finfo(np.longdouble)
    if fi.nmant == 52:
        pytest.skip("longdouble is double")
    if fi.nmant != 63 or np.little_endian is False:
        pytest.skip("only the x86 extended layout is built here")
    q = np.array([np.nan], np.longdouble)
    b = q.view(np.uint8).copy()
    b[7] &= 0xBF  # clear the quiet bit, keep the integer bit
    b[0] |= 1
    snan = b.view(np.longdouble)
    with np.errstate(all="raise"):
        assert np.issignaling(snan)[0]
        assert not np.issignaling(q)[0]


def test_integer_input():
    assert_array_equal(np.isnormal(np.array([0, 3, -7], np.int32)),
                       [False, True, True])
    assert_array_equal(np.issubnormal(np.array([0, 3], np.int64)), [False, False])
    assert np.isnormal(True)
