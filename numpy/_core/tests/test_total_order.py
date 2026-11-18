"""IEEE 754 totalOrder and totalOrderMag."""
import pytest

import numpy as np
from numpy.testing import assert_array_equal

UINT = {np.float16: np.uint16, np.float32: np.uint32, np.float64: np.uint64}


def order_key(bits, nbits):
    sign = 1 << (nbits - 1)
    return [((~b) & (2 * sign - 1)) if b & sign else (b | sign) for b in bits]


def nan_bits(dtype, sign, quiet, payload=1):
    ut = UINT[dtype]
    fi = np.finfo(dtype)
    nman = fi.nmant
    exp = (1 << fi.nexp) - 1
    man = (quiet << (nman - 1)) | payload
    return int(ut(sign) << ut(fi.bits - 1) | ut(exp) << ut(nman) | ut(man))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_canonical_chain(dtype):
    ut = UINT[dtype]
    fi = np.finfo(dtype)
    bits = [nan_bits(dtype, 1, 1), nan_bits(dtype, 1, 0)]
    vals = [-np.inf, -fi.max, -1.0, -fi.smallest_normal, -fi.smallest_subnormal,
            -0.0, 0.0, fi.smallest_subnormal, fi.smallest_normal, 1.0, fi.max,
            np.inf]
    bits += [int(np.array(v, dtype).view(ut)) for v in vals]
    bits += [nan_bits(dtype, 0, 0), nan_bits(dtype, 0, 1)]
    x = np.array(bits, ut).view(dtype)
    with np.errstate(all="raise"):
        lt = np.total_order(x[:, None], x[None, :])
    assert_array_equal(lt, np.triu(np.ones((len(x), len(x)), bool)))


def test_float16_exhaustive_neighbours():
    bits = np.arange(1 << 16, dtype=np.uint16)
    key = np.array(order_key(bits.tolist(), 16), np.uint32)
    ordered = bits[np.argsort(key)].view(np.float16)
    with np.errstate(all="raise"):
        assert np.total_order(ordered[:-1], ordered[1:]).all()
        assert not np.total_order(ordered[1:], ordered[:-1]).any()
        assert np.total_order(ordered, ordered).all()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_random_pairs(dtype):
    ut = UINT[dtype]
    nbits = np.finfo(dtype).bits
    rng = np.random.default_rng(5)
    a = rng.integers(0, np.iinfo(ut).max, 50_000, dtype=ut, endpoint=True)
    b = a.copy()
    rng.shuffle(b)
    b[::4] = a[::4]
    ka, kb = order_key(a.tolist(), nbits), order_key(b.tolist(), nbits)
    ref = np.array([p <= q for p, q in zip(ka, kb)])
    sign = ut(1 << (nbits - 1))
    ma, mb = order_key((a & ~sign).tolist(), nbits), order_key((b & ~sign).tolist(), nbits)
    ref_mag = np.array([p <= q for p, q in zip(ma, mb)])
    with np.errstate(all="raise"):
        assert_array_equal(np.total_order(a.view(dtype), b.view(dtype)), ref)
        assert_array_equal(np.total_order_mag(a.view(dtype), b.view(dtype)), ref_mag)


def test_longdouble_chain():
    fi = np.finfo(np.longdouble)
    vals = [-np.inf, -fi.max, -1.0, -fi.smallest_normal, -fi.smallest_subnormal,
            -0.0, 0.0, fi.smallest_subnormal, fi.smallest_normal, 1.0, fi.max,
            np.inf, np.nan]
    x = np.array(vals, np.longdouble)
    x = np.concatenate([-x[-1:], x])
    with np.errstate(all="raise"):
        lt = np.total_order(x[:, None], x[None, :])
    assert_array_equal(lt, np.triu(np.ones((len(x), len(x)), bool)))
    assert_array_equal(np.total_order_mag(x, -x), np.ones(len(x), bool))


def test_mag_and_types():
    assert np.total_order_mag(-0.0, 0.0) and np.total_order_mag(0.0, -0.0)
    assert np.total_order_mag(-1.0, 2.0) and not np.total_order_mag(-3.0, 2.0)
    assert not np.total_order(0.0, -0.0) and np.total_order(-0.0, 0.0)
    res = np.total_order(np.array([1, 2], np.int32), np.array([2, 1], np.int32))
    assert_array_equal(res, [True, False])
    assert res.dtype == np.bool
