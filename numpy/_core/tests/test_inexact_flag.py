"""The inexact floating-point flag in errstate, and roundToIntegralExact."""
import pytest

import numpy as np
from numpy.testing import IS_WASM

FLOATS = [np.float16, np.float32, np.float64]
pytestmark = pytest.mark.skipif(IS_WASM, reason="no floating-point flags")


def raises_inexact(func, *args):
    with np.errstate(inexact="raise"):
        try:
            func(*args)
        except FloatingPointError as e:
            assert "inexact" in str(e)
            return True
    return False


def test_errstate_api():
    # seterr and geterr are unchanged; inexact is only set through errstate
    assert "inexact" not in np.geterr()
    with np.errstate(all="raise"):
        np.divide(np.ones(3), 3.0)  # all= does not cover inexact
    with np.errstate(inexact="warn"):
        assert "inexact" not in np.geterr()
        with pytest.warns(RuntimeWarning, match="inexact"):
            np.divide(np.ones(3), 3.0)
        old = np.seterr(divide="ignore")
        np.seterr(**old)
        with pytest.warns(RuntimeWarning, match="inexact"):
            np.divide(np.ones(3), 3.0)
    with pytest.raises(TypeError):
        np.seterr(inexact="raise")


def test_call_mode_flag():
    seen = []
    with np.errstate(inexact="call", call=lambda err, flag: seen.append(flag)):
        np.divide(np.ones(3), 3.0)
    assert seen == [16]


def test_exact_operations_are_quiet():
    a = np.arange(10.0)
    with np.errstate(inexact="raise"):
        a + a
        a * 2
        np.add.reduce(a)
        np.add.accumulate(a)
        np.sqrt(a ** 2)


def test_inexact_reported_by_reductions_and_at():
    a = np.full(10, 1 / 3)
    assert raises_inexact(np.add.reduce, a * 1e17)
    assert raises_inexact(np.multiply.accumulate, a)
    b = np.zeros(3)
    assert raises_inexact(np.add.at, b, [0, 0], np.array([1 / 3, 1e17]))


def test_stale_flag_is_not_reported():
    np.divide(np.ones(3), 3.0)  # leaves the hardware flag set
    with np.errstate(inexact="raise"):
        np.add(np.ones(3), 1.0)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("step", [1, 2, -3])
def test_round_to_integral_exact(dtype, step):
    x = np.linspace(-5, 5, 41).astype(dtype)[::step]
    assert raises_inexact(np.rint, x)
    assert not raises_inexact(np.rint, np.round(x))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("step", [1, 2, -3])
@pytest.mark.parametrize("func", [np.floor, np.ceil, np.trunc,
                                  np.round_ties_away, np.round_ties_zero])
def test_round_to_integral_is_quiet(func, dtype, step):
    x = np.linspace(-5, 5, 41).astype(dtype)[::step]
    assert not raises_inexact(func, x)
