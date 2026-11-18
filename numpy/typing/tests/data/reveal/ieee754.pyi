from typing import assert_type

import numpy as np
import numpy.typing as npt

f2: np.float16
f4: np.float32
f8: np.float64
AR_f4: npt.NDArray[np.float32]
AR_f8: npt.NDArray[np.float64]
AR_b: npt.NDArray[np.bool]

assert_type(np.fma(f8, f8, f8), np.float64)
assert_type(np.fma(AR_f4, AR_f4, f4), npt.NDArray[np.float32])

assert_type(np.round_ties_away(f4), np.float32)
assert_type(np.round_ties_zero(AR_f8), npt.NDArray[np.float64])
assert_type(np.round(AR_f8, mode="ties_away"), npt.NDArray[np.float64])
assert_type(np.round(f8, 2, mode="toward_positive"), np.float64)
assert_type(AR_f8.round(mode="toward_zero"), npt.NDArray[np.float64])

assert_type(np.augmented_add(f8, f8), tuple[np.float64, np.float64])
assert_type(np.augmented_multiply(AR_f4, AR_f4),
            tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]])

assert_type(np.maximum_magnitude(AR_f8, AR_f8), npt.NDArray[np.float64])
assert_type(np.minimum_magnitude_number(f4, f4), np.float32)

assert_type(np.isnormal(AR_f8), npt.NDArray[np.bool])
assert_type(np.issubnormal(f2), np.bool)
assert_type(np.issignaling(f8), np.bool)
assert_type(np.total_order(AR_f8, AR_f8), npt.NDArray[np.bool])
assert_type(np.total_order_mag(f8, f8), np.bool)

assert_type(np.ieee_remainder(AR_f8, 2.0), npt.NDArray[np.float64])
assert_type(np.logb(AR_f4), npt.NDArray[np.float32])
assert_type(np.logb(f8), np.float64)

assert_type(np.geterr()["inexact"], str)
assert_type(np.seterr(inexact="raise"), np._core._ufunc_config._ErrDict)
