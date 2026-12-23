# SPRINT (2026-11-28)

## Doing
- Branch `ieee754` (local, not pushed), HEAD `49c6ed61b0`: IEEE 754 for binary float; suite last passed 54448 (before the 2026-11-19 cuts).

## Next
- User decides the NaN mechanism (sNaN, payload, `signaling_*`); proposal: keep payload, drop `signaling_*`.
- `total_order_key` (float -> int keeping order) for sort/unique: proposed, not done.
- Rerun the full suite after the cuts (`NPY_AVAILABLE_MEM=4GB`, `TMPDIR=~/.dev/cache/pytest-tmp`).
- `longdouble` later.

## Stuck
- Nothing.
