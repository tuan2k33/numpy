# Kế hoạch: `np.round` đủ chế độ làm tròn IEEE 754

Branch: `feat/round-ieee-modes`, tách từ `fix/round-float16` (đã rebase lên upstream f7fdace610; sửa tràn float16 trong `np.round`, PR #32916). Xếp chồng lên `feat/fma` (cùng sửa `generate_umath.py`, `loops.h.src` và các danh sách xuất tên).

## 0. Quyết định đã chốt

- **`np.round` là tên chung duy nhất**, nhận `mode` rồi gọi xuống cài đặt từng chế độ. **Cả 6 chế độ là ufunc công khai**, `np.round` chỉ là hàm dispatch theo `mode` (không phải alias thuần vì còn `decimals` và `out`). Bốn hàm đã có: `np.rint` (ties_even), `np.trunc` (toward_zero), `np.ceil` (toward_positive), `np.floor` (toward_negative). Hai tên mới công khai: `np.round_ties_away` (roundToIntegralTiesToAway) và `np.round_ties_zero`. Không tạo alias trùng chức năng cho bốn hàm cũ. `round_ties_zero` **không** phải phép `roundToIntegral` trong chuẩn (754-2019 chỉ dùng roundTiesToZero cho các phép `augmented*`): tài liệu ghi là phần mở rộng đối xứng với `ties_away`, không gọi là "chuẩn IEEE". Các ufunc chỉ làm tròn về số nguyên; `decimals` chỉ có ở `np.round`.
- Bỏ `enh/round-fused-decimal-ties` (quy tắc "so với số thập phân được viết"). Chỉ xoá bản local; bản trên `origin` còn nguyên, chưa xoá.
- **Chấp nhận lõi dấu phẩy động nhị phân như hiện có, không hiệu chỉnh**: với `decimals != 0`, `np.round` vẫn là `rint(x * 10^d) / 10^d` trên float (phép nhân và phép chia làm tròn như mọi phép float khác). Các ca như `np.round(2.675, 2) = 2.68`, `np.around(6.35, 1) = 6.4` **giữ nguyên**, vì chúng là hệ quả của `x * p` bị làm tròn. Không dùng fma, không dùng quy tắc số thập phân. Các commit fma của `exp/round-fma-simd` không được đưa vào nhánh này.
- Test cũ `test_numeric.test_round` (kỳ vọng `6.35 -> 6.4`) vì thế **không phải sửa**.
- Không có dtype thập phân (đã bỏ 2026-11-18, không thân thiện phần cứng). Làm tròn theo giá trị thập phân chính xác không nằm trong phạm vi; ai cần thì dùng `decimal.Decimal`.

## 1. Phạm vi

Thêm tham số từ khoá `mode` cho `np.round`, `np.around`, `ndarray.round`, `np.ma.round`, và phương thức `round` của scalar numpy. Giá trị chấp nhận:

| `mode` (chuẩn 754) | Tên khác | Hàm cho `decimals=0` | Ghi chú |
|---|---|---|---|
| `'ties_even'` (mặc định) | `'half_even'` | `np.rint` | roundTiesToEven, giữ hành vi hiện tại |
| `'ties_away'` | `'half_away'` | `np.round_ties_away` (ufunc công khai mới) | roundTiesToAway; 754-2008 bắt buộc cho decimal, tuỳ chọn cho binary |
| `'ties_zero'` | `'half_zero'`, `'half_down'` | `np.round_ties_zero` (ufunc công khai mới) | roundTiesToZero; phần mở rộng, không phải thuộc tính chọn được trong chuẩn |
| `'toward_zero'` | `'trunc'` | `np.trunc` | roundTowardZero |
| `'toward_positive'` | `'ceil'` | `np.ceil` | roundTowardPositive |
| `'toward_negative'` | `'floor'` | `np.floor` | roundTowardNegative |

Bảng kiểm (kết quả mong đợi cho `decimals=0`; hai cột `±2.6` để phân biệt `ties_zero` với `toward_zero`):

| `mode` | +2.5 | +2.1 | +2.6 | -2.1 | -2.6 | -2.5 |
|---|---|---|---|---|---|---|
| `ties_even` | +2 | +2 | +3 | -2 | -3 | -2 |
| `ties_away` | +3 | +2 | +3 | -2 | -3 | -3 |
| `ties_zero` | +2 | +2 | +3 | -2 | -3 | -2 |
| `toward_positive` | +3 | +3 | +3 | -2 | -2 | -2 |
| `toward_negative` | +2 | +2 | +2 | -3 | -3 | -3 |
| `toward_zero` | +2 | +2 | +2 | -2 | -2 | -2 |

Không đổi mặc định, không đổi chữ ký vị trí `(a, decimals=0, out=None)`. `mode` là từ khoá bắt buộc dạng keyword-only. Hàm `round()` của Python gọi `__round__` không có `mode`, nên vẫn là ties-even.

Phép `roundToIntegralExact` (đặt cờ inexact khi kết quả khác đầu vào) để P3, vì numpy không có cờ inexact (xem IEEE754_PLAN mục 1).

## 2. Ngữ nghĩa

- `decimals == 0`: gọi thẳng ufunc tương ứng, đúng chuẩn, **kết quả chính xác** cho mọi chế độ. Giữ dấu của số 0 (`ceil(-0.4)` là `-0.0`), NaN và inf đi qua nguyên vẹn, sNaN thành qNaN và đặt invalid.
- `decimals != 0`, số thực nhị phân: `t = x * p` (hoặc `x / p` khi `decimals < 0`), `r = roundToIntegral_mode(t)`, kết quả `r / p` (hoặc `r * p`). Theo mục 0, không hiệu chỉnh. Hệ quả cần ghi vào tài liệu:
  - `t` có thể đã bị làm tròn lên một số nguyên, nên với các chế độ có hướng (`toward_*`) kết quả có thể lệch **một đơn vị của lượng tử thập phân** so với giá trị đúng. Ví dụ `toward_zero`: `x` hơi nhỏ hơn 1.0000000000000002 sau khi nhân có thể trở thành đúng số nguyên.
  - Tức là `ties_*` và `toward_*` với `decimals != 0` trên float là "best effort của lõi float", không phải kết quả đúng chuẩn. Muốn đúng giá trị thập phân thì dùng `decimal.Decimal`.
- Số nguyên: `decimals >= 0` trả về bản sao (như hiện tại); `decimals < 0` làm tròn bằng số học nguyên, **chính xác** cho cả 5 chế độ (dùng chia nguyên, không qua float). Cần kiểm hành vi hiện tại trong [calculation.c](projects/numpy/numpy/_core/src/multiarray/calculation.c) và giữ nguyên cho `ties_even`.
- Số phức: làm tròn riêng phần thực và phần ảo, cùng `mode`.
- float16: tính qua float32 như hiện nay; sửa tràn đã có trong branch gốc.
- `longdouble`: dùng `rintl`/`truncl`/`ceill`/`floorl` và bản `ties_away` cho `longdouble`.
- Đối tượng (`object`): gọi `__round__` không có `mode`; nếu `mode` khác mặc định thì báo `TypeError`.

## 3. Cài đặt

`np.round_ties_away(x)` là ufunc một ngôi cho `e, f, d, g`. Công thức chính xác, không cần FMA:

```
t = trunc(x); d = |x - t|            # x - t chính xác (cùng dấu, cùng binade)
r = t + copysign(1, x) * (d >= 0.5)  # t + 1 chính xác khi |t| < 2^53
```

`ties_zero` giống hệt nhưng so sánh `d > 0.5` thay cho `d >= 0.5`. Khi `|x| >= 2^52` thì `x` đã là số nguyên, `d = 0` nên `r = x`. SIMD: dùng `npyv_trunc`, `npyv_sub`, `npyv_abs`, so sánh, `npyv_select`. Giữ nguyên dấu của ±0 và NaN (`copysign` của `t` khi `t == 0` phải lấy dấu của `x`).

## 4. File cần sửa

Đường dẫn bấm được từ `/mnt/c/Dev`.

**Python**
- [fromnumeric.py](projects/numpy/numpy/_core/fromnumeric.py): `round` (dòng ~3869) và `around` (~3964), thêm `mode` và docstring (bảng mục 1, ghi hệ quả mục 2).
- [fromnumeric.pyi](projects/numpy/numpy/_core/fromnumeric.pyi), [numpy/__init__.pyi](projects/numpy/numpy/__init__.pyi): overload có `mode: Literal[...]`.
- [numpy/ma/core.py](projects/numpy/numpy/ma/core.py): `MaskedArray.round` (~5613), `round` (~8217), `round_` (~8273, đã deprecated; không thêm `mode` cho `round_`).
- [_add_newdocs.py](projects/numpy/numpy/_core/_add_newdocs.py): docstring `ndarray.round`.

**C (multiarray)**
- [methods.c](projects/numpy/numpy/_core/src/multiarray/methods.c): `array_round` (~2754), đọc `mode`.
- [calculation.c](projects/numpy/numpy/_core/src/multiarray/calculation.c) và `calculation.h`: `PyArray_Round(a, decimals, out)` thành có thêm tham số `mode` (thêm hàm mới `PyArray_RoundMode`, **giữ nguyên chữ ký cũ** để không vỡ ABI/API). Định nghĩa enum `NPY_ROUND_MODE` (header mới `npy_round_mode.h` trong `numpy/_core/src/common/`).
- [scalartypes.c.src](projects/numpy/numpy/_core/src/multiarray/scalartypes.c.src): phương thức `round` của scalar (tìm `gentype_round` hoặc tương đương).

**Hai ufunc mới công khai: `round_ties_away` và `round_ties_zero`** (đăng ký trong `generate_umath.py`, loop trong [loops_unary_fp.dispatch.c.src](projects/numpy/numpy/_core/src/umath/loops_unary_fp.dispatch.c.src); xuất qua `numpy/__init__.py`, `__init__.pyi`, `umath.pyi`, `routines.math.rst`). `np.round(mode=...)` gọi chúng cho `decimals=0`.
- Danh sách cần thêm cho **cả hai** ufunc: [generate_umath.py](projects/numpy/numpy/_core/code_generators/generate_umath.py), [ufunc_docstrings.py](projects/numpy/numpy/_core/code_generators/ufunc_docstrings.py), [umath.py](projects/numpy/numpy/_core/umath.py), [umath.pyi](projects/numpy/numpy/_core/umath.pyi), [numpy/__init__.py](projects/numpy/numpy/__init__.py), [numpy/__init__.pyi](projects/numpy/numpy/__init__.pyi).
- [loops_unary_fp.dispatch.c.src](projects/numpy/numpy/_core/src/umath/loops_unary_fp.dispatch.c.src) (nơi có `rint`, `floor`, `ceil`, `trunc`): loop SIMD + scalar.
- [loops.h.src](projects/numpy/numpy/_core/src/umath/loops.h.src), [loops.c.src](projects/numpy/numpy/_core/src/umath/loops.c.src): khai báo.
- [npy_math_internal.h.src](projects/numpy/numpy/_core/src/npymath/npy_math_internal.h.src): `npy_round_ties_away` (scalar `float`, `double`, `long double`).
- [test_public_api.py](projects/numpy/numpy/tests/test_public_api.py) nếu cần liệt kê tên mới.

**Tài liệu và benchmark**
- [routines.math.rst](projects/numpy/doc/source/reference/routines.math.rst): thêm `round_ties_away` vào danh sách làm tròn.
- `doc/release/upcoming_changes/<PR>.new_feature.rst` (tham số `mode`) và `<PR>.new_function.rst` (`round_ties_away`).
- [bench_core.py](projects/numpy/benchmarks/benchmarks/bench_core.py), [bench_ufunc.py](projects/numpy/benchmarks/benchmarks/bench_ufunc.py): đo `np.round` với từng `mode`.

## 5. Test phải qua

**Hiện có (không được đỏ, không sửa kỳ vọng):**
- [test_multiarray.py](projects/numpy/numpy/_core/tests/test_multiarray.py): `test_round` (~2244), `test_round_copies` (~2263), các test float16 round do branch gốc thêm.
- `test_numeric.py::test_round` (kỳ vọng `np.around(6.35, 1) == 6.4` giữ nguyên).
- [test_deprecations.py](projects/numpy/numpy/_core/tests/test_deprecations.py): `TestRoundDeprecation` (`np.ma.round_`).
- Test `round` trong `numpy/ma/tests/`, doctest của `np.round` trong docstring, [test_umath.py](projects/numpy/numpy/_core/tests/test_umath.py) (`TestRoundingFunctions`), [test_simd.py](projects/numpy/numpy/_core/tests/test_simd.py) (kiểm `round`).

**Mới: `numpy/_core/tests/test_round_modes.py`**
1. `decimals=0`, 5 chế độ: float16 **exhaustive** (65536 giá trị) so với `fractions.Fraction`; float32, float64 ngẫu nhiên cộng các điểm giữa `n + 0.5` và `n + 0.5 ± ulp`; so từng bit (`view` sang số nguyên) để phân biệt ±0 và payload NaN.
2. Giá trị đặc biệt: ±0, ±inf, qNaN, sNaN (thành qNaN, đặt invalid), subnormal, `2^52`, `2^53`, `max`.
3. `decimals != 0`: so với bản tham chiếu viết trong test bằng đúng ba bước numpy (`multiply`, ufunc làm tròn, `true_divide`); có test **ghi nhận** các ca đã biết (`2.675`, `6.35`) để hành vi lõi không vô tình đổi.
4. Số nguyên: `decimals < 0`, 5 chế độ, mọi kích thước (`int8` đến `uint64`) so với số học nguyên của Python; kiểm tràn (ví dụ `np.int8(127)` làm tròn tới chục).
5. Phức, `out=`, chồng lấn, stride, 0-d, scalar numpy, `np.ma`, float16 tràn trung gian.
6. Bố cục mảng: dài 0, 1, nhỏ hơn bề rộng SIMD, không căn lề, đảo chiều.
7. Mỗi chế độ SIMD: chạy với `NPY_DISABLE_CPU_FEATURES` để so đường scalar và đường SIMD.
8. `ties_zero` so với `toward_zero` ở `±2.6`, `±2.4`, `±0.6` (bảng kiểm mục 1).
9. `mode` sai: `ValueError`; `mode` cho `object` khác mặc định: `TypeError`.

**CI:** các cấu hình trong [linux_simd.yml](projects/numpy/.github/workflows/linux_simd.yml) (baseline, native, ASIMD, AVX512 qua SDE) và [linux_qemu.yml](projects/numpy/.github/workflows/linux_qemu.yml) (riscv64...) chạy thêm `test_round_modes.py`.

## 6. Thứ tự làm

1. Enum `mode` và parse tham số ở C, cho `decimals=0` và số nguyên (chưa cần ufunc mới) với 4 chế độ có sẵn.
2. `round_ties_away` ufunc (scalar, rồi SIMD), test exhaustive float16.
3. `decimals != 0` cho float với mọi chế độ (lõi chấp nhận), tài liệu hệ quả.
4. Phức, `np.ma`, scalar, `.pyi`, docstring, release note.
5. Tuỳ chọn (P3): `roundToIntegralExact`; bản fused một pass SIMD **chỉ khi** kết quả trùng từng bit với ba bước cũ (kiểm exhaustive float16 và float32). Không đụng đến hành vi khi chưa có bằng chứng.

## 7. Số phận các branch cũ

| Branch | Xử lý |
|---|---|
| `enh/round-fused-decimal-ties` | bỏ (đã xoá local) |
| `exp/round-fma-simd` | không dùng phần sửa điểm giữa bằng fma; giữ làm tham khảo cho khung SIMD một pass |
| `fix/round-float16` | nền của branch này; PR #32916 |
| `recover/fused-round-exact` | giữ làm tài liệu |

Ghi chú: `np.fma` (công khai) **không** được `np.round` dùng; làm ở branch `feat/fma` ([IEEE754_PLAN.md](IEEE754_PLAN.md) mục 8).
