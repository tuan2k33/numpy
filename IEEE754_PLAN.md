# Kế hoạch đưa numpy tới IEEE 754 đầy đủ (ưu tiên 2019 > 2008 > 1985)

Nền: `upstream/main` f7fdace610 (2026-11). Đo trên numpy 2.5.5 (x86-64 Linux, Python 3.14). Quy tắc chung: **chỉ thêm, không gỡ**. Ufunc, hàm, tham số hiện có giữ nguyên chữ ký. Chỗ nào buộc đổi hành vi hiện có thì ghi rõ ở mục "Đổi hành vi".

Quy ước ưu tiên khi các bản mâu thuẫn: theo 2019. Nếu 2019 không nói thì theo 2008, rồi 1985.

## 0. Hiện trạng đo được

| Phép thử (float64) | Kết quả | Theo 754-2019 |
|---|---|---|
| `maximum(-0.0, +0.0)` / `maximum(+0.0, -0.0)` | `0.0` / `-0.0` | cả hai phải là `+0.0` (vì -0 < +0) |
| `minimum(-0.0, +0.0)` / `minimum(+0.0, -0.0)` | `0.0` / `-0.0` | cả hai phải là `-0.0` |
| `fmax(-0.0, +0.0)` / `fmax(+0.0, -0.0)` | `-0.0` / `0.0` | `maximumNumber`: cả hai `+0.0` |
| mảng 20 phần tử (đường SIMD) `maximum(-0,+0)` | không có dấu âm; `maximum(+0,-0)` có dấu âm | kết quả theo thứ tự tham số và theo đường tính (scalar khác SIMD) |
| `maximum(nan, 1)`, `fmax(nan, 1)` | `nan`, `1.0` | đúng (`maximum` lan truyền NaN, `fmax` bỏ qua) |
| `np.fma` | **không có** | `fusedMultiplyAdd` là phép bắt buộc từ 2008 |
| `nan < 1` với `errstate(all='raise')` | không raise | `<`, `<=`, `>`, `>=` là signaling: phải đặt cờ invalid khi có NaN |
| `snan == snan` | không raise | compareQuietEqual với sNaN phải đặt invalid |
| `snan + 1` | raise invalid, trả về qNaN (bit `0x7ff8000000000001`) | đúng, giữ payload |
| `np.remainder(5, 3)` / `math.remainder(5, 3)` | `2.0` / `-1.0` | phép `remainder` của IEEE là kiểu `math.remainder`; numpy **không có** |
| `rint([2.5, 3.5, -2.5])` | `[2, 4, -2]` | đúng (roundTiesToEven); chưa có ties-away |
| `isnormal`, `issubnormal`, `issignaling`, `totalorder`, `logb`, `nextup`, `nextdown` | không có | có trong 2008/2019 |

Hạ tầng SIMD: `npyv_muladd_*` trên AVX2 **không có FMA3** (và một số đường SSE) là `mul` rồi `add`, tức **không fused** ([avx2/arithmetic.h](numpy/_core/src/common/simd/avx2/arithmetic.h):254). Không dùng nó làm `fma` mà không kiểm macro `NPY_HAVE_FMA3` (hoặc ASIMD/VSX/VX).

## 1. Ma trận phép toán

Cột "Ưu tiên": P1 = 2019 (làm trước), P2 = 2008, P3 = 1985 và các phần phụ, P4 = tuỳ chọn hoặc ngoài phạm vi.

| Phép IEEE | Bản | Numpy hiện tại | Việc cần làm | Ưu tiên |
|---|---|---|---|---|
| add, sub, mul, div, sqrt (làm tròn đúng) | 1985 | có | thêm test đối chứng đủ giá trị đặc biệt (sqrt(-0) = -0) | P3 |
| minimum, maximum (NaN lan truyền, -0 < +0) | 2019 | `np.minimum/maximum`: NaN đúng, ±0 sai | sửa ±0 (xem "Đổi hành vi") | P1 |
| minimumNumber, maximumNumber | 2019 | `np.fmin/fmax`: NaN đúng, ±0 sai | sửa ±0 | P1 |
| minimumMagnitude, maximumMagnitude, và `...MagnitudeNumber` | 2019 | không | ufunc mới `minimum_magnitude`, `maximum_magnitude`, `minimum_magnitude_number`, `maximum_magnitude_number` | P1 |
| augmentedAddition, augmentedSubtraction, augmentedMultiplication | 2019 | không | 3 ufunc mới, mỗi cái 2 đầu ra `(hi, lo)`, kết quả làm tròn **roundTiesToZero**, không phải ties-even | P1 |
| fusedMultiplyAdd | 2008 | không | ufunc **công khai** `np.fma(x1, x2, x3)`, thiết kế ở mục 8; làm ở branch `ieee754` | P1 |
| totalOrder, totalOrderMag | 2008 | không | ufunc mới `np.total_order(x, y)` (bool) và khoá sắp xếp | P1 |
| class: isNormal, isSubnormal, isZero, isSignMinus, isSignaling, isCanonical | 2008 | chỉ có `signbit`, `isfinite`, `isnan`, `isinf` | `np.isnormal`, `np.issubnormal`, `np.issignaling` (iszero đã có thể viết `x == 0`) | P1 |
| compareSignaling{Less, LessEqual, Greater, GreaterEqual, ...} | 2008 | các phép so sánh không đặt invalid khi có NaN | ufunc mới `np.signaling_less` v.v., **không** đổi `<` mặc định | P3 |
| roundToIntegralTiesToEven / TowardZero / TowardPositive / TowardNegative | 2008 | `rint`, `trunc`, `ceil`, `floor` | giữ nguyên | - |
| roundToIntegralTiesToAway | 2008 | không | ufunc **công khai** `np.round_ties_away` và `np.round(..., mode='ties_away')`; xem ROUND_IEEE_PLAN | P2 |
| roundToIntegralExact (đặt inexact) | 2008 | không | cần thêm cờ inexact (xem dưới) | P4 |
| nextUp, nextDown | 2008 | `nextafter(x, +inf)`, `nextafter(x, -inf)` | ghi tài liệu tương đương; thêm alias `nextup`, `nextdown` chỉ nếu muốn | P2 |
| scaleB | 2008 | `ldexp` | kiểm hành vi tràn trên, tràn dưới, ±0, inf | P2 |
| logB | 2008 | không (`frexp` khác) | ufunc mới `np.logb` (trả về số mũ dạng float; logb(0) = -inf, divideByZero) | P2 |
| remainder | 1985 | không (`np.remainder` là phép của Python, không phải của IEEE) | ufunc mới `np.ieee_remainder` (giống `math.remainder`) | P2 (đáng ra P3 vì có từ 1985) |
| copySign, negate, abs | 1985 | có | thêm test lấy bit NaN qua `copysign`/`abs` | P3 |
| convertFromInt, convertToInteger (các hướng làm tròn) | 2008 | cast, `rint().astype()` | ghi tài liệu, test NaN và inf sang số nguyên đặt invalid | P3 |
| convertFormat (float16 ↔ 32 ↔ 64 ↔ longdouble) | 1985 | có | test exhaustive float16 và float32, subnormal, NaN, tràn | P3 |
| getPayload, setPayload | 2008 | không | `np.nan_payload`, `np.make_nan(payload, signaling=False)` | P4 |
| Cờ ngoại lệ | 1985 | `errstate`: divide, over, under, invalid. Không có inexact | thêm `inexact` làm read-only, tuỳ chọn | P4 |
| Thuộc tính hướng làm tròn (fesetround) | 1985 | không | context manager `np.rounding(mode)`, tuỳ chọn, rủi ro cao | P4 |
| decimal32, decimal64, decimal128 | 2008 | không | **bỏ (2026-11-18)**: không thân thiện phần cứng; phạm vi là binary float và `augmented*` | - |
| binary128 | 2008 | `longdouble` phụ thuộc nền tảng | chỉ test và ghi tài liệu, không đổi dtype | P4 |

## 2. Đổi hành vi (duy nhất)

Chỉ có một chỗ động vào hàm đang có: **dấu của kết quả khi hai toán hạng so sánh bằng nhau nhưng là +0 và -0** trong `maximum`, `minimum`, `fmax`, `fmin`.

- Hành vi hiện tại không được đặc tả: đường scalar và đường SIMD cho kết quả khác nhau, và kết quả phụ thuộc thứ tự tham số (xem bảng mục 0).
- Đề xuất: sửa thành `-0 < +0` như 2019. Đây là sửa lỗi, không phải API mới. Người dùng chỉ thấy khác khi in dấu của số 0 (`1/x`, `copysign`, `signbit`).
- Cần: release note `doc/release/upcoming_changes/<PR>.compatibility.rst`, và chạy lại test của `nanmax`, `nanmin`, `maximum.reduce`, `argmax`.
- Nếu upstream không chấp nhận, phương án lùi: giữ nguyên các hàm cũ, chỉ thêm `maximum_ieee`, `minimum_ieee`, `maximum_number_ieee`, `minimum_number_ieee`.

`np.round` **không** đổi hành vi: đã chốt giữ lõi `rint(x*p)/p` như cũ (`2.675 -> 2.68`, `6.35 -> 6.4`), bỏ các commit fma sửa điểm giữa và `enh/round-fused-decimal-ties`. Chi tiết: ROUND_IEEE_PLAN.md.

## 3. Các file cần sửa

Đường dẫn tính từ gốc repo. `.pyi` đi kèm mọi ufunc mới.

### 3.1 Đăng ký ufunc mới (`fma`, `total_order`, `augmented_*`, `*_magnitude*`, `ieee_remainder`, `logb`, `round_ties_away`, `isnormal`, `issubnormal`, `issignaling`)
- [numpy/_core/code_generators/generate_umath.py](numpy/_core/code_generators/generate_umath.py): khai báo ufunc, kiểu `e,f,d,g`, số đầu vào và đầu ra, hàm loop và `TD(...)` với `dispatch`.
- [numpy/_core/code_generators/ufunc_docstrings.py](numpy/_core/code_generators/ufunc_docstrings.py): docstring (trích dẫn đúng bản chuẩn và điều khoản).
- [numpy/_core/umath.py](numpy/_core/umath.py), [numpy/_core/umath.pyi](numpy/_core/umath.pyi), [numpy/_core/__init__.pyi](numpy/_core/__init__.pyi), [numpy/__init__.py](numpy/__init__.py), [numpy/__init__.pyi](numpy/__init__.pyi): xuất tên ra `np.*`.
- [numpy/tests/test_public_api.py](numpy/tests/test_public_api.py), [tools/ci/array-api-xfails.txt](tools/ci/array-api-xfails.txt): cập nhật danh sách tên công khai nếu test này yêu cầu.

### 3.2 Loop số học
- [numpy/_core/src/umath/loops.h.src](numpy/_core/src/umath/loops.h.src) và [loops.c.src](numpy/_core/src/umath/loops.c.src): khai báo và cài loop scalar tổng quát.
- [numpy/_core/src/umath/loops_minmax.dispatch.c.src](numpy/_core/src/umath/loops_minmax.dispatch.c.src): sửa ±0 cho `maximum`, `minimum`, `fmax`, `fmin`; thêm các biến thể magnitude. Dùng `npyv_maxp`/`npyv_minp` ở [simd/*/math.h](numpy/_core/src/common/simd) làm điểm xuất phát, thêm bước phân xử ±0 bằng `npyv_signbit` hoặc so bit.
- [numpy/_core/src/umath/loops_arithm_fp.dispatch.c.src](numpy/_core/src/umath/loops_arithm_fp.dispatch.c.src) hoặc file mới `loops_fma.dispatch.c.src` (kèm đăng ký trong [numpy/_core/meson.build](numpy/_core/meson.build)): `fma`. Đường SIMD chỉ dùng `npyv_muladd` khi có FMA thật; còn lại gọi `fma`/`fmaf`/`fmal` scalar của libm (luôn chính xác). Có thể lấy lại cách làm của `a5aa704e` (`exp/round-fma-simd`).
- float16: không tính `fma` trên `float32` rồi giả định đúng (làm tròn hai lần có thể sai; câu "24 ≥ 2·11+2" trước đây chỉ đúng cho từng phép cộng, trừ, nhân riêng lẻ, **không** chứng minh được cho `fma`). Xem mục 8.
- [numpy/_core/src/umath/loops_modulo.dispatch.c.src](numpy/_core/src/umath/loops_modulo.dispatch.c.src) hoặc `loops.c.src`: `ieee_remainder` (gọi `remainder`/`remainderf`/`remainderl` của C).
- [numpy/_core/src/umath/loops_unary_fp.dispatch.c.src](numpy/_core/src/umath/loops_unary_fp.dispatch.c.src) và [loops_unary_fp_le.dispatch.c.src](numpy/_core/src/umath/loops_unary_fp_le.dispatch.c.src): `isnormal`, `issubnormal`, `issignaling` (so bit, không dùng `fpclassify` nếu muốn tránh phụ thuộc libm).
- [numpy/_core/src/umath/scalarmath.c.src](numpy/_core/src/umath/scalarmath.c.src): đường scalar (np.float64 v.v.) phải cho cùng kết quả với đường mảng, kể cả ±0 của `maximum`/`minimum`.
- [numpy/_core/src/npymath/npy_math_internal.h.src](numpy/_core/src/npymath/npy_math_internal.h.src), [numpy/_core/include/numpy/npy_math.h](numpy/_core/include/numpy/npy_math.h): `npy_fma`, `npy_logb`, `npy_remainder` nếu muốn có API C (hiện chỉ có `npy_copysign`, `npy_nextafter`, `npy_spacing`).
- [numpy/_core/src/npymath/ieee754.c.src](numpy/_core/src/npymath/ieee754.c.src) và [ieee754.cpp](numpy/_core/src/npymath/ieee754.cpp): `augmented_*` (TwoSum và fma để lấy sai số, rồi hiệu chỉnh về ties-to-zero), `issignaling`, `total_order` (so sánh bit đảo dấu).
- [numpy/_core/src/umath/loops_comparison.dispatch.c.src](numpy/_core/src/umath/loops_comparison.dispatch.c.src): `signaling_less` và các phép tương tự (P3, không đổi `<` mặc định).

### 3.3 Ngoại lệ và hướng làm tròn (P4)
- [numpy/_core/src/umath/extobj.c](numpy/_core/src/umath/extobj.c) và [extobj.h](numpy/_core/src/umath/extobj.h), [ufunc_object.c](numpy/_core/src/umath/ufunc_object.c), [numpy/_core/_ufunc_config.py](numpy/_core/_ufunc_config.py) và `.pyi`: cờ inexact, context `rounding`.
- Mọi loop SIMD phải coi chế độ làm tròn là "to nearest" nếu không kiểm tra; nếu thêm `rounding` thì phải thêm kiểm tra này.

### 3.4 Tài liệu và benchmark
- [doc/source/reference/routines.math.rst](doc/source/reference/routines.math.rst), [doc/source/reference/ufuncs.rst](doc/source/reference/ufuncs.rst), [doc/source/user/basics.ufuncs.rst](doc/source/user/basics.ufuncs.rst): bảng ánh xạ phép IEEE sang hàm numpy.
- `doc/release/upcoming_changes/<PR>.new_function.rst` cho từng ufunc mới và `<PR>.compatibility.rst` cho đổi ±0.
- Một NEP mới `doc/neps/nep-00xx-ieee754-conformance.rst` mô tả phạm vi, tên hàm, đổi hành vi.
- [benchmarks/benchmarks/bench_ufunc.py](benchmarks/benchmarks/bench_ufunc.py) (danh sách tên ufunc), [bench_ufunc_strides.py](benchmarks/benchmarks/bench_ufunc_strides.py), [bench_reduce.py](benchmarks/benchmarks/bench_reduce.py): thêm `fma`, `maximum` với dữ liệu có ±0, `augmented_add`.

## 4. Test phải qua

### 4.1 Test sẵn có (không được đỏ)
- [test_umath.py](numpy/_core/tests/test_umath.py): `TestMaximum`, `TestMinimum`, `TestMinimumMaximum`, `TestFmax`, `TestFmin`, `TestMinMax`, `TestSpecialFloats`, `TestFPClass`, `TestRemainder`, `TestArctan2SpecialValues`, `TestHypotSpecialValues`, `TestLDExp`, `TestFRExp`, `TestFloatingPoint`, `_test_nextafter`, `test_copysign`.
- [test_simd.py](numpy/_core/tests/test_simd.py) (kiểm `maxp`/`minp`/`maxn`/`minn`, `abs`, `sqrt`, `round`).
- [test_half.py](numpy/_core/tests/test_half.py), [test_scalarmath.py](numpy/_core/tests/test_scalarmath.py), [test_errstate.py](numpy/_core/tests/test_errstate.py), [test_casting_floatingpoint_errors.py](numpy/_core/tests/test_casting_floatingpoint_errors.py), [test_getlimits.py](numpy/_core/tests/test_getlimits.py), [test_finfo.py](numpy/_core/tests/test_finfo.py), [test_longdouble.py](numpy/_core/tests/test_longdouble.py), [test_umath_accuracy.py](numpy/_core/tests/test_umath_accuracy.py), [test_ufunc.py](numpy/_core/tests/test_ufunc.py), [test_umath_complex.py](numpy/_core/tests/test_umath_complex.py).
- [numpy/lib/tests/test_nanfunctions.py](numpy/lib/tests/test_nanfunctions.py) (nanmax, nanmin dùng `fmax`/`fmin`), [numpy/tests/test_public_api.py](numpy/tests/test_public_api.py).

### 4.2 Test mới: `numpy/_core/tests/test_ieee754.py`
Một file, tham số hoá theo (phép × dtype × lớp giá trị × bố cục bộ nhớ):
- **dtype**: float16, float32, float64, longdouble (đánh dấu skip khi `longdouble` chỉ là binary64 hoặc double-double, dùng `longdouble_fpe_mark`).
- **lớp giá trị**: ±0, ±inf, qNaN, sNaN (khác payload), subnormal nhỏ nhất và lớn nhất, normal nhỏ nhất, max, 1, 0.5, các điểm giữa làm tròn (ties).
- **bố cục**: liên tục, stride khác 1, ngược chiều, chồng lấn đầu vào và đầu ra, độ dài 0, 1, nhỏ hơn bề rộng SIMD, không căn lề, mảng 0-d và scalar numpy (đường `scalarmath` phải cho cùng bit).
- **kết quả đối chứng**: `math.fma` (Python 3.13+), `fractions.Fraction` cho kết quả chính xác rồi làm tròn thủ công, `math.remainder`, `math.nextafter`, so sánh **từng bit** (dùng `view` sang số nguyên, không dùng `==`, để phân biệt ±0 và payload NaN).
- **cờ ngoại lệ**: với từng phép, `errstate(all='raise')` kiểm đúng cờ nào được đặt (invalid khi sNaN hoặc `inf - inf`, divideByZero cho `logb(0)`, overflow, underflow).
- **từng phép**:
  - `fma`: exhaustive float16 trên (x, y) cố định z, ngẫu nhiên 1e6 mẫu float32 và float64 so với `math.fma`, các ca `x*y` tràn rồi bù lại bằng z, `fma(inf, 0, nan)` đặt invalid.
  - `maximum/minimum/fmax/fmin` và biến thể: bảng chân trị đầy đủ của 2019 (cả hai đảo thứ tự tham số), kết quả SIMD bằng scalar.
  - `augmented_*`: `hi + lo == exact` (so bằng `Fraction`), `hi` là kết quả roundTiesToZero, `lo` chính xác.
  - `total_order`: tạo chuỗi bit tăng dần và kiểm thứ tự, -qNaN < -sNaN < -inf < ... < -0 < +0 < ... < +inf < +sNaN < +qNaN.
  - `ieee_remainder`: so với `math.remainder`, các ca điểm giữa, `remainder(x, inf) = x`, `remainder(inf, y)` đặt invalid.
  - `logb`, `isnormal`, `issubnormal`, `issignaling`, `round_ties_away`: bảng giá trị đặc biệt, exhaustive float16.
  - Tính nhất quán: mọi ufunc mới cho cùng kết quả giữa float16/32/64 khi giá trị biểu diễn chính xác được ở cả ba.

### 4.3 Cấu hình CPU và nền tảng (CI)
- [.github/workflows/linux_simd.yml](.github/workflows/linux_simd.yml): các ma trận hiện có (baseline only, native, `max-x86_v4`, ARM ASIMD, AVX512 SKX/ICL/SPR dưới SDE). Thêm `test_ieee754.py` vào bước `sde ... pytest test_umath*`.
- Một cấu hình **không có FMA3** (ví dụ `-Dcpu-baseline=avx2 -Dcpu-dispatch=none` kèm tắt FMA3, hoặc `NPY_DISABLE_CPU_FEATURES=FMA3`) để chứng minh đường fma scalar kích hoạt và vẫn chính xác.
- [.github/workflows/linux_qemu.yml](.github/workflows/linux_qemu.yml) (riscv64 và các kiến trúc khác) và [linux-ibm.yml](.github/workflows/linux-ibm.yml) (ppc64le, s390x) chạy `test_ieee754`. `longdouble` là double-double trên ppc64 nên các ca longdouble phải skip có lý do.
- [windows.yml](.github/workflows/windows.yml) (MSVC, `longdouble` = binary64), [macos.yml](.github/workflows/macos.yml) (arm64).
- `spin test -m full`, `spin bench --compare main` cho các phép đã có (không được chậm đi quá ngưỡng đã thống nhất, đặc biệt `maximum`/`minimum` sau khi thêm bước phân xử ±0).

## 5. Thứ tự làm

0. **Nền kiểm thử**: viết `test_ieee754.py` với phần đo hành vi hiện tại, đánh dấu `xfail(strict=True)` cho các ca đã biết sai (±0 của max/min). Không đổi mã.
1. **2019, không đổi hành vi cũ** (`fma` làm trước): `fma`, `total_order`, `augmented_*`, `isnormal`/`issubnormal`/`issignaling`, các biến thể `*_magnitude*`.
2. **2019, đổi nhỏ**: sửa ±0 của `maximum`/`minimum`/`fmax`/`fmin` ở cả đường scalar và SIMD; gỡ `xfail`.
3. **2008**: `ieee_remainder`, `logb`, `round_ties_away`, rà `ldexp`, tài liệu `nextup`/`nextdown`.
4. **1985 và phần phụ**: so sánh signaling, test exhaustive chuyển đổi định dạng, test subnormal (không bật FTZ/DAZ trong build), tài liệu bảng ánh xạ.
5. **Tuỳ chọn (P4)**: cờ inexact, `rounding` context, payload NaN.
6. **Tách riêng**: tích hợp `np.round` fused/fma từ các branch `fix/round-float16` (đang là PR #32916), `exp/round-fma-simd`.

Mỗi bước là một PR riêng, kèm release note và cập nhật `.pyi`.

## 6. Câu hỏi còn mở

- Tên ufunc (`ieee_remainder`, `total_order`, `round_ties_away`, `augmented_add`...) cần thống nhất với upstream trong NEP; hiện chỉ là đề xuất.
- Sửa ±0 trực tiếp hay thêm biến thể `*_ieee` (xem mục 2).
- Có đưa `signaling_*` và `rounding` vào không (rủi ro cao, ít người dùng).
- `augmented_*` cho `longdouble` và float16: cần xác định có hỗ trợ không.
- Decimal: đã bỏ khỏi phạm vi (2026-11-18).

## 8. Thiết kế `np.fma` (đã chốt 2026-11-18)

Công khai, một ufunc duy nhất; không có biến thể `fms`/`fnma` (đổi dấu là chính xác: `np.fma(x, y, -z)`). Lý do công khai: sau khi `np.round` không còn dùng fma thì không còn nơi nào bên trong cần nó, nhưng người dùng không có cách nào khác để có phép fused (`x*y+z` luôn làm tròn hai lần); và `fusedMultiplyAdd` là phép bắt buộc của 754-2008. Dùng cho: Horner, phần dư chính xác của phép nhân (`e = fma(x, y, -p)`), đối chiếu bit-exact với `math.fma`, C, Rust, Julia, CUDA.

**Chữ ký:** `np.fma(x1, x2, x3, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])`; trả về `x1 * x2 + x3` chính xác rồi làm tròn **một lần**.

**Kiểu dữ liệu**
- Có loop: `float16`, `float32`, `float64`, `longdouble`. Kiểu chung của ba đầu vào theo quy tắc numpy thường.
- Số nguyên và bool: nhận được nhưng bị đổi sang số thực **trước** khi tính theo quy tắc ufunc thông thường (đã kiểm bằng `np.sqrt`): `bool`, `int8`, `uint8` thành `float16`; `int16`, `uint16` thành `float32`; `int32`, `uint32`, `int64`, `uint64` thành `float64`. Hệ quả cần ghi vào docstring: `np.fma` trên số nguyên nhỏ được tính bằng `float16` (11 bit); `int64`/`uint64` lớn hơn `2^53` mất chính xác khi đổi; muốn kiểm soát thì truyền `dtype=` tường minh.
- Python `int`/`float` đơn lẻ là scalar yếu (NEP 50). Số phức, datetime, chuỗi, `object`: `TypeError`.

**Phương thức của ufunc:** `reduce`, `accumulate`, `reduceat`, `outer`, `at` không áp dụng (không phải phép hai ngôi): `ValueError`. `out` được trùng `x3` (`np.fma(a, b, acc, out=acc)`).

**Giá trị đặc biệt:** theo 754; NaN lan truyền; `fma(0, inf, z)` cho NaN và đặt invalid (trừ khi `z` là qNaN: tuỳ cài đặt, test không kiểm cờ ca này); dấu của số 0 theo quy tắc phép cộng. Không đổi chế độ làm tròn.

**Cài đặt**
- Scalar: `fma`, `fmaf`, `fmal` của libm (numpy **đã** link libm, `m_dep` trong `numpy/meson.build`; không thêm phụ thuộc). Thêm `fma`, `fmaf`, `fmal` vào danh sách kiểm hàm toán trong [numpy/_core/meson.build](numpy/_core/meson.build) và `npy_fma*` vào [npy_math.h](numpy/_core/include/numpy/npy_math.h); nếu CI phát hiện libm nào sai thì xử lý bằng `#undef HAVE_*` theo nền tảng như numpy vẫn làm.
- Có phần cứng FMA: libm tự chọn (glibc ifunc) và đường SIMD `loops_fma.dispatch.c.src` (đích `AVX2 FMA3`, `AVX512F`, `ASIMD`, `VSX`, `VX`) dùng lệnh fused thật. **Không** dùng `npyv_muladd` khi không có FMA (khi đó nó là `mul` rồi `add`).
- Không có phần cứng: dùng `fma()` của libm (chính xác, chậm hơn). Đo trên máy này (glibc 2.43, scalar, 4 triệu phần tử): `fma` double 3.1 ns phần cứng, 10.2 ns phần mềm (≈3.3 lần); `fmaf` 3.2 ns cả hai. Chấp nhận, **không** tự viết bản tối ưu (rủi ro sai ở biên, mất tính "lõi chấp nhận").
- float16: ép lên `float64`, gọi `fma` double, rồi làm tròn về half; chưa chứng minh được tính đúng ở mọi ca nên bắt buộc có test cấu trúc và ngẫu nhiên lớn so với `Fraction`. Có `AVX512_FP16`/ASIMD half thì dùng lệnh fused thẳng.
- `longdouble`: `fmal` (trên MSVC trùng `float64`).

**Test:** so từng bit với `math.fma` và `fractions.Fraction`, hai lần: có và không có FMA (`NPY_DISABLE_CPU_FEATURES=FMA3` cho SIMD; `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA,-FMA4` cho libm). Ca đặc biệt, kiểu, broadcasting, `out`, `where`, chồng lấn, stride, 0-d.

## 9. Tiến độ (2026-11-18)

Decimal (754-2008) đã bỏ khỏi phạm vi. Phạm vi còn lại: binary float, các phép 2019 (`augmented*`, `minimum`/`maximum`...), làm tròn.

Toàn bộ nằm trên một branch `ieee754` (gộp từ `feat/fma`, `feat/round-ieee-modes`, `feat/augmented`, `plan/ieee754`, các branch này đã xoá 2026-11-18). `fix/round-float16` (PR #32916, đang open) giữ riêng; `ieee754` chứa bản rebase của 2 commit PR đó, PR merge thì bỏ trùng khi rebase. Chưa push gì.

| Việc | Trạng thái |
|---|---|
| `np.fma` công khai, SIMD fused cho AVX2+FMA3 và ASIMD, fallback libm | xong, 136 test |
| `round_ties_away`, `round_ties_zero`, `np.round(mode=)` | xong, 195 test mới |
| `augmented_add`, `augmented_subtract`, `augmented_multiply` | xong, 24 test mới |
| `minimum`/`maximum`/`fmin`/`fmax`: `-0 < +0` | xong, 540 test mới (`test_minmax_zeros.py`); mọi đường: scalar, SIMD, reduce, `at`, float16, longdouble; tốc độ không đổi |
| `maximum_magnitude`, `minimum_magnitude` và hai biến thể `_number` | xong, 72 test mới (`test_minmax_magnitude.py`), loop scalar (chưa SIMD) |
| `isnormal`, `issubnormal`, `issignaling` | xong, 12 test mới (`test_fpclass_ieee.py`); đọc bit nên sNaN không đặt cờ |
| `total_order`, `total_order_mag` | xong, 9 test mới (`test_total_order.py`); khoá bit không dấu |
| `ieee_remainder`, `logb` | xong, 13 test mới (`test_ieee_remainder_logb.py`); gọi `remainder`/`logb` của libm (thêm vào `mandatory_math_funcs`) |
| `augmented_*` theo đúng 754-2019 mục 9.5 | xong: đuôi bằng 0 mang dấu của `h`, điểm giữa trên `max` giữ `max` không bật overflow, tích underflow tính chính xác qua định trị; đối chiếu mô hình `Fraction` và ca test của `fp-ieee` (61 test) |
| `np.ma.round(mode=)`, stub chính xác cho `fma`/`augmented_*`, reveal test mypy | xong |
| so sánh signaling (`signaling_less`... 6 hàm) | xong, bật invalid với mọi NaN |
| `get_payload`, `set_payload`, `set_payload_signaling` | xong cho e, f, d (58 test cùng nhóm trên) |
| cờ inexact trong `errstate` + `rint` là roundToIntegralExact | xong (59 test, `test_inexact_flag.py`); `floor`/`ceil`/`trunc` SIMD x86 thôi bật inexact |

Toàn bộ suite đỗ 50612, 0 lỗi.

### Vì sao `np.round` không dùng fma
- `decimals=0` (mọi chế độ): là `rint`/`trunc`/... trên chính `x`, không có phép nhân nào để gộp, nên fma không có chỗ dùng.
- `decimals != 0`: giữ nguyên lõi `rint(x * 10^d) / 10^d`. Lúc đầu có nhánh `exp/round-fma-simd` dùng fma để đo sai số của `x * p` rồi sửa điểm giữa (`2.675`, `6.35`...), nhưng đã quyết bỏ: đó là hiệu chỉnh hành vi, không phải chuẩn hoá chế độ làm tròn, và làm tròn "theo số thập phân được viết" thuộc về kiểu thập phân (đã bỏ). Vì vậy `2.675 -> 2.68`, `6.35 -> 6.4` giữ nguyên.
- fma công khai là `np.fma`, và `augmented_multiply` dùng fma để lấy sai số của tích; `np.round` thì không.
- Nếu sau này muốn: thêm tuỳ chọn riêng (không đổi mặc định) dùng `np.fma` để làm tròn đúng theo giá trị nhị phân chính xác của `x * p`.

### `augmented_*` (đã cài, đã đối chiếu)
- `h` là kết quả chính xác làm tròn gần nhất, hoà về phía 0; `t` là `exact - h` làm tròn cùng cách (chỉ khác `exact - h` khi đuôi underflow). `t` bằng 0 thì mang dấu của `h`.
- Đầu vào NaN hoặc vô cực, kết quả chính xác bằng 0, hoặc tràn: cả hai đầu ra là kết quả phép thường. Điểm giữa ngay trên `max` làm tròn về `max` (ties-to-zero), không bật cờ overflow.
- Nguồn đối chiếu: mô hình tham chiếu của thư viện Haskell `fp-ieee` (viết theo văn bản chuẩn) và các ca test của nó; chưa đọc trực tiếp văn bản IEEE 754-2019.

### Còn lại trong ma trận mục 1
Không còn hàm nào trong ma trận. `longdouble` (để sau): code có cho mọi định dạng, chỉ x86 80-bit được chạy thử; định dạng khác (quad, double-double) và phần cứng khác chưa kiểm.

### min/max ±0 và `*_magnitude*` (2026-11-18)
- Đây là đổi hành vi duy nhất của mục 2: `minimum(+0, -0)` và `maximum(-0, +0)` nay cố định theo thứ tự `-0 < +0`, không còn phụ thuộc thứ tự tham số hay đường tính. Cần release note `compatibility` khi có số PR.
- Reduce giữ đường vector gốc (nhanh), chỉ tính lại bằng scalar khi kết quả bằng 0. ARM (ASIMD) dựa vào FMAX/FMIN đã xếp ±0 đúng, nên bỏ bước sửa; chưa chạy thử trên ARM.
- `complex` không đổi (so sánh từ điển, ngoài 754). `np.ma`, `nanmin`/`nanmax` đi qua cùng loop nên được hưởng; `argmin`/`argmax` không đổi.
- `*_magnitude*` chỉ có loop scalar cho `e, f, d, g`; `sNaN` đặt cờ invalid như chuẩn, khác `maximum`/`minimum` (không đặt cờ).

### Phân loại và totalOrder (2026-11-18)
- `longdouble`: đọc bit qua `npy_math_private.h` cho x86 80-bit và IEEE quad; `longdouble == double` dùng đường double; double-double (PowerPC) dùng double đứng đầu, rồi double sau cho `total_order`. Chỉ x86 80-bit được chạy thử.
- Bit quiet của NaN là bit cao nhất của phần định trị (x86, ARM, RISC-V, POWER). MIPS cũ (trước NaN2008) ngược lại, không hỗ trợ.
- `total_order` chưa dùng làm khoá sắp xếp (`np.sort(kind=...)`); thứ tự giữa các NaN cùng dấu và cùng loại theo payload (chuẩn để tuỳ cài đặt).

### Cờ inexact (2026-11-18)
- `np.errstate(inexact=...)`, `np.seterr(inexact=...)`, `np.geterr()['inexact']`; mặc định `'ignore'`, `all=` không gồm nó (gần như mọi phép đều inexact). Cờ phần cứng chỉ được xoá và đọc khi bật, nên mặc định không tốn gì.
- `geterr()` có thêm khoá `'inexact'`: là thay đổi thấy được (doctest, code so sánh dict); đã sửa doctest và `TestSeterr::test_default`.
- Chỉ phép ufunc trên mảng báo inexact; số học trên scalar numpy (`scalarmath.c.src`) chưa.
- `np.rint` (và `np.round(mode='ties_even')`) là roundToIntegralExact, bật inexact như C `rint`. SIMD ARM (`frintn`) không bật cờ: chưa đảm bảo trên ARM. `round_ties_*` của `longdouble` còn bật inexact (để sau cùng longdouble).

### SIMD (2026-11-19)
- `loops_ieee754.dispatch.c.src` (baseline, `X86_V3`, `ASIMD`), universal intrinsics, mảng contiguous float32/float64; strided, đuôi, float16, longdouble dùng loop scalar (`*_scalar`).
- Khối cần xử lý chính xác (NaN, tràn, underflow, điểm giữa) chuyển sang scalar; không so sánh có thứ tự trên NaN thô (SSE/NEON bật invalid). `augmented_multiply`, `ieee_remainder` chỉ vector khi có FMA (X86_V3, ASIMD); baseline SSE dùng scalar.
- `test_ieee754_simd.py` so vector với scalar từng bit và từng cờ, cả đường AVX2 và SSE; có kiểm vùng nhớ chồng (accumulate).
- Tốc độ (ns/phần tử, f32/f64, trước → sau): round_ties 9,2→0,19 / 9,4→0,35; augmented_add 13→0,53 / 13→1,05; augmented_multiply 4,5→0,50 / 4,7→0,99; magnitude 1,0→0,19 / 1,15→0,35; total_order 1,05→0,10 / 1,4→0,22; isnormal 0,75→0,08 / 0,9→0,14; signaling 0,87→0,17 / 0,86→0,34; ieee_remainder 5,7→0,48 / 5,6→0,92; logb 1,8→0,19 / 1,8→0,40; get_payload 0,52→0,09 / 0,71→0,20.
- Chưa chạy thử trên ARM (NEON) và AVX512.
