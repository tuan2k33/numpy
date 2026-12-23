# Thay đổi của branch `ieee754` so với `main`

Số dòng là số dòng trong file ở branch `ieee754` (đầu đoạn–cuối đoạn được thêm/sửa).

## `IEEE754_PLAN.md` (+235 −0)  
plan (nên bỏ khỏi PR)  
Dòng: 1–235

## `ROUND_IEEE_PLAN.md` (+129 −0)  
plan (nên bỏ khỏi PR)  
Dòng: 1–129

## `benchmarks/benchmarks/bench_ufunc.py` (+13 −8)  
danh sách ufunc cho asv  
Dòng: 11–12, 16–19, 21–24, 27–28, 30

## `doc/source/reference/routines.logic.rst` (+11 −0)  
tài liệu: tên ufunc mới  
Dòng: 23–25, 68–75

## `doc/source/reference/routines.math.rst` (+12 −0)  
tài liệu: tên ufunc mới  
Dòng: 21, 53–54, 95, 111–113, 119, 170–171, 178–179

## `doc/source/reference/ufuncs.rst` (+23 −0)  
tài liệu: tên ufunc mới  
Dòng: 272, 286–287, 333, 369–376, 447–449, 452–454, 458–462

## `numpy/__init__.py` (+26 −0)  
xuất tên mới  
Dòng: 167–169, 252, 269, 282, 306–308, 325, 339–340, 347–348, 398–399, 409–410, 412–417, 438–439

## `numpy/__init__.pyi` (+47 −12)  
stub: xuất tên, ndarray.round(mode=)  
Dòng: 387–389, 415, 421, 426, 434–436, 449, 457–458, 460–461, 478–481, 483–488, 498–499, 739, 742–747, 749–751, 1040–1043, 2027, 2029–2031, 2033–2035

## `numpy/_core/__init__.pyi` (+52 −0)  
stub: xuất tên  
Dòng: 253–255, 282, 289, 294, 301–303, 316, 323–324, 326–327, 345–348, 350–355, 365–366, 394–396, 508, 525, 538, 562–564, 581, 595–596, 603–604, 651–652, 665–666, 668–673, 694–695

## `numpy/_core/_add_newdocs.py` (+2 −2)  
docstring ndarray.round(mode=)  
Dòng: 4323, 4325

## `numpy/_core/_ufunc_config.py` (+43 −18)  
errstate/seterr/geterr: inexact  
Dòng: 20–21, 41–42, 51–54, 77–78, 91–92, 101–102, 106–107, 117–118, 131–132, 152–153, 160–161, 314–315, 335–336, 426, 465–466, 474, 482–483, 491, 500–501, 506–507, 524–525, 530–531

## `numpy/_core/_ufunc_config.pyi` (+7 −1)  
stub: inexact  
Dòng: 25, 34–36, 48, 66–67

## `numpy/_core/code_generators/generate_umath.py` (+164 −0)  
đăng ký 31 ufunc + dispatch  
Dòng: 1087–1190, 1237–1296

## `numpy/_core/code_generators/ufunc_docstrings.py` (+1043 −2)  
docstring 31 ufunc, ghi chú rint  
Dòng: 48–51, 1852–2454, 4438–4443, 4607–5036

## `numpy/_core/feature_detection_math.h` (+3 −0)  
khai báo fma/remainder/logb cho meson dò libm  
Dòng: 44–46

## `numpy/_core/fromnumeric.py` (+35 −6)  
np.round/around(mode=)  
Dòng: 3864, 3869, 3871, 3886–3905, 3921, 3927–3928, 3979–3982, 3985–3986, 3991, 4004–4005

## `numpy/_core/fromnumeric.pyi` (+24 −12)  
stub mode  
Dòng: 22, 3862–3863, 3866, 3868, 3870, 3872, 3878–3879, 3882, 3884, 3886, 3888, 3890, 3892, 3894, 3896, 3902–3903, 3910–3911, 3919, 3926–3927

## `numpy/_core/include/numpy/npy_math.h` (+15 −0)  
npy_fma, npy_ieee_remainder, npy_logb, NPY_FPE_INEXACT  
Dòng: 205–207, 282–284, 329–331, 586, 604–608

## `numpy/_core/meson.build` (+11 −1)  
libm bắt buộc + 2 target dispatch  
Dòng: 248, 1118–1127

## `numpy/_core/multiarray.py` (+13 −7)  
_override___module__ cho ufunc mới  
Dòng: 85–86, 90–93, 95–97, 99–101, 103

## `numpy/_core/numeric.pyi` (+52 −0)  
stub: xuất tên  
Dòng: 254–256, 282, 289, 294, 300–302, 314, 321–322, 324–325, 341–344, 346–351, 361–362, 388–390, 486, 503, 514, 537–539, 555, 568–569, 575–576, 619–620, 632–633, 635–640, 660–661

## `numpy/_core/src/common/simd/avx2/math.h` (+6 −6)  
floor/ceil/trunc: _MM_FROUND_NO_EXC  
Dòng: 242–243, 246–247, 250–251

## `numpy/_core/src/common/simd/avx512/math.h` (+6 −6)  
như trên  
Dòng: 298–299, 302–303, 306–307

## `numpy/_core/src/common/simd/sse/math.h` (+6 −6)  
như trên  
Dòng: 316–317, 368–369, 415–416

## `numpy/_core/src/multiarray/calculation.c` (+69 −7)  
PyArray_RoundMode + sửa tràn float16 (PR #32916)  
Dòng: 568–586, 592–598, 601, 634–635, 655–656, 670–704, 723, 726, 773

## `numpy/_core/src/multiarray/calculation.h` (+14 −0)  
enum NPY_ROUND_MODE  
Dòng: 31–44

## `numpy/_core/src/multiarray/methods.c` (+43 −2)  
ndarray.round(mode=)  
Dòng: 2753–2791, 2797, 2803–2804, 2808

## `numpy/_core/src/multiarray/module_state_fields.h` (+3 −0)  
con trỏ ufunc trunc/round_ties_*  
Dòng: 268–270

## `numpy/_core/src/multiarray/number.c` (+3 −0)  
như trên  
Dòng: 120–122

## `numpy/_core/src/npymath/ieee754.c.src` (+26 −0)  
get/clear/set cờ inexact  
Dòng: 387–412

## `numpy/_core/src/umath/extobj.c` (+16 −0)  
errstate inexact: lưu, báo, đọc cờ  
Dòng: 71, 221, 232, 302–306, 362–366, 565–567

## `numpy/_core/src/umath/extobj.h` (+17 −0)  
mask inexact + npy_clear_ufunc_fperr  
Dòng: 5, 31–46

## `numpy/_core/src/umath/loops.c.src` (+743 −14)  
loop scalar mọi ufunc mới, half ±0, augmented, ...  
Dòng: 19, 26, 1262–1447, 1456, 1539–1590, 1998–2489, 2492, 2501, 2526, 2535, 2544, 2569, 2582–2583, 2600–2601

## `numpy/_core/src/umath/loops.h.src` (+51 −0)  
khai báo loop scalar + dispatch  
Dòng: 345–372, 462–484

## `numpy/_core/src/umath/loops_fma.dispatch.c.src` (+80 −0)  
SIMD np.fma (mới)  
Dòng: 1–80

## `numpy/_core/src/umath/loops_ieee754.dispatch.c.src` (+641 −0)  
SIMD 25 ufunc IEEE (mới)  
Dòng: 1–641

## `numpy/_core/src/umath/loops_minmax.dispatch.c.src` (+131 −45)  
±0 cho min/max/fmin/fmax (scalar, SIMD, reduce)  
Dòng: 18–21, 25–27, 31–43, 57, 73–76, 105–131, 148–149, 152–158, 168–171, 189–193, 196, 198, 204–212, 320–321, 344–349, 353–356, 367–370, 389–399, 403–404, 406–407, 414–428, 770–773

## `numpy/_core/src/umath/reduction.c` (+1 −1)  
xoá cờ trước loop (inexact)  
Dòng: 442

## `numpy/_core/src/umath/ufunc_object.c` (+12 −9)  
như trên, 10 chỗ  
Dòng: 1020, 1208, 2161, 2917, 3327, 3838, 6354–6357, 6410, 6560

## `numpy/_core/tests/test_augmented.py` (+334 −0)  
test mới  
Dòng: 1–334

## `numpy/_core/tests/test_fma.py` (+318 −0)  
test mới  
Dòng: 1–318

## `numpy/_core/tests/test_fpclass_ieee.py` (+109 −0)  
test mới  
Dòng: 1–109

## `numpy/_core/tests/test_ieee754_simd.py` (+113 −0)  
test mới  
Dòng: 1–113

## `numpy/_core/tests/test_ieee_remainder_logb.py` (+82 −0)  
test mới  
Dòng: 1–82

## `numpy/_core/tests/test_inexact_flag.py` (+83 −0)  
test mới  
Dòng: 1–83

## `numpy/_core/tests/test_minmax_magnitude.py` (+92 −0)  
test mới  
Dòng: 1–92

## `numpy/_core/tests/test_minmax_zeros.py` (+111 −0)  
test mới  
Dòng: 1–111

## `numpy/_core/tests/test_multiarray.py` (+42 −0)  
test sửa tràn float16 (PR #32916)  
Dòng: 2276–2317

## `numpy/_core/tests/test_numeric.py` (+2 −1)  
geterr có khoá inexact  
Dòng: 949–950

## `numpy/_core/tests/test_round_modes.py` (+293 −0)  
test mới  
Dòng: 1–293

## `numpy/_core/tests/test_signaling_payload.py` (+100 −0)  
test mới  
Dòng: 1–100

## `numpy/_core/tests/test_total_order.py` (+88 −0)  
test mới  
Dòng: 1–88

## `numpy/_core/tests/test_umath.py` (+2 −2)  
logb trong BYZERO_ERR; lọc accumulate_cmp  
Dòng: 1946, 5378

## `numpy/_core/umath.py` (+13 −7)  
__all__  
Dòng: 48, 52–55, 57–59, 62–66

## `numpy/_core/umath.pyi` (+195 −0)  
stub 31 ufunc, kiểu _ufunc_31_f/_ufunc_22_augmented  
Dòng: 67–69, 95, 102, 107, 113–115, 127, 135–136, 138–139, 155–158, 160–165, 175–176, 3296–3309, 3345–3397, 21888–21983, 21988–21989, 22024–22027

## `numpy/ma/core.py` (+8 −6)  
ma.round(mode=)  
Dòng: 5613, 5617, 5636, 8217, 8234–8235, 8267, 8269

## `numpy/ma/core.pyi` (+13 −9)  
stub  
Dòng: 68, 2411, 2413–2415, 2417–2419, 4217, 4219, 4221, 4223, 4225

## `numpy/typing/tests/data/fail/ieee754.pyi` (+4 −0)  
test mới  
Dòng: 1–4

## `numpy/typing/tests/data/reveal/ieee754.pyi` (+40 −0)  
test mới  
Dòng: 1–40
