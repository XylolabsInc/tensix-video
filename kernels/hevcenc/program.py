# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Stream-independent Tensix SFPU programs for HEVC transforms and chroma Q/DQ (H.265 §8.6.4)."""
from functools import lru_cache

from kernels.sfpu_schedule import check_directory

from .sfpu import SFPU

A, B = 0, 32

# Signed-digit shift-add decompositions for HEVC 7-bit DCT-II constants.
_SHIFT_ADD_TERMS = {
    18: ((4, 1), (1, 1)),
    36: ((5, 1), (2, 1)),
    50: ((6, 1), (4, -1), (1, 1)),
    64: ((6, 1),),
    75: ((6, 1), (3, 1), (2, 1), (0, -1)),
    83: ((6, 1), (4, 1), (2, 1), (0, -1)),
    89: ((6, 1), (4, 1), (3, 1), (0, 1)),
}


def clip_s16(p, val, t1, t2):
    """Exact 10-insn Clip3(-32768, 32767, x) = (|x + 32768| - |x - 32767| - 1) >> 1."""
    p.immediate(t2, -32768)
    p.move(t1, val)
    p.subtract_from(t1, t2)
    p.absolute(t1, t1)
    p.immediate(t2, 32767)
    p.subtract_from(val, t2)
    p.absolute(val, val)
    p.subtract_from(val, t1)
    p.offset(val, val, -1)
    p.shift(val, val, -1)


def round_shift(p, reg, shift, tmp=7):
    bias = 1 << (shift - 1)
    if bias <= 2047:
        p.offset(reg, reg, bias)
    else:
        p.immediate(tmp, bias)
        p.add(reg, tmp)
    p.shift(reg, reg, -shift)


def mul_const_add(p, acc, src, c, tmp, init=False):
    """acc += c * src (or acc = c * src when init=True) without SFPMUL24."""
    neg = c < 0
    for sh, sgn in _SHIFT_ADD_TERMS[-c if neg else c]:
        eff_pos = (sgn > 0) ^ neg
        if init:
            if eff_pos:
                if sh == 0:
                    p.move(acc, src)
                else:
                    p.shift(acc, src, sh)
            else:
                if sh == 0:
                    p.move(tmp, src)
                else:
                    p.shift(tmp, src, sh)
                p.immediate(acc, 0)
                p.subtract_from(tmp, acc)
                p.move(acc, tmp)
            init = False
        else:
            if eff_pos:
                if sh == 0:
                    p.add(acc, src)
                else:
                    p.shift(tmp, src, sh)
                    p.add(acc, tmp)
            else:
                if sh == 0:
                    p.move(tmp, src)
                else:
                    p.shift(tmp, src, sh)
                p.subtract_from(tmp, acc)
                p.move(acc, tmp)


def dct8_1d(forward, shift, do_clip):
    """Zero-mul24 Chen/HM butterfly 1D 8-point DCT-II in A[0..7]."""
    p = SFPU()
    T = B + 8
    if forward:
        for i in range(4):
            p.load(0, A + i)
            p.load(1, A + 7 - i)
            p.move(2, 0)
            p.add(2, 1)
            p.subtract_from(1, 0)
            p.store(2, T + i)
            p.store(1, T + 4 + i)
        p.load(0, T + 0); p.load(3, T + 3)
        p.move(4, 0); p.add(4, 3)
        p.subtract_from(3, 0)
        p.load(1, T + 1); p.load(2, T + 2)
        p.move(5, 1); p.add(5, 2)
        p.subtract_from(2, 1)
        p.move(0, 4); p.add(0, 5); p.shift(0, 0, 6)
        round_shift(p, 0, shift, 7)
        p.store(0, A + 0)
        p.subtract_from(5, 4); p.shift(5, 5, 6)
        round_shift(p, 5, shift, 7)
        p.store(5, A + 4)
        mul_const_add(p, 0, 3, 83, 6, init=True)
        mul_const_add(p, 0, 2, 36, 6, init=False)
        round_shift(p, 0, shift, 7)
        p.store(0, A + 2)
        mul_const_add(p, 0, 3, 36, 6, init=True)
        mul_const_add(p, 0, 2, -83, 6, init=False)
        round_shift(p, 0, shift, 7)
        p.store(0, A + 6)
        p.load(1, T + 4); p.load(2, T + 5); p.load(3, T + 6); p.load(4, T + 7)
        for out_k, coefs in (
            (1, (89, 75, 50, 18)),
            (3, (75, -18, -89, -50)),
            (5, (50, -89, 18, 75)),
            (7, (18, -50, 75, -89)),
        ):
            mul_const_add(p, 0, 1, coefs[0], 6, init=True)
            mul_const_add(p, 0, 2, coefs[1], 6, init=False)
            mul_const_add(p, 0, 3, coefs[2], 6, init=False)
            mul_const_add(p, 0, 4, coefs[3], 6, init=False)
            round_shift(p, 0, shift, 7)
            p.store(0, A + out_k)
    else:
        p.load(0, A + 0); p.load(1, A + 4)
        p.move(4, 0); p.add(4, 1); p.shift(4, 4, 6)
        p.subtract_from(1, 0); p.shift(1, 1, 6)
        p.load(2, A + 2); p.load(3, A + 6)
        mul_const_add(p, 5, 2, 83, 6, init=True)
        mul_const_add(p, 5, 3, 36, 6, init=False)
        mul_const_add(p, 0, 2, 36, 6, init=True)
        mul_const_add(p, 0, 3, -83, 6, init=False)
        p.move(2, 4); p.add(2, 5); p.store(2, T + 0)
        p.subtract_from(5, 4); p.store(5, T + 3)
        p.move(2, 1); p.add(2, 0); p.store(2, T + 1)
        p.subtract_from(0, 1); p.store(0, T + 2)
        p.load(1, A + 1); p.load(2, A + 3); p.load(3, A + 5); p.load(4, A + 7)
        for idx, coefs in (
            (0, (89, 75, 50, 18)),
            (1, (75, -18, -89, -50)),
            (2, (50, -89, 18, 75)),
            (3, (18, -50, 75, -89)),
        ):
            mul_const_add(p, 0, 1, coefs[0], 6, init=True)
            mul_const_add(p, 0, 2, coefs[1], 6, init=False)
            mul_const_add(p, 0, 3, coefs[2], 6, init=False)
            mul_const_add(p, 0, 4, coefs[3], 6, init=False)
            p.load(5, T + idx)
            p.move(6, 5); p.add(6, 0)
            round_shift(p, 6, shift, 7)
            if do_clip:
                clip_s16(p, 6, 7, 5)
                p.load(5, T + idx)
            p.store(6, A + idx)
            p.subtract_from(0, 5)
            round_shift(p, 0, shift, 7)
            if do_clip:
                clip_s16(p, 0, 7, 5)
            p.store(0, A + 7 - idx)
    return p


def _dct4_1d_pass(p, src_lines, dst_lines, forward, shift, do_clip):
    for s_idx, d_idx in zip(src_lines, dst_lines):
        if forward:
            p.load(0, s_idx[0]); p.load(3, s_idx[3])
            p.move(4, 0); p.add(4, 3)
            p.subtract_from(3, 0)
            p.load(1, s_idx[1]); p.load(2, s_idx[2])
            p.move(5, 1); p.add(5, 2)
            p.subtract_from(2, 1)
            p.move(0, 4); p.add(0, 5); p.shift(0, 0, 6); round_shift(p, 0, shift, 7); p.store(0, d_idx[0])
            p.subtract_from(5, 4); p.shift(5, 5, 6); round_shift(p, 5, shift, 7); p.store(5, d_idx[2])
            mul_const_add(p, 0, 3, 83, 6, init=True)
            mul_const_add(p, 0, 2, 36, 6, init=False)
            round_shift(p, 0, shift, 7); p.store(0, d_idx[1])
            mul_const_add(p, 0, 3, 36, 6, init=True)
            mul_const_add(p, 0, 2, -83, 6, init=False)
            round_shift(p, 0, shift, 7); p.store(0, d_idx[3])
        else:
            p.load(0, s_idx[0]); p.load(2, s_idx[2])
            p.move(4, 0); p.add(4, 2); p.shift(4, 4, 6)
            p.subtract_from(2, 0); p.shift(2, 2, 6)
            p.load(1, s_idx[1]); p.load(3, s_idx[3])
            mul_const_add(p, 5, 1, 83, 6, init=True)
            mul_const_add(p, 5, 3, 36, 6, init=False)
            mul_const_add(p, 0, 1, 36, 6, init=True)
            mul_const_add(p, 0, 3, -83, 6, init=False)
            p.move(1, 4); p.add(1, 5); round_shift(p, 1, shift, 7)
            if do_clip:
                clip_s16(p, 1, 6, 7)
            p.store(1, d_idx[0])
            p.subtract_from(5, 4); round_shift(p, 5, shift, 7)
            if do_clip:
                clip_s16(p, 5, 6, 7)
            p.store(5, d_idx[3])
            p.move(1, 2); p.add(1, 0); round_shift(p, 1, shift, 7)
            if do_clip:
                clip_s16(p, 1, 6, 7)
            p.store(1, d_idx[1])
            p.subtract_from(0, 2); round_shift(p, 0, shift, 7)
            if do_clip:
                clip_s16(p, 0, 6, 7)
            p.store(0, d_idx[2])


def dct4_2d(forward):
    """Full 2D 4x4 DCT-II in vectors A[0..15] using B[0..15] as scratch."""
    p = SFPU()
    rows_a = [[A + 4 * r + c for c in range(4)] for r in range(4)]
    rows_b = [[B + 4 * r + c for c in range(4)] for r in range(4)]
    cols_a = [[A + 4 * r + c for r in range(4)] for c in range(4)]
    cols_b = [[B + 4 * r + c for r in range(4)] for c in range(4)]
    if forward:
        _dct4_1d_pass(p, rows_a, rows_b, True, 1, False)
        _dct4_1d_pass(p, cols_b, cols_a, True, 8, False)
    else:
        _dct4_1d_pass(p, cols_a, cols_b, False, 7, True)
        _dct4_1d_pass(p, rows_b, rows_a, False, 12, True)
    return p


def qdq_4x4():
    """Fused HEVC 4x4 deadzone quant + dequant (exact for QP 0..51, intra/inter).

    Input:  A[0..15] = 4x4 DCT coefficients, A[16..19] = (qs2, qoff2, deq_mul, deq_add).
    Output: A[0..15] = clipped int16 dequantized coefficients, A[16..31] = signed levels.
    """
    p = SFPU()
    p.load(5, A + 16)
    p.load(6, A + 17)
    p.load(7, A + 18)
    p.load(4, A + 19)
    p.store(4, B + 16)
    for i in range(16):
        p.load(0, A + i)
        p.shift(3, 0, -31, signed=True)
        p.absolute(0, 0)
        p.mul24(1, 0, 5, high=True)
        p.mul24(2, 0, 5, high=False)
        p.shift(1, 1, 5, signed=False)
        p.add(2, 6)
        p.shift(2, 2, -18, signed=False)
        p.add(1, 2)
        p.shift(1, 1, -9, signed=False)
        p.mul24(2, 1, 7, high=False)
        p.move(4, 3)
        p.bitand(4, 1)
        p.shift(4, 4, 1, signed=True)
        p.subtract_from(4, 1)
        p.store(4, A + 16 + i)
        p.bitand(3, 2)
        p.shift(3, 3, 1, signed=True)
        p.subtract_from(3, 2)
        p.load(4, B + 16)
        p.add(3, 4)
        p.shift(3, 3, -1, signed=True)
        clip_s16(p, 3, 0, 4)
        p.store(3, A + i)
    return p


def pack_programs(programs):
    image = [0] * (2 * len(programs))
    for i, prog in enumerate(programs):
        image[2 * i:2 * i + 2] = [len(image), len(prog.words)]
        image.extend(prog.words)
    check_directory(image, 0, len(programs))
    return image


@lru_cache(maxsize=None)
def program_image():
    """Return packed SFPU instruction image verified against multiply hazards.

    Directory order agrees with Operation in tile_layout.hpp:
      0: fwd_dct8_h  (1D 8-point forward DCT-II, shift 2)
      1: fwd_dct8_v  (1D 8-point forward DCT-II, shift 9)
      2: inv_dct8_v  (1D 8-point inverse DCT-II, shift 7, clip_s16)
      3: inv_dct8_h  (1D 8-point inverse DCT-II, shift 12, clip_s16)
      4: fwd_dct4_2d (2D 4x4 forward DCT-II, shift 1 + 8)
      5: inv_dct4_2d (2D 4x4 inverse DCT-II, shift 7 + 12, clip_s16)
      6: qdq_4x4     (4x4 deadzone quant + dequant for fused chroma op)
    """
    return pack_programs([
        dct8_1d(True, 2, False),
        dct8_1d(True, 9, False),
        dct8_1d(False, 7, True),
        dct8_1d(False, 12, True),
        dct4_2d(True),
        dct4_2d(False),
        qdq_4x4(),
    ])
