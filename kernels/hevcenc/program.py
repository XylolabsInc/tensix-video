# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Stream-independent Tensix SFPU programs for HEVC transforms (H.265 §8.6.4)."""
from kernels.sfpu_schedule import check_directory

from .sfpu import SFPU

A, B = 0, 32

DST4 = (
    (29, 55, 74, 84),
    (74, 74, 0, -74),
    (84, -29, -74, 55),
    (55, -84, 74, -29),
)

DCT4 = (
    (64, 64, 64, 64),
    (83, 36, -36, -83),
    (64, -64, -64, 64),
    (36, -83, 83, -36),
)

DCT8 = (
    (64, 64, 64, 64, 64, 64, 64, 64),
    (89, 75, 50, 18, -18, -50, -75, -89),
    (83, 36, -36, -83, -83, -36, 36, 83),
    (75, -18, -89, -50, 50, 89, 18, -75),
    (64, -64, -64, 64, 64, -64, -64, 64),
    (50, -89, 18, 75, -75, -18, 89, -50),
    (36, -83, 83, -36, -36, 83, -83, 36),
    (18, -50, 75, -89, 89, -75, 50, -18),
)


def immediate32(p, dest, value):
    if -32768 <= value <= 32767:
        p.immediate(dest, value)
    else:
        p.emit(0x71, (dest << 20) | (8 << 16) | ((value >> 16) & 0xffff))
        p.emit(0x71, (dest << 20) | (10 << 16) | (value & 0xffff))


def clip_s16(p, value, temp, bound):
    """Clip3(-32768, 32767, x) = lo + (|x - lo| - |x - hi| + hi - lo) >> 1."""
    immediate32(p, bound, 32767)
    p.move(temp, value)
    p.subtract_from(temp, bound)
    p.absolute(temp, temp)
    immediate32(p, bound, -32768)
    p.subtract_from(value, bound)
    p.absolute(value, value)
    p.subtract_from(temp, value)
    immediate32(p, value, 65535)
    p.add(temp, value)
    p.shift(value, temp, -1)
    p.add(value, bound)


def round_shift(p, reg, shift):
    bias = 1 << (shift - 1)
    if bias <= 2047:
        p.offset(reg, reg, bias)
    else:
        p.immediate(3, bias)
        p.add(reg, 3)
    p.shift(reg, reg, -shift)


def dot(p, indices, weights):
    """Exact signed dot product where every |x * weight| < 2^22."""
    p.immediate(0, 0)
    for addr, w in zip(indices, weights):
        if w == 0:
            continue
        p.load(1, addr)
        aw = abs(w)
        if aw == 64:
            p.shift(1, 1, 6)
        else:
            p.immediate(2, aw)
            p.mul24(1, 1, 2)
            # Recover signed 23-bit product via sign extension from bit 22.
            p.shift(1, 1, 9)
            p.shift(1, 1, -9)
        if w > 0:
            p.add(0, 1)
        else:
            p.subtract_from(1, 0)
            p.move(0, 1)


def dct8_1d(transpose, shift, do_clip):
    """1D 8-point DCT-II (forward if transpose=False, inverse if transpose=True)."""
    p = SFPU()
    src = [A + j for j in range(8)]
    for k in range(8):
        weights = [DCT8[j][k] if transpose else DCT8[k][j] for j in range(8)]
        dot(p, src, weights)
        round_shift(p, 0, shift)
        if do_clip:
            clip_s16(p, 0, 1, 2)
        p.store(0, B + k)
    for k in range(8):
        p.load(0, B + k)
        p.store(0, A + k)
    return p


def transform4_2d(mat, forward):
    """Full 2D 4x4 transform (DST-VII or DCT-II) in vectors A+0..A+15."""
    p = SFPU()
    if forward:
        # Pass 1: horizontal (shift 1) A -> B
        for r in range(4):
            row = [A + 4 * r + k for k in range(4)]
            for c in range(4):
                dot(p, row, [mat[c][k] for k in range(4)])
                round_shift(p, 0, 1)
                p.store(0, B + 4 * r + c)
        # Pass 2: vertical (shift 8) B -> A
        for c in range(4):
            col = [B + 4 * k + c for k in range(4)]
            for r in range(4):
                dot(p, col, [mat[r][k] for k in range(4)])
                round_shift(p, 0, 8)
                p.store(0, A + 4 * r + c)
    else:
        # Pass 1: vertical (shift 7 + clip_s16) A -> B
        for c in range(4):
            col = [A + 4 * k + c for k in range(4)]
            for r in range(4):
                dot(p, col, [mat[k][r] for k in range(4)])
                round_shift(p, 0, 7)
                clip_s16(p, 0, 1, 2)
                p.store(0, B + 4 * r + c)
        # Pass 2: horizontal (shift 12 + clip_s16) B -> A
        for r in range(4):
            row = [B + 4 * r + k for k in range(4)]
            for c in range(4):
                dot(p, row, [mat[k][c] for k in range(4)])
                round_shift(p, 0, 12)
                clip_s16(p, 0, 1, 2)
                p.store(0, A + 4 * r + c)
    return p


def pack_programs(programs):
    image = [0] * (2 * len(programs))
    for i, prog in enumerate(programs):
        image[2 * i:2 * i + 2] = [len(image), len(prog.words)]
        image.extend(prog.words)
    check_directory(image, 0, len(programs))
    return image


def program_image():
    """Return packed SFPU instruction image verified against multiply hazards.

    Directory order agrees with Operation in tile_layout.hpp:
      0: fwd_dct8_h  (shift 2)
      1: fwd_dct8_v  (shift 9)
      2: inv_dct8_v  (shift 7 + clip_s16)
      3: inv_dct8_h  (shift 12 + clip_s16)
      4: fwd_dst4_2d (shift 1, shift 8)
      5: inv_dst4_2d (shift 7 + clip_s16, shift 12 + clip_s16)
      6: fwd_dct4_2d (shift 1, shift 8)
      7: inv_dct4_2d (shift 7 + clip_s16, shift 12 + clip_s16)
    """
    programs = [
        dct8_1d(False, 2, False),
        dct8_1d(False, 9, False),
        dct8_1d(True, 7, True),
        dct8_1d(True, 12, True),
        transform4_2d(DST4, True),
        transform4_2d(DST4, False),
        transform4_2d(DCT4, True),
        transform4_2d(DCT4, False),
    ]
    return pack_programs(programs)
