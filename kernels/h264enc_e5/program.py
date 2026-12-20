# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Stream-independent Tensix SFPU programs for the H.264 encoder."""
from functools import lru_cache

from kernels.sfpu_schedule import check_directory

from .sfpu import SFPU

A, B = 0, 32


@lru_cache(maxsize=None)
def program_image():
    """Return packed SFPU instruction image verified against multiply hazards.

    Directory order agrees with Operation in tile_layout.hpp:
      0: forward_transform (24 x 4x4 fused residual + forward integer butterfly)
      1: inverse_recon     (24 x 4x4 fused inverse butterfly + round + add pred + clip)
    """
    return pack_programs([
        forward_transform(),
        inverse_recon(),
    ])


def pack_programs(programs):
    image = [0] * (2 * len(programs))
    for i, prog in enumerate(programs):
        image[2 * i:2 * i + 2] = [len(image), len(prog.words)]
        image.extend(prog.words)
    check_directory(image, 0, len(programs))
    return image


def clip_u8(p, reg, temp):
    """Clamp signed int32 reg to [0, 255]: (|x| - |x - 255| + 255) >> 1."""
    p.offset(temp, reg, -255)
    p.absolute(reg, reg)
    p.absolute(temp, temp)
    p.subtract_from(temp, reg)
    p.offset(temp, temp, 255)
    p.shift(reg, temp, -1)


def forward_line_4(p, p0, p1, p2, p3):
    p.load(0, p0)
    p.load(1, p3)
    p.move(4, 0)
    p.add(4, 1)
    p.subtract_from(1, 0)
    p.load(2, p1)
    p.load(3, p2)
    p.move(5, 2)
    p.add(5, 3)
    p.subtract_from(3, 2)
    p.move(0, 4)
    p.add(0, 5)
    p.store(0, p0)
    p.subtract_from(5, 4)
    p.store(5, p2)
    p.shift(0, 1, 1)
    p.add(0, 3)
    p.store(0, p1)
    p.shift(0, 3, 1)
    p.subtract_from(0, 1)
    p.store(0, p3)


def inverse_line_4(p, p0, p1, p2, p3):
    p.load(0, p0)
    p.load(2, p2)
    p.move(4, 0)
    p.add(4, 2)
    p.subtract_from(2, 0)
    p.load(1, p1)
    p.load(3, p3)
    p.shift(0, 1, -1)
    p.move(5, 3)
    p.subtract_from(5, 0)
    p.shift(0, 3, -1)
    p.add(0, 1)
    p.move(1, 4)
    p.add(1, 0)
    p.store(1, p0)
    p.subtract_from(0, 4)
    p.store(0, p3)
    p.move(1, 2)
    p.add(1, 5)
    p.store(1, p1)
    p.subtract_from(5, 2)
    p.store(5, p2)


def forward_transform():
    """Fused residual (A - B) + 4x4 H.264 forward integer transform in A[0..15]."""
    p = SFPU()
    for r in range(4):
        p0, p1, p2, p3 = A + 4 * r, A + 4 * r + 1, A + 4 * r + 2, A + 4 * r + 3
        b0, b1, b2, b3 = B + 4 * r, B + 4 * r + 1, B + 4 * r + 2, B + 4 * r + 3
        p.load(0, p0); p.load(4, b0); p.subtract_from(4, 0)
        p.load(1, p3); p.load(5, b3); p.subtract_from(5, 1)
        p.move(0, 4); p.add(0, 5)
        p.subtract_from(5, 4)
        p.load(2, p1); p.load(4, b1); p.subtract_from(4, 2)
        p.load(3, p2); p.load(1, b2); p.subtract_from(1, 3)
        p.move(2, 4); p.add(2, 1)
        p.subtract_from(1, 4)
        p.move(3, 0); p.add(3, 2); p.store(3, p0)
        p.subtract_from(2, 0); p.store(2, p2)
        p.shift(3, 5, 1); p.add(3, 1); p.store(3, p1)
        p.shift(3, 1, 1); p.subtract_from(3, 5); p.store(3, p3)
    for c in range(4):
        forward_line_4(p, A + c, A + c + 4, A + c + 8, A + c + 12)
    return p


def _finish_pixel(p, reg, b_slot, dst_slot, tmp):
    p.offset(reg, reg, 32)
    p.shift(reg, reg, -6)
    p.load(tmp, b_slot)
    p.add(reg, tmp)
    clip_u8(p, reg, tmp)
    p.store(reg, dst_slot)


def inverse_recon():
    """Fused 4x4 H.264 inverse transform + (x+32)>>6 + B pred + clip_u8 in A[0..15]."""
    p = SFPU()
    for r in range(4):
        inverse_line_4(p, A + 4 * r, A + 4 * r + 1, A + 4 * r + 2, A + 4 * r + 3)
    for c in range(4):
        p0, p1, p2, p3 = A + c, A + c + 4, A + c + 8, A + c + 12
        b0, b1, b2, b3 = B + c, B + c + 4, B + c + 8, B + c + 12
        p.load(0, p0)
        p.load(2, p2)
        p.move(4, 0); p.add(4, 2)
        p.subtract_from(2, 0)
        p.load(1, p1)
        p.load(3, p3)
        p.shift(0, 1, -1)
        p.move(5, 3); p.subtract_from(5, 0)
        p.shift(0, 3, -1); p.add(0, 1)
        p.move(1, 4); p.add(1, 0); _finish_pixel(p, 1, b0, p0, 3)
        p.subtract_from(0, 4); _finish_pixel(p, 0, b3, p3, 3)
        p.move(1, 2); p.add(1, 5); _finish_pixel(p, 1, b1, p1, 3)
        p.subtract_from(5, 2); _finish_pixel(p, 5, b2, p2, 3)
    return p
