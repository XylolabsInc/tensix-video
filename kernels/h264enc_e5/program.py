# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Stream-independent Tensix SFPU programs for the H.264 encoder."""
from kernels.sfpu_schedule import check_directory

from .sfpu import SFPU

A, B, C, R = 0, 32, 64, 96


def program_image():
    """Return packed SFPU instruction image verified against multiply hazards.

    Directory order agrees with Operation in tile_layout.hpp:
      0: sad8 (256 samples, luma)
      1: sad4 (128 samples, chroma)
      2: forward_transform (24 x 4x4 residual + forward integer butterfly)
      3..11: quantize_ac(shift) for shift = 15..23 (positions 1..15)
      12: scale_ac (positions 1..15)
      13: inverse_recon (24 x 4x4 inverse butterfly + round + add pred + clip)
      14: sse12 (384 samples, Y+U+V squared error)
      15..23: quantize_all(shift) for shift = 15..23 (positions 0..15)
      24: scale_all (positions 0..15)
      25..28: deblock(edge=0..3, strong=False)
      29: deblock(edge=0, strong=True)
    """
    programs = [
        sad(8),
        sad(4),
        forward_transform(),
        *(quantize(shift, 1) for shift in range(15, 24)),
        scale_coeffs(1),
        inverse_recon(),
        sse(12),
        *(quantize(shift, 0) for shift in range(15, 24)),
        scale_coeffs(0),
        *(deblock(edge, False) for edge in range(4)),
        deblock(0, True),
    ]
    return pack_programs(programs)


def pack_programs(programs):
    image = [0] * (2 * len(programs))
    for i, prog in enumerate(programs):
        image[2 * i:2 * i + 2] = [len(image), len(prog.words)]
        image.extend(prog.words)
    check_directory(image, 0, len(programs))
    return image


def product(p, dest, x, y):
    """Exact signed 32-bit x * unsigned 23-bit y using SFPMUL24."""
    p.shift(3, x, -23, signed=False)
    p.mul24(4, x, y, high=True)
    p.mul24(3, 3, y)
    p.mul24(dest, x, y)
    p.add(4, 3)
    p.shift(4, 4, 23)
    p.add(dest, 4)


def clip_u8(p, reg, temp):
    """Clamp signed int32 reg to [0, 255]: (|x| - |x - 255| + 255) >> 1."""
    p.offset(temp, reg, -255)
    p.absolute(reg, reg)
    p.absolute(temp, temp)
    p.subtract_from(temp, reg)
    p.offset(temp, temp, 255)
    p.shift(reg, temp, -1)


def band(p, dest, src):
    p.alu(0x7e, src, dest, 0)


def bor(p, dest, src):
    p.alu(0x7f, src, dest, 0)


def invert(p, reg):
    p.alu(0x80, reg, reg, 0)


def sad(groups):
    p = SFPU()
    p.immediate(5, 0)
    for i in range(groups):
        p.load(0, A + i)
        p.load(1, B + i)
        p.subtract_from(1, 0)
        p.absolute(1, 1)
        p.add(5, 1)
    p.store(5, 0)
    return p


def sse(groups):
    """Sum of squared differences over `groups` 32-lane vectors (|d| <= 255 -> d^2 <= 65025)."""
    p = SFPU()
    previous = None
    for i in range(groups):
        term = 2 if (i & 1) == 0 else 3
        p.load(0, A + i)
        p.load(1, B + i)
        p.subtract_from(1, 0)
        p.absolute(1, 1)
        p.mul24(term, 1, 1, high=False)
        p.accumulate_previous(5, previous, 0)
        previous = term
    p.add(5, previous)
    p.store(5, 0)
    return p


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


def forward_transform():
    p = SFPU()
    for i in range(16):
        p.load(0, A + i)
        p.load(1, B + i)
        p.subtract_from(1, 0)
        p.store(1, A + i)
    for r in range(4):
        forward_line_4(p, A + 4 * r, A + 4 * r + 1, A + 4 * r + 2, A + 4 * r + 3)
    for c in range(4):
        forward_line_4(p, A + c, A + c + 4, A + c + 8, A + c + 12)
    return p


def quantize(shift, start):
    """Nonnegative |coeff| * scaled_mult + bias >> shift for positions start..15."""
    p = SFPU()
    p.load(4, C)
    for i in range(start, 16):
        p.load(0, A + i)
        p.load(1, B + i)
        p.mul24(2, 0, 1, high=True)
        p.mul24(3, 0, 1, high=False)
        p.shift(2, 2, 23)
        p.add(3, 2)
        p.add(3, 4)
        p.shift(3, 3, -shift, signed=False)
        p.store(3, A + i)
    return p


def scale_coeffs(start):
    """Signed level * positive dequant factor for positions start..15."""
    p = SFPU()
    for i in range(start, 16):
        p.load(0, A + i)
        p.load(1, B + i)
        product(p, 2, 0, 1)
        p.store(2, A + i)
    return p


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


def inverse_recon():
    p = SFPU()
    for r in range(4):
        inverse_line_4(p, A + 4 * r, A + 4 * r + 1, A + 4 * r + 2, A + 4 * r + 3)
    for c in range(4):
        inverse_line_4(p, A + c, A + c + 4, A + c + 8, A + c + 12)
    for i in range(16):
        p.load(0, A + i)
        p.offset(0, 0, 32)
        p.shift(0, 0, -6)
        p.load(1, B + i)
        p.add(0, 1)
        clip_u8(p, 0, 1)
        p.store(0, A + i)
    return p


def deblock(edge, strong):
    """ITU-T H.264 clause 8.7 deblocking edge filter over 16 luma + 8 U + 8 V lanes."""
    p = SFPU()
    start = 4 * edge
    p0, p1, p2, p3 = range(start + 3, start - 1, -1)
    q0, q1, q2, q3 = range(start + 4, start + 8)
    alpha, beta, tc0 = range(B + 3 * edge, B + 3 * edge + 3)
    luma = B + 12
    ap, aq, out = 20, 21, 24
    samples = [p0, p1, p2, q0, q1, q2]
    slots = {sample: out + i for i, sample in enumerate(samples)}

    def difference(left, right):
        p.load(0, right)
        p.load(1, left)
        p.subtract_from(0, 1)

    def margin(left, right, limit):
        difference(left, right)
        p.absolute(0, 0)
        p.offset(1, 0, 1)
        p.load(0, limit)
        p.subtract_from(1, 0)

    def filter_mask(reg):
        p.shift(reg, reg, -31)
        invert(p, reg)

    def symmetric_clip(reg, limit):
        p.move(2, limit)
        p.subtract_from(2, reg)
        p.move(3, limit)
        p.add(3, reg)
        p.absolute(2, 2)
        p.absolute(3, 3)
        p.subtract_from(2, 3)
        p.shift(reg, 2, -1)

    def choose(reg, original, mask):
        p.move(7, original)
        p.subtract_from(7, reg)
        band(p, 7, mask)
        p.move(reg, original)
        p.add(reg, 7)

    def sum_shift(reg, bias, shift, terms):
        p.immediate(reg, bias)
        for slot, mult in terms:
            p.load(0, slot)
            if mult == 2:
                p.shift(0, 0, 1)
            if mult == 3:
                p.shift(1, 0, 1)
                p.add(0, 1)
            p.add(reg, 0)
        p.shift(reg, reg, -shift)

    if edge == 2:
        p.load(4, luma)
        invert(p, 4)
        for i in range(4):
            p.load(0, 4 + i)
            p.load(1, 8 + i)
            choose(0, 1, 4)
            p.store(0, 8 + i)

    margin(p0, q0, alpha)
    p.move(6, 1)
    for a, b in ((p1, p0), (q1, q0)):
        margin(a, b, beta)
        bor(p, 6, 1)
    filter_mask(6)

    if strong:
        difference(p0, q0)
        p.absolute(0, 0)
        p.load(1, alpha)
        p.shift(1, 1, -2)
        p.offset(1, 1, 1)
        p.subtract_from(0, 1)
        p.move(5, 0)

    for a, b, dst in ((p2, p0, ap), (q2, q0, aq)):
        margin(a, b, beta)
        if strong:
            bor(p, 1, 5)
        filter_mask(1)
        p.load(4, luma)
        band(p, 1, 4)
        band(p, 1, 6)
        p.store(1, dst)

    if strong:
        for s0, s1, s2, s3, b0, b1, mask in (
            (p0, p1, p2, p3, q0, q1, ap), (q0, q1, q2, q3, p0, p1, aq)
        ):
            p.load(4, mask)
            sum_shift(5, 2, 2, ((s1, 2), (s0, 1), (b1, 1)))
            p.load(1, s0)
            choose(5, 1, 6)
            sum_shift(2, 4, 3, ((s2, 1), (s1, 2), (s0, 2), (b0, 2), (b1, 1)))
            choose(2, 5, 4)
            p.store(2, slots[s0])
            sum_shift(2, 2, 2, ((s2, 1), (s1, 1), (s0, 1), (b0, 1)))
            p.load(1, s1)
            choose(2, 1, 4)
            p.store(2, slots[s1])
            sum_shift(2, 4, 3, ((s3, 2), (s2, 3), (s1, 1), (s0, 1), (b0, 1)))
            p.load(1, s2)
            choose(2, 1, 4)
            p.store(2, slots[s2])
        for sample in samples:
            p.load(0, slots[sample])
            p.store(0, sample)
        return p

    p.immediate(7, 1)
    p.load(4, luma)
    invert(p, 4)
    band(p, 4, 7)
    p.load(5, tc0)
    p.add(5, 4)
    for mask in (ap, aq):
        p.load(4, mask)
        band(p, 4, 7)
        p.add(5, 4)

    difference(q0, p0)
    p.shift(4, 0, 2)
    difference(p1, q1)
    p.add(4, 0)
    p.offset(4, 4, 4)
    p.shift(4, 4, -3)
    symmetric_clip(4, 5)
    band(p, 4, 6)
    p.load(0, p0)
    p.add(0, 4)
    clip_u8(p, 0, 1)
    p.store(0, slots[p0])
    p.load(0, q0)
    p.subtract_from(4, 0)
    clip_u8(p, 4, 1)
    p.store(4, slots[q0])

    sum_shift(5, 1, 1, ((p0, 1), (q0, 1)))
    p.load(6, tc0)
    for s1, s2, mask in ((p1, p2, ap), (q1, q2, aq)):
        p.load(1, s1)
        p.shift(4, 1, 1)
        p.load(0, s2)
        p.add(0, 5)
        p.subtract_from(4, 0)
        p.shift(4, 4, -1)
        symmetric_clip(4, 6)
        p.load(0, mask)
        band(p, 4, 0)
        p.add(4, 1)
        p.store(4, slots[s1])
    for sample in (p0, p1, q0, q1):
        p.load(0, slots[sample])
        p.store(0, sample)
    return p
