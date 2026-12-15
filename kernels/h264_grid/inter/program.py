# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Stream-independent Blackhole SFPU code for H.264 sections 8.3 and 8.5."""
from kernels.sfpu_schedule import check_directory

from .sfpu import SFPU, ZERO

A, B, C, R = 0, 32, 64, 96


def program_image():
    # Order agrees with Op in device.h.
    programs = [
        dc_transform(), residual4(), residual8(True), residual8(False),
        filter8(),
        *(angular(n) for n in (4, 8, 16)),
        *(dc_predict(n) for n in (4, 8, 16)),
        dc_predict(8, chroma=True),
        *(plane(n) for n in (8, 16)),
        *(dpcm(n) for n in (4, 8, 16)),
        *(six_tap(n, False) for n in (1, 2, 4, 8, 16)),
        *(six_tap(n, True) for n in (1, 2, 4, 8, 16)),
        *(chroma_bilinear(n) for n in (1, 2, 4, 8)),
        inter_reconstruction(False), inter_reconstruction(True),
    ]
    first_deblock = len(programs)
    programs.extend(deblock(edge, False) for edge in range(4))
    programs.append(deblock(0, True))
    return pack_programs(programs), first_deblock


def pack_programs(programs):
    image = [0] * (2 * len(programs))
    for i, program in enumerate(programs):
        image[2 * i:2 * i + 2] = [len(image), len(program.words)]
        image.extend(program.words)
    check_directory(image, 0, len(programs))
    return image


def product(p, dest, x, y):
    # SFPMUL24 takes unsigned 23-bit fields. Include the high part of the
    # low-field product and the upper nine bits of x for int32 wraparound.
    # y is a nonnegative scale or coordinate, and fits in 23 bits.
    p.shift(3, x, -23, signed=False)
    p.mul24(4, x, y, high=True)
    p.mul24(3, 3, y)
    p.mul24(dest, x, y)
    p.add(4, 3)
    p.shift(4, 4, 23)
    p.add(dest, 4)


def scale_fields(p, weight):
    p.load(1, weight)
    p.shift(2, 1, -8, signed=False)
    p.shift(1, 1, 24)
    p.shift(1, 1, -24, signed=False)
    p.mul24(1, 1, 2)


def scale(p, coefficient, weight, shift, bias):
    p.load(0, coefficient)
    scale_fields(p, weight)
    product(p, 2, 0, 1)
    if bias:
        p.offset(2, 2, bias)
    p.shift(2, 2, -shift)
    p.store(2, coefficient)


def linear(p, dest, terms):
    for i, (src, sign, shift) in enumerate(terms):
        reg = 1 if i else 0
        p.load(reg, src)
        if shift:
            p.shift(reg, reg, -shift)
        if i:
            if sign > 0:
                p.add(0, 1)
            else:
                p.subtract_from(1, 0)
                p.move(0, 1)
        elif sign < 0:
            p.subtract_from(0, ZERO)
    p.store(0, dest)


def butterfly4(p, axis, hadamard=False):
    # Separate the source from all outputs until the four results exist.
    a, b, c, d = axis
    scratch = 24
    if hadamard:
        terms = (
            ((a, 1, 0), (b, 1, 0)),
            ((a, 1, 0), (b, -1, 0)),
            ((c, 1, 0), (d, -1, 0)),
            ((c, 1, 0), (d, 1, 0)),
        )
    else:
        terms = (
            ((a, 1, 0), (c, 1, 0)),
            ((a, 1, 0), (c, -1, 0)),
            ((b, 1, 1), (d, -1, 0)),
            ((b, 1, 0), (d, 1, 1)),
        )
    for i, row in enumerate(terms):
        linear(p, scratch + i, row)
    output = ((0, 3, 1), (1, 2, 1), (1, 2, -1), (0, 3, -1))
    if hadamard:
        output = (output[0], output[3], output[2], output[1])
    for dest, (j, k, sign) in zip(axis, output):
        linear(p, dest, ((scratch + j, 1, 0), (scratch + k, sign, 0)))


def transform4(p, hadamard=False):
    for i in range(4):
        butterfly4(p, range(4 * i, 4 * i + 4), hadamard)
    for i in range(4):
        butterfly4(p, range(i, 16, 4), hadamard)


def residual_round(p, n):
    for i in range(n):
        p.load(0, i)
        p.offset(0, 0, 32)
        p.shift(0, 0, -6)
        p.store(0, i)


def dc_transform():
    p = SFPU()
    transform4(p, hadamard=True)
    for i in range(16):
        scale(p, i, B, 6, 32)
    for a, b in ((16, 17), (18, 19), (16, 18), (17, 19)):
        p.load(0, a)
        p.load(1, b)
        p.move(2, 1)
        p.add(1, 0)
        p.subtract_from(2, 0)
        p.store(1, a)
        p.store(2, b)
    for i in range(16, 20):
        scale(p, i, B + 16, 5, 0)
    return p


def residual4():
    p = SFPU()
    for i in range(16):
        scale(p, i, B + i, 4, 8)
    transform4(p)
    residual_round(p, 16)
    return p


def residual8(rows):
    p = SFPU()
    if rows:
        for i in range(8):
            scale(p, i, B + i, 6, 32)
    e, f = 16, 24
    terms = (
        ((0, 1, 0), (4, 1, 0)),
        ((3, -1, 0), (5, 1, 0), (7, -1, 0), (7, -1, 1)),
        ((0, 1, 0), (4, -1, 0)),
        ((1, 1, 0), (7, 1, 0), (3, -1, 0), (3, -1, 1)),
        ((2, 1, 1), (6, -1, 0)),
        ((1, -1, 0), (7, 1, 0), (5, 1, 0), (5, 1, 1)),
        ((2, 1, 0), (6, 1, 1)),
        ((3, 1, 0), (5, 1, 0), (1, 1, 0), (1, 1, 1)),
    )
    for i, row in enumerate(terms):
        linear(p, e + i, row)
    terms = ((0, 0, 6, 1, 0), (1, 0, 7, 1, 2),
             (2, 0, 4, 1, 0), (3, 0, 5, 1, 2),
             (2, 0, 4, -1, 0), (3, 2, 5, -1, 0),
             (0, 0, 6, -1, 0), (7, 0, 1, -1, 2))
    for i, (a, sa, b, sign, sb) in enumerate(terms):
        linear(p, f + i, ((e + a, 1, sa), (e + b, sign, sb)))
    for i, (a, b) in enumerate(((0, 7), (2, 5), (4, 3), (6, 1))):
        linear(p, i, ((f + a, 1, 0), (f + b, 1, 0)))
        linear(p, 7 - i, ((f + a, 1, 0), (f + b, -1, 0)))
    if not rows:
        residual_round(p, 8)
    return p


def clip(p, reg, temp):
    # (|x| - |x - 255| + 255) >> 1
    p.offset(temp, reg, -255)
    p.absolute(reg, reg)
    p.absolute(temp, temp)
    p.subtract_from(temp, reg)
    p.offset(temp, temp, 255)
    p.shift(reg, temp, -1)


def recon(p, reg, row):
    p.load(1, R + row)
    p.add(reg, 1)
    clip(p, reg, 1)
    p.store(reg, row)


def interpolate(p, row):
    p.load(0, A + row)
    p.load(1, B + row)
    p.load(2, C + row)
    p.shift(1, 1, 1)
    p.add(0, 1)
    p.add(0, 2)
    p.offset(0, 0, 2)
    p.shift(0, 0, -2)


def filter8():
    p = SFPU()
    for block in range(2):
        interpolate(p, block)
        p.store(0, block)
    return p


def angular(n):
    p = SFPU()
    for row in range(n):
        interpolate(p, row)
        recon(p, 0, row)
    return p


def dc_predict(n, chroma=False):
    p = SFPU()
    span = 4 if chroma else n
    for row in range(n):
        if row % span == 0:
            p.immediate(5, span)
            for i in range(row, row + span):
                for base in (A, B):
                    p.load(0, base + i)
                    p.add(5, 0)
            p.shift(5, 5, -span.bit_length())
        p.move(0, 5)
        recon(p, 0, row)
    return p


def gradient(p, start, n, dest):
    p.immediate(dest, 0)
    for k in range(1, n // 2 + 1):
        p.load(0, A + start + k - 1)
        p.load(1, B + start + k - 1)
        p.subtract_from(1, 0)
        p.immediate(0, k)
        product(p, 2, 1, 0)
        p.add(dest, 2)
    p.immediate(1, 5 if n == 16 else 17)
    product(p, 2, dest, 1)
    shift = 6 if n == 16 else 5
    p.offset(2, 2, 1 << (shift - 1))
    p.shift(dest, 2, -shift)


def plane(n):
    p = SFPU()
    gradient(p, 0, n, 5)
    gradient(p, 8, n, 6)
    p.load(0, A + n // 2 - 1)
    p.load(1, A + 8 + n // 2 - 1)
    p.add(0, 1)
    p.shift(7, 0, 4)
    p.offset(7, 7, 16)
    p.move(0, 5)
    p.add(0, 6)
    p.immediate(1, n // 2 - 1)
    product(p, 2, 0, 1)
    p.subtract_from(2, 7)
    p.move(7, 2)
    p.load(1, C)
    product(p, 2, 5, 1)
    p.add(7, 2)
    for row in range(n):
        p.shift(0, 7, -5)
        clip(p, 0, 1)
        recon(p, 0, row)
        p.add(7, 6)
    return p


def dpcm(n):
    p = SFPU()
    p.load(0, 0)
    for i in range(1, n):
        p.load(1, i)
        p.add(0, 1)
        p.store(0, i)
    return p


def band(p, dest, src):
    p.alu(0x7e, src, dest, 0)


def bor(p, dest, src):
    p.alu(0x7f, src, dest, 0)


def invert(p, reg):
    p.alu(0x80, reg, reg, 0)


def six_tap(groups, diagonal):
    p = SFPU()
    for v in range(groups):
        # (outer) - 5 * (shoulders) + 20 * (middle).
        p.load(0, A + v)
        p.load(1, C + v + 16)
        p.add(0, 1)
        p.load(1, A + v + 16)
        p.load(2, C + v)
        p.add(1, 2)
        p.shift(2, 1, 2)
        p.add(1, 2)
        p.subtract_from(1, 0)
        p.load(2, B + v)
        p.load(3, B + v + 16)
        p.add(2, 3)
        p.shift(3, 2, 2)
        p.add(2, 3)
        p.shift(2, 2, 2)
        p.add(1, 2)

        shift = 10 if diagonal else 5
        p.offset(0, 1, 1 << (shift - 1))
        p.shift(0, 0, -shift)
        clip(p, 0, 2)
        if not diagonal:
            p.move(2, 1)
            p.subtract_from(2, 0)
            p.load(3, R + v)
            band(p, 2, 3)
            p.move(0, 1)
            p.add(0, 2)
        p.store(0, v)
    return p


def chroma_bilinear(groups):
    p = SFPU()
    for v in range(groups):
        previous = None
        for base, term in ((A, 2), (B, 4), (C, 2), (R, 4)):
            p.load(0, base + v)
            p.load(1, base + v + 16)
            p.mul24(term, 0, 1)
            p.accumulate_previous(3, previous, 32)
            previous = term
        p.add(3, previous)
        p.shift(3, 3, -6)
        p.store(3, v)
    return p


def inter_reconstruction(weighted):
    p = SFPU()
    for v in range(12):
        for reg, base in ((5, A), (6, B)):
            p.load(reg, base + v)
            p.load(0, base + v + 12)
            p.add(reg, 0)
            p.offset(reg, reg, 1)
            p.shift(reg, reg, -1)
        if weighted:
            p.load(0, R + v)
            product(p, 5, 0, 5)
            p.load(0, R + v + 12)
            product(p, 6, 0, 6)
            p.add(5, 6)
            p.offset(5, 5, 128)
            p.shift(5, 5, -8)
            p.load(0, C + v + 12)
            p.add(5, 0)
            clip(p, 5, 0)
        else:
            p.add(5, 6)
            p.offset(5, 5, 1)
            p.shift(5, 5, -1)
        p.load(0, C + v)
        p.add(5, 0)
        clip(p, 5, 0)
        p.store(5, v)
    return p


def deblock(edge, strong):
    p = SFPU()
    # Tile A is the perpendicular sample line, starting four samples before
    # the macroblock. Tile B holds one set of thresholds per edge.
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
        # 4:2:0 uses half as many samples. Align the first four chroma
        # samples with this edge's p side after the outer edge updated them.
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
    clip(p, 0, 1)
    p.store(0, slots[p0])
    p.load(0, q0)
    p.subtract_from(4, 0)
    clip(p, 4, 1)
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
