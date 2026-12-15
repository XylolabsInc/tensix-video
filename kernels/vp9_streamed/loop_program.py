# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Blackhole int32 programs for one VP9 boundary, one perpendicular line per lane."""
from .sfpu import OUTPUT, ZERO, SFPU


def edge_program(width):
    p = SFPU()
    limit, blimit, threshold = 16, 17, 18
    allowed, hev, flat8, flat16, delta_q, delta_p = range(20, 26)
    radius = width // 2 - 1

    def bit_and(dest, source):
        p.alu(0x7e, source, dest, 0)

    def bit_or(dest, source):
        p.alu(0x7f, source, dest, 0)

    def invert(reg):
        p.alu(0x80, reg, reg, 0)

    def difference(left, right):
        p.load(0, right)
        p.load(1, left)
        p.subtract_from(0, 1)

    def accumulate_limit(left, right, threshold_reg):
        difference(left, right)
        p.absolute(0, 0)
        p.subtract_from(0, threshold_reg)
        bit_or(6, 0)

    def clip(reg, lo, hi):
        p.offset(2, reg, -lo)
        p.offset(3, reg, -hi)
        p.absolute(2, 2)
        p.absolute(3, 3)
        p.subtract_from(3, 2)
        p.offset(3, 3, lo + hi)
        p.shift(reg, 3, -1)

    # The sign of an OR of signed margins records whether any margin is negative.
    pairs = [(7-k, 6-k) for k in range(3)] + [(8+k, 9+k) for k in range(3)]
    p.load(7, limit)
    p.immediate(6, 0)
    for a, b in pairs:
        accumulate_limit(a, b, 7)
    difference(7, 8)
    p.absolute(4, 0)
    p.shift(4, 4, 1)
    difference(6, 9)
    p.absolute(0, 0)
    p.shift(0, 0, -1)
    p.add(0, 4)
    p.load(7, blimit)
    p.subtract_from(0, 7)
    bit_or(6, 0)
    p.shift(6, 6, -31)
    invert(6)
    p.store(6, allowed)

    p.load(7, threshold)
    p.immediate(6, 0)
    for a, b in ((7, 6), (8, 9)):
        accumulate_limit(a, b, 7)
    p.shift(6, 6, -31)
    p.store(6, hev)

    previous = allowed
    for taps, first, last, mask in ((8, 1, 3, flat8), (16, 4, 7, flat16)):
        if width < taps:
            break
        p.immediate(7, 1)
        p.immediate(6, 0)
        for k in range(first, last + 1):
            accumulate_limit(7, 7-k, 7)
            accumulate_limit(8, 8+k, 7)
        p.shift(6, 6, -31)
        invert(6)
        p.load(5, previous)
        bit_and(6, 5)
        p.store(6, mask)
        previous = mask

    # A lane rejected by the filter mask receives zero adjustment.
    difference(6, 9)
    clip(0, -128, 127)
    p.load(7, hev)
    bit_and(0, 7)
    p.move(5, 0)
    difference(8, 7)
    p.add(5, 0)
    p.shift(0, 0, 1)
    p.add(0, 5)
    clip(0, -128, 127)
    p.load(5, allowed)
    for bias, slot in ((4, delta_q), (3, delta_p)):
        p.offset(1, 0, bias)
        clip(1, -128, 127)
        p.shift(1, 1, -3)
        bit_and(1, 5)
        p.store(1, slot)
    for pos in range(8-max(radius, 2), 8+max(radius, 2)):
        p.load(0, pos)
        if 6 <= pos <= 9:
            p.load(4, delta_p if pos == 7 else delta_q)
            if pos in (6, 9):
                p.offset(4, 4, 1)
                p.shift(4, 4, -1)
                p.load(7, hev)
                invert(7)
                bit_and(4, 7)
            if pos >= 8:
                p.subtract_from(4, ZERO)
            p.add(0, 4)
            clip(0, 0, 255)
        p.store(0, OUTPUT + pos)

    for taps, mask in ((8, flat8), (16, flat16)):
        if width < taps:
            break
        # Sliding odd-length sum plus a second copy of the center sample.
        # Clamp each source index to the two outermost taps of this filter.
        r = taps // 2 - 1
        lo, hi = 7-r, 8+r
        bound = lambda i: min(hi, max(lo, i))
        p.immediate(4, taps // 2)
        for k in range(8-2*r, 9):
            p.load(0, bound(k))
            p.add(4, 0)
        p.load(7, mask)
        for i in range(8-r, 8+r):
            p.load(0, i)
            p.add(0, 4)
            p.shift(0, 0, -(taps.bit_length()-1))
            p.load(1, OUTPUT+i)
            p.move(2, 1)
            p.subtract_from(2, 0)
            bit_and(2, 7)
            p.add(2, 1)
            p.store(2, OUTPUT+i)
            if i+1 < 8+r:
                p.load(0, bound(i-r))
                p.subtract_from(0, 4)
                p.load(4, bound(i+r+1))
                p.add(4, 0)
    return p.words



def changed_neighbors(width):
    """One bit per changed sample to the left of, or above, an SB boundary."""
    p = SFPU()
    p.immediate(4, 0)
    for distance in range(max(2, width//2-1), 0, -1):
        p.load(0, 8-distance)
        p.load(1, OUTPUT+8-distance)
        p.subtract_from(0, 1)
        p.absolute(0, 0)
        p.subtract_from(0, ZERO)
        p.shift(0, 0, -31, signed=False)
        p.shift(4, 4, 1)
        p.alu(0x7f, 0, 4, 0)
    p.store(4, OUTPUT+16)
    return p.words
