# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Int32 SFPU operations for the Main profile loop filters in H.265 8.7."""

from .sfpu import SFPU

A, B, C, R = 0, 32, 64, 96


class FilterMath(SFPU):
    def band(self, dest, source):
        self.alu(0x7e, source, dest, 0)

    def invert(self, reg):
        self.alu(0x80, reg, reg, 0)

    def difference(self, dest, first, second, temp):
        self.load(temp, first)
        self.load(dest, second)
        self.subtract_from(dest, temp)

    def less(self, reg, limit):
        self.subtract_from(limit, reg)
        self.shift(reg, limit, -31)

    def pixel(self, reg, temp):
        self.offset(temp, reg, -255)
        self.absolute(reg, reg)
        self.absolute(temp, temp)
        self.subtract_from(temp, reg)
        self.offset(temp, temp, 255)
        self.shift(reg, temp, -1)

    def symmetric(self, value, limit, temp, low):
        self.move(temp, limit)
        self.add(temp, value)
        self.move(low, limit)
        self.subtract_from(low, value)
        self.absolute(temp, temp)
        self.absolute(low, low)
        self.subtract_from(low, temp)
        self.shift(value, low, -1)

    def weighted_sum(self, out, terms, shift, bias):
        self.immediate(out, bias)
        for address, weight in terms:
            self.load(0, address)
            if weight == 2:
                self.shift(0, 0, 1)
            elif weight == 3:
                self.shift(1, 0, 1)
                self.add(0, 1)
            self.add(out, 0)
        self.shift(out, out, -shift)


def deblock_luma():
    p = FilterMath()
    beta, tc, allow_p, allow_q = range(B, B + 4)
    dp, dq, enable, strong, weak_p, weak_q, delta = range(C, C + 7)

    for k in (0, 3):
        for side, total in ((0, dp), (16, dq)):
            p.load(0, side + 4 + k)
            p.shift(0, 0, 1)
            p.load(1, side + 8 + k)
            p.subtract_from(0, 1)
            p.load(1, side + k)
            p.add(0, 1)
            p.absolute(0, 0)
            p.store(0, total + (8 if k else 0))

    for k, end in ((0, 0), (3, 8)):
        p.load(0, dp + end)
        p.load(1, dq + end)
        p.add(0, 1)
        p.shift(0, 0, 1)
        p.load(1, beta)
        p.shift(1, 1, -2)
        p.less(0, 1)
        p.move(6, 0)

        p.difference(0, 12 + k, k, 1)
        p.absolute(0, 0)
        p.difference(2, 28 + k, 16 + k, 1)
        p.absolute(2, 2)
        p.add(0, 2)
        p.load(1, beta)
        p.shift(1, 1, -3)
        p.less(0, 1)
        p.band(6, 0)

        p.difference(0, k, 16 + k, 1)
        p.absolute(0, 0)
        p.load(1, tc)
        p.shift(2, 1, 2)
        p.add(1, 2)
        p.offset(1, 1, 1)
        p.shift(1, 1, -1)
        p.less(0, 1)
        p.band(6, 0)
        if k:
            p.load(0, strong)
            p.band(6, 0)
        p.store(6, strong)

    p.load(4, beta)
    p.shift(5, 4, -1)
    p.add(5, 4)
    p.shift(5, 5, -3)
    for total, condition in ((dp, weak_p), (dq, weak_q)):
        p.load(0, total)
        p.load(1, total + 8)
        p.add(0, 1)
        p.store(0, total)
        p.move(1, 5)
        p.less(0, 1)
        p.store(0, condition)
    p.load(0, dp)
    p.load(1, dq)
    p.add(0, 1)
    p.less(0, 4)
    p.store(0, enable)
    p.load(1, strong)
    p.band(1, 0)
    p.store(1, strong)

    for k in range(4):
        p.difference(0, 16 + k, k, 1)
        p.shift(1, 0, 3)
        p.add(1, 0)
        p.difference(0, 20 + k, 4 + k, 2)
        p.shift(2, 0, 1)
        p.add(0, 2)
        p.subtract_from(0, 1)
        p.offset(0, 0, 8)
        p.shift(0, 0, -4)
        p.load(4, tc)
        p.shift(1, 4, 2)
        p.add(1, 4)
        p.shift(1, 1, 1)
        p.absolute(2, 0)
        p.less(2, 1)
        p.load(5, enable)
        p.band(5, 2)
        p.load(2, strong)
        p.invert(2)
        p.band(5, 2)
        p.symmetric(0, 4, 1, 2)
        p.store(0, delta)
        p.store(5, delta + 1)
        for i, (a, b, side_mask, shoulder) in enumerate(
            ((k, 16 + k, allow_p, weak_p), (16 + k, k, allow_q, weak_q))
        ):
            dst = R + 12 * i + k
            p.load(6, side_mask)
            p.load(7, strong)
            p.band(7, 6)
            p.load(5, delta + 1)
            p.band(5, 6)
            p.load(4, delta)
            if i:
                p.immediate(0, 0)
                p.subtract_from(4, 0)
            p.move(3, 4)
            p.band(3, 5)
            p.load(0, a)
            p.add(3, 0)
            p.pixel(3, 1)
            p.store(3, dst)

            p.weighted_sum(3, ((a, 1), (a + 8, 1)), 1, 1)
            p.load(2, a + 4)
            p.subtract_from(2, 3)
            p.add(2, 4)
            p.shift(2, 2, -1)
            p.load(4, tc)
            p.shift(4, 4, -1)
            p.symmetric(2, 4, 0, 1)
            p.load(3, shoulder)
            p.band(2, 3)
            p.band(2, 5)
            p.load(3, a + 4)
            p.add(2, 3)
            p.pixel(2, 1)
            p.store(2, dst + 4)
            p.load(2, a + 8)
            p.store(2, dst + 8)

            for j, (shift, terms) in enumerate((
                (3, ((a + 8, 1), (a + 4, 2), (a, 2), (b, 2), (b + 4, 1))),
                (2, ((a + 8, 1), (a + 4, 1), (a, 1), (b, 1))),
                (3, ((a + 12, 2), (a + 8, 3), (a + 4, 1), (a, 1), (b, 1))),
            )):
                p.weighted_sum(3, terms, shift, 1 << (shift - 1))
                p.load(5, a + 4 * j)
                p.subtract_from(5, 3)
                p.load(4, tc)
                p.shift(4, 4, 1)
                p.symmetric(5, 4, 0, 1)
                p.load(3, a + 4 * j)
                p.add(5, 3)
                p.load(3, dst + 4 * j)
                p.move(4, 3)
                p.subtract_from(4, 5)
                p.band(4, 7)
                p.add(3, 4)
                p.store(3, dst + 4 * j)

    for v in range(24):
        p.load(0, R + v)
        p.store(0, A + v)
    return p


def deblock_chroma(vectors):
    p = FilterMath()
    # A holds p0/p1, B q0/q1, C tC, R the sample protection masks.
    for v in range(vectors):
        p.difference(0, B + v, A + v, 1)
        p.shift(0, 0, 2)
        p.difference(1, A + 16 + v, B + 16 + v, 2)
        p.add(0, 1)
        p.offset(0, 0, 4)
        p.shift(0, 0, -3)
        p.load(4, C + v)
        p.symmetric(0, 4, 1, 2)
        p.load(1, R + v)
        p.band(1, 0)
        p.load(2, A + v)
        p.add(1, 2)
        p.pixel(1, 2)
        p.store(1, A + v)
        p.load(1, R + 16 + v)
        p.band(0, 1)
        p.load(1, B + v)
        p.subtract_from(0, 1)
        p.pixel(0, 1)
        p.store(0, A + 16 + v)
    return p


def sao(vectors, edge):
    p = FilterMath()
    for v in range(vectors):
        p.load(6, A + v)
        if edge:
            p.immediate(4, 0)
            for source in (B, C):
                p.load(1, source + v)
                p.move(0, 1)
                p.subtract_from(0, 6)
                p.shift(2, 0, -31)
                p.immediate(1, 0)
                p.subtract_from(0, 1)
                p.shift(0, 0, -31)
                p.subtract_from(0, 2)
                p.add(4, 0)
            values, offsets = (-2, -1, 1, 2), R
        else:
            p.shift(4, 6, -3)
            p.load(0, B)
            p.subtract_from(0, 4)
            p.immediate(4, 31)
            p.band(4, 0)
            values, offsets = range(4), B + 1
        for j, value in enumerate(values):
            p.offset(0, 4, -value)
            p.absolute(0, 0)
            p.offset(0, 0, -1)
            p.shift(0, 0, -31)
            p.load(1, offsets + j)
            p.band(1, 0)
            p.add(6, 1)
        p.pixel(6, 0)
        p.store(6, A + v)
    return p
