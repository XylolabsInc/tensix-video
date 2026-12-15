# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Fixed 1-D inverse transforms, VP9 sections 8.7.1.2 through 8.7.1.10."""

from tensix_video.lane_math import dc_program, directional_program, vp9_filter
from tensix_video.sfpu import clipped, image, rounded, source

COS = (16384, 16364, 16305, 16207, 16069, 15893, 15679, 15426,
       15137, 14811, 14449, 14053, 13623, 13160, 12665, 12140,
       11585, 11003, 10394, 9760, 9102, 8423, 7723, 7005,
       6270, 5520, 4756, 3981, 3196, 2404, 1606, 804, 0)


def cosine(i):
    i %= 128
    if i > 64:
        i = 128 - i
    return COS[i] if i <= 32 else -COS[64 - i]


def reverse(i, bits):
    return int(f"{i:0{bits}b}"[::-1], 2)


class Butterfly:
    def __init__(self, values):
        self.t = list(values)

    def rotation(self, a, b, angle, flip=False, extended=False):
        x, y = self.t[a], self.t[b]
        c, s = cosine(angle), cosine(angle - 32)
        u, v = x * c - y * s, x * s + y * c
        if not extended:
            u, v = rounded(u, 14), rounded(v, 14)
        self.t[a], self.t[b] = (v, u) if flip else (u, v)

    def hadamard(self, a, b, flip=False, normalize=False):
        if flip:
            a, b = b, a
        x, y = self.t[a], self.t[b]
        self.t[a] = rounded(x + y, 14) if normalize else x + y
        self.t[b] = rounded(x - y, 14) if normalize else x - y

    def dct(self, bits):
        n, half, quarter = 1 << bits, 1 << (bits - 1), 1 << (bits - 2)
        eighth = n // 8
        if bits == 2:
            self.rotation(0, 1, 16, True)
        else:
            self.dct(bits - 1)
        for i in range(quarter):
            self.rotation(half + i, n - 1 - i, 32 - reverse(half + i, 5))
        for i in range(eighth):
            for j in range(2):
                a = half + 4 * i + 2 * j
                self.hadamard(a, a + 1, j)
        if bits == 5:
            for i in range(2):
                for j in range(2):
                    self.rotation(30 - 8*j - 4*i, 17 + 8*j + 4*i, 28 - 16*i + 56*j, True)
            for i in range(2):
                for j in range(4):
                    self.hadamard(16 + 4*j + i, 19 + 4*j - i, j & 1)
        if bits >= 4:
            for i in range(bits - 3):
                for j in range(2):
                    self.rotation(n-bits+2-i-quarter*j, half+bits-3+i+quarter*j, 24+48*j, True)
            for i in range(2 * bits - 6):
                for j in range(2):
                    self.hadamard(half+quarter*j+i, half+quarter-1+quarter*j-i, j)
        for i in range(eighth):
            self.rotation(n-eighth-1-i, half+eighth+i, 16, True)
        for i in range(half):
            self.hadamard(i, n-1-i)

    def adst(self, bits):
        big = bits == 4
        n = 1 << bits
        for i in range(n // 2):
            self.rotation(2*i, 2*i+1, 31-4*i if big else 30-8*i, True, True)
        for i in range(n // 2):
            self.hadamard(i, n//2+i, normalize=True)
        if big:
            for i in range(4):
                self.rotation(8+2*i, 9+2*i, 28-16*i, True, True)
            for i in range(4):
                self.hadamard(8+i, 12+i, normalize=True)
                self.hadamard(i, 4+i)
        for base in range(0, n, 8):
            for i in range(2):
                self.rotation(base+4+3*i, base+5+i, 24-16*i, True, True)
            for i in range(2):
                self.hadamard(base+4+i, base+6+i, normalize=True)
                self.hadamard(base+i, base+2+i)
            for j in range(2):
                a = base + 2 + 4*j
                angle = 48 + 64*((base//8) ^ j) if big else 16
                self.rotation(a, a+1, angle, not big)
        negated = {1, 3, 13, 15} if big else {1, 3, 5, 7}
        perm = [self.t[reverse(i ^ (i >> 1), bits)] for i in range(n)]
        return [-v if i in negated else v for i, v in enumerate(perm)]


def dct(bits):
    op = Butterfly([source(reverse(i, bits)) for i in range(1 << bits)])
    op.dct(bits)
    return op.t


def adst(bits):
    n = 1 << bits
    if n == 4:
        a, b, c, d = map(source, range(4))
        u, v, w = 5283*a + 15212*c + 9929*d, 9929*a - 5283*c - 15212*d, 13377*b
        return [rounded(i, 14) for i in (u+w, v+w, 13377*(a-c+d), u+v-w)]
    op = Butterfly([source(n-1-i if i % 2 == 0 else i-1) for i in range(n)])
    return op.adst(bits)


def walsh(shift):
    u, v, w, z = [source(i) >> shift for i in range(4)]
    s, t = u + v, w - z
    m = (s - t) >> 1
    h, k = m - z, m - v
    return [s-h, h, k, t+k]


def operations():
    programs = [dct(k) for k in range(2, 6)] + [adst(k) for k in range(2, 5)]
    programs += [walsh(2), walsh(0)]
    a, b, c = map(source, range(3))
    prod = a*b
    programs += [[prod], [(prod + ((prod >> 31) & 1)) >> 1]]
    programs += [dc_program(1 << bits) for bits in range(2, 6)]
    programs += [directional_program(), [clipped(a+b-c,0,255)]]
    programs += [[clipped(a+rounded(b,k),0,255)] for k in (0,4,5,6)]
    dot = sum(source(i)*source(8+i) for i in range(8))
    programs += [[clipped(rounded(dot,7),0,255)], [rounded(a+b,1)], vp9_filter(),
                 [rounded(11585*rounded(11585*a,14),14)]]
    return programs


def instruction_image(wormhole=False):
    return image(operations(), wormhole)
