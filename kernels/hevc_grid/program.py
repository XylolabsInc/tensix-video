# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Blackhole SFPU microprograms for H.265 §§8.4.4 and 8.6."""

from functools import cache

from kernels.sfpu_schedule import MULTIPLY, SFPNOP, check_directory

from .sfpu import SFPU, ZERO
from .loop_program import deblock_luma, deblock_chroma, sao

A, B, C, R = 0, 32, 64, 96
SIZES = (4, 8, 16, 32)
BUCKETS = (1, 2, 4, 8, 16, 32)

# DCT column magnitudes at angles k*pi/64. The other quadrants follow
# from the signs and symmetry of H.265 equations 8-319 and 8-321.
DCT = (64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67,
       64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0)
DST = ((29, 55, 74, 84), (74, 74, 0, -74),
       (84, -29, -74, 55), (55, -84, 74, -29))


def dct(size, frequency, sample):
    angle = ((2 * sample + 1) * frequency * (32 // size)) % 128
    angle = min(angle, 128 - angle)
    return DCT[angle] if angle <= 32 else -DCT[64 - angle]


def immediate32(p, dest, value):
    if -32768 <= value <= 32767:
        p.immediate(dest, value)
    else:
        p.emit(0x71, (dest << 20) | (8 << 16) | ((value >> 16) & 0xffff))
        p.emit(0x71, (dest << 20) | (10 << 16) | (value & 0xffff))


def clip(p, value, temp, bound, lo, hi):
    # Clip3(lo, hi, x) = lo + (abs(x-lo) - abs(x-hi) + hi-lo) / 2.
    immediate32(p, bound, hi)
    p.move(temp, value)
    p.subtract_from(temp, bound)
    p.absolute(temp, temp)
    immediate32(p, bound, lo)
    p.subtract_from(value, bound)
    p.absolute(value, value)
    p.subtract_from(temp, value)
    immediate32(p, value, hi - lo)
    p.add(temp, value)
    p.shift(value, temp, -1)
    p.add(value, bound)


def clip_pixel(p, reg, temp):
    p.offset(temp, reg, -255)
    p.absolute(reg, reg)
    p.absolute(temp, temp)
    p.subtract_from(temp, reg)
    p.offset(temp, temp, 255)
    p.shift(reg, temp, -1)


def shift_register(p, dest, shift):
    p.alu(0x7a, shift, dest, 2)


def round_shift(p, reg, shift):
    bias = 1 << (shift - 1)
    if bias <= 2047:
        p.offset(reg, reg, bias)
    else:
        p.immediate(3, bias)
        p.add(reg, 3)
    p.shift(reg, reg, -shift)


def dequant(vectors, skip=False):
    p = SFPU()
    for v in range(vectors):
        p.load(0, A + v)
        p.load(1, B + v)
        p.shift(2, 1, -8, signed=False)
        p.shift(1, 1, 24)
        p.shift(1, 1, -24, signed=False)
        p.mul24(1, 1, 2)
        # Combine the two pieces of the low-field product with the
        # contribution of the upper nine bits of the signed level.
        p.shift(3, 0, -23, signed=False)
        p.mul24(4, 0, 1, high=True)
        p.mul24(3, 3, 1)
        p.mul24(2, 0, 1)
        p.add(4, 3)
        p.shift(4, 4, 23)
        p.add(2, 4)
        p.load(0, R + v)
        p.add(2, 0)
        # The bounds still saturate after the largest right shift. They
        # also keep the largest possible left shift in range for int32.
        clip(p, 2, 3, 4, -(1 << 25), 1 << 25)
        p.load(0, C + v)
        shift_register(p, 2, 0)
        clip(p, 2, 3, 4, -32768, 32767)
        if skip:
            # Main uses transform skip only at 4x4. The two normative
            # shifts and the rounding bias reduce to this right shift.
            round_shift(p, 2, 5)
        p.store(2, A + v)
    return p


def dot(p, indices, weights):
    p.immediate(0, 0)
    for address, weight in zip(indices, weights):
        if not weight:
            continue
        p.load(1, address)
        if abs(weight) == 64:
            p.shift(1, 1, 6)
        else:
            p.immediate(2, abs(weight))
            p.mul24(1, 1, 2)
            # Products fit signed 23 bits. Recover their sign from bit 22.
            p.shift(1, 1, 9)
            p.shift(1, 1, -9)
        if weight > 0:
            p.add(0, 1)
        else:
            p.subtract_from(1, 0)
            p.move(0, 1)


def butterfly(p, source, target, scratch):
    """Use the even-column symmetry before either rounding stage."""
    n = len(source)
    if n == 1:
        p.load(0, source[0])
        p.shift(0, 0, 6)
        p.store(0, target[0])
        return
    half = n // 2
    even = range(scratch, scratch + half)
    butterfly(p, source[::2], even, scratch + half)
    for x in range(half):
        dot(p, source[1::2], (dct(n, k, x) for k in range(1, n, 2)))
        p.load(1, even[x])
        p.move(2, 0)
        p.add(0, 1)
        p.subtract_from(2, 1)
        p.store(0, target[x])
        p.store(2, target[n - 1 - x])


def transform4(dst):
    p = dequant(16)
    for vertical in (True, False):
        src, out = (A, B) if vertical else (B, A)
        for fixed in range(4):
            indices = [4 * i + fixed if vertical else 4 * fixed + i for i in range(4)]
            addresses = [src + i for i in indices]
            if dst:
                for i, address in enumerate(indices):
                    dot(p, addresses, (DST[j][i] for j in range(4)))
                    p.store(0, out + address)
            else:
                butterfly(p, addresses, [out + i for i in indices], C)
        for i in range(16):
            p.load(0, out + i)
            round_shift(p, 0, 7 if vertical else 12)
            if vertical:
                clip(p, 0, 1, 2, -32768, 32767)
            p.store(0, out + i)
    return p


def transform(n, vertical):
    p = SFPU()
    butterfly(p, range(A, A + n), range(B, B + n), C)
    for i in range(n):
        p.load(0, B + i)
        round_shift(p, 0, 7 if vertical else 12)
        if vertical:
            clip(p, 0, 1, 2, -32768, 32767)
        p.store(0, A + i)
    return p


def reconstruct(p, v, reg=0, temp=1):
    p.load(temp, R + v)
    p.add(reg, temp)
    clip_pixel(p, reg, temp)
    p.store(reg, A + v)


def interpolate(vectors, log2_span, recon):
    p = SFPU()
    p.immediate(7, 1 << log2_span)
    for v in range(vectors):
        p.load(0, A + v)
        p.load(1, B + v)
        p.load(2, C + v)
        p.move(3, 2)
        p.subtract_from(3, 7)
        p.mul24(0, 0, 3)
        p.mul24(1, 1, 2)
        p.add(0, 1)
        round_shift(p, 0, log2_span)
        if recon:
            reconstruct(p, v)
        else:
            p.store(0, A + v)
    return p


def weighted_edge(vectors, recon):
    p = SFPU()
    for v in range(vectors):
        p.load(0, A + v)
        p.shift(0, 0, 1)
        p.load(1, B + v)
        p.load(2, C + v)
        p.add(0, 1)
        p.add(0, 2)
        round_shift(p, 0, 2)
        if recon:
            reconstruct(p, v)
        else:
            p.store(0, A + v)
    return p


def axis(vectors):
    p = SFPU()
    for v in range(vectors):
        p.load(0, A + v)
        p.load(1, B + v)
        p.load(2, C + v)
        p.subtract_from(2, 1)
        p.shift(2, 2, -1)
        p.add(0, 2)
        clip_pixel(p, 0, 1)
        reconstruct(p, v)
    return p


def pcm(vectors):
    p = SFPU()
    for v in range(vectors):
        p.load(0, A + v)
        p.load(1, B + v)
        shift_register(p, 0, 1)
        p.store(0, A + v)
    return p


def dc_average(n):
    p = SFPU()
    p.immediate(0, n)
    for v in range(n):
        p.load(1, A + v)
        p.load(2, B + v)
        p.add(0, 1)
        p.add(0, 2)
    p.shift(0, 0, -n.bit_length())
    p.store(0, A)
    return p


def strong_smoothing_test():
    p = SFPU()
    p.load(0, A)
    for edge in (B, C):
        p.load(1, edge)
        p.load(2, edge + 1)
        p.shift(2, 2, 1)
        p.subtract_from(2, 1)
        p.add(2, 0)
        p.absolute(2, 2)
        p.offset(2, 2, -8)
        p.shift(2, 2, -31)
        p.move(3, 2) if edge == B else p.add(3, 2)
    p.offset(3, 3, 1)
    p.shift(3, 3, -31)
    p.store(3, A)
    return p


def planar(n):
    p = SFPU()
    p.load(4, A)       # top[x]
    p.load(5, C)       # top-right
    p.load(6, C + 1)   # bottom-left
    p.load(7, C + 2)   # x + 1
    p.mul24(5, 5, 7)
    p.immediate(0, n)
    p.subtract_from(7, 0)
    for y in range(n):
        p.load(0, B + y)
        p.mul24(0, 0, 7)
        p.add(0, 5)
        p.immediate(1, n - y - 1)
        p.mul24(2, 4, 1)
        p.add(0, 2)
        p.immediate(1, y + 1)
        p.mul24(2, 6, 1)
        p.add(0, 2)
        p.offset(0, 0, n)
        p.shift(0, 0, -n.bit_length())
        reconstruct(p, y)
    return p


def fir(vectors, second, taps=8):
    p = SFPU()
    for v in range(vectors):
        p.immediate(0, 0)
        for t in range(taps):
            p.load(1, (A if t < 4 else B) + (t % 4) * vectors + v)
            p.load(2, C + t)
            p.mul24(1, 1, 2)
            # All eight-tap products fit in a signed 23-bit field.
            p.shift(1, 1, 9)
            p.shift(1, 1, -9)
            p.add(0, 1)
        if second:
            p.shift(0, 0, -6)
        p.store(0, A + v)
    return p


def signed_weight(p, value, weight):
    # The two byte portions' products fit in signed 23 bits, including
    # the negative interpolation overshoot and denominators up to seven.
    p.shift(5, value, -8)
    p.shift(value, value, 24)
    p.shift(value, value, -24, signed=False)
    for part in (value, 5):
        p.mul24(part, part, weight)
        p.shift(part, part, 9)
        p.shift(part, part, -9)
    p.shift(5, 5, 8)
    p.add(value, 5)


def combine(vectors, weighted):
    p = SFPU()
    p.load(6, C)
    p.load(7, C + 1)
    for v in range(vectors):
        p.load(0, A + v)
        p.load(1, B + v)
        shift_register(p, 0, 6)
        shift_register(p, 1, 7)
        if weighted:
            p.load(2, C + 5)
            signed_weight(p, 0, 2)
            p.load(2, C + 6)
            signed_weight(p, 1, 2)
        p.add(0, 1)
        p.load(2, C + 2)
        p.add(0, 2)
        p.load(2, C + 3)
        shift_register(p, 0, 2)
        if weighted:
            p.load(2, C + 4)
            p.add(0, 2)
        clip_pixel(p, 0, 1)
        p.store(0, A + v)
    return p


def add_residual(vectors):
    p = SFPU()
    for v in range(vectors):
        p.load(0, A + v)
        p.load(1, B + v)
        p.add(0, 1)
        clip_pixel(p, 0, 1)
        p.store(0, A + v)
    return p


@cache
def program_image():
    # Order matches the reader's Op enum.
    programs = [
        *(dequant(n) for n in BUCKETS),
        *(dequant(n, skip=True) for n in BUCKETS),
        *(interpolate(n, 5, True) for n in BUCKETS),
        *(axis(n) for n in BUCKETS),
        *(weighted_edge(n, True) for n in BUCKETS),
        *(weighted_edge(n, False) for n in BUCKETS),
        *(interpolate(n, 6, False) for n in BUCKETS),
        *(pcm(n) for n in BUCKETS),
        *(dc_average(n) for n in SIZES),
        strong_smoothing_test(),
        transform4(False), transform4(True),
        *(transform(n, vertical) for n in SIZES[1:] for vertical in (True, False)),
        *(planar(n) for n in SIZES),
        *(fir(n, second) for second in (False, True) for n in BUCKETS[:4]),
        *(combine(n, weighted) for weighted in (False, True) for n in BUCKETS),
        *(add_residual(n) for n in BUCKETS),
        deblock_luma(),
        *(deblock_chroma(n) for n in BUCKETS[:5]),
        *(sao(n, edge) for edge in (False, True) for n in BUCKETS),
        *(fir(n, second, taps=4) for second in (False, True) for n in BUCKETS[:4]),
    ]
    image = [0] * (2 * len(programs))
    for i, p in enumerate(programs):
        if p.words[-1] >> 24 in MULTIPLY:
            p.words.append(SFPNOP)
        image[2 * i:2 * i + 2] = [len(image), len(p.words)]
        image.extend(p.words)
    check_directory(image, 0, len(programs))
    return image
