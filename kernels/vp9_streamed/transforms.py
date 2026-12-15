# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build fixed SFPU instruction sequences from VP9 v0.7, §§8.7.1–8.7.2.

The sequences are independent of the coefficients, prediction, and EOB.
One SFPU lane transforms one row (or column) of one block.
"""
from functools import lru_cache

from ..sfpu_schedule import check_directory

from .sfpu import OUTPUT, SFPU, ZERO

TYPES = ("DCT_DCT", "ADST_DCT", "DCT_ADST", "ADST_ADST", "WHT_WHT")
KEYS = tuple((size, kind) for size in (4, 8, 16, 32)
             for kind in range(5 if size == 4 else 1 if size == 32 else 4))
COS = (16384, 16364, 16305, 16207, 16069, 15893, 15679, 15426,
       15137, 14811, 14449, 14053, 13623, 13160, 12665, 12140, 11585,
       11003, 10394, 9760, 9102, 8423, 7723, 7005, 6270, 5520, 4756,
       3981, 3196, 2404, 1606, 804, 0)


def cos64(angle):
    half = angle % 128
    folded = min(half, 128 - half)
    return COS[folded] if folded <= 32 else -COS[64 - folded]


def reverse_bits(bits, value):
    return int(f"{value:0{bits}b}"[::-1], 2)


class Line:
    def __init__(self, size, addresses):
        self.size = size
        self.addr = addresses
        self.code = SFPU()
        self.code.immediate(7, 8192)

    def rotate(self, a, b, angle, flip=False, rounded=True):
        self.code.rotation(self.addr[a], self.addr[b], cos64(angle),
                           cos64(angle - 32), flip, rounded)

    def hadamard(self, a, b, flip=False, rounded=False):
        if flip:
            a, b = b, a
        self.code.hadamard(self.addr[a], self.addr[b], rounded)

    def dct(self, bits):
        size = 1 << bits
        half, quarter, eighth = size // 2, size // 4, size // 8
        if size == 4:
            self.rotate(0, 1, 16, flip=True)
        else:
            self.dct(bits - 1)
        for i in range(quarter):
            self.rotate(half + i, size - 1 - i, 32 - reverse_bits(5, half + i))
        for i in range(eighth):
            for j in range(2):
                a = half + 4 * i + 2 * j
                self.hadamard(a, a + 1, flip=j)
        if size == 32:
            for i in range(2):
                for j in range(2):
                    k = 8 * j + 4 * i
                    self.rotate(30 - k, 17 + k, 28 - 16 * i + 56 * j, flip=True)
            for group in range(4):
                start = half + 4 * group
                for i in range(2):
                    self.hadamard(start + i, start + 3 - i, flip=group % 2)
        if size >= 16:
            for i in range(size // 16):
                for j in range(2):
                    k = i + quarter * j
                    self.rotate(size - bits + 2 - k, half + bits - 3 + k,
                                24 + 48 * j, flip=True)
            for group in range(2):
                start = half + quarter * group
                for i in range(eighth):
                    self.hadamard(start + i, start + quarter - 1 - i, flip=group)
        for i in range(eighth):
            self.rotate(size - eighth - 1 - i, half + eighth + i, 16, flip=True)
        for i in range(half):
            self.hadamard(i, size - 1 - i)

    def adst(self):
        size = self.size
        half = size // 2
        # An SB writes its unrounded pair back to the same slots. The following
        # SH consumes those slots as the specification's higher precision S.
        for i in range(half):
            self.rotate(2*i, 2*i + 1, 32 - 16//size - (64//size)*i,
                        flip=True, rounded=False)
        for i in range(half):
            self.hadamard(i, half + i, rounded=True)
        if size == 16:
            for i in range(4):
                self.rotate(8 + 2*i, 9 + 2*i, 28 - 16*i, flip=True, rounded=False)
            for i in range(4):
                self.hadamard(8 + i, 12 + i, rounded=True)
                self.hadamard(i, 4 + i)
        for base in range(0, size, 8):
            for j in range(2):
                self.rotate(base + 4 + 3*j, base + 5 + j, 24 - 16*j,
                            flip=True, rounded=False)
            for i in range(2):
                self.hadamard(base + 4 + i, base + 6 + i, rounded=True)
                self.hadamard(base + i, base + 2 + i)
        for i in range(size // 8):
            for j in range(2):
                a = 2 + 8*i + 4*j
                angle = 16 if size == 8 else 48 + 64*(i ^ j)
                self.rotate(a, a + 1, angle, flip=(size == 8))

    def output(self, order, negative=()):
        for i, position in enumerate(order):
            self.code.load(0, self.addr[position])
            if i in negative:
                self.code.subtract_from(0, ZERO)
            self.code.store(0, OUTPUT + i)


@lru_cache(maxsize=None)
def line_program(size, transform):
    if transform.startswith("WHT"):
        code = SFPU()
        code.wht4(row=(transform == "WHT_ROW"))
        return code.words
    bits = size.bit_length() - 1
    if transform == "DCT":
        line = Line(size, [reverse_bits(bits, i) for i in range(size)])
        line.dct(bits)
        line.output(range(size))
    elif size == 4:
        line = Line(size, list(range(size)))
        line.code.adst4()
    else:
        line = Line(size, [size - 1 - i if i % 2 == 0 else i - 1 for i in range(size)])
        line.adst()
        order = [reverse_bits(bits, i ^ (i >> 1)) for i in range(size)]
        line.output(order, (1, 3, 5, 7) if size == 8 else (1, 3, 13, 15))
    return line.code.words


@lru_cache(maxsize=None)
def program_image():
    """One read-only image. Directory entries are (word offset, length) pairs."""
    directory = []
    image = [0] * (len(KEYS) * 6)
    segments = {}

    def segment(key, words):
        if key not in segments:
            segments[key] = (len(image), len(words))
            image.extend(words)
        return segments[key]

    for size, kind in KEYS:
        col, row = TYPES[kind].split("_")
        if kind == 4:
            row, col = "WHT_ROW", "WHT_COL"
        reconstruction = SFPU()
        reconstruction.reconstruct(size, kind == 4)
        entry = (*segment((size, row), line_program(size, row)),
                 *segment((size, col), line_program(size, col)),
                 *segment((size, "ADD", kind == 4), reconstruction.words))
        directory.append(entry)
    image[:len(KEYS)*6] = [word for entry in directory for word in entry]
    check_directory(image, 0, 3 * len(KEYS))
    return image, directory
