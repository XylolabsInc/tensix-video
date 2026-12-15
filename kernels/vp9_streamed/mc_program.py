# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Blackhole integer SFPU instruction encoding and the VP9 FIR programs."""
from ..sfpu_schedule import InstructionStream, check_directory
from functools import lru_cache

CHUNK_EDGE = 24
TILE_WORDS = 1024

# VP9 §8.5.2.4. Phase 0 is the identity, 9–15 mirror phases 7–1.
FILTERS = ("regular", "smooth", "sharp", "bilinear")
HALF_TAPS = (
    (
        (0, 1, -5, 126, 8, -3, 1, 0),
        (-1, 3, -10, 122, 18, -6, 2, 0),
        (-1, 4, -13, 118, 27, -9, 3, -1),
        (-1, 4, -16, 112, 37, -11, 4, -1),
        (-1, 5, -18, 105, 48, -14, 4, -1),
        (-1, 5, -19, 97, 58, -16, 5, -1),
        (-1, 6, -19, 88, 68, -18, 5, -1),
        (-1, 6, -19, 78, 78, -19, 6, -1),
    ),
    (
        (-3, -1, 32, 64, 38, 1, -3, 0),
        (-2, -2, 29, 63, 41, 2, -3, 0),
        (-2, -2, 26, 63, 43, 4, -4, 0),
        (-2, -3, 24, 62, 46, 5, -4, 0),
        (-2, -3, 21, 60, 49, 7, -4, 0),
        (-1, -4, 18, 59, 51, 9, -4, 0),
        (-1, -4, 16, 57, 53, 12, -4, -1),
        (-1, -4, 14, 55, 55, 14, -4, -1),
    ),
    (
        (-1, 3, -7, 127, 8, -3, 1, 0),
        (-2, 5, -13, 125, 17, -6, 3, -1),
        (-3, 7, -17, 121, 27, -10, 5, -2),
        (-4, 9, -20, 115, 37, -13, 6, -2),
        (-4, 10, -23, 108, 48, -16, 8, -3),
        (-4, 10, -24, 100, 59, -19, 9, -3),
        (-4, 11, -24, 90, 70, -21, 10, -4),
        (-4, 11, -23, 80, 80, -23, 11, -4),
    ),
)

DST_OUTPUT, DST_FIRST_REF = 32, 64
ZERO = 9


class SFPU(InstructionStream):

    def alu(self, opcode, source, dest, mode, immediate=0):
        self.emit(opcode, ((immediate & 0xfff) << 12) | (source << 8) | (dest << 4) | mode)

    def load(self, reg, vector):
        self.emit(0x70, (reg << 20) | (4 << 16) | (7 << 13) | (2 * vector))

    def store(self, reg, vector):
        self.emit(0x72, (reg << 20) | (4 << 16) | (7 << 13) | (2 * vector))

    def immediate(self, reg, value):
        self.emit(0x71, (reg << 20) | (4 << 16) | (value & 0xffff))

    def add(self, dest, source):
        self.alu(0x79, source, dest, 4)

    def subtract_from(self, dest, left):
        self.alu(0x79, left, dest, 6)

    def offset(self, dest, source, value):
        self.alu(0x79, source, dest, 5, value)

    def right_shift(self, reg, bits):
        self.alu(0x7a, reg, reg, 7, -bits)

    def abs(self, reg):
        self.alu(0x7d, reg, reg, 0)

    def mul24(self, dest, left, right):
        self.emit(0x98, (left << 16) | (right << 12) | (ZERO << 8) | (dest << 4))

    def filter_vector(self, vector, taps):
        if taps is None:
            self.load(0, vector)
            self.store(0, DST_OUTPUT + vector)
            return
        previous = None
        # Within a pass the products are summed before the single rounding
        # shift. Combine taps with identical weights, including half-pel pairs.
        for weight in dict.fromkeys(taps):
            if not weight:
                continue
            positions = [i for i, w in enumerate(taps) if w == weight]
            # Keep the preceding term live until the current product is issued.
            term = 4 if previous == 1 else 1
            self.load(term, vector + positions[0])
            for i in positions[1:]:
                self.load(3, vector + i)
                self.add(term, 3)
            magnitude = abs(weight)
            if magnitude & (magnitude-1):
                self.immediate(2, magnitude)
                self.mul24(term, term, 2)
            elif magnitude > 1:
                self.alu(0x7a, term, term, 7, magnitude.bit_length()-1)
            self.accumulate_previous(0, previous, 64)
            if weight < 0:
                self.subtract_from(term, ZERO)
            previous = term
        self.accumulate_previous(0, previous, 64)
        self.right_shift(0, 7)
        # clip(s, 0, 255) = (abs(s) - abs(s - 255) + 255) >> 1.
        self.offset(1, 0, -255)
        self.abs(0)
        self.abs(1)
        self.subtract_from(1, 0)
        self.offset(1, 1, 255)
        self.right_shift(1, 1)
        self.store(1, DST_OUTPUT + vector)

    def average_vector(self, vector):
        self.load(0, DST_OUTPUT + vector)
        self.load(1, DST_FIRST_REF + vector)
        self.add(0, 1)
        self.offset(0, 0, 1)
        self.right_shift(0, 1)
        self.store(0, DST_OUTPUT + vector)


def taps_for(filter_id, phase):
    if phase == 0:
        return None
    if filter_id == 3:
        return (0, 0, 0, 128 - 8 * phase, 8 * phase, 0, 0, 0)
    tap_row = HALF_TAPS[filter_id][min(phase, 16 - phase) - 1]
    return tap_row if phase <= 8 else tap_row[::-1]


@lru_cache(maxsize=1)
def program_image():
    # Directory entries hold a word offset and instruction count per vector.
    # Filter entries use spec order, followed by the compound average.
    directory_entries = 4 * 16 + 1
    asm = SFPU()
    asm.words = [0] * (2 * directory_entries)
    for entry in range(directory_entries):
        start = len(asm.words)
        if entry == 4 * 16:
            for vector in range(CHUNK_EDGE):
                asm.average_vector(vector)
        else:
            taps = taps_for(*divmod(entry, 16))
            for vector in range(CHUNK_EDGE):
                asm.filter_vector(vector, taps)
        asm.words[2 * entry:2 * entry + 2] = start, (len(asm.words) - start) // CHUNK_EDGE
    check_directory(asm.words, 0, directory_entries, CHUNK_EDGE)
    return tuple(asm.words)
