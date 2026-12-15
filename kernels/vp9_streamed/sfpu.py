# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Assemble the integer SFPU subset used by the Blackhole math kernel.

Each word goes to the Tensix instruction FIFO verbatim. Dst addresses below
are 32-lane vectors. ADDR_MOD_7 leaves the address counter stationary.
"""
from ..sfpu_schedule import InstructionStream

INPUT, PRED, OUTPUT, TEMP = 0, 32, 64, 96
ZERO = 9  # Hardware LREG containing zero.


class SFPU(InstructionStream):

    def alu(self, opcode, source, dest, mode, immediate=0):
        self.emit(opcode, ((immediate & 0xfff) << 12) | (source << 8) | (dest << 4) | mode)

    def load(self, reg, vector):
        self.emit(0x70, (reg << 20) | (4 << 16) | (7 << 13) | (2 * vector))

    def store(self, reg, vector):
        self.emit(0x72, (reg << 20) | (4 << 16) | (7 << 13) | (2 * vector))

    def immediate(self, reg, value):
        self.emit(0x71, (reg << 20) | (4 << 16) | (value & 0xffff))

    def move(self, dest, source):
        self.alu(0x7c, source, dest, 0)

    def add(self, dest, source):
        self.alu(0x79, source, dest, 4)

    def subtract_from(self, dest, left):
        """dest = left - dest. SFPIADD names the right operand as destination."""
        self.alu(0x79, left, dest, 6)

    def offset(self, dest, source, value):
        self.alu(0x79, source, dest, 5, value)

    def shift(self, dest, source, amount, signed=True):
        # Immediate shift of VC; negative counts shift right.
        self.alu(0x7a, source, dest, 7 if signed else 5, amount)

    def absolute(self, dest, source):
        self.alu(0x7d, source, dest, 0)

    def mul24(self, dest, x, y, high=False):
        self.emit(0x98, (x << 16) | (y << 12) | (ZERO << 8) | (dest << 4) | int(high))

    def product(self, vector, constant, dest):
        """Signed int32 times a signed transform constant. Clobbers R0..R4.

        x = x0 + 2**23 * x1 (mod 2**32). The magnitude of the
        constant fits in 23 bits, so only one cross product survives.
        """
        self.load(0, vector)
        self.immediate(1, abs(constant))
        self.shift(4, 0, -23, signed=False)
        self.mul24(2, 0, 1, high=True)
        self.mul24(3, 4, 1)
        self.mul24(dest, 0, 1)
        self.add(2, 3)
        self.shift(2, 2, 23)
        self.add(dest, 2)
        if constant < 0:
            self.subtract_from(dest, ZERO)

    def round14(self, reg):
        self.add(reg, 7)  # R7 holds the shared rotation bias.
        self.shift(reg, reg, -14)

    def hadamard(self, a, b, rounded=False):
        self.load(0, a)
        self.load(1, b)
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        if rounded:
            self.round14(1)
            self.round14(2)
        self.store(1, a)
        self.store(2, b)

    def rotation(self, a, b, cosine, sine, flip, rounded):
        self.product(a, cosine, 5)
        self.product(b, sine, 6)
        self.subtract_from(6, 5)
        self.product(a, sine, 5)
        self.product(b, cosine, 0)
        self.add(0, 5)
        if rounded:
            self.round14(6)
            self.round14(0)
        self.store(6, b if flip else a)
        self.store(0, a if flip else b)

    def wht4(self, row):
        for i in range(4):
            self.load(i, i)
            if row:
                self.shift(i, i, -2)
        # Initially R0..R3 hold a,c,d,b. Preserve b until e is available.
        self.add(0, 1)
        self.move(4, 3)
        self.subtract_from(4, 2)  # d -= b
        self.move(2, 4)
        self.subtract_from(2, 0)
        self.shift(2, 2, -1)      # e
        self.subtract_from(3, 2)
        self.subtract_from(1, 2)
        self.move(2, 3)
        self.subtract_from(2, 0)
        self.add(4, 1)
        for i, reg in enumerate((2, 3, 1, 4)):
            self.store(reg, OUTPUT + i)

    def adst4(self):
        # Compute the shared linear forms before any rounding (§8.7.1.6).
        for slot, terms in enumerate((
            ((0, 5283), (2, 15212), (3, 9929)),
            ((0, 9929), (2, -5283), (3, -15212)),
        )):
            self.product(*terms[0], 5)
            for index, coefficient in terms[1:]:
                self.product(index, coefficient, 0)
                self.add(5, 0)
            self.store(5, TEMP + slot)
        self.load(0, 0)
        self.load(1, 2)
        self.subtract_from(1, 0)
        self.load(0, 3)
        self.add(1, 0)
        self.store(1, TEMP + 2)
        self.product(TEMP + 2, 13377, 0)
        self.round14(0)
        self.store(0, OUTPUT + 2)
        self.product(1, 13377, 5)
        self.load(0, TEMP)
        self.load(1, TEMP + 1)
        self.move(2, 0)
        self.add(2, 1)
        self.add(0, 5)
        self.add(1, 5)
        self.subtract_from(5, 2)
        for index, reg in ((0, 0), (1, 1), (3, 5)):
            self.round14(reg)
            self.store(reg, OUTPUT + index)

    def reconstruct(self, size, lossless):
        shift = min(6, size.bit_length() + 1)
        for i in range(size):
            self.load(0, OUTPUT + i)
            if not lossless:
                self.offset(0, 0, 1 << (shift - 1))
                self.shift(0, 0, -shift)
            self.load(1, PRED + i)
            self.add(0, 1)
            # clip(x, 0, 255) = (abs(x) - abs(x-255) + 255) >> 1.
            self.offset(1, 0, -255)
            self.absolute(0, 0)
            self.absolute(1, 1)
            self.subtract_from(1, 0)
            self.offset(1, 1, 255)
            self.shift(1, 1, -1)
            self.store(1, OUTPUT + i)
