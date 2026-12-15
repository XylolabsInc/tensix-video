# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Blackhole SFPU register dependencies for the decoder instruction images."""

SFPMAD, SFPMUL, SFPMUL24 = 0x84, 0x86, 0x98
MULTIPLY = (SFPMAD, SFPMUL, SFPMUL24)
SFPNOP = 0x8f000000
ALL_REGISTERS = range(16)


def read_registers(word):
    opcode, mode = word >> 24, word & 15
    va, vb, vc, vd = ((word >> shift) & 15 for shift in (16, 12, 8, 4))
    if opcode in MULTIPLY:
        # Indirect VA can select a different source in every lane.
        if mode & 4:
            return ALL_REGISTERS
        return (va, vb, vc, 7) if mode & 8 else (va, vb, vc)
    if opcode in (0x70, 0x71, 0x72):
        reg, fmt = (word >> 20) & 15, (word >> 16) & 15
        if opcode == 0x72:  # SFPSTORE
            return (reg,)
        if opcode == 0x70:  # SFPLOAD, including a preserved half-word
            return (reg,) if fmt in (14, 15) else ()
        if fmt in (0, 1, 2, 4):  # Full-register SFPLOADI
            return ()
        return (reg,) if fmt in (8, 10) else ALL_REGISTERS
    if opcode == 0x79:  # SFPIADD uses VD as its second register operand.
        return (vc,) if mode & 1 else (vc, vd)
    if opcode == 0x7a:  # SFPSHFT, register or immediate count
        if mode in (5, 7):
            return (vc,)
        return (vd,) if mode in (1, 3) else (vc, vd)
    if opcode in (0x7e, 0x7f):  # SFPAND, SFPOR
        return (vc, vb if mode & 1 else vd)
    if opcode in (0x7c, 0x7d, 0x80):  # SFPMOV, SFPABS, SFPNOT
        return (vc,) if mode == 0 else ALL_REGISTERS
    if word == SFPNOP:
        return ()
    # An instruction outside the decoder subset must have a gap after a multiply.
    return ALL_REGISTERS


def needs_gap(producer, consumer):
    if producer >> 24 not in MULTIPLY:
        return False
    reads = read_registers(consumer)
    if producer & 8:  # Indirect VD can write any register.
        return bool(reads)
    return ((producer >> 4) & 15) in reads


class InstructionStream:
    def __init__(self):
        self.words = []

    def emit(self, opcode, fields):
        word = (opcode << 24) | fields
        if self.words and needs_gap(self.words[-1], word):
            self.words.append(SFPNOP)
        self.words.append(word)

    def accumulate_previous(self, total, previous, bias):
        """Use the current multiply's delay slot to retire the previous term."""
        if previous is None:
            self.immediate(total, bias)
        else:
            self.add(total, previous)


def check_directory(image, directory, entries, vectors=1):
    """Check executable words after packing, including each dispatch boundary."""
    for slot in range(directory, directory + 2 * entries, 2):
        first, length = image[slot:slot + 2]
        if length <= 0 or first + vectors * length > len(image):
            raise ValueError(f"Invalid SFPU program range in directory slot {slot}")
        for start in range(first, first + vectors * length, length):
            stop = start + length
            for i in range(start + 1, stop):
                previous, current = image[i - 1], image[i]
                if needs_gap(previous, current):
                    raise ValueError(f"SFPU multiply dependency at words {i-1}, {i}: "
                                     f"{previous:08x} {current:08x}")
            # The following dispatch is selected at runtime.
            if image[stop - 1] >> 24 in MULTIPLY:
                raise ValueError(f"SFPU program ends on a multiply at word {stop-1}")
