# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Assemble fixed integer lane programs for the Blackhole vector unit.

A vector address denotes 32 lanes. Input vectors occupy tile zero and tile one.
The compiler reuses destination vectors after their last consumer.
"""

from collections import Counter
from dataclasses import dataclass


@dataclass(eq=False, frozen=True)
class Value:
    op: str
    args: tuple

    def __add__(self, other):
        return Value("add", (self, literal(other)))

    __radd__ = __add__

    def __sub__(self, other):
        return Value("sub", (self, literal(other)))

    def __rsub__(self, other):
        return literal(other) - self

    def __mul__(self, other):
        return Value("mul", (self, literal(other)))

    __rmul__ = __mul__

    def __rshift__(self, count):
        return Value("shift", (self, -count)) if count else self

    def __lshift__(self, count):
        return Value("shift", (self, count)) if count else self

    def __neg__(self):
        return 0 - self

    def __and__(self, other):
        return Value("and", (self, literal(other)))


def literal(value):
    return value if isinstance(value, Value) else Value("constant", (value,))


def source(position):
    return Value("source", (position,))


def rounded(x, bits):
    return (x + (1 << (bits - 1))) >> bits if bits else x


def clipped(x, low, high):
    # Both differences fit s32 for codec sample and filter intermediates.
    d = x - low
    x = x - (d & (d >> 31))
    d = high - x
    return x + (d & (d >> 31))


def _alu(op, c, dst, mode, imm=0):
    return op << 24 | (imm & 4095) << 12 | c << 8 | dst << 4 | mode


def _mem(op, reg, position, wormhole):
    address_mode = (3 << 14) if wormhole else (7 << 13)
    return op << 24 | reg << 20 | 4 << 16 | address_mode | 2 * position


def _imm(reg, value):
    if -32768 <= value < 32768:
        return [0x71040000 | reg << 20 | (value & 65535)]
    return [0x71020000 | reg << 20 | (value & 65535),
            0x71080000 | reg << 20 | ((value >> 16) & 65535)]


def _mul(a, b, dst, upper=False):
    return 0x98000900 | a << 16 | b << 12 | dst << 4 | int(upper)


def _multiply(constant):
    # x = a + 2**23 * h. The three products below use only unsigned 23-bit inputs.
    if constant is None:
        # Form m = abs(y) in R2 and retain its sign mask in R3.
        words = [_alu(0x7a, 1, 3, 7, -31), _alu(0x7c, 1, 2, 0),
                 _alu(0x7e, 3, 2, 0), _alu(0x7a, 2, 2, 5, 1), _alu(0x79, 1, 2, 6)]
        m, h = 2, 1
    else:
        words = []
        m, h = 1, 2
    words += [_alu(0x7a, 0, h, 5, -23),
              _mul(0, m, 4), _mul(0, m, 5, True), _mul(h, m, 6),
              0x8f000000, _alu(0x79, 6, 5, 4), _alu(0x7a, 5, 5, 5, 23),
              _alu(0x79, 4, 5, 4)]
    if constant is None:
        # product - 2*(product & sign) negates precisely the negative-coefficient lanes.
        words += [_alu(0x7c, 5, 0, 0), _alu(0x7e, 3, 0, 0),
                  _alu(0x7a, 0, 0, 5, 1), _alu(0x79, 5, 0, 6)]
    else:
        if constant < 0:
            words.append(_alu(0x79, 9, 5, 6))
        words.append(_alu(0x7c, 5, 0, 0))
    return words


def _wh_shift(amount):
    if amount >= 0:
        return [_alu(0x7a, 0, 0, 1, amount)]
    # Expand sign bits using a logical right shift of the original sign bit.
    return [_alu(0x7c,0,2,0), _alu(0x7a,0,2,1,-31), _alu(0x79,9,2,6),
            _alu(0x7a,0,2,1,32+amount), _alu(0x7a,0,0,1,amount), _alu(0x79,2,0,4)]


def _wh_mul(multiplier):
    words = _imm(2, 0)
    if multiplier is None:
        for bit in range(32):
            words += [_alu(0x7c,1,3,0), _alu(0x7a,0,3,1,31), _alu(0x7a,0,3,1,-31),
                      _alu(0x79,9,3,6), _alu(0x7e,0,3,0), _alu(0x79,3,2,4)]
            if bit != 31:
                words += [_alu(0x7a,0,1,1,-1), _alu(0x7a,0,0,1,1)]
    else:
        magnitude = abs(multiplier)
        for bit in range(magnitude.bit_length()):
            if (magnitude >> bit) & 1:
                words.append(_alu(0x79,0,2,4))
            if bit+1 < magnitude.bit_length():
                words.append(_alu(0x7a,0,0,1,1))
        if multiplier < 0:
            words.append(_alu(0x79,9,2,6))
    words.append(_alu(0x7c,2,0,0))
    return words


def _reads(word):
    op = word >> 24
    c, d, mode = (word >> 8) & 15, (word >> 4) & 15, word & 15
    if op == 0x98:
        return {(word >> 16) & 15, (word >> 12) & 15, c}
    if op == 0x72:
        return {(word >> 20) & 15}
    if op in (0x79, 0x7e):
        return {c} if op == 0x79 and mode & 1 else {c, d}
    if op == 0x7a:
        return {c} if mode & 4 else {d} if mode & 1 else {c, d}
    if op == 0x7c:
        return {c}
    if op == 0x71 and (word >> 16) & 8:
        return {(word >> 20) & 15}
    if op in (0x70, 0x71, 0x8f):
        return set()
    raise ValueError(f"unknown vector instruction {op:#x}")


def check_hazards(words):
    for before, after in zip(words, words[1:]):
        if before >> 24 == 0x98 and (before >> 4) & 15 in _reads(after):
            raise ValueError("multiply result used by the following instruction")


def assemble(outputs, wormhole=False):
    counts, schedule, visited = Counter(), [], set()

    def visit(v):
        if v in visited or v.op in ("source", "constant"):
            return
        visited.add(v)
        for arg in v.args:
            if isinstance(arg, Value):
                counts[arg] += 1
                visit(arg)
        schedule.append(v)

    for v in outputs:
        counts[v] += 1
        visit(v)
    free = list(range(127, 63, -1))
    locations, words = {}, []

    def load(v, reg):
        if v.op == "constant":
            words.extend(_imm(reg, v.args[0]))
        else:
            pos = v.args[0] if v.op == "source" else locations[v]
            words.append(_mem(0x70, reg, pos, wormhole))

    def release(v):
        counts[v] -= 1
        if not counts[v] and v in locations:
            free.append(locations.pop(v))

    for v in schedule:
        a, b = v.args
        load(a, 0)
        if v.op == "shift":
            words.extend(_wh_shift(b) if wormhole else [_alu(0x7a, 0, 0, 7, b)])
        else:
            constant = b.args[0] if b.op == "constant" else None
            if v.op == "mul" and constant is not None and not wormhole:
                words.extend(_imm(1, abs(constant)))
            else:
                load(b, 1)
            if v.op == "mul":
                words.extend(_wh_mul(constant) if wormhole else _multiply(constant))
            elif v.op == "sub":
                words.extend([_alu(0x79, 0, 1, 6), _alu(0x7c, 1, 0, 0)])
            else:
                words.append(_alu({"and": 0x7e, "add": 0x79}[v.op], 1, 0,
                                  4 if v.op == "add" else 0))
            release(b)
        release(a)
        if not free:
            raise ValueError("program exceeds four destination tiles")
        locations[v] = free.pop()
        words.append(_mem(0x72, 0, locations[v], wormhole))
    # Copy sources through scratch when an output permutation aliases inputs.
    copies = []
    for v in outputs:
        load(v, 0)
        release(v)
        pos = free.pop()
        words.append(_mem(0x72, 0, pos, wormhole))
        copies.append(pos)
    for dst, pos in enumerate(copies):
        words.extend([_mem(0x70, 0, pos, wormhole), _mem(0x72, 0, dst, wormhole)])
    check_hazards(words)
    return words


def image(programs, wormhole=False):
    directory, body = [], []
    for outputs in programs:
        words = assemble(outputs, wormhole)
        directory.extend((2 * len(programs) + len(body), len(words)))
        body.extend(words)
    return directory + body
