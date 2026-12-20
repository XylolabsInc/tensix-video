# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build 4-pass fused 2D 8x8 AV1 DCT8 + quant + dequant + IDCT8 + recon SFPU images.

Processes up to 8 complete 8x8 blocks in parallel in ONE CB handshake using in-DST transpose_dest:
- Entries 0..3: Face 0 (up to 4 blocks)
- Entries 4..7: Face 2 (up to 4 additional blocks when command bit 2 is set)
"""
from functools import lru_cache

from ..sfpu_schedule import InstructionStream, check_directory

INPUT, PRED, OUTPUT, TEMP = 0, 32, 64, 96
ZERO = 9  # Hardware LREG containing zero.


class Av1A2SFPU(InstructionStream):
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
        """dest = left - dest."""
        self.alu(0x79, left, dest, 6)

    def offset(self, dest, source, value):
        self.alu(0x79, source, dest, 5, value)

    def shift(self, dest, source, amount, signed=True):
        self.alu(0x7a, source, dest, 7 if signed else 5, amount)

    def absolute(self, dest, source):
        self.alu(0x7d, source, dest, 0)

    def bitand(self, dest, source):
        self.alu(0x7e, source, dest, 0)

    def mul24(self, dest, x, y, high=False):
        self.emit(0x98, (x << 16) | (y << 12) | (ZERO << 8) | (dest << 4) | int(high))

    def _mul_r0_r1(self, dest):
        """dest = signed(R0) * unsigned(R1), using precomputed R4 = R0 >> 23. Clobbers R2, R3."""
        self.mul24(2, 0, 1, high=True)
        self.mul24(3, 4, 1)
        self.mul24(dest, 0, 1)
        self.add(2, 3)
        self.shift(2, 2, 23, signed=False)
        self.add(dest, 2)

    def round12(self, reg):
        self.add(reg, 7)  # R7 holds 2048.
        self.shift(reg, reg, -12, signed=True)

    def bfly_store(self, va, vb, dst_sum, dst_diff):
        """dst_sum = va + vb, dst_diff = va - vb."""
        self.load(0, va)
        self.load(1, vb)
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, dst_sum)
        self.store(2, dst_diff)

    def rot45_store(self, va, vb, dst_sum, dst_diff):
        """dst_sum = round12((va+vb)*2896), dst_diff = round12((va-vb)*2896)."""
        self.load(0, va)
        self.load(5, vb)
        self.move(6, 5)
        self.subtract_from(6, 0)  # R6 = va - vb
        self.add(0, 5)            # R0 = va + vb
        self.immediate(1, 2896)
        self.shift(4, 0, -23, signed=False)
        self._mul_r0_r1(5)
        self.round12(5)
        self.store(5, dst_sum)
        self.move(0, 6)
        self.shift(4, 0, -23, signed=False)
        self._mul_r0_r1(5)
        self.round12(5)
        self.store(5, dst_diff)

    def rot_pair(self, va, vb, c_hi, c_lo, dst_add, dst_sub):
        """dst_add = round12(va*c_hi + vb*c_lo), dst_sub = round12(va*c_lo - vb*c_hi)."""
        t_tmp = TEMP + 28
        self.load(0, va)
        self.shift(4, 0, -23, signed=False)
        self.immediate(1, c_lo)
        self._mul_r0_r1(5)
        self.store(5, t_tmp)
        self.immediate(1, c_hi)
        self._mul_r0_r1(6)  # R6 = va * c_hi
        self.load(0, vb)
        self.shift(4, 0, -23, signed=False)
        self._mul_r0_r1(5)  # R1 still holds c_hi -> R5 = vb * c_hi
        self.load(2, t_tmp)
        self.subtract_from(5, 2)  # R5 = va*c_lo - vb*c_hi
        self.round12(5)
        self.store(5, dst_sub)
        self.immediate(1, c_lo)
        self._mul_r0_r1(5)  # R0=vb, R4=vb>>23 -> R5 = vb * c_lo
        self.add(6, 5)      # R6 = va*c_hi + vb*c_lo
        self.round12(6)
        self.store(6, dst_add)

    def fdct8_inplace(self, v):
        """In-place 1D 8-point forward DCT on Dst vectors v[0..7] (matches av1enc_fdct8_1d bit-exact)."""
        a = [TEMP + 8 + i for i in range(8)]
        b0, b3, b1, b2 = TEMP + 16, TEMP + 17, TEMP + 18, TEMP + 19
        c5, c6, d4, d5, d6, d7 = TEMP + 22, TEMP + 23, TEMP + 24, TEMP + 25, TEMP + 26, TEMP + 27

        self.bfly_store(v[0], v[7], a[0], a[7])
        self.bfly_store(v[1], v[6], a[1], a[6])
        self.bfly_store(v[2], v[5], a[2], a[5])
        self.bfly_store(v[3], v[4], a[3], a[4])

        self.bfly_store(a[0], a[3], b0, b3)
        self.bfly_store(a[1], a[2], b1, b2)
        self.rot45_store(b0, b1, v[0], v[4])
        self.rot_pair(b3, b2, 3784, 1567, v[2], v[6])

        self.rot45_store(a[6], a[5], c6, c5)
        self.bfly_store(a[4], c5, d4, d5)
        self.bfly_store(a[7], c6, d7, d6)
        self.rot_pair(d7, d4, 4017, 799, v[1], v[7])
        self.rot_pair(d6, d5, 2276, 3406, v[5], v[3])

    def idct8_inplace(self, v):
        """In-place 1D 8-point inverse DCT on Dst vectors v[0..7] (AV1 §7.13.2.4 bit-exact)."""
        t = [v[0], v[4], v[2], v[6], v[1], v[5], v[3], v[7]]
        u = [TEMP + 8 + i for i in range(8)]
        w = [TEMP + 16 + i for i in range(8)]
        w5, w6 = TEMP + 26, TEMP + 27

        self.rot_pair(t[4], t[7], 4017, 799, u[7], u[4])
        self.rot_pair(t[5], t[6], 2276, 3406, u[6], u[5])
        self.rot45_store(t[0], t[1], u[0], u[1])
        self.rot_pair(t[2], t[3], 3784, 1567, u[3], u[2])

        self.bfly_store(u[4], u[5], w[4], w[5])
        self.bfly_store(u[7], u[6], w[7], w[6])
        self.bfly_store(u[0], u[3], w[0], w[3])
        self.bfly_store(u[1], u[2], w[1], w[2])

        self.rot45_store(w[6], w[5], w6, w5)

        self.bfly_store(w[0], w[7], v[0], v[7])
        self.bfly_store(w[1], w6, v[1], v[6])
        self.bfly_store(w[2], w5, v[2], v[5])
        self.bfly_store(w[3], w[4], v[3], v[4])

    def build_fdct8_row(self, face_off=0):
        v = [INPUT + face_off + i for i in range(8)]
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.load(1, INPUT + face_off + 8 + i)
            self.subtract_from(1, 0)
            self.shift(1, 1, 2, signed=True)
            self.store(1, v[i])
        self.immediate(7, 2048)
        self.fdct8_inplace(v)
        for i in range(8):
            self.load(0, v[i])
            self.offset(0, 0, 1)
            self.shift(0, 0, -1, signed=True)
            self.store(0, INPUT + face_off + i)

    def build_fdct8_col_q_dq(self, face_off=0):
        v = [INPUT + face_off + i for i in range(8)]
        self.immediate(7, 2048)
        self.fdct8_inplace(v)
        # Per-vector-per-lane quant & 1-mul24 unsigned dequant using CB 1:
        # PRED + 0..7 = q_step, PRED + 8..15 = bias, PRED + 16..23 = recip24
        for i in range(8):
            self.load(0, v[i])                      # R0 = coeff
            self.absolute(1, 0)                     # R1 = |coeff|
            self.load(2, PRED + 8 + i)              # R2 = bias
            self.add(1, 2)                          # R1 = |coeff| + bias
            self.load(2, PRED + 16 + i)             # R2 = recip24 (< 2^23)
            self.mul24(3, 1, 2, high=True)          # R3 = (x * recip24) >> 23
            self.shift(4, 0, -31, signed=True)      # R4 = sign_mask
            self.load(1, PRED + i)                  # R1 = q_step (fills mul24 latency)
            self.shift(3, 3, -1, signed=False)      # R3 = mag = (x * recip24) >> 24
            self.mul24(5, 3, 1, high=False)         # R5 = mag * q_step (< 2^23)
            self.move(2, 4)
            self.bitand(2, 3)                       # R2 = mag & sign_mask
            self.shift(2, 2, 1, signed=True)        # R2 = 2 * (mag & sign_mask)
            self.subtract_from(2, 3)                # R2 = signed_level
            self.store(2, OUTPUT + face_off + i)
            self.bitand(4, 5)
            self.shift(4, 4, 1, signed=True)
            self.subtract_from(4, 5)                # R4 = signed dq
            self.store(4, INPUT + face_off + i)

    def build_idct8_row(self, face_off=0):
        v = [INPUT + face_off + i for i in range(8)]
        self.immediate(7, 2048)
        self.idct8_inplace(v)
        for i in range(8):
            self.load(0, v[i])
            self.offset(0, 0, 1)
            self.shift(0, 0, -1, signed=True)
            self.store(0, INPUT + face_off + i)

    def build_idct8_col_recon(self, face_off=0):
        v = [INPUT + face_off + i for i in range(8)]
        self.immediate(7, 2048)
        self.idct8_inplace(v)
        for i in range(8):
            self.load(0, v[i])
            self.offset(0, 0, 8)
            self.shift(0, 0, -4, signed=True)
            self.load(1, INPUT + face_off + 8 + i)
            self.add(0, 1)
            self.offset(1, 0, -255)
            self.absolute(0, 0)
            self.absolute(1, 1)
            self.subtract_from(1, 0)
            self.offset(1, 1, 255)
            self.shift(1, 1, -1, signed=True)
            self.store(1, OUTPUT + face_off + 8 + i)

    def build_fdct8_row_f2(self):      self.build_fdct8_row(16)
    def build_fdct8_col_q_dq_f2(self): self.build_fdct8_col_q_dq(16)
    def build_idct8_row_f2(self):      self.build_idct8_row(16)
    def build_idct8_col_recon_f2(self):self.build_idct8_col_recon(16)


@lru_cache(maxsize=None)
def program_image():
    """Return packed SFPU instruction image with 8 directory entries (0..3 Face 0, 4..7 Face 2)."""
    builders = (
        Av1A2SFPU.build_fdct8_row,
        Av1A2SFPU.build_fdct8_col_q_dq,
        Av1A2SFPU.build_idct8_row,
        Av1A2SFPU.build_idct8_col_recon,
        Av1A2SFPU.build_fdct8_row_f2,
        Av1A2SFPU.build_fdct8_col_q_dq_f2,
        Av1A2SFPU.build_idct8_row_f2,
        Av1A2SFPU.build_idct8_col_recon_f2,
    )
    image = [0] * (2 * len(builders))
    for idx, fn in enumerate(builders):
        prog = Av1A2SFPU()
        fn(prog)
        image[2 * idx] = len(image)
        image[2 * idx + 1] = len(prog.words)
        image.extend(prog.words)
    check_directory(image, 0, len(builders))
    return image
