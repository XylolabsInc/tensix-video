# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build 4-pass fused 2D 8x8 AV1 DCT8 + quant + dequant + IDCT8 + recon SFPU images.

Processes up to 4 complete 8x8 blocks in parallel in ONE CB handshake using in-DST transpose_dest:
- Entry 0 (FDCT8_ROW):       INPUT 0..7=src, 8..15=pred -> (src-pred)<<2 -> FDCT8 -> (v+1)>>1 -> INPUT 0..7
- Entry 1 (FDCT8_COL_Q_DQ):  INPUT 0..7=col -> FDCT8 -> recip24 quant (CB 1 per-lane DC/AC) -> OUTPUT 64..71=levels, INPUT 0..7=dq
- Entry 2 (IDCT8_ROW):       INPUT 0..7=dq -> IDCT8 -> (v+1)>>1 -> INPUT 0..7
- Entry 3 (IDCT8_COL_RECON): INPUT 0..7=col, 8..15=pred_T -> IDCT8 -> (v+8)>>4 + pred_T + clip8 -> OUTPUT 72..79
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

    def product(self, vector, constant, dest):
        """Exact signed int32 * signed constant (|constant| < 2^14). Clobbers R0..R4."""
        self.load(0, vector)
        self.immediate(1, abs(constant))
        self.shift(4, 0, -23, signed=False)
        self.mul24(2, 0, 1, high=True)
        self.mul24(3, 4, 1)
        self.mul24(dest, 0, 1)
        self.add(2, 3)
        self.shift(2, 2, 23, signed=False)
        self.add(dest, 2)
        if constant < 0:
            self.subtract_from(dest, ZERO)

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

    def fdct8_inplace(self, v):
        """In-place 1D 8-point forward DCT on Dst vectors v[0..7] (matches av1enc_fdct8_1d bit-exact)."""
        a = [TEMP + 8 + i for i in range(8)]
        b0, b3, b1, b2 = TEMP + 16, TEMP + 17, TEMP + 18, TEMP + 19
        sp, sm = TEMP + 20, TEMP + 21
        c5, c6, d4, d5, d6, d7 = TEMP + 22, TEMP + 23, TEMP + 24, TEMP + 25, TEMP + 26, TEMP + 27

        # Stage 1: outer butterflies
        self.bfly_store(v[0], v[7], a[0], a[7])
        self.bfly_store(v[1], v[6], a[1], a[6])
        self.bfly_store(v[2], v[5], a[2], a[5])
        self.bfly_store(v[3], v[4], a[3], a[4])

        # Even part -> v[0, 2, 4, 6]
        self.bfly_store(a[0], a[3], b0, b3)
        self.bfly_store(a[1], a[2], b1, b2)
        self.bfly_store(b0, b1, sp, sm)

        self.product(sp, 2896, 5)
        self.round12(5)
        self.store(5, v[0])

        self.product(sm, 2896, 5)
        self.round12(5)
        self.store(5, v[4])

        self.product(b3, 3784, 5)
        self.product(b2, 1567, 6)
        self.add(5, 6)
        self.round12(5)
        self.store(5, v[2])

        self.product(b3, 1567, 5)
        self.product(b2, 3784, 6)
        self.subtract_from(6, 5)
        self.round12(6)
        self.store(6, v[6])

        # Odd part -> v[1, 3, 5, 7]
        self.bfly_store(a[6], a[5], sp, sm)  # sp = a6 + a5, sm = a6 - a5
        self.product(sm, 2896, 5)
        self.round12(5)
        self.store(5, c5)
        self.product(sp, 2896, 5)
        self.round12(5)
        self.store(5, c6)

        self.bfly_store(a[4], c5, d4, d5)
        self.bfly_store(a[7], c6, d7, d6)

        self.product(d7, 4017, 5)
        self.product(d4, 799, 6)
        self.add(5, 6)
        self.round12(5)
        self.store(5, v[1])

        self.product(d7, 799, 5)
        self.product(d4, 4017, 6)
        self.subtract_from(6, 5)
        self.round12(6)
        self.store(6, v[7])

        self.product(d6, 2276, 5)
        self.product(d5, 3406, 6)
        self.add(5, 6)
        self.round12(5)
        self.store(5, v[5])

        self.product(d6, 3406, 5)
        self.product(d5, 2276, 6)
        self.subtract_from(6, 5)
        self.round12(6)
        self.store(6, v[3])

    def idct8_inplace(self, v):
        """In-place 1D 8-point inverse DCT on Dst vectors v[0..7] (AV1 §7.13.2.4 bit-exact)."""
        t = [v[0], v[4], v[2], v[6], v[1], v[5], v[3], v[7]]
        u = [TEMP + 8 + i for i in range(8)]
        w = [TEMP + 16 + i for i in range(8)]
        sp, sm = TEMP + 24, TEMP + 25
        w5, w6 = TEMP + 26, TEMP + 27

        # Rotate(4,7, 56, 0): u4 = round12(t4*799 - t7*4017), u7 = round12(t4*4017 + t7*799)
        self.product(t[4], 799, 5)
        self.product(t[7], 4017, 6)
        self.subtract_from(6, 5)
        self.round12(6)
        self.store(6, u[4])

        self.product(t[4], 4017, 5)
        self.product(t[7], 799, 6)
        self.add(5, 6)
        self.round12(5)
        self.store(5, u[7])

        # Rotate(5,6, 24, 0): u5 = round12(t5*3406 - t6*2276), u6 = round12(t5*2276 + t6*3406)
        self.product(t[5], 3406, 5)
        self.product(t[6], 2276, 6)
        self.subtract_from(6, 5)
        self.round12(6)
        self.store(6, u[5])

        self.product(t[5], 2276, 5)
        self.product(t[6], 3406, 6)
        self.add(5, 6)
        self.round12(5)
        self.store(5, u[6])

        # Rotate(0,1, 32, 1): u0 = round12((t0+t1)*2896), u1 = round12((t0-t1)*2896)
        self.bfly_store(t[0], t[1], sp, sm)
        self.product(sp, 2896, 5)
        self.round12(5)
        self.store(5, u[0])
        self.product(sm, 2896, 5)
        self.round12(5)
        self.store(5, u[1])

        # Rotate(2,3, 48, 0): u2 = round12(t2*1567 - t3*3784), u3 = round12(t2*3784 + t3*1567)
        self.product(t[2], 1567, 5)
        self.product(t[3], 3784, 6)
        self.subtract_from(6, 5)
        self.round12(6)
        self.store(6, u[2])

        self.product(t[2], 3784, 5)
        self.product(t[3], 1567, 6)
        self.add(5, 6)
        self.round12(5)
        self.store(5, u[3])

        # Butterflies: (u4,u5)->(w4,w5), (u7,u6)->(w7,w6), (u0,u3)->(w0,w3), (u1,u2)->(w1,w2)
        self.bfly_store(u[4], u[5], w[4], w[5])
        self.bfly_store(u[7], u[6], w[7], w[6])
        self.bfly_store(u[0], u[3], w[0], w[3])
        self.bfly_store(u[1], u[2], w[1], w[2])

        # Rotate(6,5, 32, 1): w6' = round12((w6+w5)*2896), w5' = round12((w6-w5)*2896)
        self.bfly_store(w[6], w[5], sp, sm)
        self.product(sp, 2896, 5)
        self.round12(5)
        self.store(5, w6)
        self.product(sm, 2896, 5)
        self.round12(5)
        self.store(5, w5)

        # Final butterflies -> v[0..7]
        self.bfly_store(w[0], w[7], v[0], v[7])
        self.bfly_store(w[1], w6, v[1], v[6])
        self.bfly_store(w[2], w5, v[2], v[5])
        self.bfly_store(w[3], w[4], v[3], v[4])

    def build_fdct8_row(self, face_off=0):
        v = [TEMP + i for i in range(8)]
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
        v = [TEMP + i for i in range(8)]
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.store(0, v[i])
        self.immediate(7, 2048)
        self.fdct8_inplace(v)
        # Per-vector-per-lane quant & dequant using CB 1:
        # PRED + 0..7 = q_step, PRED + 8..15 = bias, PRED + 16..23 = recip24
        for i in range(8):
            self.load(0, v[i])                      # R0 = coeff
            self.absolute(1, 0)                     # R1 = |coeff|
            self.load(2, PRED + 8 + i)              # R2 = bias
            self.add(1, 2)                          # R1 = |coeff| + bias
            self.load(2, PRED + 16 + i)             # R2 = recip24 (< 2^23)
            self.mul24(3, 1, 2, high=True)          # R3 = (x * recip24) >> 23
            self.shift(4, 0, -31, signed=True)      # R4 = sign_mask (fills mul24 latency)
            self.shift(3, 3, -1, signed=False)      # R3 = mag = (x * recip24) >> 24
            self.bitand(4, 3)                       # R4 = mag & sign_mask
            self.shift(4, 4, 1, signed=True)        # R4 = 2 * (mag & sign_mask)
            self.subtract_from(4, 3)                # R4 = signed_level
            self.store(4, OUTPUT + face_off + i)    # Store levels[i]

            self.load(1, PRED + i)                  # R1 = q_step
            self.shift(0, 4, -23, signed=False)
            self.mul24(2, 4, 1, high=True)
            self.mul24(3, 0, 1, high=False)
            self.mul24(5, 4, 1, high=False)
            self.add(2, 3)
            self.shift(2, 2, 23, signed=False)
            self.add(5, 2)
            self.store(5, INPUT + face_off + i)     # Store dq[i] in-place for IDCT8_ROW

    def build_idct8_row(self, face_off=0):
        v = [TEMP + i for i in range(8)]
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.store(0, v[i])
        self.immediate(7, 2048)
        self.idct8_inplace(v)
        for i in range(8):
            self.load(0, v[i])
            self.offset(0, 0, 1)
            self.shift(0, 0, -1, signed=True)
            self.store(0, INPUT + face_off + i)

    def build_idct8_col_recon(self, face_off=0):
        v = [TEMP + i for i in range(8)]
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.store(0, v[i])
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
