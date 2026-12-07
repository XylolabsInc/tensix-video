# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

"""Build fused VP9 4x4 forward+quant+dequant+inverse+recon SFPU instruction images.

One SFPU lane processes one complete 4x4 block (up to 32 independent 4x4 blocks per tile):
- INPUT  (Dst 0..15):  src[r*4 + c]
- INPUT  (Dst 16..31): pred[r*4 + c]
- PRED   (Dst 32..37): dc_step, ac_step, dc_bias, ac_bias, dc_recip, ac_recip
- OUTPUT (Dst 64..79): recon[r*4 + c] (clipped 0..255)
- OUTPUT (Dst 80..95): levels[r*4 + c] (signed quantized int32)
- TEMP   (Dst 96..127): intermediate transform values and scratch
"""
from functools import lru_cache

from ..sfpu_schedule import InstructionStream, check_directory

INPUT, PRED, OUTPUT, TEMP = 0, 32, 64, 96
ZERO = 9  # Hardware LREG containing zero.


class EncSFPU(InstructionStream):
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
        """dest &= source (SFPAND mode 0)."""
        self.alu(0x7e, source, dest, 0)

    def mul24(self, dest, x, y, high=False):
        self.emit(0x98, (x << 16) | (y << 12) | (ZERO << 8) | (dest << 4) | int(high))

    def product(self, vector, constant, dest):
        """Signed int32 times signed constant (|constant| < 2^16). Clobbers R0..R4."""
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

    def round14(self, reg):
        self.add(reg, 7)  # R7 holds 8192.
        self.shift(reg, reg, -14, signed=True)

    def fdct4_line(self, v):
        """In-place 1D 4-point forward DCT on Dst vectors v[0..3]."""
        s0, s3, s1, s2, sp, sm = TEMP + 16, TEMP + 17, TEMP + 18, TEMP + 19, TEMP + 20, TEMP + 21
        self.load(0, v[0])
        self.load(1, v[3])
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, s0)
        self.store(2, s3)

        self.load(0, v[1])
        self.load(1, v[2])
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, s1)
        self.store(2, s2)

        self.load(0, s0)
        self.load(1, s1)
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, sp)
        self.store(2, sm)

        self.product(sp, 11585, 5)
        self.round14(5)
        self.store(5, v[0])

        self.product(sm, 11585, 5)
        self.round14(5)
        self.store(5, v[2])

        self.product(s3, 15137, 5)
        self.product(s2, 6270, 6)
        self.add(5, 6)
        self.round14(5)
        self.store(5, v[1])

        self.product(s3, 6270, 5)
        self.product(s2, 15137, 6)
        self.subtract_from(6, 5)
        self.round14(6)
        self.store(6, v[3])

    def fadst4_line(self, v):
        """In-place 1D 4-point forward ADST on Dst vectors v[0..3]."""
        t = [TEMP + 16, TEMP + 17, TEMP + 18, TEMP + 19]
        for i in range(4):
            self.load(0, v[i])
            self.store(0, t[i])

        # out[0] = round14(5283*x0 + 9929*x1 + 13377*x2 + 15212*x3)
        self.product(t[0], 5283, 5)
        for src_v, coeff in ((t[1], 9929), (t[2], 13377), (t[3], 15212)):
            self.product(src_v, coeff, 6)
            self.add(5, 6)
        self.round14(5)
        self.store(5, v[0])

        # out[1] = round14(13377 * (x0 + x1 - x3))
        self.load(0, t[0])
        self.load(1, t[1])
        self.add(0, 1)
        self.load(1, t[3])
        self.subtract_from(1, 0)
        self.store(1, TEMP + 20)
        self.product(TEMP + 20, 13377, 5)
        self.round14(5)
        self.store(5, v[1])

        # out[2] = round14(15212*x0 - 5283*x1 - 13377*x2 + 9929*x3)
        self.product(t[0], 15212, 5)
        for src_v, coeff in ((t[1], -5283), (t[2], -13377), (t[3], 9929)):
            self.product(src_v, coeff, 6)
            self.add(5, 6)
        self.round14(5)
        self.store(5, v[2])

        # out[3] = round14(9929*x0 - 15212*x1 + 13377*x2 - 5283*x3)
        self.product(t[0], 9929, 5)
        for src_v, coeff in ((t[1], -15212), (t[2], 13377), (t[3], -5283)):
            self.product(src_v, coeff, 6)
            self.add(5, 6)
        self.round14(5)
        self.store(5, v[3])

    def idct4_line(self, v):
        """In-place 1D 4-point inverse DCT (VP9 §8.7.1.3) on Dst vectors v[0..3]."""
        s0, s1, s2, s3 = TEMP + 16, TEMP + 17, TEMP + 18, TEMP + 19
        tp, tm = TEMP + 20, TEMP + 21
        self.load(0, v[0])
        self.load(1, v[2])
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, tp)
        self.store(2, tm)

        self.product(tp, 11585, 5)
        self.round14(5)
        self.store(5, s0)

        self.product(tm, 11585, 5)
        self.round14(5)
        self.store(5, s1)

        self.product(v[1], 6270, 5)
        self.product(v[3], 15137, 6)
        self.subtract_from(6, 5)
        self.round14(6)
        self.store(6, s2)

        self.product(v[1], 15137, 5)
        self.product(v[3], 6270, 6)
        self.add(5, 6)
        self.round14(5)
        self.store(5, s3)

        self.load(0, s0)
        self.load(1, s3)
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, v[0])
        self.store(2, v[3])

        self.load(0, s1)
        self.load(1, s2)
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        self.store(1, v[1])
        self.store(2, v[2])

    def iadst4_line(self, v):
        """In-place 1D 4-point inverse ADST (VP9 §8.7.1.6) on Dst vectors v[0..3]."""
        t = [TEMP + 16, TEMP + 17, TEMP + 18, TEMP + 19]
        for i in range(4):
            self.load(0, v[i])
            self.store(0, t[i])

        # x0 = 5283*in0 + 15212*in2 + 9929*in3 -> TEMP+20
        self.product(t[0], 5283, 5)
        for src_v, coeff in ((t[2], 15212), (t[3], 9929)):
            self.product(src_v, coeff, 6)
            self.add(5, 6)
        self.store(5, TEMP + 20)

        # x1 = 9929*in0 - 5283*in2 - 15212*in3 -> TEMP+21
        self.product(t[0], 9929, 5)
        for src_v, coeff in ((t[2], -5283), (t[3], -15212)):
            self.product(src_v, coeff, 6)
            self.add(5, 6)
        self.store(5, TEMP + 21)

        # x2 = 13377 * (in0 - in2 + in3) -> out[2]
        self.load(0, t[0])
        self.load(1, t[2])
        self.subtract_from(1, 0)
        self.load(0, t[3])
        self.add(1, 0)
        self.store(1, TEMP + 22)
        self.product(TEMP + 22, 13377, 5)
        self.round14(5)
        self.store(5, v[2])

        # x3 = 13377 * in1 -> R5
        self.product(t[1], 13377, 5)
        self.load(0, TEMP + 20)
        self.load(1, TEMP + 21)
        self.move(2, 0)
        self.add(2, 1)          # x0 + x1
        self.add(0, 5)          # x0 + x3
        self.add(1, 5)          # x1 + x3
        self.subtract_from(5, 2) # x0 + x1 - x3
        for idx, reg in ((0, 0), (1, 1), (3, 5)):
            self.round14(reg)
            self.store(reg, v[idx])

    def build_fused_4x4(self, row_adst, col_adst):
        # Step A: diff[i] = (src[i] - pred[i]) << 4 -> TEMP + i
        for i in range(16):
            self.load(0, INPUT + i)
            self.load(1, INPUT + 16 + i)
            self.subtract_from(1, 0)
            self.shift(1, 1, 4, signed=True)
            self.store(1, TEMP + i)

        # R7 = 8192 shared by all round14 calls
        self.immediate(7, 8192)

        # Step B: Forward 1D row pass
        for r in range(4):
            vecs = [TEMP + 4 * r + c for c in range(4)]
            if row_adst:
                self.fadst4_line(vecs)
            else:
                self.fdct4_line(vecs)

        # Step C: Forward 1D col pass
        for c in range(4):
            vecs = [TEMP + 4 * r + c for r in range(4)]
            if col_adst:
                self.fadst4_line(vecs)
            else:
                self.fdct4_line(vecs)

        # Step D: round2(..., 2), exact recip quantize, store levels to OUTPUT+16+i, dequant to TEMP+i
        for i in range(16):
            is_ac = 1 if i > 0 else 0
            self.load(0, TEMP + i)
            self.offset(0, 0, 2)
            self.shift(0, 0, -2, signed=True)       # R0 = coef
            self.absolute(1, 0)                     # R1 = abs(coef)
            self.load(2, PRED + 2 + is_ac)          # R2 = bias
            self.add(1, 2)                          # R1 = abs(coef) + bias
            self.load(2, PRED + 4 + is_ac)          # R2 = recip (< 2^23)
            self.mul24(3, 1, 2, high=True)          # R3 = (x * recip) >> 23
            self.shift(3, 3, -2, signed=False)      # R3 = mag = (x * recip) >> 25
            self.shift(4, 0, -31, signed=True)      # R4 = sign_mask (0 or -1)
            self.bitand(4, 3)                       # R4 = mag & sign_mask
            self.shift(4, 4, 1, signed=True)        # R4 = 2 * (mag & sign_mask)
            self.subtract_from(4, 3)                # R4 = signed_level
            self.store(4, OUTPUT + 16 + i)          # Store quantized level

            # Dequantize signed int32 * q_step
            self.load(1, PRED + is_ac)              # R1 = q_step
            self.shift(0, 4, -23, signed=False)
            self.mul24(2, 4, 1, high=True)
            self.mul24(3, 0, 1, high=False)
            self.mul24(5, 4, 1, high=False)
            self.add(2, 3)
            self.shift(2, 2, 23, signed=False)
            self.add(5, 2)
            self.store(5, TEMP + i)

        # Step E: Inverse 1D row pass
        for r in range(4):
            vecs = [TEMP + 4 * r + c for c in range(4)]
            if row_adst:
                self.iadst4_line(vecs)
            else:
                self.idct4_line(vecs)

        # Step F: Inverse 1D col pass
        for c in range(4):
            vecs = [TEMP + 4 * r + c for r in range(4)]
            if col_adst:
                self.iadst4_line(vecs)
            else:
                self.idct4_line(vecs)

        # Step G: round2(..., 4) + pred + clip [0..255] -> OUTPUT + i
        for i in range(16):
            self.load(0, TEMP + i)
            self.offset(0, 0, 8)
            self.shift(0, 0, -4, signed=True)
            self.load(1, INPUT + 16 + i)
            self.add(0, 1)
            self.offset(1, 0, -255)
            self.absolute(0, 0)
            self.absolute(1, 1)
            self.subtract_from(1, 0)
            self.offset(1, 1, 255)
            self.shift(1, 1, -1, signed=True)
            self.store(1, OUTPUT + i)


@lru_cache(maxsize=None)
def program_image():
    """Return packed SFPU instruction image with 3 directory entries:
    0: DCT_DCT (row=DCT, col=DCT)
    1: ADST_DCT (row=DCT, col=ADST)
    2: DCT_ADST (row=ADST, col=DCT)
    """
    specs = (
        (False, False),  # 0: DCT_DCT
        (False, True),   # 1: ADST_DCT
        (True, False),   # 2: DCT_ADST
    )
    image = [0] * (2 * len(specs))
    for idx, (row_adst, col_adst) in enumerate(specs):
        prog = EncSFPU()
        prog.build_fused_4x4(row_adst, col_adst)
        image[2 * idx] = len(image)
        image[2 * idx + 1] = len(prog.words)
        image.extend(prog.words)
    check_directory(image, 0, len(specs))
    return image
