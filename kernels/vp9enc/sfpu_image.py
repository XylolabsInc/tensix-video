# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build 8-entry fused 2D 8x8 VP9 DCT8/ADST8 + RDOQ-DZ + dequant + IDCT8/IADST8 + recon SFPU images.

Processes up to 4 complete 8x8 blocks in parallel in ONE CB handshake using in-DST transpose_dest:
- Entry 0/1 (FDCT8/FADST8_ROW):       INPUT 0..7=src, 8..15=pred -> (src-pred)<<3 -> TX -> (v+2)>>2 -> INPUT 0..7
- Entry 2/3 (FDCT8/FADST8_COL_Q_DQ):  INPUT 0..7=col -> TX -> recip24 DZ + level-1 RDOQ + dq -> OUTPUT 64..71=lvl, INPUT 0..7=dq
- Entry 4/5 (IDCT8/IADST8_ROW):       INPUT 0..7=dq -> ITX -> INPUT 0..7
- Entry 6/7 (IDCT8/IADST8_COL_RECON): INPUT 0..7=col, 8..15=pred_T -> ITX -> (v+16)>>5 + pred_T + clip8 -> OUTPUT 72..79
"""
from functools import lru_cache

from ..sfpu_schedule import InstructionStream, check_directory

INPUT, PRED, OUTPUT, TEMP = 0, 32, 64, 96
ZERO = 9  # Hardware LREG containing zero.


class Vp9V3SFPU(InstructionStream):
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
        """Exact signed int32 * signed constant (|constant| < 2^15). Clobbers R0..R4."""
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

    def bfly(self, va, vb, r14=False):
        """In-place va, vb = va + vb, va - vb (optionally rounded >> 14)."""
        self.load(0, va)
        self.load(1, vb)
        self.move(2, 1)
        self.add(1, 0)
        self.subtract_from(2, 0)
        if r14:
            self.round14(1)
            self.round14(2)
        self.store(1, va)
        self.store(2, vb)

    def rot_idct(self, va, vb, ca, cb, r14=True):
        """Exact VP9 inverse pair: td = va*ca - vb*cb, te = va*cb + vb*ca; vb=td, va=te (or caller swaps)."""
        # Computes: va_new = va*cb + vb*ca (te), vb_new = va*ca - vb*cb (td)
        t_a, t_b = TEMP + 16, TEMP + 17
        self.product(va, ca, 5)
        self.product(vb, cb, 6)
        self.subtract_from(6, 5)  # R6 = va*ca - vb*cb = td
        if r14:
            self.round14(6)
        self.store(6, t_b)

        self.product(va, cb, 5)
        self.product(vb, ca, 6)
        self.add(5, 6)  # R5 = va*cb + vb*ca = te
        if r14:
            self.round14(5)
        self.store(5, t_a)

        self.load(0, t_a)
        self.load(1, t_b)
        self.store(0, va)
        self.store(1, vb)

    def rot_fdct(self, va, vb, ca, cb):
        """Exact VP9 forward pair: ta = r14(vb*ca + va*cb), tb = r14(va*ca - vb*cb); va=ta, vb=tb."""
        t_a, t_b = TEMP + 16, TEMP + 17
        self.product(vb, ca, 5)
        self.product(va, cb, 6)
        self.add(5, 6)
        self.round14(5)
        self.store(5, t_a)

        self.product(va, ca, 5)
        self.product(vb, cb, 6)
        self.subtract_from(6, 5)
        self.round14(6)
        self.store(6, t_b)

        self.load(0, t_a)
        self.load(1, t_b)
        self.store(0, va)
        self.store(1, vb)

    def fdct8_inplace(self, x):
        """Exact VP9 vp9v3_fdct8_1d: expects x[0..7] pre-permuted (x[0]=in0, x[4]=in1, x[2]=in2, x[6]=in3, x[1]=in4, x[5]=in5, x[3]=in6, x[7]=in7)."""
        self.bfly(x[6], x[1])
        self.bfly(x[2], x[5])
        self.bfly(x[4], x[3])
        self.bfly(x[0], x[7])
        self.rot_fdct(x[3], x[5], 11585, 11585)
        self.bfly(x[7], x[3])
        self.bfly(x[1], x[5])
        # x[5] = r14(x[5]*13623 + x[3]*9102), x[3] = r14(x[3]*13623 - x[5]*9102)
        self.rot_fdct(x[3], x[5], 13623, 9102)
        # swap back: rot_fdct puts ta in first arg, tb in second arg -> we wanted x[5]=ta, x[3]=tb!
        self.load(0, x[3]); self.load(1, x[5]); self.store(0, x[5]); self.store(1, x[3])
        # x[1] = r14(x[1]*3196 + x[7]*16069), x[7] = r14(x[7]*3196 - x[1]*16069)
        self.rot_fdct(x[7], x[1], 3196, 16069)
        self.load(0, x[7]); self.load(1, x[1]); self.store(0, x[1]); self.store(1, x[7])
        self.bfly(x[4], x[2])
        self.bfly(x[0], x[6])
        # x[2] = r14(x[2]*6270 + x[6]*15137), x[6] = r14(x[6]*6270 - x[2]*15137)
        self.rot_fdct(x[6], x[2], 6270, 15137)
        self.load(0, x[6]); self.load(1, x[2]); self.store(0, x[2]); self.store(1, x[6])
        # x[0] = r14(x[4]*11585 + x[0]*11585), x[4] = r14(x[0]*11585 - x[4]*11585)
        self.rot_fdct(x[0], x[4], 11585, 11585)

    def idct8_inplace(self, x):
        """Exact VP9 vp9v3_idct8_1d on x[0..7]; output order is [x0,x4,x2,x6,x1,x5,x3,x7]."""
        # td = r14(x[0]*11585 - x[4]*11585), te = r14(x[0]*11585 + x[4]*11585); x[4]=td, x[0]=te
        self.rot_idct(x[0], x[4], 11585, 11585, r14=True)
        # td = r14(x[2]*6270 - x[6]*15137), te = r14(x[2]*15137 + x[6]*6270); x[2]=td, x[6]=te
        self.rot_idct(x[2], x[6], 6270, 15137, r14=True)
        self.load(0, x[2]); self.load(1, x[6]); self.store(0, x[6]); self.store(1, x[2])
        self.bfly(x[0], x[6])
        self.bfly(x[4], x[2])
        # td = r14(x[1]*3196 - x[7]*16069), te = r14(x[1]*16069 + x[7]*3196); x[1]=td, x[7]=te
        self.rot_idct(x[1], x[7], 3196, 16069, r14=True)
        self.load(0, x[1]); self.load(1, x[7]); self.store(0, x[7]); self.store(1, x[1])
        # td = r14(x[5]*13623 - x[3]*9102), te = r14(x[5]*9102 + x[3]*13623); x[5]=td, x[3]=te
        self.rot_idct(x[5], x[3], 13623, 9102, r14=True)
        self.load(0, x[5]); self.load(1, x[3]); self.store(0, x[3]); self.store(1, x[5])
        self.bfly(x[1], x[5])
        self.bfly(x[7], x[3])
        # td = r14(x[3]*11585 - x[5]*11585), te = r14(x[3]*11585 + x[5]*11585); x[5]=td, x[3]=te
        self.rot_idct(x[3], x[5], 11585, 11585, r14=True)
        self.bfly(x[0], x[7])
        self.bfly(x[4], x[3])
        self.bfly(x[2], x[5])
        self.bfly(x[6], x[1])

    def fadst8_inplace(self, x):
        """Exact VP9 vp9v3_fadst8_1d: expects x pre-loaded with [x7=in0, x3=-in1, x1=in2, x5=-in3, x2=in4, x6=-in5, x4=in6, x0=-in7]."""
        self.rot_fdct(x[1], x[6], 11585, 11585)
        self.rot_fdct(x[5], x[2], 11585, 11585)
        self.bfly(x[0], x[2])
        self.bfly(x[4], x[6])
        self.bfly(x[7], x[5])
        self.bfly(x[3], x[1])
        # x[6] = r14(x[1]*15137 + x[6]*6270), x[1] = r14(x[6]*15137 - x[1]*6270)
        self.rot_fdct(x[6], x[1], 15137, 6270)
        # x[3] = r14(x[4]*6270 + x[3]*15137), x[4] = r14(x[3]*6270 - x[4]*15137)
        self.rot_fdct(x[3], x[4], 6270, 15137)
        self.bfly(x[2], x[6])
        self.bfly(x[5], x[1])
        self.bfly(x[0], x[4])
        self.bfly(x[7], x[3])
        # x[1] = r14(x[6]*15679 + x[1]*4756), x[6] = r14(x[1]*15679 - x[6]*4756)
        self.rot_fdct(x[1], x[6], 15679, 4756)
        # x[3] = r14(x[4]*12665 + x[3]*10394), x[4] = r14(x[3]*12665 - x[4]*10394)
        self.rot_fdct(x[3], x[4], 12665, 10394)
        # x[5] = r14(x[2]*7723 + x[5]*14449), x[2] = r14(x[5]*7723 - x[2]*14449)
        self.rot_fdct(x[5], x[2], 7723, 14449)
        # x[7] = r14(x[0]*1606 + x[7]*16305), x[0] = r14(x[7]*1606 - x[0]*16305)
        self.rot_fdct(x[7], x[0], 1606, 16305)

    def iadst8_inplace(self, x):
        """Exact VP9 vp9v3_iadst8_1d on x[0..7]; output order is [x7,-x3,x1,-x5,x2,-x6,x4,-x0]."""
        self.rot_idct(x[7], x[0], 1606, 16305, r14=False)
        self.rot_idct(x[5], x[2], 7723, 14449, r14=False)
        self.rot_idct(x[3], x[4], 12665, 10394, r14=False)
        self.rot_idct(x[1], x[6], 15679, 4756, r14=False)
        self.bfly(x[7], x[3], r14=True)
        self.bfly(x[0], x[4], r14=True)
        self.bfly(x[5], x[1], r14=True)
        self.bfly(x[2], x[6], r14=True)
        self.rot_idct(x[3], x[4], 6270, 15137, r14=False)
        self.rot_idct(x[6], x[1], 15137, 6270, r14=False)
        self.bfly(x[3], x[1], r14=True)
        self.bfly(x[7], x[5], r14=False)
        self.bfly(x[4], x[6], r14=True)
        self.bfly(x[0], x[2], r14=False)
        self.rot_idct(x[5], x[2], 11585, 11585, r14=True)
        self.rot_idct(x[1], x[6], 11585, 11585, r14=True)

    def _build_fwd_row(self, is_adst, face_off=0):
        x = [TEMP + i for i in range(8)]
        if not is_adst:
            perm = (0, 4, 2, 6, 1, 5, 3, 7)
            for i in range(8):
                self.load(0, INPUT + face_off + i)
                self.load(1, INPUT + face_off + 8 + i)
                self.subtract_from(1, 0)
                self.shift(1, 1, 3, signed=True)
                self.store(1, x[perm[i]])
            self.immediate(7, 8192)
            self.fdct8_inplace(x)
        else:
            # x7=in0, x3=-in1, x1=in2, x5=-in3, x2=in4, x6=-in5, x4=in6, x0=-in7
            perm = (7, 3, 1, 5, 2, 6, 4, 0)
            for i in range(8):
                self.load(0, INPUT + face_off + i)
                self.load(1, INPUT + face_off + 8 + i)
                self.subtract_from(1, 0)
                self.shift(1, 1, 3, signed=True)
                if i & 1:
                    self.subtract_from(1, ZERO)
                self.store(1, x[perm[i]])
            self.immediate(7, 8192)
            self.fadst8_inplace(x)
        for i in range(8):
            self.load(0, x[i])
            self.offset(0, 0, 2)
            self.shift(0, 0, -2, signed=True)
            self.store(0, INPUT + face_off + i)

    def _build_fwd_col_q_dq(self, is_adst, face_off=0):
        x = [TEMP + i for i in range(8)]
        if not is_adst:
            perm = (0, 4, 2, 6, 1, 5, 3, 7)
            for i in range(8):
                self.load(0, INPUT + face_off + i)
                self.store(0, x[perm[i]])
            self.immediate(7, 8192)
            self.fdct8_inplace(x)
        else:
            perm = (7, 3, 1, 5, 2, 6, 4, 0)
            for i in range(8):
                self.load(0, INPUT + face_off + i)
                if i & 1:
                    self.subtract_from(0, ZERO)
                self.store(0, x[perm[i]])
            self.immediate(7, 8192)
            self.fadst8_inplace(x)

        # Quant + branchless level-1 RDOQ + dequant:
        # PRED+0..7 = step, PRED+8..15 = bias, PRED+16..23 = recip24, PRED+24..31 = thresh1
        for i in range(8):
            self.load(0, x[i])                      # R0 = coeff
            self.absolute(5, 0)                     # R5 = |coeff| (kept for thresh1)
            self.load(2, PRED + 8 + i)              # R2 = bias
            self.move(1, 5)
            self.add(1, 2)                          # R1 = |coeff| + bias
            self.load(2, PRED + 16 + i)             # R2 = recip24
            self.mul24(3, 1, 2, high=True)          # R3 = (x * recip24) >> 23
            self.shift(4, 0, -31, signed=True)      # R4 = sign_mask (fills mul24 latency)
            self.shift(3, 3, -1, signed=False)      # R3 = mag = (x * recip24) >> 24
            # Branchless level-1 RDOQ: if (mag == 1 && |coeff| < thresh1) mag = 0
            self.load(6, PRED + 24 + i)             # R6 = thresh1
            self.subtract_from(6, 5)                # R6 = |coeff| - thresh1 (<0 iff |coeff|<thresh1)
            self.shift(6, 6, -31, signed=True)      # R6 = -1 iff |coeff|<thresh1 else 0
            self.offset(2, 3, -2)                   # R2 = mag - 2 (<0 iff mag<=1)
            self.shift(2, 2, -31, signed=True)      # R2 = -1 iff mag<=1 else 0
            self.bitand(6, 2)                       # R6 = -1 iff (mag<=1 && |coeff|<thresh1)
            self.bitand(6, 3)                       # R6 = 1 iff (mag==1 && |coeff|<thresh1) else 0
            self.subtract_from(6, 3)                # R6 = mag_adj = mag - R6
            # Apply sign: signed_level = mag_adj - 2*(mag_adj & sign_mask)
            self.bitand(4, 6)                       # R4 = mag_adj & sign_mask
            self.shift(4, 4, 1, signed=True)
            self.subtract_from(4, 6)                # R4 = signed_level
            self.store(4, OUTPUT + face_off + i)

            # Dequant: dq = signed_level * step
            self.load(1, PRED + i)
            self.shift(0, 4, -23, signed=False)
            self.mul24(2, 4, 1, high=True)
            self.mul24(3, 0, 1, high=False)
            self.mul24(5, 4, 1, high=False)
            self.add(2, 3)
            self.shift(2, 2, 23, signed=False)
            self.add(5, 2)
            self.store(5, INPUT + face_off + i)

    def _build_inv_row(self, is_adst, face_off=0):
        x = [TEMP + i for i in range(8)]
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.store(0, x[i])
        self.immediate(7, 8192)
        if not is_adst:
            self.idct8_inplace(x)
            order = (0, 4, 2, 6, 1, 5, 3, 7)
            for i in range(8):
                self.load(0, x[order[i]])
                self.store(0, INPUT + face_off + i)
        else:
            self.iadst8_inplace(x)
            order = (7, 3, 1, 5, 2, 6, 4, 0)
            for i in range(8):
                self.load(0, x[order[i]])
                if i & 1:
                    self.subtract_from(0, ZERO)
                self.store(0, INPUT + face_off + i)

    def _build_inv_col_recon(self, is_adst, face_off=0):
        x = [TEMP + i for i in range(8)]
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.store(0, x[i])
        self.immediate(7, 8192)
        if not is_adst:
            self.idct8_inplace(x)
            order = (0, 4, 2, 6, 1, 5, 3, 7)
            neg_odd = False
        else:
            self.iadst8_inplace(x)
            order = (7, 3, 1, 5, 2, 6, 4, 0)
            neg_odd = True
        for i in range(8):
            self.load(0, x[order[i]])
            if neg_odd and (i & 1):
                self.subtract_from(0, ZERO)
            self.offset(0, 0, 16)
            self.shift(0, 0, -5, signed=True)
            self.load(1, INPUT + face_off + 8 + i)
            self.add(0, 1)
            self.offset(1, 0, -255)
            self.absolute(0, 0)
            self.absolute(1, 1)
            self.subtract_from(1, 0)
            self.offset(1, 1, 255)
            self.shift(1, 1, -1, signed=True)
            self.store(1, OUTPUT + face_off + 8 + i)

    def build_fdct8_row(self):          self._build_fwd_row(False, 0)
    def build_fadst8_row(self):         self._build_fwd_row(True, 0)
    def build_fdct8_col_q_dq(self):     self._build_fwd_col_q_dq(False, 0)
    def build_fadst8_col_q_dq(self):    self._build_fwd_col_q_dq(True, 0)
    def build_idct8_row(self):          self._build_inv_row(False, 0)
    def build_iadst8_row(self):         self._build_inv_row(True, 0)
    def build_idct8_col_recon(self):    self._build_inv_col_recon(False, 0)
    def build_iadst8_col_recon(self):   self._build_inv_col_recon(True, 0)
    def build_fdct8_row_f2(self):       self._build_fwd_row(False, 16)
    def build_fdct8_col_q_dq_f2(self):  self._build_fwd_col_q_dq(False, 16)
    def build_idct8_row_f2(self):       self._build_inv_row(False, 16)
    def build_idct8_col_recon_f2(self): self._build_inv_col_recon(False, 16)


@lru_cache(maxsize=None)
def program_image():
    """Return packed SFPU instruction image with 12 directory entries (0..7 Face 0, 8..11 Face 2 DCT)."""
    builders = (
        Vp9V3SFPU.build_fdct8_row,
        Vp9V3SFPU.build_fadst8_row,
        Vp9V3SFPU.build_fdct8_col_q_dq,
        Vp9V3SFPU.build_fadst8_col_q_dq,
        Vp9V3SFPU.build_idct8_row,
        Vp9V3SFPU.build_iadst8_row,
        Vp9V3SFPU.build_idct8_col_recon,
        Vp9V3SFPU.build_iadst8_col_recon,
        Vp9V3SFPU.build_fdct8_row_f2,
        Vp9V3SFPU.build_fdct8_col_q_dq_f2,
        Vp9V3SFPU.build_idct8_row_f2,
        Vp9V3SFPU.build_idct8_col_recon_f2,
    )
    image = [0] * (2 * len(builders))
    for idx, fn in enumerate(builders):
        prog = Vp9V3SFPU()
        fn(prog)
        image[2 * idx] = len(image)
        image[2 * idx + 1] = len(prog.words)
        image.extend(prog.words)
    check_directory(image, 0, len(builders))
    return image
