# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build 4-pass fused 2D 8x8 VP9 DCT/ADST + quant + dequant + IDCT/IADST + recon SFPU images.

Processes up to 8 complete 8x8 blocks in parallel in ONE CB handshake using in-DST transpose_dest:
- Entries 0..7: Face 0 (up to 4 blocks, any DCT/ADST combination)
- Entries 8..11: Face 2 (up to 4 additional DCT/DCT blocks when command bit 2 is set)
"""
from functools import lru_cache

from ..sfpu_schedule import InstructionStream, check_directory

INPUT, PRED, OUTPUT, TEMP = 0, 32, 64, 96
ZERO = 9  # Hardware LREG containing zero.


class Vp9A2SFPU(InstructionStream):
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

    def round14(self, reg):
        self.add(reg, 7)  # R7 holds 8192.
        self.shift(reg, reg, -14, signed=True)

    def bfly(self, va, vb, r14=False):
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

    def rot45(self, va, vb, dst_sum, dst_diff, r14=True):
        """dst_sum = r((va+vb)*11585), dst_diff = r((va-vb)*11585) with shared 11585 constant."""
        self.load(0, va)
        self.load(5, vb)
        self.move(6, 5)
        self.subtract_from(6, 0)  # R6 = va - vb
        self.add(0, 5)            # R0 = va + vb
        self.immediate(1, 11585)
        self.shift(4, 0, -23, signed=False)
        self._mul_r0_r1(5)
        if r14:
            self.round14(5)
        self.store(5, dst_sum)
        self.move(0, 6)
        self.shift(4, 0, -23, signed=False)
        self._mul_r0_r1(5)
        if r14:
            self.round14(5)
        self.store(5, dst_diff)

    def rot_general(self, va, vb, ca, cb, dst_add, dst_sub, r14=True):
        """dst_add = r(va*cb + vb*ca), dst_sub = r(va*ca - vb*cb), alias-safe with hoisted operands."""
        t_tmp = TEMP + 16
        self.load(0, va)
        self.shift(4, 0, -23, signed=False)
        self.immediate(1, ca)
        self._mul_r0_r1(5)
        self.store(5, t_tmp)
        self.immediate(1, cb)
        self._mul_r0_r1(6)  # R6 = va * cb
        self.load(0, vb)
        self.shift(4, 0, -23, signed=False)
        self._mul_r0_r1(5)  # R1 still holds cb -> R5 = vb * cb
        self.load(2, t_tmp)
        self.subtract_from(5, 2)  # R5 = va*ca - vb*cb
        if r14:
            self.round14(5)
        self.store(5, dst_sub)
        self.immediate(1, ca)
        self._mul_r0_r1(5)  # R0=vb, R4=vb>>23 -> R5 = vb * ca
        self.add(6, 5)      # R6 = va*cb + vb*ca
        if r14:
            self.round14(6)
        self.store(6, dst_add)

    def fdct8_inplace(self, x):
        self.bfly(x[6], x[1])
        self.bfly(x[2], x[5])
        self.bfly(x[4], x[3])
        self.bfly(x[0], x[7])
        self.rot45(x[3], x[5], x[3], x[5], r14=True)
        self.bfly(x[7], x[3])
        self.bfly(x[1], x[5])
        self.rot_general(x[3], x[5], 13623, 9102, x[5], x[3], r14=True)
        self.rot_general(x[7], x[1], 3196, 16069, x[1], x[7], r14=True)
        self.bfly(x[4], x[2])
        self.bfly(x[0], x[6])
        self.rot_general(x[6], x[2], 6270, 15137, x[2], x[6], r14=True)
        self.rot45(x[0], x[4], x[0], x[4], r14=True)

    def idct8_inplace(self, x):
        self.rot45(x[0], x[4], x[0], x[4], r14=True)
        self.rot_general(x[2], x[6], 6270, 15137, x[6], x[2], r14=True)
        self.bfly(x[0], x[6])
        self.bfly(x[4], x[2])
        self.rot_general(x[1], x[7], 3196, 16069, x[7], x[1], r14=True)
        self.rot_general(x[5], x[3], 13623, 9102, x[3], x[5], r14=True)
        self.bfly(x[1], x[5])
        self.bfly(x[7], x[3])
        self.rot45(x[3], x[5], x[3], x[5], r14=True)
        self.bfly(x[0], x[7])
        self.bfly(x[4], x[3])
        self.bfly(x[2], x[5])
        self.bfly(x[6], x[1])

    def fadst8_inplace(self, x):
        self.rot45(x[1], x[6], x[1], x[6], r14=True)
        self.rot45(x[5], x[2], x[5], x[2], r14=True)
        self.bfly(x[0], x[2])
        self.bfly(x[4], x[6])
        self.bfly(x[7], x[5])
        self.bfly(x[3], x[1])
        self.rot_general(x[6], x[1], 15137, 6270, x[6], x[1], r14=True)
        self.rot_general(x[3], x[4], 6270, 15137, x[3], x[4], r14=True)
        self.bfly(x[2], x[6])
        self.bfly(x[5], x[1])
        self.bfly(x[0], x[4])
        self.bfly(x[7], x[3])
        self.rot_general(x[1], x[6], 15679, 4756, x[1], x[6], r14=True)
        self.rot_general(x[3], x[4], 12665, 10394, x[3], x[4], r14=True)
        self.rot_general(x[5], x[2], 7723, 14449, x[5], x[2], r14=True)
        self.rot_general(x[7], x[0], 1606, 16305, x[7], x[0], r14=True)

    def iadst8_inplace(self, x):
        self.rot_general(x[7], x[0], 1606, 16305, x[7], x[0], r14=False)
        self.rot_general(x[5], x[2], 7723, 14449, x[5], x[2], r14=False)
        self.rot_general(x[3], x[4], 12665, 10394, x[3], x[4], r14=False)
        self.rot_general(x[1], x[6], 15679, 4756, x[1], x[6], r14=False)
        self.bfly(x[7], x[3], r14=True)
        self.bfly(x[0], x[4], r14=True)
        self.bfly(x[5], x[1], r14=True)
        self.bfly(x[2], x[6], r14=True)
        self.rot_general(x[3], x[4], 6270, 15137, x[3], x[4], r14=False)
        self.rot_general(x[6], x[1], 15137, 6270, x[6], x[1], r14=False)
        self.bfly(x[3], x[1], r14=True)
        self.bfly(x[7], x[5], r14=False)
        self.bfly(x[4], x[6], r14=True)
        self.bfly(x[0], x[2], r14=False)
        self.rot45(x[5], x[2], x[5], x[2], r14=True)
        self.rot45(x[1], x[6], x[1], x[6], r14=True)

    def _build_fwd_row(self, is_adst, face_off=0):
        x = [TEMP + i for i in range(8)]
        perm = (7, 3, 1, 5, 2, 6, 4, 0) if is_adst else (0, 4, 2, 6, 1, 5, 3, 7)
        for i in range(8):
            self.load(0, INPUT + face_off + i)
            self.load(1, INPUT + face_off + 8 + i)
            self.subtract_from(1, 0)
            self.shift(1, 1, 3, signed=True)
            if is_adst and (i & 1):
                self.subtract_from(1, ZERO)
            self.store(1, x[perm[i]])
        self.immediate(7, 8192)
        if is_adst:
            self.fadst8_inplace(x)
        else:
            self.fdct8_inplace(x)
        for i in range(8):
            self.load(0, x[i])
            self.offset(0, 0, 2)
            self.shift(0, 0, -2, signed=True)
            self.store(0, INPUT + face_off + i)

    def _build_fwd_col_q_dq(self, is_adst, face_off=0):
        if not is_adst:
            perm_inv = (0, 4, 2, 6, 1, 5, 3, 7)
            x = [INPUT + face_off + perm_inv[i] for i in range(8)]
            self.immediate(7, 8192)
            self.fdct8_inplace(x)
            dq_dst = [TEMP + i for i in range(8)]
        else:
            x = [TEMP + i for i in range(8)]
            perm = (7, 3, 1, 5, 2, 6, 4, 0)
            for i in range(8):
                self.load(0, INPUT + face_off + i)
                if i & 1:
                    self.subtract_from(0, ZERO)
                self.store(0, x[perm[i]])
            self.immediate(7, 8192)
            self.fadst8_inplace(x)
            dq_dst = [INPUT + face_off + i for i in range(8)]

        for i in range(8):
            self.load(0, x[i])
            self.absolute(5, 0)
            self.load(2, PRED + 8 + i)
            self.move(1, 5)
            self.add(1, 2)
            self.load(2, PRED + 16 + i)
            self.mul24(3, 1, 2, high=True)
            self.shift(4, 0, -31, signed=True)
            self.load(1, PRED + i)
            self.shift(3, 3, -1, signed=False)
            self.load(6, PRED + 24 + i)
            self.subtract_from(6, 5)
            self.shift(6, 6, -31, signed=True)
            self.offset(2, 3, -2)
            self.shift(2, 2, -31, signed=True)
            self.bitand(6, 2)
            self.bitand(6, 3)
            self.subtract_from(6, 3)           # R6 = mag_adj
            self.mul24(5, 6, 1, high=False)    # R5 = mag_adj * step (< 2^23)
            self.move(2, 4)
            self.bitand(2, 6)
            self.shift(2, 2, 1, signed=True)
            self.subtract_from(2, 6)           # R2 = signed_level
            self.store(2, OUTPUT + face_off + i)
            self.bitand(4, 5)
            self.shift(4, 4, 1, signed=True)
            self.subtract_from(4, 5)           # R4 = dq
            self.store(4, dq_dst[i])
        if not is_adst:
            for i in range(8):
                self.load(0, dq_dst[i])
                self.store(0, INPUT + face_off + i)

    def _build_inv_row(self, is_adst, face_off=0):
        x = [INPUT + face_off + i for i in range(8)]
        self.immediate(7, 8192)
        if not is_adst:
            self.idct8_inplace(x)
            # Permute (0,4,2,6,1,5,3,7) in-place via two disjoint swaps: 1<->4, 3<->6.
            self.load(0, x[1]); self.load(1, x[4]); self.store(0, x[4]); self.store(1, x[1])
            self.load(0, x[3]); self.load(1, x[6]); self.store(0, x[6]); self.store(1, x[3])
        else:
            self.iadst8_inplace(x)
            order = (7, 3, 1, 5, 2, 6, 4, 0)
            for i in range(8):
                self.load(0, x[order[i]])
                if i & 1:
                    self.subtract_from(0, ZERO)
                self.store(0, TEMP + i)
            for i in range(8):
                self.load(0, TEMP + i)
                self.store(0, INPUT + face_off + i)

    def _build_inv_col_recon(self, is_adst, face_off=0):
        x = [INPUT + face_off + i for i in range(8)]
        self.immediate(7, 8192)
        if not is_adst:
            self.idct8_inplace(x)
            order = (0, 4, 2, 6, 1, 5, 3, 7)
        else:
            self.iadst8_inplace(x)
            order = (7, 3, 1, 5, 2, 6, 4, 0)
        for i in range(8):
            self.load(0, x[order[i]])
            if is_adst and (i & 1):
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

    def build_fdct8_row(self):        self._build_fwd_row(False, 0)
    def build_fadst8_row(self):       self._build_fwd_row(True, 0)
    def build_fdct8_col_q_dq(self):   self._build_fwd_col_q_dq(False, 0)
    def build_fadst8_col_q_dq(self):  self._build_fwd_col_q_dq(True, 0)
    def build_idct8_row(self):        self._build_inv_row(False, 0)
    def build_iadst8_row(self):       self._build_inv_row(True, 0)
    def build_idct8_col_recon(self):  self._build_inv_col_recon(False, 0)
    def build_iadst8_col_recon(self): self._build_inv_col_recon(True, 0)
    def build_fdct8_row_f2(self):       self._build_fwd_row(False, 16)
    def build_fdct8_col_q_dq_f2(self):  self._build_fwd_col_q_dq(False, 16)
    def build_idct8_row_f2(self):       self._build_inv_row(False, 16)
    def build_idct8_col_recon_f2(self): self._build_inv_col_recon(False, 16)


@lru_cache(maxsize=None)
def program_image():
    """Return packed SFPU instruction image with 12 directory entries (0..7 Face 0, 8..11 Face 2)."""
    builders = (
        Vp9A2SFPU.build_fdct8_row,
        Vp9A2SFPU.build_fadst8_row,
        Vp9A2SFPU.build_fdct8_col_q_dq,
        Vp9A2SFPU.build_fadst8_col_q_dq,
        Vp9A2SFPU.build_idct8_row,
        Vp9A2SFPU.build_iadst8_row,
        Vp9A2SFPU.build_idct8_col_recon,
        Vp9A2SFPU.build_iadst8_col_recon,
        Vp9A2SFPU.build_fdct8_row_f2,
        Vp9A2SFPU.build_fdct8_col_q_dq_f2,
        Vp9A2SFPU.build_idct8_row_f2,
        Vp9A2SFPU.build_idct8_col_recon_f2,
    )
    image = [0] * (2 * len(builders))
    for idx, fn in enumerate(builders):
        prog = Vp9A2SFPU()
        fn(prog)
        image[2 * idx] = len(image)
        image[2 * idx + 1] = len(prog.words)
        image.extend(prog.words)
    check_directory(image, 0, len(builders))
    return image
