// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_pixels.hpp"
#include "tile_layout.hpp"

namespace hevcenc {

struct TileMath {
    int32_t *reserve_input() const {
        cb_reserve_back(0, 1);
        return reinterpret_cast<int32_t *>(get_write_ptr(0));
    }

    const int32_t *run_op(Operation op) const {
        asm volatile("fence" ::: "memory");
        cb_push_back(0, 1);
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) =
            unsigned(op) | (1u << 8);
        asm volatile("fence" ::: "memory");
        cb_push_back(control_cb, 1);
        cb_wait_front(result_cb, 1);
        invalidate_l1_cache();
        return reinterpret_cast<const int32_t *>(get_read_ptr(result_cb));
    }

    void release_result() const { cb_pop_front(result_cb, 1); }

    unsigned tx_quant_inv_4x4(const int16_t *res, int16_t *level, int16_t *rec_res,
                              int qp, bool is_dst, bool is_inter = false) const {
        ScalarMath sm;
        return sm.tx_quant_inv_4x4(res, level, rec_res, qp, is_dst, is_inter);
    }

    void tx_quant_inv_4x4_pair(const int16_t *res0, int16_t *lv0, int16_t *rec0, unsigned &nz0,
                               const int16_t *res1, int16_t *lv1, int16_t *rec1, unsigned &nz1,
                               int qp, bool is_inter = false) const {
        ScalarMath sm;
        nz0 = sm.tx_quant_inv_4x4(res0, lv0, rec0, qp, false, is_inter);
        nz1 = sm.tx_quant_inv_4x4(res1, lv1, rec1, qp, false, is_inter);
    }

    // 8-wide SFPU batch for 8 chroma 4x4 blocks with literal lane offsets and DC-only inverse shortcut.
    __attribute__((noinline))
    void tx_quant_inv_4x4_batch8(const int16_t res[8][16], int16_t lv[8][16], int16_t rec[8][16],
                                 unsigned nz[8], int qp, bool is_inter = false) const {
        static constexpr uint16_t voff16[16] = {
            0, 1, 64, 65, 128, 129, 192, 193,
            256, 257, 320, 321, 384, 385, 448, 449
        };
        int32_t *__restrict__ t0 = reserve_input();
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned lb = k * 2;
            const int16_t *__restrict__ rk = res[k];
            for (unsigned i = 0; i < 16; ++i) t0[voff16[i] + lb] = int32_t(rk[i]);
        }
        const int32_t *__restrict__ out = run_op(op_fwd_dct4);

        const int q_div = qp / 6;
        const int q_rem = qp % 6;
        const int qbits = 19 + q_div;
        const int qoff = (is_inter ? 145 : 171) << (qbits - 9);
        const int qs = fwd_scale[q_rem];
        const int ds = 16 * inv_scale[q_rem];
        const uint32_t ac_min = ((1u << qbits) - uint32_t(qoff) + uint32_t(qs) - 1u) / uint32_t(qs);
        const int ac_bias = int(ac_min) - 1;
        const uint32_t ac_span = uint32_t(ac_bias) << 1;
        int32_t deq[8][16];
        unsigned any_nz = 0, any_ac = 0;
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned lb = k * 2;
            int16_t *__restrict__ lk = lv[k];
            int32_t *__restrict__ dk = deq[k];
            unsigned cnz = 0;
            for (unsigned i = 0; i < 16; ++i) {
                const int cv = int(out[voff16[i] + lb]);
                if (uint32_t(cv + ac_bias) <= ac_span) {
                    lk[i] = 0;
                    dk[i] = 0;
                    continue;
                }
                const int l = hevc_quant_32(cv, qs, qoff, qbits);
                lk[i] = int16_t(l);
                ++cnz;
                if (i != 0) any_ac = 1;
                dk[i] = hevc_dequant_4x4(l, ds, q_div);
            }
            nz[k] = cnz;
            any_nz |= cnz;
        }
        release_result();

        if (!any_nz) return;
        if (!any_ac) {
            for (unsigned k = 0; k < 8; ++k) {
                if (nz[k]) {
                    const int v0 = clip_s16((deq[k][0] * 64 + 64) >> 7);
                    const int16_t ov = clip_s16((v0 * 64 + 2048) >> 12);
                    for (unsigned i = 0; i < 16; ++i) rec[k][i] = ov;
                }
            }
            return;
        }
        int32_t *__restrict__ t1 = reserve_input();
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned lb = k * 2;
            const int32_t *__restrict__ dk = deq[k];
            for (unsigned i = 0; i < 16; ++i) t1[voff16[i] + lb] = dk[i];
        }
        const int32_t *__restrict__ iout = run_op(op_inv_dct4);
        for (unsigned k = 0; k < 8; ++k) {
            if (nz[k]) {
                const unsigned lb = k * 2;
                int16_t *__restrict__ rck = rec[k];
                for (unsigned i = 0; i < 16; ++i) rck[i] = int16_t(iout[voff16[i] + lb]);
            }
        }
        release_result();
    }

    // 32-wide SFPU batch for 4x 8x8 luma blocks using in-DST hardware transpose_dest (2 handshakes, 0 RV32 transposes).
    __attribute__((noinline))
    void tx_quant_inv_8x8_quad(const int16_t res[4][64], int16_t lv[4][64], int16_t rec[4][64],
                               unsigned nz[4], int qp, bool is_inter = false,
                               unsigned active_mask = 0xfu) const {
        if (!active_mask) {
            nz[0] = nz[1] = nz[2] = nz[3] = 0;
            return;
        }
        static constexpr uint16_t coff8[8] = {0, 1, 64, 65, 128, 129, 192, 193};
        // Four 8-row lane groups invariant under 16x16 face transpose (G0->G0, G1<->G2, G3->G3).
        static constexpr uint16_t g0_lb[8] = {0, 16, 4, 20, 8, 24, 12, 28};
        static constexpr uint16_t gb_in[4] = {0, 32, 2, 34};
        static constexpr uint16_t gb_out[4] = {0, 2, 32, 34};

        int32_t *__restrict__ t0 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            if (!(active_mask & (1u << q))) continue;
            const unsigned qb = gb_in[q];
            const int16_t *__restrict__ rq = res[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned lb = qb + g0_lb[r];
                const int16_t *__restrict__ rr = rq + r * 8;
                t0[lb + 0] = rr[0];   t0[lb + 1] = rr[1];
                t0[lb + 64] = rr[2];  t0[lb + 65] = rr[3];
                t0[lb + 128] = rr[4]; t0[lb + 129] = rr[5];
                t0[lb + 192] = rr[6]; t0[lb + 193] = rr[7];
            }
        }
        const int32_t *__restrict__ o1 = run_op(op_fwd_dct8_2d);

        int32_t deq[4][64];
        int coeff_q[64];
        unsigned any_nz = 0, any_ac = 0;
        for (unsigned q = 0; q < 4; ++q) {
            if (!(active_mask & (1u << q))) {
                nz[q] = 0;
                continue;
            }
            const unsigned qb = gb_out[q];
            int16_t *__restrict__ lq = lv[q];
            int32_t *__restrict__ dq = deq[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned co_r = coff8[r] + qb;
                int *__restrict__ cr = coeff_q + r * 8;
                cr[0] = int(o1[co_r + 0]);  cr[1] = int(o1[co_r + 16]);
                cr[2] = int(o1[co_r + 4]);  cr[3] = int(o1[co_r + 20]);
                cr[4] = int(o1[co_r + 8]);  cr[5] = int(o1[co_r + 24]);
                cr[6] = int(o1[co_r + 12]); cr[7] = int(o1[co_r + 28]);
            }
            const unsigned cnz = hevc_rdoq_quant_dequant(coeff_q, lq, dq, 8, qp, is_inter, true, false);
            nz[q] = cnz;
            any_nz |= cnz;
            if (cnz > 1 || (cnz == 1 && lq[0] == 0))
                any_ac = 1;
        }
        release_result();

        if (!any_nz) return;
        if (!any_ac) {
            for (unsigned q = 0; q < 4; ++q) {
                if (nz[q]) {
                    const int v0 = clip_s16((deq[q][0] * 64 + 64) >> 7);
                    const int16_t ov = clip_s16((v0 * 64 + 2048) >> 12);
                    for (unsigned i = 0; i < 64; ++i) rec[q][i] = ov;
                }
            }
            return;
        }

        int32_t *__restrict__ t2 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            if (!nz[q]) continue;
            const unsigned qb = gb_in[q];
            const int32_t *__restrict__ dq = deq[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned co_r = coff8[r] + qb;
                const int32_t *__restrict__ dr = dq + r * 8;
                t2[co_r + 0]  = dr[0]; t2[co_r + 16] = dr[1];
                t2[co_r + 4]  = dr[2]; t2[co_r + 20] = dr[3];
                t2[co_r + 8]  = dr[4]; t2[co_r + 24] = dr[5];
                t2[co_r + 12] = dr[6]; t2[co_r + 28] = dr[7];
            }
        }
        const int32_t *__restrict__ o3 = run_op(op_inv_dct8_2d);
        for (unsigned q = 0; q < 4; ++q) {
            if (nz[q]) {
                const unsigned qb = gb_out[q];
                int16_t *__restrict__ rcq = rec[q];
                for (unsigned r = 0; r < 8; ++r) {
                    const unsigned lb = qb + g0_lb[r];
                    int16_t *__restrict__ dr = rcq + r * 8;
                    dr[0] = int16_t(o3[lb + 0]);   dr[1] = int16_t(o3[lb + 1]);
                    dr[2] = int16_t(o3[lb + 64]);  dr[3] = int16_t(o3[lb + 65]);
                    dr[4] = int16_t(o3[lb + 128]); dr[5] = int16_t(o3[lb + 129]);
                    dr[6] = int16_t(o3[lb + 192]); dr[7] = int16_t(o3[lb + 193]);
                }
            }
        }
        release_result();
    }

    unsigned tx_quant_inv_8x8(const int16_t *res, int16_t *level, int16_t *rec_res,
                              int qp, bool is_inter = false) const {
        ScalarMath sm;
        return sm.tx_quant_inv_8x8(res, level, rec_res, qp, is_inter);
    }

    void finish() const {
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) = cmd_finish;
        asm volatile("fence" ::: "memory");
        cb_push_back(control_cb, 1);
    }
};

}  // namespace hevcenc
