// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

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

    // 8-wide SFPU batch for 8 chroma 4x4 blocks with literal lane offsets + DC-only skip-inv-SFPU!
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
        const int qoff = (is_inter ? 85 : 171) << (qbits - 9);
        const int qs = fwd_scale[q_rem];
        const int ds = 16 * inv_scale[q_rem];
        int32_t deq[8][16];
        unsigned any_nz = 0, any_ac = 0;
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned lb = k * 2;
            int16_t *__restrict__ lk = lv[k];
            int32_t *__restrict__ dk = deq[k];
            unsigned cnz = 0;
            for (unsigned i = 0; i < 16; ++i) {
                const int l = hevc_quant_32(int(out[voff16[i] + lb]), qs, qoff, qbits);
                lk[i] = int16_t(l);
                if (l != 0) {
                    ++cnz;
                    if (i != 0) any_ac = 1;
                    dk[i] = hevc_dequant_4x4(l, ds, q_div);
                } else {
                    dk[i] = 0;
                }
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

    // 32-wide SFPU batch for 4x 8x8 luma blocks: zero-copy direct transpose + DC-only skip-inv-SFPU!
    void tx_quant_inv_8x8_quad(const int16_t res[4][64], int16_t lv[4][64], int16_t rec[4][64],
                               unsigned nz[4], int qp, bool is_inter = false) const {
        static constexpr uint16_t coff8[8] = {0, 1, 64, 65, 128, 129, 192, 193};
        int32_t *__restrict__ t0 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned qb = q * 16;
            const int16_t *__restrict__ rq = res[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned lb = qb + r * 2;
                const int16_t *__restrict__ rr = rq + r * 8;
                t0[lb + 0] = rr[0];   t0[lb + 1] = rr[1];
                t0[lb + 64] = rr[2];  t0[lb + 65] = rr[3];
                t0[lb + 128] = rr[4]; t0[lb + 129] = rr[5];
                t0[lb + 192] = rr[6]; t0[lb + 193] = rr[7];
            }
        }
        const int32_t *__restrict__ o0 = run_op(op_fwd_dct8_h);
        // Zero-copy direct transpose o0 -> t1 (eliminates 1 KB tmp[4][64] stack & 512 loads/stores!)
        int32_t *__restrict__ t1 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned qb = q * 16;
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned lb_r = qb + r * 2;
                const unsigned co_r = coff8[r];
                t1[co_r + qb + 0]  = o0[lb_r + 0];
                t1[co_r + qb + 2]  = o0[lb_r + 1];
                t1[co_r + qb + 4]  = o0[lb_r + 64];
                t1[co_r + qb + 6]  = o0[lb_r + 65];
                t1[co_r + qb + 8]  = o0[lb_r + 128];
                t1[co_r + qb + 10] = o0[lb_r + 129];
                t1[co_r + qb + 12] = o0[lb_r + 192];
                t1[co_r + qb + 14] = o0[lb_r + 193];
            }
        }
        release_result();
        const int32_t *__restrict__ o1 = run_op(op_fwd_dct8_v);

        const int q_div = qp / 6;
        const int q_rem = qp % 6;
        const int qbits = 18 + q_div;
        const int qoff = (is_inter ? 85 : 171) << (qbits - 9);
        const int qs = fwd_scale[q_rem];
        const int ds = 16 * inv_scale[q_rem];
        int32_t deq[4][64];
        unsigned any_nz = 0, any_ac = 0;
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned qb = q * 16;
            int16_t *__restrict__ lq = lv[q];
            int32_t *__restrict__ dq = deq[q];
            unsigned cnz = 0;
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned co_r = coff8[r] + qb;
                for (unsigned c = 0; c < 8; ++c) {
                    const int l = hevc_quant_32(int(o1[co_r + c * 2]), qs, qoff, qbits);
                    lq[r * 8 + c] = int16_t(l);
                    if (l != 0) {
                        ++cnz;
                        if (r != 0 || c != 0) any_ac = 1;
                        dq[r * 8 + c] = hevc_dequant_8x8(l, ds, q_div);
                    } else {
                        dq[r * 8 + c] = 0;
                    }
                }
            }
            nz[q] = cnz;
            any_nz |= cnz;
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
            const unsigned qb = q * 16;
            const int32_t *__restrict__ dq = deq[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned co_r = coff8[r] + qb;
                const int32_t *__restrict__ dr = dq + r * 8;
                t2[co_r + 0] = dr[0];  t2[co_r + 2] = dr[1];
                t2[co_r + 4] = dr[2];  t2[co_r + 6] = dr[3];
                t2[co_r + 8] = dr[4];  t2[co_r + 10] = dr[5];
                t2[co_r + 12] = dr[6]; t2[co_r + 14] = dr[7];
            }
        }
        const int32_t *__restrict__ o2 = run_op(op_inv_dct8_v);
        int32_t *__restrict__ t3 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned qb = q * 16;
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned lb_r = qb + r * 2;
                const unsigned co_r = coff8[r] + qb;
                t3[lb_r + 0]   = o2[co_r + 0];
                t3[lb_r + 1]   = o2[co_r + 2];
                t3[lb_r + 64]  = o2[co_r + 4];
                t3[lb_r + 65]  = o2[co_r + 6];
                t3[lb_r + 128] = o2[co_r + 8];
                t3[lb_r + 129] = o2[co_r + 10];
                t3[lb_r + 192] = o2[co_r + 12];
                t3[lb_r + 193] = o2[co_r + 14];
            }
        }
        release_result();
        const int32_t *__restrict__ o3 = run_op(op_inv_dct8_h);
        for (unsigned q = 0; q < 4; ++q) {
            if (nz[q]) {
                const unsigned qb = q * 16;
                int16_t *__restrict__ rcq = rec[q];
                for (unsigned r = 0; r < 8; ++r) {
                    const unsigned lb = qb + r * 2;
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
