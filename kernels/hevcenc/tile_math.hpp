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

    const volatile int32_t *run_op(Operation op) const {
        cb_push_back(0, 1);
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) =
            unsigned(op) | (1u << 8);
        cb_push_back(control_cb, 1);
        cb_wait_front(result_cb, 1);
        invalidate_l1_cache();
        return reinterpret_cast<const volatile int32_t *>(get_read_ptr(result_cb));
    }

    void release_result() const { cb_pop_front(result_cb, 1); }

    // Unbatchable single 4x4 intra block: exact H.265 4x4 DST/DCT avoids 1-lane TRISC handshake.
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

    // 8-wide SFPU batch for all 8 chroma 4x4 blocks (4 U + 4 V) of a 16x16 CTU in 2 dispatches.
    void tx_quant_inv_4x4_batch8(const int16_t res[8][16], int16_t lv[8][16], int16_t rec[8][16],
                                 unsigned nz[8], int qp, bool is_inter = false) const {
        int32_t *t0 = reserve_input();
        for (unsigned k = 0; k < 8; ++k)
            for (unsigned i = 0; i < 16; ++i)
                t0[lane_offset(i, k)] = int32_t(res[k][i]);
        const auto *out = run_op(op_fwd_dct4);

        const int q_div = qp / 6;
        const int q_rem = qp % 6;
        const int qbits = 19 + q_div;
        const int qoff = (is_inter ? 85 : 171) << (qbits - 9);
        const int qs = fwd_scale[q_rem];
        const int ds = 16 * inv_scale[q_rem];
        int32_t deq[8][16];
        unsigned any_nz = 0;
        for (unsigned k = 0; k < 8; ++k) {
            unsigned cnz = 0;
            for (unsigned i = 0; i < 16; ++i) {
                const int l = hevc_quant_32(int(out[lane_offset(i, k)]), qs, qoff, qbits);
                lv[k][i] = int16_t(l);
                if (l != 0) {
                    ++cnz;
                    deq[k][i] = hevc_dequant_4x4(l, ds, q_div);
                } else {
                    deq[k][i] = 0;
                }
            }
            nz[k] = cnz;
            any_nz |= cnz;
        }
        release_result();

        if (!any_nz) {
            for (unsigned k = 0; k < 8; ++k)
                for (unsigned i = 0; i < 16; ++i) rec[k][i] = 0;
            return;
        }
        int32_t *t1 = reserve_input();
        for (unsigned k = 0; k < 8; ++k)
            for (unsigned i = 0; i < 16; ++i)
                t1[lane_offset(i, k)] = deq[k][i];
        const auto *iout = run_op(op_inv_dct4);
        for (unsigned k = 0; k < 8; ++k) {
            if (nz[k]) {
                for (unsigned i = 0; i < 16; ++i)
                    rec[k][i] = int16_t(iout[lane_offset(i, k)]);
            } else {
                for (unsigned i = 0; i < 16; ++i) rec[k][i] = 0;
            }
        }
        release_result();
    }

    // 32-wide full-utilization SFPU batch for all 4x 8x8 luma blocks of a 16x16 CTU (4x8 = 32 lanes!).
    void tx_quant_inv_8x8_quad(const int16_t res[4][64], int16_t lv[4][64], int16_t rec[4][64],
                               unsigned nz[4], int qp, bool is_inter = false) const {
        int32_t *t0 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned c = 0; c < 8; ++c)
                    t0[lane_offset(c, lbase + r)] = int32_t(res[q][r * 8 + c]);
        }
        const auto *o0 = run_op(op_fwd_dct8_h);
        int32_t tmp[4][64];
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned c = 0; c < 8; ++c)
                    tmp[q][r * 8 + c] = o0[lane_offset(c, lbase + r)];
        }
        release_result();

        int32_t *t1 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned c = 0; c < 8; ++c)
                    t1[lane_offset(r, lbase + c)] = tmp[q][r * 8 + c];
        }
        const auto *o1 = run_op(op_fwd_dct8_v);

        const int q_div = qp / 6;
        const int q_rem = qp % 6;
        const int qbits = 18 + q_div;
        const int qoff = (is_inter ? 85 : 171) << (qbits - 9);
        const int qs = fwd_scale[q_rem];
        const int ds = 16 * inv_scale[q_rem];
        int32_t deq[4][64];
        unsigned any_nz = 0;
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            unsigned cnz = 0;
            for (unsigned r = 0; r < 8; ++r) {
                for (unsigned c = 0; c < 8; ++c) {
                    const int l = hevc_quant_32(int(o1[lane_offset(r, lbase + c)]), qs, qoff, qbits);
                    lv[q][r * 8 + c] = int16_t(l);
                    if (l != 0) {
                        ++cnz;
                        deq[q][r * 8 + c] = hevc_dequant_8x8(l, ds, q_div);
                    } else {
                        deq[q][r * 8 + c] = 0;
                    }
                }
            }
            nz[q] = cnz;
            any_nz |= cnz;
        }
        release_result();

        if (!any_nz) {
            for (unsigned q = 0; q < 4; ++q)
                for (unsigned i = 0; i < 64; ++i) rec[q][i] = 0;
            return;
        }
        int32_t *t2 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned c = 0; c < 8; ++c)
                    t2[lane_offset(r, lbase + c)] = deq[q][r * 8 + c];
        }
        const auto *o2 = run_op(op_inv_dct8_v);
        int32_t itmp[4][64];
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned c = 0; c < 8; ++c)
                    itmp[q][r * 8 + c] = o2[lane_offset(r, lbase + c)];
        }
        release_result();

        int32_t *t3 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned c = 0; c < 8; ++c)
                    t3[lane_offset(c, lbase + r)] = itmp[q][r * 8 + c];
        }
        const auto *o3 = run_op(op_inv_dct8_h);
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned lbase = q * 8;
            if (nz[q]) {
                for (unsigned r = 0; r < 8; ++r)
                    for (unsigned c = 0; c < 8; ++c)
                        rec[q][r * 8 + c] = int16_t(o3[lane_offset(c, lbase + r)]);
            } else {
                for (unsigned i = 0; i < 64; ++i) rec[q][i] = 0;
            }
        }
        release_result();
    }

    // Unbatchable single 8x8 intra block: exact 32-bit butterfly avoids 4x 8-lane TRISC handshakes.
    unsigned tx_quant_inv_8x8(const int16_t *res, int16_t *level, int16_t *rec_res,
                              int qp, bool is_inter = false) const {
        ScalarMath sm;
        return sm.tx_quant_inv_8x8(res, level, rec_res, qp, is_inter);
    }

    void finish() const {
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) = cmd_finish;
        cb_push_back(control_cb, 1);
    }
};

}  // namespace hevcenc
