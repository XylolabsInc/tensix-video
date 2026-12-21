// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_pixels.hpp"
#include "tile_layout.hpp"

namespace hevcenc {

struct TileMath {
    mutable ScalarMath scalar{};

    const HevcRdoqParams &rdoq8_params(int qp, bool is_inter) const {
        return scalar.rdoq8_params(qp, is_inter);
    }
    uint32_t chroma_inter_ac_min(int qpc) const {
        return scalar.chroma_inter_ac_min(qpc);
    }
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
        return scalar.tx_quant_inv_4x4(res, level, rec_res, qp, is_dst, is_inter);
    }

    void tx_quant_inv_4x4_pair(const int16_t *res0, int16_t *lv0, int16_t *rec0, unsigned &nz0,
                               const int16_t *res1, int16_t *lv1, int16_t *rec1, unsigned &nz1,
                               int qp, bool is_inter = false) const {
        nz0 = scalar.tx_quant_inv_4x4(res0, lv0, rec0, qp, false, is_inter);
        nz1 = scalar.tx_quant_inv_4x4(res1, lv1, rec1, qp, false, is_inter);
    }

    // 1-handshake fused 8-wide SFPU batch for 8 chroma 4x4 blocks (fwd DCT4 + deadzone Q/DQ + inv DCT4).
    __attribute__((noinline, HEVC_SLICE_OPT))
    void tx_quant_inv_4x4_batch8(const int16_t res[8][16], int16_t lv[8][16], int16_t rec[8][16],
                                 unsigned nz[8], int qp, bool is_inter = false,
                                 uint8_t active_mask = 0xffu, uint32_t *out_bits = nullptr) const {
        if (!active_mask) {
            for (unsigned k = 0; k < 8; ++k) {
                nz[k] = 0;
                if (out_bits) out_bits[k] = 1u;
            }
            return;
        }
        const int q_div = qp / 6;
        const int q_rem = qp % 6;
        const int32_t qs2 = int32_t(fwd_scale[q_rem]) << (8 - q_div);
        const int32_t qoff2 = int32_t(is_inter ? 145 : 171) << 18;
        const int32_t deq_mul = int32_t(inv_scale[q_rem]) << q_div;
        const int32_t deq_add = (q_div == 0) ? 1 : 0;

        int32_t *__restrict__ t0 = reserve_input();
        for (unsigned k = 0; k < 8; ++k) {
            if (!((active_mask >> k) & 1u)) continue;
            int32_t *__restrict__ p = t0 + k * 2;
            const int16_t *__restrict__ rk = res[k];
            for (unsigned r = 0; r < 4; ++r) {
                int32_t *__restrict__ pr = p + r * 128;
                const int16_t *__restrict__ sr = rk + r * 4;
                pr[0] = sr[0]; pr[1] = sr[1]; pr[64] = sr[2]; pr[65] = sr[3];
            }
            int32_t *__restrict__ pq = p + 512;
            pq[0] = qs2; pq[1] = qoff2; pq[64] = deq_mul; pq[65] = deq_add;
        }
        const int32_t *__restrict__ out = run_op(op_fused_dct4_qdq);

        auto acc_b = [](int32_t v, uint32_t &bits) {
            if (!v) return;
            const unsigned a = unsigned(v < 0 ? -v : v);
            if (a == 1u) bits += 3u;
            else if (a == 2u) bits += 5u;
            else bits += 5u + 2u * (32u - unsigned(__builtin_clz(a - 2u)));
        };
        for (unsigned k = 0; k < 8; ++k) {
            if (!((active_mask >> k) & 1u)) {
                nz[k] = 0;
                if (out_bits) out_bits[k] = 1u;
                continue;
            }
            const int32_t *__restrict__ pl = out + 512 + k * 2;
            int16_t *__restrict__ lk = lv[k];
            unsigned cnz = 0;
            uint32_t cbits = 0;
            for (unsigned r = 0; r < 4; ++r) {
                const int32_t *__restrict__ pr = pl + r * 128;
                int16_t *__restrict__ dr = lk + r * 4;
                int32_t v0 = pr[0], v1 = pr[1], v2 = pr[64], v3 = pr[65];
                dr[0] = int16_t(v0); dr[1] = int16_t(v1); dr[2] = int16_t(v2); dr[3] = int16_t(v3);
                if (v0 | v1 | v2 | v3) {
                    cnz += (v0 != 0) + (v1 != 0) + (v2 != 0) + (v3 != 0);
                    if (out_bits) {
                        acc_b(v0, cbits); acc_b(v1, cbits); acc_b(v2, cbits); acc_b(v3, cbits);
                    }
                }
            }
            nz[k] = cnz;
            if (out_bits) out_bits[k] = cnz ? (cbits + 5u) : 1u;
            if (cnz) {
                const int32_t *__restrict__ pr0 = out + k * 2;
                int16_t *__restrict__ rck = rec[k];
                for (unsigned r = 0; r < 4; ++r) {
                    const int32_t *__restrict__ pr = pr0 + r * 128;
                    int16_t *__restrict__ dr = rck + r * 4;
                    dr[0] = int16_t(pr[0]); dr[1] = int16_t(pr[1]);
                    dr[2] = int16_t(pr[64]); dr[3] = int16_t(pr[65]);
                }
            }
        }
        release_result();
    }

    // Exact scalar 1-nonzero-coeff 8x8 IDCT (ITU-T H.265 8.6.4): skips SFPU Handshake #2 when all active quads have nz <= 1.
    __attribute__((noinline, optimize("O2")))
    static void idct8_single_coeff(int v, unsigned idx, int16_t *__restrict__ rec) {
        if (idx == 0u) {
            const int v0 = clip_s16((v * 64 + 64) >> 7);
            const int16_t ov = clip_s16((v0 * 64 + 2048) >> 12);
            for (unsigned i = 0; i < 64; ++i) rec[i] = ov;
            return;
        }
        const int8_t *tr = dct8_mat[idx >> 3];
        const int8_t *tc = dct8_mat[idx & 7u];
        const int tc0 = tc[0], tc1 = tc[1], tc2 = tc[2], tc3 = tc[3];
        const int tc4 = tc[4], tc5 = tc[5], tc6 = tc[6], tc7 = tc[7];
        for (unsigned y = 0; y < 8; ++y) {
            const int cv = clip_s16((v * int(tr[y]) + 64) >> 7);
            int16_t *__restrict__ dr = rec + y * 8;
            dr[0] = clip_s16((cv * tc0 + 2048) >> 12);
            dr[1] = clip_s16((cv * tc1 + 2048) >> 12);
            dr[2] = clip_s16((cv * tc2 + 2048) >> 12);
            dr[3] = clip_s16((cv * tc3 + 2048) >> 12);
            dr[4] = clip_s16((cv * tc4 + 2048) >> 12);
            dr[5] = clip_s16((cv * tc5 + 2048) >> 12);
            dr[6] = clip_s16((cv * tc6 + 2048) >> 12);
            dr[7] = clip_s16((cv * tc7 + 2048) >> 12);
        }
    }

    // 32-wide SFPU batch for 4x 8x8 luma blocks using in-DST hardware transpose_dest (2 handshakes, 0 RV32 transposes).
    __attribute__((noinline, optimize("O2")))
    void tx_quant_inv_8x8_quad(const int16_t res[4][64], int16_t lv[4][64], int16_t rec[4][64],
                               unsigned nz[4], int qp, bool is_inter = false,
                               unsigned active_mask = 0xfu,
                               const uint32_t *y_sse0 = nullptr, uint32_t lam_q = 0,
                               uint32_t *out_bits = nullptr) const {
        if (!active_mask) {
            nz[0] = nz[1] = nz[2] = nz[3] = 0;
            if (out_bits) out_bits[0] = out_bits[1] = out_bits[2] = out_bits[3] = 1u;
            return;
        }
        auto coff8_of  = [](unsigned i) -> unsigned { return ((i >> 1) << 6) | (i & 1u); };
        auto g0_lb_of  = [](unsigned i) -> unsigned { return ((i & 1u) << 4) | ((i & 6u) << 1); };
        auto gb_in_of  = [](unsigned q) -> unsigned { return ((q & 1u) << 5) | (q & 2u); };
        auto gb_out_of = [](unsigned q) -> unsigned { return ((q & 2u) << 4) | ((q & 1u) << 1); };

        int32_t *__restrict__ t0 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            if (!(active_mask & (1u << q))) continue;
            const unsigned qb = gb_in_of(q);
            const int16_t *__restrict__ rq = res[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned lb = qb + g0_lb_of(r);
                const int16_t *__restrict__ rr = rq + r * 8;
                t0[lb + 0] = rr[0];   t0[lb + 1] = rr[1];
                t0[lb + 64] = rr[2];  t0[lb + 65] = rr[3];
                t0[lb + 128] = rr[4]; t0[lb + 129] = rr[5];
                t0[lb + 192] = rr[6]; t0[lb + 193] = rr[7];
            }
        }
        const int32_t *__restrict__ o1 = run_op(op_fwd_dct8_2d);

        const HevcRdoqParams &rp = rdoq8_params(qp, is_inter);
        const int ab = rp.ac_bias;
        const uint32_t as = rp.ac_span;
        int32_t deq[4][64];
        int coeff_q[64];
        unsigned ac_mask = 0, one_mask = 0;
        uint8_t single_idx[4]{};
        for (unsigned q = 0; q < 4; ++q) {
            if (!(active_mask & (1u << q))) {
                nz[q] = 0;
                if (out_bits) out_bits[q] = 1u;
                continue;
            }
            const unsigned qb = gb_out_of(q);
            int16_t *__restrict__ lq = lv[q];
            int32_t *__restrict__ dq = deq[q];
            unsigned cg_mask = 0;
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned co_r = coff8_of(r) + qb;
                int *__restrict__ cr = coeff_q + r * 8;
                const int c0 = int(o1[co_r + 0]),  c1 = int(o1[co_r + 16]);
                const int c2 = int(o1[co_r + 4]),  c3 = int(o1[co_r + 20]);
                const int c4 = int(o1[co_r + 8]),  c5 = int(o1[co_r + 24]);
                const int c6 = int(o1[co_r + 12]), c7 = int(o1[co_r + 28]);
                cr[0] = c0; cr[1] = c1; cr[2] = c2; cr[3] = c3;
                cr[4] = c4; cr[5] = c5; cr[6] = c6; cr[7] = c7;
                const unsigned lo = (uint32_t(c0 + ab) > as) | (uint32_t(c1 + ab) > as) |
                                    (uint32_t(c2 + ab) > as) | (uint32_t(c3 + ab) > as);
                const unsigned hi = (uint32_t(c4 + ab) > as) | (uint32_t(c5 + ab) > as) |
                                    (uint32_t(c6 + ab) > as) | (uint32_t(c7 + ab) > as);
                const unsigned row_cg = (r >> 1) & 2u;
                if (lo) cg_mask |= (1u << row_cg);
                if (hi) cg_mask |= (2u << row_cg);
            }
            if (!cg_mask) {
                nz[q] = 0;
                if (out_bits) out_bits[q] = 1u;
                continue;
            }
            uint32_t tb_bits = 1u;
            unsigned nz_idx = 0u;
            const unsigned cnz = hevc_rdoq_quant_dequant_fast(coeff_q, lq, dq, 8, rp, cg_mask,
                                                              (y_sse0 || out_bits) ? &tb_bits : nullptr,
                                                              &nz_idx);
            if (cnz && y_sse0 && (y_sse0[q] + lam_q <= lam_q * tb_bits)) {
                nz[q] = 0;
                if (out_bits) out_bits[q] = 1u;
                continue;
            }
            nz[q] = cnz;
            if (out_bits) out_bits[q] = tb_bits;
            if (cnz > 1u) {
                ac_mask |= (1u << q);
            } else if (cnz == 1u) {
                one_mask |= (1u << q);
                single_idx[q] = uint8_t(nz_idx);
            }
        }
        release_result();

        if (one_mask) {
            for (unsigned q = 0; q < 4; ++q) {
                if (one_mask & (1u << q))
                    idct8_single_coeff(deq[q][single_idx[q]], single_idx[q], rec[q]);
            }
        }
        if (!ac_mask) return;

        int32_t *__restrict__ t2 = reserve_input();
        for (unsigned q = 0; q < 4; ++q) {
            if (!(ac_mask & (1u << q))) continue;
            const unsigned qb = gb_in_of(q);
            const int32_t *__restrict__ dq = deq[q];
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned co_r = coff8_of(r) + qb;
                const int32_t *__restrict__ dr = dq + r * 8;
                t2[co_r + 0]  = dr[0]; t2[co_r + 16] = dr[1];
                t2[co_r + 4]  = dr[2]; t2[co_r + 20] = dr[3];
                t2[co_r + 8]  = dr[4]; t2[co_r + 24] = dr[5];
                t2[co_r + 12] = dr[6]; t2[co_r + 28] = dr[7];
            }
        }
        const int32_t *__restrict__ o3 = run_op(op_inv_dct8_2d);
        for (unsigned q = 0; q < 4; ++q) {
            if (ac_mask & (1u << q)) {
                const unsigned qb = gb_out_of(q);
                int16_t *__restrict__ rcq = rec[q];
                for (unsigned r = 0; r < 8; ++r) {
                    const unsigned lb = qb + g0_lb_of(r);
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
        return scalar.tx_quant_inv_8x8(res, level, rec_res, qp, is_inter);
    }

    void finish() const {
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) = cmd_finish;
        asm volatile("fence" ::: "memory");
        cb_push_back(control_cb, 1);
    }
};

}  // namespace hevcenc
