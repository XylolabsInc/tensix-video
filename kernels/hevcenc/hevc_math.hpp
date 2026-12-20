// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_encoder.hpp"

namespace hevcenc {

constexpr int chroma_qp_table[14] = {
    29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37
};

inline int chroma_qp(int luma_qp) {
    const int qpi = clamp_int(luma_qp, 0, 57);
    if (qpi < 30) return qpi;
    if (qpi <= 43) return chroma_qp_table[qpi - 30];
    return qpi - 6;
}

constexpr int inv_scale[6] = {40, 45, 51, 57, 64, 72};
constexpr int fwd_scale[6] = {26214, 23302, 20560, 18396, 16384, 14564};

constexpr int8_t dst4_mat[4][4] = {
    { 29,  55,  74,  84},
    { 74,  74,   0, -74},
    { 84, -29, -74,  55},
    { 55, -84,  74, -29},
};

constexpr int8_t dct4_mat[4][4] = {
    { 64,  64,  64,  64},
    { 83,  36, -36, -83},
    { 64, -64, -64,  64},
    { 36, -83,  83, -36},
};

constexpr int8_t dct8_mat[8][8] = {
    { 64,  64,  64,  64,  64,  64,  64,  64},
    { 89,  75,  50,  18, -18, -50, -75, -89},
    { 83,  36, -36, -83, -83, -36,  36,  83},
    { 75, -18, -89, -50,  50,  89,  18, -75},
    { 64, -64, -64,  64,  64, -64, -64,  64},
    { 50, -89,  18,  75, -75, -18,  89, -50},
    { 36, -83,  83, -36, -36,  83, -83,  36},
    { 18, -50,  75, -89,  89, -75,  50, -18},
};

inline int32_t hevc_quant_32(int v, int qs, int qoff, int qbits) {
    const uint32_t av = uint32_t(v < 0 ? -v : v);
    int lv = int((av * uint32_t(qs) + uint32_t(qoff)) >> qbits);
    if (lv > 32767) lv = 32767;
    return v < 0 ? -lv : lv;
}

// Exact H.265 4x4/8x8 dequantization: ds = 16 * inv_scale[q_rem], so (ds >> 4) = inv_scale[q_rem] <= 72.
// Max |lv * is << 7| = 32767 * 72 * 128 = 301M < 2^31 -> never overflows int32_t, zero int64_t cost!
inline int32_t hevc_dequant_4x4(int lv, int ds, int q_div) {
    const int is = ds >> 4;
    if (q_div >= 1) return clip_s16((lv * is) << (q_div - 1));
    return clip_s16((lv * is + 1) >> 1);
}

constexpr uint32_t rdo_lambda[52] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 2, 2, 2, 3, 4,
    5, 6, 7, 9, 11, 14, 18, 22, 28, 35,
    44, 56, 70, 88, 111, 140, 177, 223, 281, 354,
    446, 562, 708, 892, 1124, 1416, 1784, 2248, 2832, 3568,
    4496, 5664
};

// SAD-domain lambda (~sqrt(rdo_lambda)) for integer ME cost.
constexpr uint32_t sad_lambda[52] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 4, 4, 5, 5, 6, 7, 7, 8,
    9, 10, 12, 13, 15, 16, 19, 21, 23, 26,
    29, 33, 37, 42, 47, 52, 59, 66, 74, 83,
    93, 105
};

inline int32_t hevc_dequant_8x8(int lv, int ds, int q_div) {
    const int is = ds >> 4;
    if (q_div >= 2) return clip_s16((lv * is) << (q_div - 2));
    return clip_s16((((lv * is) << q_div) + 2) >> 2);
}

struct HevcRdoqParams {
    int q_div, qbits, qs, ds, ac_bias;
    unsigned fshift;
    uint32_t qoff, ac_min, ac_span, qstep2;
    uint32_t lam1, lam2, lam3, lam5, lam6;
    bool do_rdoq;
};

__attribute__((noinline, optimize("Os")))
inline HevcRdoqParams make_hevc_rdoq_params(unsigned side, int qp, bool is_inter, bool do_rdoq) {
    HevcRdoqParams p;
    p.q_div = qp / 6;
    const int q_rem = qp % 6;
    p.qbits = (side == 8 ? 18 : 19) + p.q_div;
    p.fshift = unsigned(p.qbits - 8);
    p.qs = fwd_scale[q_rem];
    p.ds = 16 * inv_scale[q_rem];
    const int dz = do_rdoq ? (is_inter ? 140 : 210) : (is_inter ? 85 : 171);
    p.qoff = uint32_t(dz) << (p.qbits - 9);
    const uint32_t is2 = uint32_t(inv_scale[q_rem]) * uint32_t(inv_scale[q_rem]);
    p.qstep2 = (2 * p.q_div >= 12) ? (is2 << (2 * p.q_div - 12)) : (is2 >> (12 - 2 * p.q_div));
    const uint32_t lam = rdo_lambda[clamp_int(qp, 0, 51)];
    p.lam1 = lam << 8;
    p.lam2 = (lam * 2u) << 8;
    p.lam3 = (lam * 3u) << 8;
    p.lam5 = (lam * 5u) << 8;
    p.lam6 = (lam * 6u) << 8;
    p.do_rdoq = do_rdoq;
    const uint32_t thr1 = (1u << p.qbits) - p.qoff;
    uint32_t eff = thr1;
    if (do_rdoq) {
        eff = (2u << p.qbits) - p.qoff;
        if (p.qstep2 > 0u) {
            const uint32_t f256_min = (p.lam3 / p.qstep2 + 258u) >> 1;
            const uint32_t p1 = f256_min << p.fshift;
            if (p1 < eff) eff = p1;
        }
        if (eff < thr1) eff = thr1;
    }
    p.ac_min = (eff + uint32_t(p.qs) - 1u) / uint32_t(p.qs);
    p.ac_bias = int(p.ac_min) - 1;
    p.ac_span = uint32_t(p.ac_bias) << 1;
    return p;
}

// Pure 32-bit Parseval trellis RDOQ for HEVC 4x4 and 8x8 luma transform blocks.
__attribute__((noinline))
inline unsigned hevc_rdoq_quant_dequant_fast(const int *coeff, int16_t *level, int32_t *deq,
                                             unsigned side, const HevcRdoqParams &p) {
    static constexpr uint8_t diag4[16] = {
        0, 4, 1, 8, 5, 2, 12, 9, 6, 3, 13, 10, 7, 14, 11, 15
    };
    static constexpr uint8_t cg_order[4] = {0, 2, 1, 3};

    unsigned nz = 0;
    int last_pos_rank = -1;
    const unsigned n_cg = (side == 8) ? 4u : 1u;
    for (int cg_i = int(n_cg) - 1; cg_i >= 0; --cg_i) {
        const unsigned grp = (side == 8) ? cg_order[cg_i] : 0u;
        const unsigned gx = (grp & 1u) * 4u, gy = (grp >> 1u) * 4u;
        for (int k = 15; k >= 0; --k) {
            const unsigned d = diag4[k];
            const unsigned sx = gx + (d & 3u), sy = gy + (d >> 2u);
            const unsigned idx = sy * side + sx;
            const int c = coeff[idx];
            if (uint32_t(c + p.ac_bias) <= p.ac_span) {
                level[idx] = 0;
                deq[idx] = 0;
                continue;
            }
            const uint32_t ac = uint32_t(c < 0 ? -c : c);
            const uint32_t prod = ac * uint32_t(p.qs);
            int lv = int((prod + p.qoff) >> p.qbits);
            if (lv > 32767) lv = 32767;
            if (p.do_rdoq && lv > 0) {
                const int f256 = int(prod >> p.fshift);
                const int diff256 = (f256 << 1) - ((2 * lv - 1) << 8);
                uint32_t lam_thr = p.lam1;
                if (lv == 1)
                    lam_thr = (last_pos_rank < 0) ? ((sx + sy >= 4u) ? p.lam6 : p.lam5) : p.lam3;
                else if (lv == 2)
                    lam_thr = p.lam2;
                if (diff256 <= 0 || uint32_t(diff256) * p.qstep2 <= lam_thr)
                    --lv;
            }
            if (lv > 0) {
                if (last_pos_rank < 0) last_pos_rank = int(sx + sy);
                const int slv = c < 0 ? -lv : lv;
                level[idx] = int16_t(slv);
                deq[idx] = (side == 8) ? hevc_dequant_8x8(slv, p.ds, p.q_div)
                                       : hevc_dequant_4x4(slv, p.ds, p.q_div);
                ++nz;
            } else {
                level[idx] = 0;
                deq[idx] = 0;
            }
        }
    }
    return nz;
}

inline unsigned hevc_rdoq_quant_dequant(const int *coeff, int16_t *level, int32_t *deq,
                                        unsigned side, int qp, bool is_inter, bool do_rdoq,
                                        bool) {
    const HevcRdoqParams rp = make_hevc_rdoq_params(side, qp, is_inter, do_rdoq);
    return hevc_rdoq_quant_dequant_fast(coeff, level, deq, side, rp);
}

struct HevcRdoqCache {
    int qp8[2] = {-1, -1};
    HevcRdoqParams p8[2]{};
    int qpc_inter = -1;
    uint32_t c_ac_min_inter = 0;

    __attribute__((noinline, optimize("Os")))
    const HevcRdoqParams &get8(int qp, bool is_inter) {
        const unsigned idx = is_inter ? 1u : 0u;
        if (qp8[idx] != qp) {
            qp8[idx] = qp;
            p8[idx] = make_hevc_rdoq_params(8, qp, is_inter, true);
        }
        return p8[idx];
    }

    __attribute__((noinline, optimize("Os")))
    uint32_t get_chroma_inter_ac_min(int qpc) {
        if (qpc_inter != qpc) {
            qpc_inter = qpc;
            const int c_qbits = 19 + qpc / 6;
            const uint32_t c_qoff = 145u << (c_qbits - 9);
            const uint32_t fs = uint32_t(fwd_scale[qpc % 6]);
            c_ac_min_inter = ((1u << c_qbits) - c_qoff + fs - 1u) / fs;
        }
        return c_ac_min_inter;
    }
};

struct ScalarMath {
    mutable HevcRdoqCache rdoq_cache{};

    const HevcRdoqParams &rdoq8_params(int qp, bool is_inter) const {
        return rdoq_cache.get8(qp, is_inter);
    }
    uint32_t chroma_inter_ac_min(int qpc) const {
        return rdoq_cache.get_chroma_inter_ac_min(qpc);
    }
    __attribute__((noinline, optimize("Os")))
    unsigned tx_quant_inv_4x4(const int16_t *res, int16_t *level, int16_t *rec_res,
                              int qp, bool is_dst, bool is_inter = false) const {
        int tmp[16], coeff[16];
        if (!is_dst) {
            // Exact H.265 4x4 DCT-II even/odd butterfly (4 muls/line instead of 16).
            for (int r = 0; r < 4; ++r) {
                const int x0 = res[r * 4 + 0], x1 = res[r * 4 + 1];
                const int x2 = res[r * 4 + 2], x3 = res[r * 4 + 3];
                const int e0 = x0 + x3, e1 = x1 + x2;
                const int o0 = x0 - x3, o1 = x1 - x2;
                tmp[r * 4 + 0] = ((e0 + e1) * 64 + 1) >> 1;
                tmp[r * 4 + 1] = (o0 * 83 + o1 * 36 + 1) >> 1;
                tmp[r * 4 + 2] = ((e0 - e1) * 64 + 1) >> 1;
                tmp[r * 4 + 3] = (o0 * 36 - o1 * 83 + 1) >> 1;
            }
            for (int c = 0; c < 4; ++c) {
                const int x0 = tmp[0 + c], x1 = tmp[4 + c];
                const int x2 = tmp[8 + c], x3 = tmp[12 + c];
                const int e0 = x0 + x3, e1 = x1 + x2;
                const int o0 = x0 - x3, o1 = x1 - x2;
                coeff[0 + c] = ((e0 + e1) * 64 + 128) >> 8;
                coeff[4 + c] = (o0 * 83 + o1 * 36 + 128) >> 8;
                coeff[8 + c] = ((e0 - e1) * 64 + 128) >> 8;
                coeff[12 + c] = (o0 * 36 - o1 * 83 + 128) >> 8;
            }
        } else {
            // Exact unrolled H.265 4x4 DST-VII forward.
            for (int r = 0; r < 4; ++r) {
                const int x0 = res[r * 4 + 0], x1 = res[r * 4 + 1];
                const int x2 = res[r * 4 + 2], x3 = res[r * 4 + 3];
                tmp[r * 4 + 0] = (29 * x0 + 55 * x1 + 74 * x2 + 84 * x3 + 1) >> 1;
                tmp[r * 4 + 1] = (74 * (x0 + x1 - x3) + 1) >> 1;
                tmp[r * 4 + 2] = (84 * x0 - 29 * x1 - 74 * x2 + 55 * x3 + 1) >> 1;
                tmp[r * 4 + 3] = (55 * x0 - 84 * x1 + 74 * x2 - 29 * x3 + 1) >> 1;
            }
            for (int c = 0; c < 4; ++c) {
                const int x0 = tmp[0 + c], x1 = tmp[4 + c];
                const int x2 = tmp[8 + c], x3 = tmp[12 + c];
                coeff[0 + c] = (29 * x0 + 55 * x1 + 74 * x2 + 84 * x3 + 128) >> 8;
                coeff[4 + c] = (74 * (x0 + x1 - x3) + 128) >> 8;
                coeff[8 + c] = (84 * x0 - 29 * x1 - 74 * x2 + 55 * x3 + 128) >> 8;
                coeff[12 + c] = (55 * x0 - 84 * x1 + 74 * x2 - 29 * x3 + 128) >> 8;
            }
        }
        int32_t deq[16];
        unsigned nz = 0, col_mask = 0;
        if (is_dst) {
            nz = hevc_rdoq_quant_dequant(coeff, level, deq, 4, qp, is_inter,
                                         true,
                                         false);
            for (int i = 0; i < 16; ++i) if (deq[i]) col_mask |= (1u << (i & 3));
        } else {
            const int q_div = qp / 6;
            const int q_rem = qp % 6;
            const int qbits = 19 + q_div;
            const int qoff = (is_inter ? 145 : 171) << (qbits - 9);
            const int qs = fwd_scale[q_rem];
            const int ds = 16 * inv_scale[q_rem];
            for (int i = 0; i < 16; ++i) {
                const int lv = hevc_quant_32(coeff[i], qs, qoff, qbits);
                level[i] = int16_t(lv);
                if (lv != 0) {
                    ++nz;
                    col_mask |= (1u << (i & 3));
                    deq[i] = hevc_dequant_4x4(lv, ds, q_div);
                } else {
                    deq[i] = 0;
                }
            }
        }
        if (nz == 0) {
            for (int i = 0; i < 16; ++i) rec_res[i] = 0;
            return 0;
        }
        if (!is_dst && nz == 1 && deq[0] != 0) {
            const int v0 = clip_s16((deq[0] * 64 + 64) >> 7);
            const int16_t out_v = clip_s16((v0 * 64 + 2048) >> 12);
            for (int i = 0; i < 16; ++i) rec_res[i] = out_v;
            return 1;
        }
        int itmp[16];
        if (!is_dst) {
            for (int c = 0; c < 4; ++c) {
                if (!(col_mask & (1u << c))) {
                    itmp[0 + c] = itmp[4 + c] = itmp[8 + c] = itmp[12 + c] = 0;
                    continue;
                }
                const int d0 = deq[0 + c], d1 = deq[4 + c], d2 = deq[8 + c], d3 = deq[12 + c];
                const int e0 = (d0 + d2) << 6;
                const int e1 = (d0 - d2) << 6;
                const int o0 = d1 * 83 + d3 * 36;
                const int o1 = d1 * 36 - d3 * 83;
                itmp[0 + c] = clip_s16((e0 + o0 + 64) >> 7);
                itmp[4 + c] = clip_s16((e1 + o1 + 64) >> 7);
                itmp[8 + c] = clip_s16((e1 - o1 + 64) >> 7);
                itmp[12 + c] = clip_s16((e0 - o0 + 64) >> 7);
            }
            for (int r = 0; r < 4; ++r) {
                const int d0 = itmp[r * 4 + 0], d1 = itmp[r * 4 + 1];
                const int d2 = itmp[r * 4 + 2], d3 = itmp[r * 4 + 3];
                const int e0 = (d0 + d2) * 64;
                const int e1 = (d0 - d2) * 64;
                const int o0 = d1 * 83 + d3 * 36;
                const int o1 = d1 * 36 - d3 * 83;
                rec_res[r * 4 + 0] = clip_s16((e0 + o0 + 2048) >> 12);
                rec_res[r * 4 + 1] = clip_s16((e1 + o1 + 2048) >> 12);
                rec_res[r * 4 + 2] = clip_s16((e1 - o1 + 2048) >> 12);
                rec_res[r * 4 + 3] = clip_s16((e0 - o0 + 2048) >> 12);
            }
        } else {
            for (int c = 0; c < 4; ++c) {
                const int d0 = deq[0 + c], d1 = deq[4 + c];
                const int d2 = deq[8 + c], d3 = deq[12 + c];
                itmp[0 + c] = clip_s16((29 * d0 + 74 * d1 + 84 * d2 + 55 * d3 + 64) >> 7);
                itmp[4 + c] = clip_s16((55 * d0 + 74 * d1 - 29 * d2 - 84 * d3 + 64) >> 7);
                itmp[8 + c] = clip_s16((74 * (d0 - d2 + d3) + 64) >> 7);
                itmp[12 + c] = clip_s16((84 * d0 - 74 * d1 + 55 * d2 - 29 * d3 + 64) >> 7);
            }
            for (int r = 0; r < 4; ++r) {
                const int d0 = itmp[r * 4 + 0], d1 = itmp[r * 4 + 1];
                const int d2 = itmp[r * 4 + 2], d3 = itmp[r * 4 + 3];
                rec_res[r * 4 + 0] = clip_s16((29 * d0 + 74 * d1 + 84 * d2 + 55 * d3 + 2048) >> 12);
                rec_res[r * 4 + 1] = clip_s16((55 * d0 + 74 * d1 - 29 * d2 - 84 * d3 + 2048) >> 12);
                rec_res[r * 4 + 2] = clip_s16((74 * (d0 - d2 + d3) + 2048) >> 12);
                rec_res[r * 4 + 3] = clip_s16((84 * d0 - 74 * d1 + 55 * d2 - 29 * d3 + 2048) >> 12);
            }
        }
        return nz;
    }

    void tx_quant_inv_4x4_pair(const int16_t *res0, int16_t *lv0, int16_t *rec0, unsigned &nz0,
                               const int16_t *res1, int16_t *lv1, int16_t *rec1, unsigned &nz1,
                               int qp, bool is_inter = false) const {
        nz0 = tx_quant_inv_4x4(res0, lv0, rec0, qp, false, is_inter);
        nz1 = tx_quant_inv_4x4(res1, lv1, rec1, qp, false, is_inter);
    }

    void tx_quant_inv_4x4_batch8(const int16_t res[8][16], int16_t lv[8][16], int16_t rec[8][16],
                                 unsigned nz[8], int qp, bool is_inter = false) const {
        for (unsigned k = 0; k < 8; ++k)
            nz[k] = tx_quant_inv_4x4(res[k], lv[k], rec[k], qp, false, is_inter);
    }

    void tx_quant_inv_8x8_quad(const int16_t res[4][64], int16_t lv[4][64], int16_t rec[4][64],
                               unsigned nz[4], int qp, bool is_inter = false,
                               unsigned active_mask = 0xfu) const {
        for (unsigned q = 0; q < 4; ++q)
            nz[q] = (active_mask & (1u << q)) ? tx_quant_inv_8x8(res[q], lv[q], rec[q], qp, is_inter) : 0u;
    }

    __attribute__((noinline, optimize("Os")))
    unsigned tx_quant_inv_8x8(const int16_t *res, int16_t *level, int16_t *rec_res,
                              int qp, bool is_inter = false) const {
        // Exact H.265 8x8 DCT-II even/odd butterfly decomposition.
        int tmp[64], coeff[64];
        for (int r = 0; r < 8; ++r) {
            const int16_t *x = res + r * 8;
            const int e0 = x[0] + x[7], e1 = x[1] + x[6], e2 = x[2] + x[5], e3 = x[3] + x[4];
            const int o0 = x[0] - x[7], o1 = x[1] - x[6], o2 = x[2] - x[5], o3 = x[3] - x[4];
            const int ee0 = e0 + e3, ee1 = e1 + e2;
            const int eo0 = e0 - e3, eo1 = e1 - e2;
            int *dst = tmp + r * 8;
            dst[0] = ((ee0 + ee1) * 64 + 2) >> 2;
            dst[4] = ((ee0 - ee1) * 64 + 2) >> 2;
            dst[2] = (eo0 * 83 + eo1 * 36 + 2) >> 2;
            dst[6] = (eo0 * 36 - eo1 * 83 + 2) >> 2;
            dst[1] = (o0 * 89 + o1 * 75 + o2 * 50 + o3 * 18 + 2) >> 2;
            dst[3] = (o0 * 75 - o1 * 18 - o2 * 89 - o3 * 50 + 2) >> 2;
            dst[5] = (o0 * 50 - o1 * 89 + o2 * 18 + o3 * 75 + 2) >> 2;
            dst[7] = (o0 * 18 - o1 * 50 + o2 * 75 - o3 * 89 + 2) >> 2;
        }
        for (int c = 0; c < 8; ++c) {
            const int x0 = tmp[0 + c], x1 = tmp[8 + c], x2 = tmp[16 + c], x3 = tmp[24 + c];
            const int x4 = tmp[32 + c], x5 = tmp[40 + c], x6 = tmp[48 + c], x7 = tmp[56 + c];
            const int e0 = x0 + x7, e1 = x1 + x6, e2 = x2 + x5, e3 = x3 + x4;
            const int o0 = x0 - x7, o1 = x1 - x6, o2 = x2 - x5, o3 = x3 - x4;
            const int ee0 = e0 + e3, ee1 = e1 + e2;
            const int eo0 = e0 - e3, eo1 = e1 - e2;
            coeff[0 + c] = ((ee0 + ee1) * 64 + 256) >> 9;
            coeff[32 + c] = ((ee0 - ee1) * 64 + 256) >> 9;
            coeff[16 + c] = (eo0 * 83 + eo1 * 36 + 256) >> 9;
            coeff[48 + c] = (eo0 * 36 - eo1 * 83 + 256) >> 9;
            coeff[8 + c] = (o0 * 89 + o1 * 75 + o2 * 50 + o3 * 18 + 256) >> 9;
            coeff[24 + c] = (o0 * 75 - o1 * 18 - o2 * 89 - o3 * 50 + 256) >> 9;
            coeff[40 + c] = (o0 * 50 - o1 * 89 + o2 * 18 + o3 * 75 + 256) >> 9;
            coeff[56 + c] = (o0 * 18 - o1 * 50 + o2 * 75 - o3 * 89 + 256) >> 9;
        }
        int32_t deq[64];
        unsigned nz = hevc_rdoq_quant_dequant(coeff, level, deq, 8, qp, is_inter,
                                              true,
                                              false);
        unsigned col_mask = 0;
        if (nz) {
            for (int i = 0; i < 64; ++i) if (deq[i]) col_mask |= (1u << (i & 7));
        }
        if (nz == 0) {
            for (int i = 0; i < 64; ++i) rec_res[i] = 0;
            return 0;
        }
        if (nz == 1 && deq[0] != 0) {
            const int v0 = clip_s16((deq[0] * 64 + 64) >> 7);
            const int16_t out_v = clip_s16((v0 * 64 + 2048) >> 12);
            for (int i = 0; i < 64; ++i) rec_res[i] = out_v;
            return 1;
        }
        int itmp[64];
        for (int c = 0; c < 8; ++c) {
            if (!(col_mask & (1u << c))) {
                itmp[0 + c] = itmp[8 + c] = itmp[16 + c] = itmp[24 + c] = 0;
                itmp[32 + c] = itmp[40 + c] = itmp[48 + c] = itmp[56 + c] = 0;
                continue;
            }
            const int d0 = deq[0 + c], d1 = deq[8 + c], d2 = deq[16 + c], d3 = deq[24 + c];
            const int d4 = deq[32 + c], d5 = deq[40 + c], d6 = deq[48 + c], d7 = deq[56 + c];
            const int ee0 = (d0 + d4) << 6, ee1 = (d0 - d4) << 6;
            const int eo0 = d2 * 83 + d6 * 36, eo1 = d2 * 36 - d6 * 83;
            const int e0 = ee0 + eo0, e1 = ee1 + eo1, e2 = ee1 - eo1, e3 = ee0 - eo0;
            const int o0 = d1 * 89 + d3 * 75 + d5 * 50 + d7 * 18;
            const int o1 = d1 * 75 - d3 * 18 - d5 * 89 - d7 * 50;
            const int o2 = d1 * 50 - d3 * 89 + d5 * 18 + d7 * 75;
            const int o3 = d1 * 18 - d3 * 50 + d5 * 75 - d7 * 89;
            itmp[0 + c] = clip_s16((e0 + o0 + 64) >> 7);
            itmp[8 + c] = clip_s16((e1 + o1 + 64) >> 7);
            itmp[16 + c] = clip_s16((e2 + o2 + 64) >> 7);
            itmp[24 + c] = clip_s16((e3 + o3 + 64) >> 7);
            itmp[32 + c] = clip_s16((e3 - o3 + 64) >> 7);
            itmp[40 + c] = clip_s16((e2 - o2 + 64) >> 7);
            itmp[48 + c] = clip_s16((e1 - o1 + 64) >> 7);
            itmp[56 + c] = clip_s16((e0 - o0 + 64) >> 7);
        }
        for (int r = 0; r < 8; ++r) {
            const int *d = itmp + r * 8;
            const int ee0 = (d[0] + d[4]) * 64, ee1 = (d[0] - d[4]) * 64;
            const int eo0 = d[2] * 83 + d[6] * 36, eo1 = d[2] * 36 - d[6] * 83;
            const int e0 = ee0 + eo0, e1 = ee1 + eo1, e2 = ee1 - eo1, e3 = ee0 - eo0;
            const int o0 = d[1] * 89 + d[3] * 75 + d[5] * 50 + d[7] * 18;
            const int o1 = d[1] * 75 - d[3] * 18 - d[5] * 89 - d[7] * 50;
            const int o2 = d[1] * 50 - d[3] * 89 + d[5] * 18 + d[7] * 75;
            const int o3 = d[1] * 18 - d[3] * 50 + d[5] * 75 - d[7] * 89;
            int16_t *dst = rec_res + r * 8;
            dst[0] = clip_s16((e0 + o0 + 2048) >> 12);
            dst[1] = clip_s16((e1 + o1 + 2048) >> 12);
            dst[2] = clip_s16((e2 + o2 + 2048) >> 12);
            dst[3] = clip_s16((e3 + o3 + 2048) >> 12);
            dst[4] = clip_s16((e3 - o3 + 2048) >> 12);
            dst[5] = clip_s16((e2 - o2 + 2048) >> 12);
            dst[6] = clip_s16((e1 - o1 + 2048) >> 12);
            dst[7] = clip_s16((e0 - o0 + 2048) >> 12);
        }
        return nz;
    }

    void finish() const {}
};



}  // namespace hevcenc
