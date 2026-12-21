// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "pixels.hpp"

namespace h264enc {

// ITU-T H.264 Table 8-16: alpha, beta and tC0 indexed by indexA/indexB (0..51).
inline constexpr uint8_t deblock_alpha[52] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,
    32,36,40,45,50,56,63,71,80,90,101,113,127,144,162,182,
    203,226,255,255,
};

inline constexpr uint8_t deblock_beta[52] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,
    9,9,10,10,11,11,12,12,13,13,14,14,15,15,16,16,
    17,17,18,18,
};

inline constexpr uint8_t deblock_tc0[3][52] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,2,2,2,2,3,3,3,4,4,4,5,6,6,7,8,9,10,11,13},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,2,2,2,2,3,3,3,4,4,5,5,6,7,8,8,10,11,12,13,15,17},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,2,2,2,2,3,3,3,4,4,4,5,6,6,7,8,9,10,11,13,14,16,18,20,23,25},
};

inline bool block_nonzero(const DeblockMeta &m, unsigned bx, unsigned by) {
    const unsigned b = by * 4 + bx;
    const uint16_t mask = uint16_t(m.nz_mask_lo) | (uint16_t(m.nz_mask_hi) << 8);
    return (mask >> b) & 1u;
}

inline unsigned derive_bs(const DeblockMeta &mp, const DeblockMeta &mq,
                          unsigned pbx, unsigned pby, unsigned qbx, unsigned qby,
                          bool mb_edge) {
    if (mp.is_intra || mq.is_intra)
        return mb_edge ? 4u : 3u;
    if (block_nonzero(mp, pbx, pby) || block_nonzero(mq, qbx, qby))
        return 2u;
    const unsigned pp = (mp.part_mode == 1u) ? (pby >> 1u) : ((mp.part_mode == 2u) ? (pbx >> 1u) : 0u);
    const unsigned qp_idx = (mq.part_mode == 1u) ? (qby >> 1u) : ((mq.part_mode == 2u) ? (qbx >> 1u) : 0u);
    if (magnitude(int(mp.mv_x[pp]) - int(mq.mv_x[qp_idx])) >= 4 ||
        magnitude(int(mp.mv_y[pp]) - int(mq.mv_y[qp_idx])) >= 4)
        return 1u;
    return 0u;
}

// Compile-time step=1 vertical-edge luma/chroma sample filters (immediate RV32 offsets, zero multiplies).
inline void filter_sample_luma_bs13_v(uint8_t *q0p, int alpha, int beta, int tc0_val) {
    const int p0 = q0p[-1], q0 = q0p[0];
    if (magnitude(p0 - q0) >= alpha) return;
    const int p1 = q0p[-2], q1 = q0p[1];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) return;
    const int p2 = q0p[-3], q2 = q0p[2];
    const bool ap = magnitude(p2 - p0) < beta;
    const bool aq = magnitude(q2 - q0) < beta;
    const int tc = tc0_val + int(ap) + int(aq);
    const int delta = clamp_int((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
    q0p[-1] = uint8_t(clamp_int(p0 + delta, 0, 255));
    q0p[0] = uint8_t(clamp_int(q0 - delta, 0, 255));
    const int avg = (p0 + q0 + 1) >> 1;
    if (ap) q0p[-2] = uint8_t(p1 + clamp_int((p2 + avg - (p1 << 1)) >> 1, -tc0_val, tc0_val));
    if (aq) q0p[1] = uint8_t(q1 + clamp_int((q2 + avg - (q1 << 1)) >> 1, -tc0_val, tc0_val));
}

inline void filter_sample_luma_bs4_v(uint8_t *q0p, int alpha, int beta) {
    const int p0 = q0p[-1], q0 = q0p[0];
    const int gap = magnitude(p0 - q0);
    if (gap >= alpha) return;
    const int p1 = q0p[-2], q1 = q0p[1];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) return;
    const int p2 = q0p[-3], q2 = q0p[2];
    const bool small_gap = gap < ((alpha >> 2) + 2);
    if (small_gap && magnitude(p2 - p0) < beta) {
        const int p3 = q0p[-4];
        q0p[-1] = uint8_t((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
        q0p[-2] = uint8_t((p2 + p1 + p0 + q0 + 2) >> 2);
        q0p[-3] = uint8_t((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
    } else {
        q0p[-1] = uint8_t((2 * p1 + p0 + q1 + 2) >> 2);
    }
    if (small_gap && magnitude(q2 - q0) < beta) {
        const int q3 = q0p[3];
        q0p[0] = uint8_t((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
        q0p[1] = uint8_t((p0 + q0 + q1 + q2 + 2) >> 2);
        q0p[2] = uint8_t((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
    } else {
        q0p[0] = uint8_t((2 * q1 + q0 + p1 + 2) >> 2);
    }
}

inline void filter_sample_chroma_bs13_v(uint8_t *q0p, int alpha, int beta, int tc0_val) {
    const int p0 = q0p[-1], q0 = q0p[0];
    if (magnitude(p0 - q0) >= alpha) return;
    const int p1 = q0p[-2], q1 = q0p[1];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) return;
    const int tc = tc0_val + 1;
    const int delta = clamp_int((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
    q0p[-1] = uint8_t(clamp_int(p0 + delta, 0, 255));
    q0p[0] = uint8_t(clamp_int(q0 - delta, 0, 255));
}

inline void filter_sample_chroma_bs4_v(uint8_t *q0p, int alpha, int beta) {
    const int p0 = q0p[-1], q0 = q0p[0];
    if (magnitude(p0 - q0) >= alpha) return;
    const int p1 = q0p[-2], q1 = q0p[1];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) return;
    q0p[-1] = uint8_t((2 * p1 + p0 + q1 + 2) >> 2);
    q0p[0] = uint8_t((2 * q1 + q0 + p1 + 2) >> 2);
}

// Hoisted-row-pointer horizontal-edge span filters (zero per-pixel stride multiplies).
inline void filter_span_luma_bs13_h(uint8_t *rq0, int step, unsigned count,
                                    int alpha, int beta, int tc0_val) {
    uint8_t *rp0 = rq0 - step, *rp1 = rp0 - step, *rp2 = rp1 - step;
    uint8_t *rq1 = rq0 + step, *rq2 = rq1 + step;
    for (unsigned x = 0; x < count; ++x) {
        const int p0 = rp0[x], q0 = rq0[x];
        if (magnitude(p0 - q0) >= alpha) continue;
        const int p1 = rp1[x], q1 = rq1[x];
        if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) continue;
        const int p2 = rp2[x], q2 = rq2[x];
        const bool ap = magnitude(p2 - p0) < beta;
        const bool aq = magnitude(q2 - q0) < beta;
        const int tc = tc0_val + int(ap) + int(aq);
        const int delta = clamp_int((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
        rp0[x] = uint8_t(clamp_int(p0 + delta, 0, 255));
        rq0[x] = uint8_t(clamp_int(q0 - delta, 0, 255));
        const int avg = (p0 + q0 + 1) >> 1;
        if (ap) rp1[x] = uint8_t(p1 + clamp_int((p2 + avg - (p1 << 1)) >> 1, -tc0_val, tc0_val));
        if (aq) rq1[x] = uint8_t(q1 + clamp_int((q2 + avg - (q1 << 1)) >> 1, -tc0_val, tc0_val));
    }
}

inline void filter_span_luma_bs4_h(uint8_t *rq0, int step, unsigned count,
                                   int alpha, int beta) {
    uint8_t *rp0 = rq0 - step, *rp1 = rp0 - step, *rp2 = rp1 - step, *rp3 = rp2 - step;
    uint8_t *rq1 = rq0 + step, *rq2 = rq1 + step, *rq3 = rq2 + step;
    const int small_lim = (alpha >> 2) + 2;
    for (unsigned x = 0; x < count; ++x) {
        const int p0 = rp0[x], q0 = rq0[x];
        const int gap = magnitude(p0 - q0);
        if (gap >= alpha) continue;
        const int p1 = rp1[x], q1 = rq1[x];
        if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) continue;
        const int p2 = rp2[x], q2 = rq2[x];
        const bool small_gap = gap < small_lim;
        if (small_gap && magnitude(p2 - p0) < beta) {
            const int p3 = rp3[x];
            rp0[x] = uint8_t((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            rp1[x] = uint8_t((p2 + p1 + p0 + q0 + 2) >> 2);
            rp2[x] = uint8_t((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            rp0[x] = uint8_t((2 * p1 + p0 + q1 + 2) >> 2);
        }
        if (small_gap && magnitude(q2 - q0) < beta) {
            const int q3 = rq3[x];
            rq0[x] = uint8_t((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            rq1[x] = uint8_t((p0 + q0 + q1 + q2 + 2) >> 2);
            rq2[x] = uint8_t((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            rq0[x] = uint8_t((2 * q1 + q0 + p1 + 2) >> 2);
        }
    }
}

inline void filter_span_chroma_bs13_h(uint8_t *rq0, int step, unsigned count,
                                      int alpha, int beta, int tc0_val) {
    uint8_t *rp0 = rq0 - step, *rp1 = rp0 - step, *rq1 = rq0 + step;
    const int tc = tc0_val + 1;
    for (unsigned x = 0; x < count; ++x) {
        const int p0 = rp0[x], q0 = rq0[x];
        if (magnitude(p0 - q0) >= alpha) continue;
        const int p1 = rp1[x], q1 = rq1[x];
        if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) continue;
        const int delta = clamp_int((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
        rp0[x] = uint8_t(clamp_int(p0 + delta, 0, 255));
        rq0[x] = uint8_t(clamp_int(q0 - delta, 0, 255));
    }
}

inline void filter_span_chroma_bs4_h(uint8_t *rq0, int step, unsigned count,
                                     int alpha, int beta) {
    uint8_t *rp0 = rq0 - step, *rp1 = rp0 - step, *rq1 = rq0 + step;
    for (unsigned x = 0; x < count; ++x) {
        const int p0 = rp0[x], q0 = rq0[x];
        if (magnitude(p0 - q0) >= alpha) continue;
        const int p1 = rp1[x], q1 = rq1[x];
        if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta) continue;
        rp0[x] = uint8_t((2 * p1 + p0 + q1 + 2) >> 2);
        rq0[x] = uint8_t((2 * q1 + q0 + p1 + 2) >> 2);
    }
}

inline void filter_sample_luma_bs13(uint8_t *edge_q0, int step,
                                    int alpha, int beta, int tc0_val) {
    const int p0 = edge_q0[-1 * step];
    const int q0 = edge_q0[0];
    if (magnitude(p0 - q0) >= alpha)
        return;
    const int p1 = edge_q0[-2 * step];
    const int q1 = edge_q0[1 * step];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta)
        return;

    const int p2 = edge_q0[-3 * step];
    const int q2 = edge_q0[2 * step];
    const bool ap = magnitude(p2 - p0) < beta;
    const bool aq = magnitude(q2 - q0) < beta;

    const int tc = tc0_val + int(ap) + int(aq);
    const int delta = clamp_int((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
    edge_q0[-1 * step] = uint8_t(clamp_int(p0 + delta, 0, 255));
    edge_q0[0] = uint8_t(clamp_int(q0 - delta, 0, 255));
    const int avg = (p0 + q0 + 1) >> 1;
    if (ap) {
        const int dp1 = clamp_int((p2 + avg - (p1 << 1)) >> 1, -tc0_val, tc0_val);
        edge_q0[-2 * step] = uint8_t(p1 + dp1);
    }
    if (aq) {
        const int dq1 = clamp_int((q2 + avg - (q1 << 1)) >> 1, -tc0_val, tc0_val);
        edge_q0[1 * step] = uint8_t(q1 + dq1);
    }
}

inline void filter_sample_luma_bs4(uint8_t *edge_q0, int step,
                                   int alpha, int beta) {
    const int p0 = edge_q0[-1 * step];
    const int q0 = edge_q0[0];
    const int gap = magnitude(p0 - q0);
    if (gap >= alpha)
        return;
    const int p1 = edge_q0[-2 * step];
    const int q1 = edge_q0[1 * step];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta)
        return;

    const int p2 = edge_q0[-3 * step];
    const int q2 = edge_q0[2 * step];
    const bool small_gap = gap < ((alpha >> 2) + 2);
    if (small_gap && magnitude(p2 - p0) < beta) {
        const int p3 = edge_q0[-4 * step];
        edge_q0[-1 * step] = uint8_t((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
        edge_q0[-2 * step] = uint8_t((p2 + p1 + p0 + q0 + 2) >> 2);
        edge_q0[-3 * step] = uint8_t((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
    } else {
        edge_q0[-1 * step] = uint8_t((2 * p1 + p0 + q1 + 2) >> 2);
    }
    if (small_gap && magnitude(q2 - q0) < beta) {
        const int q3 = edge_q0[3 * step];
        edge_q0[0] = uint8_t((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
        edge_q0[1 * step] = uint8_t((p0 + q0 + q1 + q2 + 2) >> 2);
        edge_q0[2 * step] = uint8_t((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
    } else {
        edge_q0[0] = uint8_t((2 * q1 + q0 + p1 + 2) >> 2);
    }
}

inline void filter_sample_luma(uint8_t *edge_q0, int step, unsigned bs,
                               int alpha, int beta, int tc0_val) {
    if (bs < 4)
        filter_sample_luma_bs13(edge_q0, step, alpha, beta, tc0_val);
    else
        filter_sample_luma_bs4(edge_q0, step, alpha, beta);
}

inline void filter_sample_chroma_bs13(uint8_t *edge_q0, int step,
                                      int alpha, int beta, int tc0_val) {
    const int p0 = edge_q0[-1 * step];
    const int q0 = edge_q0[0];
    if (magnitude(p0 - q0) >= alpha)
        return;
    const int p1 = edge_q0[-2 * step];
    const int q1 = edge_q0[1 * step];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta)
        return;
    const int tc = tc0_val + 1;
    const int delta = clamp_int((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
    edge_q0[-1 * step] = uint8_t(clamp_int(p0 + delta, 0, 255));
    edge_q0[0] = uint8_t(clamp_int(q0 - delta, 0, 255));
}

inline void filter_sample_chroma_bs4(uint8_t *edge_q0, int step,
                                     int alpha, int beta) {
    const int p0 = edge_q0[-1 * step];
    const int q0 = edge_q0[0];
    if (magnitude(p0 - q0) >= alpha)
        return;
    const int p1 = edge_q0[-2 * step];
    const int q1 = edge_q0[1 * step];
    if (magnitude(p1 - p0) >= beta || magnitude(q1 - q0) >= beta)
        return;
    edge_q0[-1 * step] = uint8_t((2 * p1 + p0 + q1 + 2) >> 2);
    edge_q0[0] = uint8_t((2 * q1 + q0 + p1 + 2) >> 2);
}

inline void filter_sample_chroma(uint8_t *edge_q0, int step, unsigned bs,
                                 int alpha, int beta, int tc0_val) {
    if (bs < 4)
        filter_sample_chroma_bs13(edge_q0, step, alpha, beta, tc0_val);
    else
        filter_sample_chroma_bs4(edge_q0, step, alpha, beta);
}

// In-loop deblocking over a full padded picture (row stride = stride_y / stride_uv).
// Note: operates on visible dimensions with stride >= visible_width; for cropped sizes
// where width/height is not a multiple of 16, pad rows/cols up to 16*cols x 16*rows
// before filtering or pass full macroblock-aligned buffers!
inline void deblock_picture(uint8_t *y_plane, unsigned stride_y,
                            uint8_t *u_plane, uint8_t *v_plane, unsigned stride_uv,
                            unsigned cols, unsigned rows, int qp,
                            const DeblockMeta *meta) {
    const int l_alpha = deblock_alpha[qp];
    const int l_beta = deblock_beta[qp];
    const int uv_qp = chroma_qp(qp);
    const int c_alpha = deblock_alpha[uv_qp];
    const int c_beta = deblock_beta[uv_qp];

    for (unsigned mb_y = 0; mb_y < rows; ++mb_y) {
        for (unsigned mb_x = 0; mb_x < cols; ++mb_x) {
            const DeblockMeta &mq = meta[mb_y * cols + mb_x];
            unsigned bs_v[4][4]{};
            unsigned bs_h[4][4]{};

            // 1. Luma vertical edges (e = 0..3)
            for (unsigned e = 0; e < 4; ++e) {
                if (e == 0 && mb_x == 0) continue;
                const DeblockMeta &mp = (e == 0) ? meta[mb_y * cols + mb_x - 1] : mq;
                const unsigned pbx = (e == 0) ? 3u : e - 1;
                const unsigned qbx = e;
                for (unsigned seg = 0; seg < 4; ++seg) {
                    const unsigned bs = derive_bs(mp, mq, pbx, seg, qbx, seg, e == 0);
                    bs_v[e][seg] = bs;
                    if (!bs) continue;
                    const int tc0 = bs < 4 ? deblock_tc0[bs - 1][qp] : 0;
                    for (unsigned dy = 0; dy < 4; ++dy) {
                        uint8_t *q0 = y_plane + (mb_y * 16 + seg * 4 + dy) * stride_y + (mb_x * 16 + e * 4);
                        filter_sample_luma(q0, 1, bs, l_alpha, l_beta, tc0);
                    }
                }
            }

            // 2. Luma horizontal edges (e = 0..3)
            for (unsigned e = 0; e < 4; ++e) {
                if (e == 0 && mb_y == 0) continue;
                const DeblockMeta &mp = (e == 0) ? meta[(mb_y - 1) * cols + mb_x] : mq;
                const unsigned pby = (e == 0) ? 3u : e - 1;
                const unsigned qby = e;
                for (unsigned seg = 0; seg < 4; ++seg) {
                    const unsigned bs = derive_bs(mp, mq, seg, pby, seg, qby, e == 0);
                    bs_h[e][seg] = bs;
                    if (!bs) continue;
                    const int tc0 = bs < 4 ? deblock_tc0[bs - 1][qp] : 0;
                    for (unsigned dx = 0; dx < 4; ++dx) {
                        uint8_t *q0 = y_plane + (mb_y * 16 + e * 4) * stride_y + (mb_x * 16 + seg * 4 + dx);
                        filter_sample_luma(q0, int(stride_y), bs, l_alpha, l_beta, tc0);
                    }
                }
            }

            // 3. Chroma U & V vertical edges (e = 0 -> luma e=0, e = 1 -> luma e=2)
            for (unsigned plane = 0; plane < 2; ++plane) {
                uint8_t *c_plane = plane ? v_plane : u_plane;
                for (unsigned ce = 0; ce < 2; ++ce) {
                    if (ce == 0 && mb_x == 0) continue;
                    const unsigned le = ce * 2;
                    for (unsigned seg = 0; seg < 4; ++seg) {
                        const unsigned bs = bs_v[le][seg];
                        if (!bs) continue;
                        const int tc0 = bs < 4 ? deblock_tc0[bs - 1][uv_qp] : 0;
                        for (unsigned dy = 0; dy < 2; ++dy) {
                            uint8_t *q0 = c_plane + (mb_y * 8 + seg * 2 + dy) * stride_uv + (mb_x * 8 + ce * 4);
                            filter_sample_chroma(q0, 1, bs, c_alpha, c_beta, tc0);
                        }
                    }
                }
                // 4. Chroma U & V horizontal edges (ce = 0 -> luma e=0, ce = 1 -> luma e=2)
                for (unsigned ce = 0; ce < 2; ++ce) {
                    if (ce == 0 && mb_y == 0) continue;
                    const unsigned le = ce * 2;
                    for (unsigned seg = 0; seg < 4; ++seg) {
                        const unsigned bs = bs_h[le][seg];
                        if (!bs) continue;
                        const int tc0 = bs < 4 ? deblock_tc0[bs - 1][uv_qp] : 0;
                        for (unsigned dx = 0; dx < 2; ++dx) {
                            uint8_t *q0 = c_plane + (mb_y * 8 + ce * 4) * stride_uv + (mb_x * 8 + seg * 2 + dx);
                            filter_sample_chroma(q0, int(stride_uv), bs, c_alpha, c_beta, tc0);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace h264enc
