// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_math.hpp"

namespace hevcenc {

// ITU-T H.265 Table 8-16: beta and tC tables (8-bit, offset = 0).
constexpr uint8_t hevc_beta_tbl[52] = {
    0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
    6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24,
   26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56,
   58, 60, 62, 64,
};

constexpr uint8_t hevc_tc_tbl[54] = {
    0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
    0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  2,  2,  2,  2,  3,
    3,  3,  3,  4,  4,  4,  5,  5,  6,  6,  7,  8,  9, 10, 11, 13,
   14, 16, 18, 20, 22, 24,
};

// Compute HEVC boundary strength (0, 1, 2) across an 8x8 TU/PU edge between
// (ctu_p, quad_p) and (ctu_q, quad_q).
// Every 8x8 edge is a transform unit boundary when MaxTbSizeY == 8.
inline unsigned hevc_bs_edge(const DeblockMeta &mp, unsigned qp_idx,
                             const DeblockMeta &mq, unsigned qq_idx,
                             bool is_pu_boundary) {
    if (mp.is_intra || mq.is_intra)
        return 2;
    if (((mp.cbf_y_quad >> qp_idx) & 1u) || ((mq.cbf_y_quad >> qq_idx) & 1u))
        return 1;
    if (is_pu_boundary) {
        const unsigned pp = (mp.part_mode == 1u) ? (qp_idx >> 1u) : ((mp.part_mode == 2u) ? (qp_idx & 1u) : 0u);
        const unsigned qq = (mq.part_mode == 1u) ? (qq_idx >> 1u) : ((mq.part_mode == 2u) ? (qq_idx & 1u) : 0u);
        if (iabs(int(mp.mv_x[pp]) - int(mq.mv_x[qq])) >= 4 ||
            iabs(int(mp.mv_y[pp]) - int(mq.mv_y[qq])) >= 4)
            return 1;
    }
    return 0;
}

// ITU-T H.265 8.7.2.5.7 luma edge filtering on a 4-line segment.
// `base` points to sample q0 of line 0; `across` is stride perpendicular to edge,
// `along` is stride along edge.
inline void deblock_luma_4(uint8_t *base, int across, int along, int qp, unsigned bs) {
    if (bs == 0) return;
    const int beta = hevc_beta_tbl[clamp_int(qp, 0, 51)];
    const int tc = hevc_tc_tbl[clamp_int(qp + 2 * (int(bs) - 1), 0, 53)];
    if (beta == 0 || tc == 0) return;

    auto at = [&](int line, int pos) -> uint8_t & {
        return base[line * along + pos * across];
    };
    const int dp0 = iabs(int(at(0, -3)) - 2 * int(at(0, -2)) + int(at(0, -1)));
    const int dq0 = iabs(int(at(0,  2)) - 2 * int(at(0,  1)) + int(at(0,  0)));
    const int dp3 = iabs(int(at(3, -3)) - 2 * int(at(3, -2)) + int(at(3, -1)));
    const int dq3 = iabs(int(at(3,  2)) - 2 * int(at(3,  1)) + int(at(3,  0)));
    const int dp = dp0 + dp3;
    const int dq = dq0 + dq3;
    if (dp + dq >= beta) return;

    const int d0 = dp0 + dq0;
    const int d3 = dp3 + dq3;
    const bool strong =
        (2 * d0 < (beta >> 2)) && (2 * d3 < (beta >> 2)) &&
        (iabs(int(at(0, -4)) - int(at(0, -1))) + iabs(int(at(0, 0)) - int(at(0, 3))) < (beta >> 3)) &&
        (iabs(int(at(3, -4)) - int(at(3, -1))) + iabs(int(at(3, 0)) - int(at(3, 3))) < (beta >> 3)) &&
        (iabs(int(at(0, -1)) - int(at(0, 0))) < ((5 * tc + 1) >> 1)) &&
        (iabs(int(at(3, -1)) - int(at(3, 0))) < ((5 * tc + 1) >> 1));

    if (strong) {
        for (int k = 0; k < 4; ++k) {
            const int p3 = at(k, -4), p2 = at(k, -3), p1 = at(k, -2), p0 = at(k, -1);
            const int q0 = at(k,  0), q1 = at(k,  1), q2 = at(k,  2), q3 = at(k,  3);
            at(k, -1) = uint8_t(clamp_int((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0 - 2 * tc, p0 + 2 * tc));
            at(k, -2) = uint8_t(clamp_int((p2 + p1 + p0 + q0 + 2) >> 2, p1 - 2 * tc, p1 + 2 * tc));
            at(k, -3) = uint8_t(clamp_int((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2 - 2 * tc, p2 + 2 * tc));
            at(k,  0) = uint8_t(clamp_int((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0 - 2 * tc, q0 + 2 * tc));
            at(k,  1) = uint8_t(clamp_int((p0 + q0 + q1 + q2 + 2) >> 2, q1 - 2 * tc, q1 + 2 * tc));
            at(k,  2) = uint8_t(clamp_int((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2 - 2 * tc, q2 + 2 * tc));
        }
    } else {
        const int thr = (beta + (beta >> 1)) >> 3;
        const bool dep = (dp < thr);
        const bool deq = (dq < thr);
        for (int k = 0; k < 4; ++k) {
            const int p2 = at(k, -3), p1 = at(k, -2), p0 = at(k, -1);
            const int q0 = at(k,  0), q1 = at(k,  1), q2 = at(k,  2);
            const int delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if (iabs(delta) < 10 * tc) {
                const int dc = clamp_int(delta, -tc, tc);
                at(k, -1) = clip_u8(p0 + dc);
                at(k,  0) = clip_u8(q0 - dc);
                if (dep) {
                    const int dp1 = clamp_int((((p2 + p0 + 1) >> 1) - p1 + dc) >> 1, -(tc >> 1), tc >> 1);
                    at(k, -2) = clip_u8(p1 + dp1);
                }
                if (deq) {
                    const int dq1 = clamp_int((((q2 + q0 + 1) >> 1) - q1 - dc) >> 1, -(tc >> 1), tc >> 1);
                    at(k,  1) = clip_u8(q1 + dq1);
                }
            }
        }
    }
}

// ITU-T H.265 8.7.2.5.8 chroma edge filtering on a 4-sample segment (ONLY when bS == 2).
inline void deblock_chroma_4(uint8_t *base, int across, int along, int qp, unsigned bs) {
    if (bs != 2) return;
    const int qpc = chroma_qp(qp);
    const int tc = hevc_tc_tbl[clamp_int(qpc + 2, 0, 53)];
    if (tc == 0) return;
    for (int k = 0; k < 4; ++k) {
        uint8_t &p1r = base[k * along - 2 * across];
        uint8_t &p0r = base[k * along - 1 * across];
        uint8_t &q0r = base[k * along];
        uint8_t &q1r = base[k * along + 1 * across];
        const int p1 = p1r, p0 = p0r, q0 = q0r, q1 = q1r;
        const int delta = clamp_int((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -tc, tc);
        p0r = clip_u8(p0 + delta);
        q0r = clip_u8(q0 - delta);
    }
}

// Full-frame HEVC in-loop deblocking (H.265 8.7.2): all vertical 8x8 edges first, then all horizontal 8x8 edges.
inline void hevc_deblock_frame(uint8_t *y_plane, int sy, uint8_t *u_plane, int su,
                               uint8_t *v_plane, int sv,
                               const DeblockMeta *meta, unsigned cols, unsigned rows, int qp) {
    // 1. Vertical edges (x = 8, 16, 24, ..., cols*16 - 8 for luma; x = 8, 16, ..., cols*8 - 8 for chroma)
    for (unsigned cy = 0; cy < rows; ++cy) {
        for (unsigned cx = 0; cx < cols; ++cx) {
            const DeblockMeta &cur = meta[cy * cols + cx];
            // Left CTU boundary (x = cx * 16)
            if (cx > 0) {
                const DeblockMeta &left = meta[cy * cols + (cx - 1)];
                const unsigned bs_top = hevc_bs_edge(left, 1, cur, 0, true);
                const unsigned bs_bot = hevc_bs_edge(left, 3, cur, 2, true);
                deblock_luma_4(y_plane + (cy * 16 + 0) * sy + cx * 16, 1, sy, qp, bs_top);
                deblock_luma_4(y_plane + (cy * 16 + 4) * sy + cx * 16, 1, sy, qp, bs_top);
                deblock_luma_4(y_plane + (cy * 16 + 8) * sy + cx * 16, 1, sy, qp, bs_bot);
                deblock_luma_4(y_plane + (cy * 16 + 12) * sy + cx * 16, 1, sy, qp, bs_bot);
                // Chroma vertical boundary at x_c = cx * 8 (8x8 chroma grid = CTU boundary)
                deblock_chroma_4(u_plane + (cy * 8 + 0) * su + cx * 8, 1, su, qp, bs_top);
                deblock_chroma_4(u_plane + (cy * 8 + 4) * su + cx * 8, 1, su, qp, bs_bot);
                deblock_chroma_4(v_plane + (cy * 8 + 0) * sv + cx * 8, 1, sv, qp, bs_top);
                deblock_chroma_4(v_plane + (cy * 8 + 4) * sv + cx * 8, 1, sv, qp, bs_bot);
            }
            // Internal CTU vertical edge (x = cx * 16 + 8, luma only)
            {
                const bool v_pu = (cur.part_mode == 2u);
                const unsigned bs_top = hevc_bs_edge(cur, 0, cur, 1, v_pu);
                const unsigned bs_bot = hevc_bs_edge(cur, 2, cur, 3, v_pu);
                deblock_luma_4(y_plane + (cy * 16 + 0) * sy + cx * 16 + 8, 1, sy, qp, bs_top);
                deblock_luma_4(y_plane + (cy * 16 + 4) * sy + cx * 16 + 8, 1, sy, qp, bs_top);
                deblock_luma_4(y_plane + (cy * 16 + 8) * sy + cx * 16 + 8, 1, sy, qp, bs_bot);
                deblock_luma_4(y_plane + (cy * 16 + 12) * sy + cx * 16 + 8, 1, sy, qp, bs_bot);
            }
        }
    }

    // 2. Horizontal edges (y = 8, 16, 24, ..., rows*16 - 8 for luma; y = 8, 16, ..., rows*8 - 8 for chroma)
    for (unsigned cy = 0; cy < rows; ++cy) {
        for (unsigned cx = 0; cx < cols; ++cx) {
            const DeblockMeta &cur = meta[cy * cols + cx];
            // Top CTU boundary (y = cy * 16)
            if (cy > 0) {
                const DeblockMeta &above = meta[(cy - 1) * cols + cx];
                const unsigned bs_l = hevc_bs_edge(above, 2, cur, 0, true);
                const unsigned bs_r = hevc_bs_edge(above, 3, cur, 1, true);
                deblock_luma_4(y_plane + cy * 16 * sy + cx * 16 + 0, sy, 1, qp, bs_l);
                deblock_luma_4(y_plane + cy * 16 * sy + cx * 16 + 4, sy, 1, qp, bs_l);
                deblock_luma_4(y_plane + cy * 16 * sy + cx * 16 + 8, sy, 1, qp, bs_r);
                deblock_luma_4(y_plane + cy * 16 * sy + cx * 16 + 12, sy, 1, qp, bs_r);
                // Chroma horizontal boundary at y_c = cy * 8
                deblock_chroma_4(u_plane + cy * 8 * su + cx * 8 + 0, su, 1, qp, bs_l);
                deblock_chroma_4(u_plane + cy * 8 * su + cx * 8 + 4, su, 1, qp, bs_r);
                deblock_chroma_4(v_plane + cy * 8 * sv + cx * 8 + 0, sv, 1, qp, bs_l);
                deblock_chroma_4(v_plane + cy * 8 * sv + cx * 8 + 4, sv, 1, qp, bs_r);
            }
            // Internal CTU horizontal edge (y = cy * 16 + 8, luma only)
            {
                const bool h_pu = (cur.part_mode == 1u);
                const unsigned bs_l = hevc_bs_edge(cur, 0, cur, 2, h_pu);
                const unsigned bs_r = hevc_bs_edge(cur, 1, cur, 3, h_pu);
                deblock_luma_4(y_plane + (cy * 16 + 8) * sy + cx * 16 + 0, sy, 1, qp, bs_l);
                deblock_luma_4(y_plane + (cy * 16 + 8) * sy + cx * 16 + 4, sy, 1, qp, bs_l);
                deblock_luma_4(y_plane + (cy * 16 + 8) * sy + cx * 16 + 8, sy, 1, qp, bs_r);
                deblock_luma_4(y_plane + (cy * 16 + 8) * sy + cx * 16 + 12, sy, 1, qp, bs_r);
            }
        }
    }
}

}  // namespace hevcenc
