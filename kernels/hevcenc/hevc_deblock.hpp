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

// ITU-T H.265 8.7.2.5.7 luma edge filtering on a 4-line vertical edge (across=1, along=sy).
inline void deblock_luma_4_v(uint8_t *r0, int sy, int beta, int tc) {
    if (beta == 0 || tc == 0) return;
    uint8_t *r3 = r0 + 3 * sy;
    const int dp0 = iabs(int(r0[-3]) - (int(r0[-2]) << 1) + int(r0[-1]));
    const int dq0 = iabs(int(r0[ 2]) - (int(r0[ 1]) << 1) + int(r0[ 0]));
    const int dp3 = iabs(int(r3[-3]) - (int(r3[-2]) << 1) + int(r3[-1]));
    const int dq3 = iabs(int(r3[ 2]) - (int(r3[ 1]) << 1) + int(r3[ 0]));
    const int dp = dp0 + dp3, dq = dq0 + dq3;
    if (dp + dq >= beta) return;

    const int b4 = beta >> 2, b8 = beta >> 3, tc5 = (5 * tc + 1) >> 1;
    const bool strong =
        ((dp0 + dq0) << 1) < b4 && ((dp3 + dq3) << 1) < b4 &&
        (iabs(int(r0[-4]) - int(r0[-1])) + iabs(int(r0[0]) - int(r0[3])) < b8) &&
        (iabs(int(r3[-4]) - int(r3[-1])) + iabs(int(r3[0]) - int(r3[3])) < b8) &&
        (iabs(int(r0[-1]) - int(r0[0])) < tc5) &&
        (iabs(int(r3[-1]) - int(r3[0])) < tc5);

    uint8_t *p = r0;
    if (strong) {
        const int tc2 = tc << 1;
        for (int k = 0; k < 4; ++k, p += sy) {
            const int p3 = p[-4], p2 = p[-3], p1 = p[-2], p0 = p[-1];
            const int q0 = p[ 0], q1 = p[ 1], q2 = p[ 2], q3 = p[ 3];
            p[-1] = uint8_t(clamp_int((p2 + ((p1 + p0 + q0) << 1) + q1 + 4) >> 3, p0 - tc2, p0 + tc2));
            p[-2] = uint8_t(clamp_int((p2 + p1 + p0 + q0 + 2) >> 2, p1 - tc2, p1 + tc2));
            p[-3] = uint8_t(clamp_int(((p3 << 1) + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2 - tc2, p2 + tc2));
            p[ 0] = uint8_t(clamp_int((p1 + ((p0 + q0 + q1) << 1) + q2 + 4) >> 3, q0 - tc2, q0 + tc2));
            p[ 1] = uint8_t(clamp_int((p0 + q0 + q1 + q2 + 2) >> 2, q1 - tc2, q1 + tc2));
            p[ 2] = uint8_t(clamp_int((p0 + q0 + q1 + 3 * q2 + (q3 << 1) + 4) >> 3, q2 - tc2, q2 + tc2));
        }
    } else {
        const int thr = (beta + (beta >> 1)) >> 3;
        const bool dep = (dp < thr), deq = (dq < thr);
        const int tc10 = 10 * tc, tch = tc >> 1;
        for (int k = 0; k < 4; ++k, p += sy) {
            const int p2 = p[-3], p1 = p[-2], p0 = p[-1];
            const int q0 = p[ 0], q1 = p[ 1], q2 = p[ 2];
            const int d0 = q0 - p0, d1 = q1 - p1;
            const int delta = (((d0 << 3) + d0) - ((d1 << 1) + d1) + 8) >> 4;
            if (iabs(delta) < tc10) {
                const int dc = clamp_int(delta, -tc, tc);
                p[-1] = clip_u8(p0 + dc);
                p[ 0] = clip_u8(q0 - dc);
                if (dep) p[-2] = clip_u8(p1 + clamp_int((((p2 + p0 + 1) >> 1) - p1 + dc) >> 1, -tch, tch));
                if (deq) p[ 1] = clip_u8(q1 + clamp_int((((q2 + q0 + 1) >> 1) - q1 - dc) >> 1, -tch, tch));
            }
        }
    }
}

// ITU-T H.265 8.7.2.5.7 luma edge filtering on a 4-sample horizontal edge (across=sy, along=1).
inline void deblock_luma_4_h(uint8_t *rq0, int sy, int beta, int tc) {
    if (beta == 0 || tc == 0) return;
    uint8_t *rp0 = rq0 - sy, *rp1 = rp0 - sy, *rp2 = rp1 - sy;
    uint8_t *rq1 = rq0 + sy, *rq2 = rq1 + sy;
    const int dp0 = iabs(int(rp2[0]) - (int(rp1[0]) << 1) + int(rp0[0]));
    const int dq0 = iabs(int(rq2[0]) - (int(rq1[0]) << 1) + int(rq0[0]));
    const int dp3 = iabs(int(rp2[3]) - (int(rp1[3]) << 1) + int(rp0[3]));
    const int dq3 = iabs(int(rq2[3]) - (int(rq1[3]) << 1) + int(rq0[3]));
    const int dp = dp0 + dp3, dq = dq0 + dq3;
    if (dp + dq >= beta) return;

    const int b4 = beta >> 2, b8 = beta >> 3, tc5 = (5 * tc + 1) >> 1;
    uint8_t *rp3 = rp2 - sy, *rq3 = rq2 + sy;
    const bool strong =
        ((dp0 + dq0) << 1) < b4 && ((dp3 + dq3) << 1) < b4 &&
        (iabs(int(rp3[0]) - int(rp0[0])) + iabs(int(rq0[0]) - int(rq3[0])) < b8) &&
        (iabs(int(rp3[3]) - int(rp0[3])) + iabs(int(rq0[3]) - int(rq3[3])) < b8) &&
        (iabs(int(rp0[0]) - int(rq0[0])) < tc5) &&
        (iabs(int(rp0[3]) - int(rq0[3])) < tc5);

    if (strong) {
        const int tc2 = tc << 1;
        for (int k = 0; k < 4; ++k) {
            const int p3 = rp3[k], p2 = rp2[k], p1 = rp1[k], p0 = rp0[k];
            const int q0 = rq0[k], q1 = rq1[k], q2 = rq2[k], q3 = rq3[k];
            rp0[k] = uint8_t(clamp_int((p2 + ((p1 + p0 + q0) << 1) + q1 + 4) >> 3, p0 - tc2, p0 + tc2));
            rp1[k] = uint8_t(clamp_int((p2 + p1 + p0 + q0 + 2) >> 2, p1 - tc2, p1 + tc2));
            rp2[k] = uint8_t(clamp_int(((p3 << 1) + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2 - tc2, p2 + tc2));
            rq0[k] = uint8_t(clamp_int((p1 + ((p0 + q0 + q1) << 1) + q2 + 4) >> 3, q0 - tc2, q0 + tc2));
            rq1[k] = uint8_t(clamp_int((p0 + q0 + q1 + q2 + 2) >> 2, q1 - tc2, q1 + tc2));
            rq2[k] = uint8_t(clamp_int((p0 + q0 + q1 + 3 * q2 + (q3 << 1) + 4) >> 3, q2 - tc2, q2 + tc2));
        }
    } else {
        const int thr = (beta + (beta >> 1)) >> 3;
        const bool dep = (dp < thr), deq = (dq < thr);
        const int tc10 = 10 * tc, tch = tc >> 1;
        for (int k = 0; k < 4; ++k) {
            const int p2 = rp2[k], p1 = rp1[k], p0 = rp0[k];
            const int q0 = rq0[k], q1 = rq1[k], q2 = rq2[k];
            const int d0 = q0 - p0, d1 = q1 - p1;
            const int delta = (((d0 << 3) + d0) - ((d1 << 1) + d1) + 8) >> 4;
            if (iabs(delta) < tc10) {
                const int dc = clamp_int(delta, -tc, tc);
                rp0[k] = clip_u8(p0 + dc);
                rq0[k] = clip_u8(q0 - dc);
                if (dep) rp1[k] = clip_u8(p1 + clamp_int((((p2 + p0 + 1) >> 1) - p1 + dc) >> 1, -tch, tch));
                if (deq) rq1[k] = clip_u8(q1 + clamp_int((((q2 + q0 + 1) >> 1) - q1 - dc) >> 1, -tch, tch));
            }
        }
    }
}

inline void deblock_chroma_4_v(uint8_t *r0, int su, int tc) {
    if (tc == 0) return;
    for (int k = 0; k < 4; ++k, r0 += su) {
        const int p1 = r0[-2], p0 = r0[-1], q0 = r0[0], q1 = r0[1];
        const int delta = clamp_int((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -tc, tc);
        r0[-1] = clip_u8(p0 + delta);
        r0[ 0] = clip_u8(q0 - delta);
    }
}

inline void deblock_chroma_4_h(uint8_t *rq0, int su, int tc) {
    if (tc == 0) return;
    uint8_t *rp0 = rq0 - su, *rp1 = rp0 - su, *rq1 = rq0 + su;
    for (int k = 0; k < 4; ++k) {
        const int p1 = rp1[k], p0 = rp0[k], q0 = rq0[k], q1 = rq1[k];
        const int delta = clamp_int((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -tc, tc);
        rp0[k] = clip_u8(p0 + delta);
        rq0[k] = clip_u8(q0 - delta);
    }
}

// ITU-T H.265 8.7.2.5.7 luma edge filtering on a 4-line segment.
inline void deblock_luma_4(uint8_t *base, int across, int along, int qp, unsigned bs) {
    if (bs == 0) return;
    const int beta = hevc_beta_tbl[clamp_int(qp, 0, 51)];
    const int tc = hevc_tc_tbl[clamp_int(qp + 2 * (int(bs) - 1), 0, 53)];
    if (across == 1) deblock_luma_4_v(base, along, beta, tc);
    else deblock_luma_4_h(base, across, beta, tc);
}

// ITU-T H.265 8.7.2.5.8 chroma edge filtering on a 4-sample segment (ONLY when bS == 2).
inline void deblock_chroma_4(uint8_t *base, int across, int along, int qp, unsigned bs) {
    if (bs != 2) return;
    const int qpc = chroma_qp(qp);
    const int tc = hevc_tc_tbl[clamp_int(qpc + 2, 0, 53)];
    if (across == 1) deblock_chroma_4_v(base, along, tc);
    else deblock_chroma_4_h(base, across, tc);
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
