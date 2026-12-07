// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

/* Freestanding VP9 Profile 0 normative in-loop filter (ONLY_4X4, sharpness=0, deltas off). */
#ifndef VP9ENC_V5_LOOP_H
#define VP9ENC_V5_LOOP_H

#include <stdint.h>

static inline int vp9_v5_abs_i(int v) {
    int m = v >> 31;
    return (v ^ m) - m;
}

static inline int vp9_v5_clip_s8(int v) {
    if (v < -128) v = -128;
    if (v > 127) v = 127;
    return v;
}

static inline uint8_t vp9_v5_clip_u8(int v) {
    return (uint8_t)((v & ~255) ? ((-v) >> 31 & 255) : v);
}

static inline __attribute__((always_inline)) void vp9_v5_filter_edge_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh, int kind)
{
    int p0 = q[-step], q0 = q[0];
    int pq0 = vp9_v5_abs_i(p0 - q0);
    if (2 * pq0 > blimit) return;
    int p1 = q[-2 * step], q1 = q[step];
    int dp10 = vp9_v5_abs_i(p1 - p0), dq10 = vp9_v5_abs_i(q1 - q0);
    if (dp10 > limit || dq10 > limit || 2 * pq0 + (vp9_v5_abs_i(p1 - q1) >> 1) > blimit) {
        return;
    }
    if (!kind && p0 == q0 && p1 == q1) return;
    int p3 = q[-4 * step], p2 = q[-3 * step], q2 = q[2 * step], q3 = q[3 * step];
    if (vp9_v5_abs_i(p3 - p2) > limit || vp9_v5_abs_i(p2 - p1) > limit ||
        vp9_v5_abs_i(q2 - q1) > limit || vp9_v5_abs_i(q3 - q2) > limit) {
        return;
    }

    if (kind == 1 &&
        dp10 <= 1 && vp9_v5_abs_i(p2 - p0) <= 1 && vp9_v5_abs_i(p3 - p0) <= 1 &&
        dq10 <= 1 && vp9_v5_abs_i(q2 - q0) <= 1 && vp9_v5_abs_i(q3 - q0) <= 1) {
        q[-3 * step] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
        q[-2 * step] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
        q[-step]     = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
        q[0]         = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
        q[step]      = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
        q[2 * step]  = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
        return;
    }

    int hev = (dp10 > thresh || dq10 > thresh);
    int f = vp9_v5_clip_s8((hev ? vp9_v5_clip_s8(p1 - q1) : 0) + 3 * (q0 - p0));
    int f1 = vp9_v5_clip_s8(f + 4) >> 3;
    int f2 = vp9_v5_clip_s8(f + 3) >> 3;
    q[-step] = vp9_v5_clip_u8(p0 + f2);
    q[0]     = vp9_v5_clip_u8(q0 - f1);
    if (!hev) {
        int f3 = (f1 + 1) >> 1;
        q[-2 * step] = vp9_v5_clip_u8(p1 + f3);
        q[step]      = vp9_v5_clip_u8(q1 - f3);
    }
}

static __attribute__((noinline, unused)) void vp9_v5_loop_filter_sb_plane(
    uint8_t *ptr_at_sb, int stride,
    unsigned sub, unsigned sbx, unsigned sby,
    unsigned mi_cols, unsigned mi_rows,
    unsigned level, const uint8_t sb_skip_inter[64])
{
    if (level == 0u) return;
    int limit = (int)level;
    int blimit = 3 * (int)level + 4;
    int thresh = (int)(level >> 4);
    unsigned size = 64u >> sub;
    unsigned n_edges = size >> 2;
    unsigned max_x = mi_cols * 8u;
    unsigned max_y = mi_rows * 8u;
    unsigned x0_px = sbx * 64u;
    unsigned y0_px = sby * 64u;
    unsigned odd_col_edge = (sub && (mi_cols & 1u)) ? 1u : 0u;

    /* Pass 0: Vertical edges (step = 1) */
    for (unsigned edge = 0u; edge < n_edges; ++edge) {
        unsigned normal = x0_px + ((edge * 4u) << sub);
        if (normal == 0u || normal >= max_x) continue;
        unsigned col = (normal >> (3u + sub)) << sub;
        unsigned col_in_16 = ((col & ~1u) + 1u < mi_cols) ? 1u : 0u;
        int kind = ((edge & 7u) == 0u) ? 1 : 0;
        unsigned loc_x = edge * 4u;
        unsigned col_sb = col & 7u;

        for (unsigned first = 0u; first < size; first += 4u) {
            unsigned along = y0_px + (first << sub);
            if (along >= max_y) break;
            unsigned row = (along >> (3u + sub)) << sub;
            unsigned pred_dim = (col_in_16 && ((row & ~1u) + 1u < mi_rows)) ? 16u : (8u << sub);
            if (((normal & (pred_dim - 1u)) != 0u) && sb_skip_inter[(row & 7u) * 8u + col_sb]) continue;

            uint8_t *q = ptr_at_sb + (int)first * stride + (int)loc_x;
            vp9_v5_filter_edge_1d(q, 1, limit, blimit, thresh, kind); q += stride;
            vp9_v5_filter_edge_1d(q, 1, limit, blimit, thresh, kind); q += stride;
            vp9_v5_filter_edge_1d(q, 1, limit, blimit, thresh, kind); q += stride;
            vp9_v5_filter_edge_1d(q, 1, limit, blimit, thresh, kind);
        }
    }

    /* Pass 1: Horizontal edges (step = stride) */
    for (unsigned edge = 0u; edge < n_edges; ++edge) {
        unsigned normal = y0_px + ((edge * 4u) << sub);
        if (normal == 0u || normal >= max_y) continue;
        unsigned row = (normal >> (3u + sub)) << sub;
        unsigned row_in_16 = ((row & ~1u) + 1u < mi_rows) ? 1u : 0u;
        int kind = ((edge & 7u) == 0u) ? 1 : 0;
        unsigned loc_y = edge * 4u;
        unsigned row_sb_off = (row & 7u) * 8u;
        int odd_h_edge = (odd_col_edge && (edge & 1u)) ? 1 : 0;
        uint8_t *row_ptr = ptr_at_sb + (int)loc_y * stride;

        for (unsigned first = 0u; first < size; first += 4u) {
            unsigned along = x0_px + (first << sub);
            if (along >= max_x) break;
            unsigned col = (along >> (3u + sub)) << sub;
            unsigned pred_dim = (row_in_16 && ((col & ~1u) + 1u < mi_cols)) ? 16u : (8u << sub);
            if ((normal & (pred_dim - 1u)) != 0u) {
                if ((odd_h_edge && along + 8u >= max_x) || sb_skip_inter[row_sb_off + (col & 7u)]) continue;
            }

            uint8_t *q = row_ptr + (int)first;
            vp9_v5_filter_edge_1d(q, stride, limit, blimit, thresh, kind);
            vp9_v5_filter_edge_1d(q + 1, stride, limit, blimit, thresh, kind);
            vp9_v5_filter_edge_1d(q + 2, stride, limit, blimit, thresh, kind);
            vp9_v5_filter_edge_1d(q + 3, stride, limit, blimit, thresh, kind);
        }
    }
}

static inline unsigned vp9_v5_det_lf_level(unsigned base_q_idx)
{
    unsigned L = base_q_idx >> 2;
    return L > 63u ? 63u : L;
}

static inline unsigned vp9_v5_candidate_levels(unsigned base_q_idx, unsigned out[3])
{
    unsigned L = base_q_idx >> 2;
    if (L > 63u) L = 63u;
    unsigned L2 = L + 4u;
    if (L2 > 63u) L2 = 63u;
    out[0] = 0u;
    unsigned n = 1u;
    if (L != 0u) out[n++] = L;
    if (L2 != out[n - 1u]) out[n++] = L2;
    return n;
}

#endif /* VP9ENC_V5_LOOP_H */
