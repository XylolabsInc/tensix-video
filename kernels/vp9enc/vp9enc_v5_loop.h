/* Freestanding VP9 Profile 0 Stage V4 normative in-loop filter (ONLY_4X4, sharpness=0, deltas off). */
#ifndef VP9ENC_V5_LOOP_H
#define VP9ENC_V5_LOOP_H

#include <stdint.h>

static inline int vp9_v5_abs_i(int v) { return v < 0 ? -v : v; }

static inline int vp9_v5_clip_s8(int v) {
    return v < -128 ? -128 : v > 127 ? 127 : v;
}

static inline uint8_t vp9_v5_clip_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

/* Filter one 1D line across an edge at q (p3..p0 at q[-4*step..-step], q0..q3 at q[0..3*step]).
 * kind == 0: 4-tap narrow filter (modifies p1..q1).
 * kind == 1: 8-tap flat8 / narrow filter (modifies p2..q2 if flat8, else p1..q1).
 */
static inline __attribute__((always_inline)) void vp9_v5_filter_edge_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh, int kind)
{
    int p1 = q[-2 * step], p0 = q[-step], q0 = q[0], q1 = q[step];
    if (vp9_v5_abs_i(p1 - p0) > limit || vp9_v5_abs_i(q1 - q0) > limit ||
        2 * vp9_v5_abs_i(p0 - q0) + (vp9_v5_abs_i(p1 - q1) >> 1) > blimit) {
        return;
    }
    int p3 = q[-4 * step], p2 = q[-3 * step], q2 = q[2 * step], q3 = q[3 * step];
    if (vp9_v5_abs_i(p3 - p2) > limit || vp9_v5_abs_i(p2 - p1) > limit ||
        vp9_v5_abs_i(q2 - q1) > limit || vp9_v5_abs_i(q3 - q2) > limit) {
        return;
    }

    if (kind == 1 &&
        vp9_v5_abs_i(p1 - p0) <= 1 && vp9_v5_abs_i(p2 - p0) <= 1 && vp9_v5_abs_i(p3 - p0) <= 1 &&
        vp9_v5_abs_i(q1 - q0) <= 1 && vp9_v5_abs_i(q2 - q0) <= 1 && vp9_v5_abs_i(q3 - q0) <= 1) {
        q[-3 * step] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
        q[-2 * step] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
        q[-step]     = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
        q[0]         = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
        q[step]      = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
        q[2 * step]  = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
        return;
    }

    int hev = (vp9_v5_abs_i(p1 - p0) > thresh || vp9_v5_abs_i(q1 - q0) > thresh);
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

/* Filter one SB (sbx, sby) on a plane inside an L1/RAM tile buffer with origin (ox, oy) and pitch.
 * tile points to pixel (sbx*S - 4, sby*S - 4) when padded, OR to plane origin (0,0) when full-plane!
 * To support both seamlessly, pass ptr_at_sb = pointer to pixel (sbx*S, sby*S) with row pitch `stride`.
 * Requires valid pixels at [-4..S-1] vertically (if sby>0) and [-4..S-1] horizontally (if sbx>0).
 * sb_skip_inter[64]: per-MI (ref != INTRA && skip != 0) for this SB.
 */
static inline void vp9_v5_loop_filter_sb_plane(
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

    for (unsigned horiz = 0u; horiz < 2u; ++horiz) {
        unsigned normal_mis = horiz ? mi_rows : mi_cols;
        unsigned along_mis = horiz ? mi_cols : mi_rows;
        unsigned normal_origin = 8u * (horiz ? sby : sbx) * 8u; /* in luma pixels */
        unsigned along_origin = 8u * (horiz ? sbx : sby) * 8u;
        int step = horiz ? stride : 1;

        for (unsigned edge = 0u; edge < (size >> 2); ++edge) {
            unsigned normal = normal_origin + ((edge * 4u) << sub);
            if (normal == 0u || normal >= normal_mis * 8u) continue;

            for (unsigned first = 0u; first < size; first += 4u) {
                unsigned along = along_origin + (first << sub);
                if (along >= along_mis * 8u) break;

                unsigned x = horiz ? along : normal;
                unsigned y = horiz ? normal : along;
                unsigned col = (x >> (3u + sub)) << sub;
                unsigned row = (y >> (3u + sub)) << sub;

                /* In our encoder, blocks are B16X16 except at odd right/bottom MI edge (B8X8). */
                unsigned cell_w = ((col & ~1u) + 1u < mi_cols && (row & ~1u) + 1u < mi_rows) ? 16u : 8u;
                unsigned cell_h = cell_w;
                unsigned pred_dim = horiz ? cell_h : cell_w;
                if (pred_dim < (8u << sub)) pred_dim = (8u << sub);

                int block_edge = ((normal & (pred_dim - 1u)) == 0u);
                int tx_edge = 1;
                if (horiz && sub && (mi_cols & 1u) && (edge & 1u) && x + 8u >= mi_cols * 8u) {
                    tx_edge = 0;
                }
                uint8_t skip_inter = sb_skip_inter[(row & 7u) * 8u + (col & 7u)];
                if (!block_edge && !(tx_edge && !skip_inter)) continue;

                int kind = ((edge & 7u) == 0u) ? 1 : 0;
                unsigned loc_y = horiz ? (edge * 4u) : first;
                unsigned loc_x = horiz ? first : (edge * 4u);
                for (unsigned j = 0u; j < 4u; ++j) {
                    uint8_t *q = ptr_at_sb + (int)(loc_y + (horiz ? 0u : j)) * stride
                                           + (int)(loc_x + (horiz ? j : 0u));
                    vp9_v5_filter_edge_1d(q, step, limit, blimit, thresh, kind);
                }
            }
        }
    }
}

/* Compute candidate loop filter levels for base_q_idx: {0, L, min(63, L+4)} with L = min(63, q/4). */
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
