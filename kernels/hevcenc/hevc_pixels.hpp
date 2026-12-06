// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#pragma once

#include "hevc_math.hpp"

namespace hevcenc {

struct CtuNeighbors {
    bool has_left;
    bool has_above;
    bool has_above_right;
    bool has_above_left;
    uint8_t left_y[16], left_u[8], left_v[8];
    uint8_t above_y[16], above_u[8], above_v[8];
    uint8_t above_right_y[16], above_right_u[8], above_right_v[8];
    uint8_t tl_y, tl_u, tl_v;
    MotionInfo mv_a1, mv_b1, mv_b0, mv_b2;
};

struct CtuPixels {
    uint8_t source[384];
};

// Reference search window around current 16x16 CTU covering [-64, +64] quarter-luma MVs
// with exact 8-tap luma halo (-3..+4) and 4-tap chroma halo (-1..+2).
struct RefWindow {
    uint8_t y[56 * 56];  // origin (-20, -20) -> [-20 .. +35] = 56
    uint8_t u[28 * 28];  // origin (-10, -10) -> [-10 .. +17] = 28
    uint8_t v[28 * 28];
};

// Lightweight zero-copy view into RefWindow or an L1 row reference strip.
// Pointers address collocated CTU (0, 0) with valid luma halo [-20..+35] and chroma halo [-10..+17].
struct RefView {
    const uint8_t *y;
    const uint8_t *u;
    const uint8_t *v;
    int y_stride;
    int uv_stride;
};

inline RefView make_ref_view(const RefWindow &r) {
    return {r.y + 20 * 56 + 20, r.u + 10 * 28 + 10, r.v + 10 * 28 + 10, 56, 28};
}

struct Mv {
    int16_t x, y;
};

inline bool same_mv(Mv a, Mv b) { return a.x == b.x && a.y == b.y; }

// ITU-T H.265 Table 8-11: 8-tap luma quarter-pel interpolation filter coefficients.
constexpr int8_t luma_qpel_flt[3][8] = {
    {-1,  4, -10, 58, 17,  -5,  1,  0},  // frac = 1 (1/4)
    {-1,  4, -11, 40, 40, -11,  4, -1},  // frac = 2 (2/4)
    { 0,  1,  -5, 17, 58, -10,  4, -1},  // frac = 3 (3/4)
};

// ITU-T H.265 Table 8-12: 4-tap chroma eighth-pel interpolation filter coefficients.
constexpr int8_t chroma_epel_flt[7][4] = {
    {-2, 58, 10, -2},  // frac = 1
    {-4, 54, 16, -2},  // frac = 2
    {-6, 46, 28, -4},  // frac = 3
    {-4, 36, 36, -4},  // frac = 4
    {-4, 28, 46, -6},  // frac = 5
    {-2, 16, 54, -4},  // frac = 6
    {-2, 10, 58, -2},  // frac = 7
};

// ITU-T H.265 8.5.3.2.2 Spatial Merge candidate list (max_num_merge_cand = 5, 1 L0 ref, TMVP off).
inline void derive_merge_list(const CtuNeighbors &nb, Mv cand[5]) {
    const bool ha1 = nb.has_left && nb.mv_a1.is_inter;
    const bool hb1 = nb.has_above && nb.mv_b1.is_inter;
    const bool hb0 = nb.has_above_right && nb.mv_b0.is_inter;
    const bool hb2 = nb.has_above_left && nb.mv_b2.is_inter;
    const Mv a1{nb.mv_a1.mv_x, nb.mv_a1.mv_y};
    const Mv b1{nb.mv_b1.mv_x, nb.mv_b1.mv_y};
    const Mv b0{nb.mv_b0.mv_x, nb.mv_b0.mv_y};
    const Mv b2{nb.mv_b2.mv_x, nb.mv_b2.mv_y};

    unsigned n = 0;
    if (ha1) cand[n++] = a1;
    if (hb1 && (!ha1 || !same_mv(a1, b1))) cand[n++] = b1;
    if (hb0 && (!hb1 || !same_mv(b1, b0))) cand[n++] = b0;
    if (n < 4 && hb2 && (!ha1 || !same_mv(a1, b2)) && (!hb1 || !same_mv(b1, b2)))
        cand[n++] = b2;
    while (n < 5) cand[n++] = Mv{0, 0};
}

// ITU-T H.265 8.5.3.2.6 Spatial AMVP candidate list (2 candidates, 1 L0 ref, TMVP off).
inline void derive_amvp_list(const CtuNeighbors &nb, Mv cand[2]) {
    const bool ha = nb.has_left && nb.mv_a1.is_inter;
    const Mv a{nb.mv_a1.mv_x, nb.mv_a1.mv_y};

    bool hb = false;
    Mv b{0, 0};
    if (nb.has_above_right && nb.mv_b0.is_inter) {
        hb = true; b = Mv{nb.mv_b0.mv_x, nb.mv_b0.mv_y};
    } else if (nb.has_above && nb.mv_b1.is_inter) {
        hb = true; b = Mv{nb.mv_b1.mv_x, nb.mv_b1.mv_y};
    } else if (nb.has_above_left && nb.mv_b2.is_inter) {
        hb = true; b = Mv{nb.mv_b2.mv_x, nb.mv_b2.mv_y};
    }

    unsigned n = 0;
    if (ha) cand[n++] = a;
    if (hb && (!ha || !same_mv(a, b))) cand[n++] = b;
    while (n < 2) cand[n++] = Mv{0, 0};
}

inline unsigned z_index_4x4(unsigned bx, unsigned by) {
    return ((by & 2) << 2) | ((bx & 2) << 1) | ((by & 1) << 1) | (bx & 1);
}

inline bool ref_sample_avail(int sx, int sy, int bx, int by, bool is_chroma,
                             const CtuNeighbors &nb) {
    const int side = is_chroma ? 8 : 16;
    if (sx < -1 || sy < -1 || sx >= 2 * side || sy >= 2 * side) return false;
    if (sy == -1) {
        if (sx == -1) return nb.has_above_left;
        if (sx < side) return nb.has_above;
        return nb.has_above_right;
    }
    if (sx == -1) return sy < side && nb.has_left;
    if (sx >= side || sy >= side) return false;
    const unsigned shift = is_chroma ? 1u : 2u;
    return z_index_4x4(unsigned(sx) >> shift, unsigned(sy) >> shift) <
           z_index_4x4(unsigned(bx) >> shift, unsigned(by) >> shift);
}

inline uint8_t fetch_ref_sample(int sx, int sy, bool is_chroma, unsigned plane,
                                const CtuNeighbors &nb, const uint8_t *cur_plane) {
    const int side = is_chroma ? 8 : 16;
    if (sy == -1) {
        if (sx == -1) return plane == 0 ? nb.tl_y : (plane == 1 ? nb.tl_u : nb.tl_v);
        if (sx < side) return plane == 0 ? nb.above_y[sx] : (plane == 1 ? nb.above_u[sx] : nb.above_v[sx]);
        return plane == 0 ? nb.above_right_y[sx - side]
                          : (plane == 1 ? nb.above_right_u[sx - side] : nb.above_right_v[sx - side]);
    }
    if (sx == -1) return plane == 0 ? nb.left_y[sy] : (plane == 1 ? nb.left_u[sy] : nb.left_v[sy]);
    return cur_plane[sy * side + sx];
}

// Fast exact H.265 8.4.4.2.2 reference sample substitution for 4x4/8x8 TBs inside 16x16 luma / 8x8 chroma CTU.
// Zero per-pixel z_index_4x4 calls; bit-identical to general ref_sample_avail + fetch_ref_sample.
inline void build_intra_ref(uint8_t ref[33], int bx, int by, int n,
                            unsigned plane, const CtuNeighbors &nb, const uint8_t *cur_plane) {
    const int side = plane ? 8 : 16;
    const int n2 = 2 * n;
    const uint8_t *nb_left = plane == 0 ? nb.left_y : (plane == 1 ? nb.left_u : nb.left_v);
    const uint8_t *nb_above = plane == 0 ? nb.above_y : (plane == 1 ? nb.above_u : nb.above_v);
    const uint8_t *nb_ar = plane == 0 ? nb.above_right_y : (plane == 1 ? nb.above_right_u : nb.above_right_v);
    const uint8_t nb_tl = plane == 0 ? nb.tl_y : (plane == 1 ? nb.tl_u : nb.tl_v);

    // Determine segment availability (all 5 segments are contiguous in valid HEVC Z-order TBs!):
    // 1. Lower-left (i = 0..n-1, sy = by+2n-1 .. by+n):
    //    If bx == 0: available iff nb.has_left && by + n < side (only rows < side exist).
    //    If bx > 0: available iff by + n < side && z(bx-1, by+n) < z(bx, by).
    //      For luma n=8: by+8 < 16 => by==0, bx==8 => z(1,2)=8 vs z(2,0)=4 -> FALSE.
    //      For luma n=4: by+4 < 16: check z(bx-1, by+4) < z(bx, by).
    //      For chroma n=4: by+4 < 8 => by==0, bx==4 => z(1,2)=8 vs z(2,0)=4 -> FALSE.
    const int shift = plane ? 1 : 2;
    const unsigned z_cur = z_index_4x4(unsigned(bx) >> shift, unsigned(by) >> shift);
    bool av_ll = false;
    if (by + n < side) {
        if (bx == 0) av_ll = nb.has_left;
        else av_ll = z_index_4x4(unsigned(bx - 1) >> shift, unsigned(by + n) >> shift) < z_cur;
    }
    // 2. Left (i = n..2n-1, sy = by+n-1 .. by):
    const bool av_l = (bx == 0) ? nb.has_left : true;
    // 3. Top-left (i = 2n, sx = bx-1, sy = by-1):
    const bool av_tl = (by == 0) ? ((bx == 0) ? nb.has_above_left : nb.has_above)
                                 : ((bx == 0) ? nb.has_left : true);
    // 4. Top (i = 2n+1..3n, sx = bx..bx+n-1, sy = by-1):
    const bool av_t = (by == 0) ? nb.has_above : true;
    // 5. Top-right (i = 3n+1..4n, sx = bx+n..bx+2n-1, sy = by-1):
    bool av_tr = false;
    if (by == 0) {
        av_tr = (bx + n < side) ? nb.has_above : nb.has_above_right;
    } else if (bx + n < side) {
        av_tr = z_index_4x4(unsigned(bx + n) >> shift, unsigned(by - 1) >> shift) < z_cur;
    }

    if (!(av_ll | av_l | av_tl | av_t | av_tr)) {
        for (int i = 0; i <= 4 * n; ++i) ref[i] = 128;
        return;
    }

    uint8_t first_val = 128;
    int first_pos = -1;
    // Populate available segments in scan order 0 .. 4n, forward-filling gaps after first_pos.
    if (av_ll) {
        if (bx == 0) {
            for (int i = 0; i < n; ++i) ref[i] = nb_left[by + n2 - 1 - i];
        } else {
            const uint8_t *col = cur_plane + (by + n2 - 1) * side + (bx - 1);
            for (int i = 0; i < n; ++i) ref[i] = col[-i * side];
        }
        first_pos = 0; first_val = ref[0];
    }
    if (av_l) {
        if (bx == 0) {
            for (int i = 0; i < n; ++i) ref[n + i] = nb_left[by + n - 1 - i];
        } else {
            const uint8_t *col = cur_plane + (by + n - 1) * side + (bx - 1);
            for (int i = 0; i < n; ++i) ref[n + i] = col[-i * side];
        }
        if (first_pos < 0) { first_pos = n; first_val = ref[n]; }
    } else if (first_pos >= 0) {
        const uint8_t v = ref[n - 1];
        for (int i = 0; i < n; ++i) ref[n + i] = v;
    }
    if (av_tl) {
        uint8_t v;
        if (by == 0) v = (bx == 0) ? nb_tl : nb_above[bx - 1];
        else v = (bx == 0) ? nb_left[by - 1] : cur_plane[(by - 1) * side + (bx - 1)];
        ref[n2] = v;
        if (first_pos < 0) { first_pos = n2; first_val = v; }
    } else if (first_pos >= 0) {
        ref[n2] = ref[n2 - 1];
    }
    if (av_t) {
        const uint8_t *src = (by == 0) ? (nb_above + bx) : (cur_plane + (by - 1) * side + bx);
        for (int i = 0; i < n; ++i) ref[n2 + 1 + i] = src[i];
        if (first_pos < 0) { first_pos = n2 + 1; first_val = ref[n2 + 1]; }
    } else if (first_pos >= 0) {
        const uint8_t v = ref[n2];
        for (int i = 0; i < n; ++i) ref[n2 + 1 + i] = v;
    }
    if (av_tr) {
        const uint8_t *src = (by == 0)
            ? ((bx + n < side) ? (nb_above + bx + n) : (nb_ar + (bx + n - side)))
            : (cur_plane + (by - 1) * side + bx + n);
        for (int i = 0; i < n; ++i) ref[3 * n + 1 + i] = src[i];
        if (first_pos < 0) { first_pos = 3 * n + 1; first_val = ref[3 * n + 1]; }
    } else if (first_pos >= 0) {
        const uint8_t v = ref[3 * n];
        for (int i = 0; i < n; ++i) ref[3 * n + 1 + i] = v;
    }
    for (int i = 0; i < first_pos; ++i) ref[i] = first_val;
}

inline void hevc_intra_predict_from_ref(uint8_t *pred, int n, bool is_chroma, uint8_t mode,
                                        const uint8_t ref[33]) {
    const int total = 4 * n + 1;
    uint8_t p_filt[33];
    const uint8_t *p = ref;
    if (!is_chroma && n == 8 && mode == mode_planar) {
        p_filt[0] = ref[0];
        p_filt[total - 1] = ref[total - 1];
        for (int i = 1; i < total - 1; ++i)
            p_filt[i] = uint8_t((int(ref[i - 1]) + 2 * int(ref[i]) + int(ref[i + 1]) + 2) >> 2);
        p = p_filt;
    }

    const int tl = p[2 * n];
    const uint8_t *top = p + 2 * n + 1;
    const int log2n = (n == 8) ? 3 : 2;

    if (mode == mode_planar) {
        const int tr = top[n], bl = p[2 * n - 1 - n];
        for (int y = 0; y < n; ++y) {
            const int ly = p[2 * n - 1 - y];
            for (int x = 0; x < n; ++x) {
                const int val = (n - 1 - x) * ly + (x + 1) * tr +
                                (n - 1 - y) * int(top[x]) + (y + 1) * bl + n;
                pred[y * n + x] = uint8_t(val >> (log2n + 1));
            }
        }
    } else if (mode == mode_dc) {
        int sum = n;
        for (int i = 0; i < n; ++i) sum += int(top[i]) + int(p[2 * n - 1 - i]);
        const int dc = sum >> (log2n + 1);
        if (is_chroma) {
            for (int i = 0; i < n * n; ++i) pred[i] = uint8_t(dc);
        } else {
            pred[0] = uint8_t((int(p[2 * n - 1]) + 2 * dc + int(top[0]) + 2) >> 2);
            for (int x = 1; x < n; ++x) pred[x] = uint8_t((int(top[x]) + 3 * dc + 2) >> 2);
            for (int y = 1; y < n; ++y) {
                pred[y * n] = uint8_t((int(p[2 * n - 1 - y]) + 3 * dc + 2) >> 2);
                for (int x = 1; x < n; ++x) pred[y * n + x] = uint8_t(dc);
            }
        }
    } else if (mode == mode_horiz) {
        for (int y = 0; y < n; ++y) {
            const uint8_t ly = p[2 * n - 1 - y];
            for (int x = 0; x < n; ++x) pred[y * n + x] = ly;
        }
        if (!is_chroma) {
            const int l0 = p[2 * n - 1];
            for (int x = 0; x < n; ++x) pred[x] = clip_u8(l0 + ((int(top[x]) - tl) >> 1));
        }
    } else {
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) pred[y * n + x] = top[x];
        if (!is_chroma) {
            const int t0 = top[0];
            for (int y = 0; y < n; ++y) pred[y * n] = clip_u8(t0 + ((int(p[2 * n - 1 - y]) - tl) >> 1));
        }
    }
}

inline void hevc_intra_predict(uint8_t *pred, int bx, int by, int n,
                               unsigned plane, uint8_t mode,
                               const CtuNeighbors &nb, const uint8_t *cur_plane) {
    uint8_t ref[33];
    build_intra_ref(ref, bx, by, n, plane, nb, cur_plane);
    hevc_intra_predict_from_ref(pred, n, plane != 0, mode, ref);
}

// Exact unrolled ITU-T H.265 Table 8-11 8-tap luma filter helpers (stride s).
template<int Frac, typename T>
inline int luma_tap8_f(const T *p, int s) {
    if constexpr (Frac == 2) {
        return (int(p[0]) + int(p[s])) * 40
             - (int(p[-s]) + int(p[2 * s])) * 11
             + ((int(p[-2 * s]) + int(p[3 * s])) << 2)
             - (int(p[-3 * s]) + int(p[4 * s]));
    } else if constexpr (Frac == 1) {
        return -int(p[-3 * s]) + (int(p[-2 * s]) << 2) - 10 * int(p[-s])
             + 58 * int(p[0]) + 17 * int(p[s]) - 5 * int(p[2 * s]) + int(p[3 * s]);
    } else {
        return int(p[-2 * s]) - 5 * int(p[-s]) + 17 * int(p[0])
             + 58 * int(p[s]) - 10 * int(p[2 * s]) + (int(p[3 * s]) << 2) - int(p[4 * s]);
    }
}

template<typename T>
inline int luma_tap8(const T *p, int s, int frac) {
    if (frac == 2) return luma_tap8_f<2>(p, s);
    if (frac == 1) return luma_tap8_f<1>(p, s);
    return luma_tap8_f<3>(p, s);
}

template<int Fx>
inline void hevc_interp_h_row(int16_t *trow, const uint8_t *row) {
    for (int x = 0; x < 16; ++x) trow[x] = int16_t(luma_tap8_f<Fx>(row + x, 1));
}

template<int Fy>
inline void hevc_interp_v_row(uint8_t *out, const int16_t *trow) {
    for (int x = 0; x < 16; ++x)
        out[x] = clip_u8((luma_tap8_f<Fy>(trow + x, 16) + 2048) >> 12);
}

// ITU-T H.265 8.5.3.3.3.2 Exact 8-tap luma quarter-pel prediction (16x16, zero-copy RefView).
inline void hevc_inter_predict_luma_qpel(uint8_t *dst_y, const RefView &ref,
                                         int qmv_x, int qmv_y) {
    const int dx = qmv_x >> 2;
    const int dy = qmv_y >> 2;
    const int fx = qmv_x & 3;
    const int fy = qmv_y & 3;
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + dy * S + dx;

    if (fx == 0 && fy == 0) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *row = base + y * S;
            uint8_t *out = dst_y + y * 16;
            for (int x = 0; x < 16; ++x) out[x] = row[x];
        }
    } else if (fx != 0 && fy == 0) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *row = base + y * S;
            uint8_t *out = dst_y + y * 16;
            if (fx == 2) {
                for (int x = 0; x < 16; ++x) out[x] = clip_u8((luma_tap8_f<2>(row + x, 1) + 32) >> 6);
            } else if (fx == 1) {
                for (int x = 0; x < 16; ++x) out[x] = clip_u8((luma_tap8_f<1>(row + x, 1) + 32) >> 6);
            } else {
                for (int x = 0; x < 16; ++x) out[x] = clip_u8((luma_tap8_f<3>(row + x, 1) + 32) >> 6);
            }
        }
    } else if (fx == 0 && fy != 0) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *row = base + y * S;
            uint8_t *out = dst_y + y * 16;
            if (fy == 2) {
                for (int x = 0; x < 16; ++x) out[x] = clip_u8((luma_tap8_f<2>(row + x, S) + 32) >> 6);
            } else if (fy == 1) {
                for (int x = 0; x < 16; ++x) out[x] = clip_u8((luma_tap8_f<1>(row + x, S) + 32) >> 6);
            } else {
                for (int x = 0; x < 16; ++x) out[x] = clip_u8((luma_tap8_f<3>(row + x, S) + 32) >> 6);
            }
        }
    } else {
        int16_t tmp[23 * 16];
        for (int y = -3; y < 20; ++y) {
            const uint8_t *row = base + y * S;
            int16_t *trow = tmp + (y + 3) * 16;
            if (fx == 2) hevc_interp_h_row<2>(trow, row);
            else if (fx == 1) hevc_interp_h_row<1>(trow, row);
            else hevc_interp_h_row<3>(trow, row);
        }
        for (int y = 0; y < 16; ++y) {
            const int16_t *trow = tmp + (y + 3) * 16;
            uint8_t *out = dst_y + y * 16;
            if (fy == 2) hevc_interp_v_row<2>(out, trow);
            else if (fy == 1) hevc_interp_v_row<1>(out, trow);
            else hevc_interp_v_row<3>(out, trow);
        }
    }
}

// ITU-T H.265 8.5.3.3.3.3 Exact 4-tap chroma eighth-pel prediction (8x8, zero-copy stride).
inline void hevc_inter_predict_chroma_epel(uint8_t *dst, const uint8_t *src, int stride,
                                           int qmv_x, int qmv_y) {
    const int cdx = qmv_x >> 3;
    const int cdy = qmv_y >> 3;
    const int fx = qmv_x & 7;
    const int fy = qmv_y & 7;
    const uint8_t *base = src + cdy * stride + cdx;

    if (fx == 0 && fy == 0) {
        for (int y = 0; y < 8; ++y) {
            const uint8_t *row = base + y * stride;
            uint8_t *out = dst + y * 8;
            for (int x = 0; x < 8; ++x) out[x] = row[x];
        }
    } else if (fx != 0 && fy == 0) {
        const int8_t *f = chroma_epel_flt[fx - 1];
        const int f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
        for (int y = 0; y < 8; ++y) {
            const uint8_t *row = base + y * stride;
            uint8_t *out = dst + y * 8;
            for (int x = 0; x < 8; ++x) {
                const int v = f0 * row[x - 1] + f1 * row[x] + f2 * row[x + 1] + f3 * row[x + 2];
                out[x] = clip_u8((v + 32) >> 6);
            }
        }
    } else if (fx == 0 && fy != 0) {
        const int8_t *f = chroma_epel_flt[fy - 1];
        const int f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
        const int s2 = 2 * stride;
        for (int y = 0; y < 8; ++y) {
            const uint8_t *row = base + y * stride;
            uint8_t *out = dst + y * 8;
            for (int x = 0; x < 8; ++x) {
                const int v = f0 * row[x - stride] + f1 * row[x] + f2 * row[x + stride] + f3 * row[x + s2];
                out[x] = clip_u8((v + 32) >> 6);
            }
        }
    } else {
        const int8_t *fh = chroma_epel_flt[fx - 1];
        const int8_t *fv = chroma_epel_flt[fy - 1];
        const int h0 = fh[0], h1 = fh[1], h2 = fh[2], h3 = fh[3];
        const int v0 = fv[0], v1 = fv[1], v2 = fv[2], v3 = fv[3];
        int16_t tmp[11 * 8];
        for (int y = -1; y <= 9; ++y) {
            const uint8_t *row = base + y * stride;
            int16_t *trow = tmp + (y + 1) * 8;
            for (int x = 0; x < 8; ++x)
                trow[x] = int16_t(h0 * row[x - 1] + h1 * row[x] + h2 * row[x + 1] + h3 * row[x + 2]);
        }
        for (int y = 0; y < 8; ++y) {
            const int16_t *trow = tmp + y * 8;
            uint8_t *out = dst + y * 8;
            for (int x = 0; x < 8; ++x) {
                const int v = v0 * trow[x] + v1 * trow[x + 8] + v2 * trow[x + 16] + v3 * trow[x + 24];
                out[x] = clip_u8((v + 2048) >> 12);
            }
        }
    }
}

inline void hevc_inter_predict(uint8_t *dst_y, uint8_t *dst_u, uint8_t *dst_v,
                               const RefView &ref, int qmv_x, int qmv_y) {
    hevc_inter_predict_luma_qpel(dst_y, ref, qmv_x, qmv_y);
    hevc_inter_predict_chroma_epel(dst_u, ref.u, ref.uv_stride, qmv_x, qmv_y);
    hevc_inter_predict_chroma_epel(dst_v, ref.v, ref.uv_stride, qmv_x, qmv_y);
}
inline void hevc_inter_predict(uint8_t *dst_y, uint8_t *dst_u, uint8_t *dst_v,
                               const RefWindow &ref, int qmv_x, int qmv_y) {
    hevc_inter_predict(dst_y, dst_u, dst_v, make_ref_view(ref), qmv_x, qmv_y);
}

constexpr uint8_t hevc_mvd_bits_lut[65] = {
    1, 3, 5, 5, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 9,
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    15
};

inline uint32_t approx_coeff_bits(const int16_t *lv, unsigned count) {
    uint32_t bits = 0;
    unsigned nz = 0;
    for (unsigned i = 0; i < count; ++i) {
        const int v = lv[i];
        if (!v) continue;
        ++nz;
        const unsigned a = unsigned(iabs(v));
        if (a == 1) { bits += 3; }
        else if (a == 2) { bits += 5; }
        else {
            bits += 5;
            unsigned rem = a - 2u;
            while (rem) { bits += 2; rem >>= 1; }
        }
    }
    return nz ? (bits + 5u) : 1u;
}

inline uint32_t approx_mvd_bits(int dx, int dy) {
    auto comp = [](int v) -> uint32_t {
        const unsigned a = unsigned(iabs(v));
        if (a <= 64u) return hevc_mvd_bits_lut[a];
        unsigned rem = a, b = 3;
        while (rem > 1) { b += 2; rem >>= 1; }
        return b;
    };
    return comp(dx) + comp(dy);
}

inline uint32_t block_sad(const uint8_t *src, int stride, int bx, int by,
                          const uint8_t *pred, int n) {
    uint32_t s = 0;
    const uint8_t *sr = src + by * stride + bx;
    const uint8_t *pr = pred;
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; x += 4) {
            s += uint32_t(iabs(int(sr[x + 0]) - int(pr[x + 0])))
               + uint32_t(iabs(int(sr[x + 1]) - int(pr[x + 1])))
               + uint32_t(iabs(int(sr[x + 2]) - int(pr[x + 2])))
               + uint32_t(iabs(int(sr[x + 3]) - int(pr[x + 3])));
        }
        sr += stride;
        pr += n;
    }
    return s;
}

inline uint32_t sad_16x16_ref_bounded(const uint8_t *src_y, const RefView &ref,
                                      int dx, int dy, uint32_t limit) {
    uint32_t s = 0;
    const int S = ref.y_stride;
    const uint8_t *sr = src_y;
    const uint8_t *rr = ref.y + dy * S + dx;
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; x += 4) {
            s += uint32_t(iabs(int(sr[x + 0]) - int(rr[x + 0])))
               + uint32_t(iabs(int(sr[x + 1]) - int(rr[x + 1])))
               + uint32_t(iabs(int(sr[x + 2]) - int(rr[x + 2])))
               + uint32_t(iabs(int(sr[x + 3]) - int(rr[x + 3])));
        }
        if (s >= limit) return s;
        sr += 16;
        rr += S;
    }
    return s;
}

// Exact fused 8-tap qpel SAD with hoisted frac dispatch, row-level early exit, and optional prediction capture.
inline uint32_t sad_16x16_qpel_bounded(const uint8_t *src_y, const RefView &ref,
                                       int qmv_x, int qmv_y, uint32_t limit,
                                       uint8_t *out_pred = nullptr) {
    const int dx = qmv_x >> 2;
    const int dy = qmv_y >> 2;
    const int fx = qmv_x & 3;
    const int fy = qmv_y & 3;
    if (fx == 0 && fy == 0) {
        if (!out_pred) return sad_16x16_ref_bounded(src_y, ref, dx, dy, limit);
        const int S = ref.y_stride;
        const uint8_t *rbase = ref.y + dy * S + dx;
        uint32_t s = 0;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16, *rr = rbase + y * S;
            uint8_t *op = out_pred + y * 16;
            for (int x = 0; x < 16; ++x) { op[x] = rr[x]; s += uint32_t(iabs(int(sr[x]) - int(rr[x]))); }
            if (s >= limit) return s;
        }
        return s;
    }

    const int S = ref.y_stride;
    const uint8_t *base = ref.y + dy * S + dx;
    uint32_t s = 0;
    if (fy == 0) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *row = base + y * S;
            uint8_t *op = out_pred ? (out_pred + y * 16) : nullptr;
            if (fx == 2) {
                for (int x = 0; x < 16; ++x) {
                    const uint8_t p = clip_u8((luma_tap8_f<2>(row + x, 1) + 32) >> 6);
                    if (op) op[x] = p;
                    s += uint32_t(iabs(int(sr[x]) - int(p)));
                }
            } else if (fx == 1) {
                for (int x = 0; x < 16; ++x) {
                    const uint8_t p = clip_u8((luma_tap8_f<1>(row + x, 1) + 32) >> 6);
                    if (op) op[x] = p;
                    s += uint32_t(iabs(int(sr[x]) - int(p)));
                }
            } else {
                for (int x = 0; x < 16; ++x) {
                    const uint8_t p = clip_u8((luma_tap8_f<3>(row + x, 1) + 32) >> 6);
                    if (op) op[x] = p;
                    s += uint32_t(iabs(int(sr[x]) - int(p)));
                }
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 0) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *row = base + y * S;
            uint8_t *op = out_pred ? (out_pred + y * 16) : nullptr;
            if (fy == 2) {
                for (int x = 0; x < 16; ++x) {
                    const uint8_t p = clip_u8((luma_tap8_f<2>(row + x, S) + 32) >> 6);
                    if (op) op[x] = p;
                    s += uint32_t(iabs(int(sr[x]) - int(p)));
                }
            } else if (fy == 1) {
                for (int x = 0; x < 16; ++x) {
                    const uint8_t p = clip_u8((luma_tap8_f<1>(row + x, S) + 32) >> 6);
                    if (op) op[x] = p;
                    s += uint32_t(iabs(int(sr[x]) - int(p)));
                }
            } else {
                for (int x = 0; x < 16; ++x) {
                    const uint8_t p = clip_u8((luma_tap8_f<3>(row + x, S) + 32) >> 6);
                    if (op) op[x] = p;
                    s += uint32_t(iabs(int(sr[x]) - int(p)));
                }
            }
            if (s >= limit) return s;
        }
        return s;
    }

    int16_t ring[8][16];
    auto fill_h = [&](int ry) {
        const uint8_t *row = base + ry * S;
        int16_t *dst = ring[(ry + 3) & 7];
        if (fx == 2) hevc_interp_h_row<2>(dst, row);
        else if (fx == 1) hevc_interp_h_row<1>(dst, row);
        else hevc_interp_h_row<3>(dst, row);
    };
    for (int ry = -3; ry <= 3; ++ry) fill_h(ry);
    for (int y = 0; y < 16; ++y) {
        fill_h(y + 4);
        const int16_t *r0 = ring[(y + 0) & 7];
        const int16_t *r1 = ring[(y + 1) & 7];
        const int16_t *r2 = ring[(y + 2) & 7];
        const int16_t *r3 = ring[(y + 3) & 7];
        const int16_t *r4 = ring[(y + 4) & 7];
        const int16_t *r5 = ring[(y + 5) & 7];
        const int16_t *r6 = ring[(y + 6) & 7];
        const int16_t *r7 = ring[(y + 7) & 7];
        const uint8_t *sr = src_y + y * 16;
        uint8_t *op = out_pred ? (out_pred + y * 16) : nullptr;
        if (fy == 2) {
            for (int x = 0; x < 16; ++x) {
                const int v = (int(r3[x]) + int(r4[x])) * 40 - (int(r2[x]) + int(r5[x])) * 11
                            + ((int(r1[x]) + int(r6[x])) << 2) - (int(r0[x]) + int(r7[x]));
                const uint8_t p = clip_u8((v + 2048) >> 12);
                if (op) op[x] = p;
                s += uint32_t(iabs(int(sr[x]) - int(p)));
            }
        } else if (fy == 1) {
            for (int x = 0; x < 16; ++x) {
                const int v = -int(r0[x]) + (int(r1[x]) << 2) - 10 * int(r2[x])
                            + 58 * int(r3[x]) + 17 * int(r4[x]) - 5 * int(r5[x]) + int(r6[x]);
                const uint8_t p = clip_u8((v + 2048) >> 12);
                if (op) op[x] = p;
                s += uint32_t(iabs(int(sr[x]) - int(p)));
            }
        } else {
            for (int x = 0; x < 16; ++x) {
                const int v = int(r1[x]) - 5 * int(r2[x]) + 17 * int(r3[x])
                            + 58 * int(r4[x]) - 10 * int(r5[x]) + (int(r6[x]) << 2) - int(r7[x]);
                const uint8_t p = clip_u8((v + 2048) >> 12);
                if (op) op[x] = p;
                s += uint32_t(iabs(int(sr[x]) - int(p)));
            }
        }
        if (s >= limit) return s;
    }
    return s;
}

// Ultra-fast bilinear qpel SAD with zero-multiply half-pel paths + 4x-unrolled branchless iabs.
inline uint32_t sad_16x16_bilinear_qpel(const uint8_t *src_y, const RefView &ref,
                                        int qmv_x, int qmv_y, uint32_t limit) {
    const int dx = qmv_x >> 2;
    const int dy = qmv_y >> 2;
    const int fx = qmv_x & 3;
    const int fy = qmv_y & 3;
    if (fx == 0 && fy == 0)
        return sad_16x16_ref_bounded(src_y, ref, dx, dy, limit);
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + dy * S + dx;
    uint32_t s = 0;
    if (fy == 0) {
        if (fx == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *sr = src_y + y * 16;
                const uint8_t *r0 = base + y * S;
                for (int x = 0; x < 16; x += 4) {
                    s += uint32_t(iabs(int(sr[x + 0]) - ((int(r0[x + 0]) + int(r0[x + 1]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 1]) - ((int(r0[x + 1]) + int(r0[x + 2]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 2]) - ((int(r0[x + 2]) + int(r0[x + 3]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 3]) - ((int(r0[x + 3]) + int(r0[x + 4]) + 1) >> 1)));
                }
                if (s >= limit) return s;
            }
            return s;
        }
        const int w0 = 4 - fx, w1 = fx;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *r0 = base + y * S;
            for (int x = 0; x < 16; x += 4) {
                s += uint32_t(iabs(int(sr[x + 0]) - ((w0 * r0[x + 0] + w1 * r0[x + 1] + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - ((w0 * r0[x + 1] + w1 * r0[x + 2] + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 2]) - ((w0 * r0[x + 2] + w1 * r0[x + 3] + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 3]) - ((w0 * r0[x + 3] + w1 * r0[x + 4] + 2) >> 2)));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int y = 0; y < 16; ++y) {
                const uint8_t *sr = src_y + y * 16;
                const uint8_t *r0 = base + y * S;
                const uint8_t *r1 = r0 + S;
                for (int x = 0; x < 16; x += 4) {
                    s += uint32_t(iabs(int(sr[x + 0]) - ((int(r0[x + 0]) + int(r1[x + 0]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 1]) - ((int(r0[x + 1]) + int(r1[x + 1]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 2]) - ((int(r0[x + 2]) + int(r1[x + 2]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 3]) - ((int(r0[x + 3]) + int(r1[x + 3]) + 1) >> 1)));
                }
                if (s >= limit) return s;
            }
            return s;
        }
        const int w0 = 4 - fy, w1 = fy;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *r0 = base + y * S;
            const uint8_t *r1 = r0 + S;
            for (int x = 0; x < 16; x += 4) {
                s += uint32_t(iabs(int(sr[x + 0]) - ((w0 * r0[x + 0] + w1 * r1[x + 0] + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - ((w0 * r0[x + 1] + w1 * r1[x + 1] + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 2]) - ((w0 * r0[x + 2] + w1 * r1[x + 2] + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 3]) - ((w0 * r0[x + 3] + w1 * r1[x + 3] + 2) >> 2)));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 2 && fy == 2) {
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *r0 = base + y * S;
            const uint8_t *r1 = r0 + S;
            for (int x = 0; x < 16; x += 4) {
                s += uint32_t(iabs(int(sr[x + 0]) - ((int(r0[x + 0]) + int(r0[x + 1]) + int(r1[x + 0]) + int(r1[x + 1]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - ((int(r0[x + 1]) + int(r0[x + 2]) + int(r1[x + 1]) + int(r1[x + 2]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 2]) - ((int(r0[x + 2]) + int(r0[x + 3]) + int(r1[x + 2]) + int(r1[x + 3]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 3]) - ((int(r0[x + 3]) + int(r0[x + 4]) + int(r1[x + 3]) + int(r1[x + 4]) + 2) >> 2)));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 2) {
        // fy in {1, 3}: weights are {6, 6, 2, 2} -> (3*(top_sum) + (bot_sum) + 4) >> 3 (zero muls!)
        const bool swap_y = (fy == 3);
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *ra = base + (y + (swap_y ? 1 : 0)) * S;
            const uint8_t *rb = base + (y + (swap_y ? 0 : 1)) * S;
            for (int x = 0; x < 16; x += 4) {
                for (int k = 0; k < 4; ++k) {
                    const int a = int(ra[x + k]) + int(ra[x + k + 1]);
                    const int b = int(rb[x + k]) + int(rb[x + k + 1]);
                    const int p = ((a << 1) + a + b + 4) >> 3;
                    s += uint32_t(iabs(int(sr[x + k]) - p));
                }
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fy == 2) {
        // fx in {1, 3}: weights are {6, 2, 6, 2} -> (3*(left_sum) + (right_sum) + 4) >> 3 (zero muls!)
        const int ax = (fx == 3) ? 1 : 0;
        const int bx = 1 - ax;
        for (int y = 0; y < 16; ++y) {
            const uint8_t *sr = src_y + y * 16;
            const uint8_t *r0 = base + y * S;
            const uint8_t *r1 = r0 + S;
            for (int x = 0; x < 16; x += 4) {
                for (int k = 0; k < 4; ++k) {
                    const int a = int(r0[x + k + ax]) + int(r1[x + k + ax]);
                    const int b = int(r0[x + k + bx]) + int(r1[x + k + bx]);
                    const int p = ((a << 1) + a + b + 4) >> 3;
                    s += uint32_t(iabs(int(sr[x + k]) - p));
                }
            }
            if (s >= limit) return s;
        }
        return s;
    }
    // fx in {1, 3}, fy in {1, 3}: weights {9, 3, 3, 1} -> (9*a + 3*(b+c) + d + 8) >> 4 (zero muls!)
    const int ax = (fx == 3) ? 1 : 0, bx = 1 - ax;
    const bool swap_y = (fy == 3);
    for (int y = 0; y < 16; ++y) {
        const uint8_t *sr = src_y + y * 16;
        const uint8_t *ra = base + (y + (swap_y ? 1 : 0)) * S;
        const uint8_t *rb = base + (y + (swap_y ? 0 : 1)) * S;
        for (int x = 0; x < 16; x += 4) {
            for (int k = 0; k < 4; ++k) {
                const int a = int(ra[x + k + ax]);
                const int bc = int(ra[x + k + bx]) + int(rb[x + k + ax]);
                const int d = int(rb[x + k + bx]);
                const int p = ((a << 3) + a + (bc << 1) + bc + d + 8) >> 4;
                s += uint32_t(iabs(int(sr[x + k]) - p));
            }
        }
        if (s >= limit) return s;
    }
    return s;
}

// Fast H3/H5 ME: integer axial diamond [-16,+16] -> 8-neighbor bilinear half-pel + exact 8-tap verify
// -> 8-neighbor bilinear qpel + exact 8-tap verify.
inline Mv search_qpel_mv(const uint8_t *src_y, const RefView &ref,
                         const Mv amvp[2], int qp,
                         uint8_t *out_py = nullptr, bool *out_has_py = nullptr,
                         uint32_t *out_sad_y = nullptr) {
    if (out_has_py) *out_has_py = false;
    const uint32_t lam = sad_lambda[clamp_int(qp, 0, 51)];
    auto mvd_cost = [&](int qx, int qy) -> uint32_t {
        const uint32_t b0 = approx_mvd_bits(qx - amvp[0].x, qy - amvp[0].y);
        const uint32_t b1 = approx_mvd_bits(qx - amvp[1].x, qy - amvp[1].y);
        return (b0 <= b1) ? b0 : b1;
    };

    int bx = 0, by = 0;
    uint32_t best = sad_16x16_ref_bounded(src_y, ref, 0, 0, ~0u) + lam * mvd_cost(0, 0);
    auto eval_int = [&](int dx, int dy) -> uint32_t {
        const uint32_t pen = lam * mvd_cost(dx * 4, dy * 4);
        if (pen >= best) return best;
        return pen + sad_16x16_ref_bounded(src_y, ref, dx, dy, best - pen);
    };
    for (int i = 0; i < 2; ++i) {
        const int px = clamp_int(amvp[i].x >> 2, -16, 16);
        const int py = clamp_int(amvp[i].y >> 2, -16, 16);
        if (px == bx && py == by) continue;
        const uint32_t c = eval_int(px, py);
        if (c < best) { best = c; bx = px; by = py; }
    }

    static constexpr int steps[3] = {4, 2, 1};
    static constexpr int ox4[4] = {-1, 1, 0, 0};
    static constexpr int oy4[4] = {0, 0, -1, 1};
    static constexpr int opp4[4] = {1, 0, 3, 2};
    for (int si = 0; si < 3; ++si) {
        const int st = steps[si];
        int skip_d = -1;
        for (int iter = 0; iter < 6; ++iter) {
            int nx = bx, ny = by, win_d = -1;
            for (int d = 0; d < 4; ++d) {
                if (d == skip_d) continue;
                const int cx = bx + ox4[d] * st, cy = by + oy4[d] * st;
                if (cx < -16 || cx > 16 || cy < -16 || cy > 16) continue;
                const uint32_t c = eval_int(cx, cy);
                if (c < best) { best = c; nx = cx; ny = cy; win_d = d; }
            }
            if (win_d < 0) break;
            bx = nx; by = ny;
            skip_d = opp4[win_d];
        }
    }
    static constexpr int dx4[4] = {-1, 1, -1, 1};
    static constexpr int dy4[4] = {-1, -1, 1, 1};
    {
        const int ix0 = bx, iy0 = by;
        for (int d = 0; d < 4; ++d) {
            const int cx = ix0 + dx4[d], cy = iy0 + dy4[d];
            if (cx < -16 || cx > 16 || cy < -16 || cy > 16) continue;
            const uint32_t c = eval_int(cx, cy);
            if (c < best) { best = c; bx = cx; by = cy; }
        }
    }

    int qx = bx * 4, qy = by * 4;
    const uint32_t int_pen = lam * mvd_cost(qx, qy);
    const uint32_t int_sad = best > int_pen ? (best - int_pen) : 0u;
    if (int_sad <= 128u) {
        if (out_sad_y) *out_sad_y = int_sad;
        return Mv{int16_t(qx), int16_t(qy)};
    }

    uint8_t cand_py[256];
    auto try_exact = [&](int xq, int yq) {
        const uint32_t pen = lam * mvd_cost(xq, yq);
        if (pen >= best) return;
        const uint32_t sad = sad_16x16_qpel_bounded(src_y, ref, xq, yq, best - pen, out_py ? cand_py : nullptr);
        const uint32_t c = pen + sad;
        if (c < best) {
            best = c; qx = xq; qy = yq;
            if (out_sad_y) *out_sad_y = sad;
            if (out_py) {
                for (int i = 0; i < 256; ++i) out_py[i] = cand_py[i];
                if (out_has_py) *out_has_py = true;
            }
        }
    };
    if (out_sad_y) *out_sad_y = int_sad;
    {
        uint32_t ba = best + (best >> 3);
        int ax_w = qx, ay_w = qy;
        for (int i = 0; i < 2; ++i) {
            const int ax = clamp_int(amvp[i].x, -64, 64);
            const int ay = clamp_int(amvp[i].y, -64, 64);
            if ((ax == qx && ay == qy) || (((ax | ay) & 3) == 0)) continue;
            const uint32_t pen = lam * mvd_cost(ax, ay);
            if (pen >= ba) continue;
            const uint32_t c = pen + sad_16x16_bilinear_qpel(src_y, ref, ax, ay, ba - pen);
            if (c < ba) { ba = c; ax_w = ax; ay_w = ay; }
        }
        if (ax_w != qx || ay_w != qy) try_exact(ax_w, ay_w);
    }

    static constexpr int ox8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static constexpr int oy8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    for (int step = 2; step >= 1; --step) {
        const int cx0 = qx, cy0 = qy;
        uint32_t b1 = best + (best >> 3);
        int x1 = cx0, y1 = cy0;
        for (int d = 0; d < 8; ++d) {
            const int nx = cx0 + ox8[d] * step, ny = cy0 + oy8[d] * step;
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const uint32_t pen = lam * mvd_cost(nx, ny);
            if (pen >= b1) continue;
            const uint32_t c = pen + sad_16x16_bilinear_qpel(src_y, ref, nx, ny, b1 - pen);
            if (c < b1) { b1 = c; x1 = nx; y1 = ny; }
        }
        if (x1 != cx0 || y1 != cy0) try_exact(x1, y1);
    }
    return Mv{int16_t(qx), int16_t(qy)};
}

template<class Math>
uint32_t encode_tb_4x4(const uint8_t *src_plane, uint8_t *rec_plane,
                       int bx, int by, unsigned plane, uint8_t mode, int qp,
                       const CtuNeighbors &nb, const Math &math,
                       int16_t *out_level, uint8_t &out_cbf) {
    const int stride = plane ? 8 : 16;
    uint8_t pred[16];
    hevc_intra_predict(pred, bx, by, 4, plane, mode, nb, rec_plane);
    int16_t res[16], rec_res[16];
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            res[y * 4 + x] = int16_t(int(src_plane[(by + y) * stride + (bx + x)]) - int(pred[y * 4 + x]));
    const unsigned nz = math.tx_quant_inv_4x4(res, out_level, rec_res, qp, plane == 0, false);
    out_cbf = nz ? 1 : 0;
    uint32_t sse = 0;
    if (!nz) {
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                const uint8_t r = pred[y * 4 + x];
                rec_plane[(by + y) * stride + (bx + x)] = r;
                const int d = int(src_plane[(by + y) * stride + (bx + x)]) - int(r);
                sse += uint32_t(d * d);
            }
        }
    } else {
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                const uint8_t r = clip_u8(int(pred[y * 4 + x]) + int(rec_res[y * 4 + x]));
                rec_plane[(by + y) * stride + (bx + x)] = r;
                const int d = int(src_plane[(by + y) * stride + (bx + x)]) - int(r);
                sse += uint32_t(d * d);
            }
        }
    }
    return sse;
}

template<class Math>
uint32_t encode_tb_chroma_pair(const uint8_t *src_u, uint8_t *rec_u,
                               const uint8_t *src_v, uint8_t *rec_v,
                               int bx, int by, uint8_t mode, int qpc,
                               const CtuNeighbors &nb, const Math &math,
                               int16_t *out_lu, uint8_t &out_cu,
                               int16_t *out_lv, uint8_t &out_cv) {
    uint8_t pu[16], pv[16];
    hevc_intra_predict(pu, bx, by, 4, 1, mode, nb, rec_u);
    hevc_intra_predict(pv, bx, by, 4, 2, mode, nb, rec_v);
    int16_t ru[16], rv[16], rru[16], rrv[16];
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            ru[y * 4 + x] = int16_t(int(src_u[(by + y) * 8 + (bx + x)]) - int(pu[y * 4 + x]));
            rv[y * 4 + x] = int16_t(int(src_v[(by + y) * 8 + (bx + x)]) - int(pv[y * 4 + x]));
        }
    }
    unsigned nzu = 0, nzv = 0;
    math.tx_quant_inv_4x4_pair(ru, out_lu, rru, nzu, rv, out_lv, rrv, nzv, qpc, false);
    out_cu = nzu ? 1 : 0;
    out_cv = nzv ? 1 : 0;
    uint32_t sse = 0;
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const uint8_t cu = clip_u8(int(pu[y * 4 + x]) + int(rru[y * 4 + x]));
            const uint8_t cv = clip_u8(int(pv[y * 4 + x]) + int(rrv[y * 4 + x]));
            rec_u[(by + y) * 8 + (bx + x)] = cu;
            rec_v[(by + y) * 8 + (bx + x)] = cv;
            const int du = int(src_u[(by + y) * 8 + (bx + x)]) - int(cu);
            const int dv = int(src_v[(by + y) * 8 + (bx + x)]) - int(cv);
            sse += uint32_t(du * du + dv * dv);
        }
    }
    return sse;
}

template<class Math>
uint32_t encode_tb_8x8_intra(const uint8_t *src_plane, uint8_t *rec_plane,
                             int bx, int by, uint8_t mode, int qp,
                             const CtuNeighbors &nb, const Math &math,
                             int16_t *out_level, uint8_t &out_cbf) {
    uint8_t pred[64];
    hevc_intra_predict(pred, bx, by, 8, 0, mode, nb, rec_plane);
    int16_t res[64], rec_res[64];
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            res[y * 8 + x] = int16_t(int(src_plane[(by + y) * 16 + (bx + x)]) - int(pred[y * 8 + x]));
    const unsigned nz = math.tx_quant_inv_8x8(res, out_level, rec_res, qp, false);
    out_cbf = nz ? 1 : 0;
    uint32_t sse = 0;
    if (!nz) {
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                const uint8_t r = pred[y * 8 + x];
                rec_plane[(by + y) * 16 + (bx + x)] = r;
                const int d = int(src_plane[(by + y) * 16 + (bx + x)]) - int(r);
                sse += uint32_t(d * d);
            }
        }
    } else {
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                const uint8_t r = clip_u8(int(pred[y * 8 + x]) + int(rec_res[y * 8 + x]));
                rec_plane[(by + y) * 16 + (bx + x)] = r;
                const int d = int(src_plane[(by + y) * 16 + (bx + x)]) - int(r);
                sse += uint32_t(d * d);
            }
        }
    }
    return sse;
}

template<class Math>
uint32_t encode_inter_residual(const CtuPixels &px, const uint8_t *pred_y,
                               const uint8_t *pred_u, const uint8_t *pred_v,
                               int qp, const Math &math,
                               int16_t *yc, int16_t *uc, int16_t *vc,
                               uint8_t *cy, uint8_t *cu, uint8_t *cv,
                               uint8_t *rec_y, uint8_t *rec_u, uint8_t *rec_v,
                               uint32_t &out_bits, bool &out_any_nz) {
    static constexpr int qx_y[4] = {0, 8, 0, 8};
    static constexpr int qy_y[4] = {0, 0, 8, 8};
    static constexpr int qx_c[4] = {0, 4, 0, 4};
    static constexpr int qy_c[4] = {0, 0, 4, 4};
    const uint8_t *src_y = px.source;
    const uint8_t *src_u = px.source + 256;
    const uint8_t *src_v = px.source + 320;
    const int qpc = chroma_qp(qp);

    int16_t res_y[4][64], lv_y[4][64], rr_y[4][64];
    unsigned nzy[4]{};
    for (int q = 0; q < 4; ++q) {
        const int bx = qx_y[q], by = qy_y[q];
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x)
                res_y[q][y * 8 + x] = int16_t(int(src_y[(by + y) * 16 + (bx + x)]) -
                                              int(pred_y[(by + y) * 16 + (bx + x)]));
    }
    math.tx_quant_inv_8x8_quad(res_y, lv_y, rr_y, nzy, qp, true);

    int16_t res_c[8][16], lv_c[8][16], rr_c[8][16];
    unsigned nzc[8]{};
    for (int q = 0; q < 4; ++q) {
        const int bcx = qx_c[q], bcy = qy_c[q];
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                res_c[q][y * 4 + x] = int16_t(int(src_u[(bcy + y) * 8 + (bcx + x)]) -
                                              int(pred_u[(bcy + y) * 8 + (bcx + x)]));
                res_c[4 + q][y * 4 + x] = int16_t(int(src_v[(bcy + y) * 8 + (bcx + x)]) -
                                                  int(pred_v[(bcy + y) * 8 + (bcx + x)]));
            }
        }
    }
    math.tx_quant_inv_4x4_batch8(res_c, lv_c, rr_c, nzc, qpc, true);

    uint32_t sse = 0, bits = 0;
    out_any_nz = false;
    for (int q = 0; q < 4; ++q) {
        const int bx = qx_y[q], by = qy_y[q];
        if (nzy[q]) {
            cy[q] = 1;
            out_any_nz = true;
            for (int i = 0; i < 64; ++i) yc[q * 64 + i] = lv_y[q][i];
            bits += approx_coeff_bits(lv_y[q], 64);
            for (int y = 0; y < 8; ++y) {
                const int off = (by + y) * 16 + bx;
                for (int x = 0; x < 8; ++x) {
                    const uint8_t r = clip_u8(int(pred_y[off + x]) + int(rr_y[q][y * 8 + x]));
                    rec_y[off + x] = r;
                    const int d = int(src_y[off + x]) - int(r);
                    sse += uint32_t(d * d);
                }
            }
        } else {
            cy[q] = 0;
            bits += 1u;
            for (int y = 0; y < 8; ++y) {
                const int off = (by + y) * 16 + bx;
                for (int x = 0; x < 8; ++x) {
                    const uint8_t r = pred_y[off + x];
                    rec_y[off + x] = r;
                    const int d = int(src_y[off + x]) - int(r);
                    sse += uint32_t(d * d);
                }
            }
        }

        const int bcx = qx_c[q], bcy = qy_c[q];
        const bool hu = nzc[q] != 0, hv = nzc[4 + q] != 0;
        cu[q] = hu ? 1 : 0;
        cv[q] = hv ? 1 : 0;
        if (hu) {
            out_any_nz = true;
            for (int i = 0; i < 16; ++i) uc[q * 16 + i] = lv_c[q][i];
            bits += approx_coeff_bits(lv_c[q], 16);
        } else {
            bits += 1u;
        }
        if (hv) {
            out_any_nz = true;
            for (int i = 0; i < 16; ++i) vc[q * 16 + i] = lv_c[4 + q][i];
            bits += approx_coeff_bits(lv_c[4 + q], 16);
        } else {
            bits += 1u;
        }
        for (int y = 0; y < 4; ++y) {
            const int off = (bcy + y) * 8 + bcx;
            for (int x = 0; x < 4; ++x) {
                const uint8_t r_u = hu ? clip_u8(int(pred_u[off + x]) + int(rr_c[q][y * 4 + x])) : pred_u[off + x];
                const uint8_t r_v = hv ? clip_u8(int(pred_v[off + x]) + int(rr_c[4 + q][y * 4 + x])) : pred_v[off + x];
                rec_u[off + x] = r_u;
                rec_v[off + x] = r_v;
                const int du = int(src_u[off + x]) - int(r_u);
                const int dv = int(src_v[off + x]) - int(r_v);
                sse += uint32_t(du * du + dv * dv);
            }
        }
    }
    out_bits = bits;
    return sse;
}

inline uint8_t resolve_chroma_mode(uint8_t chroma_sig, uint8_t luma_m) {
    return chroma_sig == mode_dm ? luma_m : chroma_sig;
}

inline uint8_t pick_luma_mode_8x8(const uint8_t *src_y, const uint8_t *rec_y,
                                  int bx, int by, const CtuNeighbors &nb) {
    static constexpr uint8_t modes[4] = {mode_planar, mode_dc, mode_horiz, mode_vert};
    uint8_t ref[33];
    build_intra_ref(ref, bx, by, 8, 0, nb, rec_y);
    uint32_t best = 0xffffffffu;
    uint8_t best_m = mode_planar;
    uint8_t pred[64];
    for (int i = 0; i < 4; ++i) {
        hevc_intra_predict_from_ref(pred, 8, false, modes[i], ref);
        const uint32_t sad = block_sad(src_y, 16, bx, by, pred, 8);
        if (sad < best) { best = sad; best_m = modes[i]; }
    }
    return best_m;
}

inline uint8_t pick_luma_mode_16x16(const uint8_t *src_y, const CtuNeighbors &nb,
                                    uint32_t *out_sad = nullptr) {
    static constexpr uint8_t modes[4] = {mode_planar, mode_dc, mode_horiz, mode_vert};
    static constexpr int qx[4] = {0, 8, 0, 8};
    static constexpr int qy[4] = {0, 0, 8, 8};
    uint8_t refs[4][33];
    for (int q = 0; q < 4; ++q)
        build_intra_ref(refs[q], qx[q], qy[q], 8, 0, nb, src_y);
    uint32_t best = 0xffffffffu;
    uint8_t best_m = mode_planar;
    uint8_t pred[64];
    for (int i = 0; i < 4; ++i) {
        uint32_t sad = 0;
        for (int q = 0; q < 4; ++q) {
            hevc_intra_predict_from_ref(pred, 8, false, modes[i], refs[q]);
            sad += block_sad(src_y, 16, qx[q], qy[q], pred, 8);
            if (sad >= best) break;
        }
        if (sad < best) { best = sad; best_m = modes[i]; }
    }
    if (out_sad) *out_sad = best;
    return best_m;
}

inline uint8_t pick_chroma_mode(const uint8_t *src_u, const uint8_t *rec_u,
                                const uint8_t *src_v, const uint8_t *rec_v,
                                int bx, int by, bool full_ctu, uint8_t luma_m,
                                const CtuNeighbors &nb) {
    static constexpr uint8_t sigs[5] = {mode_dm, mode_planar, mode_vert, mode_horiz, mode_dc};
    static constexpr int qx[4] = {0, 4, 0, 4};
    static constexpr int qy[4] = {0, 0, 4, 4};
    uint8_t ref_u[4][33], ref_v[4][33];
    if (full_ctu) {
        for (int q = 0; q < 4; ++q) {
            build_intra_ref(ref_u[q], qx[q], qy[q], 4, 1, nb, src_u);
            build_intra_ref(ref_v[q], qx[q], qy[q], 4, 2, nb, src_v);
        }
    } else {
        build_intra_ref(ref_u[0], bx, by, 4, 1, nb, rec_u);
        build_intra_ref(ref_v[0], bx, by, 4, 2, nb, rec_v);
    }
    uint32_t best = 0xffffffffu;
    uint8_t best_s = mode_dm;
    uint8_t pu[16], pv[16];
    for (int i = 0; i < 5; ++i) {
        const uint8_t cs = sigs[i];
        if (cs != mode_dm && cs == luma_m) continue;
        const uint8_t cm = resolve_chroma_mode(cs, luma_m);
        uint32_t sad = (cs == mode_dm) ? 0u : 8u;
        if (full_ctu) {
            for (int q = 0; q < 4; ++q) {
                hevc_intra_predict_from_ref(pu, 4, true, cm, ref_u[q]);
                hevc_intra_predict_from_ref(pv, 4, true, cm, ref_v[q]);
                sad += block_sad(src_u, 8, qx[q], qy[q], pu, 4) +
                       block_sad(src_v, 8, qx[q], qy[q], pv, 4);
            }
        } else {
            hevc_intra_predict_from_ref(pu, 4, true, cm, ref_u[0]);
            hevc_intra_predict_from_ref(pv, 4, true, cm, ref_v[0]);
            sad += block_sad(src_u, 8, bx, by, pu, 4) +
                   block_sad(src_v, 8, bx, by, pv, 4);
        }
        if (sad < best) { best = sad; best_s = cs; }
        if (cs == mode_dm && sad <= (full_ctu ? 64u : 16u)) break;
    }
    return best_s;
}

inline void finalize_ctu_edges(CtuRecord &out) {
    for (int x = 0; x < 16; ++x) out.edge.y[x] = out.pixels[15 * 16 + x];
    for (int x = 0; x < 8; ++x) {
        out.edge.u[x] = out.pixels[256 + 7 * 8 + x];
        out.edge.v[x] = out.pixels[320 + 7 * 8 + x];
    }
    for (int i = 0; i < 32; ++i) out.edge.pad[i] = 0;
    for (int i = 0; i < 58; ++i) out.motion.pad[i] = 0;
    out.pad[0] = 0;
}

template<class Math>
void analyze_ctu_i(const CtuPixels &px, CtuRecord &out, const CtuNeighbors &nb,
                   int qp, const Math &math) {
    static constexpr int qx_y[4] = {0, 8, 0, 8};
    static constexpr int qy_y[4] = {0, 0, 8, 8};
    static constexpr int qx_c[4] = {0, 4, 0, 4};
    static constexpr int qy_c[4] = {0, 0, 4, 4};

    const uint8_t *src_y = px.source;
    const uint8_t *src_u = px.source + 256;
    const uint8_t *src_v = px.source + 320;
    const int qpc = chroma_qp(qp);
    const uint32_t lam = rdo_lambda[clamp_int(qp, 0, 51)];

    const uint8_t best16_lmode = pick_luma_mode_16x16(src_y, nb);
    const uint8_t best16_cmode = pick_chroma_mode(src_u, src_u, src_v, src_v, 0, 0, true, best16_lmode, nb);
    uint8_t best16_rec_y[256], best16_rec_u[64], best16_rec_v[64];
    int16_t best16_yc[256], best16_uc[64], best16_vc[64];
    uint8_t best16_cy[4]{}, best16_cu[4]{}, best16_cv[4]{};

    uint32_t sse16 = 0, q0_y_sse = 0, q0_y_bits = 1, q0_c_sse = 0, q0_c_bits = 2;
    uint32_t bits16 = 4u + (best16_cmode == mode_dm ? 1u : 3u);
    const uint8_t cm16 = resolve_chroma_mode(best16_cmode, best16_lmode);
    for (int q = 0; q < 4; ++q) {
        const uint32_t sy = encode_tb_8x8_intra(src_y, best16_rec_y, qx_y[q], qy_y[q], best16_lmode, qp, nb, math,
                                                best16_yc + q * 64, best16_cy[q]);
        const uint32_t by_bits = best16_cy[q] ? approx_coeff_bits(best16_yc + q * 64, 64) : 1u;
        sse16 += sy;
        bits16 += by_bits;
        const uint32_t sc = encode_tb_chroma_pair(src_u, best16_rec_u, src_v, best16_rec_v,
                                                  qx_c[q], qy_c[q], cm16, qpc, nb, math,
                                                  best16_uc + q * 16, best16_cu[q],
                                                  best16_vc + q * 16, best16_cv[q]);
        const uint32_t bc_bits = (best16_cu[q] ? approx_coeff_bits(best16_uc + q * 16, 16) : 1u) +
                                 (best16_cv[q] ? approx_coeff_bits(best16_vc + q * 16, 16) : 1u);
        sse16 += sc;
        bits16 += bc_bits;
        if (q == 0) { q0_y_sse = sy; q0_y_bits = by_bits; q0_c_sse = sc; q0_c_bits = bc_bits; }
    }
    const uint32_t best16_cost = sse16 + lam * bits16;

    uint8_t rec8_y[256], rec8_u[64], rec8_v[64];
    int16_t yc8[256], uc8[64], vc8[64];
    uint8_t lmode8[4], cmode8[4], stu8[4], cy8[16]{}, cu8[4]{}, cv8[4]{};
    uint32_t total8_cost = lam * 2;

    if (best16_cost <= lam * 128u) {
        total8_cost = best16_cost;
    } else for (int q = 0; q < 4; ++q) {
        const int bx = qx_y[q], by = qy_y[q];
        const uint8_t lm = pick_luma_mode_8x8(src_y, rec8_y, bx, by, nb);

        int16_t lv8[64];
        uint8_t cbf8 = 0;
        uint32_t sse_8, y8_bits;
        if (q == 0 && lm == best16_lmode) {
            sse_8 = q0_y_sse;
            y8_bits = q0_y_bits;
            cbf8 = best16_cy[0];
            for (int i = 0; i < 64; ++i) lv8[i] = best16_yc[i];
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    rec8_y[y * 16 + x] = best16_rec_y[y * 16 + x];
        } else {
            sse_8 = encode_tb_8x8_intra(src_y, rec8_y, bx, by, lm, qp, nb, math, lv8, cbf8);
            y8_bits = cbf8 ? approx_coeff_bits(lv8, 64) : 1u;
        }
        const uint32_t cost_8 = sse_8 + lam * (5u + y8_bits);

        static constexpr int sx4[4] = {0, 4, 0, 4};
        static constexpr int sy4[4] = {0, 0, 4, 4};
        int16_t lv4[64];
        uint8_t cbf4[4];
        uint32_t cost_4 = 0xffffffffu;
        uint8_t rec_opt8[64];
        if (cbf8 && cost_8 > lam * 72u) {
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    rec_opt8[y * 8 + x] = rec8_y[(by + y) * 16 + (bx + x)];
            uint32_t sse_4 = 0, bits_4 = 7;
            for (int s = 0; s < 4; ++s) {
                sse_4 += encode_tb_4x4(src_y, rec8_y, bx + sx4[s], by + sy4[s], 0, lm, qp,
                                       nb, math, lv4 + s * 16, cbf4[s]);
                bits_4 += cbf4[s] ? approx_coeff_bits(lv4 + s * 16, 16) : 1u;
            }
            cost_4 = sse_4 + lam * bits_4;
        }

        lmode8[q] = lm;
        if (cost_8 <= cost_4) {
            stu8[q] = 0;
            cy8[q * 4] = cbf8; cy8[q * 4 + 1] = cy8[q * 4 + 2] = cy8[q * 4 + 3] = 0;
            for (int i = 0; i < 64; ++i) yc8[q * 64 + i] = lv8[i];
            if (cost_4 != 0xffffffffu) {
                for (int y = 0; y < 8; ++y)
                    for (int x = 0; x < 8; ++x)
                        rec8_y[(by + y) * 16 + (bx + x)] = rec_opt8[y * 8 + x];
            }
            total8_cost += cost_8;
        } else {
            stu8[q] = 1;
            for (int s = 0; s < 4; ++s) cy8[q * 4 + s] = cbf4[s];
            for (int i = 0; i < 64; ++i) yc8[q * 64 + i] = lv4[i];
            total8_cost += cost_4;
        }
        if (total8_cost >= best16_cost) break;

        const int bcx = qx_c[q], bcy = qy_c[q];
        const uint8_t cs = pick_chroma_mode(src_u, rec8_u, src_v, rec8_v, bcx, bcy, false, lm, nb);
        const uint8_t cm = resolve_chroma_mode(cs, lm);
        cmode8[q] = cs;
        uint32_t sse_c, cb_bits;
        if (q == 0 && cm == cm16) {
            sse_c = q0_c_sse;
            cb_bits = q0_c_bits;
            cu8[0] = best16_cu[0]; cv8[0] = best16_cv[0];
            for (int i = 0; i < 16; ++i) { uc8[i] = best16_uc[i]; vc8[i] = best16_vc[i]; }
            for (int y = 0; y < 4; ++y)
                for (int x = 0; x < 4; ++x) {
                    rec8_u[y * 8 + x] = best16_rec_u[y * 8 + x];
                    rec8_v[y * 8 + x] = best16_rec_v[y * 8 + x];
                }
        } else {
            sse_c = encode_tb_chroma_pair(src_u, rec8_u, src_v, rec8_v, bcx, bcy, cm, qpc,
                                          nb, math, uc8 + q * 16, cu8[q], vc8 + q * 16, cv8[q]);
            cb_bits = (cu8[q] ? approx_coeff_bits(uc8 + q * 16, 16) : 1u) +
                      (cv8[q] ? approx_coeff_bits(vc8 + q * 16, 16) : 1u);
        }
        const uint32_t bits_c = (cs == mode_dm ? 1u : 3u) + cb_bits;
        total8_cost += sse_c + lam * bits_c;
        if (total8_cost >= best16_cost) break;
    }

    out.cu_kind = cu_intra;
    out.motion.mv_x = 0; out.motion.mv_y = 0;
    out.motion.is_inter = 0; out.motion.is_skip = 0;
    out.mvd_x = 0; out.mvd_y = 0;
    out.merge_idx = 0; out.mvp_flag = 0; out.root_cbf = 1;

    if (best16_cost <= total8_cost) {
        out.split_cu = 0;
        for (int q = 0; q < 4; ++q) {
            out.luma_mode[q] = best16_lmode;
            out.chroma_mode[q] = best16_cmode;
            out.split_tu[q] = 0;
            out.cbf_y[q * 4] = best16_cy[q];
            out.cbf_y[q * 4 + 1] = out.cbf_y[q * 4 + 2] = out.cbf_y[q * 4 + 3] = 0;
            out.cbf_u[q] = best16_cu[q];
            out.cbf_v[q] = best16_cv[q];
        }
        for (int i = 0; i < 256; ++i) { out.y_coeff[i] = best16_yc[i]; out.pixels[i] = best16_rec_y[i]; }
        for (int i = 0; i < 64; ++i) {
            out.u_coeff[i] = best16_uc[i]; out.v_coeff[i] = best16_vc[i];
            out.pixels[256 + i] = best16_rec_u[i]; out.pixels[320 + i] = best16_rec_v[i];
        }
    } else {
        out.split_cu = 1;
        for (int q = 0; q < 4; ++q) {
            out.luma_mode[q] = lmode8[q];
            out.chroma_mode[q] = cmode8[q];
            out.split_tu[q] = stu8[q];
            for (int s = 0; s < 4; ++s) out.cbf_y[q * 4 + s] = cy8[q * 4 + s];
            out.cbf_u[q] = cu8[q];
            out.cbf_v[q] = cv8[q];
        }
        for (int i = 0; i < 256; ++i) { out.y_coeff[i] = yc8[i]; out.pixels[i] = rec8_y[i]; }
        for (int i = 0; i < 64; ++i) {
            out.u_coeff[i] = uc8[i]; out.v_coeff[i] = vc8[i];
            out.pixels[256 + i] = rec8_u[i]; out.pixels[320 + i] = rec8_v[i];
        }
    }
    finalize_ctu_edges(out);
}

// H5-Fast P-slice 16x16 CTU analysis: P_Skip vs P_Merge vs P_AMVP (fast 8-tap qpel ME) vs gated Intra.
template<class Math>
void analyze_ctu_p(const CtuPixels &px, CtuRecord &out, const RefView &ref,
                   const CtuNeighbors &nb, int qp, const Math &math) {
    const uint8_t *src_y = px.source;
    const uint8_t *src_u = px.source + 256;
    const uint8_t *src_v = px.source + 320;
    const uint32_t lam = rdo_lambda[clamp_int(qp, 0, 51)];

    Mv merge_list[5], amvp_list[2];
    derive_merge_list(nb, merge_list);
    derive_amvp_list(nb, amvp_list);

    uint32_t best_cost = 0xffffffffu;
    uint32_t best_inter_sad_y = 0xffffffffu;

    // 1. P_Skip across unique Merge candidates (luma-first chroma skip)
    unsigned best_merge_idx = 0;
    uint32_t best_skip_sse = 0xffffffffu;
    uint8_t best_m_py[256], best_m_pu[64], best_m_pv[64];
    for (unsigned mi = 0; mi < 5; ++mi) {
        bool dup = false;
        for (unsigned prev = 0; prev < mi; ++prev) {
            if (same_mv(merge_list[prev], merge_list[mi])) { dup = true; break; }
        }
        if (dup) continue;
        uint8_t py[256], pu[64], pv[64];
        hevc_inter_predict_luma_qpel(py, ref, merge_list[mi].x, merge_list[mi].y);
        uint32_t sse = 0, sady = 0;
        for (int i = 0; i < 256; i += 4) {
            const int d0 = int(src_y[i + 0]) - int(py[i + 0]);
            const int d1 = int(src_y[i + 1]) - int(py[i + 1]);
            const int d2 = int(src_y[i + 2]) - int(py[i + 2]);
            const int d3 = int(src_y[i + 3]) - int(py[i + 3]);
            sse += uint32_t(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            sady += uint32_t(iabs(d0) + iabs(d1) + iabs(d2) + iabs(d3));
        }
        if (sady < best_inter_sad_y) best_inter_sad_y = sady;
        if (sse + lam * (2u + mi) >= best_cost && sse >= best_skip_sse) continue;
        hevc_inter_predict_chroma_epel(pu, ref.u, ref.uv_stride, merge_list[mi].x, merge_list[mi].y);
        hevc_inter_predict_chroma_epel(pv, ref.v, ref.uv_stride, merge_list[mi].x, merge_list[mi].y);
        for (int i = 0; i < 64; ++i) {
            int du = int(src_u[i]) - int(pu[i]);
            int dv = int(src_v[i]) - int(pv[i]);
            sse += uint32_t(du * du + dv * dv);
        }
        const uint32_t cost = sse + lam * (2u + mi);
        if (sse < best_skip_sse) {
            best_skip_sse = sse;
            best_merge_idx = mi;
            for (int i = 0; i < 256; ++i) best_m_py[i] = py[i];
            for (int i = 0; i < 64; ++i) { best_m_pu[i] = pu[i]; best_m_pv[i] = pv[i]; }
        }
        if (cost < best_cost) {
            best_cost = cost;
            out.cu_kind = cu_pskip;
            out.split_cu = 0;
            out.merge_idx = uint8_t(mi);
            out.mvp_flag = 0;
            out.root_cbf = 0;
            out.mvd_x = 0; out.mvd_y = 0;
            out.motion.mv_x = merge_list[mi].x;
            out.motion.mv_y = merge_list[mi].y;
            out.motion.is_inter = 1;
            out.motion.is_skip = 1;
            for (int i = 0; i < 16; ++i) out.cbf_y[i] = 0;
            for (int i = 0; i < 4; ++i) { out.cbf_u[i] = 0; out.cbf_v[i] = 0; out.split_tu[i] = 0; }
            for (int i = 0; i < 256; ++i) out.pixels[i] = py[i];
            for (int i = 0; i < 64; ++i) { out.pixels[256 + i] = pu[i]; out.pixels[320 + i] = pv[i]; }
            if (best_cost <= lam * 8u) break;
        }
    }

    // 2+3. Smart single-residual inter decision: run ME first (if skip not cheap), encode Merge+AMVP only when close!
    if (best_cost > lam * 18u) {
        const uint32_t slam = sad_lambda[clamp_int(qp, 0, 51)];
        uint8_t py[256], pu[64], pv[64];
        bool has_py = false;
        uint32_t amvp_sad = 0;
        const Mv mv = search_qpel_mv(src_y, ref, amvp_list, qp, py, &has_py, &amvp_sad);
        const uint32_t b0 = approx_mvd_bits(mv.x - amvp_list[0].x, mv.y - amvp_list[0].y);
        const uint32_t b1 = approx_mvd_bits(mv.x - amvp_list[1].x, mv.y - amvp_list[1].y);
        const uint8_t mvp_idx = (b1 < b0) ? 1u : 0u;
        const uint32_t mvd_b = (mvp_idx == 0) ? b0 : b1;
        const bool same_as_merge = same_mv(mv, merge_list[best_merge_idx]);

        const uint32_t merge_sad = block_sad(src_y, 16, 0, 0, best_m_py, 16);
        const uint32_t merge_score = merge_sad + slam * (4u + best_merge_idx);
        uint32_t amvp_score = 0xffffffffu;
        bool have_amvp = false;
        if (!(same_as_merge && 4u + best_merge_idx <= 5u + mvd_b)) {
            if (!has_py) {
                hevc_inter_predict_luma_qpel(py, ref, mv.x, mv.y);
                amvp_sad = block_sad(src_y, 16, 0, 0, py, 16);
            }
            if (amvp_sad < best_inter_sad_y) best_inter_sad_y = amvp_sad;
            amvp_score = amvp_sad + slam * (5u + mvd_b);
            have_amvp = true;
        }

        const bool try_merge = (best_cost > lam * (23u + best_merge_idx)) &&
                               (!have_amvp || merge_score * 100u <= amvp_score * 115u);
        const bool try_amvp = have_amvp && (!try_merge || amvp_score * 100u <= merge_score * 115u);

        if (try_merge) {
            int16_t yc[256], uc[64], vc[64];
            uint8_t cy[4], cu[4], cv[4], ry[256], ru[64], rv[64];
            uint32_t rbits = 0; bool any_nz = false;
            const uint32_t sse = encode_inter_residual(px, best_m_py, best_m_pu, best_m_pv, qp, math,
                                                       yc, uc, vc, cy, cu, cv, ry, ru, rv, rbits, any_nz);
            if (any_nz) {
                const uint32_t cost = sse + lam * (4u + best_merge_idx + rbits);
                if (cost < best_cost) {
                    best_cost = cost;
                    out.cu_kind = cu_pmerge; out.split_cu = 0; out.merge_idx = uint8_t(best_merge_idx);
                    out.mvp_flag = 0; out.root_cbf = 1; out.mvd_x = 0; out.mvd_y = 0;
                    out.motion.mv_x = merge_list[best_merge_idx].x; out.motion.mv_y = merge_list[best_merge_idx].y;
                    out.motion.is_inter = 1; out.motion.is_skip = 0;
                    for (int q = 0; q < 4; ++q) {
                        out.cbf_y[q * 4] = cy[q]; out.cbf_y[q * 4 + 1] = out.cbf_y[q * 4 + 2] = out.cbf_y[q * 4 + 3] = 0;
                        out.cbf_u[q] = cu[q]; out.cbf_v[q] = cv[q]; out.split_tu[q] = 0;
                    }
                    for (int i = 0; i < 256; ++i) { out.y_coeff[i] = yc[i]; out.pixels[i] = ry[i]; }
                    for (int i = 0; i < 64; ++i) { out.u_coeff[i] = uc[i]; out.v_coeff[i] = vc[i]; out.pixels[256 + i] = ru[i]; out.pixels[320 + i] = rv[i]; }
                }
            }
        }
        if (try_amvp) {
            hevc_inter_predict_chroma_epel(pu, ref.u, ref.uv_stride, mv.x, mv.y);
            hevc_inter_predict_chroma_epel(pv, ref.v, ref.uv_stride, mv.x, mv.y);
            int16_t yc[256], uc[64], vc[64];
            uint8_t cy[4], cu[4], cv[4], ry[256], ru[64], rv[64];
            uint32_t rbits = 0; bool any_nz = false;
            const uint32_t sse = encode_inter_residual(px, py, pu, pv, qp, math,
                                                       yc, uc, vc, cy, cu, cv, ry, ru, rv, rbits, any_nz);
            const uint32_t cost = sse + lam * (5u + mvd_b + (any_nz ? rbits : 1u));
            if (cost < best_cost) {
                best_cost = cost;
                out.cu_kind = cu_pamvp; out.split_cu = 0; out.merge_idx = 0;
                out.mvp_flag = mvp_idx; out.root_cbf = any_nz ? 1u : 0u;
                out.mvd_x = int16_t(mv.x - amvp_list[mvp_idx].x);
                out.mvd_y = int16_t(mv.y - amvp_list[mvp_idx].y);
                out.motion.mv_x = mv.x; out.motion.mv_y = mv.y;
                out.motion.is_inter = 1; out.motion.is_skip = 0;
                for (int q = 0; q < 4; ++q) {
                    out.cbf_y[q * 4] = any_nz ? cy[q] : 0; out.cbf_y[q * 4 + 1] = out.cbf_y[q * 4 + 2] = out.cbf_y[q * 4 + 3] = 0;
                    out.cbf_u[q] = any_nz ? cu[q] : 0; out.cbf_v[q] = any_nz ? cv[q] : 0; out.split_tu[q] = 0;
                }
                for (int i = 0; i < 256; ++i) { out.y_coeff[i] = yc[i]; out.pixels[i] = any_nz ? ry[i] : py[i]; }
                for (int i = 0; i < 64; ++i) { out.u_coeff[i] = uc[i]; out.v_coeff[i] = vc[i]; out.pixels[256 + i] = any_nz ? ru[i] : pu[i]; out.pixels[320 + i] = any_nz ? rv[i] : pv[i]; }
            }
        }
    }

    // 4. 16x16 Intra fallback in P-slice (provably skipped if best_cost <= lam*20, plus cached luma Intra SAD gate)
    if (best_cost > lam * 20u && best_inter_sad_y > 256u) {
        uint32_t intra_sad_y = 0;
        const uint8_t lm = pick_luma_mode_16x16(src_y, nb, &intra_sad_y);
        if (intra_sad_y * 2u < best_inter_sad_y * 3u) {
            static constexpr int qx_y[4] = {0, 8, 0, 8};
            static constexpr int qy_y[4] = {0, 0, 8, 8};
            static constexpr int qx_c[4] = {0, 4, 0, 4};
            static constexpr int qy_c[4] = {0, 0, 4, 4};
            const int qpc = chroma_qp(qp);
            const uint8_t cs = pick_chroma_mode(src_u, src_u, src_v, src_v, 0, 0, true, lm, nb);
            const uint8_t cm = resolve_chroma_mode(cs, lm);
            uint8_t ry[256], ru[64], rv[64];
            int16_t yc[256], uc[64], vc[64];
            uint8_t cy[4], cu[4], cv[4];
            uint32_t sse = 0, bits = 7u + (cs == mode_dm ? 1u : 3u);
            for (int q = 0; q < 4; ++q) {
                sse += encode_tb_8x8_intra(src_y, ry, qx_y[q], qy_y[q], lm, qp, nb, math, yc + q * 64, cy[q]);
                bits += cy[q] ? approx_coeff_bits(yc + q * 64, 64) : 1u;
                sse += encode_tb_chroma_pair(src_u, ru, src_v, rv, qx_c[q], qy_c[q], cm, qpc, nb, math,
                                             uc + q * 16, cu[q], vc + q * 16, cv[q]);
                bits += (cu[q] ? approx_coeff_bits(uc + q * 16, 16) : 1u) + (cv[q] ? approx_coeff_bits(vc + q * 16, 16) : 1u);
            }
            const uint32_t cost = sse + lam * bits;
            if (cost < best_cost) {
                out.cu_kind = cu_intra;
                out.split_cu = 0;
                out.merge_idx = 0;
                out.mvp_flag = 0;
                out.root_cbf = 1;
                out.mvd_x = 0; out.mvd_y = 0;
                out.motion.mv_x = 0; out.motion.mv_y = 0;
                out.motion.is_inter = 0; out.motion.is_skip = 0;
                for (int q = 0; q < 4; ++q) {
                    out.luma_mode[q] = lm;
                    out.chroma_mode[q] = cs;
                    out.split_tu[q] = 0;
                    out.cbf_y[q * 4] = cy[q];
                    out.cbf_y[q * 4 + 1] = out.cbf_y[q * 4 + 2] = out.cbf_y[q * 4 + 3] = 0;
                    out.cbf_u[q] = cu[q]; out.cbf_v[q] = cv[q];
                }
                for (int i = 0; i < 256; ++i) { out.y_coeff[i] = yc[i]; out.pixels[i] = ry[i]; }
                for (int i = 0; i < 64; ++i) {
                    out.u_coeff[i] = uc[i]; out.v_coeff[i] = vc[i];
                    out.pixels[256 + i] = ru[i]; out.pixels[320 + i] = rv[i];
                }
            }
        }
    }

    finalize_ctu_edges(out);
}

template<class Math>
void analyze_ctu_p(const CtuPixels &px, CtuRecord &out, const RefWindow &ref,
                   const CtuNeighbors &nb, int qp, const Math &math) {
    analyze_ctu_p(px, out, make_ref_view(ref), nb, qp, math);
}

}  // namespace hevcenc
