// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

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
    uint8_t left_luma_mode[2];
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

// Lightweight zero-copy view into RefWindow or a row reference strip.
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

inline int floor_shift(int x, unsigned bits) {
    return x < 0 ? -1 - ((-1 - x) >> bits) : x >> bits;
}

inline uint32_t satd_4x4_diff(const int d[16]) {
    int t[16];
    for (int r = 0; r < 4; ++r) {
        const int a0 = d[r * 4 + 0] + d[r * 4 + 2];
        const int a1 = d[r * 4 + 1] + d[r * 4 + 3];
        const int a2 = d[r * 4 + 0] - d[r * 4 + 2];
        const int a3 = d[r * 4 + 1] - d[r * 4 + 3];
        t[r * 4 + 0] = a0 + a1;
        t[r * 4 + 1] = a2 + a3;
        t[r * 4 + 2] = a0 - a1;
        t[r * 4 + 3] = a2 - a3;
    }
    uint32_t s = 0;
    for (int c = 0; c < 4; ++c) {
        const int b0 = t[0 * 4 + c] + t[2 * 4 + c];
        const int b1 = t[1 * 4 + c] + t[3 * 4 + c];
        const int b2 = t[0 * 4 + c] - t[2 * 4 + c];
        const int b3 = t[1 * 4 + c] - t[3 * 4 + c];
        s += uint32_t(iabs(b0 + b1) + iabs(b2 + b3) + iabs(b0 - b1) + iabs(b2 - b3));
    }
    return (s + 1u) >> 1;
}

__attribute__((noinline, optimize("O2")))
inline uint32_t block_satd(const uint8_t *src, int src_stride, int bx, int by,
                           const uint8_t *pred, int pred_stride, int rw, int rh) {
    uint32_t total = 0;
    for (int y = 0; y < rh; y += 4) {
        const uint8_t *sy0 = src + (by + y) * src_stride + bx;
        const uint8_t *py0 = pred + y * pred_stride;
        for (int x = 0; x < rw; x += 4) {
            const uint8_t *s0 = sy0 + x, *p0 = py0 + x;
            const int d00 = int(s0[0]) - int(p0[0]), d01 = int(s0[1]) - int(p0[1]);
            const int d02 = int(s0[2]) - int(p0[2]), d03 = int(s0[3]) - int(p0[3]);
            const int a00 = d00 + d02, a01 = d01 + d03, a02 = d00 - d02, a03 = d01 - d03;
            const int t00 = a00 + a01, t01 = a02 + a03, t02 = a00 - a01, t03 = a02 - a03;

            const uint8_t *s1 = s0 + src_stride, *p1 = p0 + pred_stride;
            const int d10 = int(s1[0]) - int(p1[0]), d11 = int(s1[1]) - int(p1[1]);
            const int d12 = int(s1[2]) - int(p1[2]), d13 = int(s1[3]) - int(p1[3]);
            const int a10 = d10 + d12, a11 = d11 + d13, a12 = d10 - d12, a13 = d11 - d13;
            const int t10 = a10 + a11, t11 = a12 + a13, t12 = a10 - a11, t13 = a12 - a13;

            const uint8_t *s2 = s1 + src_stride, *p2 = p1 + pred_stride;
            const int d20 = int(s2[0]) - int(p2[0]), d21 = int(s2[1]) - int(p2[1]);
            const int d22 = int(s2[2]) - int(p2[2]), d23 = int(s2[3]) - int(p2[3]);
            const int a20 = d20 + d22, a21 = d21 + d23, a22 = d20 - d22, a23 = d21 - d23;
            const int t20 = a20 + a21, t21 = a22 + a23, t22 = a20 - a21, t23 = a22 - a23;

            const uint8_t *s3 = s2 + src_stride, *p3 = p2 + pred_stride;
            const int d30 = int(s3[0]) - int(p3[0]), d31 = int(s3[1]) - int(p3[1]);
            const int d32 = int(s3[2]) - int(p3[2]), d33 = int(s3[3]) - int(p3[3]);
            const int a30 = d30 + d32, a31 = d31 + d33, a32 = d30 - d32, a33 = d31 - d33;
            const int t30 = a30 + a31, t31 = a32 + a33, t32 = a30 - a31, t33 = a32 - a33;

            uint32_t s = 0;
            {
                const int b0 = t00 + t20, b1 = t10 + t30, b2 = t00 - t20, b3 = t10 - t30;
                s += uint32_t(iabs(b0 + b1) + iabs(b2 + b3) + iabs(b0 - b1) + iabs(b2 - b3));
            }
            {
                const int b0 = t01 + t21, b1 = t11 + t31, b2 = t01 - t21, b3 = t11 - t31;
                s += uint32_t(iabs(b0 + b1) + iabs(b2 + b3) + iabs(b0 - b1) + iabs(b2 - b3));
            }
            {
                const int b0 = t02 + t22, b1 = t12 + t32, b2 = t02 - t22, b3 = t12 - t32;
                s += uint32_t(iabs(b0 + b1) + iabs(b2 + b3) + iabs(b0 - b1) + iabs(b2 - b3));
            }
            {
                const int b0 = t03 + t23, b1 = t13 + t33, b2 = t03 - t23, b3 = t13 - t33;
                s += uint32_t(iabs(b0 + b1) + iabs(b2 + b3) + iabs(b0 - b1) + iabs(b2 - b3));
            }
            total += (s + 1u) >> 1;
        }
    }
    return total;
}

inline void hevc_mpm_list(uint8_t cand_a, uint8_t cand_b, uint8_t mpm[3]) {
    if (cand_a == cand_b) {
        if (cand_a < 2) { mpm[0] = 0; mpm[1] = 1; mpm[2] = 26; }
        else {
            mpm[0] = cand_a;
            mpm[1] = uint8_t(2 + ((cand_a + 29) % 32));
            mpm[2] = uint8_t(2 + ((cand_a - 2 + 1) % 32));
        }
    } else {
        mpm[0] = cand_a; mpm[1] = cand_b;
        if (cand_a != 0 && cand_b != 0) mpm[2] = 0;
        else if (cand_a != 1 && cand_b != 1) mpm[2] = 1;
        else mpm[2] = 26;
    }
}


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

inline void set_motion_uniform(MotionInfo &m, int16_t mx, int16_t my, uint8_t inter, uint8_t skip) {
    for (int i = 0; i < 4; ++i) { m.mv_x[i] = mx; m.mv_y[i] = my; }
    m.is_inter = inter; m.is_skip = skip;
}

__attribute__((noinline, optimize("Os")))
inline void build_merge_5(bool ha1, Mv a1, bool hb1, Mv b1, bool hb0, Mv b0,
                          bool ha0, Mv a0, bool hb2, Mv b2, Mv cand[5]) {
    unsigned n = 0;
    if (ha1) cand[n++] = a1;
    if (hb1 && (!ha1 || !same_mv(a1, b1))) cand[n++] = b1;
    if (hb0 && (!hb1 || !same_mv(b1, b0))) cand[n++] = b0;
    if (ha0 && (!ha1 || !same_mv(a1, a0))) cand[n++] = a0;
    if (n < 4 && hb2 && (!ha1 || !same_mv(a1, b2)) && (!hb1 || !same_mv(b1, b2)))
        cand[n++] = b2;
    while (n < 5) cand[n++] = Mv{0, 0};
}

__attribute__((noinline, optimize("Os")))
inline void build_amvp_2(bool ha0, Mv a0, bool ha1, Mv a1,
                         bool hb0, Mv b0, bool hb1, Mv b1, bool hb2, Mv b2, Mv cand[2]) {
    const bool ha = ha0 || ha1;
    const Mv a = ha0 ? a0 : a1;
    bool hb = false;
    Mv b{0, 0};
    if (hb0) { hb = true; b = b0; }
    else if (hb1) { hb = true; b = b1; }
    else if (hb2) { hb = true; b = b2; }
    unsigned n = 0;
    if (ha) cand[n++] = a;
    if (hb && (!ha || !same_mv(a, b))) cand[n++] = b;
    while (n < 2) cand[n++] = Mv{0, 0};
}

// ITU-T H.265 8.5.3.2.2 & 8.5.3.2.6 Spatial Merge & AMVP for PART_2Nx2N, PART_2NxN, PART_Nx2N.
inline void derive_merge_list(const CtuNeighbors &nb, Mv cand[5]) {
    const bool ha1 = nb.has_left && nb.mv_a1.is_inter;
    const bool hb1 = nb.has_above && nb.mv_b1.is_inter;
    const bool hb0 = nb.has_above_right && nb.mv_b0.is_inter;
    const bool hb2 = nb.has_above_left && nb.mv_b2.is_inter;
    build_merge_5(ha1, Mv{nb.mv_a1.mv_x[3], nb.mv_a1.mv_y[3]},
                  hb1, Mv{nb.mv_b1.mv_x[3], nb.mv_b1.mv_y[3]},
                  hb0, Mv{nb.mv_b0.mv_x[2], nb.mv_b0.mv_y[2]},
                  false, Mv{0, 0},
                  hb2, Mv{nb.mv_b2.mv_x[3], nb.mv_b2.mv_y[3]}, cand);
}

inline void derive_amvp_list(const CtuNeighbors &nb, Mv cand[2]) {
    const bool ha1 = nb.has_left && nb.mv_a1.is_inter;
    const bool hb0 = nb.has_above_right && nb.mv_b0.is_inter;
    const bool hb1 = nb.has_above && nb.mv_b1.is_inter;
    const bool hb2 = nb.has_above_left && nb.mv_b2.is_inter;
    build_amvp_2(false, Mv{0, 0}, ha1, Mv{nb.mv_a1.mv_x[3], nb.mv_a1.mv_y[3]},
                 hb0, Mv{nb.mv_b0.mv_x[2], nb.mv_b0.mv_y[2]},
                 hb1, Mv{nb.mv_b1.mv_x[3], nb.mv_b1.mv_y[3]},
                 hb2, Mv{nb.mv_b2.mv_x[3], nb.mv_b2.mv_y[3]}, cand);
}

__attribute__((noinline, optimize("Os")))
inline void derive_part_lists(const CtuNeighbors &nb, uint8_t pmode, unsigned part, Mv p0_mv,
                              Mv merge_out[5], Mv amvp_out[2]) {
    const bool hl = nb.has_left && nb.mv_a1.is_inter;
    const bool ha = nb.has_above && nb.mv_b1.is_inter;
    const bool har = nb.has_above_right && nb.mv_b0.is_inter;
    const bool hal = nb.has_above_left && nb.mv_b2.is_inter;
    if (pmode == 1u) {
        if (part == 0) {
            const Mv a1{nb.mv_a1.mv_x[1], nb.mv_a1.mv_y[1]}, a0{nb.mv_a1.mv_x[3], nb.mv_a1.mv_y[3]};
            const Mv b1{nb.mv_b1.mv_x[3], nb.mv_b1.mv_y[3]}, b0{nb.mv_b0.mv_x[2], nb.mv_b0.mv_y[2]};
            const Mv b2{nb.mv_b2.mv_x[3], nb.mv_b2.mv_y[3]};
            build_merge_5(hl, a1, ha, b1, har, b0, hl, a0, hal, b2, merge_out);
            build_amvp_2(hl, a0, hl, a1, har, b0, ha, b1, hal, b2, amvp_out);
        } else {
            const Mv a1{nb.mv_a1.mv_x[3], nb.mv_a1.mv_y[3]}, b2{nb.mv_a1.mv_x[1], nb.mv_a1.mv_y[1]};
            build_merge_5(hl, a1, false, Mv{0, 0}, false, Mv{0, 0}, false, Mv{0, 0}, hl, b2, merge_out);
            build_amvp_2(false, Mv{0, 0}, hl, a1, false, Mv{0, 0}, true, p0_mv, hl, b2, amvp_out);
        }
    } else {
        if (part == 0) {
            const Mv a1{nb.mv_a1.mv_x[3], nb.mv_a1.mv_y[3]};
            const Mv b1{nb.mv_b1.mv_x[2], nb.mv_b1.mv_y[2]}, b0{nb.mv_b1.mv_x[3], nb.mv_b1.mv_y[3]};
            const Mv b2{nb.mv_b2.mv_x[3], nb.mv_b2.mv_y[3]};
            build_merge_5(hl, a1, ha, b1, ha, b0, false, Mv{0, 0}, hal, b2, merge_out);
            build_amvp_2(false, Mv{0, 0}, hl, a1, ha, b0, ha, b1, hal, b2, amvp_out);
        } else {
            const Mv b1{nb.mv_b1.mv_x[3], nb.mv_b1.mv_y[3]}, b0{nb.mv_b0.mv_x[2], nb.mv_b0.mv_y[2]};
            const Mv b2{nb.mv_b1.mv_x[2], nb.mv_b1.mv_y[2]};
            build_merge_5(false, Mv{0, 0}, ha, b1, har, b0, false, Mv{0, 0}, ha, b2, merge_out);
            build_amvp_2(false, Mv{0, 0}, true, p0_mv, har, b0, ha, b1, ha, b2, amvp_out);
        }
    }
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
__attribute__((noinline, HEVC_I_OPT))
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
#ifdef HEVCENC_SLICE_P
    // P-slice intra fallback uses only 8x8 luma (side=16) and 4x4 chroma (side=8), always n == side/2.
    const bool av_ll = (bx == 0 && by == 0) && nb.has_left;
    const bool av_l  = (bx == 0) ? nb.has_left : true;
    const bool av_tl = (by == 0) ? ((bx == 0) ? nb.has_above_left : nb.has_above)
                                 : ((bx == 0) ? nb.has_left : true);
    const bool av_t  = (by == 0) ? nb.has_above : true;
    const bool av_tr = (by == 0) ? ((bx == 0) ? nb.has_above : nb.has_above_right) : (bx == 0);
#else
    const int shift = plane ? 1 : 2;
    const unsigned z_cur = z_index_4x4(unsigned(bx) >> shift, unsigned(by) >> shift);
    bool av_ll = false;
    if (by + n < side) {
        if (bx == 0) av_ll = nb.has_left;
        else av_ll = z_index_4x4(unsigned(bx - 1) >> shift, unsigned(by + n) >> shift) < z_cur;
    }
    const bool av_l = (bx == 0) ? nb.has_left : true;
    const bool av_tl = (by == 0) ? ((bx == 0) ? nb.has_above_left : nb.has_above)
                                 : ((bx == 0) ? nb.has_left : true);
    const bool av_t = (by == 0) ? nb.has_above : true;
    bool av_tr = false;
    if (by == 0) {
        av_tr = (bx + n < side) ? nb.has_above : nb.has_above_right;
    } else if (bx + n < side) {
        av_tr = z_index_4x4(unsigned(bx + n) >> shift, unsigned(by - 1) >> shift) < z_cur;
    }
#endif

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

// ITU-T H.265 Table 8-4 & 8-5: angular intra prediction angles and inverse angles.
inline constexpr int8_t hevc_intra_angle[35] = {
    0, 0,
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26,
    -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32
};
inline constexpr int16_t hevc_inv_angle[15] = {
    -4096, -1638, -910, -630, -482, -390, -315, -256,
    -315, -390, -482, -630, -910, -1638, -4096
};

inline void hevc_smooth_intra_ref8(uint8_t p_filt[33], const uint8_t ref[33]) {
    p_filt[0] = ref[0];
    p_filt[32] = ref[32];
    for (int i = 1; i < 32; ++i)
        p_filt[i] = uint8_t((int(ref[i - 1]) + (int(ref[i]) << 1) + int(ref[i + 1]) + 2) >> 2);
}

__attribute__((noinline, HEVC_I_OPT))
inline void hevc_intra_predict_from_ref(uint8_t *pred, int n, bool is_chroma, uint8_t mode,
                                        const uint8_t ref[33], const uint8_t *pre_filt = nullptr) {
    uint8_t p_filt[33];
    const uint8_t *p = ref;
    // ITU-T H.265 Table 8-3: for nTbS == 8 luma, smooth ref iff mode in {0, 2, 18, 34}.
    if (!is_chroma && n == 8 && (mode == 0 || mode == 2 || mode == 18 || mode == 34)) {
        if (pre_filt) {
            p = pre_filt;
        } else {
            hevc_smooth_intra_ref8(p_filt, ref);
            p = p_filt;
        }
    }

    const int tl = p[2 * n];
    const uint8_t *top = p + 2 * n + 1;
    const int log2n = (n == 8) ? 3 : 2;

    if (mode == mode_planar) {
        const int tr = top[n], bl = p[2 * n - 1 - n];
        const int shift = log2n + 1;
        for (int y = 0; y < n; ++y) {
            const int ly = p[2 * n - 1 - y];
            const int hstep = tr - ly;
            const int ym = n - 1 - y;
            int hval = (n - 1) * ly + tr + (y + 1) * bl + n;
            uint8_t *out = pred + y * n;
            for (int x = 0; x < n; ++x) {
                out[x] = uint8_t((hval + ym * int(top[x])) >> shift);
                hval += hstep;
            }
        }
        return;
    }
    if (mode == mode_dc) {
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
        return;
    }

    // Angular modes 2..34 (ITU-T H.265 8.4.4.2.6)
    const int angle = hevc_intra_angle[mode];
    uint8_t ref_main[33];
    if (mode >= 18) {
        const uint8_t *rm_base;
        if (angle < 0) {
            for (int k = 0; k <= n; ++k) ref_main[n + k] = p[2 * n + k];
            const int min_k = floor_shift(n * angle, 5);
            if (min_k < -1) {
                const int inv_a = hevc_inv_angle[mode - 11];
                for (int k = min_k; k <= -1; ++k)
                    ref_main[n + k] = p[2 * n - ((k * inv_a + 128) >> 8)];
            }
            rm_base = ref_main + n;
        } else {
            rm_base = p + 2 * n;
        }
        for (int y = 0; y < n; ++y) {
            const int pos = (y + 1) * angle;
            const int iidx = floor_shift(pos, 5);
            const int ifact = pos & 31;
            const uint8_t *rm = rm_base + iidx + 1;
            uint8_t *out = pred + y * n;
            if (ifact != 0) {
                int a = rm[0];
                for (int x = 0; x < n; ++x) {
                    const int b = rm[x + 1];
                    out[x] = uint8_t(((a << 5) + ifact * (b - a) + 16) >> 5);
                    a = b;
                }
            } else {
                for (int x = 0; x < n; ++x)
                    out[x] = rm[x];
            }
        }
        if (mode == mode_vert && !is_chroma) {
            const int t0 = top[0];
            for (int y = 0; y < n; ++y) pred[y * n] = clip_u8(t0 + ((int(p[2 * n - 1 - y]) - tl) >> 1));
        }
    } else {
        for (int k = 0; k <= n; ++k) ref_main[n + k] = p[2 * n - k];
        if (angle < 0) {
            const int min_k = floor_shift(n * angle, 5);
            if (min_k < -1) {
                const int inv_a = hevc_inv_angle[mode - 11];
                for (int k = min_k; k <= -1; ++k)
                    ref_main[n + k] = p[2 * n + ((k * inv_a + 128) >> 8)];
            }
        } else {
            for (int k = n + 1; k <= 2 * n; ++k) ref_main[n + k] = p[2 * n - k];
        }
        for (int x = 0; x < n; ++x) {
            const int pos = (x + 1) * angle;
            const int iidx = floor_shift(pos, 5);
            const int ifact = pos & 31;
            const uint8_t *rm = ref_main + n + iidx + 1;
            uint8_t *out = pred + x;
            if (ifact != 0) {
                int a = rm[0];
                for (int y = 0; y < n; ++y) {
                    const int b = rm[y + 1];
                    *out = uint8_t(((a << 5) + ifact * (b - a) + 16) >> 5);
                    out += n;
                    a = b;
                }
            } else {
                for (int y = 0; y < n; ++y) {
                    *out = rm[y];
                    out += n;
                }
            }
        }
        if (mode == mode_horiz && !is_chroma) {
            const int l0 = p[2 * n - 1];
            for (int x = 0; x < n; ++x) pred[x] = clip_u8(l0 + ((int(top[x]) - tl) >> 1));
        }
    }
}

// Fused 8x8 luma intra SAD with row/column early exit (p must already be smoothed for modes {0, 2, 18, 34}).
__attribute__((noinline, HEVC_I_OPT))
inline uint32_t hevc_intra_sad_8x8(const uint8_t *src_y, int bx, int by,
                                   uint8_t mode, const uint8_t p[33], uint32_t limit) {
    const int tl = p[16];
    const uint8_t *top = p + 17;
    uint32_t s = 0;

    if (mode == mode_planar) {
        const int tr = top[8], bl = p[7];
        int ct[8];
        for (int x = 0; x < 8; ++x) ct[x] = (int(top[x]) << 3) - int(top[x]);
        for (int y = 0; y < 8; ++y) {
            const uint8_t *sr = src_y + (by + y) * 16 + bx;
            const int ly = p[15 - y], hstep = tr - ly;
            int hval = (ly << 3) - ly + tr + (y + 1) * bl + 8;
            for (int x = 0; x < 8; ++x) {
                s += uint32_t(iabs(int(sr[x]) - ((hval + ct[x]) >> 4)));
                hval += hstep;
                ct[x] -= int(top[x]);
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (mode == mode_dc) {
        int sum = 8;
        for (int i = 0; i < 8; ++i) sum += int(top[i]) + int(p[15 - i]);
        const int dc = sum >> 4;
        const int dc3 = 3 * dc + 2;
        {
            const uint8_t *sr = src_y + by * 16 + bx;
            s += uint32_t(iabs(int(sr[0]) - ((int(p[15]) + (dc << 1) + int(top[0]) + 2) >> 2)));
            for (int x = 1; x < 8; ++x)
                s += uint32_t(iabs(int(sr[x]) - ((int(top[x]) + dc3) >> 2)));
            if (s >= limit) return s;
        }
        for (int y = 1; y < 8; ++y) {
            const uint8_t *sr = src_y + (by + y) * 16 + bx;
            s += uint32_t(iabs(int(sr[0]) - ((int(p[15 - y]) + dc3) >> 2)));
#ifdef HEVCENC_SLICE_I
            s += uint32_t(iabs(int(sr[1]) - dc)) + uint32_t(iabs(int(sr[2]) - dc))
               + uint32_t(iabs(int(sr[3]) - dc)) + uint32_t(iabs(int(sr[4]) - dc))
               + uint32_t(iabs(int(sr[5]) - dc)) + uint32_t(iabs(int(sr[6]) - dc))
               + uint32_t(iabs(int(sr[7]) - dc));
#else
            for (int x = 1; x < 8; ++x) s += uint32_t(iabs(int(sr[x]) - dc));
#endif
            if (s >= limit) return s;
        }
        return s;
    }
    if (mode == mode_vert) {
#ifdef HEVCENC_SLICE_I
        const int t0 = top[0], t1 = top[1], t2 = top[2], t3 = top[3];
        const int t4 = top[4], t5 = top[5], t6 = top[6], t7 = top[7];
        for (int y = 0; y < 8; ++y) {
            const uint8_t *sr = src_y + (by + y) * 16 + bx;
            const int p0 = clip_u8(t0 + ((int(p[15 - y]) - tl) >> 1));
            s += uint32_t(iabs(int(sr[0]) - p0)) + uint32_t(iabs(int(sr[1]) - t1))
               + uint32_t(iabs(int(sr[2]) - t2)) + uint32_t(iabs(int(sr[3]) - t3))
               + uint32_t(iabs(int(sr[4]) - t4)) + uint32_t(iabs(int(sr[5]) - t5))
               + uint32_t(iabs(int(sr[6]) - t6)) + uint32_t(iabs(int(sr[7]) - t7));
            if (s >= limit) return s;
        }
#else
        const int t0 = top[0];
        for (int y = 0; y < 8; ++y) {
            const uint8_t *sr = src_y + (by + y) * 16 + bx;
            s += uint32_t(iabs(int(sr[0]) - int(clip_u8(t0 + ((int(p[15 - y]) - tl) >> 1)))));
            for (int x = 1; x < 8; ++x) s += uint32_t(iabs(int(sr[x]) - int(top[x])));
            if (s >= limit) return s;
        }
#endif
        return s;
    }
    if (mode == mode_horiz) {
        const int l0 = p[15];
        {
            const uint8_t *sr = src_y + by * 16 + bx;
            for (int x = 0; x < 8; ++x)
                s += uint32_t(iabs(int(sr[x]) - int(clip_u8(l0 + ((int(top[x]) - tl) >> 1)))));
            if (s >= limit) return s;
        }
        for (int y = 1; y < 8; ++y) {
            const uint8_t *sr = src_y + (by + y) * 16 + bx;
            const int lv = p[15 - y];
#ifdef HEVCENC_SLICE_I
            s += uint32_t(iabs(int(sr[0]) - lv)) + uint32_t(iabs(int(sr[1]) - lv))
               + uint32_t(iabs(int(sr[2]) - lv)) + uint32_t(iabs(int(sr[3]) - lv))
               + uint32_t(iabs(int(sr[4]) - lv)) + uint32_t(iabs(int(sr[5]) - lv))
               + uint32_t(iabs(int(sr[6]) - lv)) + uint32_t(iabs(int(sr[7]) - lv));
#else
            for (int x = 0; x < 8; ++x) s += uint32_t(iabs(int(sr[x]) - lv));
#endif
            if (s >= limit) return s;
        }
        return s;
    }

    const int angle = hevc_intra_angle[mode];
    uint8_t ref_main[33];
    if (mode >= 18) {
        const uint8_t *rm_base;
        if (angle < 0) {
            for (int k = 0; k <= 8; ++k) ref_main[8 + k] = p[16 + k];
            const int min_k = floor_shift(8 * angle, 5);
            if (min_k < -1) {
                const int inv_a = hevc_inv_angle[mode - 11];
                for (int k = min_k; k <= -1; ++k)
                    ref_main[8 + k] = p[16 - ((k * inv_a + 128) >> 8)];
            }
            rm_base = ref_main + 8;
        } else {
            rm_base = p + 16;
        }
        for (int y = 0; y < 8; ++y) {
            const int pos = (y + 1) * angle;
            const int iidx = floor_shift(pos, 5);
            const int ifact = pos & 31;
            const uint8_t *rm = rm_base + iidx + 1;
            const uint8_t *sr = src_y + (by + y) * 16 + bx;
            if (ifact != 0) {
                int a = rm[0];
                for (int x = 0; x < 8; ++x) {
                    const int b = rm[x + 1];
                    const int pv = ((a << 5) + ifact * (b - a) + 16) >> 5;
                    s += uint32_t(iabs(int(sr[x]) - pv));
                    a = b;
                }
            } else {
#ifdef HEVCENC_SLICE_I
                s += uint32_t(iabs(int(sr[0]) - int(rm[0]))) + uint32_t(iabs(int(sr[1]) - int(rm[1])))
                   + uint32_t(iabs(int(sr[2]) - int(rm[2]))) + uint32_t(iabs(int(sr[3]) - int(rm[3])))
                   + uint32_t(iabs(int(sr[4]) - int(rm[4]))) + uint32_t(iabs(int(sr[5]) - int(rm[5])))
                   + uint32_t(iabs(int(sr[6]) - int(rm[6]))) + uint32_t(iabs(int(sr[7]) - int(rm[7])));
#else
                for (int x = 0; x < 8; ++x) s += uint32_t(iabs(int(sr[x]) - int(rm[x])));
#endif
            }
            if (s >= limit) return s;
        }
        return s;
    }

    for (int k = 0; k <= 8; ++k) ref_main[8 + k] = p[16 - k];
    if (angle < 0) {
        const int min_k = floor_shift(8 * angle, 5);
        if (min_k < -1) {
            const int inv_a = hevc_inv_angle[mode - 11];
            for (int k = min_k; k <= -1; ++k)
                ref_main[8 + k] = p[16 + ((k * inv_a + 128) >> 8)];
        }
    } else {
        for (int k = 9; k <= 16; ++k) ref_main[8 + k] = p[16 - k];
    }
    for (int x = 0; x < 8; ++x) {
        const int pos = (x + 1) * angle;
        const int iidx = floor_shift(pos, 5);
        const int ifact = pos & 31;
        const uint8_t *rm = ref_main + 8 + iidx + 1;
        const uint8_t *sc = src_y + by * 16 + (bx + x);
        if (ifact != 0) {
            int a = rm[0];
            for (int y = 0; y < 8; ++y) {
                const int b = rm[y + 1];
                const int pv = ((a << 5) + ifact * (b - a) + 16) >> 5;
                s += uint32_t(iabs(int(sc[y * 16]) - pv));
                a = b;
            }
        } else {
#ifdef HEVCENC_SLICE_I
            s += uint32_t(iabs(int(sc[0]) - int(rm[0])))   + uint32_t(iabs(int(sc[16]) - int(rm[1])))
               + uint32_t(iabs(int(sc[32]) - int(rm[2])))  + uint32_t(iabs(int(sc[48]) - int(rm[3])))
               + uint32_t(iabs(int(sc[64]) - int(rm[4])))  + uint32_t(iabs(int(sc[80]) - int(rm[5])))
               + uint32_t(iabs(int(sc[96]) - int(rm[6])))  + uint32_t(iabs(int(sc[112]) - int(rm[7])));
#else
            for (int y = 0; y < 8; ++y) s += uint32_t(iabs(int(sc[y * 16]) - int(rm[y])));
#endif
        }
        if (s >= limit) return s;
    }
    return s;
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

static inline int hevc_tap8_f2(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7) {
    return (a3 + a4) * 40 - (a2 + a5) * 11 + ((a1 + a6) << 2) - (a0 + a7);
}
static inline int hevc_tap7_f1(int a0, int a1, int a2, int a3, int a4, int a5, int a6) {
    return -a0 + (a1 << 2) - 10 * a2 + 58 * a3 + 17 * a4 - 5 * a5 + a6;
}
static inline int hevc_tap7_f3(int a0, int a1, int a2, int a3, int a4, int a5, int a6) {
    return a0 - 5 * a1 + 17 * a2 + 58 * a3 - 10 * a4 + (a5 << 2) - a6;
}

template<int Fx>
inline void hevc_luma_h_1d(uint8_t *dst, int dst_stride, const uint8_t *base, int S, int rw, int rh) {
    if constexpr (Fx == 2) {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *r = base + y * S - 3;
            uint8_t *out = dst + y * dst_stride;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5], a6 = r[6];
            for (int x = 0; x < rw; x += 2) {
                const int a7 = r[x + 7];
                out[x + 0] = clip_u8((hevc_tap8_f2(a0, a1, a2, a3, a4, a5, a6, a7) + 32) >> 6);
                a0 = r[x + 8];
                out[x + 1] = clip_u8((hevc_tap8_f2(a1, a2, a3, a4, a5, a6, a7, a0) + 32) >> 6);
                const int n6 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = a6; a5 = a7; a6 = n6;
            }
        }
    } else if constexpr (Fx == 1) {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *r = base + y * S - 3;
            uint8_t *out = dst + y * dst_stride;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5];
            for (int x = 0; x < rw; ++x) {
                const int a6 = r[x + 6];
                out[x] = clip_u8((hevc_tap7_f1(a0, a1, a2, a3, a4, a5, a6) + 32) >> 6);
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    } else {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *r = base + y * S - 2;
            uint8_t *out = dst + y * dst_stride;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5];
            for (int x = 0; x < rw; ++x) {
                const int a6 = r[x + 6];
                out[x] = clip_u8((hevc_tap7_f3(a0, a1, a2, a3, a4, a5, a6) + 32) >> 6);
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    }
}

template<int Fy>
inline void hevc_luma_v_1d(uint8_t *dst, int dst_stride, const uint8_t *base, int S, int rw, int rh) {
    if constexpr (Fy == 2) {
        for (int x = 0; x < rw; ++x) {
            const uint8_t *p = base - 3 * S + x;
            int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S], a5 = p[5 * S], a6 = p[6 * S];
            const uint8_t *np = p + 7 * S;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; y += 2) {
                const int a7 = *np; np += S;
                *out = clip_u8((hevc_tap8_f2(a0, a1, a2, a3, a4, a5, a6, a7) + 32) >> 6); out += dst_stride;
                a0 = *np; np += S;
                *out = clip_u8((hevc_tap8_f2(a1, a2, a3, a4, a5, a6, a7, a0) + 32) >> 6); out += dst_stride;
                const int n6 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = a6; a5 = a7; a6 = n6;
            }
        }
    } else if constexpr (Fy == 1) {
        for (int x = 0; x < rw; ++x) {
            const uint8_t *p = base - 3 * S + x;
            int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S], a5 = p[5 * S];
            const uint8_t *np = p + 6 * S;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; ++y) {
                const int a6 = *np; np += S;
                *out = clip_u8((hevc_tap7_f1(a0, a1, a2, a3, a4, a5, a6) + 32) >> 6); out += dst_stride;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    } else {
        for (int x = 0; x < rw; ++x) {
            const uint8_t *p = base - 2 * S + x;
            int a0 = p[0], a1 = p[S], a2 = p[2 * S], a3 = p[3 * S], a4 = p[4 * S], a5 = p[5 * S];
            const uint8_t *np = p + 6 * S;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; ++y) {
                const int a6 = *np; np += S;
                *out = clip_u8((hevc_tap7_f3(a0, a1, a2, a3, a4, a5, a6) + 32) >> 6); out += dst_stride;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    }
}

template<int Fx>
inline void hevc_luma_h_tmp(int16_t *tmp, const uint8_t *base, int S, int rw, int rh) {
    if constexpr (Fx == 2) {
        for (int y = -3; y < rh + 4; ++y) {
            const uint8_t *r = base + y * S - 3;
            int16_t *trow = tmp + (y + 3) * rw;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5], a6 = r[6];
            for (int x = 0; x < rw; x += 2) {
                const int a7 = r[x + 7];
                trow[x + 0] = int16_t(hevc_tap8_f2(a0, a1, a2, a3, a4, a5, a6, a7));
                a0 = r[x + 8];
                trow[x + 1] = int16_t(hevc_tap8_f2(a1, a2, a3, a4, a5, a6, a7, a0));
                const int n6 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = a6; a5 = a7; a6 = n6;
            }
        }
    } else if constexpr (Fx == 1) {
        for (int y = -3; y < rh + 4; ++y) {
            const uint8_t *r = base + y * S - 3;
            int16_t *trow = tmp + (y + 3) * rw;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5];
            for (int x = 0; x < rw; ++x) {
                const int a6 = r[x + 6];
                trow[x] = int16_t(hevc_tap7_f1(a0, a1, a2, a3, a4, a5, a6));
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    } else {
        for (int y = -3; y < rh + 4; ++y) {
            const uint8_t *r = base + y * S - 2;
            int16_t *trow = tmp + (y + 3) * rw;
            int a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5];
            for (int x = 0; x < rw; ++x) {
                const int a6 = r[x + 6];
                trow[x] = int16_t(hevc_tap7_f3(a0, a1, a2, a3, a4, a5, a6));
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    }
}

template<int Fy>
inline void hevc_luma_v_tmp(uint8_t *dst, int dst_stride, const int16_t *tmp, int rw, int rh) {
    if constexpr (Fy == 2) {
        for (int x = 0; x < rw; ++x) {
            const int16_t *p = tmp + x;
            int a0 = p[0], a1 = p[rw], a2 = p[2 * rw], a3 = p[3 * rw], a4 = p[4 * rw], a5 = p[5 * rw], a6 = p[6 * rw];
            const int16_t *np = p + 7 * rw;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; y += 2) {
                const int a7 = *np; np += rw;
                *out = clip_u8((hevc_tap8_f2(a0, a1, a2, a3, a4, a5, a6, a7) + 2048) >> 12); out += dst_stride;
                a0 = *np; np += rw;
                *out = clip_u8((hevc_tap8_f2(a1, a2, a3, a4, a5, a6, a7, a0) + 2048) >> 12); out += dst_stride;
                const int n6 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = a6; a5 = a7; a6 = n6;
            }
        }
    } else if constexpr (Fy == 1) {
        for (int x = 0; x < rw; ++x) {
            const int16_t *p = tmp + x;
            int a0 = p[0], a1 = p[rw], a2 = p[2 * rw], a3 = p[3 * rw], a4 = p[4 * rw], a5 = p[5 * rw];
            const int16_t *np = p + 6 * rw;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; ++y) {
                const int a6 = *np; np += rw;
                *out = clip_u8((hevc_tap7_f1(a0, a1, a2, a3, a4, a5, a6) + 2048) >> 12); out += dst_stride;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    } else {
        for (int x = 0; x < rw; ++x) {
            const int16_t *p = tmp + rw + x;
            int a0 = p[0], a1 = p[rw], a2 = p[2 * rw], a3 = p[3 * rw], a4 = p[4 * rw], a5 = p[5 * rw];
            const int16_t *np = p + 6 * rw;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; ++y) {
                const int a6 = *np; np += rw;
                *out = clip_u8((hevc_tap7_f3(a0, a1, a2, a3, a4, a5, a6) + 2048) >> 12); out += dst_stride;
                a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6;
            }
        }
    }
}

// ITU-T H.265 8.5.3.3.3.2 Exact 8-tap luma quarter-pel prediction (rect & 16x16, sliding-register).
#ifdef HEVCENC_BRISC_WRITER
__attribute__((noinline, optimize("Os")))
inline void hevc_inter_predict_luma_rect(uint8_t *dst, int dst_stride, const RefView &ref,
                                         int ox, int oy, int rw, int rh, int qmv_x, int qmv_y) {
    static constexpr int8_t lt[4][8] = {
        {0, 0, 0, 64, 0, 0, 0, 0},
        {-1, 4, -10, 58, 17, -5, 1, 0},
        {-1, 4, -11, 40, 40, -11, 4, -1},
        {0, 1, -5, 17, 58, -10, 4, -1},
    };
    const int dx = qmv_x >> 2, dy = qmv_y >> 2;
    const int fx = qmv_x & 3, fy = qmv_y & 3;
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + (oy + dy) * S + (ox + dx);
    if (fx == 0 && fy == 0) {
        for (int y = 0; y < rh; ++y)
            __builtin_memcpy(dst + y * dst_stride, base + y * S, size_t(rw));
    } else if (fy == 0) {
        const int8_t *f = lt[fx];
        for (int y = 0; y < rh; ++y) {
            const uint8_t *r = base + y * S - 3;
            uint8_t *out = dst + y * dst_stride;
            for (int x = 0; x < rw; ++x) {
                int v = 0;
                for (int k = 0; k < 8; ++k) v += int(f[k]) * int(r[x + k]);
                out[x] = clip_u8((v + 32) >> 6);
            }
        }
    } else if (fx == 0) {
        const int8_t *f = lt[fy];
        for (int y = 0; y < rh; ++y) {
            const uint8_t *r = base + (y - 3) * S;
            uint8_t *out = dst + y * dst_stride;
            for (int x = 0; x < rw; ++x) {
                int v = 0;
                for (int k = 0; k < 8; ++k) v += int(f[k]) * int(r[k * S + x]);
                out[x] = clip_u8((v + 32) >> 6);
            }
        }
    } else {
        int16_t tmp[23 * 16];
        const int8_t *fh = lt[fx], *fv = lt[fy];
        for (int y = -3; y < rh + 4; ++y) {
            const uint8_t *r = base + y * S - 3;
            int16_t *trow = tmp + (y + 3) * rw;
            for (int x = 0; x < rw; ++x) {
                int v = 0;
                for (int k = 0; k < 8; ++k) v += int(fh[k]) * int(r[x + k]);
                trow[x] = int16_t(v);
            }
        }
        for (int y = 0; y < rh; ++y) {
            const int16_t *t = tmp + y * rw;
            uint8_t *out = dst + y * dst_stride;
            for (int x = 0; x < rw; ++x) {
                int v = 0;
                for (int k = 0; k < 8; ++k) v += int(fv[k]) * int(t[k * rw + x]);
                out[x] = clip_u8((v + 2048) >> 12);
            }
        }
    }
}
#else
__attribute__((noinline, optimize("O2")))
inline void hevc_inter_predict_luma_rect(uint8_t *dst, int dst_stride, const RefView &ref,
                                         int ox, int oy, int rw, int rh, int qmv_x, int qmv_y) {
    const int dx = qmv_x >> 2, dy = qmv_y >> 2;
    const int fx = qmv_x & 3, fy = qmv_y & 3;
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + (oy + dy) * S + (ox + dx);
    if (fx == 0 && fy == 0) {
        for (int y = 0; y < rh; ++y)
            __builtin_memcpy(dst + y * dst_stride, base + y * S, size_t(rw));
    } else if (fx != 0 && fy == 0) {
        if (fx == 2) hevc_luma_h_1d<2>(dst, dst_stride, base, S, rw, rh);
        else if (fx == 1) hevc_luma_h_1d<1>(dst, dst_stride, base, S, rw, rh);
        else hevc_luma_h_1d<3>(dst, dst_stride, base, S, rw, rh);
    } else if (fx == 0 && fy != 0) {
        if (fy == 2) hevc_luma_v_1d<2>(dst, dst_stride, base, S, rw, rh);
        else if (fy == 1) hevc_luma_v_1d<1>(dst, dst_stride, base, S, rw, rh);
        else hevc_luma_v_1d<3>(dst, dst_stride, base, S, rw, rh);
    } else {
        int16_t tmp[23 * 16];
        if (fx == 2) hevc_luma_h_tmp<2>(tmp, base, S, rw, rh);
        else if (fx == 1) hevc_luma_h_tmp<1>(tmp, base, S, rw, rh);
        else hevc_luma_h_tmp<3>(tmp, base, S, rw, rh);
        if (fy == 2) hevc_luma_v_tmp<2>(dst, dst_stride, tmp, rw, rh);
        else if (fy == 1) hevc_luma_v_tmp<1>(dst, dst_stride, tmp, rw, rh);
        else hevc_luma_v_tmp<3>(dst, dst_stride, tmp, rw, rh);
    }
}
#endif

inline void hevc_inter_predict_luma_qpel(uint8_t *dst_y, const RefView &ref,
                                         int qmv_x, int qmv_y) {
    hevc_inter_predict_luma_rect(dst_y, 16, ref, 0, 0, 16, 16, qmv_x, qmv_y);
}

// ITU-T H.265 8.5.3.3.3.3 Exact 4-tap chroma eighth-pel prediction (1-load/px sliding-register).
__attribute__((noinline, HEVC_SLICE_OPT))
inline void hevc_inter_predict_chroma_rect(uint8_t *dst, int dst_stride, const uint8_t *src, int stride,
                                           int ox, int oy, int rw, int rh, int qmv_x, int qmv_y) {
    const int cdx = qmv_x >> 3, cdy = qmv_y >> 3;
    const int fx = qmv_x & 7, fy = qmv_y & 7;
    const uint8_t *base = src + (oy + cdy) * stride + (ox + cdx);
    if (fx == 0 && fy == 0) {
        for (int y = 0; y < rh; ++y)
            __builtin_memcpy(dst + y * dst_stride, base + y * stride, size_t(rw));
    } else if (fx != 0 && fy == 0) {
        const int8_t *f = chroma_epel_flt[fx - 1];
        const int c0 = f[0], c1 = f[1], c2 = f[2], c3 = f[3];
        for (int y = 0; y < rh; ++y) {
            const uint8_t *r = base + y * stride - 1;
            uint8_t *out = dst + y * dst_stride;
            int a0 = r[0], a1 = r[1], a2 = r[2];
            for (int x = 0; x < rw; ++x) {
                const int a3 = r[x + 3];
                out[x] = clip_u8((c0 * a0 + c1 * a1 + c2 * a2 + c3 * a3 + 32) >> 6);
                a0 = a1; a1 = a2; a2 = a3;
            }
        }
    } else if (fx == 0 && fy != 0) {
        const int8_t *f = chroma_epel_flt[fy - 1];
        const int c0 = f[0], c1 = f[1], c2 = f[2], c3 = f[3];
        for (int x = 0; x < rw; ++x) {
            const uint8_t *p = base - stride + x;
            int a0 = p[0], a1 = p[stride], a2 = p[2 * stride];
            const uint8_t *np = p + 3 * stride;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; ++y) {
                const int a3 = *np; np += stride;
                *out = clip_u8((c0 * a0 + c1 * a1 + c2 * a2 + c3 * a3 + 32) >> 6);
                out += dst_stride;
                a0 = a1; a1 = a2; a2 = a3;
            }
        }
    } else {
        const int8_t *fh = chroma_epel_flt[fx - 1];
        const int8_t *fv = chroma_epel_flt[fy - 1];
        const int h0 = fh[0], h1 = fh[1], h2 = fh[2], h3 = fh[3];
        const int v0 = fv[0], v1 = fv[1], v2 = fv[2], v3 = fv[3];
        int16_t tmp[11 * 8];
        for (int y = -1; y <= rh + 1; ++y) {
            const uint8_t *r = base + y * stride - 1;
            int16_t *trow = tmp + (y + 1) * rw;
            int a0 = r[0], a1 = r[1], a2 = r[2];
            for (int x = 0; x < rw; ++x) {
                const int a3 = r[x + 3];
                trow[x] = int16_t(h0 * a0 + h1 * a1 + h2 * a2 + h3 * a3);
                a0 = a1; a1 = a2; a2 = a3;
            }
        }
        for (int x = 0; x < rw; ++x) {
            const int16_t *p = tmp + x;
            int a0 = p[0], a1 = p[rw], a2 = p[2 * rw];
            const int16_t *np = p + 3 * rw;
            uint8_t *out = dst + x;
            for (int y = 0; y < rh; ++y) {
                const int a3 = *np; np += rw;
                *out = clip_u8((v0 * a0 + v1 * a1 + v2 * a2 + v3 * a3 + 2048) >> 12);
                out += dst_stride;
                a0 = a1; a1 = a2; a2 = a3;
            }
        }
    }
}

inline void hevc_inter_predict_chroma_epel(uint8_t *dst, const uint8_t *src, int stride,
                                           int qmv_x, int qmv_y) {
    hevc_inter_predict_chroma_rect(dst, 8, src, stride, 0, 0, 8, 8, qmv_x, qmv_y);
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

__attribute__((noinline, optimize("O2")))
inline uint32_t approx_coeff_bits(const int16_t *lv, unsigned count) {
    uint32_t bits = 0;
    unsigned nz = 0;
    auto acc = [&](int v) {
        if (!v) return;
        ++nz;
        const unsigned a = unsigned(iabs(v));
        if (a == 1) { bits += 3; }
        else if (a == 2) { bits += 5; }
        else { bits += 5u + 2u * (32u - unsigned(__builtin_clz(a - 2u))); }
    };
    for (unsigned i = 0; i < count; i += 4) {
        const int v0 = lv[i], v1 = lv[i + 1], v2 = lv[i + 2], v3 = lv[i + 3];
        if (!(v0 | v1 | v2 | v3)) continue;
        acc(v0); acc(v1); acc(v2); acc(v3);
    }
    return nz ? (bits + 5u) : 1u;
}

inline uint32_t approx_mvd_bits(int dx, int dy) {
    auto comp = [](int v) -> uint32_t {
        const unsigned a = unsigned(iabs(v));
        return a ? (65u - 2u * unsigned(__builtin_clz(a))) : 1u;
    };
    return comp(dx) + comp(dy);
}




struct PuChoice {
    Mv mv;
    bool is_merge;
    uint8_t merge_idx;
    uint8_t mvp_flag;
    int16_t mvd_x, mvd_y;
    uint32_t cost;
};

#ifdef HEVCENC_BRISC_WRITER
static uint32_t sad_rect_bilinear_qpel(const uint8_t *src_y, const RefView &ref,
                                       int ox, int oy, int rw, int rh,
                                       int qmv_x, int qmv_y, uint32_t limit);
#else
__attribute__((noinline, HEVC_SLICE_OPT))
static uint32_t sad_rect_bilinear_qpel_compact(const uint8_t *src_y, const RefView &ref,
                                               int ox, int oy, int rw, int rh,
                                               int qmv_x, int qmv_y, uint32_t limit) {
    const int dx = qmv_x >> 2, dy = qmv_y >> 2, fx = qmv_x & 3, fy = qmv_y & 3;
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + (oy + dy) * S + (ox + dx);
    uint32_t s = 0;
    if (fy == 0) {
        if (fx == 0) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox;
                const uint8_t *rr = base + y * S;
                for (int x = 0; x < rw; x += 4) {
                    s += uint32_t(iabs(int(sr[x + 0]) - int(rr[x + 0])))
                       + uint32_t(iabs(int(sr[x + 1]) - int(rr[x + 1])))
                       + uint32_t(iabs(int(sr[x + 2]) - int(rr[x + 2])))
                       + uint32_t(iabs(int(sr[x + 3]) - int(rr[x + 3])));
                }
                if (s >= limit) return s;
            }
            return s;
        }
        if (fx == 2) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox, *r0 = base + y * S;
                int v0 = r0[0];
                for (int x = 0; x < rw; x += 2) {
                    const int v1 = r0[x + 1], v2 = r0[x + 2];
                    s += uint32_t(iabs(int(sr[x + 0]) - ((v0 + v1 + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 1]) - ((v1 + v2 + 1) >> 1)));
                    v0 = v2;
                }
                if (s >= limit) return s;
            }
            return s;
        }
        const bool fx3 = (fx == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox, *r0 = base + y * S;
            int v0 = r0[0];
            for (int x = 0; x < rw; x += 2) {
                const int v1 = r0[x + 1], v2 = r0[x + 2];
                const int p0 = ((fx3 ? v1 : v0) << 1) + v0 + v1 + 2;
                const int p1 = ((fx3 ? v2 : v1) << 1) + v1 + v2 + 2;
                s += uint32_t(iabs(int(sr[x + 0]) - (p0 >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - (p1 >> 2)));
                v0 = v2;
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox;
                const uint8_t *r0 = base + y * S, *r1 = r0 + S;
                for (int x = 0; x < rw; x += 4) {
                    s += uint32_t(iabs(int(sr[x + 0]) - ((int(r0[x + 0]) + int(r1[x + 0]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 1]) - ((int(r0[x + 1]) + int(r1[x + 1]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 2]) - ((int(r0[x + 2]) + int(r1[x + 2]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 3]) - ((int(r0[x + 3]) + int(r1[x + 3]) + 1) >> 1)));
                }
                if (s >= limit) return s;
            }
            return s;
        }
        const bool sw = (fy == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *ra = base + (y + (sw ? 1 : 0)) * S;
            const uint8_t *rb = base + (y + (sw ? 0 : 1)) * S;
            for (int x = 0; x < rw; x += 2) {
                const int a0 = ra[x + 0], a1 = ra[x + 1];
                s += uint32_t(iabs(int(sr[x + 0]) - (((a0 << 1) + a0 + int(rb[x + 0]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - (((a1 << 1) + a1 + int(rb[x + 1]) + 2) >> 2)));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    const int wx0 = 4 - fx, wx1 = fx, wy0 = 4 - fy, wy1 = fy;
    for (int y = 0; y < rh; ++y) {
        const uint8_t *sr = src_y + (oy + y) * 16 + ox;
        const uint8_t *r0 = base + y * S, *r1 = r0 + S;
        int t0 = wy0 * int(r0[0]) + wy1 * int(r1[0]);
        for (int x = 0; x < rw; x += 2) {
            const int t1 = wy0 * int(r0[x + 1]) + wy1 * int(r1[x + 1]);
            const int t2 = wy0 * int(r0[x + 2]) + wy1 * int(r1[x + 2]);
            s += uint32_t(iabs(int(sr[x + 0]) - ((wx0 * t0 + wx1 * t1 + 8) >> 4)))
               + uint32_t(iabs(int(sr[x + 1]) - ((wx0 * t1 + wx1 * t2 + 8) >> 4)));
            t0 = t2;
        }
        if (s >= limit) return s;
    }
    return s;
}
#endif

__attribute__((noinline, optimize("Os"))) inline PuChoice search_pu_best(const uint8_t *src_y, const RefView &ref,
                               int ox, int oy, int rw, int rh,
                               const Mv merge_l[5], const Mv amvp_l[2],
                               Mv seed_mv, int qp, const Mv *hint_pu = nullptr) {
    const uint32_t slam = sad_lambda[clamp_int(qp, 0, 51)];
    uint8_t tmp[128];
    auto eval_satd_pu = [&](int qx, int qy) -> uint32_t {
        if (((qx | qy) & 3) == 0) {
            return block_satd(src_y, 16, ox, oy,
                              ref.y + (oy + (qy >> 2)) * ref.y_stride + (ox + (qx >> 2)),
                              ref.y_stride, rw, rh);
        }
        hevc_inter_predict_luma_rect(tmp, rw, ref, ox, oy, rw, rh, qx, qy);
        return block_satd(src_y, 16, ox, oy, tmp, rw, rw, rh);
    };
    auto bilin_sad = [&](int xq, int yq, uint32_t limit) -> uint32_t {
#ifdef HEVCENC_BRISC_WRITER
        return sad_rect_bilinear_qpel(src_y, ref, ox, oy, rw, rh, xq, yq, limit);
#else
        return sad_rect_bilinear_qpel_compact(src_y, ref, ox, oy, rw, rh, xq, yq, limit);
#endif
    };
    // Screen merge candidates by fast bilinear SAD, then run one exact 8-tap SATD on the winner.
    unsigned best_mi = 0;
    uint32_t best_msad = 0xffffffffu;
    for (unsigned mi = 0; mi < 5; ++mi) {
        bool dup = false;
        for (unsigned p = 0; p < mi; ++p)
            if (same_mv(merge_l[p], merge_l[mi])) { dup = true; break; }
        if (dup) continue;
        const uint32_t pen = slam * (2u + mi);
        if (pen >= best_msad) continue;
        const uint32_t c = pen + bilin_sad(merge_l[mi].x, merge_l[mi].y, best_msad - pen);
        if (c < best_msad) { best_msad = c; best_mi = mi; }
    }
    PuChoice best{};
    best.mv = merge_l[best_mi];
    best.is_merge = true;
    best.merge_idx = uint8_t(best_mi);
    best.mvp_flag = 0;
    best.mvd_x = 0;
    best.mvd_y = 0;
    best.cost = eval_satd_pu(best.mv.x, best.mv.y) + slam * (2u + best_mi);

    auto mvd_c = [&](int qx, int qy, uint8_t &mf) -> uint32_t {
        const uint32_t b0 = approx_mvd_bits(qx - amvp_l[0].x, qy - amvp_l[0].y);
        const uint32_t b1 = approx_mvd_bits(qx - amvp_l[1].x, qy - amvp_l[1].y);
        mf = (b1 < b0) ? 1u : 0u;
        return 3u + (mf ? b1 : b0);
    };
    uint8_t mf_tmp = 0;
    int qx = seed_mv.x, qy = seed_mv.y;
    if (hint_pu) {
        // BRISC already ran integer diamond + subpel search for this PU: screen hint + seeds only!
        uint32_t bi_cost = 0xffffffffu;
        auto try_q = [&](int xq, int yq) {
            if (xq < -64 || xq > 64 || yq < -64 || yq > 64) return;
            const uint32_t pen = slam * mvd_c(xq, yq, mf_tmp);
            if (pen >= bi_cost) return;
            const uint32_t c = pen + bilin_sad(xq, yq, bi_cost - pen);
            if (c < bi_cost) { bi_cost = c; qx = xq; qy = yq; }
        };
        try_q(hint_pu->x, hint_pu->y);
        if (seed_mv.x != hint_pu->x || seed_mv.y != hint_pu->y) try_q(seed_mv.x, seed_mv.y);
        if (amvp_l[0].x != qx || amvp_l[0].y != qy) try_q(amvp_l[0].x, amvp_l[0].y);
        if (amvp_l[1].x != qx || amvp_l[1].y != qy) try_q(amvp_l[1].x, amvp_l[1].y);
        if (qx != 0 || qy != 0) try_q(0, 0);
    } else {
        // Integer diamond + 4-dir bilinear half/quarter-pel screening, one exact 8-tap SATD at end.
        int bix = clamp_int(seed_mv.x >> 2, -16, 16), biy = clamp_int(seed_mv.y >> 2, -16, 16);
        uint32_t bi_cost = bilin_sad(bix * 4, biy * 4, ~0u) + slam * mvd_c(bix * 4, biy * 4, mf_tmp);
        auto try_seed = [&](int sx, int sy) {
            sx = clamp_int(sx, -16, 16); sy = clamp_int(sy, -16, 16);
            if (sx == bix && sy == biy) return;
            const uint32_t pen = slam * mvd_c(sx * 4, sy * 4, mf_tmp);
            if (pen >= bi_cost) return;
            const uint32_t c = pen + bilin_sad(sx * 4, sy * 4, bi_cost - pen);
            if (c < bi_cost) { bi_cost = c; bix = sx; biy = sy; }
        };
        try_seed(0, 0);
        try_seed(amvp_l[0].x >> 2, amvp_l[0].y >> 2);
        try_seed(amvp_l[1].x >> 2, amvp_l[1].y >> 2);
        static constexpr int dx4[4] = {-1, 1, 0, 0}, dy4[4] = {0, 0, -1, 1}, opp4[4] = {1, 0, 3, 2};
        int skip_d = -1;
        for (int it = 0; it < 6; ++it) {
            int nx = bix, ny = biy, wd = -1;
            for (int d = 0; d < 4; ++d) {
                if (d == skip_d) continue;
                const int cx = bix + dx4[d], cy = biy + dy4[d];
                if (cx < -16 || cx > 16 || cy < -16 || cy > 16) continue;
                const uint32_t pen = slam * mvd_c(cx * 4, cy * 4, mf_tmp);
                if (pen >= bi_cost) continue;
                const uint32_t c = pen + bilin_sad(cx * 4, cy * 4, bi_cost - pen);
                if (c < bi_cost) { bi_cost = c; nx = cx; ny = cy; wd = d; }
            }
            if (wd < 0) break;
            bix = nx; biy = ny; skip_d = opp4[wd];
        }
        qx = bix * 4; qy = biy * 4;
        if (seed_mv.x != qx || seed_mv.y != qy) {
            const uint32_t pen = slam * mvd_c(seed_mv.x, seed_mv.y, mf_tmp);
            if (pen < bi_cost) {
                const uint32_t c = pen + bilin_sad(seed_mv.x, seed_mv.y, bi_cost - pen);
                if (c < bi_cost) { bi_cost = c; qx = seed_mv.x; qy = seed_mv.y; }
            }
        }
        for (int step = 2; step >= 1; --step) {
            const int cx = qx, cy = qy;
            for (int d = 0; d < 4; ++d) {
                const int nx = cx + dx4[d] * step, ny = cy + dy4[d] * step;
                if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
                const uint32_t pen = slam * mvd_c(nx, ny, mf_tmp);
                if (pen >= bi_cost) continue;
                const uint32_t c = pen + bilin_sad(nx, ny, bi_cost - pen);
                if (c < bi_cost) { bi_cost = c; qx = nx; qy = ny; }
            }
        }
    }
    if (!same_mv(Mv{int16_t(qx), int16_t(qy)}, best.mv)) {
        uint8_t best_mf = 0;
        const uint32_t amvp_bits = mvd_c(qx, qy, best_mf);
        const uint32_t amvp_cost = eval_satd_pu(qx, qy) + slam * amvp_bits;
        if (amvp_cost < best.cost) {
            best.cost = amvp_cost; best.mv = Mv{int16_t(qx), int16_t(qy)};
            best.is_merge = false; best.merge_idx = 0; best.mvp_flag = best_mf;
            best.mvd_x = int16_t(qx - amvp_l[best_mf].x);
            best.mvd_y = int16_t(qy - amvp_l[best_mf].y);
        }
    }
    return best;
}

// Ultra-fast zero-multiply sliding-register bilinear qpel SAD for arbitrary (rw%4==0)xrh blocks.
#ifdef HEVCENC_BRISC_WRITER
__attribute__((noinline, optimize("O2")))
static uint32_t sad_rect_bilinear_qpel(const uint8_t *src_y, const RefView &ref,
                                       int ox, int oy, int rw, int rh,
                                       int qmv_x, int qmv_y, uint32_t limit) {
    const int dx = qmv_x >> 2, dy = qmv_y >> 2, fx = qmv_x & 3, fy = qmv_y & 3;
    const int S = ref.y_stride;
    const uint8_t *base = ref.y + (oy + dy) * S + (ox + dx);
    uint32_t s = 0;
    if (fy == 0) {
        if (fx == 0) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox;
                const uint8_t *rr = base + y * S;
                for (int x = 0; x < rw; x += 4) {
                    s += uint32_t(iabs(int(sr[x + 0]) - int(rr[x + 0])))
                       + uint32_t(iabs(int(sr[x + 1]) - int(rr[x + 1])))
                       + uint32_t(iabs(int(sr[x + 2]) - int(rr[x + 2])))
                       + uint32_t(iabs(int(sr[x + 3]) - int(rr[x + 3])));
                }
                if (s >= limit) return s;
            }
            return s;
        }
        if (fx == 2) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox;
                const uint8_t *r0 = base + y * S;
                int v0 = r0[0];
                for (int x = 0; x < rw; x += 4) {
                    const int v1 = r0[x + 1], v2 = r0[x + 2], v3 = r0[x + 3], v4 = r0[x + 4];
                    s += uint32_t(iabs(int(sr[x + 0]) - ((v0 + v1 + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 1]) - ((v1 + v2 + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 2]) - ((v2 + v3 + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 3]) - ((v3 + v4 + 1) >> 1)));
                    v0 = v4;
                }
                if (s >= limit) return s;
            }
            return s;
        }
        const bool fx3 = (fx == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *r0 = base + y * S;
            int v0 = r0[0];
            for (int x = 0; x < rw; x += 2) {
                const int v1 = r0[x + 1], v2 = r0[x + 2];
                const int p0 = ((fx3 ? v1 : v0) << 1) + v0 + v1 + 2;
                const int p1 = ((fx3 ? v2 : v1) << 1) + v1 + v2 + 2;
                s += uint32_t(iabs(int(sr[x + 0]) - (p0 >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - (p1 >> 2)));
                v0 = v2;
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 0) {
        if (fy == 2) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox;
                const uint8_t *r0 = base + y * S, *r1 = r0 + S;
                for (int x = 0; x < rw; x += 4) {
                    s += uint32_t(iabs(int(sr[x + 0]) - ((int(r0[x + 0]) + int(r1[x + 0]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 1]) - ((int(r0[x + 1]) + int(r1[x + 1]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 2]) - ((int(r0[x + 2]) + int(r1[x + 2]) + 1) >> 1)))
                       + uint32_t(iabs(int(sr[x + 3]) - ((int(r0[x + 3]) + int(r1[x + 3]) + 1) >> 1)));
                }
                if (s >= limit) return s;
            }
            return s;
        }
        const bool swap_y = (fy == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *ra = base + (y + (swap_y ? 1 : 0)) * S;
            const uint8_t *rb = base + (y + (swap_y ? 0 : 1)) * S;
            for (int x = 0; x < rw; x += 4) {
                const int a0 = ra[x + 0], a1 = ra[x + 1], a2 = ra[x + 2], a3 = ra[x + 3];
                s += uint32_t(iabs(int(sr[x + 0]) - (((a0 << 1) + a0 + int(rb[x + 0]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - (((a1 << 1) + a1 + int(rb[x + 1]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 2]) - (((a2 << 1) + a2 + int(rb[x + 2]) + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 3]) - (((a3 << 1) + a3 + int(rb[x + 3]) + 2) >> 2)));
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 2 && fy == 2) {
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *r0 = base + y * S, *r1 = r0 + S;
            int c0 = int(r0[0]) + int(r1[0]);
            for (int x = 0; x < rw; x += 4) {
                const int c1 = int(r0[x + 1]) + int(r1[x + 1]);
                const int c2 = int(r0[x + 2]) + int(r1[x + 2]);
                const int c3 = int(r0[x + 3]) + int(r1[x + 3]);
                const int c4 = int(r0[x + 4]) + int(r1[x + 4]);
                s += uint32_t(iabs(int(sr[x + 0]) - ((c0 + c1 + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 1]) - ((c1 + c2 + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 2]) - ((c2 + c3 + 2) >> 2)))
                   + uint32_t(iabs(int(sr[x + 3]) - ((c3 + c4 + 2) >> 2)));
                c0 = c4;
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fx == 2) {
        const bool swap_y = (fy == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *ra = base + (y + (swap_y ? 1 : 0)) * S;
            const uint8_t *rb = base + (y + (swap_y ? 0 : 1)) * S;
            int t0 = (int(ra[0]) << 1) + int(ra[0]) + int(rb[0]);
            for (int x = 0; x < rw; x += 4) {
                const int a1 = ra[x + 1], a2 = ra[x + 2], a3 = ra[x + 3], a4 = ra[x + 4];
                const int t1 = (a1 << 1) + a1 + int(rb[x + 1]);
                const int t2 = (a2 << 1) + a2 + int(rb[x + 2]);
                const int t3 = (a3 << 1) + a3 + int(rb[x + 3]);
                const int t4 = (a4 << 1) + a4 + int(rb[x + 4]);
                s += uint32_t(iabs(int(sr[x + 0]) - ((t0 + t1 + 4) >> 3)))
                   + uint32_t(iabs(int(sr[x + 1]) - ((t1 + t2 + 4) >> 3)))
                   + uint32_t(iabs(int(sr[x + 2]) - ((t2 + t3 + 4) >> 3)))
                   + uint32_t(iabs(int(sr[x + 3]) - ((t3 + t4 + 4) >> 3)));
                t0 = t4;
            }
            if (s >= limit) return s;
        }
        return s;
    }
    if (fy == 2) {
        const bool fx3 = (fx == 3);
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *r0 = base + y * S, *r1 = r0 + S;
            int c0 = int(r0[0]) + int(r1[0]);
            for (int x = 0; x < rw; x += 2) {
                const int c1 = int(r0[x + 1]) + int(r1[x + 1]);
                const int c2 = int(r0[x + 2]) + int(r1[x + 2]);
                const int p0 = ((fx3 ? c1 : c0) << 1) + c0 + c1 + 4;
                const int p1 = ((fx3 ? c2 : c1) << 1) + c1 + c2 + 4;
                s += uint32_t(iabs(int(sr[x + 0]) - (p0 >> 3)))
                   + uint32_t(iabs(int(sr[x + 1]) - (p1 >> 3)));
                c0 = c2;
            }
            if (s >= limit) return s;
        }
        return s;
    }
    // fx in {1, 3}, fy in {1, 3}: 3*(3*ra + rb) + (3*ra' + rb') -> 2 loads/px, zero muls!
    const bool swap_y = (fy == 3);
    const bool fx3 = (fx == 3);
    for (int y = 0; y < rh; ++y) {
        const uint8_t *sr = src_y + (oy + y) * 16 + ox;
        const uint8_t *ra = base + (y + (swap_y ? 1 : 0)) * S;
        const uint8_t *rb = base + (y + (swap_y ? 0 : 1)) * S;
        int t0 = (int(ra[0]) << 1) + int(ra[0]) + int(rb[0]);
        for (int x = 0; x < rw; x += 2) {
            const int a1 = ra[x + 1], a2 = ra[x + 2];
            const int t1 = (a1 << 1) + a1 + int(rb[x + 1]);
            const int t2 = (a2 << 1) + a2 + int(rb[x + 2]);
            const int p0 = ((fx3 ? t1 : t0) << 1) + t0 + t1 + 8;
            const int p1 = ((fx3 ? t2 : t1) << 1) + t1 + t2 + 8;
            s += uint32_t(iabs(int(sr[x + 0]) - (p0 >> 4)))
               + uint32_t(iabs(int(sr[x + 1]) - (p1 >> 4)));
            t0 = t2;
        }
        if (s >= limit) return s;
    }
    return s;
}
#endif

// BRISC lookahead sub-PU search for PART_2NxN / PART_Nx2N (integer diamond + 4-dir bilinear qpel).
__attribute__((noinline, optimize("Os")))
inline Mv search_pu_lookahead(const uint8_t *src_y, const RefView &ref,
                               int ox, int oy, int rw, int rh,
                               int seed_x, int seed_y, int prev_x, int prev_y, int qp) {
    const uint32_t slam = sad_lambda[clamp_int(qp, 0, 51)];
    auto bilin_sad = [&](int xq, int yq, uint32_t limit) -> uint32_t {
#ifdef HEVCENC_BRISC_WRITER
        return sad_rect_bilinear_qpel(src_y, ref, ox, oy, rw, rh, xq, yq, limit);
#else
        const int S = ref.y_stride;
        const int ix = xq >> 2, iy = yq >> 2, fx = xq & 3, fy = yq & 3;
        const uint8_t *base = ref.y + (oy + iy) * S + (ox + ix);
        uint32_t s = 0;
        if (fx == 0 && fy == 0) {
            for (int y = 0; y < rh; ++y) {
                const uint8_t *sr = src_y + (oy + y) * 16 + ox;
                const uint8_t *rr = base + y * S;
                for (int x = 0; x < rw; ++x) s += uint32_t(iabs(int(sr[x]) - int(rr[x])));
                if (s >= limit) break;
            }
            return s;
        }
        const int w00 = (4 - fx) * (4 - fy), w01 = fx * (4 - fy), w10 = (4 - fx) * fy, w11 = fx * fy;
        for (int y = 0; y < rh; ++y) {
            const uint8_t *sr = src_y + (oy + y) * 16 + ox;
            const uint8_t *r0 = base + y * S, *r1 = r0 + S;
            for (int x = 0; x < rw; ++x) {
                const int p = (w00 * int(r0[x]) + w01 * int(r0[x + 1]) + w10 * int(r1[x]) + w11 * int(r1[x + 1]) + 8) >> 4;
                s += uint32_t(iabs(int(sr[x]) - p));
            }
            if (s >= limit) break;
        }
        return s;
#endif
    };
    auto mvd_pen = [&](int xq, int yq) -> uint32_t {
        return slam * approx_mvd_bits(xq - seed_x, yq - seed_y);
    };
    int bix = clamp_int(seed_x >> 2, -16, 16), biy = clamp_int(seed_y >> 2, -16, 16);
    uint32_t bi_cost = bilin_sad(bix * 4, biy * 4, ~0u) + mvd_pen(bix * 4, biy * 4);
    auto try_seed = [&](int sx, int sy) {
        sx = clamp_int(sx, -16, 16); sy = clamp_int(sy, -16, 16);
        if (sx == bix && sy == biy) return;
        const uint32_t pen = mvd_pen(sx * 4, sy * 4);
        if (pen >= bi_cost) return;
        const uint32_t c = pen + bilin_sad(sx * 4, sy * 4, bi_cost - pen);
        if (c < bi_cost) { bi_cost = c; bix = sx; biy = sy; }
    };
    try_seed(0, 0);
    try_seed(prev_x >> 2, prev_y >> 2);
    static constexpr int dx4[4] = {-1, 1, 0, 0}, dy4[4] = {0, 0, -1, 1}, opp4[4] = {1, 0, 3, 2};
    int skip_d = -1;
    for (int it = 0; it < 5; ++it) {
        int nx = bix, ny = biy, wd = -1;
        for (int d = 0; d < 4; ++d) {
            if (d == skip_d) continue;
            const int cx = bix + dx4[d], cy = biy + dy4[d];
            if (cx < -16 || cx > 16 || cy < -16 || cy > 16) continue;
            const uint32_t pen = mvd_pen(cx * 4, cy * 4);
            if (pen >= bi_cost) continue;
            const uint32_t c = pen + bilin_sad(cx * 4, cy * 4, bi_cost - pen);
            if (c < bi_cost) { bi_cost = c; nx = cx; ny = cy; wd = d; }
        }
        if (wd < 0) break;
        bix = nx; biy = ny; skip_d = opp4[wd];
    }
    int qx = bix * 4, qy = biy * 4;
    if (seed_x != qx || seed_y != qy) {
        const uint32_t pen = mvd_pen(seed_x, seed_y);
        if (pen < bi_cost) {
            const uint32_t c = pen + bilin_sad(seed_x, seed_y, bi_cost - pen);
            if (c < bi_cost) { bi_cost = c; qx = seed_x; qy = seed_y; }
        }
    }
    for (int step = 2; step >= 1; --step) {
        const int cx = qx, cy = qy;
        for (int d = 0; d < 4; ++d) {
            const int nx = cx + dx4[d] * step, ny = cy + dy4[d] * step;
            if (nx < -64 || nx > 64 || ny < -64 || ny > 64) continue;
            const uint32_t pen = mvd_pen(nx, ny);
            if (pen >= bi_cost) continue;
            const uint32_t c = pen + bilin_sad(nx, ny, bi_cost - pen);
            if (c < bi_cost) { bi_cost = c; qx = nx; qy = ny; }
        }
    }
    return Mv{int16_t(qx), int16_t(qy)};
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

__attribute__((noinline, optimize("O2")))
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

#ifdef HEVCENC_BRISC_WRITER
inline uint32_t sad_16x16_bilinear_qpel(const uint8_t *src_y, const RefView &ref,
                                        int qmv_x, int qmv_y, uint32_t limit) {
    return sad_rect_bilinear_qpel(src_y, ref, 0, 0, 16, 16, qmv_x, qmv_y, limit);
}
#else
inline uint32_t sad_16x16_bilinear_qpel(const uint8_t *src_y, const RefView &ref,
                                        int qmv_x, int qmv_y, uint32_t limit) {
    return sad_rect_bilinear_qpel_compact(src_y, ref, 0, 0, 16, 16, qmv_x, qmv_y, limit);
}
#endif

struct MeHint {
    int16_t qx, qy;
    int16_t seed_x, seed_y;
    int16_t ph0x, ph0y, ph1x, ph1y;
    int16_t pv0x, pv0y, pv1x, pv1y;
    uint32_t sad;
    uint32_t has_part;
    volatile uint32_t token;
};

// BRISC lookahead ME: integer diamond + bilinear qpel + exact 8-tap SATD verify on src_y/ref,
// invoking poll() between stages to drain record_cb and exit early if stale.
template<class PollFn>
__attribute__((noinline, optimize("O2"))) inline bool search_qpel_mv_lookahead(const uint8_t *src_y, const RefView &ref,
                                     int seed_x, int seed_y, int qp,
                                     int &out_qx, int &out_qy, uint32_t &out_sad,
                                     PollFn &&poll) {
    const uint32_t lam = sad_lambda[clamp_int(qp, 0, 51)];
    auto mvd_cost = [&](int qx, int qy) -> uint32_t {
        return approx_mvd_bits(qx - seed_x, qy - seed_y);
    };

    int bx = 0, by = 0;
    uint32_t best = sad_16x16_ref_bounded(src_y, ref, 0, 0, ~0u) + lam * mvd_cost(0, 0);
    auto eval_int = [&](int dx, int dy) -> uint32_t {
        const uint32_t pen = lam * mvd_cost(dx * 4, dy * 4);
        if (pen >= best) return best;
        return pen + sad_16x16_ref_bounded(src_y, ref, dx, dy, best - pen);
    };
    {
        const int px = clamp_int(seed_x >> 2, -16, 16);
        const int py = clamp_int(seed_y >> 2, -16, 16);
        if (px != 0 || py != 0) {
            const uint32_t c = eval_int(px, py);
            if (c < best) { best = c; bx = px; by = py; }
        }
    }

    static constexpr int steps[3] = {4, 2, 1};
    static constexpr int ox4[4] = {-1, 1, 0, 0};
    static constexpr int oy4[4] = {0, 0, -1, 1};
    static constexpr int opp4[4] = {1, 0, 3, 2};
    for (int si = 0; si < 3; ++si) {
        if (si > 0 && poll()) return false;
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
        out_qx = qx; out_qy = qy; out_sad = int_sad;
        return true;
    }
    if (poll()) return false;

    uint8_t cand_py[256];
    uint32_t best_sad_raw = int_sad;
    uint32_t best_satd = block_satd(src_y, 16, 0, 0, ref.y + by * ref.y_stride + bx, ref.y_stride, 16, 16)
                       + lam * mvd_cost(qx, qy);

    auto try_exact = [&](int xq, int yq) {
        const uint32_t pen = lam * mvd_cost(xq, yq);
        if (pen >= best_satd) return;
        const bool is_int = ((xq | yq) & 3) == 0;
        const uint8_t *pptr = cand_py;
        int pstr = 16;
        if (is_int) {
            pstr = ref.y_stride;
            pptr = ref.y + (yq >> 2) * pstr + (xq >> 2);
        } else {
            hevc_inter_predict_luma_qpel(cand_py, ref, xq, yq);
        }
        const uint32_t s = block_satd(src_y, 16, 0, 0, pptr, pstr, 16, 16);
        const uint32_t c = pen + s;
        if (c < best_satd) {
            best_satd = c; qx = xq; qy = yq;
            best_sad_raw = block_sad(src_y, 16, 0, 0, pptr, pstr);
            best = pen + best_sad_raw;
        }
    };

    static constexpr int ox8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static constexpr int oy8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    for (int step = 2; step >= 1; --step) {
        if (step == 1 && poll()) return false;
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
    out_qx = qx; out_qy = qy; out_sad = best_sad_raw;
    return true;
}

struct IntSadCache {
    int8_t dx[5];
    int8_t dy[5];
    uint32_t sad[5];
    unsigned n;
};

// Integer axial diamond [-16,+16], bilinear half-pel, and 8-tap quarter-pel motion search.
// -> 8-neighbor bilinear qpel + exact 8-tap verify.
__attribute__((noinline, HEVC_I_OPT)) inline Mv search_qpel_mv(const uint8_t *src_y, const RefView &ref,
                         const Mv amvp[2], int qp,
                         uint8_t *out_py = nullptr, bool *out_has_py = nullptr,
                         uint32_t *out_sad_y = nullptr,
                         const Mv *extra_seeds = nullptr, int num_extra = 0,
                         const MeHint *hint = nullptr,
                         const IntSadCache *sad_cache = nullptr) {
    if (out_has_py) *out_has_py = false;
    const uint32_t lam = sad_lambda[clamp_int(qp, 0, 51)];
    auto mvd_cost = [&](int qx, int qy) -> uint32_t {
        const uint32_t b0 = approx_mvd_bits(qx - amvp[0].x, qy - amvp[0].y);
        const uint32_t b1 = approx_mvd_bits(qx - amvp[1].x, qy - amvp[1].y);
        return (b0 <= b1) ? b0 : b1;
    };
    auto lookup_or_sad = [&](int dx, int dy, uint32_t limit) -> uint32_t {
        if (sad_cache) {
            for (unsigned k = 0; k < sad_cache->n; ++k) {
                if (int(sad_cache->dx[k]) == dx && int(sad_cache->dy[k]) == dy)
                    return sad_cache->sad[k];
            }
        }
        return sad_16x16_ref_bounded(src_y, ref, dx, dy, limit);
    };

    int bx = 0, by = 0;
    uint32_t best = lookup_or_sad(0, 0, ~0u) + lam * mvd_cost(0, 0);
    int8_t tested_x[8]{0}, tested_y[8]{0};
    unsigned n_tested = 1u;
    auto eval_int = [&](int dx, int dy) -> uint32_t {
        const uint32_t pen = lam * mvd_cost(dx * 4, dy * 4);
        if (pen >= best) return best;
        return pen + lookup_or_sad(dx, dy, best - pen);
    };
    auto try_seed_int = [&](int px, int py) {
        px = clamp_int(px, -16, 16);
        py = clamp_int(py, -16, 16);
        for (unsigned k = 0; k < n_tested; ++k) {
            if (int(tested_x[k]) == px && int(tested_y[k]) == py) return;
        }
        tested_x[n_tested] = int8_t(px);
        tested_y[n_tested] = int8_t(py);
        ++n_tested;
        const uint32_t c = eval_int(px, py);
        if (c < best) { best = c; bx = px; by = py; }
    };
    for (int i = 0; i < 2; ++i)
        try_seed_int(amvp[i].x >> 2, amvp[i].y >> 2);
    for (int i = 0; i < num_extra; ++i)
        try_seed_int(extra_seeds[i].x >> 2, extra_seeds[i].y >> 2);
    if (hint) {
        const int hix = clamp_int((int(hint->qx) + (hint->qx >= 0 ? 2 : -2)) / 4, -16, 16);
        const int hiy = clamp_int((int(hint->qy) + (hint->qy >= 0 ? 2 : -2)) / 4, -16, 16);
        try_seed_int(hix, hiy);
        const uint32_t hpen = lam * mvd_cost(int(hint->qx), int(hint->qy));
        const uint32_t hcost = hint->sad + hpen;
        if ((iabs(bx - hix) <= 1 && iabs(by - hiy) <= 1) || hcost <= best) {
            if (hcost <= best) {
                if (out_sad_y) *out_sad_y = hint->sad;
                return Mv{hint->qx, hint->qy};
            }
            const uint32_t ipen = lam * mvd_cost(bx * 4, by * 4);
            if (out_sad_y) *out_sad_y = best > ipen ? (best - ipen) : 0u;
            return Mv{int16_t(bx * 4), int16_t(by * 4)};
        }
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
    // Switch subpel refinement metric to 4x4 Hadamard SATD for sharper subpel MVs!
    uint32_t best_satd = 0xffffffffu;
    {
        hevc_inter_predict_luma_qpel(cand_py, ref, qx, qy);
        const uint32_t s0 = block_satd(src_y, 16, 0, 0, cand_py, 16, 16, 16);
        best_satd = s0 + lam * mvd_cost(qx, qy);
        if (out_sad_y) *out_sad_y = int_sad;
        if (out_py) {
            for (int i = 0; i < 256; ++i) out_py[i] = cand_py[i];
            if (out_has_py) *out_has_py = true;
        }
    }
    auto try_exact = [&](int xq, int yq) {
        const uint32_t pen = lam * mvd_cost(xq, yq);
        if (pen >= best_satd) return;
        hevc_inter_predict_luma_qpel(cand_py, ref, xq, yq);
        const uint32_t s = block_satd(src_y, 16, 0, 0, cand_py, 16, 16, 16);
        const uint32_t c = pen + s;
        if (c < best_satd) {
            best_satd = c; qx = xq; qy = yq;
            best = pen + block_sad(src_y, 16, 0, 0, cand_py, 16);
            if (out_sad_y) *out_sad_y = best > pen ? (best - pen) : 0u;
            if (out_py) {
                for (int i = 0; i < 256; ++i) out_py[i] = cand_py[i];
                if (out_has_py) *out_has_py = true;
            }
        }
    };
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
__attribute__((noinline, HEVC_SLICE_OPT))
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
__attribute__((noinline, HEVC_I_OPT))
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
__attribute__((noinline, HEVC_I_OPT))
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
__attribute__((noinline, optimize("O2")))
uint32_t encode_inter_residual(const CtuPixels &px, const uint8_t *pred_y,
                               const uint8_t *pred_u, const uint8_t *pred_v,
                               int qp, const Math &math,
                               int16_t *yc, int16_t *uc, int16_t *vc,
                               uint8_t *cy, uint8_t *cu, uint8_t *cv,
                               uint8_t *rec_y, uint8_t *rec_u, uint8_t *rec_v,
                               uint32_t &out_bits, bool &out_any_nz,
                               uint32_t *out_zero_sse = nullptr) {
    static constexpr int qx_y[4] = {0, 8, 0, 8};
    static constexpr int qy_y[4] = {0, 0, 8, 8};
    static constexpr int qx_c[4] = {0, 4, 0, 4};
    static constexpr int qy_c[4] = {0, 0, 4, 4};
    const uint8_t *src_y = px.source;
    const uint8_t *src_u = px.source + 256;
    const uint8_t *src_v = px.source + 320;
    const int qpc = chroma_qp(qp);

    const uint32_t lam_q = rdo_lambda[clamp_int(qp, 0, 51)];
    const uint32_t y_sse_min = 7u * lam_q;
    int16_t res_y[4][64], lv_y[4][64], rr_y[4][64];
    uint32_t y_sse0[4], y_bits[4]{1u, 1u, 1u, 1u};
    unsigned nzy[4]{};
    unsigned y_active = 0;
    for (int q = 0; q < 4; ++q) {
        const int bx = qx_y[q], by = qy_y[q];
        uint32_t bsse = 0;
        for (int y = 0; y < 8; ++y) {
            const int off = (by + y) * 16 + bx;
            int16_t *ry = res_y[q] + y * 8;
            for (int x = 0; x < 8; x += 4) {
                const int d0 = int(src_y[off + x + 0]) - int(pred_y[off + x + 0]);
                const int d1 = int(src_y[off + x + 1]) - int(pred_y[off + x + 1]);
                const int d2 = int(src_y[off + x + 2]) - int(pred_y[off + x + 2]);
                const int d3 = int(src_y[off + x + 3]) - int(pred_y[off + x + 3]);
                ry[x + 0] = int16_t(d0); ry[x + 1] = int16_t(d1);
                ry[x + 2] = int16_t(d2); ry[x + 3] = int16_t(d3);
                bsse += uint32_t(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            }
        }
        y_sse0[q] = bsse;
        if (bsse > y_sse_min) y_active |= (1u << q);
    }
    if (y_active)
        math.tx_quant_inv_8x8_quad(res_y, lv_y, rr_y, nzy, qp, true, y_active, y_sse0, lam_q, y_bits);

    const uint32_t c_ac_min = math.chroma_inter_ac_min(qpc);
    int16_t res_c[8][16], lv_c[8][16], rr_c[8][16];
    unsigned nzc[8]{};
    uint32_t c_bits[8]{1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
    uint8_t c_active_mask = 0;
    for (int q = 0; q < 4; ++q) {
        const int bcx = qx_c[q], bcy = qy_c[q];
        uint32_t usad = 0, vsad = 0;
        for (int y = 0; y < 4; ++y) {
            const int off = (bcy + y) * 8 + bcx;
            for (int x = 0; x < 4; ++x) {
                const int du = int(src_u[off + x]) - int(pred_u[off + x]);
                const int dv = int(src_v[off + x]) - int(pred_v[off + x]);
                res_c[q][y * 4 + x] = int16_t(du);
                res_c[4 + q][y * 4 + x] = int16_t(dv);
                usad += uint32_t(iabs(du));
                vsad += uint32_t(iabs(dv));
            }
        }
        if (usad * 14u + 2u >= c_ac_min) c_active_mask |= uint8_t(1u << q);
        if (vsad * 14u + 2u >= c_ac_min) c_active_mask |= uint8_t(1u << (4 + q));
    }
    if (c_active_mask)
        math.tx_quant_inv_4x4_batch8(res_c, lv_c, rr_c, nzc, qpc, true, c_active_mask, c_bits);

    if (!out_zero_sse &&
        !(nzy[0] | nzy[1] | nzy[2] | nzy[3] |
          nzc[0] | nzc[1] | nzc[2] | nzc[3] | nzc[4] | nzc[5] | nzc[6] | nzc[7])) {
        out_any_nz = false;
        out_bits = 12u;
        return 0u;
    }

    uint32_t sse = 0, z_sse = 0, bits = 0;
    out_any_nz = false;
    for (int q = 0; q < 4; ++q) {
        const int bx = qx_y[q], by = qy_y[q];
        const uint32_t sse_zero = y_sse0[q];
        z_sse += sse_zero;
        if (nzy[q]) {
            const uint32_t tb_bits = y_bits[q];
            const uint32_t lhs_val = sse_zero + lam_q;
            const uint32_t rhs_base = lam_q * tb_bits;
            const uint32_t max_sse_coded = (lhs_val > rhs_base) ? (lhs_val - rhs_base) : 0u;
            uint32_t sse_coded = 0;
            if (max_sse_coded > 0u) {
                for (int y = 0; y < 8; ++y) {
                    const int off = (by + y) * 16 + bx;
                    const int16_t *rrq = rr_y[q] + y * 8;
                    for (int x = 0; x < 8; ++x) {
                        const int p0 = int(pred_y[off + x]);
                        const uint8_t r = clip_u8(p0 + int(rrq[x]));
                        rec_y[off + x] = r;
                        const int dc = int(src_y[off + x]) - int(r);
                        sse_coded += uint32_t(dc * dc);
                    }
                    if (sse_coded >= max_sse_coded) break;
                }
            }
            if (sse_coded >= max_sse_coded) {
                cy[q] = 0;
                bits += 1u;
                sse += sse_zero;
                for (int i = 0; i < 64; ++i) yc[q * 64 + i] = 0;
                for (int y = 0; y < 8; ++y) {
                    const int off = (by + y) * 16 + bx;
                    __builtin_memcpy(rec_y + off, pred_y + off, 8);
                }
            } else {
                cy[q] = 1;
                out_any_nz = true;
                __builtin_memcpy(yc + q * 64, lv_y[q], 64 * sizeof(int16_t));
                bits += tb_bits;
                sse += sse_coded;
            }
        } else {
            cy[q] = 0;
            bits += 1u;
            for (int y = 0; y < 8; ++y) {
                const int off = (by + y) * 16 + bx;
                __builtin_memcpy(rec_y + off, pred_y + off, 8);
            }
            sse += sse_zero;
        }

        const int bcx = qx_c[q], bcy = qy_c[q];
        const bool hu = nzc[q] != 0, hv = nzc[4 + q] != 0;
        cu[q] = hu ? 1 : 0;
        cv[q] = hv ? 1 : 0;
        if (!hu && !hv) {
            bits += 2u;
            uint32_t csse = 0;
            const int16_t *ruq = res_c[q], *rvq = res_c[4 + q];
            for (int i = 0; i < 16; ++i) {
                const int du = ruq[i], dv = rvq[i];
                csse += uint32_t(du * du + dv * dv);
            }
            for (int y = 0; y < 4; ++y) {
                const int off = (bcy + y) * 8 + bcx;
                __builtin_memcpy(rec_u + off, pred_u + off, 4);
                __builtin_memcpy(rec_v + off, pred_v + off, 4);
            }
            sse += csse;
            z_sse += csse;
        } else {
            if (hu) {
                out_any_nz = true;
                __builtin_memcpy(uc + q * 16, lv_c[q], 16 * sizeof(int16_t));
                bits += c_bits[q];
            } else {
                bits += 1u;
            }
            if (hv) {
                out_any_nz = true;
                __builtin_memcpy(vc + q * 16, lv_c[4 + q], 16 * sizeof(int16_t));
                bits += c_bits[4 + q];
            } else {
                bits += 1u;
            }
            for (int y = 0; y < 4; ++y) {
                const int off = (bcy + y) * 8 + bcx;
                for (int x = 0; x < 4; ++x) {
                    const uint8_t pu0 = pred_u[off + x], pv0 = pred_v[off + x];
                    const uint8_t r_u = hu ? clip_u8(int(pu0) + int(rr_c[q][y * 4 + x])) : pu0;
                    const uint8_t r_v = hv ? clip_u8(int(pv0) + int(rr_c[4 + q][y * 4 + x])) : pv0;
                    rec_u[off + x] = r_u;
                    rec_v[off + x] = r_v;
                    const int du = int(src_u[off + x]) - int(r_u);
                    const int dv = int(src_v[off + x]) - int(r_v);
                    sse += uint32_t(du * du + dv * dv);
                    if (out_zero_sse) {
                        const int dzu = int(res_c[q][y * 4 + x]);
                        const int dzv = int(res_c[4 + q][y * 4 + x]);
                        z_sse += uint32_t(dzu * dzu + dzv * dzv);
                    }
                }
            }
        }
    }
    out_bits = bits;
    if (out_zero_sse) *out_zero_sse = z_sse;
    return sse;
}

inline uint8_t resolve_chroma_mode(uint8_t chroma_sig, uint8_t luma_m) {
    return chroma_sig == mode_dm ? luma_m : chroma_sig;
}

inline uint32_t mpm_mode_bits(uint8_t m, const uint8_t mpm[3]) {
    if (m == mpm[0]) return 2u;
    if (m == mpm[1] || m == mpm[2]) return 3u;
    return 6u;
}

__attribute__((noinline, HEVC_I_OPT))
inline uint8_t pick_luma_mode_8x8(const uint8_t *src_y, const uint8_t *rec_y,
                                  int bx, int by, const CtuNeighbors &nb,
                                  uint8_t cand_a = mode_dc, uint8_t cand_b = mode_dc, int qp = 26) {
    static constexpr uint8_t coarse[11] = {0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34};
    uint8_t mpm[3];
    hevc_mpm_list(cand_a, cand_b, mpm);
    const uint32_t slam = sad_lambda[clamp_int(qp, 0, 51)];
    uint8_t ref[33], p_filt[33];
    build_intra_ref(ref, bx, by, 8, 0, nb, rec_y);
    hevc_smooth_intra_ref8(p_filt, ref);
    auto use_filt = [](uint8_t m) -> bool { return m == 0 || m == 2 || m == 18 || m == 34; };
    uint8_t pred[64];
    uint64_t screened = 0;
    uint32_t s_best = 0xffffffffu;
    uint8_t s_m = mode_planar;
    auto screen_m = [&](uint8_t m) {
        if ((screened >> m) & 1ull) return;
        screened |= 1ull << m;
        const uint32_t pen = slam * mpm_mode_bits(m, mpm);
        if (pen >= s_best) return;
        const uint32_t c = hevc_intra_sad_8x8(src_y, bx, by, m, use_filt(m) ? p_filt : ref, s_best - pen) + pen;
        if (c < s_best) { s_best = c; s_m = m; }
    };
    for (int i = 0; i < 3; ++i) screen_m(mpm[i]);
    for (int i = 0; i < 11; ++i) screen_m(coarse[i]);
    uint64_t tested = 0;
    uint32_t best = 0xffffffffu;
    uint8_t best_m = s_m;
    auto eval_m = [&](uint8_t m) {
        if ((tested >> m) & 1ull) return;
        tested |= 1ull << m;
        hevc_intra_predict_from_ref(pred, 8, false, m, ref, use_filt(m) ? p_filt : nullptr);
        const uint32_t c = block_satd(src_y, 16, bx, by, pred, 8, 8, 8) + slam * mpm_mode_bits(m, mpm);
        if (c < best) { best = c; best_m = m; }
    };
    eval_m(s_m);
    for (int i = 0; i < 3; ++i) eval_m(mpm[i]);
    if (s_m >= 2) {
        const int bm = int(s_m);
        for (int delta = -2; delta <= 2; ++delta) {
            const int nm = bm + delta;
            if (nm >= 2 && nm <= 34) eval_m(uint8_t(nm));
        }
    }
    return best_m;
}

__attribute__((noinline, HEVC_I_OPT))
inline uint8_t pick_luma_mode_16x16(const uint8_t *src_y, const CtuNeighbors &nb,
                                    uint32_t *out_sad = nullptr,
                                    uint8_t cand_a = mode_dc, int qp = 26,
                                    uint32_t max_stage1_sad = 0xffffffffu) {
    static constexpr uint8_t coarse[11] = {0, 1, 10, 26, 2, 6, 14, 18, 22, 30, 34};
    static constexpr int qx[4] = {0, 8, 0, 8};
    static constexpr int qy[4] = {0, 0, 8, 8};
    uint8_t mpm[3];
    hevc_mpm_list(cand_a, mode_dc, mpm);
    const uint32_t slam = sad_lambda[clamp_int(qp, 0, 51)];
    uint8_t refs[4][33], p_filt[4][33];
    uint8_t filt_mask = 0;
    for (int q = 0; q < 4; ++q)
        build_intra_ref(refs[q], qx[q], qy[q], 8, 0, nb, src_y);
    auto use_filt = [](uint8_t m) -> bool { return m == 0 || m == 2 || m == 18 || m == 34; };
    auto get_p = [&](int q, uint8_t m) -> const uint8_t * {
        if (use_filt(m)) {
            if (!(filt_mask & (1u << q))) {
                hevc_smooth_intra_ref8(p_filt[q], refs[q]);
                filt_mask |= uint8_t(1u << q);
            }
            return p_filt[q];
        }
        return refs[q];
    };
    uint8_t pred[64];
    // Stage 1: fused zero-buffer row-early-exit SAD screening across 11 coarse modes + 3 MPM modes.
    uint64_t screened = 0;
    uint32_t s_best_raw = max_stage1_sad;
    uint32_t s_best = (max_stage1_sad < 0xffffffffu - slam * 6u) ? (max_stage1_sad + slam * 6u) : 0xffffffffu;
    uint8_t s_m = mode_planar;
    auto screen_m = [&](uint8_t m) {
        if ((screened >> m) & 1ull) return;
        screened |= 1ull << m;
        const uint32_t pen = slam * mpm_mode_bits(m, mpm);
        const uint32_t lim_c = (s_best > pen) ? (s_best - pen) : 0u;
        const uint32_t lim_tot = (lim_c > s_best_raw) ? lim_c : s_best_raw;
        uint32_t d = 0;
        for (int q = 0; q < 4; ++q) {
            if (d >= lim_tot) return;
            d += hevc_intra_sad_8x8(src_y, qx[q], qy[q], m, get_p(q, m), lim_tot - d);
        }
        if (d >= lim_tot) return;
        if (d < s_best_raw) s_best_raw = d;
        if (d + pen < s_best) { s_best = d + pen; s_m = m; }
    };
    for (int i = 0; i < 3; ++i) screen_m(mpm[i]);
    for (int i = 0; i < 11; ++i) screen_m(coarse[i]);
    if (s_best_raw >= max_stage1_sad) {
        if (out_sad) *out_sad = s_best_raw;
        return s_m;
    }
    // Stage 2: exact 4x4 Hadamard SATD refinement on best coarse +-2 and MPMs.
    uint64_t tested = 0;
    uint32_t best = 0xffffffffu, best_raw = 0xffffffffu;
    uint8_t best_m = s_m;
    auto eval_m = [&](uint8_t m) {
        if ((tested >> m) & 1ull) return;
        tested |= 1ull << m;
        const uint32_t pen = slam * mpm_mode_bits(m, mpm);
        const bool uf = use_filt(m);
        uint32_t d = 0;
        for (int q = 0; q < 4; ++q) {
            hevc_intra_predict_from_ref(pred, 8, false, m, refs[q], uf ? get_p(q, m) : nullptr);
            d += block_satd(src_y, 16, qx[q], qy[q], pred, 8, 8, 8);
            if (d + pen >= best) return;
        }
        if (d + pen < best) { best = d + pen; best_raw = d; best_m = m; }
    };
    eval_m(s_m);
    for (int i = 0; i < 3; ++i) eval_m(mpm[i]);
    if (s_m >= 2) {
        const int bm = int(s_m);
        for (int delta = -2; delta <= 2; ++delta) {
            const int nm = bm + delta;
            if (nm >= 2 && nm <= 34) eval_m(uint8_t(nm));
        }
    }
    if (out_sad) *out_sad = best_raw;
    return best_m;
}

__attribute__((noinline, HEVC_I_OPT))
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

__attribute__((noinline, optimize("Os")))
inline void finalize_ctu_edges(CtuRecord &out) {
    for (int x = 0; x < 16; ++x) out.edge.y[x] = out.pixels[15 * 16 + x];
    for (int x = 0; x < 8; ++x) {
        out.edge.u[x] = out.pixels[256 + 7 * 8 + x];
        out.edge.v[x] = out.pixels[320 + 7 * 8 + x];
    }
    for (int i = 0; i < 32; ++i) out.edge.pad[i] = 0;
    for (int i = 0; i < 46; ++i) out.motion.pad[i] = 0;
    out.pad[0] = 0;
}

template<class Math>
__attribute__((noinline, HEVC_SLICE_OPT)) void analyze_ctu_i(const CtuPixels &px, CtuRecord &out, const CtuNeighbors &nb,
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

    const uint8_t cand_a0 = nb.has_left ? nb.left_luma_mode[0] : mode_dc;
    const uint8_t best16_lmode = pick_luma_mode_16x16(src_y, nb, nullptr, cand_a0, qp);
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
        uint8_t ca8 = mode_dc, cb8 = mode_dc;
        if (q == 0) ca8 = nb.has_left ? nb.left_luma_mode[0] : mode_dc;
        else if (q == 1) ca8 = lmode8[0];
        else if (q == 2) { ca8 = nb.has_left ? nb.left_luma_mode[1] : mode_dc; cb8 = lmode8[0]; }
        else { ca8 = lmode8[2]; cb8 = lmode8[1]; }
        const uint8_t lm = pick_luma_mode_8x8(src_y, rec8_y, bx, by, nb, ca8, cb8, qp);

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
    set_motion_uniform(out.motion, 0, 0, 0, 0);
    out.part_mode = 0; out.merge_flag2 = 0; out.merge_idx2 = 0; out.mvp_flag2 = 0; out.mvd2_x = 0; out.mvd2_y = 0;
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
        __builtin_memcpy(out.y_coeff, best16_yc, 256 * sizeof(int16_t));
        __builtin_memcpy(out.pixels, best16_rec_y, 256);
        __builtin_memcpy(out.u_coeff, best16_uc, 64 * sizeof(int16_t));
        __builtin_memcpy(out.v_coeff, best16_vc, 64 * sizeof(int16_t));
        __builtin_memcpy(out.pixels + 256, best16_rec_u, 64);
        __builtin_memcpy(out.pixels + 320, best16_rec_v, 64);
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
        __builtin_memcpy(out.y_coeff, yc8, 256 * sizeof(int16_t));
        __builtin_memcpy(out.pixels, rec8_y, 256);
        __builtin_memcpy(out.u_coeff, uc8, 64 * sizeof(int16_t));
        __builtin_memcpy(out.v_coeff, vc8, 64 * sizeof(int16_t));
        __builtin_memcpy(out.pixels + 256, rec8_u, 64);
        __builtin_memcpy(out.pixels + 320, rec8_v, 64);
    }
    finalize_ctu_edges(out);
}

__attribute__((noinline, optimize("Os")))
inline void copy_rect_u8(uint8_t *dst, const uint8_t *src, int src_stride, int w, int h) {
    for (int y = 0; y < h; ++y)
        __builtin_memcpy(dst + y * w, src + y * src_stride, size_t(w));
}

__attribute__((noinline, optimize("Os")))
inline void copy_ref_y_16x16(uint8_t *dy, const RefView &ref, Mv mv) {
    copy_rect_u8(dy, ref.y + (mv.y >> 2) * ref.y_stride + (mv.x >> 2), ref.y_stride, 16, 16);
}

__attribute__((noinline, optimize("Os")))
inline void copy_ref_uv_8x8(uint8_t *du, uint8_t *dv, const RefView &ref, Mv mv) {
    const int uv_off = (mv.y >> 3) * ref.uv_stride + (mv.x >> 3);
    copy_rect_u8(du, ref.u + uv_off, ref.uv_stride, 8, 8);
    copy_rect_u8(dv, ref.v + uv_off, ref.uv_stride, 8, 8);
}

template<class Math>
__attribute__((noinline, HEVC_I_OPT))
void try_intra_fallback_p(const CtuPixels &px, CtuRecord &out, const CtuNeighbors &nb,
                          int qp, const Math &math, uint32_t lam,
                          uint32_t best_inter_sad_y, uint32_t best_cost) {
    const uint8_t *src_y = px.source;
    const uint8_t *src_u = px.source + 256;
    const uint8_t *src_v = px.source + 320;
    uint32_t intra_sad_y = 0;
    const uint8_t ca_p = nb.has_left ? nb.left_luma_mode[0] : mode_dc;
    const uint32_t max_s1 = (best_inter_sad_y * 3u + 1u) >> 1;
    const uint8_t lm = pick_luma_mode_16x16(src_y, nb, &intra_sad_y, ca_p, qp, max_s1);
    if (intra_sad_y * 2u >= best_inter_sad_y * 3u) return;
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
        if (sse + lam * (bits + 2u + uint32_t(3 - q) * 3u) >= best_cost) return;
        sse += encode_tb_chroma_pair(src_u, ru, src_v, rv, qx_c[q], qy_c[q], cm, qpc, nb, math,
                                     uc + q * 16, cu[q], vc + q * 16, cv[q]);
        bits += (cu[q] ? approx_coeff_bits(uc + q * 16, 16) : 1u) + (cv[q] ? approx_coeff_bits(vc + q * 16, 16) : 1u);
        if (q < 3 && sse + lam * (bits + uint32_t(3 - q) * 3u) >= best_cost) return;
    }
    if (sse + lam * bits >= best_cost) return;
    out.cu_kind = cu_intra;
    out.split_cu = 0;
    out.merge_idx = 0;
    out.mvp_flag = 0;
    out.root_cbf = 1;
    out.mvd_x = 0; out.mvd_y = 0;
    set_motion_uniform(out.motion, 0, 0, 0, 0);
    out.part_mode = 0; out.merge_flag2 = 0; out.merge_idx2 = 0; out.mvp_flag2 = 0; out.mvd2_x = 0; out.mvd2_y = 0;
    for (int q = 0; q < 4; ++q) {
        out.luma_mode[q] = lm;
        out.chroma_mode[q] = cs;
        out.split_tu[q] = 0;
        out.cbf_y[q * 4] = cy[q];
        out.cbf_y[q * 4 + 1] = out.cbf_y[q * 4 + 2] = out.cbf_y[q * 4 + 3] = 0;
        out.cbf_u[q] = cu[q]; out.cbf_v[q] = cv[q];
    }
    __builtin_memcpy(out.y_coeff, yc, 256 * sizeof(int16_t));
    __builtin_memcpy(out.pixels, ry, 256);
    __builtin_memcpy(out.u_coeff, uc, 64 * sizeof(int16_t));
    __builtin_memcpy(out.v_coeff, vc, 64 * sizeof(int16_t));
    __builtin_memcpy(out.pixels + 256, ru, 64);
    __builtin_memcpy(out.pixels + 320, rv, 64);
}

// P-slice 16x16 CTU analysis: P_Skip, P_Merge, P_AMVP, and intra mode selection.
inline void wait_me_hint_token(const MeHint *hint, uint32_t hint_token) {
    if (!hint || !hint_token) return;
    for (;;) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        invalidate_l1_cache();
        if (hint->token == hint_token) break;
        asm volatile("nop");
#else
        if (hint->token == hint_token) break;
#endif
    }
}

__attribute__((noinline, optimize("O2")))
inline uint32_t sse_sad_16x16_strided(const uint8_t *src_y, const uint8_t *py_src, int py_str,
                                      uint32_t &out_sady,
                                      uint32_t sse_lim = ~0u, uint32_t sad_lim = ~0u,
                                      bool *out_complete = nullptr) {
    uint32_t sse = 0, sady = 0;
    for (int y = 0; y < 16; ++y) {
        const uint8_t *sr = src_y + y * 16;
        const uint8_t *rr = py_src + y * py_str;
        for (int x = 0; x < 16; x += 4) {
            const int d0 = int(sr[x + 0]) - int(rr[x + 0]);
            const int d1 = int(sr[x + 1]) - int(rr[x + 1]);
            const int d2 = int(sr[x + 2]) - int(rr[x + 2]);
            const int d3 = int(sr[x + 3]) - int(rr[x + 3]);
            sse += uint32_t(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            sady += uint32_t(iabs(d0) + iabs(d1) + iabs(d2) + iabs(d3));
        }
        if (sse >= sse_lim && sady >= sad_lim) {
            out_sady = sady;
            if (out_complete) *out_complete = false;
            return sse;
        }
    }
    out_sady = sady;
    if (out_complete) *out_complete = true;
    return sse;
}

__attribute__((noinline, optimize("O2")))
inline uint32_t sse_plane_8x8_strided(const uint8_t *src_c, const uint8_t *pc_src, int uv_str) {
    uint32_t sse = 0;
    for (int y = 0; y < 8; ++y) {
        const uint8_t *sc = src_c + y * 8;
        const uint8_t *rc = pc_src + y * uv_str;
        for (int x = 0; x < 8; x += 4) {
            const int d0 = int(sc[x + 0]) - int(rc[x + 0]);
            const int d1 = int(sc[x + 1]) - int(rc[x + 1]);
            const int d2 = int(sc[x + 2]) - int(rc[x + 2]);
            const int d3 = int(sc[x + 3]) - int(rc[x + 3]);
            sse += uint32_t(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        }
    }
    return sse;
}

__attribute__((noinline, optimize("O2")))
inline uint32_t sse_chroma_8x8_strided(const uint8_t *src_u, const uint8_t *src_v,
                                       const uint8_t *pu_src, const uint8_t *pv_src, int uv_str) {
    return sse_plane_8x8_strided(src_u, pu_src, uv_str)
         + sse_plane_8x8_strided(src_v, pv_src, uv_str);
}

__attribute__((noinline, optimize("Os")))
inline void store_inter_cu_res(CtuRecord &out, bool use_res,
                               const uint8_t *cy, const uint8_t *cu, const uint8_t *cv,
                               const int16_t *yc, const int16_t *uc, const int16_t *vc,
                               const uint8_t *y_pix, const uint8_t *u_pix, const uint8_t *v_pix) {
    for (int q = 0; q < 4; ++q) {
        out.cbf_y[q * 4] = use_res ? cy[q] : 0;
        out.cbf_y[q * 4 + 1] = out.cbf_y[q * 4 + 2] = out.cbf_y[q * 4 + 3] = 0;
        out.cbf_u[q] = use_res ? cu[q] : 0;
        out.cbf_v[q] = use_res ? cv[q] : 0;
        out.split_tu[q] = 0;
    }
    __builtin_memcpy(out.y_coeff, yc, 256 * sizeof(int16_t));
    __builtin_memcpy(out.pixels, y_pix, 256);
    __builtin_memcpy(out.u_coeff, uc, 64 * sizeof(int16_t));
    __builtin_memcpy(out.v_coeff, vc, 64 * sizeof(int16_t));
    __builtin_memcpy(out.pixels + 256, u_pix, 64);
    __builtin_memcpy(out.pixels + 320, v_pix, 64);
}

template<class Math>
__attribute__((noinline, optimize("Os")))
void eval_p_subpu_part(const CtuPixels &px, CtuRecord &out, uint32_t &best_cost,
                       const RefView &ref, const CtuNeighbors &nb, int qp, uint32_t lam,
                       const Math &math, const MeHint *hint,
                       const uint8_t *amvp_py, bool has_amvp_py, const uint8_t *best_m_py) {
    const uint8_t *src_y = px.source;
    const Mv seed_mv = out.motion.is_inter ? Mv{out.motion.mv_x[0], out.motion.mv_y[0]} : Mv{0, 0};
    const uint32_t slam_p = sad_lambda[clamp_int(qp, 0, 51)];
    const uint8_t *p16_ptr = nullptr;
    uint8_t p16_tmp[256];
    if (out.cu_kind == cu_pamvp && has_amvp_py) {
        p16_ptr = amvp_py;
    } else if (out.cu_kind == cu_pskip || out.cu_kind == cu_pmerge) {
        p16_ptr = best_m_py;
    } else {
        hevc_inter_predict_luma_qpel(p16_tmp, ref, seed_mv.x, seed_mv.y);
        p16_ptr = p16_tmp;
    }
    const uint32_t satd_16 = block_satd(src_y, 16, 0, 0, p16_ptr, 16, 16, 16);
    const uint32_t p16_hdr = (out.cu_kind == cu_pskip || out.cu_kind == cu_pmerge)
                           ? (2u + out.merge_idx)
                           : (4u + approx_mvd_bits(out.mvd_x, out.mvd_y));
    const uint32_t cost_16_satd = satd_16 + slam_p * p16_hdr;

    Mv ml[5], al[2];
    const bool hp = hint && (hint->has_part != 0u);
    const Mv hm_h0 = hp ? Mv{hint->ph0x, hint->ph0y} : Mv{0, 0};
    const Mv hm_h1 = hp ? Mv{hint->ph1x, hint->ph1y} : Mv{0, 0};
    const Mv hm_v0 = hp ? Mv{hint->pv0x, hint->pv0y} : Mv{0, 0};
    const Mv hm_v1 = hp ? Mv{hint->pv1x, hint->pv1y} : Mv{0, 0};
    // PART_2NxN (pmode = 1)
    derive_part_lists(nb, 1u, 0, Mv{0, 0}, ml, al);
    const PuChoice h0 = search_pu_best(src_y, ref, 0, 0, 16, 8, ml, al, seed_mv, qp, hp ? &hm_h0 : nullptr);
    PuChoice h1{};
    uint32_t cost_h = 0xffffffffu;
    if (h0.cost < cost_16_satd) {
        derive_part_lists(nb, 1u, 1, h0.mv, ml, al);
        h1 = search_pu_best(src_y, ref, 0, 8, 16, 8, ml, al, seed_mv, qp, hp ? &hm_h1 : nullptr);
        cost_h = same_mv(h0.mv, h1.mv) ? 0xffffffffu : (h0.cost + h1.cost);
    }

    // PART_Nx2N (pmode = 2)
    const uint32_t limit_v = (cost_h < cost_16_satd) ? cost_h : cost_16_satd;
    derive_part_lists(nb, 2u, 0, Mv{0, 0}, ml, al);
    const PuChoice v0 = search_pu_best(src_y, ref, 0, 0, 8, 16, ml, al, seed_mv, qp, hp ? &hm_v0 : nullptr);
    PuChoice v1{};
    uint32_t cost_v = 0xffffffffu;
    if (v0.cost < limit_v) {
        derive_part_lists(nb, 2u, 1, v0.mv, ml, al);
        v1 = search_pu_best(src_y, ref, 8, 0, 8, 16, ml, al, seed_mv, qp, hp ? &hm_v1 : nullptr);
        cost_v = same_mv(v0.mv, v1.mv) ? 0xffffffffu : (v0.cost + v1.cost);
    }

    const uint32_t best_pc = cost_h <= cost_v ? cost_h : cost_v;
    const bool pick_h = (cost_h <= cost_v) && (best_pc < cost_16_satd);
    const bool pick_v = (cost_v < cost_h) && (best_pc < cost_16_satd);
    if (pick_h || pick_v) {
        uint8_t py[256], pu[64], pv[64];
        const PuChoice &p0 = pick_h ? h0 : v0;
        const PuChoice &p1 = pick_h ? h1 : v1;
        if (pick_h) {
            hevc_inter_predict_luma_rect(py, 16, ref, 0, 0, 16, 8, p0.mv.x, p0.mv.y);
            hevc_inter_predict_luma_rect(py + 128, 16, ref, 0, 8, 16, 8, p1.mv.x, p1.mv.y);
            hevc_inter_predict_chroma_rect(pu, 8, ref.u, ref.uv_stride, 0, 0, 8, 4, p0.mv.x, p0.mv.y);
            hevc_inter_predict_chroma_rect(pu + 32, 8, ref.u, ref.uv_stride, 0, 4, 8, 4, p1.mv.x, p1.mv.y);
            hevc_inter_predict_chroma_rect(pv, 8, ref.v, ref.uv_stride, 0, 0, 8, 4, p0.mv.x, p0.mv.y);
            hevc_inter_predict_chroma_rect(pv + 32, 8, ref.v, ref.uv_stride, 0, 4, 8, 4, p1.mv.x, p1.mv.y);
        } else {
            hevc_inter_predict_luma_rect(py, 16, ref, 0, 0, 8, 16, p0.mv.x, p0.mv.y);
            hevc_inter_predict_luma_rect(py + 8, 16, ref, 8, 0, 8, 16, p1.mv.x, p1.mv.y);
            hevc_inter_predict_chroma_rect(pu, 8, ref.u, ref.uv_stride, 0, 0, 4, 8, p0.mv.x, p0.mv.y);
            hevc_inter_predict_chroma_rect(pu + 4, 8, ref.u, ref.uv_stride, 4, 0, 4, 8, p1.mv.x, p1.mv.y);
            hevc_inter_predict_chroma_rect(pv, 8, ref.v, ref.uv_stride, 0, 0, 4, 8, p0.mv.x, p0.mv.y);
            hevc_inter_predict_chroma_rect(pv + 4, 8, ref.v, ref.uv_stride, 4, 0, 4, 8, p1.mv.x, p1.mv.y);
        }
        const uint32_t hdr_bits = 4u +
            (p0.is_merge ? (2u + p0.merge_idx) : (3u + approx_mvd_bits(p0.mvd_x, p0.mvd_y))) +
            (p1.is_merge ? (2u + p1.merge_idx) : (3u + approx_mvd_bits(p1.mvd_x, p1.mvd_y)));
        int16_t yc[256], uc[64], vc[64];
        uint8_t cy[4], cu[4], cv[4], ry[256], ru[64], rv[64];
        uint32_t rbits = 0, zero_sse = 0; bool any_nz = false;
        const uint32_t res_sse = encode_inter_residual(px, py, pu, pv, qp, math,
                                                       yc, uc, vc, cy, cu, cv, ry, ru, rv, rbits, any_nz, &zero_sse);
        const uint32_t cost_zero = zero_sse + lam * (hdr_bits + 1u);
        const uint32_t cost_res = any_nz ? (res_sse + lam * (hdr_bits + 1u + rbits)) : 0xffffffffu;
        const bool use_res = cost_res < cost_zero;
        const uint32_t pcost = use_res ? cost_res : cost_zero;
        if (pcost < best_cost) {
            best_cost = pcost;
            out.cu_kind = cu_pamvp;
            out.split_cu = 0;
            out.part_mode = pick_h ? 1u : 2u;
            out.merge_flag2 = uint8_t((p0.is_merge ? 1u : 0u) | (p1.is_merge ? 2u : 0u));
            out.merge_idx = p0.merge_idx; out.merge_idx2 = p1.merge_idx;
            out.mvp_flag = p0.mvp_flag; out.mvp_flag2 = p1.mvp_flag;
            out.mvd_x = p0.mvd_x; out.mvd_y = p0.mvd_y;
            out.mvd2_x = p1.mvd_x; out.mvd2_y = p1.mvd_y;
            out.root_cbf = use_res ? 1u : 0u;
            out.motion.is_inter = 1; out.motion.is_skip = 0;
            if (pick_h) {
                out.motion.mv_x[0] = out.motion.mv_x[1] = p0.mv.x;
                out.motion.mv_y[0] = out.motion.mv_y[1] = p0.mv.y;
                out.motion.mv_x[2] = out.motion.mv_x[3] = p1.mv.x;
                out.motion.mv_y[2] = out.motion.mv_y[3] = p1.mv.y;
            } else {
                out.motion.mv_x[0] = out.motion.mv_x[2] = p0.mv.x;
                out.motion.mv_y[0] = out.motion.mv_y[2] = p0.mv.y;
                out.motion.mv_x[1] = out.motion.mv_x[3] = p1.mv.x;
                out.motion.mv_y[1] = out.motion.mv_y[3] = p1.mv.y;
            }
            store_inter_cu_res(out, use_res, cy, cu, cv, yc, uc, vc,
                               use_res ? ry : py, use_res ? ru : pu, use_res ? rv : pv);
        }
    }
}

template<class Math>
__attribute__((noinline, optimize("Os")))
void analyze_ctu_p(const CtuPixels &px, CtuRecord &out, const RefView &ref,
                   const CtuNeighbors &nb, int qp, const Math &math,
                   const MeHint *hint = nullptr, uint32_t hint_token = 0u) {
    const uint8_t *src_y = px.source;
    const uint8_t *src_u = px.source + 256;
    const uint8_t *src_v = px.source + 320;
    const uint32_t lam = rdo_lambda[clamp_int(qp, 0, 51)];

    Mv merge_list[5], amvp_list[2];
    derive_merge_list(nb, merge_list);
    derive_amvp_list(nb, amvp_list);

    uint32_t best_cost = 0xffffffffu;
    uint32_t best_inter_sad_y = 0xffffffffu;

    // 1. P_Skip across unique Merge candidates (luma-first chroma skip + integer SAD reuse cache + deferred copies)
    unsigned best_merge_idx = 0, out_merge_idx = 0;
    uint32_t best_skip_sse = 0xffffffffu;
    uint32_t best_merge_sad_y = 0;
    uint8_t best_m_py[256], best_m_pu[64], best_m_pv[64];
    bool best_m_y_loaded = false, best_m_uv_loaded = false;
    bool out_y_loaded = false, out_uv_loaded = false;
    IntSadCache sad_cache{};
    for (unsigned mi = 0; mi < 5; ++mi) {
        bool dup = false;
        for (unsigned prev = 0; prev < mi; ++prev) {
            if (same_mv(merge_list[prev], merge_list[mi])) { dup = true; break; }
        }
        if (dup) continue;
        uint8_t py[256], pu[64], pv[64];
        const bool int_y = ((merge_list[mi].x | merge_list[mi].y) & 3) == 0;
        const uint8_t *py_src = py;
        int py_str = 16;
        if (int_y) {
            py_str = ref.y_stride;
            py_src = ref.y + (merge_list[mi].y >> 2) * py_str + (merge_list[mi].x >> 2);
        } else {
            hevc_inter_predict_luma_qpel(py, ref, merge_list[mi].x, merge_list[mi].y);
        }
        const uint32_t pen_m = lam * (2u + mi);
        const uint32_t cost_lim = (best_cost > pen_m) ? (best_cost - pen_m) : 0u;
        const uint32_t sse_lim = (cost_lim > best_skip_sse) ? cost_lim : best_skip_sse;
        uint32_t sady = 0;
        bool full_y = false;
        uint32_t sse = sse_sad_16x16_strided(src_y, py_src, py_str, sady, sse_lim, best_inter_sad_y, &full_y);
        if (full_y && int_y && sad_cache.n < 5u) {
            const int dx = merge_list[mi].x >> 2, dy = merge_list[mi].y >> 2;
            if (dx >= -16 && dx <= 16 && dy >= -16 && dy <= 16) {
                sad_cache.dx[sad_cache.n] = int8_t(dx);
                sad_cache.dy[sad_cache.n] = int8_t(dy);
                sad_cache.sad[sad_cache.n] = sady;
                ++sad_cache.n;
            }
        }
        if (sady < best_inter_sad_y) best_inter_sad_y = sady;
        if (!full_y || (sse + pen_m >= best_cost && sse >= best_skip_sse)) continue;
        const bool int_uv = ((merge_list[mi].x | merge_list[mi].y) & 7) == 0;
        const uint8_t *pu_src = pu, *pv_src = pv;
        int uv_str = 8;
        if (int_uv) {
            uv_str = ref.uv_stride;
            const int uv_off = (merge_list[mi].y >> 3) * uv_str + (merge_list[mi].x >> 3);
            pu_src = ref.u + uv_off;
            pv_src = ref.v + uv_off;
            sse += sse_plane_8x8_strided(src_u, pu_src, uv_str);
            if (sse + pen_m >= best_cost && sse >= best_skip_sse) continue;
            sse += sse_plane_8x8_strided(src_v, pv_src, uv_str);
        } else {
            hevc_inter_predict_chroma_epel(pu, ref.u, ref.uv_stride, merge_list[mi].x, merge_list[mi].y);
            sse += sse_plane_8x8_strided(src_u, pu_src, 8);
            if (sse + pen_m >= best_cost && sse >= best_skip_sse) continue;
            hevc_inter_predict_chroma_epel(pv, ref.v, ref.uv_stride, merge_list[mi].x, merge_list[mi].y);
            sse += sse_plane_8x8_strided(src_v, pv_src, 8);
        }
        const uint32_t cost = sse + pen_m;
        const bool upd_skip = (sse < best_skip_sse);
        if (upd_skip) {
            best_skip_sse = sse;
            best_merge_idx = mi;
            best_merge_sad_y = sady;
            if (!int_y) { __builtin_memcpy(best_m_py, py, 256); best_m_y_loaded = true; }
            else { best_m_y_loaded = false; }
            if (!int_uv) { __builtin_memcpy(best_m_pu, pu, 64); __builtin_memcpy(best_m_pv, pv, 64); best_m_uv_loaded = true; }
            else { best_m_uv_loaded = false; }
        }
        if (cost < best_cost) {
            best_cost = cost;
            out_merge_idx = mi;
            if (!int_y) { __builtin_memcpy(out.pixels, py, 256); out_y_loaded = true; }
            else { out_y_loaded = false; }
            if (!int_uv) { __builtin_memcpy(out.pixels + 256, pu, 64); __builtin_memcpy(out.pixels + 320, pv, 64); out_uv_loaded = true; }
            else { out_uv_loaded = false; }
            if (best_cost <= lam * 8u) break;
        }
    }
    out.cu_kind = cu_pskip;
    out.split_cu = 0;
    out.merge_idx = uint8_t(out_merge_idx);
    out.mvp_flag = 0;
    out.root_cbf = 0;
    out.mvd_x = 0; out.mvd_y = 0;
    set_motion_uniform(out.motion, merge_list[out_merge_idx].x, merge_list[out_merge_idx].y, 1, 1);
    out.part_mode = 0; out.merge_flag2 = 0; out.merge_idx2 = 0; out.mvp_flag2 = 0; out.mvd2_x = 0; out.mvd2_y = 0;
    __builtin_memset(out.cbf_y, 0, 16);
    for (int i = 0; i < 4; ++i) { out.cbf_u[i] = 0; out.cbf_v[i] = 0; out.split_tu[i] = 0; }
    if (!out_y_loaded) copy_ref_y_16x16(out.pixels, ref, merge_list[out_merge_idx]);
    if (!out_uv_loaded) copy_ref_uv_8x8(out.pixels + 256, out.pixels + 320, ref, merge_list[out_merge_idx]);
    if (best_cost <= lam * 18u) {
        finalize_ctu_edges(out);
        return;
    }

    // 2+3. Smart single-residual inter decision: run ME first (if skip not cheap), encode Merge+AMVP only when close!
    uint8_t amvp_py[256];
    bool has_amvp_py = false;
    {
        wait_me_hint_token(hint, hint_token);
        const uint32_t slam = sad_lambda[clamp_int(qp, 0, 51)];
        uint8_t pu[64], pv[64];
        uint32_t amvp_sad = 0;
        const Mv mv = search_qpel_mv(src_y, ref, amvp_list, qp, amvp_py, &has_amvp_py, &amvp_sad, merge_list, 4, hint, &sad_cache);
        const uint32_t b0 = approx_mvd_bits(mv.x - amvp_list[0].x, mv.y - amvp_list[0].y);
        const uint32_t b1 = approx_mvd_bits(mv.x - amvp_list[1].x, mv.y - amvp_list[1].y);
        const uint8_t mvp_idx = (b1 < b0) ? 1u : 0u;
        const uint32_t mvd_b = (mvp_idx == 0) ? b0 : b1;
        const bool same_as_merge = same_mv(mv, merge_list[best_merge_idx]);

        const uint32_t merge_sad = best_merge_sad_y;
        const uint32_t merge_score = merge_sad + slam * (4u + best_merge_idx);
        uint32_t amvp_score = 0xffffffffu;
        bool have_amvp = false;
        if (!(same_as_merge && 4u + best_merge_idx <= 5u + mvd_b)) {
            if (amvp_sad < best_inter_sad_y) best_inter_sad_y = amvp_sad;
            amvp_score = amvp_sad + slam * (5u + mvd_b);
            have_amvp = true;
        }

        const bool try_merge = (best_cost > lam * (23u + best_merge_idx)) &&
                               (!have_amvp || merge_score * 100u <= amvp_score * 105u);
        const bool try_amvp = have_amvp && (!try_merge || amvp_score * 100u <= merge_score * 105u);

        if (try_merge) {
            if (!best_m_y_loaded) {
                copy_ref_y_16x16(best_m_py, ref, merge_list[best_merge_idx]);
                best_m_y_loaded = true;
            }
            if (!best_m_uv_loaded) {
                copy_ref_uv_8x8(best_m_pu, best_m_pv, ref, merge_list[best_merge_idx]);
                best_m_uv_loaded = true;
            }
            int16_t yc[256], uc[64], vc[64];
            uint8_t cy[4], cu[4], cv[4], ry[256], ru[64], rv[64];
            uint32_t rbits = 0; bool any_nz = false;
            const uint32_t sse = encode_inter_residual(px, best_m_py, best_m_pu, best_m_pv, qp, math,
                                                       yc, uc, vc, cy, cu, cv, ry, ru, rv, rbits, any_nz);
            if (any_nz) {
                const uint32_t cost = sse + lam * (4u + best_merge_idx + rbits);
                if (cost < best_cost) {
                    best_cost = cost;
                    out.cu_kind = cu_pmerge; out.merge_idx = uint8_t(best_merge_idx);
                    out.mvp_flag = 0; out.root_cbf = 1; out.mvd_x = 0; out.mvd_y = 0;
                    set_motion_uniform(out.motion, merge_list[best_merge_idx].x, merge_list[best_merge_idx].y, 1, 0);
                    store_inter_cu_res(out, true, cy, cu, cv, yc, uc, vc, ry, ru, rv);
                }
            }
        }
        if (try_amvp) {
            if (!has_amvp_py) {
                hevc_inter_predict_luma_qpel(amvp_py, ref, mv.x, mv.y);
                has_amvp_py = true;
            }
            hevc_inter_predict_chroma_epel(pu, ref.u, ref.uv_stride, mv.x, mv.y);
            hevc_inter_predict_chroma_epel(pv, ref.v, ref.uv_stride, mv.x, mv.y);
            int16_t yc[256], uc[64], vc[64];
            uint8_t cy[4], cu[4], cv[4], ry[256], ru[64], rv[64];
            uint32_t rbits = 0, z_sse = 0; bool any_nz = false;
            const uint32_t sse = encode_inter_residual(px, amvp_py, pu, pv, qp, math,
                                                       yc, uc, vc, cy, cu, cv, ry, ru, rv, rbits, any_nz, &z_sse);
            const uint32_t cost_z = z_sse + lam * (5u + mvd_b + 1u);
            const uint32_t cost_r = any_nz ? (sse + lam * (5u + mvd_b + rbits)) : 0xffffffffu;
            const bool keep_res = cost_r < cost_z;
            const uint32_t cost = keep_res ? cost_r : cost_z;
            any_nz = keep_res;
            if (cost < best_cost) {
                best_cost = cost;
                out.cu_kind = cu_pamvp; out.merge_idx = 0;
                out.mvp_flag = mvp_idx; out.root_cbf = any_nz ? 1u : 0u;
                out.mvd_x = int16_t(mv.x - amvp_list[mvp_idx].x);
                out.mvd_y = int16_t(mv.y - amvp_list[mvp_idx].y);
                set_motion_uniform(out.motion, mv.x, mv.y, 1, 0);
                store_inter_cu_res(out, any_nz, cy, cu, cv, yc, uc, vc,
                                   any_nz ? ry : amvp_py, any_nz ? ru : pu, any_nz ? rv : pv);
            }
        }
    }


    // 3b. PART_2NxN and PART_Nx2N sub-CU partitions (outlined cold path)
    if (best_cost > lam * 24u && best_inter_sad_y > 640u) {
        if (!best_m_y_loaded && (out.cu_kind == cu_pskip || out.cu_kind == cu_pmerge))
            copy_ref_y_16x16(best_m_py, ref, merge_list[best_merge_idx]);
        eval_p_subpu_part(px, out, best_cost, ref, nb, qp, lam, math, hint, amvp_py, has_amvp_py, best_m_py);
    }

    // 4. 16x16 Intra fallback in P-slice (provably skipped if best_cost <= lam*20, Stage-1 SAD gated)
    if (best_cost > lam * 20u && best_inter_sad_y > 256u)
        try_intra_fallback_p(px, out, nb, qp, math, lam, best_inter_sad_y, best_cost);

    finalize_ctu_edges(out);
}

template<class Math>
void analyze_ctu_p(const CtuPixels &px, CtuRecord &out, const RefWindow &ref,
                   const CtuNeighbors &nb, int qp, const Math &math) {
    analyze_ctu_p(px, out, make_ref_view(ref), nb, qp, math);
}

}  // namespace hevcenc
