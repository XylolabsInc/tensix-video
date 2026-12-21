// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Freestanding VP9 Profile 0 shared structures, MV refs, MC/ME, LF edge, and tile writer.
 * Compatible with both C (hosted reference) and C++ (Tensix RV32 kernels). */
#ifndef VP9ENC_V3_TILE_H
#define VP9ENC_V3_TILE_H

#include <stdint.h>
#include <string.h>

#ifndef VP9ENC_NO_TILE_WRITER
#include "vp9enc_v3_tables.h"
#endif

/* Reuse Vp9V5Mv, Vp9V5SbMiMeta, Vp9V5SbSource, Vp9V5RefWindow, tile_col_bounds, and clamp/prec helpers from vp9enc_v5_tile.h?
 * Keep VP9 completely self-contained on top of vp9enc_tables.h, vp9enc_bool.h, vp9enc_math.h, vp9enc_v2_tables.h, vp9enc_v5_tables.h, vp9enc_v5_loop.h. */

enum {
    VP9V3_MAX_SB_COLS = 32,
    VP9V3_MAX_PAD_COLS = 256,
    VP9V3_REF_INTRA = 0,
    VP9V3_REF_LAST = 1,
    VP9V3_MODE_NEAREST = 10,
    VP9V3_MODE_NEAR = 11,
    VP9V3_MODE_ZERO = 12,
    VP9V3_MODE_NEW = 13,
    VP9V3_B8 = 0,
    VP9V3_B16 = 1,
    VP9V3_B32 = 2,
    VP9V3_B64 = 3,
    VP9V3_TX4 = 0,
    VP9V3_TX8 = 1,
    VP9V3_PART8_TH = 350,
};

/* 64-bit integer debt rate control state (64B aligned, identical to VP9). */
typedef struct __attribute__((aligned(64))) {
    int64_t debt;
    int64_t rem;
    uint32_t cur_qindex;
    uint32_t last_committed_tag;
    uint32_t pad[10];
} Vp9V3RateControl;

static inline void vp9v3_rc_init(Vp9V3RateControl *rc, uint32_t init_q)
{
    rc->debt = 0; rc->rem = 0;
    rc->cur_qindex = init_q < 4u ? 4u : (init_q > 255u ? 255u : init_q);
    rc->last_committed_tag = 0u;
    for (int i = 0; i < 10; ++i) rc->pad[i] = 0u;
}

static inline void vp9v3_rc_commit(
    Vp9V3RateControl *rc, uint32_t frame_tag, uint32_t committed_payload_bytes,
    uint64_t target_bit_s, uint32_t cadence_num, uint32_t cadence_den)
{
    if (target_bit_s == 0ULL || frame_tag == rc->last_committed_tag) return;
    int64_t num = rc->rem + (int64_t)target_bit_s * (int64_t)cadence_den;
    int64_t T = num / (int64_t)cadence_num;
    int64_t rem = num % (int64_t)cadence_num;
    int64_t debt = rc->debt + (int64_t)committed_payload_bytes * 8LL - T;
    int64_t max_debt = 8LL * T;
    if (debt > max_debt) debt = max_debt;
    if (debt < -max_debt) debt = -max_debt;
    int32_t next_q = (int32_t)rc->cur_qindex;
    if (debt > 2LL * T) next_q += 4;
    else if (debt < -2LL * T) next_q -= 4;
    if (next_q < 4) next_q = 4;
    if (next_q > 255) next_q = 255;
    rc->debt = debt; rc->rem = rem; rc->cur_qindex = (uint32_t)next_q; rc->last_committed_tag = frame_tag;
}

typedef struct {
    int16_t row;
    int16_t col;
} Vp9V3Mv;

/* 384 B per-SB MI metadata (64B aligned, fits in MI_SLOT_BYTES = 512 B). */
typedef struct __attribute__((aligned(64))) {
    uint8_t mode[64];
    uint8_t ref[64];
    int16_t mv_row[64];
    int16_t mv_col[64];
} Vp9V3SbMiMeta;

/* 20,480 B (20 * 1024 B) per-SB DRAM record: Page 0 = header + border pixels + MI/block meta,
 * Pages 1..12 = levels, Pages 13..18 = recon, Page 19 = LF sync. */
typedef struct __attribute__((aligned(64))) {
    /* Page 0 (bytes 0..1023) */
    uint32_t ready;
    uint32_t sby;
    uint32_t sbx;
    uint32_t pad_hdr[13];           /* 64 B */
    uint8_t bottom_y[64];           /* 64 B (offset 64) */
    uint8_t bottom_u[32];           /* 32 B */
    uint8_t bottom_v[32];           /* 32 B */
    uint8_t right_y[64];            /* 64 B (offset 192) */
    uint8_t right_u[32];            /* 32 B */
    uint8_t right_v[32];            /* 32 B */
    Vp9V3SbMiMeta mi;               /* 384 B (offset 320, 64B aligned) */
    uint8_t bsize[64];              /* 64 B (offset 704): VP9V3_B8/B16/B32/B64 */
    uint8_t skip[64];               /* 64 B (offset 768) */
    uint8_t tx_size[64];            /* 64 B (offset 832): VP9V3_TX4/TX8 */
    uint8_t uv_mode[64];            /* 64 B (offset 896) */
    uint8_t pad_p0[64];             /* 64 B (offset 960 -> 1024 B) */
    /* Pages 1..12 (bytes 1024..13311) */
    int16_t levels_y[8][8][64];     /* 8192 B (offset 1024) */
    int16_t levels_u[4][4][64];     /* 2048 B (offset 9216): 8x8 or 4x 4x4 packed */
    int16_t levels_v[4][4][64];     /* 2048 B (offset 11264) */
    /* Pages 13..18 (bytes 13312..19455) */
    uint8_t recon_y[64 * 64];       /* 4096 B (offset 13312) */
    uint8_t recon_u[32 * 32];       /* 1024 B (offset 17408) */
    uint8_t recon_v[32 * 32];       /* 1024 B (offset 18432) */
    /* Page 19 (bytes 19456..20479) */
    uint8_t lf_page[1024];          /* 1024 B (offset 19456) */
} Vp9V3SbRecord;

typedef struct __attribute__((aligned(64))) {
    uint8_t y[64 * 64];
    uint8_t u[32 * 32];
    uint8_t v[32 * 32];
} Vp9V3SbSource;

/* Padded ref window around one 64x64 SB: Y [-19..+84] (104x104), UV [-11..+44] (56x56). */
typedef struct __attribute__((aligned(64))) {
    uint8_t y[104 * 104];
    uint8_t u[56 * 56];
    uint8_t v[56 * 56];
} Vp9V3RefWindow;

/* Multi-tile column partition (VP9 §6.2.15, up to 4 tile cols on 720p/1080p, 1 on CIF). */
static inline unsigned vp9v3_log2_tile_cols(unsigned sb_cols)
{
    unsigned min_l2 = 0u, max_l2 = 0u;
    while ((64u << min_l2) < sb_cols) ++min_l2;
    while ((sb_cols >> (max_l2 + 1u)) >= 4u) ++max_l2;
    unsigned want = (sb_cols >= 16u) ? 2u : (sb_cols >= 8u) ? 1u : 0u;
    if (want < min_l2) want = min_l2;
    if (want > max_l2) want = max_l2;
    return want;
}

static inline void vp9v3_tile_col_bounds(unsigned sb_cols, unsigned l2tc, unsigned tc,
                                         unsigned *sb_x0, unsigned *sb_x1)
{
    unsigned shift = l2tc;
    *sb_x0 = (tc * sb_cols) >> shift;
    *sb_x1 = ((tc + 1u) * sb_cols) >> shift;
}

static inline unsigned vp9v3_mode_tx_type(unsigned mode)
{
    if (mode == 1u) return 1u; /* V_PRED -> ADST_DCT */
    if (mode == 2u) return 2u; /* H_PRED -> DCT_ADST */
    if (mode == 9u) return 3u; /* TM_PRED -> ADST_ADST */
    return 0u;                 /* DC_PRED / inter -> DCT_DCT */
}

static inline int32_t vp9v3_clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline Vp9V3Mv vp9v3_clamp_mv(unsigned mi_rows, unsigned mi_cols,
                                     unsigned r, unsigned c, unsigned bh_mi, unsigned bw_mi,
                                     Vp9V3Mv mv, int border_q3)
{
    int min_r = -((int)((r + bh_mi) * 8u) * 8 + border_q3);
    int max_r = ((int)((mi_rows - r) * 8u) * 8 + border_q3);
    int min_c = -((int)((c + bw_mi) * 8u) * 8 + border_q3);
    int max_c = ((int)((mi_cols - c) * 8u) * 8 + border_q3);
    Vp9V3Mv out;
    out.row = (int16_t)vp9v3_clamp_i32(mv.row, min_r, max_r);
    out.col = (int16_t)vp9v3_clamp_i32(mv.col, min_c, max_c);
    return out;
}

static inline Vp9V3Mv vp9v3_best_prec(unsigned mi_rows, unsigned mi_cols,
                                      unsigned r, unsigned c, unsigned bh_mi, unsigned bw_mi,
                                      int allow_hp, Vp9V3Mv mv)
{
    Vp9V3Mv out = vp9v3_clamp_mv(mi_rows, mi_cols, r, c, bh_mi, bw_mi, mv, 128);
    if (!allow_hp || (out.row <= -64 || out.row >= 64 || out.col <= -64 || out.col >= 64)) {
        out.row = (int16_t)((out.row / 2) * 2);
        out.col = (int16_t)((out.col / 2) * 2);
    }
    return out;
}

/* VP9 Section 6.5.1 exact mv_ref_blocks offsets for 8x8, 16x16, 32x32, 64x64. */
static const int8_t vp9v3_mv_off[4][8][2] = {
    {{-1,0},{0,-1},{-1,-1},{-2,0},{0,-2},{-2,-1},{-1,-2},{-2,-2}},   /* 8x8 */
    {{-1,0},{0,-1},{-1,1},{1,-1},{-1,-1},{-3,0},{0,-3},{-3,-3}},     /* 16x16 */
    {{-1,1},{1,-1},{-1,2},{2,-1},{-1,-1},{-3,0},{0,-3},{-3,-3}},     /* 32x32 */
    {{-1,3},{3,-1},{-1,4},{4,-1},{-1,-1},{-1,0},{0,-1},{-1,6}}       /* 64x64 */
};

/* Worker-side exact MV candidate finder using current SB + above/left/above-left/prev SB MI metas. */
static __attribute__((noinline, unused, optimize("O2"))) unsigned vp9v3_find_mv_cands_sb(
    const Vp9V3SbMiMeta *cur_mi, const Vp9V3SbMiMeta *above_mi,
    const Vp9V3SbMiMeta *left_mi, const Vp9V3SbMiMeta *above_left_mi,
    const Vp9V3SbMiMeta *prev_mi, int use_prev_mvs, int allow_hp,
    unsigned mi_rows, unsigned mi_cols, unsigned t_sbx0, unsigned t_sbx1,
    unsigned sb_x, unsigned sb_y,
    unsigned bx_mi, unsigned by_mi, unsigned bw_mi, unsigned bh_mi,
    Vp9V3Mv out_base[2])
{
    static const uint8_t mode_weight[14] = {9,9,9,9,9,9,9,9,9,9,0,0,3,1};
    static const uint8_t inter_ctx[19] = {2,3,4,1,3,0,0,0,0,5,5,0,5,0,0,0,0,0,6};
    unsigned oi = (bw_mi == 1u) ? 0u : (bw_mi == 2u) ? 1u : (bw_mi == 4u) ? 2u : 3u;
    const int8_t (*offs)[2] = vp9v3_mv_off[oi];
    int t_c0 = (int)(t_sbx0 * 8u);
    int t_c1 = (int)(t_sbx1 * 8u < mi_cols ? t_sbx1 * 8u : mi_cols);
    int gr = (int)(sb_y * 8u + by_mi), gc = (int)(sb_x * 8u + bx_mi);
    Vp9V3Mv list[2] = {{0, 0}, {0, 0}};
    unsigned count = 0u, mode_sum = 0u;

    for (int i = 0; i < 8; ++i) {
        int nr = gr + offs[i][0], nc = gc + offs[i][1];
        if (nr < 0 || nc < t_c0 || nr >= (int)mi_rows || nc >= t_c1) continue;
        int lr = nr - (int)(sb_y * 8u), lc = nc - (int)(sb_x * 8u);
        const Vp9V3SbMiMeta *src = 0;
        int fr = lr, fc = lc;
        if (lr >= 0 && lc >= 0) { src = cur_mi; }
        else if (lr < 0 && lc >= 0) { src = above_mi; fr = lr + 8; }
        else if (lr >= 0 && lc < 0) { src = left_mi; fc = lc + 8; }
        else { src = above_left_mi; fr = lr + 8; fc = lc + 8; }
        if (!src || fr < 0 || fr >= 8 || fc < 0 || fc >= 8) continue;
        unsigned idx = (unsigned)fr * 8u + (unsigned)fc;
        if (i < 2) mode_sum += mode_weight[src->mode[idx]];
        if (src->ref[idx] == VP9V3_REF_LAST && count < 2u) {
            Vp9V3Mv nmv = { src->mv_row[idx], src->mv_col[idx] };
            if (count == 0u || list[0].row != nmv.row || list[0].col != nmv.col) {
                list[count++] = nmv;
                if (i >= 1 && count == 2u) break;
            }
        }
    }
    if (use_prev_mvs && prev_mi && count < 2u) {
        unsigned idx = by_mi * 8u + bx_mi;
        if (prev_mi->ref[idx] == VP9V3_REF_LAST) {
            Vp9V3Mv pmv = { prev_mi->mv_row[idx], prev_mi->mv_col[idx] };
            if (count == 0u || list[0].row != pmv.row || list[0].col != pmv.col)
                list[count++] = pmv;
        }
    }
    for (unsigned i = 0u; i < 2u; ++i) {
        out_base[i] = vp9v3_best_prec(mi_rows, mi_cols, (unsigned)gr, (unsigned)gc, bh_mi, bw_mi, allow_hp, list[i]);
    }
    return inter_ctx[mode_sum];
}

/* ==================== WORKER MC / ME / LF HELPERS ==================== */
#ifndef VP9ENC_NO_MC_ME

static inline uint32_t vp9v3_est_mv_comp_bits(int diff, int allow_hp)
{
    if (diff == 0) return 0u;
    uint32_t mag = (uint32_t)(diff < 0 ? -diff : diff);
    uint32_t m = (mag - 1u) >> 3;
    uint32_t hb = allow_hp ? 1u : 0u;
    if (m < 2u) return 5u + hb;
    return 6u + hb + 2u * (31u - (uint32_t)__builtin_clz(m));
}

static inline uint32_t vp9v3_est_mv_diff_bits(Vp9V3Mv mv, Vp9V3Mv pred, int allow_hp)
{
    return 2u + vp9v3_est_mv_comp_bits(mv.row - pred.row, allow_hp)
              + vp9v3_est_mv_comp_bits(mv.col - pred.col, allow_hp);
}

static inline uint8_t vp9v3_clip_s7(int s)
{
    int v = (s + 64) >> 7;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

static inline uint8_t vp9v3_tap8_f8(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7) {
    return vp9v3_clip_s7(78 * (a3 + a4) - 19 * (a2 + a5) + 6 * (a1 + a6) - (a0 + a7));
}
static inline uint8_t vp9v3_tap8_f4(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7) {
    return vp9v3_clip_s7(((a1 + a6) << 2) - (a0 + a7) - (a2 << 4) + 112 * a3 + 37 * a4 - 11 * a5);
}
static inline uint8_t vp9v3_tap8_f12(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7) {
    return vp9v3_clip_s7(((a1 + a6) << 2) - (a0 + a7) - (a5 << 4) + 112 * a4 + 37 * a3 - 11 * a2);
}

#if defined(VP9ENC_BRISC_WRITER) || defined(VP9ENC_NO_WPP_LF)
#define VP9V3_ME_OPT optimize("O2")
#else
#define VP9V3_ME_OPT optimize("Os")
#endif

static __attribute__((noinline, VP9V3_ME_OPT)) void vp9v3_mc_h_block(
    uint8_t *dst, const uint8_t *src, unsigned src_stride, unsigned W, unsigned H, int fx)
{
#ifdef VP9ENC_NO_WPP_LF
    if (fx == 8) {
        for (unsigned r = 0u; r < H; ++r) {
            const uint8_t *sr = src + r * src_stride;
            uint8_t *dr = dst + r * W;
            int a0 = sr[0], a1 = sr[1], a2 = sr[2], a3 = sr[3], a4 = sr[4], a5 = sr[5], a6 = sr[6];
            for (unsigned c = 0u; c < W; c += 4u) {
                int a7 = sr[c + 7u];
                dr[c + 0u] = vp9v3_tap8_f8(a0, a1, a2, a3, a4, a5, a6, a7);
                a0 = sr[c + 8u];
                dr[c + 1u] = vp9v3_tap8_f8(a1, a2, a3, a4, a5, a6, a7, a0);
                a1 = sr[c + 9u];
                dr[c + 2u] = vp9v3_tap8_f8(a2, a3, a4, a5, a6, a7, a0, a1);
                a2 = sr[c + 10u];
                dr[c + 3u] = vp9v3_tap8_f8(a3, a4, a5, a6, a7, a0, a1, a2);
                int n0 = a4, n1 = a5, n2 = a6, n3 = a7, n4 = a0, n5 = a1, n6 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4; a5 = n5; a6 = n6;
            }
        }
        return;
    }
    if (fx == 4) {
        for (unsigned r = 0u; r < H; ++r) {
            const uint8_t *sr = src + r * src_stride;
            uint8_t *dr = dst + r * W;
            int a0 = sr[0], a1 = sr[1], a2 = sr[2], a3 = sr[3], a4 = sr[4], a5 = sr[5], a6 = sr[6];
            for (unsigned c = 0u; c < W; c += 4u) {
                int a7 = sr[c + 7u];
                dr[c + 0u] = vp9v3_tap8_f4(a0, a1, a2, a3, a4, a5, a6, a7);
                a0 = sr[c + 8u];
                dr[c + 1u] = vp9v3_tap8_f4(a1, a2, a3, a4, a5, a6, a7, a0);
                a1 = sr[c + 9u];
                dr[c + 2u] = vp9v3_tap8_f4(a2, a3, a4, a5, a6, a7, a0, a1);
                a2 = sr[c + 10u];
                dr[c + 3u] = vp9v3_tap8_f4(a3, a4, a5, a6, a7, a0, a1, a2);
                int n0 = a4, n1 = a5, n2 = a6, n3 = a7, n4 = a0, n5 = a1, n6 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4; a5 = n5; a6 = n6;
            }
        }
        return;
    }
    if (fx == 12) {
        for (unsigned r = 0u; r < H; ++r) {
            const uint8_t *sr = src + r * src_stride;
            uint8_t *dr = dst + r * W;
            int a0 = sr[0], a1 = sr[1], a2 = sr[2], a3 = sr[3], a4 = sr[4], a5 = sr[5], a6 = sr[6];
            for (unsigned c = 0u; c < W; c += 4u) {
                int a7 = sr[c + 7u];
                dr[c + 0u] = vp9v3_tap8_f12(a0, a1, a2, a3, a4, a5, a6, a7);
                a0 = sr[c + 8u];
                dr[c + 1u] = vp9v3_tap8_f12(a1, a2, a3, a4, a5, a6, a7, a0);
                a1 = sr[c + 9u];
                dr[c + 2u] = vp9v3_tap8_f12(a2, a3, a4, a5, a6, a7, a0, a1);
                a2 = sr[c + 10u];
                dr[c + 3u] = vp9v3_tap8_f12(a3, a4, a5, a6, a7, a0, a1, a2);
                int n0 = a4, n1 = a5, n2 = a6, n3 = a7, n4 = a0, n5 = a1, n6 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4; a5 = n5; a6 = n6;
            }
        }
        return;
    }
#else
    if (fx == 8) {
        for (unsigned r = 0u; r < H; ++r) {
            const uint8_t *sr = src + r * src_stride;
            uint8_t *dr = dst + r * W;
            int a0 = sr[0], a1 = sr[1], a2 = sr[2], a3 = sr[3], a4 = sr[4], a5 = sr[5], a6 = sr[6];
            for (unsigned c = 0u; c < W; c += 2u) {
                int a7 = sr[c + 7u];
                dr[c + 0u] = vp9v3_tap8_f8(a0, a1, a2, a3, a4, a5, a6, a7);
                a0 = sr[c + 8u];
                dr[c + 1u] = vp9v3_tap8_f8(a1, a2, a3, a4, a5, a6, a7, a0);
                int n6 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = a6; a5 = a7; a6 = n6;
            }
        }
        return;
    }
#endif
    const int16_t *tx = vp9enc_v5_subpel_taps[fx];
    int t0 = tx[0], t1 = tx[1], t2 = tx[2], t3 = tx[3], t4 = tx[4], t5 = tx[5], t6 = tx[6], t7 = tx[7];
    for (unsigned r = 0u; r < H; ++r) {
        const uint8_t *sr = src + r * src_stride;
        uint8_t *dr = dst + r * W;
        int a0 = sr[0], a1 = sr[1], a2 = sr[2], a3 = sr[3], a4 = sr[4], a5 = sr[5], a6 = sr[6];
        for (unsigned c = 0u; c < W; ++c) {
            int a7 = sr[c + 7u];
            int s = a0 * t0 + a1 * t1 + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5 + a6 * t6 + a7 * t7;
            dr[c] = vp9v3_clip_s7(s);
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6; a6 = a7;
        }
    }
}

static __attribute__((noinline, VP9V3_ME_OPT)) void vp9v3_mc_v_block(
    uint8_t *dst, const uint8_t *src, unsigned src_stride, unsigned W, unsigned H, int fy)
{
#ifdef VP9ENC_NO_WPP_LF
    if (fy == 8) {
        for (unsigned c = 0u; c < W; ++c) {
            const uint8_t *p = src + c;
            int a0 = p[0], a1 = p[src_stride], a2 = p[2u * src_stride], a3 = p[3u * src_stride];
            int a4 = p[4u * src_stride], a5 = p[5u * src_stride], a6 = p[6u * src_stride];
            const uint8_t *np = p + 7u * src_stride;
            uint8_t *dp = dst + c;
            for (unsigned r = 0u; r < H; r += 4u) {
                int a7 = *np; np += src_stride;
                *dp = vp9v3_tap8_f8(a0, a1, a2, a3, a4, a5, a6, a7); dp += W;
                a0 = *np; np += src_stride;
                *dp = vp9v3_tap8_f8(a1, a2, a3, a4, a5, a6, a7, a0); dp += W;
                a1 = *np; np += src_stride;
                *dp = vp9v3_tap8_f8(a2, a3, a4, a5, a6, a7, a0, a1); dp += W;
                a2 = *np; np += src_stride;
                *dp = vp9v3_tap8_f8(a3, a4, a5, a6, a7, a0, a1, a2); dp += W;
                int n0 = a4, n1 = a5, n2 = a6, n3 = a7, n4 = a0, n5 = a1, n6 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4; a5 = n5; a6 = n6;
            }
        }
        return;
    }
    if (fy == 4) {
        for (unsigned c = 0u; c < W; ++c) {
            const uint8_t *p = src + c;
            int a0 = p[0], a1 = p[src_stride], a2 = p[2u * src_stride], a3 = p[3u * src_stride];
            int a4 = p[4u * src_stride], a5 = p[5u * src_stride], a6 = p[6u * src_stride];
            const uint8_t *np = p + 7u * src_stride;
            uint8_t *dp = dst + c;
            for (unsigned r = 0u; r < H; r += 4u) {
                int a7 = *np; np += src_stride;
                *dp = vp9v3_tap8_f4(a0, a1, a2, a3, a4, a5, a6, a7); dp += W;
                a0 = *np; np += src_stride;
                *dp = vp9v3_tap8_f4(a1, a2, a3, a4, a5, a6, a7, a0); dp += W;
                a1 = *np; np += src_stride;
                *dp = vp9v3_tap8_f4(a2, a3, a4, a5, a6, a7, a0, a1); dp += W;
                a2 = *np; np += src_stride;
                *dp = vp9v3_tap8_f4(a3, a4, a5, a6, a7, a0, a1, a2); dp += W;
                int n0 = a4, n1 = a5, n2 = a6, n3 = a7, n4 = a0, n5 = a1, n6 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4; a5 = n5; a6 = n6;
            }
        }
        return;
    }
    if (fy == 12) {
        for (unsigned c = 0u; c < W; ++c) {
            const uint8_t *p = src + c;
            int a0 = p[0], a1 = p[src_stride], a2 = p[2u * src_stride], a3 = p[3u * src_stride];
            int a4 = p[4u * src_stride], a5 = p[5u * src_stride], a6 = p[6u * src_stride];
            const uint8_t *np = p + 7u * src_stride;
            uint8_t *dp = dst + c;
            for (unsigned r = 0u; r < H; r += 4u) {
                int a7 = *np; np += src_stride;
                *dp = vp9v3_tap8_f12(a0, a1, a2, a3, a4, a5, a6, a7); dp += W;
                a0 = *np; np += src_stride;
                *dp = vp9v3_tap8_f12(a1, a2, a3, a4, a5, a6, a7, a0); dp += W;
                a1 = *np; np += src_stride;
                *dp = vp9v3_tap8_f12(a2, a3, a4, a5, a6, a7, a0, a1); dp += W;
                a2 = *np; np += src_stride;
                *dp = vp9v3_tap8_f12(a3, a4, a5, a6, a7, a0, a1, a2); dp += W;
                int n0 = a4, n1 = a5, n2 = a6, n3 = a7, n4 = a0, n5 = a1, n6 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4; a5 = n5; a6 = n6;
            }
        }
        return;
    }
#else
    if (fy == 8) {
        for (unsigned c = 0u; c < W; ++c) {
            const uint8_t *p = src + c;
            int a0 = p[0], a1 = p[src_stride], a2 = p[2u * src_stride], a3 = p[3u * src_stride];
            int a4 = p[4u * src_stride], a5 = p[5u * src_stride], a6 = p[6u * src_stride];
            const uint8_t *np = p + 7u * src_stride;
            uint8_t *dp = dst + c;
            for (unsigned r = 0u; r < H; r += 2u) {
                int a7 = *np; np += src_stride;
                *dp = vp9v3_tap8_f8(a0, a1, a2, a3, a4, a5, a6, a7); dp += W;
                a0 = *np; np += src_stride;
                *dp = vp9v3_tap8_f8(a1, a2, a3, a4, a5, a6, a7, a0); dp += W;
                int n6 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = a6; a5 = a7; a6 = n6;
            }
        }
        return;
    }
#endif
    const int16_t *ty = vp9enc_v5_subpel_taps[fy];
    int u0 = ty[0], u1 = ty[1], u2 = ty[2], u3 = ty[3], u4 = ty[4], u5 = ty[5], u6 = ty[6], u7 = ty[7];
    for (unsigned c = 0u; c < W; ++c) {
        const uint8_t *p = src + c;
        int a0 = p[0], a1 = p[src_stride], a2 = p[2u * src_stride], a3 = p[3u * src_stride];
        int a4 = p[4u * src_stride], a5 = p[5u * src_stride], a6 = p[6u * src_stride];
        const uint8_t *np = p + 7u * src_stride;
        uint8_t *dp = dst + c;
        for (unsigned r = 0u; r < H; ++r) {
            int a7 = *np; np += src_stride;
            int s = a0 * u0 + a1 * u1 + a2 * u2 + a3 * u3 + a4 * u4 + a5 * u5 + a6 * u6 + a7 * u7;
            *dp = vp9v3_clip_s7(s); dp += W;
            a0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6; a6 = a7;
        }
    }
}

/* Exact VP9 8-tap regular MC for arbitrary WxH block inside padded ref window (Y: 104x104 off=19, UV: 56x56 off=11). */
static __attribute__((noinline, VP9V3_ME_OPT)) void vp9v3_mc_win_core(
    uint8_t *dst, unsigned W, unsigned H, const uint8_t *win, unsigned win_stride,
    int bx, int by, int fx, int fy, uint8_t *im)
{
    if (fx == 0 && fy == 0) {
        for (unsigned r = 0u; r < H; ++r) {
            memcpy(dst + r * W, win + (unsigned)(by + (int)r) * win_stride + (unsigned)bx, W);
        }
        return;
    }
    if (fy == 0) {
        vp9v3_mc_h_block(dst, win + (unsigned)by * win_stride + (unsigned)(bx - 3), win_stride, W, H, fx);
        return;
    }
    if (fx == 0) {
        vp9v3_mc_v_block(dst, win + (unsigned)(by - 3) * win_stride + (unsigned)bx, win_stride, W, H, fy);
        return;
    }
    vp9v3_mc_h_block(im, win + (unsigned)(by - 3) * win_stride + (unsigned)(bx - 3), win_stride, W, H + 7u, fx);
    vp9v3_mc_v_block(dst, im, W, W, H, fy);
}

static inline void vp9v3_mc_luma_win(
    uint8_t *dst, unsigned W, unsigned H, const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, int mv_row_q3, int mv_col_q3, uint8_t *im)
{
    int dy = mv_row_q3 >> 3, fy = (mv_row_q3 & 7) << 1;
    int dx = mv_col_q3 >> 3, fx = (mv_col_q3 & 7) << 1;
    vp9v3_mc_win_core(dst, W, H, ref_y, 104u, (int)lx0 + 19 + dx, (int)ly0 + 19 + dy, fx, fy, im);
}

static inline void vp9v3_mc_chroma_win(
    uint8_t *dst, unsigned W, unsigned H, const uint8_t ref_c[56 * 56],
    unsigned clx0, unsigned cly0, int mv_row_q3, int mv_col_q3, uint8_t *im)
{
    int dy = mv_row_q3 >> 4, fy = mv_row_q3 & 15;
    int dx = mv_col_q3 >> 4, fx = mv_col_q3 & 15;
    vp9v3_mc_win_core(dst, W, H, ref_c, 56u, (int)clx0 + 11 + dx, (int)cly0 + 11 + dy, fx, fy, im);
}

static inline uint32_t vp9v3_iabs(int d) {
    int m = d >> 31;
    return (uint32_t)((d ^ m) - m);
}

static __attribute__((noinline, VP9V3_ME_OPT)) uint32_t vp9v3_sad_int_win(
    const uint8_t src_y[64 * 64], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, unsigned lw, unsigned lh, int dy, int dx, uint32_t limit = ~0u)
{
    uint32_t sad = 0u;
    int by = (int)ly0 + 19 + dy, bx = (int)lx0 + 19 + dx;
    for (unsigned r = 0u; r < lh; ++r) {
        const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
        const uint8_t *p = ref_y + (by + (int)r) * 104 + bx;
        for (unsigned c = 0u; c < lw; c += 4u) {
            sad += vp9v3_iabs((int)s[c + 0u] - (int)p[c + 0u])
                 + vp9v3_iabs((int)s[c + 1u] - (int)p[c + 1u])
                 + vp9v3_iabs((int)s[c + 2u] - (int)p[c + 2u])
                 + vp9v3_iabs((int)s[c + 3u] - (int)p[c + 3u]);
        }
        if (sad >= limit) return sad;
    }
    return sad;
}

static __attribute__((noinline, VP9V3_ME_OPT)) uint32_t vp9v3_sad_bilin_win(
    const uint8_t src_y[64 * 64], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, unsigned lw, unsigned lh, int mv_r, int mv_c, uint32_t limit = ~0u)
{
    int dy = mv_r >> 3, fy = mv_r & 7;
    int dx = mv_c >> 3, fx = mv_c & 7;
    if (!fx && !fy) return vp9v3_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, dy, dx, limit);
    int by = (int)ly0 + 19 + dy, bx = (int)lx0 + 19 + dx;
    uint32_t sad = 0u;
    if (((fx | fy) & 1) == 0) {
        const int qx = fx >> 1, qy = fy >> 1;
        if (qy == 0) {
            if (qx == 2) {
                for (unsigned r = 0u; r < lh; ++r) {
                    const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                    const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx;
                    int v0 = r0[0];
                    for (unsigned c = 0u; c < lw; c += 4u) {
                        int v1 = r0[c + 1u], v2 = r0[c + 2u], v3 = r0[c + 3u], v4 = r0[c + 4u];
                        sad += vp9v3_iabs((int)s[c + 0u] - ((v0 + v1 + 1) >> 1))
                             + vp9v3_iabs((int)s[c + 1u] - ((v1 + v2 + 1) >> 1))
                             + vp9v3_iabs((int)s[c + 2u] - ((v2 + v3 + 1) >> 1))
                             + vp9v3_iabs((int)s[c + 3u] - ((v3 + v4 + 1) >> 1));
                        v0 = v4;
                    }
                    if (sad >= limit) return sad;
                }
            } else {
#if defined(VP9ENC_NO_WPP_LF) || defined(VP9ENC_BRISC_WRITER)
                if (qx == 1) {
                    for (unsigned r = 0u; r < lh; ++r) {
                        const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                        const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx;
                        int v0 = r0[0];
                        for (unsigned c = 0u; c < lw; c += 4u) {
                            int v1 = r0[c + 1u], v2 = r0[c + 2u], v3 = r0[c + 3u], v4 = r0[c + 4u];
                            sad += vp9v3_iabs((int)s[c + 0u] - (((v0 << 1) + v0 + v1 + 2) >> 2))
                                 + vp9v3_iabs((int)s[c + 1u] - (((v1 << 1) + v1 + v2 + 2) >> 2))
                                 + vp9v3_iabs((int)s[c + 2u] - (((v2 << 1) + v2 + v3 + 2) >> 2))
                                 + vp9v3_iabs((int)s[c + 3u] - (((v3 << 1) + v3 + v4 + 2) >> 2));
                            v0 = v4;
                        }
                        if (sad >= limit) return sad;
                    }
                } else {
                    for (unsigned r = 0u; r < lh; ++r) {
                        const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                        const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx;
                        int v0 = r0[0];
                        for (unsigned c = 0u; c < lw; c += 4u) {
                            int v1 = r0[c + 1u], v2 = r0[c + 2u], v3 = r0[c + 3u], v4 = r0[c + 4u];
                            sad += vp9v3_iabs((int)s[c + 0u] - (((v1 << 1) + v1 + v0 + 2) >> 2))
                                 + vp9v3_iabs((int)s[c + 1u] - (((v2 << 1) + v2 + v1 + 2) >> 2))
                                 + vp9v3_iabs((int)s[c + 2u] - (((v3 << 1) + v3 + v2 + 2) >> 2))
                                 + vp9v3_iabs((int)s[c + 3u] - (((v4 << 1) + v4 + v3 + 2) >> 2));
                            v0 = v4;
                        }
                        if (sad >= limit) return sad;
                    }
                }
#else
                const int qx3 = (qx == 3);
                for (unsigned r = 0u; r < lh; ++r) {
                    const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                    const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx;
                    int v0 = r0[0];
                    for (unsigned c = 0u; c < lw; c += 2u) {
                        int v1 = r0[c + 1u], v2 = r0[c + 2u];
                        int p0 = ((qx3 ? v1 : v0) << 1) + v0 + v1 + 2;
                        int p1 = ((qx3 ? v2 : v1) << 1) + v1 + v2 + 2;
                        sad += vp9v3_iabs((int)s[c + 0u] - (p0 >> 2))
                             + vp9v3_iabs((int)s[c + 1u] - (p1 >> 2));
                        v0 = v2;
                    }
                    if (sad >= limit) return sad;
                }
#endif
            }
            return sad;
        }
        if (qx == 0) {
            if (qy == 2) {
                for (unsigned r = 0u; r < lh; ++r) {
                    const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                    const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx, *r1 = r0 + 104;
                    for (unsigned c = 0u; c < lw; c += 4u) {
                        sad += vp9v3_iabs((int)s[c + 0u] - (((int)r0[c + 0u] + (int)r1[c + 0u] + 1) >> 1))
                             + vp9v3_iabs((int)s[c + 1u] - (((int)r0[c + 1u] + (int)r1[c + 1u] + 1) >> 1))
                             + vp9v3_iabs((int)s[c + 2u] - (((int)r0[c + 2u] + (int)r1[c + 2u] + 1) >> 1))
                             + vp9v3_iabs((int)s[c + 3u] - (((int)r0[c + 3u] + (int)r1[c + 3u] + 1) >> 1));
                    }
                    if (sad >= limit) return sad;
                }
            } else {
                const int sw = (qy == 3) ? 1 : 0;
                for (unsigned r = 0u; r < lh; ++r) {
                    const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                    const uint8_t *ra = ref_y + (by + (int)r + sw) * 104 + bx;
                    const uint8_t *rb = ref_y + (by + (int)r + (1 - sw)) * 104 + bx;
                    for (unsigned c = 0u; c < lw; c += 4u) {
                        int a0 = ra[c + 0u], a1 = ra[c + 1u], a2 = ra[c + 2u], a3 = ra[c + 3u];
                        sad += vp9v3_iabs((int)s[c + 0u] - (((a0 << 1) + a0 + (int)rb[c + 0u] + 2) >> 2))
                             + vp9v3_iabs((int)s[c + 1u] - (((a1 << 1) + a1 + (int)rb[c + 1u] + 2) >> 2))
                             + vp9v3_iabs((int)s[c + 2u] - (((a2 << 1) + a2 + (int)rb[c + 2u] + 2) >> 2))
                             + vp9v3_iabs((int)s[c + 3u] - (((a3 << 1) + a3 + (int)rb[c + 3u] + 2) >> 2));
                    }
                    if (sad >= limit) return sad;
                }
            }
            return sad;
        }
        if (qx == 2 && qy == 2) {
            for (unsigned r = 0u; r < lh; ++r) {
                const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx, *r1 = r0 + 104;
                int c0 = (int)r0[0] + (int)r1[0];
                for (unsigned c = 0u; c < lw; c += 4u) {
                    int c1 = (int)r0[c + 1u] + (int)r1[c + 1u];
                    int c2 = (int)r0[c + 2u] + (int)r1[c + 2u];
                    int c3 = (int)r0[c + 3u] + (int)r1[c + 3u];
                    int c4 = (int)r0[c + 4u] + (int)r1[c + 4u];
                    sad += vp9v3_iabs((int)s[c + 0u] - ((c0 + c1 + 2) >> 2))
                         + vp9v3_iabs((int)s[c + 1u] - ((c1 + c2 + 2) >> 2))
                         + vp9v3_iabs((int)s[c + 2u] - ((c2 + c3 + 2) >> 2))
                         + vp9v3_iabs((int)s[c + 3u] - ((c3 + c4 + 2) >> 2));
                    c0 = c4;
                }
                if (sad >= limit) return sad;
            }
            return sad;
        }
        if (qx == 2) {
            const int sw = (qy == 3) ? 1 : 0;
            for (unsigned r = 0u; r < lh; ++r) {
                const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                const uint8_t *ra = ref_y + (by + (int)r + sw) * 104 + bx;
                const uint8_t *rb = ref_y + (by + (int)r + (1 - sw)) * 104 + bx;
                int t0 = ((int)ra[0] << 1) + (int)ra[0] + (int)rb[0];
                for (unsigned c = 0u; c < lw; c += 4u) {
                    int a1 = ra[c + 1u], a2 = ra[c + 2u], a3 = ra[c + 3u], a4 = ra[c + 4u];
                    int t1 = (a1 << 1) + a1 + (int)rb[c + 1u];
                    int t2 = (a2 << 1) + a2 + (int)rb[c + 2u];
                    int t3 = (a3 << 1) + a3 + (int)rb[c + 3u];
                    int t4 = (a4 << 1) + a4 + (int)rb[c + 4u];
                    sad += vp9v3_iabs((int)s[c + 0u] - ((t0 + t1 + 4) >> 3))
                         + vp9v3_iabs((int)s[c + 1u] - ((t1 + t2 + 4) >> 3))
                         + vp9v3_iabs((int)s[c + 2u] - ((t2 + t3 + 4) >> 3))
                         + vp9v3_iabs((int)s[c + 3u] - ((t3 + t4 + 4) >> 3));
                    t0 = t4;
                }
                if (sad >= limit) return sad;
            }
            return sad;
        }
        if (qy == 2) {
#if defined(VP9ENC_NO_WPP_LF) || defined(VP9ENC_BRISC_WRITER)
            if (qx == 1) {
                for (unsigned r = 0u; r < lh; ++r) {
                    const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                    const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx, *r1 = r0 + 104;
                    int c0 = (int)r0[0] + (int)r1[0];
                    for (unsigned c = 0u; c < lw; c += 4u) {
                        int c1 = (int)r0[c + 1u] + (int)r1[c + 1u];
                        int c2 = (int)r0[c + 2u] + (int)r1[c + 2u];
                        int c3 = (int)r0[c + 3u] + (int)r1[c + 3u];
                        int c4 = (int)r0[c + 4u] + (int)r1[c + 4u];
                        sad += vp9v3_iabs((int)s[c + 0u] - (((c0 << 1) + c0 + c1 + 4) >> 3))
                             + vp9v3_iabs((int)s[c + 1u] - (((c1 << 1) + c1 + c2 + 4) >> 3))
                             + vp9v3_iabs((int)s[c + 2u] - (((c2 << 1) + c2 + c3 + 4) >> 3))
                             + vp9v3_iabs((int)s[c + 3u] - (((c3 << 1) + c3 + c4 + 4) >> 3));
                        c0 = c4;
                    }
                    if (sad >= limit) return sad;
                }
            } else {
                for (unsigned r = 0u; r < lh; ++r) {
                    const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                    const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx, *r1 = r0 + 104;
                    int c0 = (int)r0[0] + (int)r1[0];
                    for (unsigned c = 0u; c < lw; c += 4u) {
                        int c1 = (int)r0[c + 1u] + (int)r1[c + 1u];
                        int c2 = (int)r0[c + 2u] + (int)r1[c + 2u];
                        int c3 = (int)r0[c + 3u] + (int)r1[c + 3u];
                        int c4 = (int)r0[c + 4u] + (int)r1[c + 4u];
                        sad += vp9v3_iabs((int)s[c + 0u] - (((c1 << 1) + c1 + c0 + 4) >> 3))
                             + vp9v3_iabs((int)s[c + 1u] - (((c2 << 1) + c2 + c1 + 4) >> 3))
                             + vp9v3_iabs((int)s[c + 2u] - (((c3 << 1) + c3 + c2 + 4) >> 3))
                             + vp9v3_iabs((int)s[c + 3u] - (((c4 << 1) + c4 + c3 + 4) >> 3));
                        c0 = c4;
                    }
                    if (sad >= limit) return sad;
                }
            }
#else
            const int qx3 = (qx == 3);
            for (unsigned r = 0u; r < lh; ++r) {
                const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
                const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx, *r1 = r0 + 104;
                int c0 = (int)r0[0] + (int)r1[0];
                for (unsigned c = 0u; c < lw; c += 2u) {
                    int c1 = (int)r0[c + 1u] + (int)r1[c + 1u];
                    int c2 = (int)r0[c + 2u] + (int)r1[c + 2u];
                    int p0 = ((qx3 ? c1 : c0) << 1) + c0 + c1 + 4;
                    int p1 = ((qx3 ? c2 : c1) << 1) + c1 + c2 + 4;
                    sad += vp9v3_iabs((int)s[c + 0u] - (p0 >> 3))
                         + vp9v3_iabs((int)s[c + 1u] - (p1 >> 3));
                    c0 = c2;
                }
                if (sad >= limit) return sad;
            }
#endif
            return sad;
        }
        const int sw = (qy == 3) ? 1 : 0;
        const int qx3 = (qx == 3);
        for (unsigned r = 0u; r < lh; ++r) {
            const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
            const uint8_t *ra = ref_y + (by + (int)r + sw) * 104 + bx;
            const uint8_t *rb = ref_y + (by + (int)r + (1 - sw)) * 104 + bx;
            int t0 = ((int)ra[0] << 1) + (int)ra[0] + (int)rb[0];
            for (unsigned c = 0u; c < lw; c += 2u) {
                int a1 = ra[c + 1u], a2 = ra[c + 2u];
                int t1 = (a1 << 1) + a1 + (int)rb[c + 1u];
                int t2 = (a2 << 1) + a2 + (int)rb[c + 2u];
                int p0 = ((qx3 ? t1 : t0) << 1) + t0 + t1 + 8;
                int p1 = ((qx3 ? t2 : t1) << 1) + t1 + t2 + 8;
                sad += vp9v3_iabs((int)s[c + 0u] - (p0 >> 4))
                     + vp9v3_iabs((int)s[c + 1u] - (p1 >> 4));
                t0 = t2;
            }
            if (sad >= limit) return sad;
        }
        return sad;
    }
    int w00 = (8 - fx) * (8 - fy), w01 = fx * (8 - fy), w10 = (8 - fx) * fy, w11 = fx * fy;
    for (unsigned r = 0u; r < lh; ++r) {
        const uint8_t *s = src_y + (ly0 + r) * 64u + lx0;
        const uint8_t *r0 = ref_y + (by + (int)r) * 104 + bx;
        const uint8_t *r1 = r0 + 104;
        for (unsigned c = 0u; c < lw; ++c) {
            int p = (w00 * r0[c] + w01 * r0[c + 1u] + w10 * r1[c] + w11 * r1[c + 1u] + 32) >> 6;
            sad += vp9v3_iabs((int)s[c] - p);
        }
        if (sad >= limit) return sad;
    }
    return sad;
}

/* Fast hierarchical diamond + 4-dir subpel ME (bounded early-exit + opposite-dir skip). */
static __attribute__((noinline, VP9V3_ME_OPT)) Vp9V3Mv vp9v3_search_mv_win(
    const uint8_t src_y[64 * 64], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, unsigned lw, unsigned lh,
    Vp9V3Mv pred, uint32_t ac_q, int allow_hp, int enable_subpel)
{
    uint32_t mv_lam = (ac_q >> 3) + 1u;
    if (lw == 8u) mv_lam = (mv_lam * 2u) / 3u;
    int bx = vp9v3_clamp_i32((pred.col + (pred.col >= 0 ? 4 : -4)) / 8, -16, 16);
    int by = vp9v3_clamp_i32((pred.row + (pred.row >= 0 ? 4 : -4)) / 8, -16, 16);
    Vp9V3Mv cand = { (int16_t)(by * 8), (int16_t)(bx * 8) };
    uint32_t best_c = vp9v3_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, by, bx)
                    + mv_lam * vp9v3_est_mv_diff_bits(cand, pred, allow_hp);
    if (bx != 0 || by != 0) {
        Vp9V3Mv z = {0, 0};
        uint32_t pen = mv_lam * vp9v3_est_mv_diff_bits(z, pred, allow_hp);
        if (pen < best_c) {
            uint32_t zc = pen + vp9v3_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, 0, 0, best_c - pen);
            if (zc < best_c) { best_c = zc; bx = 0; by = 0; }
        }
    }

    static const int8_t d4[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    static const int8_t opp4[4] = {1, 0, 3, 2};
    int s0 = (lw >= 16u) ? 4 : 2;
    for (int step = s0; step >= 1; step >>= 1) {
        int max_it = (step == 1) ? 3 : 2;
        int skip_d = -1;
        for (int it = 0; it < max_it; ++it) {
            int win_d = -1, cx = bx, cy = by;
            for (int d = 0; d < 4; ++d) {
                if (d == skip_d) continue;
                int nx = cx + d4[d][0] * step, ny = cy + d4[d][1] * step;
                if (nx < -16 || nx > 16 || ny < -16 || ny > 16) continue;
                Vp9V3Mv m = { (int16_t)(ny * 8), (int16_t)(nx * 8) };
                uint32_t pen = mv_lam * vp9v3_est_mv_diff_bits(m, pred, allow_hp);
                if (pen >= best_c) continue;
                uint32_t c = pen + vp9v3_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, ny, nx, best_c - pen);
                if (c < best_c) { best_c = c; bx = nx; by = ny; win_d = d; }
            }
            if (win_d < 0) break;
            skip_d = opp4[win_d];
        }
    }
    int best_r = by * 8, best_c_q3 = bx * 8;
    if (enable_subpel) {
        int steps[3] = {4, 2, 1};
        int nst = (allow_hp && lw >= 16u) ? 3 : 2;
        for (int s = 0; s < nst; ++s) {
            int st = steps[s], cr = best_r, cc = best_c_q3;
            for (int d = 0; d < 4; ++d) {
                int nr = cr + d4[d][1] * st, nc = cc + d4[d][0] * st;
                if (nr < -128 || nr > 128 || nc < -128 || nc > 128) continue;
                Vp9V3Mv m = { (int16_t)nr, (int16_t)nc };
                uint32_t pen = mv_lam * vp9v3_est_mv_diff_bits(m, pred, allow_hp);
                if (pen >= best_c) continue;
                uint32_t c = pen + vp9v3_sad_bilin_win(src_y, ref_y, lx0, ly0, lw, lh, nr, nc, best_c - pen);
                if (c < best_c) { best_c = c; best_r = nr; best_c_q3 = nc; }
            }
        }
    }
    Vp9V3Mv out = { (int16_t)best_r, (int16_t)best_c_q3 };
    return out;
}
#endif /* VP9ENC_NO_MC_ME */

#if !defined(VP9ENC_NO_WPP_LF) && !defined(VP9ENC_ROLE_BOOL)
/* Exact VP9 Spec §8.8.1 1D loop filter edge (kind: 0=4-tap, 1=8-tap), staged early exits. */
static inline int vp9v3_lf_abs(int v) { return v < 0 ? -v : v; }

#ifdef VP9ENC_ROLE_LF
static __attribute__((noinline, optimize("O2"))) void vp9v3_lf_span_v(
    uint8_t *q, int stride, unsigned count, int limit, int blimit, int thresh, int kind)
{
    for (unsigned j = 0u; j < count; ++j, q += stride) {
        int p0 = q[-1], q0 = q[0];
        int a0 = vp9v3_lf_abs(p0 - q0);
        if ((a0 << 1) > blimit) continue;
        int p1 = q[-2], q1 = q[1];
        int d10 = vp9v3_lf_abs(p1 - p0), e10 = vp9v3_lf_abs(q1 - q0);
        if (d10 > limit || e10 > limit || (a0 << 1) + (vp9v3_lf_abs(p1 - q1) >> 1) > blimit) continue;
        int p2 = q[-3], q2 = q[2], p3 = q[-4], q3 = q[3];
        if (vp9v3_lf_abs(p3 - p2) > limit || vp9v3_lf_abs(p2 - p1) > limit ||
            vp9v3_lf_abs(q2 - q1) > limit || vp9v3_lf_abs(q3 - q2) > limit) continue;
        if (kind >= 1 &&
            d10 <= 1 && vp9v3_lf_abs(p2 - p0) <= 1 && vp9v3_lf_abs(p3 - p0) <= 1 &&
            e10 <= 1 && vp9v3_lf_abs(q2 - q0) <= 1 && vp9v3_lf_abs(q3 - q0) <= 1) {
            q[-3] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            q[-2] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            q[-1] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            q[ 0] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            q[ 1] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
            q[ 2] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
            continue;
        }
        int hev = (d10 > thresh || e10 > thresh);
        int diff = p1 - q1;
        if (diff < -128) diff = -128; else if (diff > 127) diff = 127;
        int f = (hev ? diff : 0) + 3 * (q0 - p0);
        if (f < -128) f = -128; else if (f > 127) f = 127;
        int f1 = (f + 4); if (f1 > 127) f1 = 127; f1 >>= 3;
        int f2 = (f + 3); if (f2 > 127) f2 = 127; f2 >>= 3;
        int np0 = p0 + f2; if (np0 < 0) np0 = 0; else if (np0 > 255) np0 = 255;
        int nq0 = q0 - f1; if (nq0 < 0) nq0 = 0; else if (nq0 > 255) nq0 = 255;
        q[-1] = (uint8_t)np0;
        q[ 0] = (uint8_t)nq0;
        if (!hev) {
            int f3 = (f1 + 1) >> 1;
            int np1 = p1 + f3; if (np1 < 0) np1 = 0; else if (np1 > 255) np1 = 255;
            int nq1 = q1 - f3; if (nq1 < 0) nq1 = 0; else if (nq1 > 255) nq1 = 255;
            q[-2] = (uint8_t)np1;
            q[ 1] = (uint8_t)nq1;
        }
    }
}

static __attribute__((noinline, optimize("O2"))) void vp9v3_lf_span_h(
    uint8_t *rq0, int stride, unsigned count, int limit, int blimit, int thresh, int kind)
{
    uint8_t *rp0 = rq0 - stride, *rp1 = rp0 - stride, *rq1 = rq0 + stride;
    for (unsigned j = 0u; j < count; ++j) {
        int p0 = rp0[j], q0 = rq0[j];
        int a0 = vp9v3_lf_abs(p0 - q0);
        if ((a0 << 1) > blimit) continue;
        int p1 = rp1[j], q1 = rq1[j];
        int d10 = vp9v3_lf_abs(p1 - p0), e10 = vp9v3_lf_abs(q1 - q0);
        if (d10 > limit || e10 > limit || (a0 << 1) + (vp9v3_lf_abs(p1 - q1) >> 1) > blimit) continue;
        uint8_t *rp2 = rp1 - stride, *rp3 = rp2 - stride, *rq2 = rq1 + stride, *rq3 = rq2 + stride;
        int p2 = rp2[j], q2 = rq2[j], p3 = rp3[j], q3 = rq3[j];
        if (vp9v3_lf_abs(p3 - p2) > limit || vp9v3_lf_abs(p2 - p1) > limit ||
            vp9v3_lf_abs(q2 - q1) > limit || vp9v3_lf_abs(q3 - q2) > limit) continue;
        if (kind >= 1 &&
            d10 <= 1 && vp9v3_lf_abs(p2 - p0) <= 1 && vp9v3_lf_abs(p3 - p0) <= 1 &&
            e10 <= 1 && vp9v3_lf_abs(q2 - q0) <= 1 && vp9v3_lf_abs(q3 - q0) <= 1) {
            rp2[j] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            rp1[j] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            rp0[j] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            rq0[j] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            rq1[j] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
            rq2[j] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
            continue;
        }
        int hev = (d10 > thresh || e10 > thresh);
        int diff = p1 - q1;
        if (diff < -128) diff = -128; else if (diff > 127) diff = 127;
        int f = (hev ? diff : 0) + 3 * (q0 - p0);
        if (f < -128) f = -128; else if (f > 127) f = 127;
        int f1 = (f + 4); if (f1 > 127) f1 = 127; f1 >>= 3;
        int f2 = (f + 3); if (f2 > 127) f2 = 127; f2 >>= 3;
        int np0 = p0 + f2; if (np0 < 0) np0 = 0; else if (np0 > 255) np0 = 255;
        int nq0 = q0 - f1; if (nq0 < 0) nq0 = 0; else if (nq0 > 255) nq0 = 255;
        rp0[j] = (uint8_t)np0;
        rq0[j] = (uint8_t)nq0;
        if (!hev) {
            int f3 = (f1 + 1) >> 1;
            int np1 = p1 + f3; if (np1 < 0) np1 = 0; else if (np1 > 255) np1 = 255;
            int nq1 = q1 - f3; if (nq1 < 0) nq1 = 0; else if (nq1 > 255) nq1 = 255;
            rp1[j] = (uint8_t)np1;
            rq1[j] = (uint8_t)nq1;
        }
    }
}

static inline void vp9v3_filter_edge_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh, int kind)
{
    if (step == 1) vp9v3_lf_span_v(q, 1, 1u, limit, blimit, thresh, kind);
    else vp9v3_lf_span_h(q, step, 1u, limit, blimit, thresh, kind);
}
#else
static __attribute__((noinline, optimize("Os"))) void vp9v3_filter_edge_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh, int kind)
{
    int p0 = q[-step], q0 = q[0];
    int a0 = vp9v3_lf_abs(p0 - q0);
    if ((a0 << 1) > blimit) return;
    int p1 = q[-2 * step], q1 = q[step];
    int d10 = vp9v3_lf_abs(p1 - p0), e10 = vp9v3_lf_abs(q1 - q0);
    if (d10 > limit || e10 > limit || (a0 << 1) + (vp9v3_lf_abs(p1 - q1) >> 1) > blimit) return;
    int p2 = q[-3 * step], q2 = q[2 * step], p3 = q[-4 * step], q3 = q[3 * step];
    if (vp9v3_lf_abs(p3 - p2) > limit || vp9v3_lf_abs(p2 - p1) > limit ||
        vp9v3_lf_abs(q2 - q1) > limit || vp9v3_lf_abs(q3 - q2) > limit) return;
    if (kind >= 1 &&
        d10 <= 1 && vp9v3_lf_abs(p2 - p0) <= 1 && vp9v3_lf_abs(p3 - p0) <= 1 &&
        e10 <= 1 && vp9v3_lf_abs(q2 - q0) <= 1 && vp9v3_lf_abs(q3 - q0) <= 1) {
        q[-3 * step] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
        q[-2 * step] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
        q[-1 * step] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
        q[ 0 * step] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
        q[ 1 * step] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
        q[ 2 * step] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
        return;
    }
    int hev = (d10 > thresh || e10 > thresh);
    int diff = p1 - q1;
    if (diff < -128) diff = -128; else if (diff > 127) diff = 127;
    int f = (hev ? diff : 0) + 3 * (q0 - p0);
    if (f < -128) f = -128; else if (f > 127) f = 127;
    int f1 = (f + 4); if (f1 > 127) f1 = 127; f1 >>= 3;
    int f2 = (f + 3); if (f2 > 127) f2 = 127; f2 >>= 3;
    int np0 = p0 + f2; if (np0 < 0) np0 = 0; else if (np0 > 255) np0 = 255;
    int nq0 = q0 - f1; if (nq0 < 0) nq0 = 0; else if (nq0 > 255) nq0 = 255;
    q[-step] = (uint8_t)np0;
    q[0] = (uint8_t)nq0;
    if (!hev) {
        int f3 = (f1 + 1) >> 1;
        int np1 = p1 + f3; if (np1 < 0) np1 = 0; else if (np1 > 255) np1 = 255;
        int nq1 = q1 - f3; if (nq1 < 0) nq1 = 0; else if (nq1 > 255) nq1 = 255;
        q[-2 * step] = (uint8_t)np1;
        q[step] = (uint8_t)nq1;
    }
}

static inline void vp9v3_lf_span_v(
    uint8_t *q, int stride, unsigned count, int limit, int blimit, int thresh, int kind)
{
    for (unsigned j = 0u; j < count; ++j)
        vp9v3_filter_edge_1d(q + (int)j * stride, 1, limit, blimit, thresh, kind);
}

static inline void vp9v3_lf_span_h(
    uint8_t *rq0, int stride, unsigned count, int limit, int blimit, int thresh, int kind)
{
    for (unsigned j = 0u; j < count; ++j)
        vp9v3_filter_edge_1d(rq0 + j, stride, limit, blimit, thresh, kind);
}
#endif /* VP9ENC_ROLE_LF */
#endif /* !VP9ENC_NO_WPP_LF && !VP9ENC_ROLE_BOOL */

/* ==================== BOOL CORE PROB ADAPTATION + TILE WRITER ==================== */
#ifndef VP9ENC_NO_TILE_WRITER

enum {
    VP9V3_PROBS_COUNT = (int)sizeof(Vp9V3Probs),
    VP9V3_PROBS_DRAM_BYTES = 3072, /* 3 * 1024 B: probs (2053 B) + saved (unused, probs IS saved) + prev_key */
};

/* Persistent DRAM probability state (3072 B = 3 pages, 64B aligned). */
typedef struct __attribute__((aligned(64))) {
    uint32_t prev_key;
    uint32_t valid;
    Vp9V3Probs probs;
    uint8_t pad_tail[3072 - 8 - sizeof(Vp9V3Probs)];
} Vp9V3ProbsState;

/* Per-tile count buffer (16,448 B -> 17 pages, or compact uint16_t = 8,256 B = 9 pages). */
typedef struct __attribute__((aligned(64))) {
    uint16_t counts[sizeof(Vp9V3Probs)][2];
    uint8_t pad[64 - ((sizeof(Vp9V3Probs) * 4) & 63)];
} Vp9V3Counts;

typedef struct {
    Vp9V3Probs probs;
    Vp9V3Counts counts;
    int prev_key;
} Vp9V3AdaptCtx;

static inline void vp9v3_count_bit(Vp9V3AdaptCtx *ac, const uint8_t *p, unsigned bit, int do_adapt)
{
    if (!do_adapt || !ac) return;
    uintptr_t base = (uintptr_t)&ac->probs;
    uintptr_t ptr = (uintptr_t)p;
    if (ptr >= base && ptr < base + sizeof(Vp9V3Probs)) {
        uint16_t *slot = &ac->counts.counts[ptr - base][bit & 1u];
        if (*slot < 65535u) ++(*slot);
    }
}

static inline void vp9v3_be_write_c(Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, unsigned bit, const uint8_t *p, int do_adapt)
{
    vp9_be_write(be, bit, *p);
    vp9v3_count_bit(ac, p, bit, do_adapt);
}

static __attribute__((noinline, optimize("O2"))) void vp9v3_adapt_probs(
    Vp9V3Probs *probs, const uint32_t merged[][2], int is_key, int prev_key)
{
    uint8_t *out = (uint8_t *)probs;
    const uint8_t *pre = is_key ? (const uint8_t *)&vp9enc_v3_defaults : (const uint8_t *)probs;
    unsigned limit = is_key ? (unsigned)sizeof(probs->coef) : (unsigned)sizeof(Vp9V3Probs);
    unsigned coef_factor = (!is_key && prev_key) ? 128u : 112u;
    for (unsigned i = 0u; i < limit; ++i) {
        uint32_t z = merged[i][0], o = merged[i][1];
        unsigned sat = (i < sizeof(probs->coef)) ? 24u : 20u;
        unsigned max_f = (i < sizeof(probs->coef)) ? coef_factor : 128u;
        uint32_t tot = z + o;
        unsigned wt = (max_f * (tot < sat ? tot : sat)) / sat;
        unsigned obs = tot ? (unsigned)(((uint64_t)z * 256ULL + (tot >> 1)) / tot) : 128u;
        if (obs < 1u) obs = 1u;
        if (obs > 255u) obs = 255u;
        out[i] = (uint8_t)(((unsigned)pre[i] * (256u - wt) + obs * wt + 128u) >> 8);
    }
}

/* VP9 Section 6.2.1 uncompressed header (refresh_frame_context=1, frame_parallel_decoding_mode=0). */
static __attribute__((noinline, optimize("Os"))) unsigned vp9v3_write_uncompressed_header(
    uint8_t *buf, unsigned width, unsigned height, unsigned base_q_idx,
    int is_key, unsigned lf_level, unsigned log2_tile_cols, int allow_hp_mv, unsigned comp_bytes)
{
    Vp9RawWriter bw;
    vp9_raw_init(&bw, buf);
    vp9_raw_put(&bw, 2u, 2u);               /* frame_marker */
    vp9_raw_put(&bw, 0u, 2u);               /* profile 0 */
    vp9_raw_put(&bw, 0u, 1u);               /* show_existing_frame = 0 */
    vp9_raw_put(&bw, is_key ? 0u : 1u, 1u); /* frame_type */
    vp9_raw_put(&bw, 1u, 1u);               /* show_frame = 1 */
    vp9_raw_put(&bw, 0u, 1u);               /* error_resilient_mode = 0 */
    if (is_key) {
        vp9_raw_put(&bw, 0x49u, 8u); vp9_raw_put(&bw, 0x83u, 8u); vp9_raw_put(&bw, 0x42u, 8u);
        vp9_raw_put(&bw, 0u, 3u);           /* color_space = 0 */
        vp9_raw_put(&bw, 0u, 1u);           /* color_range = 0 */
        vp9_raw_put(&bw, (width - 1u) & 0xffffu, 16u);
        vp9_raw_put(&bw, (height - 1u) & 0xffffu, 16u);
        vp9_raw_put(&bw, 0u, 1u);           /* render_and_frame_size_different = 0 */
    } else {
        vp9_raw_put(&bw, 0u, 2u);           /* reset_frame_context = 0 */
        vp9_raw_put(&bw, 0x01u, 8u);        /* refresh_frame_flags = slot 0 */
        for (unsigned i = 0u; i < 3u; ++i) { vp9_raw_put(&bw, i, 3u); vp9_raw_put(&bw, 0u, 1u); }
        vp9_raw_put(&bw, 1u, 1u);           /* found_ref[0] = 1 (LAST slot 0 size) */
        vp9_raw_put(&bw, 0u, 1u);           /* render_and_frame_size_different = 0 */
        vp9_raw_put(&bw, allow_hp_mv ? 1u : 0u, 1u); /* allow_high_precision_mv */
        vp9_raw_put(&bw, 0u, 1u);           /* is_filter_switchable = 0 */
        vp9_raw_put(&bw, 1u, 2u);           /* raw_interpolation_filter = 1 (EIGHTTAP) */
    }
    vp9_raw_put(&bw, 1u, 1u);               /* refresh_frame_context = 1 */
    vp9_raw_put(&bw, 0u, 1u);               /* frame_parallel_decoding_mode = 0 */
    vp9_raw_put(&bw, 0u, 2u);               /* frame_context_idx = 0 */
    /* loop_filter_params */
    vp9_raw_put(&bw, lf_level & 63u, 6u);
    vp9_raw_put(&bw, 0u, 3u);               /* sharpness = 0 */
    vp9_raw_put(&bw, 0u, 1u);               /* mode_ref_delta_enabled = 0 */
    /* quantization_params + segmentation_params */
    vp9_raw_put(&bw, base_q_idx & 255u, 8u);
    vp9_raw_put(&bw, 0u, 1u); vp9_raw_put(&bw, 0u, 1u); vp9_raw_put(&bw, 0u, 1u); vp9_raw_put(&bw, 0u, 1u);
    /* tile_info */
    unsigned sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    unsigned min_l2 = 0u, max_l2 = 0u;
    while ((64u << min_l2) < sb_cols) ++min_l2;
    while ((sb_cols >> (max_l2 + 1u)) >= 4u) ++max_l2;
    for (unsigned k = min_l2; k < log2_tile_cols; ++k) vp9_raw_put(&bw, 1u, 1u);
    if (log2_tile_cols < max_l2) vp9_raw_put(&bw, 0u, 1u);
    vp9_raw_put(&bw, 0u, 1u);               /* tile_rows_log2 = 0 */
    /* header_size_in_bytes (16 bits) */
    vp9_raw_put(&bw, comp_bytes & 0xffffu, 16u);
    return vp9_raw_finish(&bw);
}

static __attribute__((noinline, optimize("Os"))) unsigned vp9v3_write_compressed_header(
    uint8_t *buf, int is_key, int allow_hp_mv)
{
    Vp9BoolEnc be;
    vp9_be_init_buf(&be, buf, 128u);
    /* tx_mode = ALLOW_8X8 (1 -> 2-bit literal 0, 1) */
    vp9_be_literal(&be, 1u, 2u);
    /* coef_probs: 2 tx sizes (4x4, 8x8) -> 0 update each */
    vp9_be_write(&be, 0u, 128u);
    vp9_be_write(&be, 0u, 128u);
    /* skip probs: 3 flags (on BOTH key and inter frames!) */
    for (int i = 0; i < 3; ++i) vp9_be_write(&be, 0u, 252u);
    if (!is_key) {
        /* 21 inter_mode + 4 is_inter + 10 single_ref + 36 y_mode + 48 partition + 3 mv_joint + 62/66 mv_comp = 184/188 */
        unsigned rem = allow_hp_mv ? 188u : 184u;
        for (unsigned i = 0u; i < rem; ++i) vp9_be_write(&be, 0u, 252u);
    }
    vp9_be_finish(&be, 0);
    return be.bytes;
}

static inline void vp9v3_be_intra_mode_c(Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, unsigned mode, const uint8_t p[9], int adapt)
{
    if (mode == 0u) { vp9v3_be_write_c(be, ac, 0u, &p[0], adapt); return; }
    vp9v3_be_write_c(be, ac, 1u, &p[0], adapt);
    if (mode == 9u) { vp9v3_be_write_c(be, ac, 0u, &p[1], adapt); return; }
    vp9v3_be_write_c(be, ac, 1u, &p[1], adapt);
    if (mode == 1u) { vp9v3_be_write_c(be, ac, 0u, &p[2], adapt); return; }
    vp9v3_be_write_c(be, ac, 1u, &p[2], adapt);
    vp9v3_be_write_c(be, ac, 0u, &p[3], adapt);
    vp9v3_be_write_c(be, ac, 0u, &p[4], adapt);
}

static inline void vp9v3_be_partition_c(Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, unsigned part, const uint8_t p[3],
                                        int rows, int cols, int adapt)
{
    if (!rows && !cols) {
        if (adapt) {
            vp9v3_count_bit(ac, &p[0], 1u, 1);
            vp9v3_count_bit(ac, &p[1], 1u, 1);
            vp9v3_count_bit(ac, &p[2], 1u, 1);
        }
        return;
    }
    if (rows && cols) {
        if (part == 0u) { vp9v3_be_write_c(be, ac, 0u, &p[0], adapt); return; }
        vp9v3_be_write_c(be, ac, 1u, &p[0], adapt);
        if (part == 1u) { vp9v3_be_write_c(be, ac, 0u, &p[1], adapt); return; }
        vp9v3_be_write_c(be, ac, 1u, &p[1], adapt);
        vp9v3_be_write_c(be, ac, (part == 3u) ? 1u : 0u, &p[2], adapt);
        return;
    }
    /* Clipped edge (VP9 §6.4.2): rows&&!cols -> VERT vs SPLIT uses p[2]; !rows&&cols -> HORZ vs SPLIT uses p[1]! */
    unsigned bit = (part == 3u) ? 1u : 0u;
    vp9_be_write(be, bit, p[rows ? 2 : 1]);
    if (adapt) {
        vp9v3_count_bit(ac, &p[0], 1u, 1);
        if (rows) { vp9v3_count_bit(ac, &p[1], 1u, 1); vp9v3_count_bit(ac, &p[2], bit, 1); }
        else      { vp9v3_count_bit(ac, &p[1], bit, 1); if (bit) vp9v3_count_bit(ac, &p[2], 1u, 1); }
    }
}

static __attribute__((noinline, optimize("O2"))) void vp9v3_be_mv_comp_c(
    Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, int comp, int diff, int hp, int allow_hp, int adapt)
{
    static const uint8_t cls_len[11] = {1, 2, 4, 4, 5, 5, 5, 7, 7, 7, 7};
    static const uint8_t cls_nodes[11][7] = {
        {0}, {0, 1}, {0, 1, 2, 3}, {0, 1, 2, 3},
        {0, 1, 2, 4, 5}, {0, 1, 2, 4, 5}, {0, 1, 2, 4, 6},
        {0, 1, 2, 4, 6, 7, 8}, {0, 1, 2, 4, 6, 7, 8},
        {0, 1, 2, 4, 6, 7, 9}, {0, 1, 2, 4, 6, 7, 9},
    };
    static const uint8_t cls_bits[11] = {
        0x00u, 0x01u, 0x03u, 0x0bu, 0x07u, 0x17u, 0x0fu, 0x1fu, 0x5fu, 0x3fu, 0x7fu,
    };
    unsigned sign = diff < 0 ? 1u : 0u;
    unsigned mag = (unsigned)(sign ? -diff : diff) - 1u;
    unsigned whole = mag >> 3, fr = (mag >> 1) & 3u, hp_bit = mag & 1u;
    vp9v3_be_write_c(be, ac, sign, &ac->probs.mv_sign[comp], adapt);
    unsigned cls = 0u, off = whole;
    if (whole >= 2u) {
        cls = 31u - (unsigned)__builtin_clz(whole);
        off = whole - (1u << cls);
    }
    unsigned len = cls_len[cls], bmask = cls_bits[cls];
    const uint8_t *nodes = cls_nodes[cls];
    for (unsigned i = 0u; i < len; ++i)
        vp9v3_be_write_c(be, ac, (bmask >> i) & 1u, &ac->probs.mv_class[comp][nodes[i]], adapt);

    const uint8_t *fp, *hp_p;
    if (cls == 0u) {
        vp9v3_be_write_c(be, ac, whole & 1u, &ac->probs.mv_class0[comp], adapt);
        fp = ac->probs.mv_class0_fr[comp][whole & 1u];
        hp_p = &ac->probs.mv_class0_hp[comp];
    } else {
        for (unsigned i = 0u; i < cls; ++i)
            vp9v3_be_write_c(be, ac, (off >> i) & 1u, &ac->probs.mv_bits[comp][i], adapt);
        fp = ac->probs.mv_fr[comp];
        hp_p = &ac->probs.mv_hp[comp];
    }
    vp9v3_be_partition_c(be, ac, fr, fp, 1, 1, adapt);
    if (hp) vp9v3_be_write_c(be, ac, hp_bit, hp_p, adapt);
    else if (allow_hp) vp9v3_count_bit(ac, hp_p, 1u, adapt);
}

static __attribute__((noinline, optimize("O2"))) unsigned vp9v3_be_block_tx_c(
    Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, const int16_t *levels,
    unsigned tx_size, unsigned plane_type, unsigned is_inter, unsigned tx_type,
    unsigned init_ctx, int adapt)
{
    static const uint8_t band4[16] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5};
    static const uint8_t band_large[21] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
    unsigned n = 4u << tx_size, nn = n * n;
    const uint8_t *sc = (tx_size == VP9V3_TX4)
        ? vp9enc_scan_4x4[tx_type == 3u ? 0u : tx_type]
        : (tx_type == 1u ? row_scan_8x8 : tx_type == 2u ? col_scan_8x8 : default_scan_8x8);
    int eob = 0;
    for (int i = (int)nn - 1; i >= 0; --i) {
        if (levels[sc[i]] != 0) { eob = i + 1; break; }
    }
    if (eob == 0) {
        const uint8_t *p0 = ac->probs.coef[tx_size][plane_type][is_inter][0][init_ctx];
        vp9v3_be_write_c(be, ac, 0u, &p0[0], adapt);
        return 0u;
    }
    uint8_t energy[64];
    __builtin_memset(energy, 0, nn);
    int check_eob = 1;
    for (unsigned c = 0u; c < nn; ++c) {
        unsigned pos = sc[c];
        unsigned band = (tx_size == VP9V3_TX4) ? band4[c] : (c < 21u ? band_large[c] : 5u);
        unsigned ctx;
        if (c == 0u) {
            ctx = init_ctx;
        } else {
            unsigned x = pos & (n - 1u);
            if (pos < n || (x && tx_type == 1u)) ctx = energy[pos - 1u];
            else if (!x || tx_type == 2u) ctx = energy[pos - n];
            else ctx = (1u + energy[pos - 1u] + energy[pos - n]) >> 1;
        }
        const uint8_t *p = ac->probs.coef[tx_size][plane_type][is_inter][band][ctx];
        if ((int)c >= eob) {
            vp9v3_be_write_c(be, ac, 0u, &p[0], adapt);
            break;
        }
        if (check_eob) vp9v3_be_write_c(be, ac, 1u, &p[0], adapt);
        int16_t val = levels[pos];
        if (val == 0) {
            vp9v3_be_write_c(be, ac, 0u, &p[1], adapt);
            energy[pos] = 0u;
            check_eob = 0;
        } else {
            vp9v3_be_write_c(be, ac, 1u, &p[1], adapt);
            unsigned mag = (unsigned)(val < 0 ? -val : val);
            if (mag == 1u) {
                vp9v3_be_write_c(be, ac, 0u, &p[2], adapt);
                vp9_be_write(be, val < 0 ? 1u : 0u, 128u);
                energy[pos] = 1u;
            } else {
                vp9v3_count_bit(ac, &p[2], 1u, adapt);
                vp9_be_coef_token_and_value(be, val, p);
                energy[pos] = (mag == 2u) ? 2u : (mag <= 4u) ? 3u : (mag <= 10u) ? 4u : 5u;
            }
            check_eob = 1;
        }
    }
    return eob > 0 ? 1u : 0u;
}

/* Compact bool-core tile context (fits easily inside 32 KiB BoolWriterScratch). */
typedef struct {
    unsigned width, height, mi_cols, mi_rows, sb_cols, sb_rows;
    unsigned sb_x0, sb_x1;
    int is_key, use_prev_mvs, allow_hp;
    uint8_t above_partition[VP9V3_MAX_PAD_COLS];
    uint8_t left_partition[8];
    uint8_t above_skip[VP9V3_MAX_PAD_COLS];
    uint8_t left_skip[8];
    uint8_t above_nz_y[VP9V3_MAX_PAD_COLS * 2u];
    uint8_t above_nz_u[VP9V3_MAX_PAD_COLS];
    uint8_t above_nz_v[VP9V3_MAX_PAD_COLS];
    uint8_t left_nz_y[16];
    uint8_t left_nz_u[8];
    uint8_t left_nz_v[8];
    /* Store bottom 3 MI rows per SB col for above MV refs + 8x8 left SB MI */
    uint8_t abv_mode[VP9V3_MAX_SB_COLS][3][8];
    uint8_t abv_ref[VP9V3_MAX_SB_COLS][3][8];
    int16_t abv_mvr[VP9V3_MAX_SB_COLS][3][8];
    int16_t abv_mvc[VP9V3_MAX_SB_COLS][3][8];
    uint8_t pend_mode[3][8], pend_ref[3][8];
    int16_t pend_mvr[3][8], pend_mvc[3][8];
    uint8_t left_mode[8][8], left_ref[8][8];
    int16_t left_mvr[8][8], left_mvc[8][8];
    Vp9V3SbMiMeta cur_mi;
    Vp9V3SbMiMeta prev_sb_mi;
} Vp9V3TileCtx;

static inline void vp9v3_tile_ctx_init_col(Vp9V3TileCtx *ctx, unsigned w, unsigned h,
                                           unsigned sb_x0, unsigned sb_x1,
                                           int is_key, int use_prev_mvs, int allow_hp)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->width = w; ctx->height = h;
    ctx->mi_cols = (w + 7u) >> 3; ctx->mi_rows = (h + 7u) >> 3;
    ctx->sb_cols = (ctx->mi_cols + 7u) >> 3; ctx->sb_rows = (ctx->mi_rows + 7u) >> 3;
    ctx->sb_x0 = sb_x0; ctx->sb_x1 = sb_x1;
    ctx->is_key = is_key; ctx->use_prev_mvs = use_prev_mvs; ctx->allow_hp = allow_hp;
}

static inline void vp9v3_tile_begin_row(Vp9V3TileCtx *ctx)
{
    memset(ctx->left_partition, 0, sizeof(ctx->left_partition));
    memset(ctx->left_skip, 0, sizeof(ctx->left_skip));
    memset(ctx->left_nz_y, 0, sizeof(ctx->left_nz_y));
    memset(ctx->left_nz_u, 0, sizeof(ctx->left_nz_u));
    memset(ctx->left_nz_v, 0, sizeof(ctx->left_nz_v));
    memset(ctx->left_mode, 0, sizeof(ctx->left_mode));
    memset(ctx->left_ref, 0, sizeof(ctx->left_ref));
    memset(ctx->left_mvr, 0, sizeof(ctx->left_mvr));
    memset(ctx->left_mvc, 0, sizeof(ctx->left_mvc));
}

static inline int vp9v3_tile_fetch_mi(const Vp9V3TileCtx *ctx, unsigned cur_sbx, unsigned cur_sby,
                                      int r, int c, uint8_t *ref, Vp9V3Mv *mv, uint8_t *mode)
{
    int min_c = (int)(ctx->sb_x0 * 8u);
    if (r < 0 || c < min_c || r >= (int)ctx->mi_rows || c >= (int)ctx->mi_cols) return 0;
    unsigned sbx = (unsigned)c >> 3, sby = (unsigned)r >> 3;
    unsigned rr = (unsigned)r & 7u, cc = (unsigned)c & 7u;
    if (sby == cur_sby && sbx == cur_sbx) {
        unsigned idx = rr * 8u + cc;
        *ref = ctx->cur_mi.ref[idx]; mv->row = ctx->cur_mi.mv_row[idx]; mv->col = ctx->cur_mi.mv_col[idx]; *mode = ctx->cur_mi.mode[idx];
        return 1;
    }
    if (sby == cur_sby && sbx + 1u == cur_sbx) {
        *ref = ctx->left_ref[rr][cc]; mv->row = ctx->left_mvr[rr][cc]; mv->col = ctx->left_mvc[rr][cc]; *mode = ctx->left_mode[rr][cc];
        return 1;
    }
    if (sby + 1u == cur_sby && rr >= 5u) {
        unsigned ar = rr - 5u;
        *ref = ctx->abv_ref[sbx][ar][cc]; mv->row = ctx->abv_mvr[sbx][ar][cc]; mv->col = ctx->abv_mvc[sbx][ar][cc]; *mode = ctx->abv_mode[sbx][ar][cc];
        return 1;
    }
    return 0;
}

static __attribute__((noinline, optimize("O2"))) unsigned vp9v3_tile_mv_cands(
    const Vp9V3TileCtx *ctx, unsigned sbx, unsigned sby,
    unsigned r, unsigned c, unsigned bw_mi, unsigned bh_mi, Vp9V3Mv out[2])
{
    static const uint8_t mode_weight[14] = {9,9,9,9,9,9,9,9,9,9,0,0,3,1};
    static const uint8_t inter_ctx[19] = {2,3,4,1,3,0,0,0,0,5,5,0,5,0,0,0,0,0,6};
    unsigned oi = (bw_mi == 1u) ? 0u : (bw_mi == 2u) ? 1u : (bw_mi == 4u) ? 2u : 3u;
    const int8_t (*offs)[2] = vp9v3_mv_off[oi];
    Vp9V3Mv list[2] = {{0, 0}, {0, 0}};
    unsigned count = 0u, mode_sum = 0u;
    int t_c1 = (int)(ctx->sb_x1 * 8u < ctx->mi_cols ? ctx->sb_x1 * 8u : ctx->mi_cols);
    for (int i = 0; i < 8; ++i) {
        int nr = (int)r + offs[i][0], nc = (int)c + offs[i][1];
        if (nc >= t_c1) continue;
        uint8_t nref, nmode; Vp9V3Mv nmv;
        if (!vp9v3_tile_fetch_mi(ctx, sbx, sby, nr, nc, &nref, &nmv, &nmode)) continue;
        if (i < 2) mode_sum += mode_weight[nmode];
        if (nref == VP9V3_REF_LAST && count < 2u) {
            if (count == 0u || list[0].row != nmv.row || list[0].col != nmv.col)
                list[count++] = nmv;
        }
    }
    if (ctx->use_prev_mvs && count < 2u) {
        unsigned idx = (r & 7u) * 8u + (c & 7u);
        if (ctx->prev_sb_mi.ref[idx] == VP9V3_REF_LAST) {
            Vp9V3Mv pmv = { ctx->prev_sb_mi.mv_row[idx], ctx->prev_sb_mi.mv_col[idx] };
            if (count == 0u || list[0].row != pmv.row || list[0].col != pmv.col)
                list[count++] = pmv;
        }
    }
    for (unsigned i = 0u; i < 2u; ++i) {
        list[i] = vp9v3_clamp_mv(ctx->mi_rows, ctx->mi_cols, r, c, bh_mi, bw_mi, list[i], 128);
        out[i] = vp9v3_best_prec(ctx->mi_rows, ctx->mi_cols, r, c, bh_mi, bw_mi, ctx->allow_hp, list[i]);
    }
    return inter_ctx[mode_sum];
}

static __attribute__((noinline, optimize("O2"))) void vp9v3_tile_write_block(
    Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, Vp9V3TileCtx *ctx,
    const Vp9V3SbRecord *rec, unsigned sbx, unsigned sby,
    unsigned r, unsigned c, unsigned bw_mi, unsigned bh_mi)
{
    unsigned r_sb = r & 7u, c_sb = c & 7u, idx = r_sb * 8u + c_sb;
    unsigned mode = rec->mi.mode[idx];
    unsigned ref = rec->mi.ref[idx];
    unsigned uv_mode = rec->uv_mode[idx];
    unsigned skip = rec->skip[idx];
    unsigned tx_size = rec->tx_size[idx];
    Vp9V3Mv mv = { rec->mi.mv_row[idx], rec->mi.mv_col[idx] };
    int adapt = !ctx->is_key;

    /* 1. skip */
    unsigned sk_abv = (r > 0u) ? ctx->above_skip[c] : 0u;
    unsigned sk_lft = (c > ctx->sb_x0 * 8u) ? ctx->left_skip[r_sb] : 0u;
    vp9v3_be_write_c(be, ac, skip, &ac->probs.skip[sk_abv + sk_lft], adapt);

    /* 2. is_inter + mode + mv */
    if (!ctx->is_key) {
        uint8_t ar = 0u, lr = 0u, am = 0u, lm = 0u; Vp9V3Mv amv, lmv;
        int ha = vp9v3_tile_fetch_mi(ctx, sbx, sby, (int)r - 1, (int)c, &ar, &amv, &am);
        int hl = vp9v3_tile_fetch_mi(ctx, sbx, sby, (int)r, (int)c - 1, &lr, &lmv, &lm);
        unsigned ai = (ha && ar == VP9V3_REF_INTRA) ? 1u : 0u;
        unsigned li = (hl && lr == VP9V3_REF_INTRA) ? 1u : 0u;
        unsigned ictx = (!ha && !hl) ? 0u : (!ha || !hl) ? ((ai || li) ? 2u : 0u) : ((ai && li) ? 3u : ((ai || li) ? 1u : 0u));
        vp9v3_be_write_c(be, ac, ref != VP9V3_REF_INTRA ? 1u : 0u, &ac->probs.is_inter[ictx], 1);
        if (ref != VP9V3_REF_INTRA) {
            unsigned a_inter = (ha && ar != VP9V3_REF_INTRA) ? 1u : 0u;
            unsigned l_inter = (hl && lr != VP9V3_REF_INTRA) ? 1u : 0u;
            unsigned sctx = (!a_inter && !l_inter) ? 2u : 4u;
            vp9v3_be_write_c(be, ac, 0u, &ac->probs.single_ref[sctx][0], 1);
            Vp9V3Mv base[2];
            unsigned mctx = vp9v3_tile_mv_cands(ctx, sbx, sby, r, c, bw_mi, bh_mi, base);
            const uint8_t *mp = ac->probs.inter_mode[mctx];
            if (mode == VP9V3_MODE_ZERO) {
                vp9v3_be_write_c(be, ac, 0u, &mp[0], 1);
            } else {
                vp9v3_be_write_c(be, ac, 1u, &mp[0], 1);
                if (mode == VP9V3_MODE_NEAREST) {
                    vp9v3_be_write_c(be, ac, 0u, &mp[1], 1);
                } else {
                    vp9v3_be_write_c(be, ac, 1u, &mp[1], 1);
                    vp9v3_be_write_c(be, ac, mode == VP9V3_MODE_NEW ? 1u : 0u, &mp[2], 1);
                }
            }
            if (mode == VP9V3_MODE_NEW) {
                int hp = ctx->allow_hp && (base[0].row > -64 && base[0].row < 64 && base[0].col > -64 && base[0].col < 64);
                int dr = (int)mv.row - (int)base[0].row;
                int dc = (int)mv.col - (int)base[0].col;
                unsigned j = ((dr != 0) ? 2u : 0u) + ((dc != 0) ? 1u : 0u);
                const uint8_t *jp = ac->probs.mv_joint;
                if (j == 0u) { vp9v3_be_write_c(be, ac, 0u, &jp[0], 1); }
                else {
                    vp9v3_be_write_c(be, ac, 1u, &jp[0], 1);
                    if (j == 1u) { vp9v3_be_write_c(be, ac, 0u, &jp[1], 1); }
                    else { vp9v3_be_write_c(be, ac, 1u, &jp[1], 1); vp9v3_be_write_c(be, ac, j == 3u ? 1u : 0u, &jp[2], 1); }
                }
                if (dr != 0) vp9v3_be_mv_comp_c(be, ac, 0, dr, hp, ctx->allow_hp, 1);
                if (dc != 0) vp9v3_be_mv_comp_c(be, ac, 1, dc, hp, ctx->allow_hp, 1);
            }
        } else {
            unsigned yg = (bw_mi == 1u) ? 1u : (bw_mi == 2u) ? 2u : 3u;
            vp9v3_be_intra_mode_c(be, ac, mode, ac->probs.y_mode[yg], 1);
            vp9v3_be_intra_mode_c(be, ac, uv_mode, ac->probs.uv_mode[mode], 1);
        }
    } else {
        uint8_t ar = 0u, lr = 0u, am = 0u, lm = 0u; Vp9V3Mv amv, lmv;
        int ha = vp9v3_tile_fetch_mi(ctx, sbx, sby, (int)r - 1, (int)c, &ar, &amv, &am);
        int hl = vp9v3_tile_fetch_mi(ctx, sbx, sby, (int)r, (int)c - 1, &lr, &lmv, &lm);
        unsigned up_m = ha ? am : 0u;
        unsigned lf_m = hl ? lm : 0u;
        vp9v3_be_intra_mode_c(be, ac, mode, vp9enc_v3_intra_y[up_m][lf_m], 0);
        vp9v3_be_intra_mode_c(be, ac, uv_mode, vp9enc_v3_intra_uv[mode], 0);
    }

    /* Update MI grid + skip context */
    for (unsigned dr = 0u; dr < bh_mi && r + dr < ctx->mi_rows; ++dr) {
        ctx->left_skip[r_sb + dr] = (uint8_t)skip;
        for (unsigned dc = 0u; dc < bw_mi && c + dc < ctx->mi_cols; ++dc) {
            unsigned ii = (r_sb + dr) * 8u + (c_sb + dc);
            ctx->cur_mi.mode[ii] = (uint8_t)mode;
            ctx->cur_mi.ref[ii] = (uint8_t)ref;
            ctx->cur_mi.mv_row[ii] = mv.row;
            ctx->cur_mi.mv_col[ii] = mv.col;
            ctx->above_skip[c + dc] = (uint8_t)skip;
        }
    }

    /* 3. Coeff tokens (note: under ALLOW_8X8, luma is always TX_8X8; chroma is TX_4X4 for 8x8 block else TX_8X8!) */
    unsigned y4_0 = r_sb * 2u, x4_0 = c * 2u;
    unsigned uv4_0 = r_sb, ux4_0 = c;
    unsigned y_w4 = bw_mi * 2u, y_h4 = bh_mi * 2u;
    unsigned uv_w4 = bw_mi, uv_h4 = bh_mi;
    if (skip) {
        for (unsigned i = 0u; i < y_w4 && x4_0 + i < ctx->mi_cols * 2u; ++i) ctx->above_nz_y[x4_0 + i] = 0u;
        for (unsigned i = 0u; i < y_h4 && y4_0 + i < 16u; ++i) ctx->left_nz_y[y4_0 + i] = 0u;
        for (unsigned i = 0u; i < uv_w4 && ux4_0 + i < ctx->mi_cols; ++i) { ctx->above_nz_u[ux4_0 + i] = 0u; ctx->above_nz_v[ux4_0 + i] = 0u; }
        for (unsigned i = 0u; i < uv_h4 && uv4_0 + i < 8u; ++i) { ctx->left_nz_u[uv4_0 + i] = 0u; ctx->left_nz_v[uv4_0 + i] = 0u; }
        return;
    }

    unsigned is_inter_flag = (ref != VP9V3_REF_INTRA) ? 1u : 0u;
    unsigned y_tx_type = is_inter_flag ? 0u : vp9v3_mode_tx_type(mode);
    /* Y plane: TX_8X8 blocks */
    for (unsigned dr = 0u; dr < bh_mi; ++dr) {
        if (r + dr >= ctx->mi_rows) break;
        for (unsigned dc = 0u; dc < bw_mi; ++dc) {
            if (c + dc >= ctx->mi_cols) break;
            unsigned ay = ctx->above_nz_y[x4_0 + dc * 2u] | ctx->above_nz_y[x4_0 + dc * 2u + 1u];
            unsigned ly = ctx->left_nz_y[y4_0 + dr * 2u] | ctx->left_nz_y[y4_0 + dr * 2u + 1u];
            unsigned nz = vp9v3_be_block_tx_c(be, ac, rec->levels_y[r_sb + dr][c_sb + dc],
                                              VP9V3_TX8, 0u, is_inter_flag, y_tx_type, ay + ly, 1);
            ctx->above_nz_y[x4_0 + dc * 2u] = ctx->above_nz_y[x4_0 + dc * 2u + 1u] = (uint8_t)nz;
            ctx->left_nz_y[y4_0 + dr * 2u] = ctx->left_nz_y[y4_0 + dr * 2u + 1u] = (uint8_t)nz;
        }
    }
    /* U & V planes */
    if (bw_mi == 1u) {
        /* 8x8 luma -> 4x4 chroma (TX_4X4, packed inside levels_u[r_sb>>1][c_sb>>1] + sub*16) */
        unsigned sub = ((r_sb & 1u) * 2u) + (c_sb & 1u);
        const int16_t *lu = rec->levels_u[r_sb >> 1][c_sb >> 1] + sub * 16u;
        const int16_t *lv = rec->levels_v[r_sb >> 1][c_sb >> 1] + sub * 16u;
        unsigned nzu = vp9v3_be_block_tx_c(be, ac, lu, VP9V3_TX4, 1u, is_inter_flag, 0u,
                                           ctx->above_nz_u[ux4_0] + ctx->left_nz_u[uv4_0], 1);
        ctx->above_nz_u[ux4_0] = ctx->left_nz_u[uv4_0] = (uint8_t)nzu;
        unsigned nzv = vp9v3_be_block_tx_c(be, ac, lv, VP9V3_TX4, 1u, is_inter_flag, 0u,
                                           ctx->above_nz_v[ux4_0] + ctx->left_nz_v[uv4_0], 1);
        ctx->above_nz_v[ux4_0] = ctx->left_nz_v[uv4_0] = (uint8_t)nzv;
    } else {
        /* 16x16/32x32/64x64 luma -> 8x8 chroma TX_8X8 blocks */
        for (unsigned dr = 0u; dr < bh_mi; dr += 2u) {
            if (r + dr >= ctx->mi_rows) break;
            for (unsigned dc = 0u; dc < bw_mi; dc += 2u) {
                if (c + dc >= ctx->mi_cols) break;
                unsigned ayu = ctx->above_nz_u[ux4_0 + dc] | ctx->above_nz_u[ux4_0 + dc + 1u];
                unsigned lyu = ctx->left_nz_u[uv4_0 + dr] | ctx->left_nz_u[uv4_0 + dr + 1u];
                unsigned nzu = vp9v3_be_block_tx_c(be, ac, rec->levels_u[(r_sb + dr) >> 1][(c_sb + dc) >> 1],
                                                   VP9V3_TX8, 1u, is_inter_flag, 0u, ayu + lyu, 1);
                ctx->above_nz_u[ux4_0 + dc] = ctx->above_nz_u[ux4_0 + dc + 1u] = (uint8_t)nzu;
                ctx->left_nz_u[uv4_0 + dr] = ctx->left_nz_u[uv4_0 + dr + 1u] = (uint8_t)nzu;
            }
        }
        for (unsigned dr = 0u; dr < bh_mi; dr += 2u) {
            if (r + dr >= ctx->mi_rows) break;
            for (unsigned dc = 0u; dc < bw_mi; dc += 2u) {
                if (c + dc >= ctx->mi_cols) break;
                unsigned ayv = ctx->above_nz_v[ux4_0 + dc] | ctx->above_nz_v[ux4_0 + dc + 1u];
                unsigned lyv = ctx->left_nz_v[uv4_0 + dr] | ctx->left_nz_v[uv4_0 + dr + 1u];
                unsigned nzv = vp9v3_be_block_tx_c(be, ac, rec->levels_v[(r_sb + dr) >> 1][(c_sb + dc) >> 1],
                                                   VP9V3_TX8, 1u, is_inter_flag, 0u, ayv + lyv, 1);
                ctx->above_nz_v[ux4_0 + dc] = ctx->above_nz_v[ux4_0 + dc + 1u] = (uint8_t)nzv;
                ctx->left_nz_v[uv4_0 + dr] = ctx->left_nz_v[uv4_0 + dr + 1u] = (uint8_t)nzv;
            }
        }
    }
    (void)tx_size;
}

static __attribute__((noinline, optimize("O2"))) void vp9v3_tile_write_part(
    Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, Vp9V3TileCtx *ctx,
    const Vp9V3SbRecord *rec, unsigned sbx, unsigned sby,
    unsigned r, unsigned c, unsigned log_size)
{
    if (r >= ctx->mi_rows || c >= ctx->mi_cols) return;
    unsigned count = 1u << log_size, half = count >> 1, r_sb = r & 7u, c_sb = c & 7u;
    unsigned above = 0u, left = 0u;
    for (unsigned i = 0u; i < count; ++i) {
        if (c + i < ctx->mi_cols) above |= ctx->above_partition[c + i];
        if (r + i < ctx->mi_rows) left |= ctx->left_partition[r_sb + i];
    }
    unsigned mask = 1u << (3u - log_size);
    unsigned pctx = 4u * log_size + 2u * ((left & mask) != 0u) + ((above & mask) != 0u);
    int rows = (r + half < ctx->mi_rows), cols = (c + half < ctx->mi_cols);
    const uint8_t *pp = ctx->is_key ? vp9enc_intra_partition[pctx] : ac->probs.partition[pctx];
    int adapt = !ctx->is_key;

    unsigned actual = rec->bsize[r_sb * 8u + c_sb];
    int do_none = (log_size == 0u) || (rows && cols && actual == log_size);
    if (do_none) {
        vp9v3_be_partition_c(be, ac, 0u, pp, 1, 1, adapt);
        vp9v3_tile_write_block(be, ac, ctx, rec, sbx, sby, r, c, count, count);
        unsigned pv = 15u >> (log_size + 1u);
        for (unsigned i = 0u; i < count; ++i) {
            if (c + i < ctx->mi_cols) ctx->above_partition[c + i] = (uint8_t)pv;
            if (r + i < ctx->mi_rows) ctx->left_partition[r_sb + i] = (uint8_t)pv;
        }
        return;
    }
    vp9v3_be_partition_c(be, ac, 3u, pp, rows, cols, adapt);
    vp9v3_tile_write_part(be, ac, ctx, rec, sbx, sby, r,        c,        log_size - 1u);
    vp9v3_tile_write_part(be, ac, ctx, rec, sbx, sby, r,        c + half, log_size - 1u);
    vp9v3_tile_write_part(be, ac, ctx, rec, sbx, sby, r + half, c,        log_size - 1u);
    vp9v3_tile_write_part(be, ac, ctx, rec, sbx, sby, r + half, c + half, log_size - 1u);
}

static __attribute__((noinline, optimize("O2"))) void vp9v3_tile_write_sb(
    Vp9BoolEnc *be, Vp9V3AdaptCtx *ac, Vp9V3TileCtx *ctx,
    const Vp9V3SbRecord *rec, unsigned sbx, unsigned sby)
{
    if (sbx == ctx->sb_x0) vp9v3_tile_begin_row(ctx);
    __builtin_memset(&ctx->cur_mi, 0, sizeof(ctx->cur_mi));
    vp9v3_tile_write_part(be, ac, ctx, rec, sbx, sby, sby * 8u, sbx * 8u, VP9V3_B64);

    /* Shift left & above MI caches */
    if (sbx > ctx->sb_x0) {
        __builtin_memcpy(ctx->abv_mode[sbx - 1u], ctx->pend_mode, sizeof(ctx->pend_mode));
        __builtin_memcpy(ctx->abv_ref[sbx - 1u], ctx->pend_ref, sizeof(ctx->pend_ref));
        __builtin_memcpy(ctx->abv_mvr[sbx - 1u], ctx->pend_mvr, sizeof(ctx->pend_mvr));
        __builtin_memcpy(ctx->abv_mvc[sbx - 1u], ctx->pend_mvc, sizeof(ctx->pend_mvc));
    }
    __builtin_memcpy(ctx->pend_mode, &ctx->cur_mi.mode[5u * 8u], sizeof(ctx->pend_mode));
    __builtin_memcpy(ctx->pend_ref, &ctx->cur_mi.ref[5u * 8u], sizeof(ctx->pend_ref));
    __builtin_memcpy(ctx->pend_mvr, &ctx->cur_mi.mv_row[5u * 8u], sizeof(ctx->pend_mvr));
    __builtin_memcpy(ctx->pend_mvc, &ctx->cur_mi.mv_col[5u * 8u], sizeof(ctx->pend_mvc));
    if (sbx + 1u == ctx->sb_x1) {
        __builtin_memcpy(ctx->abv_mode[sbx], ctx->pend_mode, sizeof(ctx->pend_mode));
        __builtin_memcpy(ctx->abv_ref[sbx], ctx->pend_ref, sizeof(ctx->pend_ref));
        __builtin_memcpy(ctx->abv_mvr[sbx], ctx->pend_mvr, sizeof(ctx->pend_mvr));
        __builtin_memcpy(ctx->abv_mvc[sbx], ctx->pend_mvc, sizeof(ctx->pend_mvc));
    }
    __builtin_memcpy(ctx->left_mode, ctx->cur_mi.mode, sizeof(ctx->left_mode));
    __builtin_memcpy(ctx->left_ref, ctx->cur_mi.ref, sizeof(ctx->left_ref));
    __builtin_memcpy(ctx->left_mvr, ctx->cur_mi.mv_row, sizeof(ctx->left_mvr));
    __builtin_memcpy(ctx->left_mvc, ctx->cur_mi.mv_col, sizeof(ctx->left_mvc));
}

#endif /* VP9ENC_NO_TILE_WRITER */

#endif /* VP9ENC_V3_TILE_H */
