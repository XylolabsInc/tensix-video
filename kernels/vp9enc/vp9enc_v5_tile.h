/* Freestanding VP9 Profile 0 Stages V3-V5 SB record, subpel MC/search, tile writer, and RC. */
#ifndef VP9ENC_V5_TILE_H
#define VP9ENC_V5_TILE_H

#include <stdint.h>
#include "vp9enc_tables.h"
#include "vp9enc_bool.h"
#include "vp9enc_math.h"
#include "vp9enc_v2_tables.h"
#include "vp9enc_v5_tables.h"
#include "vp9enc_v5_loop.h"

#define VP9ENC_V5_SB_SLOT_BYTES 20480u
#define VP9ENC_V5_MI_SLOT_BYTES 512u
#define VP9ENC_V5_MAX_SB_COLS 30u
#define VP9ENC_V5_MAX_PAD_COLS (VP9ENC_V5_MAX_SB_COLS * 8u)

typedef struct {
    int16_t row, col;
} Vp9V5Mv;

typedef struct {
    uint8_t mode[64];
    uint8_t ref[64];
    int16_t mv_row[64];
    int16_t mv_col[64];
} Vp9V5SbMiMeta; /* 384 B */

typedef struct {
    uint32_t ready;                 /* Offset 0: Picture tag written after full barrier */
    uint32_t pad_hdr[15];           /* 64 B */
    uint8_t bottom_y[64];           /* Offset 64 */
    uint8_t bottom_u[32];           /* Offset 128 */
    uint8_t bottom_v[32];           /* Offset 160 */
    Vp9V5SbMiMeta mi;               /* Offset 192: 384 B (64..575 = 512 B) */
    uint8_t uv_mode[64];            /* Offset 576 */
    uint8_t skip[64];               /* Offset 640 */
    uint8_t recon_y[64 * 64];       /* 4096 B */
    uint8_t recon_u[32 * 32];       /* 1024 B */
    uint8_t recon_v[32 * 32];       /* 1024 B */
    int16_t levels_y[16 * 16 * 16]; /* 8192 B */
    int16_t levels_u[8 * 8 * 16];   /* 2048 B */
    int16_t levels_v[8 * 8 * 16];   /* 2048 B */
    uint8_t right_y[64];            /* Offset 19136 (64B aligned) */
    uint8_t right_u[32];            /* Offset 19200 */
    uint8_t right_v[32];            /* Offset 19232 */
} Vp9V5SbRecord; /* 19,264 B <= 19,456 B <= 20,480 B */

typedef struct {
    uint8_t bottom_y[64];
    uint8_t bottom_u[32];
    uint8_t bottom_v[32];
    Vp9V5SbMiMeta mi;
} Vp9V5AboveData; /* 512 B */

typedef struct {
    uint8_t right_y[64];
    uint8_t right_u[32];
    uint8_t right_v[32];
    Vp9V5SbMiMeta mi;
} Vp9V5LeftData; /* 512 B */

typedef struct {
    uint8_t y[64 * 64];
    uint8_t u[32 * 32];
    uint8_t v[32 * 32];
} Vp9V5SbSource; /* 6,144 B */

/* V3 reference window: luma [-19..+84] (104x104 = 10,816 B) + chroma [-11..+44] (56x56 = 3,136 B each). */
typedef struct {
    uint8_t y[104 * 104]; /* covers [sbx*64 - 19 .. sbx*64 + 84] */
    uint8_t u[56 * 56];   /* covers [sbx*32 - 11 .. sbx*32 + 44] */
    uint8_t v[56 * 56];
} Vp9V5RefWindow; /* 17,088 B */

static inline int vp9_v5_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

static inline int vp9_v5_use_hp(Vp9V5Mv mv) {
    return mv.row > -64 && mv.row < 64 && mv.col > -64 && mv.col < 64;
}

static inline unsigned vp9_v5_log2_tile_cols(unsigned sb_cols)
{
    unsigned min_cols = 0u, max_cols = 0u;
    while ((64u << min_cols) < sb_cols) ++min_cols;
    while ((sb_cols >> (max_cols + 1u)) >= 4u) ++max_cols;
    unsigned log2_tc = max_cols > 2u ? 2u : max_cols;
    if (log2_tc < min_cols) log2_tc = min_cols;
    return log2_tc;
}

static inline void vp9_v5_tile_col_bounds(unsigned sb_cols, unsigned log2_tc, unsigned tc,
                                          unsigned *sb_x0, unsigned *sb_x1)
{
    *sb_x0 = (tc * sb_cols) >> log2_tc;
    *sb_x1 = ((tc + 1u) * sb_cols) >> log2_tc;
}

static inline unsigned vp9_v5_tile_col_for_sbx(unsigned sb_cols, unsigned log2_tc, unsigned sbx)
{
    unsigned ntc = 1u << log2_tc;
    for (unsigned tc = 0u; tc < ntc; ++tc) {
        unsigned x0, x1;
        vp9_v5_tile_col_bounds(sb_cols, log2_tc, tc, &x0, &x1);
        if (sbx >= x0 && sbx < x1) return tc;
    }
    return 0u;
}

/* Write Profile 0 uncompressed header for key or inter frame with loop_filter_level and allow_hp_mv. */
static inline unsigned vp9_write_v5_uncompressed_header(
    uint8_t *buf, unsigned width, unsigned height, unsigned base_q_idx,
    unsigned loop_filter_level, int is_key, int allow_hp_mv,
    unsigned compressed_header_bytes)
{
    Vp9RawWriter w;
    vp9_raw_init(&w, buf);
    vp9_raw_put(&w, 2u, 2u);                      /* frame_marker = 2 */
    vp9_raw_put(&w, 0u, 2u);                      /* profile = 0 */
    vp9_raw_put(&w, 0u, 1u);                      /* show_existing_frame = 0 */
    vp9_raw_put(&w, is_key ? 0u : 1u, 1u);        /* frame_type */
    vp9_raw_put(&w, 1u, 1u);                      /* show_frame = 1 */
    vp9_raw_put(&w, 0u, 1u);                      /* error_resilient_mode = 0 */
    if (is_key) {
        vp9_raw_put(&w, 0x49u, 8u);
        vp9_raw_put(&w, 0x83u, 8u);
        vp9_raw_put(&w, 0x42u, 8u);
        vp9_raw_put(&w, 0u, 3u);                  /* color_space = 0 */
        vp9_raw_put(&w, 0u, 1u);                  /* color_range = 0 */
        vp9_raw_put(&w, (width - 1u) & 0xFFFFu, 16u);
        vp9_raw_put(&w, (height - 1u) & 0xFFFFu, 16u);
        vp9_raw_put(&w, 0u, 1u);                  /* render_and_frame_size_different = 0 */
    } else {
        vp9_raw_put(&w, 0u, 2u);                  /* reset_frame_context = 0 */
        vp9_raw_put(&w, 0x01u, 8u);               /* refresh_frame_flags = slot 0 (LAST) */
        for (unsigned i = 0u; i < 3u; ++i) {
            vp9_raw_put(&w, i, 3u);               /* ref_frame_idx[0..2] = 0,1,2 */
            vp9_raw_put(&w, 0u, 1u);              /* ref_frame_sign_bias = 0 */
        }
        vp9_raw_put(&w, 1u, 1u);                  /* frame_size_with_refs: found_ref on slot 0 */
        vp9_raw_put(&w, 0u, 1u);                  /* render_and_frame_size_different = 0 */
        vp9_raw_put(&w, allow_hp_mv ? 1u : 0u, 1u); /* allow_high_precision_mv */
        vp9_raw_put(&w, 0u, 1u);                  /* is_filter_switchable = 0 */
        vp9_raw_put(&w, 1u, 2u);                  /* raw_interp_filter = 1 -> EIGHTTAP */
    }
    vp9_raw_put(&w, 0u, 1u);                      /* refresh_frame_context = 0 */
    vp9_raw_put(&w, 1u, 1u);                      /* frame_parallel_decoding_mode = 1 */
    vp9_raw_put(&w, 0u, 2u);                      /* frame_context_idx = 0 */
    vp9_raw_put(&w, loop_filter_level & 0x3Fu, 6u);
    vp9_raw_put(&w, 0u, 3u);                      /* loop_filter_sharpness = 0 */
    vp9_raw_put(&w, 0u, 1u);                      /* loop_filter_delta_enabled = 0 */
    vp9_raw_put(&w, base_q_idx & 0xFFu, 8u);
    vp9_raw_put(&w, 0u, 1u);                      /* delta_q_y_dc = 0 */
    vp9_raw_put(&w, 0u, 1u);                      /* delta_q_uv_dc = 0 */
    vp9_raw_put(&w, 0u, 1u);                      /* delta_q_uv_ac = 0 */
    vp9_raw_put(&w, 0u, 1u);                      /* segmentation_enabled = 0 */

    unsigned mi_cols = (width + 7u) >> 3;
    unsigned sb_cols = (mi_cols + 7u) >> 3;
    unsigned min_cols = 0u, max_cols = 0u;
    while ((64u << min_cols) < sb_cols) ++min_cols;
    while ((sb_cols >> (max_cols + 1u)) >= 4u) ++max_cols;
    unsigned log2_tc = max_cols > 2u ? 2u : max_cols;
    if (log2_tc < min_cols) log2_tc = min_cols;
    for (unsigned k = min_cols; k < log2_tc; ++k) vp9_raw_put(&w, 1u, 1u);
    if (log2_tc < max_cols) vp9_raw_put(&w, 0u, 1u);
    vp9_raw_put(&w, 0u, 1u);                      /* tile_rows_log2 = 0 */
    vp9_raw_put(&w, compressed_header_bytes & 0xFFFFu, 16u);
    return vp9_raw_finish(&w);
}

/* Write V3-V5 inter compressed header (ONLY_4X4, no prob updates; 191 flags if hp=1 else 187). */
static inline unsigned vp9_write_v5_inter_compressed_header(uint8_t *buf, int allow_hp_mv)
{
    Vp9MemSink sink = { buf, 0u };
    Vp9BoolEnc be;
    vp9_be_init(&be, vp9_mem_put, &sink);
    vp9_be_literal(&be, 0u, 2u);                  /* tx_mode = ONLY_4X4 */
    vp9_be_write(&be, 0u, 128u);                  /* reference_mode = SINGLE */
    unsigned nflags = allow_hp_mv ? 191u : 187u;
    for (unsigned i = 0u; i < nflags; ++i) vp9_be_write(&be, 0u, 252u);
    vp9_be_finish(&be, 0);
    return sink.len;
}

static inline Vp9V5Mv vp9_v5_clamp_mv(
    unsigned mi_rows, unsigned mi_cols, unsigned r, unsigned c,
    unsigned bh_mi, unsigned bw_mi, Vp9V5Mv mv, int border)
{
    int lo_r = -(int)r * 64 - border;
    int lo_c = -(int)c * 64 - border;
    int hi_r = ((int)mi_rows - (int)r - (int)bh_mi) * 64 + border;
    int hi_c = ((int)mi_cols - (int)c - (int)bw_mi) * 64 + border;
    mv.row = (int16_t)vp9_v5_clamp_i(mv.row, lo_r, hi_r);
    mv.col = (int16_t)vp9_v5_clamp_i(mv.col, lo_c, hi_c);
    return mv;
}

static inline Vp9V5Mv vp9_v5_best_prec(
    unsigned mi_rows, unsigned mi_cols, unsigned r, unsigned c,
    unsigned bh_mi, unsigned bw_mi, int allow_hp, Vp9V5Mv mv)
{
    if (!allow_hp || !vp9_v5_use_hp(mv)) {
        mv.row = (int16_t)((mv.row / 2) * 2);
        mv.col = (int16_t)((mv.col / 2) * 2);
    }
    return vp9_v5_clamp_mv(mi_rows, mi_cols, r, c, bh_mi, bw_mi, mv, (160 - 4) * 8);
}

static inline void vp9_v5_fetch_neighbor_mi(
    const Vp9V5SbMiMeta *cur, const Vp9V5SbMiMeta *above,
    const Vp9V5SbMiMeta *left, const Vp9V5SbMiMeta *above_left,
    int lr, int lc, uint8_t *mode_out, uint8_t *ref_out, Vp9V5Mv *mv_out)
{
    const Vp9V5SbMiMeta *src;
    unsigned rr, cc;
    if (lr >= 0 && lc >= 0) {
        src = cur; rr = (unsigned)lr; cc = (unsigned)lc;
    } else if (lr < 0 && lc >= 0) {
        src = above; rr = (unsigned)(lr + 8); cc = (unsigned)lc;
    } else if (lr >= 0 && lc < 0) {
        src = left; rr = (unsigned)lr; cc = (unsigned)(lc + 8);
    } else {
        src = above_left; rr = (unsigned)(lr + 8); cc = (unsigned)(lc + 8);
    }
    unsigned idx = rr * 8u + cc;
    *mode_out = src->mode[idx];
    *ref_out = src->ref[idx];
    mv_out->row = src->mv_row[idx];
    mv_out->col = src->mv_col[idx];
}

static inline unsigned vp9_v5_find_mv_candidates_sb(
    const Vp9V5SbMiMeta *cur_mi, const Vp9V5SbMiMeta *above_mi,
    const Vp9V5SbMiMeta *left_mi, const Vp9V5SbMiMeta *above_left_mi,
    const Vp9V5SbMiMeta *prev_mi, int use_prev_mvs, int allow_hp,
    unsigned mi_rows, unsigned mi_cols, unsigned sb_x, unsigned sb_y,
    unsigned bx_mi, unsigned by_mi, unsigned bw_mi, unsigned bh_mi,
    Vp9V5Mv out_base[2])
{
    static const uint8_t mode_weight[14] = {9,9,9,9,9,9,9,9,9,9,0,0,3,1};
    static const uint8_t inter_ctx[19] = {2,3,4,1,3,0,0,0,0,5,5,0,5,0,0,0,0,0,6};
    const int8_t (*offs)[2] = (bw_mi == 2u && bh_mi == 2u) ? vp9enc_v2_mv_off_16x16 : vp9enc_v2_mv_off_8x8;
    unsigned r = sb_y * 8u + by_mi, c = sb_x * 8u + bx_mi;
    Vp9V5Mv list[2] = { {0, 0}, {0, 0} };
    unsigned count = 0u, mode_sum = 0u;

    unsigned sb_cols = (mi_cols + 7u) >> 3;
    unsigned l2tc = vp9_v5_log2_tile_cols(sb_cols);
    unsigned tc_id = vp9_v5_tile_col_for_sbx(sb_cols, l2tc, sb_x);
    unsigned t_sbx0 = 0u, t_sbx1 = sb_cols;
    vp9_v5_tile_col_bounds(sb_cols, l2tc, tc_id, &t_sbx0, &t_sbx1);
    int t_mi_c0 = (int)(t_sbx0 * 8u);
    int t_mi_c1 = (int)(t_sbx1 * 8u < mi_cols ? t_sbx1 * 8u : mi_cols);
    for (unsigned i = 0u; i < 8u; ++i) {
        int dr = offs[i][0], dc = offs[i][1];
        int nr = (int)r + dr, nc = (int)c + dc;
        if (nr < 0 || nr >= (int)mi_rows || nc < t_mi_c0 || nc >= t_mi_c1) continue;
        uint8_t nmode = 0u, nref = 0u;
        Vp9V5Mv nmv = {0, 0};
        vp9_v5_fetch_neighbor_mi(cur_mi, above_mi, left_mi, above_left_mi,
                                 (int)by_mi + dr, (int)bx_mi + dc, &nmode, &nref, &nmv);
        if (i < 2u) mode_sum += mode_weight[nmode];
        if (nref == VP9_V2_REF_LAST) {
            if (count < 2u && (count == 0u || list[0].row != nmv.row || list[0].col != nmv.col)) {
                list[count++] = nmv;
            }
        }
    }
    if (use_prev_mvs && prev_mi) {
        unsigned pidx = by_mi * 8u + bx_mi;
        if (prev_mi->ref[pidx] == VP9_V2_REF_LAST) {
            Vp9V5Mv pmv = { prev_mi->mv_row[pidx], prev_mi->mv_col[pidx] };
            if (count < 2u && (count == 0u || list[0].row != pmv.row || list[0].col != pmv.col)) {
                list[count++] = pmv;
            }
        }
    }
    for (unsigned i = 0u; i < 2u; ++i) {
        list[i] = vp9_v5_clamp_mv(mi_rows, mi_cols, r, c, bh_mi, bw_mi, list[i], 128);
        out_base[i] = vp9_v5_best_prec(mi_rows, mi_cols, r, c, bh_mi, bw_mi, allow_hp, list[i]);
    }
    return inter_ctx[mode_sum];
}

static inline uint32_t vp9_v5_mv_diff_cost(Vp9V5Mv mv, Vp9V5Mv pred, int hp)
{
    int dr = vp9_v5_abs_i((int)mv.row - (int)pred.row);
    int dc = vp9_v5_abs_i((int)mv.col - (int)pred.col);
    uint32_t bits = 2u;
    int comps[2] = { dr, dc };
    for (int i = 0; i < 2; ++i) {
        int d = comps[i];
        if (d) {
            bits += 4u + (uint32_t)(hp ? 1u : 0u);
            int w = (d - 1) >> 3;
            while (w > 0) { bits += 2u; w >>= 1; }
        }
    }
    return bits;
}

/* Calibrated fast Lagrange multiplier (matches 8-bit SSE + estimated bits; -7.2% BD-rate vs >>6). */
static inline uint32_t vp9_v5_lambda_fast(unsigned base_q_idx)
{
    uint32_t q = vp9enc_ac_step[base_q_idx];
    return ((q * q) >> 9) + 1u;
}

#ifndef VP9ENC_NO_MC_ME

/* Fast intra luma 16x16/8x8 boundary SAD (DC/V/H) for 1-mode selection & inter-first gating. */
static inline uint32_t vp9_v5_sad_intra_y_mode(
    const uint8_t src_y[64 * 64], const uint8_t rec_y[64 * 64],
    const uint8_t *abv_y, const uint8_t *lft_y,
    unsigned sbx, unsigned sby, unsigned lx0, unsigned ly0,
    unsigned lw, unsigned lh, unsigned mode)
{
    uint32_t sad = 0u;
    int ha = (ly0 > 0u || abv_y != NULL), hl = (lx0 > 0u || lft_y != NULL);
    uint8_t top[16], lft[16];
    for (unsigned k = 0u; k < lw; ++k)
        top[k] = ha ? (ly0 ? rec_y[(ly0 - 1u) * 64u + lx0 + k] : abv_y[lx0 + k]) : 127u;
    for (unsigned k = 0u; k < lh; ++k)
        lft[k] = hl ? (lx0 ? rec_y[(ly0 + k) * 64u + lx0 - 1u] : lft_y[ly0 + k]) : 129u;
    if (mode == VP9_DC_PRED) {
        uint32_t sum = 0u, cnt = 0u;
        if (ha) { for (unsigned k = 0u; k < lw; ++k) sum += top[k]; cnt += lw; }
        if (hl) { for (unsigned k = 0u; k < lh; ++k) sum += lft[k]; cnt += lh; }
        int dc = cnt ? (int)((sum + (cnt >> 1)) / cnt) : 128;
        for (unsigned r = 0u; r < lh; ++r) {
            const uint8_t *sp = &src_y[(ly0 + r) * 64u + lx0];
            for (unsigned c = 0u; c < lw; c += 4u) {
                int d0 = (int)sp[c + 0u] - dc, d1 = (int)sp[c + 1u] - dc;
                int d2 = (int)sp[c + 2u] - dc, d3 = (int)sp[c + 3u] - dc;
                sad += (uint32_t)(d0 < 0 ? -d0 : d0) + (uint32_t)(d1 < 0 ? -d1 : d1)
                     + (uint32_t)(d2 < 0 ? -d2 : d2) + (uint32_t)(d3 < 0 ? -d3 : d3);
            }
        }
    } else if (mode == VP9_V_PRED) {
        for (unsigned r = 0u; r < lh; ++r) {
            const uint8_t *sp = &src_y[(ly0 + r) * 64u + lx0];
            for (unsigned c = 0u; c < lw; c += 4u) {
                int d0 = (int)sp[c + 0u] - (int)top[c + 0u], d1 = (int)sp[c + 1u] - (int)top[c + 1u];
                int d2 = (int)sp[c + 2u] - (int)top[c + 2u], d3 = (int)sp[c + 3u] - (int)top[c + 3u];
                sad += (uint32_t)(d0 < 0 ? -d0 : d0) + (uint32_t)(d1 < 0 ? -d1 : d1)
                     + (uint32_t)(d2 < 0 ? -d2 : d2) + (uint32_t)(d3 < 0 ? -d3 : d3);
            }
        }
    } else {
        for (unsigned r = 0u; r < lh; ++r) {
            const uint8_t *sp = &src_y[(ly0 + r) * 64u + lx0];
            int lv = (int)lft[r];
            for (unsigned c = 0u; c < lw; c += 4u) {
                int d0 = (int)sp[c + 0u] - lv, d1 = (int)sp[c + 1u] - lv;
                int d2 = (int)sp[c + 2u] - lv, d3 = (int)sp[c + 3u] - lv;
                sad += (uint32_t)(d0 < 0 ? -d0 : d0) + (uint32_t)(d1 < 0 ? -d1 : d1)
                     + (uint32_t)(d2 < 0 ? -d2 : d2) + (uint32_t)(d3 < 0 ? -d3 : d3);
            }
        }
    }
    return sad;
}

static inline uint32_t vp9_v5_sad_intra_uv_mode(
    const uint8_t src_u[32 * 32], const uint8_t src_v[32 * 32],
    const uint8_t rec_u[32 * 32], const uint8_t rec_v[32 * 32],
    const uint8_t *abv_u, const uint8_t *abv_v,
    const uint8_t *lft_u, const uint8_t *lft_v,
    unsigned sbx, unsigned sby, unsigned cx0, unsigned cy0,
    unsigned cbw, unsigned cbh, unsigned mode)
{
    uint32_t sad = 0u;
    int ha = (cy0 > 0u || abv_u != NULL), hl = (cx0 > 0u || lft_u != NULL);
    for (unsigned pl = 0u; pl < 2u; ++pl) {
        const uint8_t *sp0 = pl ? src_v : src_u;
        const uint8_t *rp0 = pl ? rec_v : rec_u;
        const uint8_t *ap0 = pl ? abv_v : abv_u;
        const uint8_t *lp0 = pl ? lft_v : lft_u;
        uint8_t top[8], lft[8];
        for (unsigned k = 0u; k < cbw; ++k)
            top[k] = ha ? (cy0 ? rp0[(cy0 - 1u) * 32u + cx0 + k] : ap0[cx0 + k]) : 127u;
        for (unsigned k = 0u; k < cbh; ++k)
            lft[k] = hl ? (cx0 ? rp0[(cy0 + k) * 32u + cx0 - 1u] : lp0[cy0 + k]) : 129u;
        if (mode == VP9_DC_PRED) {
            uint32_t sum = 0u, cnt = 0u;
            if (ha) { for (unsigned k = 0u; k < cbw; ++k) sum += top[k]; cnt += cbw; }
            if (hl) { for (unsigned k = 0u; k < cbh; ++k) sum += lft[k]; cnt += cbh; }
            int dc = cnt ? (int)((sum + (cnt >> 1)) / cnt) : 128;
            for (unsigned r = 0u; r < cbh; ++r) {
                const uint8_t *sp = &sp0[(cy0 + r) * 32u + cx0];
                for (unsigned c = 0u; c < cbw; ++c) { int d = (int)sp[c] - dc; sad += (uint32_t)(d < 0 ? -d : d); }
            }
        } else if (mode == VP9_V_PRED) {
            for (unsigned r = 0u; r < cbh; ++r) {
                const uint8_t *sp = &sp0[(cy0 + r) * 32u + cx0];
                for (unsigned c = 0u; c < cbw; ++c) { int d = (int)sp[c] - (int)top[c]; sad += (uint32_t)(d < 0 ? -d : d); }
            }
        } else {
            for (unsigned r = 0u; r < cbh; ++r) {
                const uint8_t *sp = &sp0[(cy0 + r) * 32u + cx0];
                int lv = (int)lft[r];
                for (unsigned c = 0u; c < cbw; ++c) { int d = (int)sp[c] - lv; sad += (uint32_t)(d < 0 ? -d : d); }
            }
        }
    }
    return sad;
}

/* Regular 8-tap separable luma MC from 104x104 L1 window (origin at offset +19, +19).
 * Uses register-hoisted taps and 8-element rotating sliding windows (lw, lh in {8, 16}).
 */
static __attribute__((noinline, unused)) void vp9_v5_mc_luma_win(
    const uint8_t ref_y[104 * 104], unsigned lx0, unsigned ly0,
    unsigned lw, unsigned lh, Vp9V5Mv mv, uint8_t out[16 * 16])
{
    int ir = mv.row >> 3, ic = mv.col >> 3;
    int pr = (mv.row & 7) << 1, pc = (mv.col & 7) << 1;
    const uint8_t *base = &ref_y[(unsigned)((int)ly0 + 19 + ir) * 104u + (unsigned)((int)lx0 + 19 + ic)];

    if (pr == 0 && pc == 0) {
        for (unsigned r = 0u; r < lh; ++r) {
            const uint8_t *rp = base + r * 104u;
            uint8_t *dp = &out[r * 16u];
            for (unsigned c = 0u; c < lw; ++c) dp[c] = rp[c];
        }
        return;
    }
    if (pr == 0) {
        const int16_t *th = vp9enc_v5_subpel_taps[pc];
        const int t0 = th[0], t1 = th[1], t2 = th[2], t3 = th[3];
        const int t4 = th[4], t5 = th[5], t6 = th[6], t7 = th[7];
        for (unsigned r = 0u; r < lh; ++r) {
            const uint8_t *rp = base + r * 104u;
            uint8_t *dp = &out[r * 16u];
            int qa0 = rp[-3], a1 = rp[-2], a2 = rp[-1], a3 = rp[0], a4 = rp[1], a5 = rp[2], a6 = rp[3];
            const uint8_t *np = rp + 4;
            for (unsigned c = 0u; c < lw; c += 8u) {
                int a7;
                #define VP9_MCL_H(o, x0,x1,x2,x3,x4,x5,x6,x7) do { \
                    x7 = np[o]; \
                    int s = t0*x0 + t1*x1 + t2*x2 + t3*x3 + t4*x4 + t5*x5 + t6*x6 + t7*x7; \
                    int v = (s + 64) >> 7; \
                    dp[c + (o)] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); \
                } while (0)
                VP9_MCL_H(0u, qa0,a1,a2,a3,a4,a5,a6,a7);
                VP9_MCL_H(1u, a1,a2,a3,a4,a5,a6,a7,qa0);
                VP9_MCL_H(2u, a2,a3,a4,a5,a6,a7,qa0,a1);
                VP9_MCL_H(3u, a3,a4,a5,a6,a7,qa0,a1,a2);
                VP9_MCL_H(4u, a4,a5,a6,a7,qa0,a1,a2,a3);
                VP9_MCL_H(5u, a5,a6,a7,qa0,a1,a2,a3,a4);
                VP9_MCL_H(6u, a6,a7,qa0,a1,a2,a3,a4,a5);
                VP9_MCL_H(7u, a7,qa0,a1,a2,a3,a4,a5,a6);
                #undef VP9_MCL_H
                np += 8;
            }
        }
        return;
    }
    if (pc == 0) {
        const int16_t *tv = vp9enc_v5_subpel_taps[pr];
        const int t0 = tv[0], t1 = tv[1], t2 = tv[2], t3 = tv[3];
        const int t4 = tv[4], t5 = tv[5], t6 = tv[6], t7 = tv[7];
        for (unsigned c = 0u; c < lw; ++c) {
            const uint8_t *rp = base + c;
            uint8_t *dp = &out[c];
            int qa0 = rp[-312], a1 = rp[-208], a2 = rp[-104], a3 = rp[0], a4 = rp[104], a5 = rp[208], a6 = rp[312];
            const uint8_t *np = rp + 416;
            for (unsigned r = 0u; r < lh; r += 8u) {
                int a7;
                #define VP9_MCL_V(o, x0,x1,x2,x3,x4,x5,x6,x7) do { \
                    x7 = np[(o) * 104u]; \
                    int s = t0*x0 + t1*x1 + t2*x2 + t3*x3 + t4*x4 + t5*x5 + t6*x6 + t7*x7; \
                    int v = (s + 64) >> 7; \
                    dp[(o) * 16u] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); \
                } while (0)
                VP9_MCL_V(0u, qa0,a1,a2,a3,a4,a5,a6,a7);
                VP9_MCL_V(1u, a1,a2,a3,a4,a5,a6,a7,qa0);
                VP9_MCL_V(2u, a2,a3,a4,a5,a6,a7,qa0,a1);
                VP9_MCL_V(3u, a3,a4,a5,a6,a7,qa0,a1,a2);
                VP9_MCL_V(4u, a4,a5,a6,a7,qa0,a1,a2,a3);
                VP9_MCL_V(5u, a5,a6,a7,qa0,a1,a2,a3,a4);
                VP9_MCL_V(6u, a6,a7,qa0,a1,a2,a3,a4,a5);
                VP9_MCL_V(7u, a7,qa0,a1,a2,a3,a4,a5,a6);
                #undef VP9_MCL_V
                np += 832;
                dp += 128;
            }
        }
        return;
    }
    const int16_t *th = vp9enc_v5_subpel_taps[pc];
    const int16_t *tv = vp9enc_v5_subpel_taps[pr];
    const int h0 = th[0], h1 = th[1], h2 = th[2], h3 = th[3];
    const int h4 = th[4], h5 = th[5], h6 = th[6], h7 = th[7];
    uint8_t tmp[23][16]; /* lh + 7 rows */
    int ntmp = (int)lh + 7;
    for (int r = 0; r < ntmp; ++r) {
        const uint8_t *rp = base + (r - 3) * 104;
        uint8_t *dp = tmp[r];
        int qa0 = rp[-3], a1 = rp[-2], a2 = rp[-1], a3 = rp[0], a4 = rp[1], a5 = rp[2], a6 = rp[3];
        const uint8_t *np = rp + 4;
        for (unsigned c = 0u; c < lw; c += 8u) {
            int a7;
            #define VP9_MCL_2H(o, x0,x1,x2,x3,x4,x5,x6,x7) do { \
                x7 = np[o]; \
                int s = h0*x0 + h1*x1 + h2*x2 + h3*x3 + h4*x4 + h5*x5 + h6*x6 + h7*x7; \
                int v = (s + 64) >> 7; \
                dp[c + (o)] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); \
            } while (0)
            VP9_MCL_2H(0u, qa0,a1,a2,a3,a4,a5,a6,a7);
            VP9_MCL_2H(1u, a1,a2,a3,a4,a5,a6,a7,qa0);
            VP9_MCL_2H(2u, a2,a3,a4,a5,a6,a7,qa0,a1);
            VP9_MCL_2H(3u, a3,a4,a5,a6,a7,qa0,a1,a2);
            VP9_MCL_2H(4u, a4,a5,a6,a7,qa0,a1,a2,a3);
            VP9_MCL_2H(5u, a5,a6,a7,qa0,a1,a2,a3,a4);
            VP9_MCL_2H(6u, a6,a7,qa0,a1,a2,a3,a4,a5);
            VP9_MCL_2H(7u, a7,qa0,a1,a2,a3,a4,a5,a6);
            #undef VP9_MCL_2H
            np += 8;
        }
    }
    const int v0 = tv[0], v1 = tv[1], v2 = tv[2], v3 = tv[3];
    const int v4 = tv[4], v5 = tv[5], v6 = tv[6], v7 = tv[7];
    for (unsigned c = 0u; c < lw; ++c) {
        const uint8_t *rp = &tmp[3][c];
        uint8_t *dp = &out[c];
        int qa0 = rp[-48], a1 = rp[-32], a2 = rp[-16], a3 = rp[0], a4 = rp[16], a5 = rp[32], a6 = rp[48];
        const uint8_t *np = rp + 64;
        for (unsigned r = 0u; r < lh; r += 8u) {
            int a7;
            #define VP9_MCL_2V(o, x0,x1,x2,x3,x4,x5,x6,x7) do { \
                x7 = np[(o) * 16u]; \
                int s = v0*x0 + v1*x1 + v2*x2 + v3*x3 + v4*x4 + v5*x5 + v6*x6 + v7*x7; \
                int v = (s + 64) >> 7; \
                dp[(o) * 16u] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); \
            } while (0)
            VP9_MCL_2V(0u, qa0,a1,a2,a3,a4,a5,a6,a7);
            VP9_MCL_2V(1u, a1,a2,a3,a4,a5,a6,a7,qa0);
            VP9_MCL_2V(2u, a2,a3,a4,a5,a6,a7,qa0,a1);
            VP9_MCL_2V(3u, a3,a4,a5,a6,a7,qa0,a1,a2);
            VP9_MCL_2V(4u, a4,a5,a6,a7,qa0,a1,a2,a3);
            VP9_MCL_2V(5u, a5,a6,a7,qa0,a1,a2,a3,a4);
            VP9_MCL_2V(6u, a6,a7,qa0,a1,a2,a3,a4,a5);
            VP9_MCL_2V(7u, a7,qa0,a1,a2,a3,a4,a5,a6);
            #undef VP9_MCL_2V
            np += 128;
            dp += 128;
        }
    }
}

/* Regular 8-tap separable 16-phase chroma MC from 56x56 L1 window (origin at offset +11, +11). */
static __attribute__((noinline, unused)) void vp9_v5_mc_chroma_win(
    const uint8_t ref_c[56 * 56], unsigned cx0, unsigned cy0,
    unsigned cbw, unsigned cbh, Vp9V5Mv mv, uint8_t out[8 * 8])
{
    int ir = mv.row >> 4, ic = mv.col >> 4;
    int pr = mv.row & 15, pc = mv.col & 15;
    const uint8_t *base = &ref_c[(unsigned)((int)cy0 + 11 + ir) * 56u + (unsigned)((int)cx0 + 11 + ic)];

    if (pr == 0 && pc == 0) {
        for (unsigned r = 0u; r < cbh; ++r) {
            const uint8_t *rp = base + r * 56u;
            uint8_t *dp = &out[r * 8u];
            for (unsigned c = 0u; c < cbw; ++c) dp[c] = rp[c];
        }
        return;
    }
    if (pr == 0) {
        const int16_t *th = vp9enc_v5_subpel_taps[pc];
        const int t0 = th[0], t1 = th[1], t2 = th[2], t3 = th[3];
        const int t4 = th[4], t5 = th[5], t6 = th[6], t7 = th[7];
        for (unsigned r = 0u; r < cbh; ++r) {
            const uint8_t *rp = base + r * 56u;
            uint8_t *dp = &out[r * 8u];
            int qa0 = rp[-3], a1 = rp[-2], a2 = rp[-1], a3 = rp[0], a4 = rp[1], a5 = rp[2], a6 = rp[3];
            for (unsigned c = 0u; c < cbw; ++c) {
                int a7 = rp[c + 4u];
                int s = t0*qa0 + t1*a1 + t2*a2 + t3*a3 + t4*a4 + t5*a5 + t6*a6 + t7*a7;
                int v = (s + 64) >> 7;
                dp[c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
                qa0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6; a6 = a7;
            }
        }
        return;
    }
    if (pc == 0) {
        const int16_t *tv = vp9enc_v5_subpel_taps[pr];
        const int t0 = tv[0], t1 = tv[1], t2 = tv[2], t3 = tv[3];
        const int t4 = tv[4], t5 = tv[5], t6 = tv[6], t7 = tv[7];
        for (unsigned c = 0u; c < cbw; ++c) {
            const uint8_t *rp = base + c;
            uint8_t *dp = &out[c];
            int qa0 = rp[-168], a1 = rp[-112], a2 = rp[-56], a3 = rp[0], a4 = rp[56], a5 = rp[112], a6 = rp[168];
            const uint8_t *np = rp + 224;
            for (unsigned r = 0u; r < cbh; ++r) {
                int a7 = *np; np += 56;
                int s = t0*qa0 + t1*a1 + t2*a2 + t3*a3 + t4*a4 + t5*a5 + t6*a6 + t7*a7;
                int v = (s + 64) >> 7;
                *dp = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
                dp += 8;
                qa0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6; a6 = a7;
            }
        }
        return;
    }
    const int16_t *th = vp9enc_v5_subpel_taps[pc];
    const int16_t *tv = vp9enc_v5_subpel_taps[pr];
    const int h0 = th[0], h1 = th[1], h2 = th[2], h3 = th[3];
    const int h4 = th[4], h5 = th[5], h6 = th[6], h7 = th[7];
    uint8_t tmp[15][8];
    int ntmp = (int)cbh + 7;
    for (int r = 0; r < ntmp; ++r) {
        const uint8_t *rp = base + (r - 3) * 56;
        uint8_t *dp = tmp[r];
        int qa0 = rp[-3], a1 = rp[-2], a2 = rp[-1], a3 = rp[0], a4 = rp[1], a5 = rp[2], a6 = rp[3];
        for (unsigned c = 0u; c < cbw; ++c) {
            int a7 = rp[c + 4u];
            int s = h0*qa0 + h1*a1 + h2*a2 + h3*a3 + h4*a4 + h5*a5 + h6*a6 + h7*a7;
            int v = (s + 64) >> 7;
            dp[c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            qa0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6; a6 = a7;
        }
    }
    const int v0 = tv[0], v1 = tv[1], v2 = tv[2], v3 = tv[3];
    const int v4 = tv[4], v5 = tv[5], v6 = tv[6], v7 = tv[7];
    for (unsigned c = 0u; c < cbw; ++c) {
        const uint8_t *rp = &tmp[3][c];
        uint8_t *dp = &out[c];
        int qa0 = rp[-24], a1 = rp[-16], a2 = rp[-8], a3 = rp[0], a4 = rp[8], a5 = rp[16], a6 = rp[24];
        const uint8_t *np = rp + 32;
        for (unsigned r = 0u; r < cbh; ++r) {
            int a7 = *np; np += 8;
            int s = v0*qa0 + v1*a1 + v2*a2 + v3*a3 + v4*a4 + v5*a5 + v6*a6 + v7*a7;
            int v = (s + 64) >> 7;
            *dp = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            dp += 8;
            qa0 = a1; a1 = a2; a2 = a3; a3 = a4; a4 = a5; a5 = a6; a6 = a7;
        }
    }
}

/* L1-windowed integer SAD on 104x104 luma window with strict early-out. */
static inline uint32_t vp9_v5_u8_adiff(int a, int b)
{
    int d = a - b;
    int m = d >> 31;
    return (uint32_t)((d ^ m) - m);
}

/* Turbo 8-row (rstep=2 on lh==16) branchless-abs integer SAD. */
static __attribute__((noinline, unused)) uint32_t vp9_v5_sad_int_win(
    const uint8_t src_y[64 * 64], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, unsigned lw, unsigned lh, int dx, int dy, uint32_t max_sad)
{
    unsigned rstep = (lh == 16u) ? 2u : 1u;
    uint32_t lim = (rstep == 2u) ? (max_sad >> 1) : max_sad;
    uint32_t sad = 0u;
    const uint8_t *sp = &src_y[ly0 * 64u + lx0];
    const uint8_t *rp = &ref_y[(unsigned)((int)ly0 + 19 + dy) * 104u + (unsigned)((int)lx0 + 19 + dx)];
    for (unsigned r = 0u; r < lh; r += rstep) {
        for (unsigned c = 0u; c < lw; c += 4u) {
            sad += vp9_v5_u8_adiff(sp[c + 0u], rp[c + 0u])
                 + vp9_v5_u8_adiff(sp[c + 1u], rp[c + 1u])
                 + vp9_v5_u8_adiff(sp[c + 2u], rp[c + 2u])
                 + vp9_v5_u8_adiff(sp[c + 3u], rp[c + 3u]);
        }
        if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
        sp += 64u * rstep;
        rp += 104u * rstep;
    }
    return (rstep == 2u) ? (sad << 1) : sad;
}

/* Turbo 8-row ZERO-MULTIPLY half-pel & qpel bilinear subpel SAD (branchless abs). */
static __attribute__((noinline, unused)) uint32_t vp9_v5_sad_bilin_win(
    const uint8_t src_y[64 * 64], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, unsigned lw, unsigned lh,
    int tr, int tc, uint32_t max_sad)
{
    int ir = tr >> 3, ic = tc >> 3;
    int fr = tr & 7, fc = tc & 7;
    if (fr == 0 && fc == 0) {
        return vp9_v5_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, ic, ir, max_sad);
    }
    unsigned rstep = (lh == 16u) ? 2u : 1u;
    uint32_t lim = (rstep == 2u) ? (max_sad >> 1) : max_sad;
    const uint8_t *rp = &ref_y[(unsigned)((int)ly0 + 19 + ir) * 104u + (unsigned)((int)lx0 + 19 + ic)];
    const uint8_t *sp = &src_y[ly0 * 64u + lx0];
    uint32_t sad = 0u;

    if (fr == 0 && fc == 4) {
        for (unsigned r = 0u; r < lh; r += rstep) {
            for (unsigned c = 0u; c < lw; c += 4u) {
                int r0 = rp[c], r1 = rp[c + 1u], r2 = rp[c + 2u], r3 = rp[c + 3u], r4 = rp[c + 4u];
                sad += vp9_v5_u8_adiff(sp[c + 0u], (r0 + r1 + 1) >> 1)
                     + vp9_v5_u8_adiff(sp[c + 1u], (r1 + r2 + 1) >> 1)
                     + vp9_v5_u8_adiff(sp[c + 2u], (r2 + r3 + 1) >> 1)
                     + vp9_v5_u8_adiff(sp[c + 3u], (r3 + r4 + 1) >> 1);
            }
            if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
            sp += 64u * rstep; rp += 104u * rstep;
        }
        return (rstep == 2u) ? (sad << 1) : sad;
    }
    if (fr == 4 && fc == 0) {
        for (unsigned r = 0u; r < lh; r += rstep) {
            const uint8_t *rn = rp + 104u;
            for (unsigned c = 0u; c < lw; c += 4u) {
                sad += vp9_v5_u8_adiff(sp[c + 0u], ((int)rp[c + 0u] + (int)rn[c + 0u] + 1) >> 1)
                     + vp9_v5_u8_adiff(sp[c + 1u], ((int)rp[c + 1u] + (int)rn[c + 1u] + 1) >> 1)
                     + vp9_v5_u8_adiff(sp[c + 2u], ((int)rp[c + 2u] + (int)rn[c + 2u] + 1) >> 1)
                     + vp9_v5_u8_adiff(sp[c + 3u], ((int)rp[c + 3u] + (int)rn[c + 3u] + 1) >> 1);
            }
            if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
            sp += 64u * rstep; rp += 104u * rstep;
        }
        return (rstep == 2u) ? (sad << 1) : sad;
    }
    if (fr == 0) {
        int w0 = 8 - fc, w1 = fc;
        for (unsigned r = 0u; r < lh; r += rstep) {
            for (unsigned c = 0u; c < lw; c += 4u) {
                int r0 = rp[c], r1 = rp[c + 1u], r2 = rp[c + 2u], r3 = rp[c + 3u], r4 = rp[c + 4u];
                sad += vp9_v5_u8_adiff(sp[c + 0u], (w0 * r0 + w1 * r1 + 4) >> 3)
                     + vp9_v5_u8_adiff(sp[c + 1u], (w0 * r1 + w1 * r2 + 4) >> 3)
                     + vp9_v5_u8_adiff(sp[c + 2u], (w0 * r2 + w1 * r3 + 4) >> 3)
                     + vp9_v5_u8_adiff(sp[c + 3u], (w0 * r3 + w1 * r4 + 4) >> 3);
            }
            if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
            sp += 64u * rstep; rp += 104u * rstep;
        }
        return (rstep == 2u) ? (sad << 1) : sad;
    }
    if (fc == 0) {
        int w0 = 8 - fr, w1 = fr;
        for (unsigned r = 0u; r < lh; r += rstep) {
            const uint8_t *rn = rp + 104u;
            for (unsigned c = 0u; c < lw; c += 4u) {
                sad += vp9_v5_u8_adiff(sp[c + 0u], (w0 * (int)rp[c + 0u] + w1 * (int)rn[c + 0u] + 4) >> 3)
                     + vp9_v5_u8_adiff(sp[c + 1u], (w0 * (int)rp[c + 1u] + w1 * (int)rn[c + 1u] + 4) >> 3)
                     + vp9_v5_u8_adiff(sp[c + 2u], (w0 * (int)rp[c + 2u] + w1 * (int)rn[c + 2u] + 4) >> 3)
                     + vp9_v5_u8_adiff(sp[c + 3u], (w0 * (int)rp[c + 3u] + w1 * (int)rn[c + 3u] + 4) >> 3);
            }
            if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
            sp += 64u * rstep; rp += 104u * rstep;
        }
        return (rstep == 2u) ? (sad << 1) : sad;
    }
    int wy0 = 8 - fr, wy1 = fr, wx0 = 8 - fc, wx1 = fc;
    int w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    for (unsigned r = 0u; r < lh; r += rstep) {
        const uint8_t *rn = rp + 104u;
        for (unsigned c = 0u; c < lw; c += 4u) {
            int qa0 = rp[c], a1 = rp[c + 1u], a2 = rp[c + 2u], a3 = rp[c + 3u], a4 = rp[c + 4u];
            int b0 = rn[c], b1 = rn[c + 1u], b2 = rn[c + 2u], b3 = rn[c + 3u], b4 = rn[c + 4u];
            sad += vp9_v5_u8_adiff(sp[c + 0u], (w00 * qa0 + w01 * a1 + w10 * b0 + w11 * b1 + 32) >> 6)
                 + vp9_v5_u8_adiff(sp[c + 1u], (w00 * a1 + w01 * a2 + w10 * b1 + w11 * b2 + 32) >> 6)
                 + vp9_v5_u8_adiff(sp[c + 2u], (w00 * a2 + w01 * a3 + w10 * b2 + w11 * b3 + 32) >> 6)
                 + vp9_v5_u8_adiff(sp[c + 3u], (w00 * a3 + w01 * a4 + w10 * b3 + w11 * b4 + 32) >> 6);
        }
        if (sad > lim) return (rstep == 2u) ? (sad << 1) : sad;
        sp += 64u * rstep; rp += 104u * rstep;
    }
    return (rstep == 2u) ? (sad << 1) : sad;
}

/* V5-v2 Turbo integer axial diamond (max 3 iters, 8-row) + 4-axial half-pel + 4-axial qpel! */
static inline Vp9V5Mv vp9_v5_search_mv_win(
    const uint8_t src_y[64 * 64], const uint8_t ref_y[104 * 104],
    unsigned lx0, unsigned ly0, unsigned lw, unsigned lh,
    Vp9V5Mv nearest, unsigned base_q_idx, int allow_hp, int enable_subpel)
{
    int hp = allow_hp && vp9_v5_use_hp(nearest);
    uint32_t mv_weight = ((uint32_t)vp9enc_ac_step[base_q_idx] >> 3) + 1u;
    int cand_r[2] = { 0, vp9_v5_clamp_i((nearest.row + (nearest.row >= 0 ? 4 : -4)) / 8, -16, 16) };
    int cand_c[2] = { 0, vp9_v5_clamp_i((nearest.col + (nearest.col >= 0 ? 4 : -4)) / 8, -16, 16) };

    uint64_t visited[33];
    for (int i = 0; i < 33; ++i) visited[i] = 0ULL;

    int best_r = 0, best_c = 0;
    uint32_t best_cost = ~0u;
    int best_len = 0x7fffffff;

    for (int s = 0; s < 2; ++s) {
        int r = cand_r[s], c = cand_c[s];
        uint64_t bit = 1ULL << (unsigned)(c + 16);
        if (visited[r + 16] & bit) continue;
        visited[r + 16] |= bit;
        Vp9V5Mv m = { (int16_t)(r * 8), (int16_t)(c * 8) };
        uint32_t pen = mv_weight * vp9_v5_mv_diff_cost(m, nearest, hp);
        uint32_t lim = (best_cost > pen) ? (best_cost - pen) : 0u;
        uint32_t cost = vp9_v5_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, c, r, lim) + pen;
        int len = vp9_v5_abs_i(m.row - nearest.row) + vp9_v5_abs_i(m.col - nearest.col);
        if (cost < best_cost || (cost == best_cost && (len < best_len || (len == best_len && (r < best_r || (r == best_r && c < best_c)))))) {
            best_cost = cost; best_len = len; best_r = r; best_c = c;
        }
    }

    static const int8_t dirs[4][2] = { {-1, 0}, {1, 0}, {0, -1}, {0, 1} };
    for (int it = 0; it < 3; ++it) {
        int nr = best_r, nc = best_c;
        uint32_t ncost = best_cost;
        int nlen = best_len;
        for (int d = 0; d < 4; ++d) {
            int tr = best_r + dirs[d][0], tc = best_c + dirs[d][1];
            if (tr < -16 || tr > 16 || tc < -16 || tc > 16) continue;
            uint64_t bit = 1ULL << (unsigned)(tc + 16);
            if (visited[tr + 16] & bit) continue;
            visited[tr + 16] |= bit;
            Vp9V5Mv m = { (int16_t)(tr * 8), (int16_t)(tc * 8) };
            uint32_t pen = mv_weight * vp9_v5_mv_diff_cost(m, nearest, hp);
            if (pen > ncost) continue;
            uint32_t cost = vp9_v5_sad_int_win(src_y, ref_y, lx0, ly0, lw, lh, tc, tr, ncost - pen) + pen;
            int len = vp9_v5_abs_i(m.row - nearest.row) + vp9_v5_abs_i(m.col - nearest.col);
            if (cost < ncost || (cost == ncost && (len < nlen || (len == nlen && (tr < nr || (tr == nr && tc < nc)))))) {
                ncost = cost; nlen = len; nr = tr; nc = tc;
            }
        }
        if (ncost < best_cost) {
            best_cost = ncost; best_len = nlen; best_r = nr; best_c = nc;
        } else {
            break;
        }
    }

    int br = best_r * 8, bc = best_c * 8;
    if (!enable_subpel) {
        Vp9V5Mv out = { (int16_t)br, (int16_t)bc };
        return out;
    }

    const int steps[3] = { 4, 2, 1 };
    int nsteps = hp ? 3 : 2;
    for (int si = 0; si < nsteps; ++si) {
        int st = steps[si];
        int nr = br, nc = bc;
        uint32_t ncost = best_cost;
        int nlen = best_len;
        for (int d = 0; d < 4; ++d) {
            int tr = br + dirs[d][0] * st, tc = bc + dirs[d][1] * st;
            if (tr < -128 || tr > 128 || tc < -128 || tc > 128) continue;
            Vp9V5Mv m = { (int16_t)tr, (int16_t)tc };
            uint32_t pen = mv_weight * vp9_v5_mv_diff_cost(m, nearest, hp);
            if (pen > ncost) continue;
            uint32_t cost = vp9_v5_sad_bilin_win(src_y, ref_y, lx0, ly0, lw, lh, tr, tc, ncost - pen) + pen;
            int len = vp9_v5_abs_i(tr - nearest.row) + vp9_v5_abs_i(tc - nearest.col);
            if (cost < ncost || (cost == ncost && (len < nlen || (len == nlen && (tr < nr || (tr == nr && tc < nc)))))) {
                ncost = cost; nlen = len; nr = tr; nc = tc;
            }
        }
        best_cost = ncost; best_len = nlen; br = nr; bc = nc;
    }

    Vp9V5Mv out = { (int16_t)br, (int16_t)bc };
    return out;
}
#endif /* VP9ENC_NO_MC_ME */

#ifndef VP9ENC_NO_TILE_WRITER
/* ---------------- Bool-core V3-V5 Tile Writer (Key + Inter, HP MV) ---------------- */
static inline void vp9_v5_be_mv_comp(Vp9BoolEnc *be, int comp, int diff, int hp)
{
    static const int8_t mv_class_tree[20] = {
        0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10
    };
    unsigned sign = diff < 0 ? 1u : 0u;
    unsigned mag = (unsigned)(diff < 0 ? -diff : diff);
    vp9_be_write(be, sign, vp9enc_v2_mv_sign_probs[comp]);

    /* Decoder: value = mag_base + (whole << 3) + (frac << 1) + eighth + 1 */
    unsigned d = mag - 1u;
    unsigned eighth = d & 1u;
    unsigned frac = (d >> 1) & 3u;
    unsigned w = d >> 3;
    unsigned cls = 0u, whole = 0u;
    if (w < 2u) {
        cls = 0u;
        whole = w;
    } else {
        cls = 1u;
        while ((2u << cls) <= w) ++cls;
        whole = w - (1u << cls);
    }

    int path_node[10], path_bit[10], depth = 0;
    int cur = -(int)cls;
    while (cur != 0 || depth == 0) {
        int found = 0;
        for (int n = 0; n < 20; n += 2) {
            if (mv_class_tree[n] == cur) {
                path_node[depth] = n >> 1; path_bit[depth] = 0; depth++; cur = n; found = 1; break;
            }
            if (mv_class_tree[n + 1] == cur) {
                path_node[depth] = n >> 1; path_bit[depth] = 1; depth++; cur = n; found = 1; break;
            }
        }
        if (!found || cur == 0) break;
    }
    for (int i = depth - 1; i >= 0; --i) {
        vp9_be_write(be, (unsigned)path_bit[i], vp9enc_v2_mv_class_probs[comp][path_node[i]]);
    }

    const uint8_t *fr_p;
    uint8_t hp_p;
    if (cls == 0u) {
        vp9_be_write(be, whole & 1u, vp9enc_v2_mv_class0_probs[comp]);
        fr_p = vp9enc_v2_mv_class0_fr_probs[comp][whole & 1u];
        hp_p = vp9enc_v5_mv_class0_hp_probs[comp];
    } else {
        for (unsigned j = 0u; j < cls; ++j) {
            vp9_be_write(be, (whole >> j) & 1u, vp9enc_v2_mv_bits_probs[comp][j]);
        }
        fr_p = vp9enc_v2_mv_fr_probs[comp];
        hp_p = vp9enc_v5_mv_hp_probs[comp];
    }
    vp9_be_partition(be, frac, fr_p, 1, 1);
    if (hp) {
        vp9_be_write(be, eighth, hp_p);
    }
}

static inline void vp9_v5_be_mv_diff(Vp9BoolEnc *be, Vp9V5Mv mv, Vp9V5Mv pred, int allow_hp)
{
    int hp = allow_hp && vp9_v5_use_hp(pred);
    int dr = (int)mv.row - (int)pred.row;
    int dc = (int)mv.col - (int)pred.col;
    unsigned joint = ((dr != 0) ? 2u : 0u) | ((dc != 0) ? 1u : 0u);
    vp9_be_partition(be, joint, vp9enc_v2_mv_joint_probs, 1, 1);
    if (dr != 0) vp9_v5_be_mv_comp(be, 0, dr, hp);
    if (dc != 0) vp9_v5_be_mv_comp(be, 1, dc, hp);
}

typedef struct {
    unsigned width, height, mi_cols, mi_rows, sb_cols;
    unsigned sb_x0, sb_x1, mi_col0, mi_col1;
    int is_key, use_prev_mvs, allow_hp;
    uint8_t above_partition[VP9ENC_V5_MAX_PAD_COLS];
    uint8_t above_skip[VP9ENC_V5_MAX_PAD_COLS];
    uint8_t above_nonzero[3][2 * VP9ENC_V5_MAX_PAD_COLS];
    uint8_t left_partition[8];
    uint8_t left_skip[8];
    uint8_t left_nonzero[3][16];
    uint8_t abv_mode[VP9ENC_V5_MAX_SB_COLS][3][8];
    uint8_t abv_ref[VP9ENC_V5_MAX_SB_COLS][3][8];
    int16_t abv_mvr[VP9ENC_V5_MAX_SB_COLS][3][8];
    int16_t abv_mvc[VP9ENC_V5_MAX_SB_COLS][3][8];
    uint8_t pend_mode[3][8];
    uint8_t pend_ref[3][8];
    int16_t pend_mvr[3][8];
    int16_t pend_mvc[3][8];
    uint8_t left_mode[8][8];
    uint8_t left_ref[8][8];
    int16_t left_mvr[8][8];
    int16_t left_mvc[8][8];
    Vp9V5SbMiMeta cur_mi;
    Vp9V5SbMiMeta prev_sb_mi;
} Vp9V5TileCtx;

static inline void vp9_v5_tile_ctx_init_col(Vp9V5TileCtx *ctx, unsigned width, unsigned height,
                                            unsigned sb_x0, unsigned sb_x1,
                                            int is_key, int use_prev_mvs, int allow_hp)
{
    ctx->width = width;
    ctx->height = height;
    ctx->mi_cols = (width + 7u) >> 3;
    ctx->mi_rows = (height + 7u) >> 3;
    ctx->sb_cols = (ctx->mi_cols + 7u) >> 3;
    ctx->sb_x0 = sb_x0;
    ctx->sb_x1 = sb_x1;
    ctx->mi_col0 = sb_x0 * 8u;
    ctx->mi_col1 = (sb_x1 * 8u < ctx->mi_cols) ? (sb_x1 * 8u) : ctx->mi_cols;
    ctx->is_key = is_key;
    ctx->use_prev_mvs = use_prev_mvs;
    ctx->allow_hp = allow_hp;
    unsigned pad_cols = ctx->sb_cols * 8u;
    for (unsigned i = 0u; i < pad_cols; ++i) {
        ctx->above_partition[i] = 0u;
        ctx->above_skip[i] = 0u;
    }
    for (unsigned p = 0u; p < 3u; ++p) {
        for (unsigned i = 0u; i < 2u * pad_cols; ++i) ctx->above_nonzero[p][i] = 0u;
    }
    for (unsigned s = 0u; s < ctx->sb_cols; ++s) {
        for (unsigned rr = 0u; rr < 3u; ++rr) {
            for (unsigned cc = 0u; cc < 8u; ++cc) {
                ctx->abv_mode[s][rr][cc] = 0u;
                ctx->abv_ref[s][rr][cc] = 0u;
                ctx->abv_mvr[s][rr][cc] = 0;
                ctx->abv_mvc[s][rr][cc] = 0;
            }
        }
    }
}

static inline void vp9_v5_tile_ctx_init(Vp9V5TileCtx *ctx, unsigned width, unsigned height,
                                        int is_key, int use_prev_mvs, int allow_hp)
{
    unsigned mi_cols = (width + 7u) >> 3;
    unsigned sb_cols = (mi_cols + 7u) >> 3;
    vp9_v5_tile_ctx_init_col(ctx, width, height, 0u, sb_cols, is_key, use_prev_mvs, allow_hp);
}

static inline void vp9_v5_tile_begin_sb_row(Vp9V5TileCtx *ctx)
{
    for (unsigned i = 0u; i < 8u; ++i) {
        ctx->left_partition[i] = 0u;
        ctx->left_skip[i] = 0u;
        for (unsigned j = 0u; j < 8u; ++j) {
            ctx->left_mode[i][j] = 0u;
            ctx->left_ref[i][j] = 0u;
            ctx->left_mvr[i][j] = 0;
            ctx->left_mvc[i][j] = 0;
        }
    }
    for (unsigned p = 0u; p < 3u; ++p) {
        for (unsigned i = 0u; i < 16u; ++i) ctx->left_nonzero[p][i] = 0u;
    }
}

static inline void vp9_v5_tile_fetch_mi(
    const Vp9V5TileCtx *ctx, unsigned sbx, int lr, int lc,
    uint8_t *mode_out, uint8_t *ref_out, Vp9V5Mv *mv_out)
{
    if (lr >= 0 && lc >= 0) {
        unsigned idx = (unsigned)lr * 8u + (unsigned)lc;
        *mode_out = ctx->cur_mi.mode[idx];
        *ref_out = ctx->cur_mi.ref[idx];
        mv_out->row = ctx->cur_mi.mv_row[idx];
        mv_out->col = ctx->cur_mi.mv_col[idx];
    } else if (lr >= 0 && lc < 0) {
        unsigned cc = (unsigned)(lc + 8);
        *mode_out = ctx->left_mode[(unsigned)lr][cc];
        *ref_out = ctx->left_ref[(unsigned)lr][cc];
        mv_out->row = ctx->left_mvr[(unsigned)lr][cc];
        mv_out->col = ctx->left_mvc[(unsigned)lr][cc];
    } else if (lr < 0 && lc >= 0) {
        unsigned rr = (unsigned)(lr + 3);
        *mode_out = ctx->abv_mode[sbx][rr][(unsigned)lc];
        *ref_out = ctx->abv_ref[sbx][rr][(unsigned)lc];
        mv_out->row = ctx->abv_mvr[sbx][rr][(unsigned)lc];
        mv_out->col = ctx->abv_mvc[sbx][rr][(unsigned)lc];
    } else {
        unsigned rr = (unsigned)(lr + 3);
        unsigned cc = (unsigned)(lc + 8);
        *mode_out = ctx->abv_mode[sbx - 1u][rr][cc];
        *ref_out = ctx->abv_ref[sbx - 1u][rr][cc];
        mv_out->row = ctx->abv_mvr[sbx - 1u][rr][cc];
        mv_out->col = ctx->abv_mvc[sbx - 1u][rr][cc];
    }
}

static inline unsigned vp9_v5_tile_mv_cands(
    const Vp9V5TileCtx *ctx, unsigned sbx, unsigned sby,
    unsigned bx_mi, unsigned by_mi, unsigned bw_mi, unsigned bh_mi,
    Vp9V5Mv out_base[2])
{
    static const uint8_t mode_weight[14] = {9,9,9,9,9,9,9,9,9,9,0,0,3,1};
    static const uint8_t inter_ctx[19] = {2,3,4,1,3,0,0,0,0,5,5,0,5,0,0,0,0,0,6};
    const int8_t (*offs)[2] = (bw_mi == 2u && bh_mi == 2u) ? vp9enc_v2_mv_off_16x16 : vp9enc_v2_mv_off_8x8;
    unsigned r = sby * 8u + by_mi, c = sbx * 8u + bx_mi;
    Vp9V5Mv list[2] = { {0, 0}, {0, 0} };
    unsigned count = 0u, mode_sum = 0u;

    for (unsigned i = 0u; i < 8u; ++i) {
        int dr = offs[i][0], dc = offs[i][1];
        int nr = (int)r + dr, nc = (int)c + dc;
        if (nr < 0 || nr >= (int)ctx->mi_rows || nc < (int)ctx->mi_col0 || nc >= (int)ctx->mi_col1) continue;
        uint8_t nmode = 0u, nref = 0u;
        Vp9V5Mv nmv = {0, 0};
        vp9_v5_tile_fetch_mi(ctx, sbx, (int)by_mi + dr, (int)bx_mi + dc, &nmode, &nref, &nmv);
        if (i < 2u) mode_sum += mode_weight[nmode];
        if (nref == VP9_V2_REF_LAST) {
            if (count < 2u && (count == 0u || list[0].row != nmv.row || list[0].col != nmv.col)) {
                list[count++] = nmv;
            }
        }
    }
    if (ctx->use_prev_mvs) {
        unsigned pidx = by_mi * 8u + bx_mi;
        if (ctx->prev_sb_mi.ref[pidx] == VP9_V2_REF_LAST) {
            Vp9V5Mv pmv = { ctx->prev_sb_mi.mv_row[pidx], ctx->prev_sb_mi.mv_col[pidx] };
            if (count < 2u && (count == 0u || list[0].row != pmv.row || list[0].col != pmv.col)) {
                list[count++] = pmv;
            }
        }
    }
    for (unsigned i = 0u; i < 2u; ++i) {
        list[i] = vp9_v5_clamp_mv(ctx->mi_rows, ctx->mi_cols, r, c, bh_mi, bw_mi, list[i], 128);
        out_base[i] = vp9_v5_best_prec(ctx->mi_rows, ctx->mi_cols, r, c, bh_mi, bw_mi, ctx->allow_hp, list[i]);
    }
    return inter_ctx[mode_sum];
}

static inline void vp9_v5_tile_write_block(
    Vp9BoolEnc *be, Vp9V5TileCtx *ctx, const Vp9V5SbRecord *rec,
    unsigned sbx, unsigned sby, unsigned r, unsigned c, unsigned bw_mi, unsigned bh_mi)
{
    unsigned r_sb = r & 7u, c_sb = c & 7u;
    unsigned idx = r_sb * 8u + c_sb;
    unsigned mode = rec->mi.mode[idx];
    unsigned ref = rec->mi.ref[idx];
    unsigned uv_mode = rec->uv_mode[idx];
    unsigned skip = rec->skip[idx];
    Vp9V5Mv mv = { rec->mi.mv_row[idx], rec->mi.mv_col[idx] };
    int is_inter = (ref != VP9_V2_REF_INTRA);

    uint8_t a_mode = 0u, a_ref = 0u, l_mode = 0u, l_ref = 0u;
    Vp9V5Mv dummy_mv;
    int has_a = (r > 0u), has_l = (c > ctx->mi_col0);
    if (has_a) vp9_v5_tile_fetch_mi(ctx, sbx, (int)r_sb - 1, (int)c_sb, &a_mode, &a_ref, &dummy_mv);
    if (has_l) vp9_v5_tile_fetch_mi(ctx, sbx, (int)r_sb, (int)c_sb - 1, &l_mode, &l_ref, &dummy_mv);

    unsigned a_skip = has_a ? ctx->above_skip[c] : 0u;
    unsigned l_skip = has_l ? ctx->left_skip[r_sb] : 0u;
    vp9_be_write(be, skip, vp9enc_skip_probs[a_skip + l_skip]);

    if (!ctx->is_key) {
        unsigned ictx;
        if (has_a && has_l) {
            unsigned ic = (a_ref == VP9_V2_REF_INTRA) + (l_ref == VP9_V2_REF_INTRA);
            ictx = (ic == 2u) ? 3u : ic;
        } else {
            int n_intra = (has_a && a_ref == VP9_V2_REF_INTRA) || (has_l && l_ref == VP9_V2_REF_INTRA);
            ictx = n_intra ? 2u : 0u;
        }
        vp9_be_write(be, (unsigned)is_inter, vp9enc_v2_is_inter_probs[ictx]);
    }

    if (is_inter) {
        int ai = has_a && a_ref != VP9_V2_REF_INTRA;
        int li = has_l && l_ref != VP9_V2_REF_INTRA;
        unsigned sctx = (!ai && !li) ? 2u : 4u;
        vp9_be_write(be, 0u, vp9enc_v2_single_ref_probs[sctx][0]);

        Vp9V5Mv base_mv[2];
        unsigned mode_ctx = vp9_v5_tile_mv_cands(ctx, sbx, sby, c_sb, r_sb, bw_mi, bh_mi, base_mv);
        const uint8_t *mp = vp9enc_v2_inter_mode_probs[mode_ctx];
        if (mode == VP9_V2_ZEROMV) {
            vp9_be_write(be, 0u, mp[0]);
        } else if (mode == VP9_V2_NEARESTMV) {
            vp9_be_write(be, 1u, mp[0]);
            vp9_be_write(be, 0u, mp[1]);
        } else if (mode == VP9_V2_NEARMV) {
            vp9_be_write(be, 1u, mp[0]);
            vp9_be_write(be, 1u, mp[1]);
            vp9_be_write(be, 0u, mp[2]);
        } else {
            vp9_be_write(be, 1u, mp[0]);
            vp9_be_write(be, 1u, mp[1]);
            vp9_be_write(be, 1u, mp[2]);
            vp9_v5_be_mv_diff(be, mv, base_mv[0], ctx->allow_hp);
        }
    } else {
        if (ctx->is_key) {
            vp9_be_intra_mode(be, mode, vp9enc_intra_y[a_mode][l_mode]);
            vp9_be_intra_mode(be, uv_mode, vp9enc_intra_uv[mode]);
        } else {
            unsigned yg = (bw_mi == 2u && bh_mi == 2u) ? 2u : 1u;
            vp9_be_intra_mode(be, mode, vp9enc_v2_y_mode_probs[yg]);
            vp9_be_intra_mode(be, uv_mode, vp9enc_v2_uv_mode_probs[mode]);
        }
    }

    for (unsigned plane = 0u; plane < 3u; ++plane) {
        unsigned sub = (plane != 0u);
        unsigned n4w = bw_mi << (1u - sub), n4h = bh_mi << (1u - sub);
        unsigned scale = 2u >> sub;
        unsigned end_x = ctx->mi_cols * scale, end_y = ctx->mi_rows * scale;
        unsigned tx_type = (!plane && !is_inter) ? (unsigned)vp9enc_mode_tx_type[mode] : (unsigned)VP9_DCT_DCT;

        for (unsigned y = 0u; y < n4h; ++y) {
            for (unsigned x = 0u; x < n4w; ++x) {
                unsigned x4 = c * scale + x, y4 = r * scale + y;
                unsigned nz = 0u;
                if (x4 < end_x && y4 < end_y && !skip) {
                    unsigned dc_ctx = ctx->above_nonzero[plane][x4]
                                    + ctx->left_nonzero[plane][y4 & (8u * scale - 1u)];
                    unsigned x4_sb = c_sb * scale + x, y4_sb = r_sb * scale + y;
                    const int16_t *lvls = (plane == 0u) ? &rec->levels_y[(y4_sb * 16u + x4_sb) * 16u]
                                        : (plane == 1u) ? &rec->levels_u[(y4_sb * 8u + x4_sb) * 16u]
                                                        : &rec->levels_v[(y4_sb * 8u + x4_sb) * 16u];
                    nz = vp9_be_tokens_4x4(be, lvls, sub, (unsigned)is_inter, tx_type, dc_ctx);
                }
                ctx->above_nonzero[plane][x4] = (uint8_t)nz;
                ctx->left_nonzero[plane][y4 & (8u * scale - 1u)] = (uint8_t)nz;
            }
        }
    }

    unsigned w_vis = (bw_mi < ctx->mi_cols - c) ? bw_mi : (ctx->mi_cols - c);
    unsigned h_vis = (bh_mi < ctx->mi_rows - r) ? bh_mi : (ctx->mi_rows - r);
    for (unsigned x = 0u; x < w_vis; ++x) ctx->above_skip[c + x] = (uint8_t)skip;
    for (unsigned y = 0u; y < h_vis; ++y) ctx->left_skip[r_sb + y] = (uint8_t)skip;
    for (unsigned dy = 0u; dy < h_vis; ++dy) {
        for (unsigned dx = 0u; dx < w_vis; ++dx) {
            unsigned mi_i = (r_sb + dy) * 8u + (c_sb + dx);
            ctx->cur_mi.mode[mi_i] = (uint8_t)mode;
            ctx->cur_mi.ref[mi_i] = (uint8_t)ref;
            ctx->cur_mi.mv_row[mi_i] = is_inter ? mv.row : 0;
            ctx->cur_mi.mv_col[mi_i] = is_inter ? mv.col : 0;
        }
    }
}

static inline void vp9_v5_tile_write_partition(
    Vp9BoolEnc *be, Vp9V5TileCtx *ctx, const Vp9V5SbRecord *rec,
    unsigned sbx, unsigned sby, unsigned r, unsigned c, unsigned log_size)
{
    if (r >= ctx->mi_rows || c >= ctx->mi_cols) return;
    unsigned count = 1u << log_size, half = count >> 1, r_sb = r & 7u;
    unsigned above = 0u, left = 0u;
    for (unsigned i = 0u; i < count; ++i) {
        above |= ctx->above_partition[c + i];
        left |= ctx->left_partition[r_sb + i];
    }
    unsigned mask = 1u << (3u - log_size);
    unsigned pctx = 4u * log_size + 2u * ((left & mask) != 0u) + ((above & mask) != 0u);
    int rows = (r + half < ctx->mi_rows), cols = (c + half < ctx->mi_cols);
    const uint8_t *p = ctx->is_key ? vp9enc_intra_partition[pctx] : vp9enc_v2_partition_probs[pctx];

    if (log_size == 0u) {
        vp9_be_partition(be, VP9_PART_NONE, p, 1, 1);
        vp9_v5_tile_write_block(be, ctx, rec, sbx, sby, r, c, 1u, 1u);
        ctx->above_partition[c] = 15u >> 1;
        ctx->left_partition[r_sb] = 15u >> 1;
        return;
    }
    if (log_size == 1u && rows && cols) {
        vp9_be_partition(be, VP9_PART_NONE, p, 1, 1);
        vp9_v5_tile_write_block(be, ctx, rec, sbx, sby, r, c, 2u, 2u);
        for (unsigned i = 0u; i < 2u; ++i) {
            ctx->above_partition[c + i] = 15u >> 2;
            ctx->left_partition[r_sb + i] = 15u >> 2;
        }
        return;
    }
    vp9_be_partition(be, VP9_PART_SPLIT, p, rows, cols);
    vp9_v5_tile_write_partition(be, ctx, rec, sbx, sby, r, c, log_size - 1u);
    vp9_v5_tile_write_partition(be, ctx, rec, sbx, sby, r, c + half, log_size - 1u);
    vp9_v5_tile_write_partition(be, ctx, rec, sbx, sby, r + half, c, log_size - 1u);
    vp9_v5_tile_write_partition(be, ctx, rec, sbx, sby, r + half, c + half, log_size - 1u);
}

static inline void vp9_v5_tile_write_sb(
    Vp9BoolEnc *be, Vp9V5TileCtx *ctx, const Vp9V5SbRecord *rec,
    unsigned sb_x, unsigned sb_y)
{
    if (sb_x == ctx->sb_x0) vp9_v5_tile_begin_sb_row(ctx);
    for (unsigned i = 0u; i < 64u; ++i) {
        ctx->cur_mi.mode[i] = 0u;
        ctx->cur_mi.ref[i] = 0u;
        ctx->cur_mi.mv_row[i] = 0;
        ctx->cur_mi.mv_col[i] = 0;
    }
    vp9_v5_tile_write_partition(be, ctx, rec, sb_x, sb_y, sb_y * 8u, sb_x * 8u, 3u);

    if (sb_x > ctx->sb_x0) {
        for (unsigned rr = 0u; rr < 3u; ++rr) {
            for (unsigned cc = 0u; cc < 8u; ++cc) {
                ctx->abv_mode[sb_x - 1u][rr][cc] = ctx->pend_mode[rr][cc];
                ctx->abv_ref[sb_x - 1u][rr][cc] = ctx->pend_ref[rr][cc];
                ctx->abv_mvr[sb_x - 1u][rr][cc] = ctx->pend_mvr[rr][cc];
                ctx->abv_mvc[sb_x - 1u][rr][cc] = ctx->pend_mvc[rr][cc];
            }
        }
    }
    for (unsigned rr = 0u; rr < 3u; ++rr) {
        for (unsigned cc = 0u; cc < 8u; ++cc) {
            unsigned idx = (rr + 5u) * 8u + cc;
            ctx->pend_mode[rr][cc] = ctx->cur_mi.mode[idx];
            ctx->pend_ref[rr][cc] = ctx->cur_mi.ref[idx];
            ctx->pend_mvr[rr][cc] = ctx->cur_mi.mv_row[idx];
            ctx->pend_mvc[rr][cc] = ctx->cur_mi.mv_col[idx];
        }
    }
    if (sb_x + 1u == ctx->sb_x1) {
        for (unsigned rr = 0u; rr < 3u; ++rr) {
            for (unsigned cc = 0u; cc < 8u; ++cc) {
                ctx->abv_mode[sb_x][rr][cc] = ctx->pend_mode[rr][cc];
                ctx->abv_ref[sb_x][rr][cc] = ctx->pend_ref[rr][cc];
                ctx->abv_mvr[sb_x][rr][cc] = ctx->pend_mvr[rr][cc];
                ctx->abv_mvc[sb_x][rr][cc] = ctx->pend_mvc[rr][cc];
            }
        }
    }
    for (unsigned rr = 0u; rr < 8u; ++rr) {
        for (unsigned cc = 0u; cc < 8u; ++cc) {
            unsigned idx = rr * 8u + cc;
            ctx->left_mode[rr][cc] = ctx->cur_mi.mode[idx];
            ctx->left_ref[rr][cc] = ctx->cur_mi.ref[idx];
            ctx->left_mvr[rr][cc] = ctx->cur_mi.mv_row[idx];
            ctx->left_mvc[rr][cc] = ctx->cur_mi.mv_col[idx];
        }
    }
}
#endif /* VP9ENC_NO_TILE_WRITER */

/* ---------------- Stage V5 Frame-Level Rate Control (64-bit integer) ---------------- */
typedef struct {
    int64_t debt;
    int64_t rem;
    uint32_t cur_qindex;
    uint32_t last_committed_tag;
    uint32_t pad[10]; /* 64 B aligned for device DRAM persistence */
} Vp9V5RateControl;

static inline void vp9_v5_rc_init(Vp9V5RateControl *rc, uint32_t init_q)
{
    rc->debt = 0;
    rc->rem = 0;
    rc->cur_qindex = init_q;
    rc->last_committed_tag = 0u;
    for (unsigned i = 0u; i < 10u; ++i) rc->pad[i] = 0u;
}

/* Update 64-bit debt controller once per committed frame tag (DESIGN-VP9-ENC.md §V5).
 * Idempotent on repeated commit attempts with the same frame_tag!
 */
static inline void vp9_v5_rc_commit(
    Vp9V5RateControl *rc, uint32_t frame_tag, uint32_t committed_payload_bytes,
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

    rc->debt = debt;
    rc->rem = rem;
    rc->cur_qindex = (uint32_t)next_q;
    rc->last_committed_tag = frame_tag;
}

#endif /* VP9ENC_V5_TILE_H */
