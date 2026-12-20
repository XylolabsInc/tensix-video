// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef A3_CDF
#define A3_CDF 1
#endif
#ifndef A3_CDEF
#define A3_CDEF 1
#endif
#ifndef A3_CDEF_NUM
#define A3_CDEF_NUM 10
#endif
#ifndef AV1ENC_EC_H
#define AV1ENC_EC_H
#include <stdint.h>

/* Freestanding AV1 Spec v1.0.0 OBU bit writer and 15-bit symbol range encoder (1x2 tile bands). */

typedef struct {
    uint8_t *buf;
    uint32_t cap;
    uint32_t byte_pos;
    uint8_t cur;
    uint8_t bit_pos;
    int overflow;
} Av1BitWriter;

static inline void av1_bw_init(Av1BitWriter *w, uint8_t *buf, uint32_t cap) {
    w->buf = buf; w->cap = cap; w->byte_pos = 0; w->cur = 0; w->bit_pos = 0; w->overflow = 0;
}

static inline void av1_bw_bit(Av1BitWriter *w, uint32_t bit) {
    w->cur = (uint8_t)((w->cur << 1) | (bit & 1u));
    if (++w->bit_pos == 8u) {
        if (w->byte_pos < w->cap) w->buf[w->byte_pos++] = w->cur;
        else w->overflow = 1;
        w->cur = 0;
        w->bit_pos = 0;
    }
}

static inline void av1_bw_bits(Av1BitWriter *w, uint32_t val, unsigned n) {
    for (unsigned i = n; i > 0u; --i) av1_bw_bit(w, (val >> (i - 1u)) & 1u);
}

static inline void av1_bw_align(Av1BitWriter *w) {
    while (w->bit_pos) av1_bw_bit(w, 0);
}

static inline void av1_bw_trailing(Av1BitWriter *w) {
    av1_bw_bit(w, 1);
    av1_bw_align(w);
}

static inline uint32_t av1_leb128_write(uint8_t *dst, uint32_t val) {
    uint32_t n = 0;
    do {
        uint8_t b = (uint8_t)(val & 0x7fu);
        val >>= 7;
        if (val) b |= 0x80u;
        dst[n++] = b;
    } while (val);
    return n;
}

static inline uint32_t av1_tile_log2(uint32_t blk, uint32_t target) {
    uint32_t k = 0;
    while ((blk << k) < target) ++k;
    return k;
}

#ifndef AV1_CIF_2X2
#define AV1_CIF_2X2 1
#endif
static inline uint32_t av1enc_tile_cols_log2(uint32_t sb_cols) {
    if (sb_cols >= 12u) return 2u;       /* 4 tile cols on 720p/1080p (5 SBs/tile on 720p) */
    if (AV1_CIF_2X2 && sb_cols >= 6u) return 1u; /* optional 2 tile cols on CIF */
    return 0u;
}
static inline uint32_t av1enc_tile_rows_log2(uint32_t sb_rows) {
    return (sb_rows >= 12u) ? 2u : ((sb_rows >= 4u) ? 1u : 0u);
}
static inline uint32_t av1enc_tile_cols(uint32_t sb_cols) {
    uint32_t lg = av1enc_tile_cols_log2(sb_cols);
    uint32_t tw = (sb_cols + (1u << lg) - 1u) >> lg;
    return (sb_cols + tw - 1u) / tw;
}
static inline uint32_t av1enc_tile_rows(uint32_t sb_rows) {
    uint32_t lg = av1enc_tile_rows_log2(sb_rows);
    uint32_t th = (sb_rows + (1u << lg) - 1u) >> lg;
    return (sb_rows + th - 1u) / th;
}
static inline uint32_t av1enc_tile_width_sb(uint32_t sb_cols) {
    uint32_t lg = av1enc_tile_cols_log2(sb_cols);
    return (sb_cols + (1u << lg) - 1u) >> lg;
}
static inline uint32_t av1enc_tile_height_sb(uint32_t sb_rows) {
    uint32_t lg = av1enc_tile_rows_log2(sb_rows);
    return (sb_rows + (1u << lg) - 1u) >> lg;
}

/* Write Temporal Delimiter OBU (2 bytes: 0x12 0x00). */
static inline uint32_t av1enc_write_td_obu(uint8_t *dst) {
    dst[0] = 0x12u; /* OBU_TEMPORAL_DELIMITER=2, has_size=1 */
    dst[1] = 0x00u;
    return 2u;
}

/* Write Main 8-bit 4:2:0 64x64-SB Sequence Header OBU (section 5.5). */
static inline uint32_t av1enc_write_seq_obu(uint8_t *dst, uint32_t width, uint32_t height) {
    uint8_t body[32];
    Av1BitWriter w;
    av1_bw_init(&w, body, sizeof(body));
    av1_bw_bits(&w, 0u, 3);             /* seq_profile = 0 (Main) */
    av1_bw_bit(&w, 0u);                 /* still_picture = 0 */
    av1_bw_bit(&w, 0u);                 /* reduced_still_picture_header = 0 */
    av1_bw_bit(&w, 0u);                 /* timing_info_present_flag = 0 */
    av1_bw_bit(&w, 0u);                 /* initial_display_delay_present_flag = 0 */
    av1_bw_bits(&w, 0u, 5);             /* operating_points_cnt_minus_1 = 0 */
    av1_bw_bits(&w, 0u, 12);            /* operating_point_idc[0] = 0 */
    av1_bw_bits(&w, 31u, 5);            /* seq_level_idx[0] = 31 (max params) */
    av1_bw_bit(&w, 0u);                 /* seq_tier[0] = 0 */
    av1_bw_bits(&w, 11u, 4);            /* frame_width_bits_minus_1 = 11 (12 bits) */
    av1_bw_bits(&w, 11u, 4);            /* frame_height_bits_minus_1 = 11 (12 bits) */
    av1_bw_bits(&w, width - 1u, 12);    /* max_frame_width_minus_1 */
    av1_bw_bits(&w, height - 1u, 12);   /* max_frame_height_minus_1 */
    av1_bw_bit(&w, 0u);                 /* frame_id_numbers_present_flag = 0 */
    av1_bw_bit(&w, 0u);                 /* use_128x128_superblock = 0 (64x64 SBs) */
    av1_bw_bit(&w, 0u);                 /* enable_filter_intra = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_intra_edge_filter = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_interintra_compound = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_masked_compound = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_warped_motion = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_dual_filter = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_order_hint = 0 */
    av1_bw_bit(&w, 0u);                 /* seq_choose_screen_content_tools = 0 */
    av1_bw_bit(&w, 0u);                 /* seq_force_screen_content_tools = 0 */
    av1_bw_bit(&w, 0u);                 /* enable_superres = 0 */
    av1_bw_bit(&w, A3_CDEF ? 1u : 0u);  /* enable_cdef */
    av1_bw_bit(&w, 0u);                 /* enable_restoration = 0 */
    av1_bw_bit(&w, 0u);                 /* high_bitdepth = 0 (8-bit) */
    av1_bw_bit(&w, 0u);                 /* mono_chrome = 0 (4:2:0) */
    av1_bw_bit(&w, 0u);                 /* color_description_present_flag = 0 */
    av1_bw_bit(&w, 0u);                 /* color_range = 0 */
    av1_bw_bits(&w, 0u, 2);             /* chroma_sample_position = 0 */
    av1_bw_bit(&w, 0u);                 /* separate_uv_delta_q = 0 */
    av1_bw_bit(&w, 0u);                 /* film_grain_params_present = 0 */
    av1_bw_trailing(&w);
    dst[0] = 0x0au; /* OBU_SEQUENCE_HEADER=1, has_size=1 */
    uint32_t sz_len = av1_leb128_write(dst + 1u, w.byte_pos);
    for (uint32_t i = 0; i < w.byte_pos; ++i) dst[1u + sz_len + i] = body[i];
    return 1u + sz_len + w.byte_pos;
}

/* Write byte-aligned KEY/INTER frame uncompressed header body (section 5.9). */
static inline uint32_t av1enc_write_frame_header(uint8_t *dst, uint32_t cap,
                                                 uint32_t width, uint32_t height,
                                                 uint32_t base_q_idx, uint32_t is_inter,
                                                 uint32_t lf_level, uint32_t allow_hp_mv) {
    Av1BitWriter w;
    av1_bw_init(&w, dst, cap);
    av1_bw_bit(&w, 0u);                         /* show_existing_frame = 0 */
    av1_bw_bits(&w, is_inter ? 1u : 0u, 2);     /* frame_type = KEY(0) or INTER(1) */
    av1_bw_bit(&w, 1u);                         /* show_frame = 1 */
    if (is_inter) {
        av1_bw_bit(&w, A3_CDF ? 0u : 1u);       /* error_resilient_mode */
    }
    av1_bw_bit(&w, 0u);                         /* disable_cdf_update = 0 */
    av1_bw_bit(&w, 0u);                         /* frame_size_override_flag = 0 */
    if (is_inter && A3_CDF) {
        av1_bw_bits(&w, 0u, 3);                 /* primary_ref_frame = 0 (LAST) */
    }
    if (is_inter) {
        av1_bw_bits(&w, 0x01u, 8);              /* refresh_frame_flags = 1 (slot 0 only) */
        for (unsigned i = 0; i < 7u; ++i) av1_bw_bits(&w, 0u, 3);
        av1_bw_bit(&w, 0u);                     /* render_and_frame_size_different = 0 */
        av1_bw_bit(&w, allow_hp_mv ? 1u : 0u);  /* allow_high_precision_mv */
        av1_bw_bit(&w, 0u);                     /* is_filter_switchable = 0 */
        av1_bw_bits(&w, 0u, 2);                 /* interpolation_filter = EIGHTTAP(0) */
        av1_bw_bit(&w, 0u);                     /* is_motion_mode_switchable = 0 */
    } else {
        av1_bw_bit(&w, 0u);                     /* render_and_frame_size_different = 0 */
    }
    av1_bw_bit(&w, A3_CDF ? 0u : 1u);           /* disable_frame_end_update_cdf */

    /* tile_info(): 1x2 uniform horizontal tile bands when sb_rows >= 4 (else 1x1). */
    uint32_t mi_cols = 2u * ((width + 7u) >> 3);
    uint32_t mi_rows = 2u * ((height + 7u) >> 3);
    uint32_t sb_cols = (mi_cols + 15u) >> 4;
    uint32_t sb_rows = (mi_rows + 15u) >> 4;
    uint32_t max_cols = av1_tile_log2(1u, sb_cols < 64u ? sb_cols : 64u);
    uint32_t max_rows = av1_tile_log2(1u, sb_rows < 64u ? sb_rows : 64u);
    uint32_t tcols_log2 = av1enc_tile_cols_log2(sb_cols);
    if (tcols_log2 > max_cols) tcols_log2 = max_cols;
    uint32_t trows_log2 = av1enc_tile_rows_log2(sb_rows);
    if (trows_log2 > max_rows) trows_log2 = max_rows;
    av1_bw_bit(&w, 1u);                         /* uniform_tile_spacing_flag = 1 */
    for (uint32_t k = 0u; k < tcols_log2; ++k) av1_bw_bit(&w, 1u);
    if (tcols_log2 < max_cols) av1_bw_bit(&w, 0u);
    for (uint32_t k = 0u; k < trows_log2; ++k) av1_bw_bit(&w, 1u);
    if (trows_log2 < max_rows) av1_bw_bit(&w, 0u);
    if (tcols_log2 > 0u || trows_log2 > 0u) {
        av1_bw_bits(&w, 0u, tcols_log2 + trows_log2); /* context_update_tile_id = 0 */
        av1_bw_bits(&w, 3u, 2u);                      /* tile_size_bytes_minus_1 = 3 (4B LE32) */
    }

    /* quantization_params() */
    av1_bw_bits(&w, base_q_idx & 0xffu, 8);
    av1_bw_bit(&w, 0u);                         /* DeltaQYDc present = 0 */
    av1_bw_bit(&w, 0u);                         /* DeltaQUDc present = 0 */
    av1_bw_bit(&w, 0u);                         /* DeltaQUAc present = 0 */
    av1_bw_bit(&w, 0u);                         /* using_qmatrix = 0 */

    /* segmentation_params() & delta_q_params() */
    av1_bw_bit(&w, 0u);                         /* segmentation_enabled = 0 */
    if (base_q_idx) av1_bw_bit(&w, 0u);         /* delta_q_present = 0 */

    /* loop_filter_params() (AV1 Section 5.9.11) */
    uint32_t lf = lf_level & 0x3fu;
    av1_bw_bits(&w, lf, 6);
    av1_bw_bits(&w, lf, 6);
    if (lf != 0u) {
        av1_bw_bits(&w, lf, 6);
        av1_bw_bits(&w, lf, 6);
    }
    av1_bw_bits(&w, 0u, 3);                     /* loop_filter_sharpness = 0 */
    av1_bw_bit(&w, 0u);                         /* loop_filter_delta_enabled = 0 */
#if A3_CDEF
    {
        uint32_t yp = (base_q_idx * A3_CDEF_NUM) >> 8;
        if (yp > 15u) yp = 15u;
        uint32_t ys = (yp >= 4u) ? 1u : 0u;
        uint32_t uvp = yp >> 1;
        uint32_t uvs = (uvp >= 4u) ? 1u : 0u;
        av1_bw_bits(&w, 2u, 2);
        av1_bw_bits(&w, 0u, 2);
        av1_bw_bits(&w, yp, 4);
        av1_bw_bits(&w, ys, 2);
        av1_bw_bits(&w, uvp, 4);
        av1_bw_bits(&w, uvs, 2);
    }
#endif
    av1_bw_bit(&w, 1u);                         /* tx_mode_select = 1 (TX_MODE_SELECT) */
    if (is_inter) {
        av1_bw_bit(&w, 0u);                     /* reference_select = 0 (SINGLE_REFERENCE) */
    }
    av1_bw_bit(&w, 1u);                         /* reduced_tx_set = 1 */
    if (is_inter) {
        for (unsigned i = 0; i < 7u; ++i) av1_bw_bit(&w, 0u);
    }
    av1_bw_align(&w);
    return w.byte_pos;
}

/* AV1 Section 8.2 15-bit CDF symbol range encoder with carry propagation. */
typedef struct {
    uint8_t *buf;
    uint32_t cap;
    uint32_t pos;
    uint32_t low;
    uint16_t rng;
    int16_t cnt;
    uint8_t adapt;
    uint8_t overflow;
} Av1RangeEnc;

static inline void av1_ec_init(Av1RangeEnc *e, uint8_t *buf, uint32_t cap, uint8_t adapt) {
    e->buf = buf; e->cap = cap; e->pos = 0;
    e->low = 0; e->rng = 32768u; e->cnt = -1;
    e->adapt = adapt; e->overflow = 0;
}

static __attribute__((noinline, unused)) void av1_ec_carry(Av1RangeEnc *e) {
    uint32_t i = e->pos;
    while (i > 0u) {
        --i;
        if (++e->buf[i] != 0u) break;
    }
}

static inline void av1_ec_put(Av1RangeEnc *e, uint8_t b) {
    if (e->pos < e->cap) e->buf[e->pos++] = b;
    else e->overflow = 1;
}

static __attribute__((noinline, unused, optimize("O2"))) void av1_ec_renorm_emit(
    Av1RangeEnc *e, uint32_t low, int32_t cnt, unsigned d)
{
    do {
        unsigned step = (unsigned)(8 - cnt);
        low <<= step;
        d -= step;
        uint32_t out = low >> 16;
        if (out >> 8) av1_ec_carry(e);
        av1_ec_put(e, (uint8_t)(out & 0xffu));
        low &= 0xffffu;
        cnt = 0;
    } while (d >= 8u);
    e->low = low << d;
    e->cnt = (int16_t)d;
}

static inline void av1_ec_renorm(Av1RangeEnc *e) {
    uint32_t rng = e->rng;
    unsigned d = (unsigned)__builtin_clz(rng) - 16u;
    e->rng = (uint16_t)(rng << d);
    int32_t cnt = e->cnt;
    int32_t ncnt = cnt + (int32_t)d;
    if (ncnt < 8) {
        e->low <<= d;
        e->cnt = (int16_t)ncnt;
    } else {
        av1_ec_renorm_emit(e, e->low, cnt, d);
    }
}

static inline unsigned av1enc_log2(unsigned v) {
    return (unsigned)(31 - __builtin_clz(v));
}

/* Fast specialized binary symbol encoder (n == 2, exact bit-identical to av1_ec_symbol(e, cdf, sym, 2u)). */
static inline void av1_ec_bool(Av1RangeEnc *e, uint16_t *cdf, unsigned sym) {
    uint32_t rng = e->rng;
    uint32_t c0 = cdf[0];
    uint32_t split = ((((rng >> 8) * ((32768u - c0) >> 6)) >> 1) + 4u);
    if (sym == 0u) {
        e->rng = (uint16_t)(rng - split);
    } else {
        e->low += (rng - split);
        e->rng = (uint16_t)split;
    }
    if (e->rng < 32768u) av1_ec_renorm(e);
    if (e->adapt) {
        uint32_t count = cdf[2];
        unsigned rate = 4u + (count > 15u) + (count > 31u);
        cdf[0] = (uint16_t)(sym == 0u ? c0 + ((32768u - c0) >> rate) : c0 - (c0 >> rate));
        if (count < 32u) cdf[2] = (uint16_t)(count + 1u);
    }
}

static inline void av1_ec_symbol(Av1RangeEnc *e, uint16_t *cdf, unsigned sym, unsigned n) {
    if (__builtin_constant_p(n) && n == 2u) {
        av1_ec_bool(e, cdf, sym);
        return;
    }
    uint32_t rng = e->rng;
    uint32_t r8 = rng >> 8;
    uint32_t u = sym == 0u ? rng : (((r8 * ((32768u - cdf[sym - 1u]) >> 6)) >> 1) + 4u * (n - sym));
    uint32_t v = sym == n - 1u ? 0u : (((r8 * ((32768u - cdf[sym]) >> 6)) >> 1) + 4u * (n - 1u - sym));
    e->low += (rng - u);
    e->rng = (uint16_t)(u - v);
    if (e->rng < 32768u) av1_ec_renorm(e);
    if (e->adapt) {
        uint32_t count = cdf[n];
        unsigned l2 = av1enc_log2(n);
        unsigned rate = 3u + (count > 15u) + (count > 31u) + (l2 < 2u ? l2 : 2u);
        for (unsigned i = 0; i < n - 1u; ++i) {
            unsigned p = cdf[i];
            cdf[i] = (uint16_t)(i < sym ? p - (p >> rate) : p + ((32768u - p) >> rate));
        }
        if (count < 32u) cdf[n] = (uint16_t)(count + 1u);
    }
}

static inline void av1_ec_symbol_fixed(Av1RangeEnc *e, const uint16_t *cdf, unsigned sym, unsigned n) {
    uint32_t rng = e->rng;
    uint32_t r8 = rng >> 8;
    uint32_t u = sym == 0u ? rng : (((r8 * ((32768u - cdf[sym - 1u]) >> 6)) >> 1) + 4u * (n - sym));
    uint32_t v = sym == n - 1u ? 0u : (((r8 * ((32768u - cdf[sym]) >> 6)) >> 1) + 4u * (n - 1u - sym));
    e->low += (rng - u);
    e->rng = (uint16_t)(u - v);
    if (e->rng < 32768u) av1_ec_renorm(e);
}

static inline void av1_ec_literal(Av1RangeEnc *e, uint32_t val, unsigned width) {
    for (unsigned i = width; i > 0u; --i) {
        uint32_t rng = e->rng;
        uint32_t split = (((rng >> 8) * 256u) >> 1) + 4u; /* (32768-16384)>>6 == 256 */
        if (((val >> (i - 1u)) & 1u) == 0u) {
            e->rng = (uint16_t)(rng - split);
        } else {
            e->low += (rng - split);
            e->rng = (uint16_t)split;
        }
        if (e->rng < 32768u) av1_ec_renorm(e);
    }
}

static inline uint32_t av1_ec_finish(Av1RangeEnc *e) {
    uint32_t end = ((e->low + 0x3fffu) & ~0x7fffu) | 0x4000u;
    int bits_left = e->cnt + 2;
    int carry_bit = 16 + e->cnt;
    if (end >> carry_bit) av1_ec_carry(e);
    uint32_t rem = end & ((1u << carry_bit) - 1u);
    uint32_t top = rem << (32 - carry_bit);
    while (bits_left > 0) {
        av1_ec_put(e, (uint8_t)(top >> 24));
        top <<= 8;
        bits_left -= 8;
    }
    return e->pos;
}

#endif
