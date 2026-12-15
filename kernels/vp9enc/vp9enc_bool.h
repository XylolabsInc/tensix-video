// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Freestanding VP9 bool encoder, headers, and tile bitstream writer. */
#ifndef VP9ENC_BOOL_H
#define VP9ENC_BOOL_H

#include <stdint.h>
#include "vp9enc_tables.h"

/* Byte sink callback: enables streaming directly to paged DRAM with carry propagation. */
typedef void (*Vp9BytePut)(void *ctx, uint8_t byte);

typedef struct {
    uint32_t low;
    uint32_t range;
    int32_t count;
    int32_t cache;     /* -1 until first byte is latched */
    uint32_t run_ff;   /* consecutive pending 0xFF bytes */
    uint32_t bytes;    /* total bytes emitted to sink */
    uint8_t last_byte; /* last byte emitted to sink */
    uint8_t overflow;
    uint8_t *buf;      /* optional direct L1/RAM output buffer (if non-NULL, skips put callback) */
    uint32_t cap;
    Vp9BytePut put;
    void *ctx;
} Vp9BoolEnc;

static inline void vp9_be_emit_sink(Vp9BoolEnc *e, uint8_t b)
{
    e->last_byte = b;
    if (e->buf) {
        if (e->bytes < e->cap) e->buf[e->bytes] = b;
        else e->overflow = 1u;
        e->bytes++;
    } else {
        e->bytes++;
        e->put(e->ctx, b);
    }
}

static __attribute__((noinline, unused)) void vp9_be_emit_byte(Vp9BoolEnc *e, uint32_t out)
{
    uint32_t carry = out >> 8;
    uint8_t byte = (uint8_t)(out & 0xFFu);
    if (carry) {
        if (e->cache >= 0) {
            vp9_be_emit_sink(e, (uint8_t)(e->cache + 1));
            e->cache = -1;
        }
        while (e->run_ff > 0) {
            vp9_be_emit_sink(e, 0x00u);
            e->run_ff--;
        }
        e->cache = (int32_t)byte;
    } else if (byte == 0xFFu) {
        e->run_ff++;
    } else {
        if (e->cache >= 0) {
            vp9_be_emit_sink(e, (uint8_t)e->cache);
        }
        while (e->run_ff > 0) {
            vp9_be_emit_sink(e, 0xFFu);
            e->run_ff--;
        }
        e->cache = (int32_t)byte;
    }
}

static inline unsigned vp9_be_norm_shift(uint32_t range)
{
    static const uint8_t norm[256] = {
        0, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
#if defined(__riscv_zbb)
    return (unsigned)__builtin_clz(range) - 24u;
#else
    return norm[range];
#endif
}

static inline void vp9_be_write(Vp9BoolEnc *e, unsigned bit, uint32_t prob)
{
    uint32_t range = e->range;
    uint32_t split = 1u + (((range - 1u) * prob) >> 8);
    if (bit) {
        e->low += split;
        range -= split;
    } else {
        range = split;
    }
    unsigned shift = vp9_be_norm_shift(range);
    range <<= shift;
    e->low <<= shift;
    e->count += (int32_t)shift;
    e->range = range;
    if (e->count >= 8) {
        uint32_t out = e->low >> (unsigned)e->count;
        e->low &= (1u << (unsigned)e->count) - 1u;
        e->count -= 8;
        vp9_be_emit_byte(e, out);
    }
}

static inline void vp9_be_init(Vp9BoolEnc *e, Vp9BytePut put, void *ctx)
{
    e->low = 0u;
    e->range = 255u;
    e->count = 0;
    e->cache = -1;
    e->run_ff = 0u;
    e->bytes = 0u;
    e->last_byte = 0u;
    e->overflow = 0u;
    e->buf = NULL;
    e->cap = 0u;
    e->put = put;
    e->ctx = ctx;
    /* VP9 §9.2.1 initial zero marker bit with probability 128. */
    vp9_be_write(e, 0u, 128u);
}

static inline void vp9_be_init_buf(Vp9BoolEnc *e, uint8_t *buf, uint32_t cap)
{
    e->low = 0u;
    e->range = 255u;
    e->count = 0;
    e->cache = -1;
    e->run_ff = 0u;
    e->bytes = 0u;
    e->last_byte = 0u;
    e->overflow = 0u;
    e->buf = buf;
    e->cap = cap;
    e->put = NULL;
    e->ctx = NULL;
    vp9_be_write(e, 0u, 128u);
}

static inline void vp9_be_literal(Vp9BoolEnc *e, uint32_t val, unsigned bits)
{
    while (bits--) {
        vp9_be_write(e, (val >> bits) & 1u, 128u);
    }
}

static inline void vp9_be_finish(Vp9BoolEnc *e, int guard_superframe)
{
    /* Flush remaining (count + 8) bits of low with zero padding so decoder
     * reads exact lower bound low without underrun or nonzero padding bits. */
    uint32_t out1 = e->low >> (unsigned)e->count;
    uint32_t rem = e->low & ((1u << (unsigned)e->count) - 1u);
    uint8_t out2 = (uint8_t)(rem << (unsigned)(8 - e->count));
    vp9_be_emit_byte(e, out1);
    if (e->cache >= 0) {
        vp9_be_emit_sink(e, (uint8_t)e->cache);
        e->cache = -1;
    }
    while (e->run_ff > 0) {
        vp9_be_emit_sink(e, 0xFFu);
        e->run_ff--;
    }
    vp9_be_emit_sink(e, out2);
    /* Guard final byte of tile payload against VP9 superframe marker (top 3 bits == 0b110). */
    if (guard_superframe && ((e->last_byte & 0xE0u) == 0xC0u)) {
        vp9_be_emit_sink(e, 0x00u);
    }
}

/* Raw bit writer for uncompressed header. */
typedef struct {
    uint8_t *buf;
    unsigned pos;
    uint8_t cur;
    unsigned bits;
} Vp9RawWriter;

static inline void vp9_raw_init(Vp9RawWriter *w, uint8_t *buf)
{
    w->buf = buf;
    w->pos = 0u;
    w->cur = 0u;
    w->bits = 0u;
}

static inline void vp9_raw_put(Vp9RawWriter *w, uint32_t val, unsigned n)
{
    while (n--) {
        w->cur = (uint8_t)((w->cur << 1) | ((val >> n) & 1u));
        if (++w->bits == 8u) {
            w->buf[w->pos++] = w->cur;
            w->cur = 0u;
            w->bits = 0u;
        }
    }
}

static inline unsigned vp9_raw_finish(Vp9RawWriter *w)
{
    if (w->bits) {
        w->buf[w->pos++] = (uint8_t)(w->cur << (8u - w->bits));
        w->cur = 0u;
        w->bits = 0u;
    }
    return w->pos;
}

/* Write Profile 0 key frame uncompressed header into buf (max 16 bytes).
 * Returns exact byte length. */
static inline unsigned vp9_write_v1_uncompressed_header(
    uint8_t *buf, unsigned width, unsigned height, unsigned base_q_idx,
    unsigned compressed_header_bytes)
{
    Vp9RawWriter w;
    vp9_raw_init(&w, buf);
    vp9_raw_put(&w, 2u, 2u);          /* frame_marker = 2 */
    vp9_raw_put(&w, 0u, 2u);          /* profile = 0 (low=0, high=0) */
    vp9_raw_put(&w, 0u, 1u);          /* show_existing_frame = 0 */
    vp9_raw_put(&w, 0u, 1u);          /* frame_type = KEY_FRAME (0) */
    vp9_raw_put(&w, 1u, 1u);          /* show_frame = 1 */
    vp9_raw_put(&w, 0u, 1u);          /* error_resilient_mode = 0 */
    vp9_raw_put(&w, 0x498342u, 24u);  /* frame_sync_code */
    vp9_raw_put(&w, 0u, 3u);          /* color_space = CS_UNKNOWN */
    vp9_raw_put(&w, 0u, 1u);          /* color_range = studio swing */
    vp9_raw_put(&w, width - 1u, 16u); /* frame_width_minus_1 */
    vp9_raw_put(&w, height - 1u, 16u);/* frame_height_minus_1 */
    vp9_raw_put(&w, 0u, 1u);          /* render_and_frame_size_different = 0 */
    vp9_raw_put(&w, 0u, 1u);          /* refresh_frame_context = 0 */
    vp9_raw_put(&w, 1u, 1u);          /* frame_parallel_decoding_mode = 1 */
    vp9_raw_put(&w, 0u, 2u);          /* frame_context_idx = 0 */
    vp9_raw_put(&w, 0u, 6u);          /* loop_filter_level = 0 */
    vp9_raw_put(&w, 0u, 3u);          /* loop_filter_sharpness = 0 */
    vp9_raw_put(&w, 0u, 1u);          /* loop_filter_delta_enabled = 0 */
    vp9_raw_put(&w, base_q_idx & 0xFFu, 8u); /* base_q_idx (nonzero) */
    vp9_raw_put(&w, 0u, 1u);          /* delta_q_y_dc_coded = 0 */
    vp9_raw_put(&w, 0u, 1u);          /* delta_q_uv_dc_coded = 0 */
    vp9_raw_put(&w, 0u, 1u);          /* delta_q_uv_ac_coded = 0 */
    vp9_raw_put(&w, 0u, 1u);          /* segmentation_enabled = 0 */

    /* tile_info(): single tile (tile_cols_log2 = min_cols = 0, tile_rows_log2 = 0). */
    unsigned mi_cols = (width + 7u) >> 3;
    unsigned sb_cols = (mi_cols + 7u) >> 3;
    unsigned min_cols = 0u, max_cols = 0u;
    while ((64u << min_cols) < sb_cols) ++min_cols;
    while ((sb_cols >> (max_cols + 1u)) >= 4u) ++max_cols;
    if (min_cols < max_cols) {
        vp9_raw_put(&w, 0u, 1u); /* stop tile_cols_log2 at min_cols */
    }
    vp9_raw_put(&w, 0u, 1u); /* tile_rows_log2 = 0 */

    vp9_raw_put(&w, compressed_header_bytes & 0xFFFFu, 16u);
    return vp9_raw_finish(&w);
}

typedef struct {
    uint8_t *buf;
    unsigned len;
} Vp9MemSink;

static inline void vp9_mem_put(void *ctx, uint8_t b)
{
    Vp9MemSink *s = (Vp9MemSink *)ctx;
    s->buf[s->len++] = b;
}

/* Write key frame compressed header (ONLY_4X4, no prob updates) into buf.
 * Returns exact byte length (always 2 bytes). */
static inline unsigned vp9_write_v1_compressed_header(uint8_t *buf)
{
    Vp9MemSink sink = { buf, 0u };
    Vp9BoolEnc be;
    vp9_be_init(&be, vp9_mem_put, &sink);
    vp9_be_literal(&be, 0u, 2u); /* tx_mode = ONLY_4X4 (0) */
    vp9_be_write(&be, 0u, 128u); /* coef probs update for tx=0: disabled */
    vp9_be_write(&be, 0u, 252u); /* skip prob[0] update: disabled */
    vp9_be_write(&be, 0u, 252u); /* skip prob[1] update: disabled */
    vp9_be_write(&be, 0u, 252u); /* skip prob[2] update: disabled */
    vp9_be_finish(&be, 0);
    return sink.len;
}

/* Encode an intra mode (DC=0, V=1, H=2) using VP9 intra_tree and probs[9]. */
static inline void vp9_be_intra_mode(Vp9BoolEnc *e, unsigned mode, const uint8_t p[9])
{
    if (mode == VP9_DC_PRED) {
        vp9_be_write(e, 0u, p[0]);
    } else if (mode == VP9_V_PRED) {
        vp9_be_write(e, 1u, p[0]);
        vp9_be_write(e, 1u, p[1]);
        vp9_be_write(e, 0u, p[2]);
    } else { /* VP9_H_PRED */
        vp9_be_write(e, 1u, p[0]);
        vp9_be_write(e, 1u, p[1]);
        vp9_be_write(e, 1u, p[2]);
        vp9_be_write(e, 0u, p[3]);
        vp9_be_write(e, 0u, p[4]);
    }
}

/* Encode partition symbol respecting partial-SB legal symbols. */
static inline void vp9_be_partition(Vp9BoolEnc *e, unsigned part, const uint8_t p[3],
                                    int rows, int cols)
{
    if (rows && cols) {
        if (part == VP9_PART_NONE) {
            vp9_be_write(e, 0u, p[0]);
        } else if (part == VP9_PART_HORZ) {
            vp9_be_write(e, 1u, p[0]);
            vp9_be_write(e, 0u, p[1]);
        } else if (part == VP9_PART_VERT) {
            vp9_be_write(e, 1u, p[0]);
            vp9_be_write(e, 1u, p[1]);
            vp9_be_write(e, 0u, p[2]);
        } else {
            vp9_be_write(e, 1u, p[0]);
            vp9_be_write(e, 1u, p[1]);
            vp9_be_write(e, 1u, p[2]);
        }
    } else if (cols) {
        vp9_be_write(e, part == VP9_PART_HORZ ? 0u : 1u, p[1]);
    } else if (rows) {
        vp9_be_write(e, part == VP9_PART_VERT ? 0u : 1u, p[2]);
    }
    /* !rows && !cols: PART_SPLIT is implicit, 0 bits emitted. */
}

static inline uint8_t vp9_pareto_prob(uint8_t p2, unsigned node_idx)
{
    unsigned model = (unsigned)(p2 - 1u) >> 1;
    unsigned prob = vp9enc_pareto[model][node_idx];
    if (!(p2 & 1u)) {
        prob = (prob + vp9enc_pareto[model + 1u][node_idx]) >> 1;
    }
    return (uint8_t)prob;
}

/* Encode a single nonzero token (magnitude >= 1) suffix + extra category bits + sign. */
static inline void vp9_be_coef_token_and_value(Vp9BoolEnc *e, int16_t val, const uint8_t p[3])
{
    unsigned sign = val < 0 ? 1u : 0u;
    unsigned mag = (unsigned)(val < 0 ? -val : val);
    /* Caller already wrote EOB=1 (if check_eob) and nonzero bit (p[1]) = 1. */
    if (mag == 1u) {
        vp9_be_write(e, 0u, p[2]);
        vp9_be_write(e, sign, 128u);
        return;
    }
    vp9_be_write(e, 1u, p[2]);
    unsigned token, extra = 0u;
    if (mag <= 4u) {
        token = mag; /* 2, 3, 4 */
    } else if (mag <= 6u) {
        token = 5u; extra = mag - 5u;
    } else if (mag <= 10u) {
        token = 6u; extra = mag - 7u;
    } else if (mag <= 18u) {
        token = 7u; extra = mag - 11u;
    } else if (mag <= 34u) {
        token = 8u; extra = mag - 19u;
    } else if (mag <= 66u) {
        token = 9u; extra = mag - 35u;
    } else {
        token = 10u; extra = mag - 67u;
    }

    /* token_suffix_tree: { 2, 6, -2, 4, -3, -4, 8, 10, -5, -6, 12, 14, -7, -8, -9, -10 }
     * Node indices in pareto[model][0..7]:
     * 0: {2, 6} -> 0: node 1 (tok 2..4), 1: node 3 (tok 5..10)
     * 1: {-2, 4} -> 0: tok 2, 1: node 2 (tok 3..4)
     * 2: {-3, -4} -> 0: tok 3, 1: tok 4
     * 3: {8, 10} -> 0: node 4 (tok 5..6), 1: node 5 (tok 7..10)
     * 4: {-5, -6} -> 0: tok 5, 1: tok 6
     * 5: {12, 14} -> 0: node 6 (tok 7..8), 1: node 7 (tok 9..10)
     * 6: {-7, -8} -> 0: tok 7, 1: tok 8
     * 7: {-9, -10} -> 0: tok 9, 1: tok 10
     */
    if (token <= 4u) {
        vp9_be_write(e, 0u, vp9_pareto_prob(p[2], 0u));
        if (token == 2u) {
            vp9_be_write(e, 0u, vp9_pareto_prob(p[2], 1u));
        } else {
            vp9_be_write(e, 1u, vp9_pareto_prob(p[2], 1u));
            vp9_be_write(e, token == 4u ? 1u : 0u, vp9_pareto_prob(p[2], 2u));
        }
    } else {
        vp9_be_write(e, 1u, vp9_pareto_prob(p[2], 0u));
        if (token <= 6u) {
            vp9_be_write(e, 0u, vp9_pareto_prob(p[2], 3u));
            vp9_be_write(e, token == 6u ? 1u : 0u, vp9_pareto_prob(p[2], 4u));
        } else {
            vp9_be_write(e, 1u, vp9_pareto_prob(p[2], 3u));
            if (token <= 8u) {
                vp9_be_write(e, 0u, vp9_pareto_prob(p[2], 5u));
                vp9_be_write(e, token == 8u ? 1u : 0u, vp9_pareto_prob(p[2], 6u));
            } else {
                vp9_be_write(e, 1u, vp9_pareto_prob(p[2], 5u));
                vp9_be_write(e, token == 10u ? 1u : 0u, vp9_pareto_prob(p[2], 7u));
            }
        }
        unsigned cat = token - 5u;
        unsigned nbits = vp9enc_cat_bits[cat];
        for (unsigned i = 0u; i < nbits; ++i) {
            vp9_be_write(e, (extra >> (nbits - 1u - i)) & 1u, vp9enc_cat_prob[cat][i]);
        }
    }
    vp9_be_write(e, sign, 128u);
}

static inline unsigned vp9_ac_context_4x4(const uint8_t energy[16], unsigned pos, unsigned tx_type)
{
    unsigned x = pos & 3u;
    if (pos < 4u || (x && tx_type == VP9_ADST_DCT)) {
        return energy[pos - 1u];
    }
    if (!x || tx_type == VP9_DCT_ADST) {
        return energy[pos - 4u];
    }
    return (1u + energy[pos - 1u] + energy[pos - 4u]) >> 1;
}

static inline unsigned vp9_val_energy(int16_t val)
{
    unsigned mag = (unsigned)(val < 0 ? -val : val);
    if (mag == 0u) return 0u;
    if (mag == 1u) return 1u;
    if (mag == 2u) return 2u;
    if (mag <= 4u) return 3u;
    if (mag <= 10u) return 4u;
    return 5u;
}

/* Encode one 4x4 residual block (levels in raster order [0..15]).
 * Returns 1 if any nonzero level was coded, 0 if EOB at scan 0. */
static inline unsigned vp9_be_tokens_4x4(
    Vp9BoolEnc *e, const int16_t levels[16], unsigned plane_is_uv,
    unsigned is_inter, unsigned tx_type, unsigned dc_ctx)
{
    const uint8_t *scan = vp9enc_scan_4x4[tx_type == VP9_ADST_ADST ? VP9_DCT_DCT : tx_type];
    unsigned eob = 0u;
    for (unsigned c = 0u; c < 16u; ++c) {
        if (levels[scan[c]] != 0) {
            eob = c + 1u;
        }
    }
    uint8_t energy[16];
    for (unsigned i = 0u; i < 16u; ++i) energy[i] = 0u;
    unsigned check_eob = 1u;
    for (unsigned c = 0u; c < 16u; ++c) {
        unsigned pos = scan[c];
        unsigned band = vp9enc_band_4x4[c];
        unsigned ctx = c ? vp9_ac_context_4x4(energy, pos, tx_type) : dc_ctx;
        const uint8_t *p = vp9enc_coef_4x4[plane_is_uv][is_inter][band][ctx];
        if (c == eob) {
            /* Emit EOB = 0 (we know check_eob is 1 here since eob == 0 or prev was nonzero). */
            vp9_be_write(e, 0u, p[0]);
            break;
        }
        if (check_eob) {
            vp9_be_write(e, 1u, p[0]);
        }
        int16_t val = levels[pos];
        if (val == 0) {
            vp9_be_write(e, 0u, p[1]);
            energy[pos] = 0u;
            check_eob = 0u;
        } else {
            vp9_be_write(e, 1u, p[1]);
            vp9_be_coef_token_and_value(e, val, p);
            energy[pos] = (uint8_t)vp9_val_energy(val);
            check_eob = 1u;
        }
    }
    return eob != 0u ? 1u : 0u;
}

#endif /* VP9ENC_BOOL_H */
