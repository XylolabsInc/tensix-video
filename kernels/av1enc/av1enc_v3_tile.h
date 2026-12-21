// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Freestanding header for AV1 Main 8-bit multi-core Tensix encoder.
 * Supports 64/32 inter-skip + 16x16 (TX_8X8) + gated 8x8 (TX_8X8 Y + TX_4X4 UV),
 * DC/V/H/SMOOTH/PAETH Y intra, 8-dir subpel + 4-tap 4x4 chroma MC, CDF persistence,
 * normative 4/6/8/14-tap loop filter, and parallel CDEF.
 * Guarded with AV1ENC_NO_MC_ME and AV1ENC_NO_EC for compact disjoint worker/EC ELFs. */
#ifndef AV1ENC_V3_TILE_H
#define AV1ENC_V3_TILE_H

#include <stdint.h>
#include <string.h>

#ifndef A3_CDF
#define A3_CDF 1
#endif
#ifndef A3_CDEF
#define A3_CDEF 1
#endif
#ifndef A3_CDEF_NUM
#define A3_CDEF_NUM 10
#endif

#include "av1enc_tables.h"
#include "av1enc_v3_tables.h"
#include "av1enc_ec.h"
#include "av1enc_math.h"
#include "av1enc_loop.h"

#ifdef __riscv
#define AV1V3_RODATA __attribute__((section(".text.const")))
#else
#define AV1V3_RODATA
#endif

enum {
    AV1V3_B8  = 0,
    AV1V3_B16 = 1,
    AV1V3_B32 = 2,
    AV1V3_B64 = 3,
    AV1V3_TX4  = 0,
    AV1V3_TX8  = 1,
    AV1V3_TX16 = 2,
    AV1V3_TX32 = 3,
    AV1V3_TX64 = 4,
    AV1V3_SMOOTH = 9,
    AV1V3_PAETH  = 12,
    AV1V3_PART8_TH = 350,
    AV1V3_CDEF_NUM = 10,
    AV1V3_LAM_SH   = 10,
    AV1V3_MAX_TILE_SB_COLS = 8,
    AV1V3_MAX_TILE_MI4_W   = 128,
    AV1V3_MAX_TILE_MI4_H   = 160,
    AV1V3_CDF_DRAM_BYTES   = 6144, /* 6 * 1024 B */
};

static inline unsigned av1v3_dir_idx(unsigned mode) {
    switch (mode) {
    case 0u: return 0u;
    case 1u: return 1u;
    case 2u: return 2u;
    case 9u: return 3u;
    case 12u: return 4u;
    default: return 0u;
    }
}
static inline unsigned av1v3_mi_dim(unsigned bsize) {
    return bsize == AV1V3_B8 ? 2u : bsize == AV1V3_B16 ? 4u : bsize == AV1V3_B32 ? 8u : 16u;
}
static inline unsigned av1v3_mi_log2(unsigned bsize) {
    return bsize == AV1V3_B8 ? 1u : bsize == AV1V3_B16 ? 2u : bsize == AV1V3_B32 ? 3u : 4u;
}
static inline unsigned av1v3_size_group(unsigned bsize) {
    return bsize == AV1V3_B8 ? 1u : bsize == AV1V3_B16 ? 2u : 3u;
}
static inline unsigned av1v3_tx_dim(unsigned tx) {
    return 1u << tx;
}

typedef struct {
    int16_t mv_y, mv_x;
    uint8_t bsize;    /* 1=B8, 2=B16, 3=B32, 4=B64 (0 means uncoded/invalid!) */
    uint8_t is_inter;
    uint8_t mode;
    uint8_t uv_mode;
    uint8_t skip;
    uint8_t tx_size;  /* AV1V3_TX4/TX8/TX16/TX32/TX64 */
} Av1V3Mi8;

/* Notice bsize_code = bsize + 1 (1..4) so bsize_code == 0 cleanly identifies uncoded cells! */
static inline unsigned av1v3_bsize_dec(uint8_t code) { return code ? (unsigned)(code - 1u) : 0u; }
static inline uint8_t av1v3_bsize_enc(unsigned bsize) { return (uint8_t)(bsize + 1u); }

/* 20,480 B (20 * 1024 B) per-SB DRAM record: Page 0 = header + borders + 640B MI,
 * Pages 1..12 = levels, Pages 13..18 = recon, Page 19 = LF/sync page. */
typedef struct __attribute__((aligned(64))) {
    /* Page 0 (0..1023) */
    uint32_t ready;
    uint32_t sby;
    uint32_t sbx;
    uint32_t pad_hdr[13];           /* 64 B */
    uint8_t bottom_y[64];           /* 64 B (off 64) */
    uint8_t bottom_u[32];           /* 32 B */
    uint8_t bottom_v[32];           /* 32 B */
    uint8_t right_y[64];            /* 64 B (off 192) */
    uint8_t right_u[32];            /* 32 B */
    uint8_t right_v[32];            /* 32 B */
    Av1V3Mi8 mi[8][8];              /* 640 B (off 320, 64B aligned) */
    uint8_t pad_p0[64];             /* 64 B (off 960..1023) */
    /* Pages 1..12 (1024..13311) */
    int16_t levels_y[8][8][64];     /* 8192 B */
    int16_t levels_u[4][4][64];     /* 2048 B: 8x8 or 4x 4x4 packed */
    int16_t levels_v[4][4][64];     /* 2048 B */
    /* Pages 13..18 (13312..19455) */
    uint8_t recon_y[64 * 64];       /* 4096 B */
    uint8_t recon_u[32 * 32];       /* 1024 B */
    uint8_t recon_v[32 * 32];       /* 1024 B */
    /* Page 19 (19456..20479) */
    uint8_t lf_page[1024];
} Av1V3SbRecord;

typedef struct {
    int16_t y, x;
} Av1V3Mv;

typedef struct {
    Av1V3Mv mv[8];
    uint32_t weight[8];
    uint32_t n, nnew, found, new_ctx, zero_ctx, ref_ctx;
} Av1V3MvStack;

/* Compact per-SB neighbor MI window (100% shared between worker and EC core!). */
typedef struct {
    Av1V3Mi8 cur[8][8];
    Av1V3Mi8 abv[3][8];  /* r8 = 5, 6, 7 of (sby - 1, sbx) */
    Av1V3Mi8 lft[8][3];  /* c8 = 5, 6, 7 of (sby, sbx - 1) */
    Av1V3Mi8 al[3][3];   /* r8 = 5..7, c8 = 5..7 of (sby - 1, sbx - 1) */
    Av1V3Mi8 ar;         /* r8 = 7, c8 = 0 of (sby - 1, sbx + 1) */
    int sby, sbx;
    int has_abv, has_lft, has_al, has_ar;
} Av1V3NbWin;

static inline const Av1V3Mi8 *av1v3_nb_get(const Av1V3NbWin *w, int r0, int c0, int r1, int c1, int r_mi, int c_mi) {
    if (r_mi < r0 || c_mi < c0 || r_mi >= r1 || c_mi >= c1) return 0;
    int r8 = r_mi >> 1, c8 = c_mi >> 1;
    int dr = r8 - w->sby * 8, dc = c8 - w->sbx * 8;
    const Av1V3Mi8 *m = 0;
    if (dr >= 0 && dr < 8 && dc >= 0 && dc < 8) {
        m = &w->cur[dr][dc];
    } else if (dr < 0 && dr >= -3 && dc >= 0 && dc < 8) {
        if (w->has_abv) m = &w->abv[dr + 3][dc];
    } else if (dr >= 0 && dr < 8 && dc < 0 && dc >= -3) {
        if (w->has_lft) m = &w->lft[dr][dc + 3];
    } else if (dr < 0 && dr >= -3 && dc < 0 && dc >= -3) {
        if (w->has_al) m = &w->al[dr + 3][dc + 3];
    } else if (dr == -1 && dc == 8) {
        if (w->has_ar) m = &w->ar;
    }
    return (m && m->bsize) ? m : 0;
}

static inline void av1v3_stack_add(Av1V3MvStack *st, Av1V3Mv mv, uint32_t w) {
    for (uint32_t i = 0; i < st->n; ++i) {
        if (st->mv[i].y == mv.y && st->mv[i].x == mv.x) { st->weight[i] += w; return; }
    }
    if (st->n < 8u) { st->mv[st->n] = mv; st->weight[st->n] = w; ++st->n; }
}
static inline Av1V3Mv av1v3_lower_prec(Av1V3Mv mv, int allow_hp) {
    if (!allow_hp) { mv.y = (int16_t)((mv.y / 2) * 2); mv.x = (int16_t)((mv.x / 2) * 2); }
    return mv;
}
static inline void av1v3_spatial_cand(Av1V3MvStack *st, const Av1V3Mi8 *m, uint32_t w, int allow_hp) {
    if (!m || !m->is_inter) return;
    Av1V3Mv mv = { m->mv_y, m->mv_x };
    av1v3_stack_add(st, av1v3_lower_prec(mv, allow_hp), w);
    st->nnew += (m->mode == AV1ENC_INTER_NEW);
    st->found = 1u;
}
static __attribute__((noinline, optimize("O2"))) void av1v3_scan(
    const Av1V3NbWin *w, int r0, int c0, int r1, int c1,
    int row, int col, int bw, int bh, Av1V3MvStack *st, int horiz, int offset, int allow_hp)
{
    int span = horiz ? bw : bh;
    int end = horiz ? (c1 - col) : (r1 - row);
    if (span < end) end = span;
    if (16 < end) end = 16;
    if (end <= 0) return;
    int remote = offset < -1;
    int min_s = span >= 16 ? 4 : (remote ? 2 : 1);
    if (horiz) {
        row += offset + (remote ? (row & 1) : 0);
        if (remote) col += 1 - (col & 1);
        if (row < r0 || row >= r1) return;
        int dr = (row >> 1) - w->sby * 8;
        if (dr < -3 || dr >= 8) return;
        const Av1V3Mi8 *row_ptr = (dr >= 0) ? w->cur[dr] : (w->has_abv ? w->abv[dr + 3] : 0);
        const Av1V3Mi8 *lft_ptr = (dr >= 0 && w->has_lft) ? w->lft[dr] : ((dr < 0 && w->has_al) ? w->al[dr + 3] : 0);
        const int sbx8 = w->sbx * 8;
        for (int i = 0; i < end;) {
            int ci = col + i;
            if (ci < c0 || ci >= c1) break;
            int dc = (ci >> 1) - sbx8;
            const Av1V3Mi8 *m = 0;
            if ((unsigned)dc < 8u) {
                if (row_ptr) m = &row_ptr[dc];
            } else if (dc < 0 && dc >= -3) {
                if (lft_ptr) m = &lft_ptr[dc + 3];
            } else if (dr == -1 && dc == 8 && w->has_ar) {
                m = &w->ar;
            }
            if (!m || !m->bsize) break;
            int mdim = (int)av1v3_mi_dim(av1v3_bsize_dec(m->bsize));
            int step = span < mdim ? span : mdim;
            if (step < min_s) step = min_s;
            av1v3_spatial_cand(st, m, (uint32_t)(2 * step), allow_hp);
            i += step;
        }
    } else {
        col += offset + (remote ? (col & 1) : 0);
        if (remote) row += 1 - (row & 1);
        if (col < c0 || col >= c1) return;
        int dc = (col >> 1) - w->sbx * 8;
        if (dc < -3 || dc >= 8) return;
        if (dc < 0 && !w->has_lft && !w->has_al) return;
        const int sby8 = w->sby * 8;
        for (int i = 0; i < end;) {
            int ri = row + i;
            if (ri < r0 || ri >= r1) break;
            int dr = (ri >> 1) - sby8;
            const Av1V3Mi8 *m = 0;
            if ((unsigned)dr < 8u) {
                m = (dc >= 0) ? &w->cur[dr][dc] : (w->has_lft ? &w->lft[dr][dc + 3] : 0);
            } else if (dr < 0 && dr >= -3) {
                m = (dc >= 0) ? (w->has_abv ? &w->abv[dr + 3][dc] : 0) : (w->has_al ? &w->al[dr + 3][dc + 3] : 0);
            }
            if (!m || !m->bsize) break;
            int mdim = (int)av1v3_mi_dim(av1v3_bsize_dec(m->bsize));
            int step = span < mdim ? span : mdim;
            if (step < min_s) step = min_s;
            av1v3_spatial_cand(st, m, (uint32_t)(2 * step), allow_hp);
            i += step;
        }
    }
}

/* Exact AV1 Section 7.10.2 find_mv_stack (identical on both worker and EC core!). */
static __attribute__((noinline, optimize("O2"))) void av1v3_find_mv_stack(
    const Av1V3NbWin *w, int mi_rows, int mi_cols, int r0, int c0, int r1, int c1,
    int row, int col, int bsize, int allow_hp, Av1V3MvStack *st)
{
    memset(st, 0, sizeof(*st));
    int bw = (int)av1v3_mi_dim((unsigned)bsize), bh = bw;
    av1v3_scan(w, r0, c0, r1, c1, row, col, bw, bh, st, 1, -1, allow_hp);
    uint32_t up = st->found; st->found = 0;
    av1v3_scan(w, r0, c0, r1, c1, row, col, bw, bh, st, 0, -1, allow_hp);
    uint32_t left = st->found; st->found = 0;
    av1v3_spatial_cand(st, av1v3_nb_get(w, r0, c0, r1, c1, row - 1, col + bw), 4u, allow_hp);
    up |= st->found;
    uint32_t close = up + left, nearest = st->n, fresh = st->nnew;
    for (uint32_t i = 0; i < nearest; ++i) st->weight[i] += 640u;

    st->found = 0;
    av1v3_spatial_cand(st, av1v3_nb_get(w, r0, c0, r1, c1, row - 1, col - 1), 4u, allow_hp);
    av1v3_scan(w, r0, c0, r1, c1, row, col, bw, bh, st, 1, -3, allow_hp);
    up |= st->found;
    st->found = 0;
    av1v3_scan(w, r0, c0, r1, c1, row, col, bw, bh, st, 0, -3, allow_hp);
    left |= st->found;
    if (bh > 1) {
        st->found = 0;
        av1v3_scan(w, r0, c0, r1, c1, row, col, bw, bh, st, 1, -5, allow_hp);
        up |= st->found;
    }
    if (bw > 1) {
        st->found = 0;
        av1v3_scan(w, r0, c0, r1, c1, row, col, bw, bh, st, 0, -5, allow_hp);
        left |= st->found;
    }
    uint32_t total = up + left;

    for (uint32_t pass = 0; pass < 2u; ++pass) {
        uint32_t s0 = pass ? nearest : 0u, s1 = pass ? st->n : nearest;
        for (uint32_t i = s0 + 1u; i < s1; ++i) {
            Av1V3Mv sm = st->mv[i]; uint32_t sw = st->weight[i], j = i;
            while (j > s0 && st->weight[j - 1u] < sw) {
                st->mv[j] = st->mv[j - 1u]; st->weight[j] = st->weight[j - 1u]; --j;
            }
            st->mv[j] = sm; st->weight[j] = sw;
        }
    }
    if (st->n < 2u) {
        int span = bw;
        if (r1 - row < span) span = r1 - row;
        if (c1 - col < span) span = c1 - col;
        if (16 < span) span = 16;
        for (int side = 0; side < 2 && st->n < 2u; ++side) {
            for (int i = 0; i < span && st->n < 2u;) {
                const Av1V3Mi8 *m = av1v3_nb_get(w, r0, c0, r1, c1, row + (side ? i : -1), col + (side ? -1 : i));
                if (!m) break;
                i += (int)av1v3_mi_dim(av1v3_bsize_dec(m->bsize));
                if (m->is_inter) {
                    Av1V3Mv v = { m->mv_y, m->mv_x };
                    uint32_t i0 = st->n;
                    av1v3_stack_add(st, v, 2u);
                    if (i0 == st->n) {
                        for (uint32_t j = 0; j < st->n; ++j)
                            if (st->mv[j].y == v.y && st->mv[j].x == v.x) st->weight[j] -= 2u;
                    }
                }
            }
        }
        for (uint32_t i = st->n; i < 2u; ++i) { st->mv[i].y = 0; st->mv[i].x = 0; st->weight[i] = 2u; }
    }
    st->new_ctx = close ? (2u * close + 1u - (fresh != 0u)) : (total ? 1u : 0u);
    st->ref_ctx = (close == 2u) ? 5u : (2u * close + total);
    int32_t min_y = -32 * (row + bh) - 128, max_y = 32 * (mi_rows - row) + 128;
    int32_t min_x = -32 * (col + bw) - 128, max_x = 32 * (mi_cols - col) + 128;
    for (uint32_t i = 0; i < st->n; ++i) {
        st->mv[i].y = (int16_t)av1enc_clamp_i32(st->mv[i].y, min_y, max_y);
        st->mv[i].x = (int16_t)av1enc_clamp_i32(st->mv[i].x, min_x, max_x);
    }
}

/* ==================== WORKER MC / ME / INTRA / 4x4 TX / LF / CDEF ==================== */
#ifndef AV1ENC_NO_MC_ME

static inline void av1v3_idct4_1d(const int32_t in[4], int32_t out[4]) {
    int32_t t0 = in[0], t1 = in[2], t2 = in[1], t3 = in[3];
    int32_t a0 = av1enc_round12((t0 + t1) * 2896);
    int32_t a1 = av1enc_round12((t0 - t1) * 2896);
    int32_t a2 = av1enc_round12(t2 * 1567 - t3 * 3784);
    int32_t a3 = av1enc_round12(t2 * 3784 + t3 * 1567);
    out[0] = av1enc_clip16(a0 + a3); out[3] = av1enc_clip16(a0 - a3);
    out[1] = av1enc_clip16(a1 + a2); out[2] = av1enc_clip16(a1 - a2);
}

static inline void av1v3_fdct4_1d(const int32_t in[4], int32_t out[4]) {
    int32_t s0 = in[0] + in[3], s1 = in[1] + in[2], s2 = in[1] - in[2], s3 = in[0] - in[3];
    out[0] = av1enc_round12((s0 + s1) * 2896);
    out[2] = av1enc_round12((s0 - s1) * 2896);
    out[1] = av1enc_round12(s3 * 3784 + s2 * 1567);
    out[3] = av1enc_round12(s3 * 1567 - s2 * 3784);
}

static inline uint32_t av1v3_est_bits_4x4(const int16_t levels[16]) {
    uint32_t bits = 2u;
    for (int i = 0; i < 16; ++i) {
        int32_t v = levels[i];
        if (!v) continue;
        uint32_t a = (uint32_t)(v < 0 ? -v : v);
        bits += 3u;
        if (a <= 3u) bits += a;
        else bits += 4u + av1enc_log2(a);
    }
    return bits;
}

/* Compact 4x4 DCT + DZ=0 (q/3) + BLK_ZERO=1 (for 8x8 chroma only). */
static __attribute__((noinline, optimize("O2"))) uint32_t av1v3_tx4_rv32(
    const uint8_t src[16], const uint8_t pred[16],
    uint32_t dc_q, uint32_t ac_q, uint32_t lambda,
    int16_t levels[16], uint8_t recon[16])
{
    int32_t tmp[16], coeff[16], deq[16], row_out[16];
    uint32_t sse_skip = 0u;
    for (int r = 0; r < 4; ++r) {
        int32_t in[4], out[4];
        for (int c = 0; c < 4; ++c) {
            int32_t d = (int32_t)src[r * 4 + c] - (int32_t)pred[r * 4 + c];
            sse_skip += (uint32_t)(d * d);
            in[c] = d << 2;
        }
        av1v3_fdct4_1d(in, out);
        for (int c = 0; c < 4; ++c) tmp[r * 4 + c] = out[c];
    }
    for (int c = 0; c < 4; ++c) {
        int32_t in[4], out[4];
        for (int r = 0; r < 4; ++r) in[r] = tmp[r * 4 + c];
        av1v3_fdct4_1d(in, out);
        for (int r = 0; r < 4; ++r) coeff[r * 4 + c] = out[r];
    }
    uint32_t dc_rec = av1enc_recip24(dc_q), ac_rec = av1enc_recip24(ac_q);
    uint32_t dc_bias = av1enc_quant_bias(dc_q), ac_bias = av1enc_quant_bias(ac_q);
    uint32_t nz = 0u, nz_bits = 0u;
    for (int i = 0; i < 16; ++i) {
        uint32_t step = (i == 0) ? dc_q : ac_q;
        int32_t qv = av1enc_quant_scalar(coeff[i], (i == 0) ? dc_bias : ac_bias, (i == 0) ? dc_rec : ac_rec);
        levels[i] = (int16_t)qv;
        if (qv) {
            ++nz;
            int32_t a = qv < 0 ? -qv : qv;
            nz_bits += 3u + (uint32_t)(a < 4 ? a : (4 + (int)av1enc_log2((uint32_t)a)));
        }
        deq[i] = av1enc_dequant_scalar(qv, step);
    }
    if (!nz) { memcpy(recon, pred, 16u); return 0u; }
    for (int r = 0; r < 4; ++r) {
        int32_t out[4];
        av1v3_idct4_1d(deq + r * 4, out);
        for (int c = 0; c < 4; ++c) row_out[r * 4 + c] = av1enc_clip16(out[c]);
    }
    uint32_t sse_coded = 0u;
    for (int c = 0; c < 4; ++c) {
        int32_t in[4], out[4];
        for (int r = 0; r < 4; ++r) in[r] = row_out[r * 4 + c];
        av1v3_idct4_1d(in, out);
        for (int r = 0; r < 4; ++r) {
            uint8_t rv = av1enc_clip8((int32_t)pred[r * 4 + c] + ((out[r] + 8) >> 4));
            recon[r * 4 + c] = rv;
            int32_t d = (int32_t)src[r * 4 + c] - (int32_t)rv;
            sse_coded += (uint32_t)(d * d);
        }
    }
    if ((uint64_t)sse_skip <= (uint64_t)sse_coded + (uint64_t)lambda * (uint64_t)(nz_bits + 2u)) {
        memset(levels, 0, 16u * sizeof(int16_t));
        memcpy(recon, pred, 16u);
        return 0u;
    }
    return nz;
}

static __attribute__((noinline, optimize("O2"))) void av1v3_predict_nxn(
    uint8_t *dst, int N, const uint8_t *above_in, const uint8_t *left_in,
    uint8_t top_left_in, int has_above, int has_left, unsigned mode)
{
    static const uint8_t sm4[4] = {255, 149, 85, 64};
    static const uint8_t sm8[8] = {255, 197, 146, 105, 73, 50, 37, 32};
    static const uint8_t sm16[16] = {255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16};
    uint8_t above[16], left[16];
    uint8_t top0 = has_above ? above_in[0] : 127u;
    uint8_t side0 = has_left ? left_in[0] : 129u;
    for (int i = 0; i < N; ++i) {
        above[i] = has_above ? above_in[i] : (has_left ? side0 : 127u);
        left[i]  = has_left  ? left_in[i]  : (has_above ? top0 : 129u);
    }
    uint8_t tl = (has_above && has_left) ? top_left_in : (has_above ? top0 : (has_left ? side0 : 128u));
    if (mode == 1u) {
        for (int r = 0; r < N; ++r) memcpy(dst + r * N, above, (size_t)N);
    } else if (mode == 2u) {
        for (int r = 0; r < N; ++r) memset(dst + r * N, left[r], (size_t)N);
    } else if (mode == AV1V3_SMOOTH) {
        const uint8_t *sm = (N == 4) ? sm4 : (N == 8) ? sm8 : sm16;
        int tr = above[N - 1], bl = left[N - 1];
        for (int r = 0; r < N; ++r) {
            int smr = sm[r];
            for (int c = 0; c < N; ++c) {
                int smc = sm[c];
                int v = smr * above[c] + (256 - smr) * bl + smc * left[r] + (256 - smc) * tr + 256;
                dst[r * N + c] = (uint8_t)(v >> 9);
            }
        }
    } else if (mode == AV1V3_PAETH) {
        for (int r = 0; r < N; ++r) {
            int lv = left[r];
            for (int c = 0; c < N; ++c) {
                int av = above[c];
                int base = av + lv - tl;
                int dl = base - lv; if (dl < 0) dl = -dl;
                int dt = base - av; if (dt < 0) dt = -dt;
                int dtl = base - tl; if (dtl < 0) dtl = -dtl;
                dst[r * N + c] = (uint8_t)((dl <= dt && dl <= dtl) ? lv : (dt <= dtl ? av : tl));
            }
        }
    } else {
        uint8_t dc = 128u;
        int sh = (N == 4) ? 2 : (N == 8) ? 3 : 4;
        if (has_above && has_left) {
            unsigned s = 0;
            for (int i = 0; i < N; ++i) s += above[i] + left[i];
            dc = (uint8_t)((s + (unsigned)N) >> (sh + 1));
        } else if (has_above) {
            unsigned s = 0;
            for (int i = 0; i < N; ++i) s += above[i];
            dc = (uint8_t)((s + (unsigned)(N >> 1)) >> sh);
        } else if (has_left) {
            unsigned s = 0;
            for (int i = 0; i < N; ++i) s += left[i];
            dc = (uint8_t)((s + (unsigned)(N >> 1)) >> sh);
        }
        memset(dst, dc, (size_t)(N * N));
    }
}

#define AV1_MC_OPT optimize("O2")
#define AV1_ME_OPT optimize("O2")

/* Exact AV1 8-tap (W/H > 4) and 4-tap regular (W/H <= 4) subpel MC on ref window (zero large stack!). */
static __attribute__((noinline, AV1_MC_OPT)) void av1v3_mc_win(
    uint8_t *dst, int W, int H, const uint8_t *win, int win_stride, int win_h,
    int x0, int y0, int mv_x_q4, int mv_y_q4, int16_t *im_scratch)
{
    int ix = mv_x_q4 >> 4, fx = mv_x_q4 & 15;
    int iy = mv_y_q4 >> 4, fy = mv_y_q4 & 15;
    int bx = x0 + ix, by = y0 + iy;
    if (fx == 0 && fy == 0) {
        for (int r = 0; r < H; ++r) {
            int sy = av1enc_clamp_i32(by + r, 0, win_h - 1);
            const uint8_t *sr = win + sy * win_stride;
            if (bx >= 0 && bx + W <= win_stride) {
                memcpy(dst + r * W, sr + bx, (size_t)W);
            } else {
                for (int c = 0; c < W; ++c) dst[r * W + c] = sr[av1enc_clamp_i32(bx + c, 0, win_stride - 1)];
            }
        }
        return;
    }
    static const AV1V3_RODATA int16_t subpel_4tap[16][8] = {
        { 0, 0,   0, 128,   0,   0, 0, 0 }, { 0, 0,  -4, 126,   8,  -2, 0, 0 },
        { 0, 0,  -8, 122,  18,  -4, 0, 0 }, { 0, 0, -10, 116,  28,  -6, 0, 0 },
        { 0, 0, -12, 110,  38,  -8, 0, 0 }, { 0, 0, -12, 102,  48, -10, 0, 0 },
        { 0, 0, -14,  94,  58, -10, 0, 0 }, { 0, 0, -12,  84,  66, -10, 0, 0 },
        { 0, 0, -12,  76,  76, -12, 0, 0 }, { 0, 0, -10,  66,  84, -12, 0, 0 },
        { 0, 0, -10,  58,  94, -14, 0, 0 }, { 0, 0, -10,  48, 102, -12, 0, 0 },
        { 0, 0,  -8,  38, 110, -12, 0, 0 }, { 0, 0,  -6,  28, 116, -10, 0, 0 },
        { 0, 0,  -4,  18, 122,  -8, 0, 0 }, { 0, 0,  -2,   8, 126,  -4, 0, 0 }
    };
    const int16_t *tx = (W <= 4) ? subpel_4tap[fx] : av1enc_subpel_taps[fx];
    const int16_t *ty = (H <= 4) ? subpel_4tap[fy] : av1enc_subpel_taps[fy];
    int fast_x = (bx >= 3 && bx + W + 4 <= win_stride);
    int fast_y = (by >= 3 && by + H + 4 <= win_h);
    /* Direct 1D fast paths (all AV1 regular/4-tap filters have t0 == 0 and t7 == 0; direct indexed / row-outer). */
    if (fy == 0 && fast_x) {
        if (fx == 8 && W > 4) {
            for (int r = 0; r < H; ++r) {
                int sy = av1enc_clamp_i32(by + r, 0, win_h - 1);
                const uint8_t *p = win + sy * win_stride + bx - 2;
                uint8_t *dr = dst + r * W;
                int32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4];
                for (int c = 0; c < W; c += 4) {
                    int32_t a5 = p[c + 5];
                    int32_t s0 = ((a0 + a5) << 1) - 14 * (a1 + a4) + 76 * (a2 + a3);
                    dr[c + 0] = av1enc_clip8((((s0 + 4) >> 3) + 8) >> 4);
                    a0 = p[c + 6];
                    int32_t s1 = ((a1 + a0) << 1) - 14 * (a2 + a5) + 76 * (a3 + a4);
                    dr[c + 1] = av1enc_clip8((((s1 + 4) >> 3) + 8) >> 4);
                    a1 = p[c + 7];
                    int32_t s2 = ((a2 + a1) << 1) - 14 * (a3 + a0) + 76 * (a4 + a5);
                    dr[c + 2] = av1enc_clip8((((s2 + 4) >> 3) + 8) >> 4);
                    a2 = p[c + 8];
                    int32_t s3 = ((a3 + a2) << 1) - 14 * (a4 + a1) + 76 * (a5 + a0);
                    dr[c + 3] = av1enc_clip8((((s3 + 4) >> 3) + 8) >> 4);
                    int32_t n0 = a4, n1 = a5, n2 = a0, n3 = a1, n4 = a2;
                    a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4;
                }
            }
            return;
        }
        int32_t t1 = tx[1], t2 = tx[2], t3 = tx[3], t4 = tx[4], t5 = tx[5], t6 = tx[6];
        for (int r = 0; r < H; ++r) {
            int sy = av1enc_clamp_i32(by + r, 0, win_h - 1);
            const uint8_t *p = win + sy * win_stride + bx - 2;
            uint8_t *dr = dst + r * W;
            int32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4];
            for (int c = 0; c < W; c += 2) {
                int32_t a5 = p[c + 5];
                int32_t s0 = a0 * t1 + a1 * t2 + a2 * t3 + a3 * t4 + a4 * t5 + a5 * t6;
                dr[c + 0] = av1enc_clip8((((s0 + 4) >> 3) + 8) >> 4);
                a0 = p[c + 6];
                int32_t s1 = a1 * t1 + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5 + a0 * t6;
                dr[c + 1] = av1enc_clip8((((s1 + 4) >> 3) + 8) >> 4);
                int32_t n4 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = n4;
            }
        }
        return;
    }
    if (fx == 0 && fast_x && fast_y) {
        if (fy == 8 && H > 4) {
            for (int c = 0; c < W; ++c) {
                const uint8_t *p = win + (by - 2) * win_stride + bx + c;
                int32_t a0 = p[0], a1 = p[win_stride], a2 = p[2 * win_stride], a3 = p[3 * win_stride], a4 = p[4 * win_stride];
                const uint8_t *np = p + 5 * win_stride;
                uint8_t *dp = dst + c;
                for (int r = 0; r < H; r += 4) {
                    int32_t a5 = *np; np += win_stride;
                    int32_t s0 = ((a0 + a5) << 1) - 14 * (a1 + a4) + 76 * (a2 + a3);
                    *dp = av1enc_clip8((s0 + 64) >> 7); dp += W;
                    a0 = *np; np += win_stride;
                    int32_t s1 = ((a1 + a0) << 1) - 14 * (a2 + a5) + 76 * (a3 + a4);
                    *dp = av1enc_clip8((s1 + 64) >> 7); dp += W;
                    a1 = *np; np += win_stride;
                    int32_t s2 = ((a2 + a1) << 1) - 14 * (a3 + a0) + 76 * (a4 + a5);
                    *dp = av1enc_clip8((s2 + 64) >> 7); dp += W;
                    a2 = *np; np += win_stride;
                    int32_t s3 = ((a3 + a2) << 1) - 14 * (a4 + a1) + 76 * (a5 + a0);
                    *dp = av1enc_clip8((s3 + 64) >> 7); dp += W;
                    int32_t n0 = a4, n1 = a5, n2 = a0, n3 = a1, n4 = a2;
                    a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4;
                }
            }
            return;
        }
        int32_t t1 = ty[1], t2 = ty[2], t3 = ty[3], t4 = ty[4], t5 = ty[5], t6 = ty[6];
        for (int c = 0; c < W; ++c) {
            const uint8_t *p = win + (by - 2) * win_stride + bx + c;
            int32_t a0 = p[0], a1 = p[win_stride], a2 = p[2 * win_stride], a3 = p[3 * win_stride], a4 = p[4 * win_stride];
            const uint8_t *np = p + 5 * win_stride;
            uint8_t *dp = dst + c;
            for (int r = 0; r < H; r += 2) {
                int32_t a5 = *np; np += win_stride;
                int32_t s0 = a0 * t1 + a1 * t2 + a2 * t3 + a3 * t4 + a4 * t5 + a5 * t6;
                *dp = av1enc_clip8((s0 + 64) >> 7); dp += W;
                a0 = *np; np += win_stride;
                int32_t s1 = a1 * t1 + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5 + a0 * t6;
                *dp = av1enc_clip8((s1 + 64) >> 7); dp += W;
                int32_t n4 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = n4;
            }
        }
        return;
    }
    int r0 = -2, r1 = H + 3;
    if (fx == 0) {
        for (int r = r0; r < r1; ++r) {
            int sy = av1enc_clamp_i32(by + r, 0, win_h - 1);
            const uint8_t *sr = win + sy * win_stride;
            int16_t *ir = im_scratch + (r - r0) * W;
            if (fast_x) {
                const uint8_t *p = sr + bx;
                for (int c = 0; c < W; ++c) ir[c] = (int16_t)(p[c] << 4);
            } else {
                for (int c = 0; c < W; ++c) ir[c] = (int16_t)(sr[av1enc_clamp_i32(bx + c, 0, win_stride - 1)] << 4);
            }
        }
    } else if (fx == 8 && W > 4 && fast_x) {
        for (int r = r0; r < r1; ++r) {
            int sy = av1enc_clamp_i32(by + r, 0, win_h - 1);
            const uint8_t *p = win + sy * win_stride + bx - 2;
            int16_t *ir = im_scratch + (r - r0) * W;
            int32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4];
            for (int c = 0; c < W; c += 4) {
                int32_t a5 = p[c + 5];
                ir[c + 0] = (int16_t)((((a0 + a5) << 1) - 14 * (a1 + a4) + 76 * (a2 + a3) + 4) >> 3);
                a0 = p[c + 6];
                ir[c + 1] = (int16_t)((((a1 + a0) << 1) - 14 * (a2 + a5) + 76 * (a3 + a4) + 4) >> 3);
                a1 = p[c + 7];
                ir[c + 2] = (int16_t)((((a2 + a1) << 1) - 14 * (a3 + a0) + 76 * (a4 + a5) + 4) >> 3);
                a2 = p[c + 8];
                ir[c + 3] = (int16_t)((((a3 + a2) << 1) - 14 * (a4 + a1) + 76 * (a5 + a0) + 4) >> 3);
                int32_t n0 = a4, n1 = a5, n2 = a0, n3 = a1, n4 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4;
            }
        }
    } else {
        int32_t t1 = tx[1], t2 = tx[2], t3 = tx[3], t4 = tx[4], t5 = tx[5], t6 = tx[6];
        for (int r = r0; r < r1; ++r) {
            int sy = av1enc_clamp_i32(by + r, 0, win_h - 1);
            const uint8_t *sr = win + sy * win_stride;
            int16_t *ir = im_scratch + (r - r0) * W;
            if (fast_x) {
                const uint8_t *p = sr + bx - 2;
                int32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4];
                for (int c = 0; c < W; c += 2) {
                    int32_t a5 = p[c + 5];
                    int32_t s0 = a0 * t1 + a1 * t2 + a2 * t3 + a3 * t4 + a4 * t5 + a5 * t6;
                    ir[c + 0] = (int16_t)((s0 + 4) >> 3);
                    a0 = p[c + 6];
                    int32_t s1 = a1 * t1 + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5 + a0 * t6;
                    ir[c + 1] = (int16_t)((s1 + 4) >> 3);
                    int32_t n4 = a0;
                    a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = n4;
                }
            } else {
                for (int c = 0; c < W; ++c) {
                    int32_t s = 0;
                    for (int k = 1; k <= 6; ++k) s += (int32_t)sr[av1enc_clamp_i32(bx + c + k - 3, 0, win_stride - 1)] * tx[k];
                    ir[c] = (int16_t)av1enc_clamp_i32((s + 4) >> 3, -32768, 32767);
                }
            }
        }
    }
    if (fy == 8 && H > 4) {
        for (int c = 0; c < W; ++c) {
            const int16_t *p = im_scratch + c;
            int32_t a0 = p[0], a1 = p[W], a2 = p[2 * W], a3 = p[3 * W], a4 = p[4 * W];
            const int16_t *np = p + 5 * W;
            uint8_t *dp = dst + c;
            for (int r = 0; r < H; r += 4) {
                int32_t a5 = *np; np += W;
                int32_t s0 = ((a0 + a5) << 1) - 14 * (a1 + a4) + 76 * (a2 + a3);
                *dp = av1enc_clip8((s0 + 1024) >> 11); dp += W;
                a0 = *np; np += W;
                int32_t s1 = ((a1 + a0) << 1) - 14 * (a2 + a5) + 76 * (a3 + a4);
                *dp = av1enc_clip8((s1 + 1024) >> 11); dp += W;
                a1 = *np; np += W;
                int32_t s2 = ((a2 + a1) << 1) - 14 * (a3 + a0) + 76 * (a4 + a5);
                *dp = av1enc_clip8((s2 + 1024) >> 11); dp += W;
                a2 = *np; np += W;
                int32_t s3 = ((a3 + a2) << 1) - 14 * (a4 + a1) + 76 * (a5 + a0);
                *dp = av1enc_clip8((s3 + 1024) >> 11); dp += W;
                int32_t n0 = a4, n1 = a5, n2 = a0, n3 = a1, n4 = a2;
                a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4;
            }
        }
    } else {
        int32_t t1 = ty[1], t2 = ty[2], t3 = ty[3], t4 = ty[4], t5 = ty[5], t6 = ty[6];
        for (int c = 0; c < W; ++c) {
            const int16_t *p = im_scratch + c;
            int32_t a0 = p[0], a1 = p[W], a2 = p[2 * W], a3 = p[3 * W], a4 = p[4 * W];
            const int16_t *np = p + 5 * W;
            uint8_t *dp = dst + c;
            for (int r = 0; r < H; r += 2) {
                int32_t a5 = *np; np += W;
                int32_t s0 = a0 * t1 + a1 * t2 + a2 * t3 + a3 * t4 + a4 * t5 + a5 * t6;
                *dp = av1enc_clip8((s0 + 1024) >> 11); dp += W;
                a0 = *np; np += W;
                int32_t s1 = a1 * t1 + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5 + a0 * t6;
                *dp = av1enc_clip8((s1 + 1024) >> 11); dp += W;
                int32_t n4 = a0;
                a0 = a2; a1 = a3; a2 = a4; a3 = a5; a4 = n4;
            }
        }
    }
}

static inline uint32_t av1v3_est_mv_comp_bits_hp(int32_t diff, uint32_t hb) {
    if (diff == 0) return 0u;
    uint32_t mag = (uint32_t)(diff < 0 ? -diff : diff) - 1u;
    uint32_t whole = mag >> 3;
    uint32_t b = 4u + hb;
    if (whole >= 2u) b += 2u * (31u - (uint32_t)__builtin_clz(whole));
    return b;
}

static inline uint32_t av1v3_est_mv_diff_bits(Av1V3Mv mv, Av1V3Mv pred, int allow_hp) {
    uint32_t hb = allow_hp ? 1u : 0u;
    return 2u + av1v3_est_mv_comp_bits_hp((int32_t)mv.y - (int32_t)pred.y, hb)
              + av1v3_est_mv_comp_bits_hp((int32_t)mv.x - (int32_t)pred.x, hb);
}

static inline uint32_t av1v3_iabs(int d) {
    int m = d >> 31;
    return (uint32_t)((d ^ m) - m);
}

static __attribute__((noinline, AV1_ME_OPT)) uint32_t av1v3_sad_int_bounded(
    const uint8_t *sy, int N, const uint8_t *rw_y, int lx0, int ly0,
    int dx, int dy, uint32_t limit = ~0u)
{
    uint32_t sad = 0u;
    int bx = lx0 + 19 + dx, by = ly0 + 19 + dy;
    for (int r = 0; r < N; ++r) {
        const uint8_t *sr = sy + r * N, *rr = rw_y + (by + r) * 104 + bx;
        for (int c = 0; c < N; c += 4) {
            sad += av1v3_iabs((int)sr[c + 0] - (int)rr[c + 0])
                 + av1v3_iabs((int)sr[c + 1] - (int)rr[c + 1])
                 + av1v3_iabs((int)sr[c + 2] - (int)rr[c + 2])
                 + av1v3_iabs((int)sr[c + 3] - (int)rr[c + 3]);
        }
        if (sad >= limit) return sad;
    }
    return sad;
}

static __attribute__((noinline, AV1_ME_OPT)) uint32_t av1v3_sad_bilin_bounded(
    const uint8_t *sy, int N, const uint8_t *rw_y, int lx0, int ly0,
    int mv_x, int mv_y, uint32_t limit = ~0u)
{
    int dx = mv_x >> 3, fx = mv_x & 7;
    int dy = mv_y >> 3, fy = mv_y & 7;
    if (!fx && !fy) return av1v3_sad_int_bounded(sy, N, rw_y, lx0, ly0, dx, dy, limit);
    int bx = lx0 + 19 + dx, by = ly0 + 19 + dy;
    uint32_t sad = 0u;
    if (((fx | fy) & 1) == 0) {
        const int qx = fx >> 1, qy = fy >> 1;
        if (qy == 0) {
            if (qx == 2) {
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx;
                    int v0 = r0[0];
                    for (int c = 0; c < N; c += 4) {
                        int v1 = r0[c + 1], v2 = r0[c + 2], v3 = r0[c + 3], v4 = r0[c + 4];
                        sad += av1v3_iabs((int)sr[c + 0] - ((v0 + v1 + 1) >> 1))
                             + av1v3_iabs((int)sr[c + 1] - ((v1 + v2 + 1) >> 1))
                             + av1v3_iabs((int)sr[c + 2] - ((v2 + v3 + 1) >> 1))
                             + av1v3_iabs((int)sr[c + 3] - ((v3 + v4 + 1) >> 1));
                        v0 = v4;
                    }
                    if (sad >= limit) return sad;
                }
            } else if (qx == 1) {
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx;
                    int v0 = r0[0];
                    for (int c = 0; c < N; c += 4) {
                        int v1 = r0[c + 1], v2 = r0[c + 2], v3 = r0[c + 3], v4 = r0[c + 4];
                        sad += av1v3_iabs((int)sr[c + 0] - (((v0 << 1) + v0 + v1 + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 1] - (((v1 << 1) + v1 + v2 + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 2] - (((v2 << 1) + v2 + v3 + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 3] - (((v3 << 1) + v3 + v4 + 2) >> 2));
                        v0 = v4;
                    }
                    if (sad >= limit) return sad;
                }
            } else {
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx;
                    int v0 = r0[0];
                    for (int c = 0; c < N; c += 4) {
                        int v1 = r0[c + 1], v2 = r0[c + 2], v3 = r0[c + 3], v4 = r0[c + 4];
                        sad += av1v3_iabs((int)sr[c + 0] - (((v1 << 1) + v1 + v0 + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 1] - (((v2 << 1) + v2 + v1 + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 2] - (((v3 << 1) + v3 + v2 + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 3] - (((v4 << 1) + v4 + v3 + 2) >> 2));
                        v0 = v4;
                    }
                    if (sad >= limit) return sad;
                }
            }
            return sad;
        }
        if (qx == 0) {
            if (qy == 2) {
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx, *r1 = r0 + 104;
                    for (int c = 0; c < N; c += 4) {
                        sad += av1v3_iabs((int)sr[c + 0] - (((int)r0[c + 0] + (int)r1[c + 0] + 1) >> 1))
                             + av1v3_iabs((int)sr[c + 1] - (((int)r0[c + 1] + (int)r1[c + 1] + 1) >> 1))
                             + av1v3_iabs((int)sr[c + 2] - (((int)r0[c + 2] + (int)r1[c + 2] + 1) >> 1))
                             + av1v3_iabs((int)sr[c + 3] - (((int)r0[c + 3] + (int)r1[c + 3] + 1) >> 1));
                    }
                    if (sad >= limit) return sad;
                }
            } else {
                const int sw = (qy == 3) ? 1 : 0;
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N;
                    const uint8_t *ra = rw_y + (by + r + sw) * 104 + bx;
                    const uint8_t *rb = rw_y + (by + r + (1 - sw)) * 104 + bx;
                    for (int c = 0; c < N; c += 4) {
                        int a0 = ra[c + 0], a1 = ra[c + 1], a2 = ra[c + 2], a3 = ra[c + 3];
                        sad += av1v3_iabs((int)sr[c + 0] - (((a0 << 1) + a0 + (int)rb[c + 0] + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 1] - (((a1 << 1) + a1 + (int)rb[c + 1] + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 2] - (((a2 << 1) + a2 + (int)rb[c + 2] + 2) >> 2))
                             + av1v3_iabs((int)sr[c + 3] - (((a3 << 1) + a3 + (int)rb[c + 3] + 2) >> 2));
                    }
                    if (sad >= limit) return sad;
                }
            }
            return sad;
        }
        if (qx == 2 && qy == 2) {
            for (int r = 0; r < N; ++r) {
                const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx, *r1 = r0 + 104;
                int c0 = (int)r0[0] + (int)r1[0];
                for (int c = 0; c < N; c += 4) {
                    int c1 = (int)r0[c + 1] + (int)r1[c + 1];
                    int c2 = (int)r0[c + 2] + (int)r1[c + 2];
                    int c3 = (int)r0[c + 3] + (int)r1[c + 3];
                    int c4 = (int)r0[c + 4] + (int)r1[c + 4];
                    sad += av1v3_iabs((int)sr[c + 0] - ((c0 + c1 + 2) >> 2))
                         + av1v3_iabs((int)sr[c + 1] - ((c1 + c2 + 2) >> 2))
                         + av1v3_iabs((int)sr[c + 2] - ((c2 + c3 + 2) >> 2))
                         + av1v3_iabs((int)sr[c + 3] - ((c3 + c4 + 2) >> 2));
                    c0 = c4;
                }
                if (sad >= limit) return sad;
            }
            return sad;
        }
        if (qx == 2) {
            const int sw = (qy == 3) ? 1 : 0;
            for (int r = 0; r < N; ++r) {
                const uint8_t *sr = sy + r * N;
                const uint8_t *ra = rw_y + (by + r + sw) * 104 + bx;
                const uint8_t *rb = rw_y + (by + r + (1 - sw)) * 104 + bx;
                int t0 = ((int)ra[0] << 1) + (int)ra[0] + (int)rb[0];
                for (int c = 0; c < N; c += 4) {
                    int a1 = ra[c + 1], a2 = ra[c + 2], a3 = ra[c + 3], a4 = ra[c + 4];
                    int t1 = (a1 << 1) + a1 + (int)rb[c + 1];
                    int t2 = (a2 << 1) + a2 + (int)rb[c + 2];
                    int t3 = (a3 << 1) + a3 + (int)rb[c + 3];
                    int t4 = (a4 << 1) + a4 + (int)rb[c + 4];
                    sad += av1v3_iabs((int)sr[c + 0] - ((t0 + t1 + 4) >> 3))
                         + av1v3_iabs((int)sr[c + 1] - ((t1 + t2 + 4) >> 3))
                         + av1v3_iabs((int)sr[c + 2] - ((t2 + t3 + 4) >> 3))
                         + av1v3_iabs((int)sr[c + 3] - ((t3 + t4 + 4) >> 3));
                    t0 = t4;
                }
                if (sad >= limit) return sad;
            }
            return sad;
        }
        if (qy == 2) {
            if (qx == 1) {
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx, *r1 = r0 + 104;
                    int c0 = (int)r0[0] + (int)r1[0];
                    for (int c = 0; c < N; c += 4) {
                        int c1 = (int)r0[c + 1] + (int)r1[c + 1];
                        int c2 = (int)r0[c + 2] + (int)r1[c + 2];
                        int c3 = (int)r0[c + 3] + (int)r1[c + 3];
                        int c4 = (int)r0[c + 4] + (int)r1[c + 4];
                        sad += av1v3_iabs((int)sr[c + 0] - (((c0 << 1) + c0 + c1 + 4) >> 3))
                             + av1v3_iabs((int)sr[c + 1] - (((c1 << 1) + c1 + c2 + 4) >> 3))
                             + av1v3_iabs((int)sr[c + 2] - (((c2 << 1) + c2 + c3 + 4) >> 3))
                             + av1v3_iabs((int)sr[c + 3] - (((c3 << 1) + c3 + c4 + 4) >> 3));
                        c0 = c4;
                    }
                    if (sad >= limit) return sad;
                }
            } else {
                for (int r = 0; r < N; ++r) {
                    const uint8_t *sr = sy + r * N, *r0 = rw_y + (by + r) * 104 + bx, *r1 = r0 + 104;
                    int c0 = (int)r0[0] + (int)r1[0];
                    for (int c = 0; c < N; c += 4) {
                        int c1 = (int)r0[c + 1] + (int)r1[c + 1];
                        int c2 = (int)r0[c + 2] + (int)r1[c + 2];
                        int c3 = (int)r0[c + 3] + (int)r1[c + 3];
                        int c4 = (int)r0[c + 4] + (int)r1[c + 4];
                        sad += av1v3_iabs((int)sr[c + 0] - (((c1 << 1) + c1 + c0 + 4) >> 3))
                             + av1v3_iabs((int)sr[c + 1] - (((c2 << 1) + c2 + c1 + 4) >> 3))
                             + av1v3_iabs((int)sr[c + 2] - (((c3 << 1) + c3 + c2 + 4) >> 3))
                             + av1v3_iabs((int)sr[c + 3] - (((c4 << 1) + c4 + c3 + 4) >> 3));
                        c0 = c4;
                    }
                    if (sad >= limit) return sad;
                }
            }
            return sad;
        }
        const int sw = (qy == 3) ? 1 : 0;
        if (qx == 1) {
            for (int r = 0; r < N; ++r) {
                const uint8_t *sr = sy + r * N;
                const uint8_t *ra = rw_y + (by + r + sw) * 104 + bx;
                const uint8_t *rb = rw_y + (by + r + (1 - sw)) * 104 + bx;
                int t0 = ((int)ra[0] << 1) + (int)ra[0] + (int)rb[0];
                for (int c = 0; c < N; c += 4) {
                    int a1 = ra[c + 1], a2 = ra[c + 2], a3 = ra[c + 3], a4 = ra[c + 4];
                    int t1 = (a1 << 1) + a1 + (int)rb[c + 1];
                    int t2 = (a2 << 1) + a2 + (int)rb[c + 2];
                    int t3 = (a3 << 1) + a3 + (int)rb[c + 3];
                    int t4 = (a4 << 1) + a4 + (int)rb[c + 4];
                    sad += av1v3_iabs((int)sr[c + 0] - (((t0 << 1) + t0 + t1 + 8) >> 4))
                         + av1v3_iabs((int)sr[c + 1] - (((t1 << 1) + t1 + t2 + 8) >> 4))
                         + av1v3_iabs((int)sr[c + 2] - (((t2 << 1) + t2 + t3 + 8) >> 4))
                         + av1v3_iabs((int)sr[c + 3] - (((t3 << 1) + t3 + t4 + 8) >> 4));
                    t0 = t4;
                }
                if (sad >= limit) return sad;
            }
        } else {
            for (int r = 0; r < N; ++r) {
                const uint8_t *sr = sy + r * N;
                const uint8_t *ra = rw_y + (by + r + sw) * 104 + bx;
                const uint8_t *rb = rw_y + (by + r + (1 - sw)) * 104 + bx;
                int t0 = ((int)ra[0] << 1) + (int)ra[0] + (int)rb[0];
                for (int c = 0; c < N; c += 4) {
                    int a1 = ra[c + 1], a2 = ra[c + 2], a3 = ra[c + 3], a4 = ra[c + 4];
                    int t1 = (a1 << 1) + a1 + (int)rb[c + 1];
                    int t2 = (a2 << 1) + a2 + (int)rb[c + 2];
                    int t3 = (a3 << 1) + a3 + (int)rb[c + 3];
                    int t4 = (a4 << 1) + a4 + (int)rb[c + 4];
                    sad += av1v3_iabs((int)sr[c + 0] - (((t1 << 1) + t1 + t0 + 8) >> 4))
                         + av1v3_iabs((int)sr[c + 1] - (((t2 << 1) + t2 + t1 + 8) >> 4))
                         + av1v3_iabs((int)sr[c + 2] - (((t3 << 1) + t3 + t2 + 8) >> 4))
                         + av1v3_iabs((int)sr[c + 3] - (((t4 << 1) + t4 + t3 + 8) >> 4));
                    t0 = t4;
                }
                if (sad >= limit) return sad;
            }
        }
        return sad;
    }
    int w00 = (8 - fx) * (8 - fy), w01 = fx * (8 - fy), w10 = (8 - fx) * fy, w11 = fx * fy;
    for (int r = 0; r < N; ++r) {
        const uint8_t *sr = sy + r * N;
        const uint8_t *r0 = rw_y + (by + r) * 104 + bx;
        const uint8_t *r1 = r0 + 104;
        for (int c = 0; c < N; ++c) {
            int p = (w00 * r0[c] + w01 * r0[c + 1] + w10 * r1[c] + w11 * r1[c + 1] + 32) >> 6;
            sad += av1v3_iabs((int)sr[c] - p);
        }
        if (sad >= limit) return sad;
    }
    return sad;
}

/* Fast integer diamond + 4-dir bilinear quarter-pel ME (bounded early-exit + opposite-dir skip). */
static __attribute__((noinline, AV1_ME_OPT)) Av1V3Mv av1v3_search_mv_win(
    const uint8_t *sy, int N, const uint8_t *rw_y, int lx0, int ly0,
    Av1V3Mv pred, uint32_t ac_q, int allow_hp, int enable_subpel, int16_t *im_scratch)
{
    (void)im_scratch;
    uint32_t mv_lam = ac_q >> 3; if (!mv_lam) mv_lam = 1u;
    int best_dx = av1enc_clamp_i32((pred.x + 4) >> 3, -12, 12);
    int best_dy = av1enc_clamp_i32((pred.y + 4) >> 3, -12, 12);
    Av1V3Mv c_init = { (int16_t)(best_dy * 8), (int16_t)(best_dx * 8) };
    uint32_t best_c = av1v3_sad_int_bounded(sy, N, rw_y, lx0, ly0, best_dx, best_dy)
                    + mv_lam * av1v3_est_mv_diff_bits(c_init, pred, allow_hp);
    if (best_dx != 0 || best_dy != 0) {
        Av1V3Mv z = {0, 0};
        uint32_t pen = mv_lam * av1v3_est_mv_diff_bits(z, pred, allow_hp);
        if (pen < best_c) {
            uint32_t c0 = pen + av1v3_sad_int_bounded(sy, N, rw_y, lx0, ly0, 0, 0, best_c - pen);
            if (c0 < best_c) { best_c = c0; best_dx = 0; best_dy = 0; }
        }
    }
    static const int8_t steps[4][2] = {{0,-1},{0,1},{-1,0},{1,0}};
    static const int8_t opp4[4] = {1, 0, 3, 2};
    int s0 = (N >= 16) ? 4 : 2;
    for (int step = s0; step >= 1; step >>= 1) {
        int max_it = (step == 1) ? 3 : 2;
        int skip_k = -1;
        for (int it = 0; it < max_it; ++it) {
            int win_k = -1, ndx = best_dx, ndy = best_dy;
            for (int k = 0; k < 4; ++k) {
                if (k == skip_k) continue;
                int cx = best_dx + steps[k][0] * step, cy = best_dy + steps[k][1] * step;
                if (cx < -12 || cx > 12 || cy < -12 || cy > 12) continue;
                Av1V3Mv cand = { (int16_t)(cy * 8), (int16_t)(cx * 8) };
                uint32_t pen = mv_lam * av1v3_est_mv_diff_bits(cand, pred, allow_hp);
                if (pen >= best_c) continue;
                uint32_t c = pen + av1v3_sad_int_bounded(sy, N, rw_y, lx0, ly0, cx, cy, best_c - pen);
                if (c < best_c) { best_c = c; ndx = cx; ndy = cy; win_k = k; }
            }
            best_dx = ndx; best_dy = ndy;
            if (win_k < 0) break;
            skip_k = opp4[win_k];
        }
    }
    int mv_x = best_dx * 8, mv_y = best_dy * 8;
    if (enable_subpel) {
        for (int sp = 4; sp >= (allow_hp ? 1 : 2); sp >>= 1) {
            int bx = mv_x, by = mv_y;
            for (int k = 0; k < 4; ++k) {
                int cx = mv_x + steps[k][0] * sp, cy = mv_y + steps[k][1] * sp;
                if (cx < -96 || cx > 96 || cy < -96 || cy > 96) continue;
                Av1V3Mv cand = { (int16_t)cy, (int16_t)cx };
                uint32_t pen = mv_lam * av1v3_est_mv_diff_bits(cand, pred, allow_hp);
                if (pen >= best_c) continue;
                uint32_t c = pen + av1v3_sad_bilin_bounded(sy, N, rw_y, lx0, ly0, cx, cy, best_c - pen);
                if (c < best_c) { best_c = c; bx = cx; by = cy; }
            }
            mv_x = bx; mv_y = by;
        }
    }
    Av1V3Mv r = { (int16_t)mv_y, (int16_t)mv_x };
    return r;
}
#endif /* AV1ENC_NO_MC_ME */

#ifndef AV1ENC_NO_LF_FILTERS
static inline void av1v3_lf_filter4_1d(uint8_t *q, int step, int limit, int blimit, int thresh) {
    if (step == 1) av1enc_lf_span4_v(q, 1, 1u, limit, blimit, thresh);
    else av1enc_lf_span4_h(q, step, 1u, limit, blimit, thresh);
}

static inline unsigned av1v3_cdef_log2(unsigned v) { return v > 1u ? (31u - (unsigned)__builtin_clz(v)) : 0u; }
static inline int av1v3_cdef_constrain(int diff, unsigned str, unsigned sh) {
    int a = diff < 0 ? -diff : diff;
    int v = (int)str - (a >> sh);
    if (v <= 0) return 0;
    int m = a < v ? a : v;
    return diff < 0 ? -m : m;
}

static __attribute__((noinline, AV1_LF_OPT)) void av1v3_cdef_filter_edge(
    const uint8_t *sp, int ss, uint8_t *dp, int ds,
    int gx0, int gy0, int pw, int ph, int side,
    unsigned dir, unsigned pri, unsigned sec, unsigned psh, unsigned ssh, int pw0, int pw1)
{
    static const int8_t offsets[8][2][2] = {
        {{1, -1}, {2, -2}}, {{1, 0}, {2, -1}}, {{1, 0}, {2, 0}}, {{1, 0}, {2, 1}},
        {{1, 1}, {2, 2}}, {{0, 1}, {1, 2}}, {{0, 1}, {0, 2}}, {{0, 1}, {-1, 2}}
    };
    unsigned ptaps[2] = { (unsigned)pw0, (unsigned)pw1 };
    for (int ly = 0; ly < side; ++ly) {
        for (int lx = 0; lx < side; ++lx) {
            int val = sp[ly * ss + lx], lo = val, hi = val, sum = 0;
            for (int sd = -2; sd <= 2; sd += 2) {
                unsigned dd = (dir + (unsigned)sd) & 7u;
                unsigned st = sd ? sec : pri, sh = sd ? ssh : psh;
                if (!st) continue;
                for (unsigned tap = 0u; tap < 2u; ++tap) {
                    unsigned wt = sd ? (2u - tap) : ptaps[tap];
                    for (int sg = -1; sg <= 1; sg += 2) {
                        int dx_o = sg * offsets[dd][tap][0], dy_o = sg * offsets[dd][tap][1];
                        int gx = gx0 + lx + dx_o, gy = gy0 + ly + dy_o;
                        if (gx < 0 || gx >= pw || gy < 0 || gy >= ph) continue;
                        int nb = sp[(ly + dy_o) * ss + (lx + dx_o)];
                        if (nb < lo) lo = nb;
                        if (nb > hi) hi = nb;
                        sum += (int)wt * av1v3_cdef_constrain(nb - val, st, sh);
                    }
                }
            }
            int out = val + ((8 + sum - (sum < 0)) >> 4);
            if (out < lo) out = lo; else if (out > hi) out = hi;
            dp[ly * ds + lx] = (uint8_t)out;
        }
    }
}

/* Filter one 8x8 luma + 4x4 U/V block with CDEF (sp_* point to top-left pixel with 2px halo!). */
static __attribute__((noinline, AV1_LF_OPT)) void av1v3_cdef_filter_8x8(
    const uint8_t *sy, int sy_stride, uint8_t *dy, int dy_stride,
    const uint8_t *su, int su_stride, uint8_t *du, int du_stride,
    const uint8_t *sv, int sv_stride, uint8_t *dv, int dv_stride,
    int bx, int by, int w, int h, unsigned yp, unsigned ys, unsigned uvp, unsigned uvs)
{
    static const int8_t offsets[8][2][2] = {
        {{1, -1}, {2, -2}}, {{1, 0}, {2, -1}}, {{1, 0}, {2, 0}}, {{1, 0}, {2, 1}},
        {{1, 1}, {2, 2}}, {{0, 1}, {1, 2}}, {{0, 1}, {0, 2}}, {{0, 1}, {-1, 2}}
    };
    int32_t line[8][15];
    memset(line, 0, sizeof(line));
    for (int r = 0; r < 8; ++r) {
        const uint8_t *row = sy + r * sy_stride;
        int s0=row[0]-128, s1=row[1]-128, s2=row[2]-128, s3=row[3]-128;
        int s4=row[4]-128, s5=row[5]-128, s6=row[6]-128, s7=row[7]-128;
        int r2 = r >> 1;
        line[2][r] = s0+s1+s2+s3+s4+s5+s6+s7;
        line[6][0]+=s0; line[6][1]+=s1; line[6][2]+=s2; line[6][3]+=s3;
        line[6][4]+=s4; line[6][5]+=s5; line[6][6]+=s6; line[6][7]+=s7;
        line[0][r+0]+=s0; line[0][r+1]+=s1; line[0][r+2]+=s2; line[0][r+3]+=s3;
        line[0][r+4]+=s4; line[0][r+5]+=s5; line[0][r+6]+=s6; line[0][r+7]+=s7;
        line[4][7+r-0]+=s0; line[4][7+r-1]+=s1; line[4][7+r-2]+=s2; line[4][7+r-3]+=s3;
        line[4][7+r-4]+=s4; line[4][7+r-5]+=s5; line[4][7+r-6]+=s6; line[4][7+r-7]+=s7;
        line[1][r+0]+=s0+s1; line[1][r+1]+=s2+s3; line[1][r+2]+=s4+s5; line[1][r+3]+=s6+s7;
        line[3][3+r+0]+=s0+s1; line[3][3+r-1]+=s2+s3; line[3][3+r-2]+=s4+s5; line[3][3+r-3]+=s6+s7;
        line[5][3-r2]+=s0; line[5][4-r2]+=s1; line[5][5-r2]+=s2; line[5][6-r2]+=s3;
        line[5][7-r2]+=s4; line[5][8-r2]+=s5; line[5][9-r2]+=s6; line[5][10-r2]+=s7;
        line[7][0+r2]+=s0; line[7][1+r2]+=s1; line[7][2+r2]+=s2; line[7][3+r2]+=s3;
        line[7][4+r2]+=s4; line[7][5+r2]+=s5; line[7][6+r2]+=s6; line[7][7+r2]+=s7;
    }
    uint32_t cost[8];
    for (unsigned d = 0u; d < 8u; d += 4u) {
        const int32_t *l = line[d];
        cost[d] = (uint32_t)(l[0]*l[0] + l[14]*l[14]) * 840u
                + (uint32_t)(l[1]*l[1] + l[13]*l[13]) * 420u
                + (uint32_t)(l[2]*l[2] + l[12]*l[12]) * 280u
                + (uint32_t)(l[3]*l[3] + l[11]*l[11]) * 210u
                + (uint32_t)(l[4]*l[4] + l[10]*l[10]) * 168u
                + (uint32_t)(l[5]*l[5] + l[9]*l[9]) * 140u
                + (uint32_t)(l[6]*l[6] + l[8]*l[8]) * 120u
                + (uint32_t)(l[7]*l[7]) * 105u;
    }
    for (unsigned d = 2u; d < 8u; d += 4u) {
        const int32_t *l = line[d];
        uint32_t sq = (uint32_t)(l[0]*l[0] + l[1]*l[1] + l[2]*l[2] + l[3]*l[3]
                               + l[4]*l[4] + l[5]*l[5] + l[6]*l[6] + l[7]*l[7]);
        cost[d] = sq * 105u;
    }
    for (unsigned d = 1u; d < 8u; d += 2u) {
        const int32_t *l = line[d];
        uint32_t mid = (uint32_t)(l[3]*l[3] + l[4]*l[4] + l[5]*l[5] + l[6]*l[6] + l[7]*l[7]);
        cost[d] = (uint32_t)(l[0]*l[0] + l[10]*l[10]) * 420u
                + (uint32_t)(l[1]*l[1] + l[9]*l[9]) * 210u
                + (uint32_t)(l[2]*l[2] + l[8]*l[8]) * 140u
                + mid * 105u;
    }
    unsigned best = 0u;
    for (unsigned d = 1u; d < 8u; ++d) {
        if (cost[d] > cost[best]) best = d;
    }
    unsigned var = (cost[best] - cost[best ^ 4u]) >> 10;
    unsigned adj = av1v3_cdef_log2(var >> 6); if (adj > 12u) adj = 12u;
    unsigned y_adj = var ? ((yp * (4u + adj) + 8u) >> 4) : 0u;

    for (unsigned pl = 0u; pl < 3u; ++pl) {
        unsigned sub = pl != 0u;
        unsigned pri = sub ? uvp : y_adj, sec = sub ? uvs : ys;
        if (!(pri || sec)) continue;
        unsigned dir = (sub ? uvp : yp) ? best : 0u;
        unsigned damp = 5u - sub;
        unsigned psh = damp - (av1v3_cdef_log2(pri) < damp ? av1v3_cdef_log2(pri) : damp);
        unsigned ssh = damp - (av1v3_cdef_log2(sec) < damp ? av1v3_cdef_log2(sec) : damp);
        int pw0 = (int)(4u - (pri & 1u)), pw1 = (int)(2u + (pri & 1u));
        int pw = w >> sub, ph = h >> sub, side = 8 >> sub;
        const uint8_t *sp = (pl == 0u) ? sy : (pl == 1u) ? su : sv;
        int ss = (pl == 0u) ? sy_stride : (pl == 1u) ? su_stride : sv_stride;
        uint8_t *dp = (pl == 0u) ? dy : (pl == 1u) ? du : dv;
        int ds = (pl == 0u) ? dy_stride : (pl == 1u) ? du_stride : dv_stride;
        int gx0 = bx >> sub, gy0 = by >> sub;
        if (gx0 >= 2 && gx0 + side + 2 <= pw && gy0 >= 2 && gy0 + side + 2 <= ph) {
            /* Interior fast path: hoisted byte stride deltas, zero bounds checks, shift-add weights. */
            const unsigned dm = (dir - 2u) & 7u, dp_d = (dir + 2u) & 7u;
            const int o_p0 = offsets[dir][0][1] * ss + offsets[dir][0][0];
            const int o_p1 = offsets[dir][1][1] * ss + offsets[dir][1][0];
            const int o_m0 = offsets[dm][0][1] * ss + offsets[dm][0][0];
            const int o_m1 = offsets[dm][1][1] * ss + offsets[dm][1][0];
            const int o_q0 = offsets[dp_d][0][1] * ss + offsets[dp_d][0][0];
            const int o_q1 = offsets[dp_d][1][1] * ss + offsets[dp_d][1][0];
            const int pri_odd = (int)(pri & 1u);
            for (int ly = 0; ly < side; ++ly) {
                const uint8_t *sr = sp + ly * ss;
                uint8_t *dr = dp + ly * ds;
                for (int lx = 0; lx < side; ++lx) {
                    const uint8_t *p = sr + lx;
                    int val = *p, lo = val, hi = val, sum = 0;
                    if (pri) {
                        int a0 = p[-o_p0], a1 = p[o_p0], b0 = p[-o_p1], b1 = p[o_p1];
                        if (a0 < lo) lo = a0; else if (a0 > hi) hi = a0;
                        if (a1 < lo) lo = a1; else if (a1 > hi) hi = a1;
                        if (b0 < lo) lo = b0; else if (b0 > hi) hi = b0;
                        if (b1 < lo) lo = b1; else if (b1 > hi) hi = b1;
                        int pa = av1v3_cdef_constrain(a0 - val, pri, psh) + av1v3_cdef_constrain(a1 - val, pri, psh);
                        int pb = av1v3_cdef_constrain(b0 - val, pri, psh) + av1v3_cdef_constrain(b1 - val, pri, psh);
                        if (pri_odd) { int t = pa + pb; sum += (t << 1) + t; }
                        else         { sum += (pa << 2) + (pb << 1); }
                    }
                    if (sec) {
                        int c0 = p[-o_m0], c1 = p[o_m0], c2 = p[-o_q0], c3 = p[o_q0];
                        if (c0 < lo) lo = c0; else if (c0 > hi) hi = c0;
                        if (c1 < lo) lo = c1; else if (c1 > hi) hi = c1;
                        if (c2 < lo) lo = c2; else if (c2 > hi) hi = c2;
                        if (c3 < lo) lo = c3; else if (c3 > hi) hi = c3;
                        int s2 = av1v3_cdef_constrain(c0 - val, sec, ssh) + av1v3_cdef_constrain(c1 - val, sec, ssh)
                               + av1v3_cdef_constrain(c2 - val, sec, ssh) + av1v3_cdef_constrain(c3 - val, sec, ssh);
                        int d0 = p[-o_m1], d1 = p[o_m1], d2 = p[-o_q1], d3 = p[o_q1];
                        if (d0 < lo) lo = d0; else if (d0 > hi) hi = d0;
                        if (d1 < lo) lo = d1; else if (d1 > hi) hi = d1;
                        if (d2 < lo) lo = d2; else if (d2 > hi) hi = d2;
                        if (d3 < lo) lo = d3; else if (d3 > hi) hi = d3;
                        int s1 = av1v3_cdef_constrain(d0 - val, sec, ssh) + av1v3_cdef_constrain(d1 - val, sec, ssh)
                               + av1v3_cdef_constrain(d2 - val, sec, ssh) + av1v3_cdef_constrain(d3 - val, sec, ssh);
                        sum += (s2 << 1) + s1;
                    }
                    int out = val + ((8 + sum - (sum < 0)) >> 4);
                    if (out < lo) out = lo; else if (out > hi) out = hi;
                    dr[lx] = (uint8_t)out;
                }
            }
        } else {
            av1v3_cdef_filter_edge(sp, ss, dp, ds, gx0, gy0, pw, ph, side, dir, pri, sec, psh, ssh, pw0, pw1);
        }
    }
}
#endif /* AV1ENC_NO_LF_FILTERS */

/* ==================== EC CORE CDF PERSISTENCE + TILE WRITER ==================== */
#ifndef AV1ENC_NO_EC
#ifdef AV1ENC_ROLE_EC
#define AV1_EC_OPT optimize("O2")
#else
#define AV1_EC_OPT optimize("Os")
#endif

typedef struct {
    uint16_t part_w64[4][11];
    uint16_t part_w32[4][11];
    uint16_t part_w16[4][11];
    uint16_t part_w8[4][5];
    uint16_t skip[3][3];
    uint16_t is_inter[4][3];
    uint16_t single_ref[3][6][3];
    uint16_t new_mv[6][3];
    uint16_t zero_mv[2][3];
    uint16_t ref_mv[6][3];
    uint16_t drl_mode[3][3];
    uint16_t mv_joint[5];
    uint16_t mv_sign[2][3];
    uint16_t mv_class[2][12];
    uint16_t mv_class0_bit[2][3];
    uint16_t mv_bit[2][10][3];
    uint16_t mv_class0_fr[2][2][5];
    uint16_t mv_fr[2][5];
    uint16_t mv_class0_hp[2][3];
    uint16_t mv_hp[2][3];
    uint16_t intra_y_mode[5][5][14];
    uint16_t inter_y_mode[4][14];
    uint16_t uv_mode_cfl[5][15];
    uint16_t uv_mode_nocfl[5][14];
    uint16_t angle_delta[2][8];
    uint16_t tx_8x8[3][3];
    uint16_t tx_16x16[3][4];
    uint16_t txfm_split[21][3];
    uint16_t intra_tx_set2[2][5][6];
    uint16_t inter_tx_set3[2][3];
    uint16_t txb_skip[2][13][3];
    uint16_t eob_pt_16[2][6];
    uint16_t eob_pt_64[2][8];
    uint16_t eob_extra_4[2][3][3];
    uint16_t eob_extra_8[2][5][3];
    uint16_t dc_sign[2][3][3];
    uint16_t coeff_base_eob[2][2][4][4];
    uint16_t coeff_base[2][2][26][5];
    uint16_t coeff_br[2][2][21][5];
} Av1V3Cdf;

typedef struct __attribute__((aligned(64))) {
    uint32_t valid;
    uint32_t pad[15];
    Av1V3Cdf cdf;
    uint8_t pad_tail[AV1V3_CDF_DRAM_BYTES - 64 - sizeof(Av1V3Cdf)];
} Av1V3CdfState;

static __attribute__((noinline, optimize("Os"))) void av1v3_cdf_init(Av1V3Cdf *c, uint32_t base_q_idx) {
    uint32_t qctx = base_q_idx <= 20u ? 0u : base_q_idx <= 60u ? 1u : base_q_idx <= 120u ? 2u : 3u;
    memcpy(c->part_w64, av1enc_def_part_w64, sizeof(c->part_w64));
    memcpy(c->part_w32, av1enc_def_part_w32, sizeof(c->part_w32));
    memcpy(c->part_w16, av1enc_def_part_w16, sizeof(c->part_w16));
    memcpy(c->part_w8, av1enc_v3_def_part_w8, sizeof(c->part_w8));
    memcpy(c->skip, av1enc_def_skip, sizeof(c->skip));
    memcpy(c->is_inter, av1enc_def_is_inter, sizeof(c->is_inter));
    memcpy(c->single_ref, av1enc_def_single_ref, sizeof(c->single_ref));
    memcpy(c->new_mv, av1enc_def_new_mv, sizeof(c->new_mv));
    memcpy(c->zero_mv, av1enc_def_zero_mv, sizeof(c->zero_mv));
    memcpy(c->ref_mv, av1enc_def_ref_mv, sizeof(c->ref_mv));
    memcpy(c->drl_mode, av1enc_def_drl_mode, sizeof(c->drl_mode));
    memcpy(c->mv_joint, av1enc_def_mv_joint, sizeof(c->mv_joint));
    for (int a = 0; a < 2; ++a) {
        memcpy(c->mv_sign[a], av1enc_def_mv_sign, sizeof(c->mv_sign[a]));
        memcpy(c->mv_class[a], av1enc_def_mv_class[a], sizeof(c->mv_class[a]));
        memcpy(c->mv_class0_bit[a], av1enc_def_mv_class0_bit, sizeof(c->mv_class0_bit[a]));
        memcpy(c->mv_bit[a], av1enc_def_mv_bit, sizeof(c->mv_bit[a]));
        memcpy(c->mv_class0_fr[a], av1enc_def_mv_class0_fr[a], sizeof(c->mv_class0_fr[a]));
        memcpy(c->mv_fr[a], av1enc_def_mv_fr[a], sizeof(c->mv_fr[a]));
        memcpy(c->mv_class0_hp[a], av1enc_def_mv_class0_hp, sizeof(c->mv_class0_hp[a]));
        memcpy(c->mv_hp[a], av1enc_def_mv_hp, sizeof(c->mv_hp[a]));
    }
    memcpy(c->intra_y_mode, av1enc_def_intra_y_mode, sizeof(c->intra_y_mode));
    memcpy(c->inter_y_mode, av1enc_v3_def_y_mode, sizeof(c->inter_y_mode));
    memcpy(c->uv_mode_cfl, av1enc_v3_def_uv_mode_cfl, sizeof(c->uv_mode_cfl));
    memcpy(c->uv_mode_nocfl, av1enc_v3_def_uv_mode_nocfl, sizeof(c->uv_mode_nocfl));
    memcpy(c->angle_delta, av1enc_def_angle_delta, sizeof(c->angle_delta));
    memcpy(c->tx_8x8, av1enc_v3_def_tx_8x8, sizeof(c->tx_8x8));
    memcpy(c->tx_16x16, av1enc_def_tx_16x16, sizeof(c->tx_16x16));
    memcpy(c->txfm_split, av1enc_v3_def_txfm_split, sizeof(c->txfm_split));
    memcpy(c->intra_tx_set2[0], av1enc_v3_def_intra_tx_set2[0], sizeof(c->intra_tx_set2[0]));
    memcpy(c->intra_tx_set2[1], av1enc_v3_def_intra_tx_set2[1], sizeof(c->intra_tx_set2[1]));
    memcpy(c->inter_tx_set3[0], av1enc_v3_def_inter_tx_set3[0], sizeof(c->inter_tx_set3[0]));
    memcpy(c->inter_tx_set3[1], av1enc_v3_def_inter_tx_set3[1], sizeof(c->inter_tx_set3[1]));
    memcpy(c->txb_skip[0], av1enc_v3_def_txb_skip_4x4[qctx], sizeof(c->txb_skip[0]));
    memcpy(c->txb_skip[1], av1enc_def_txb_skip[qctx], sizeof(c->txb_skip[1]));
    memcpy(c->eob_pt_16, av1enc_v3_def_eob_pt_16[qctx], sizeof(c->eob_pt_16));
    memcpy(c->eob_pt_64, av1enc_def_eob_pt_64[qctx], sizeof(c->eob_pt_64));
    memcpy(c->eob_extra_4, av1enc_v3_def_eob_extra_4x4[qctx], sizeof(c->eob_extra_4));
    memcpy(c->eob_extra_8, av1enc_def_eob_extra[qctx], sizeof(c->eob_extra_8));
    memcpy(c->dc_sign, av1enc_def_dc_sign[qctx], sizeof(c->dc_sign));
    memcpy(c->coeff_base_eob[0], av1enc_v3_def_coeff_base_eob_4x4[qctx], sizeof(c->coeff_base_eob[0]));
    memcpy(c->coeff_base_eob[1], av1enc_def_coeff_base_eob[qctx], sizeof(c->coeff_base_eob[1]));
    memcpy(c->coeff_base[0], av1enc_v3_def_coeff_base_4x4[qctx], sizeof(c->coeff_base[0]));
    memcpy(c->coeff_base[1], av1enc_def_coeff_base[qctx], sizeof(c->coeff_base[1]));
    memcpy(c->coeff_br[0], av1enc_v3_def_coeff_br_4x4[qctx], sizeof(c->coeff_br[0]));
    memcpy(c->coeff_br[1], av1enc_def_coeff_br[qctx], sizeof(c->coeff_br[1]));
}

static __attribute__((noinline, optimize("Os"))) void av1v3_cdf_reset_counts(Av1V3Cdf *c) {
    for (int i = 0; i < 4; ++i) { c->part_w64[i][10] = 0; c->part_w32[i][10] = 0; c->part_w16[i][10] = 0; c->part_w8[i][4] = 0; }
    for (int i = 0; i < 3; ++i) c->skip[i][2] = 0;
    for (int i = 0; i < 4; ++i) c->is_inter[i][2] = 0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 6; ++j) c->single_ref[i][j][2] = 0;
    for (int i = 0; i < 6; ++i) { c->new_mv[i][2] = 0; c->ref_mv[i][2] = 0; }
    for (int i = 0; i < 2; ++i) c->zero_mv[i][2] = 0;
    for (int i = 0; i < 3; ++i) c->drl_mode[i][2] = 0;
    c->mv_joint[4] = 0;
    for (int a = 0; a < 2; ++a) {
        c->mv_sign[a][2] = 0; c->mv_class[a][11] = 0; c->mv_class0_bit[a][2] = 0;
        for (int i = 0; i < 10; ++i) c->mv_bit[a][i][2] = 0;
        for (int i = 0; i < 2; ++i) c->mv_class0_fr[a][i][4] = 0;
        c->mv_fr[a][4] = 0; c->mv_class0_hp[a][2] = 0; c->mv_hp[a][2] = 0;
    }
    for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) c->intra_y_mode[i][j][13] = 0;
    for (int i = 0; i < 4; ++i) c->inter_y_mode[i][13] = 0;
    for (int i = 0; i < 5; ++i) { c->uv_mode_cfl[i][14] = 0; c->uv_mode_nocfl[i][13] = 0; }
    for (int i = 0; i < 2; ++i) c->angle_delta[i][7] = 0;
    for (int i = 0; i < 3; ++i) { c->tx_8x8[i][2] = 0; c->tx_16x16[i][3] = 0; }
    for (int i = 0; i < 21; ++i) c->txfm_split[i][2] = 0;
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < 5; ++i) c->intra_tx_set2[t][i][5] = 0;
        c->inter_tx_set3[t][2] = 0;
        for (int i = 0; i < 13; ++i) c->txb_skip[t][i][2] = 0;
        for (int p = 0; p < 2; ++p) {
            for (int k = 0; k < 4; ++k) c->coeff_base_eob[t][p][k][3] = 0;
            for (int k = 0; k < 26; ++k) c->coeff_base[t][p][k][4] = 0;
            for (int k = 0; k < 21; ++k) c->coeff_br[t][p][k][4] = 0;
        }
    }
    for (int p = 0; p < 2; ++p) {
        c->eob_pt_16[p][5] = 0; c->eob_pt_64[p][7] = 0;
        for (int k = 0; k < 3; ++k) c->eob_extra_4[p][k][2] = 0;
        for (int k = 0; k < 5; ++k) c->eob_extra_8[p][k][2] = 0;
        for (int k = 0; k < 3; ++k) c->dc_sign[p][k][2] = 0;
    }
}

/* Compact streaming EC tile context (~10.5 KiB total — fits comfortably in CB 10!). */
typedef struct {
    Av1RangeEnc enc;
    Av1V3Cdf cdf;
    int is_inter_frame, allow_hp;
    int mi_rows, mi_cols, sb_x0, sb_x1, sb_y0, sb_y1;
    int tr0, tc0, tr1, tc1;
    /* Tile-relative 4px MI arrays (max tile 512x512 = 128x128 MI4) */
    uint8_t above_lvl[3][AV1V3_MAX_TILE_MI4_W];
    uint8_t left_lvl[3][AV1V3_MAX_TILE_MI4_H];
    int8_t  above_dc[3][AV1V3_MAX_TILE_MI4_W];
    int8_t  left_dc[3][AV1V3_MAX_TILE_MI4_H];
    uint8_t above_tx[AV1V3_MAX_TILE_MI4_W];
    uint8_t left_tx[AV1V3_MAX_TILE_MI4_H];
    /* Streaming MI caches for Av1V3NbWin across the tile */
    Av1V3Mi8 row_abv[AV1V3_MAX_TILE_SB_COLS][3][8];
    Av1V3Mi8 pend_abv[3][8];
    Av1V3Mi8 prev_al[3][3];
    Av1V3NbWin nb;
} Av1V3TileCtx;

static inline void av1v3_tile_init(Av1V3TileCtx *t, uint8_t *buf, uint32_t cap,
                                   uint32_t width, uint32_t height, uint32_t base_q,
                                   int is_inter, int allow_hp,
                                   int sy0, int sy1, int sx0, int sx1,
                                   const Av1V3Cdf *init_cdf)
{
    memset(t, 0, sizeof(*t));
    av1_ec_init(&t->enc, buf, cap, 1u);
    if (init_cdf) {
        t->cdf = *init_cdf;
        av1v3_cdf_reset_counts(&t->cdf);
    } else {
        av1v3_cdf_init(&t->cdf, base_q);
    }
    t->is_inter_frame = is_inter; t->allow_hp = allow_hp;
    t->mi_rows = (int)(2u * ((height + 7u) >> 3));
    t->mi_cols = (int)(2u * ((width + 7u) >> 3));
    t->sb_y0 = sy0; t->sb_y1 = sy1; t->sb_x0 = sx0; t->sb_x1 = sx1;
    t->tr0 = sy0 * 16; t->tr1 = sy1 * 16 < t->mi_rows ? sy1 * 16 : t->mi_rows;
    t->tc0 = sx0 * 16; t->tc1 = sx1 * 16 < t->mi_cols ? sx1 * 16 : t->mi_cols;
}

static inline void av1v3_mark_tx(Av1V3TileCtx *t, int r_mi, int c_mi, int bw, int bh, uint8_t tx) {
    uint8_t d = (uint8_t)av1v3_tx_dim(tx);
    int rc = c_mi - t->tc0, rr = r_mi - t->tr0;
    for (int i = 0; i < bw && rc + i < AV1V3_MAX_TILE_MI4_W; ++i) t->above_tx[rc + i] = d;
    for (int i = 0; i < bh && rr + i < AV1V3_MAX_TILE_MI4_H; ++i) t->left_tx[rr + i] = d;
}

static inline unsigned av1v3_above_tx(const Av1V3TileCtx *t, int br_mi, int r_mi, int c_mi) {
    if (r_mi <= t->tr0) return 16u;
    if (r_mi == br_mi) {
        const Av1V3Mi8 *m = av1v3_nb_get(&t->nb, t->tr0, t->tc0, t->tr1, t->tc1, r_mi - 1, c_mi);
        if (m && m->is_inter && m->skip) return av1v3_mi_dim(av1v3_bsize_dec(m->bsize));
    }
    return t->above_tx[c_mi - t->tc0];
}
static inline unsigned av1v3_left_tx(const Av1V3TileCtx *t, int bc_mi, int r_mi, int c_mi) {
    if (c_mi <= t->tc0) return 16u;
    if (c_mi == bc_mi) {
        const Av1V3Mi8 *m = av1v3_nb_get(&t->nb, t->tr0, t->tc0, t->tr1, t->tc1, r_mi, c_mi - 1);
        if (m && m->is_inter && m->skip) return av1v3_mi_dim(av1v3_bsize_dec(m->bsize));
    }
    return t->left_tx[r_mi - t->tr0];
}

static __attribute__((noinline, AV1_EC_OPT)) void av1v3_write_mv_comp(Av1V3TileCtx *t, int a, int32_t d) {
    unsigned sign = d < 0 ? 1u : 0u;
    uint32_t mag = (uint32_t)(sign ? -d : d) - 1u;
    uint32_t whole = mag >> 3, fr = (mag >> 1) & 3u, hp = mag & 1u;
    av1_ec_symbol(&t->enc, t->cdf.mv_sign[a], sign, 2u);
    unsigned cls = 0u, off = whole;
    if (whole >= 2u) { cls = 1u; while ((2u << cls) <= whole) ++cls; off = whole - (1u << cls); }
    av1_ec_symbol(&t->enc, t->cdf.mv_class[a], cls, 11u);
    if (cls == 0u) {
        av1_ec_symbol(&t->enc, t->cdf.mv_class0_bit[a], off & 1u, 2u);
        av1_ec_symbol(&t->enc, t->cdf.mv_class0_fr[a][off & 1u], fr, 4u);
        if (t->allow_hp) av1_ec_symbol(&t->enc, t->cdf.mv_class0_hp[a], hp, 2u);
    } else {
        for (unsigned i = 0u; i < cls; ++i) av1_ec_symbol(&t->enc, t->cdf.mv_bit[a][i], (off >> i) & 1u, 2u);
        av1_ec_symbol(&t->enc, t->cdf.mv_fr[a], fr, 4u);
        if (t->allow_hp) av1_ec_symbol(&t->enc, t->cdf.mv_hp[a], hp, 2u);
    }
}

static inline void av1v3_write_golomb(Av1RangeEnc *e, uint32_t v) {
    uint32_t x = v + 1u, len = 0u;
    for (uint32_t t = x; t > 1u; t >>= 1) ++len;
    for (uint32_t i = 0u; i < len; ++i) av1_ec_literal(e, 0u, 1u);
    av1_ec_literal(e, 1u, 1u);
    if (len) av1_ec_literal(e, x & ((1u << len) - 1u), len);
}

static __attribute__((noinline, AV1_EC_OPT)) void av1v3_write_coeffs(
    Av1V3TileCtx *t, int is_inter, unsigned y_mode, int bsize,
    unsigned plane, int x4_g, int y4_g, int tx_size, const int16_t *levels)
{
    int uv = plane != 0u;
    int x4 = x4_g - (t->tc0 >> uv), y4 = y4_g - (t->tr0 >> uv);
    int w4 = (tx_size == AV1V3_TX4) ? 1 : 2;
    int max_x = (t->tc1 - t->tc0) >> uv, max_y = (t->tr1 - t->tr0) >> uv;
    int nx = w4 < (max_x - x4) ? w4 : (max_x - x4);
    int ny = w4 < (max_y - y4) ? w4 : (max_y - y4);
    unsigned top = 0u, left = 0u;
    int dc_sum = 0;
    for (int k = 0; k < nx; ++k) {
        if (t->above_lvl[plane][x4 + k] > top) top = t->above_lvl[plane][x4 + k];
        dc_sum += t->above_dc[plane][x4 + k];
    }
    for (int k = 0; k < ny; ++k) {
        if (t->left_lvl[plane][y4 + k] > left) left = t->left_lvl[plane][y4 + k];
        dc_sum += t->left_dc[plane][y4 + k];
    }
    int pbw = (int)(av1v3_mi_dim((unsigned)bsize) >> uv);
    unsigned skip_ctx;
    if (uv) {
        skip_ctx = 7u + (top != 0u) + (left != 0u);
        if (pbw > w4) skip_ctx += 3u;
    } else if (pbw == w4) {
        skip_ctx = 0u;
    } else if (!top && !left) {
        skip_ctx = 1u;
    } else if (!top || !left) {
        unsigned mx = top > left ? top : left;
        skip_ctx = 2u + (mx > 3u);
    } else {
        unsigned mx = top > left ? top : left, mn = top < left ? top : left;
        skip_ctx = (mx <= 3u) ? 4u : (mn <= 3u ? 5u : 6u);
    }

    int tx_sh = (tx_size == AV1V3_TX4) ? 2 : 3;
    int tx_n = 1 << tx_sh;
    int tx_mask = tx_n - 1;
    int nn = tx_n * tx_n;
    const uint16_t *scan = (tx_size == AV1V3_TX4) ? av1enc_v3_scan_4x4 : av1enc_scan_8x8;
    int eob = 0;
    for (int i = nn - 1; i >= 0; --i) {
        if (levels[scan[i]]) { eob = i + 1; break; }
    }
    int t_idx = (tx_size == AV1V3_TX4) ? 0 : 1;
    av1_ec_symbol(&t->enc, t->cdf.txb_skip[t_idx][skip_ctx], eob == 0 ? 1u : 0u, 2u);
    if (eob == 0) {
        for (int k = 0; k < nx; ++k) { t->above_lvl[plane][x4 + k] = 0; t->above_dc[plane][x4 + k] = 0; }
        for (int k = 0; k < ny; ++k) { t->left_lvl[plane][y4 + k] = 0; t->left_dc[plane][y4 + k] = 0; }
        return;
    }
    if (plane == 0u) {
        if (is_inter) av1_ec_symbol(&t->enc, t->cdf.inter_tx_set3[t_idx], 1u, 2u);
        else          av1_ec_symbol(&t->enc, t->cdf.intra_tx_set2[t_idx][av1v3_dir_idx(y_mode)], 1u, 5u);
    }

    unsigned eob_pt = (eob <= 2) ? (unsigned)eob : (av1enc_log2((unsigned)(eob - 1)) + 2u);
    if (tx_size == AV1V3_TX4) av1_ec_symbol(&t->enc, t->cdf.eob_pt_16[uv], eob_pt - 1u, 5u);
    else                      av1_ec_symbol(&t->enc, t->cdf.eob_pt_64[uv], eob_pt - 1u, 7u);
    if (eob_pt > 2u) {
        unsigned nb = eob_pt - 3u;
        unsigned off = (unsigned)eob - ((1u << (eob_pt - 2u)) + 1u);
        uint16_t *ecdf = (tx_size == AV1V3_TX4) ? t->cdf.eob_extra_4[uv][nb] : t->cdf.eob_extra_8[uv][nb];
        av1_ec_symbol(&t->enc, ecdf, (off >> nb) & 1u, 2u);
        if (nb) av1_ec_literal(&t->enc, off & ((1u << nb) - 1u), nb);
    }

    uint16_t qabs[64];
    __builtin_memset(qabs, 0, (size_t)nn * sizeof(uint16_t));
    for (int i = eob - 1; i >= 0; --i) {
        int pos = (int)scan[i];
        int32_t v = levels[pos];
        uint32_t a = (uint32_t)(v < 0 ? -v : v);
        uint32_t base = a < 3u ? a : 3u;
        if (i == eob - 1) {
            unsigned ectx = (i == 0) ? 0u : (i <= (nn >> 3)) ? 1u : (i <= (nn >> 2)) ? 2u : 3u;
            av1_ec_symbol(&t->enc, t->cdf.coeff_base_eob[t_idx][uv][ectx], base - 1u, 3u);
        } else {
            int r = pos >> tx_sh, c = pos & tx_mask;
            unsigned bctx;
            if (pos == 0) bctx = 0u;
            else {
                unsigned mag = 0u;
                for (int k = 0; k < 5; ++k) {
                    int nr = r + av1enc_sig_ref_diff[k][0], nc = c + av1enc_sig_ref_diff[k][1];
                    if (nr < tx_n && nc < tx_n) {
                        uint32_t qv = qabs[(nr << tx_sh) + nc];
                        mag += qv < 3u ? qv : 3u;
                    }
                }
                unsigned lvl = (mag + 1u) >> 1; if (lvl > 4u) lvl = 4u;
                int rr = r < 4 ? r : 4, cc = c < 4 ? c : 4;
                bctx = lvl + (tx_size == AV1V3_TX4 ? av1enc_v3_coeff_base_ctx_4x4[rr][cc]
                                                   : av1enc_coeff_base_ctx_8x8[rr][cc]);
            }
            av1_ec_symbol(&t->enc, t->cdf.coeff_base[t_idx][uv][bctx], base, 4u);
        }
        if (a > 2u) {
            int r = pos >> tx_sh, c = pos & tx_mask;
            unsigned mag = 0u;
            for (int k = 0; k < 3; ++k) {
                int nr = r + av1enc_mag_ref_off[k][0], nc = c + av1enc_mag_ref_off[k][1];
                if (nr < tx_n && nc < tx_n) {
                    uint32_t qv = qabs[(nr << tx_sh) + nc];
                    mag += qv < 15u ? qv : 15u;
                }
            }
            unsigned brctx = (mag + 1u) >> 1; if (brctx > 6u) brctx = 6u;
            if (pos != 0) brctx += (r < 2 && c < 2) ? 7u : 14u;
            uint32_t rem = a - 3u;
            for (int k = 0; k < 4; ++k) {
                unsigned s = rem < 3u ? rem : 3u;
                av1_ec_symbol(&t->enc, t->cdf.coeff_br[t_idx][uv][brctx], s, 4u);
                if (s < 3u) break;
                rem -= 3u;
            }
        }
        qabs[pos] = (uint16_t)a;
    }

    unsigned total = 0u; int dc = 0;
    for (int i = 0; i < eob; ++i) {
        int pos = (int)scan[i];
        int32_t v = levels[pos];
        if (!v) continue;
        unsigned sign = v < 0 ? 1u : 0u;
        uint32_t a = (uint32_t)(sign ? -v : v);
        if (i == 0) {
            unsigned sctx = dc_sum < 0 ? 1u : dc_sum > 0 ? 2u : 0u;
            av1_ec_symbol(&t->enc, t->cdf.dc_sign[uv][sctx], sign, 2u);
        } else {
            av1_ec_literal(&t->enc, sign, 1u);
        }
        if (a > 14u) av1v3_write_golomb(&t->enc, a - 15u);
        total += a;
        if (pos == 0) dc = sign ? -1 : 1;
    }
    if (total > 63u) total = 63u;
    for (int k = 0; k < nx; ++k) { t->above_lvl[plane][x4 + k] = (uint8_t)total; t->above_dc[plane][x4 + k] = (int8_t)dc; }
    for (int k = 0; k < ny; ++k) { t->left_lvl[plane][y4 + k] = (uint8_t)total; t->left_dc[plane][y4 + k] = (int8_t)dc; }
}

static __attribute__((noinline, AV1_EC_OPT)) void av1v3_tile_write_block(
    Av1V3TileCtx *t, const Av1V3SbRecord *rec, int sby, int sbx, int r_mi, int c_mi, int bsize)
{
    int bw = (int)av1v3_mi_dim((unsigned)bsize);
    int r8 = (r_mi >> 1) - sby * 8, c8 = (c_mi >> 1) - sbx * 8;
    const Av1V3Mi8 *m = &rec->mi[r8][c8];
    const Av1V3Mi8 *ab = av1v3_nb_get(&t->nb, t->tr0, t->tc0, t->tr1, t->tc1, r_mi - 1, c_mi);
    const Av1V3Mi8 *lf = av1v3_nb_get(&t->nb, t->tr0, t->tc0, t->tr1, t->tc1, r_mi, c_mi - 1);

    unsigned sk_ctx = (ab && ab->skip) + (lf && lf->skip);
    av1_ec_symbol(&t->enc, t->cdf.skip[sk_ctx], m->skip, 2u);

    if (t->is_inter_frame) {
        unsigned u_intra = (ab && !ab->is_inter);
        unsigned l_intra = (lf && !lf->is_inter);
        unsigned ictx = (ab && lf) ? (u_intra && l_intra ? 3u : (u_intra || l_intra))
                                   : ((u_intra || l_intra) ? 2u : 0u);
        av1_ec_symbol(&t->enc, t->cdf.is_inter[ictx], m->is_inter, 2u);
    }

    if (m->is_inter) {
        unsigned c_last = (ab && ab->is_inter ? 1u : 0u) + (lf && lf->is_inter ? 1u : 0u);
        unsigned rctx = (c_last > 0u) ? 2u : 1u;
        av1_ec_symbol(&t->enc, t->cdf.single_ref[rctx][0], 0u, 2u);
        av1_ec_symbol(&t->enc, t->cdf.single_ref[rctx][2], 0u, 2u);
        av1_ec_symbol(&t->enc, t->cdf.single_ref[rctx][3], 0u, 2u);

        Av1V3MvStack st;
        av1v3_find_mv_stack(&t->nb, t->mi_rows, t->mi_cols, t->tr0, t->tc0, t->tr1, t->tc1,
                            r_mi, c_mi, bsize, t->allow_hp, &st);
        if (m->mode == AV1ENC_INTER_NEW) {
            av1_ec_symbol(&t->enc, t->cdf.new_mv[st.new_ctx], 0u, 2u);
            if (st.n > 1u) {
                unsigned dctx = st.weight[0] < 640u ? 2u : (st.weight[1] < 640u ? 1u : 0u);
                av1_ec_symbol(&t->enc, t->cdf.drl_mode[dctx], 0u, 2u);
            }
            int32_t dy = (int32_t)m->mv_y - (int32_t)st.mv[0].y;
            int32_t dx = (int32_t)m->mv_x - (int32_t)st.mv[0].x;
            unsigned j = ((dy != 0) ? 2u : 0u) + ((dx != 0) ? 1u : 0u);
            av1_ec_symbol(&t->enc, t->cdf.mv_joint, j, 4u);
            if (dy != 0) av1v3_write_mv_comp(t, 0, dy);
            if (dx != 0) av1v3_write_mv_comp(t, 1, dx);
        } else {
            av1_ec_symbol(&t->enc, t->cdf.new_mv[st.new_ctx], 1u, 2u);
            if (m->mode == AV1ENC_INTER_GLOBAL) {
                av1_ec_symbol(&t->enc, t->cdf.zero_mv[st.zero_ctx], 0u, 2u);
            } else {
                av1_ec_symbol(&t->enc, t->cdf.zero_mv[st.zero_ctx], 1u, 2u);
                av1_ec_symbol(&t->enc, t->cdf.ref_mv[st.ref_ctx], m->mode == AV1ENC_INTER_NEAR ? 1u : 0u, 2u);
                if (m->mode == AV1ENC_INTER_NEAR && st.n > 2u) {
                    unsigned dc = st.weight[1] < 640u ? 2u : (st.weight[2] < 640u ? 1u : 0u);
                    av1_ec_symbol(&t->enc, t->cdf.drl_mode[dc], 0u, 2u);
                }
            }
        }
    } else {
        if (!t->is_inter_frame) {
            unsigned um = (ab && !ab->is_inter) ? ab->mode : 0u;
            unsigned lm = (lf && !lf->is_inter) ? lf->mode : 0u;
            av1_ec_symbol(&t->enc, t->cdf.intra_y_mode[av1enc_intra_mode_ctx[um]][av1enc_intra_mode_ctx[lm]], m->mode, 13u);
        } else {
            av1_ec_symbol(&t->enc, t->cdf.inter_y_mode[av1v3_size_group((unsigned)bsize)], m->mode, 13u);
        }
        if (m->mode == 1u || m->mode == 2u)
            av1_ec_symbol(&t->enc, t->cdf.angle_delta[m->mode - 1u], 3u, 7u);
        av1_ec_symbol(&t->enc, t->cdf.uv_mode_cfl[av1v3_dir_idx(m->mode)], 0u, 14u);
    }

    if (m->is_inter) {
        if (m->skip) {
            av1v3_mark_tx(t, r_mi, c_mi, bw, bw, m->tx_size);
        } else if (bsize == AV1V3_B16) {
            unsigned ctx = 12u + (av1v3_above_tx(t, r_mi, r_mi, c_mi) < 4u)
                               + (av1v3_left_tx(t, c_mi, r_mi, c_mi) < 4u);
            av1_ec_symbol(&t->enc, t->cdf.txfm_split[ctx], 1u, 2u);
            for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
                int rr = r_mi + dy * 2, cc = c_mi + dx * 2;
                unsigned sctx = 15u + (av1v3_above_tx(t, r_mi, rr, cc) < 2u)
                                    + (av1v3_left_tx(t, c_mi, rr, cc) < 2u);
                av1_ec_symbol(&t->enc, t->cdf.txfm_split[sctx], 0u, 2u);
                av1v3_mark_tx(t, rr, cc, 2, 2, AV1V3_TX8);
            }
        } else {
            unsigned ctx = 18u + (av1v3_above_tx(t, r_mi, r_mi, c_mi) < 2u)
                               + (av1v3_left_tx(t, c_mi, r_mi, c_mi) < 2u);
            av1_ec_symbol(&t->enc, t->cdf.txfm_split[ctx], 0u, 2u);
            av1v3_mark_tx(t, r_mi, c_mi, 2, 2, AV1V3_TX8);
        }
    } else {
        unsigned adim = !ab ? 0u : ab->is_inter ? av1v3_mi_dim(av1v3_bsize_dec(ab->bsize)) : av1v3_above_tx(t, r_mi, r_mi, c_mi);
        unsigned ldim = !lf ? 0u : lf->is_inter ? av1v3_mi_dim(av1v3_bsize_dec(lf->bsize)) : av1v3_left_tx(t, c_mi, r_mi, c_mi);
        unsigned tctx = (adim >= (unsigned)bw) + (ldim >= (unsigned)bw);
        if (bsize == AV1V3_B16) av1_ec_symbol(&t->enc, t->cdf.tx_16x16[tctx], 1u, 3u);
        else                    av1_ec_symbol(&t->enc, t->cdf.tx_8x8[tctx], 0u, 2u);
        av1v3_mark_tx(t, r_mi, c_mi, bw, bw, AV1V3_TX8);
    }

    int d8 = bw >> 1;
    for (int dr = 0; dr < d8; ++dr)
        for (int dc = 0; dc < d8; ++dc)
            t->nb.cur[r8 + dr][c8 + dc] = *m;

    if (m->skip) {
        for (int p = 0; p < 3; ++p) {
            int uv = p != 0;
            int x0 = (c_mi - t->tc0) >> uv, y0 = (r_mi - t->tr0) >> uv, w0 = bw >> uv;
            int mx = (t->tc1 - t->tc0) >> uv, my = (t->tr1 - t->tr0) >> uv;
            for (int i = x0; i < x0 + w0 && i < mx; ++i) { t->above_lvl[p][i] = 0; t->above_dc[p][i] = 0; }
            for (int i = y0; i < y0 + w0 && i < my; ++i) { t->left_lvl[p][i] = 0; t->left_dc[p][i] = 0; }
        }
        return;
    }

    if (bsize == AV1V3_B16) {
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx)
                av1v3_write_coeffs(t, m->is_inter, m->mode, bsize, 0u, c_mi + dx * 2, r_mi + dy * 2, AV1V3_TX8,
                                   rec->levels_y[r8 + dy][c8 + dx]);
        av1v3_write_coeffs(t, m->is_inter, m->mode, bsize, 1u, c_mi >> 1, r_mi >> 1, AV1V3_TX8, rec->levels_u[r8 >> 1][c8 >> 1]);
        av1v3_write_coeffs(t, m->is_inter, m->mode, bsize, 2u, c_mi >> 1, r_mi >> 1, AV1V3_TX8, rec->levels_v[r8 >> 1][c8 >> 1]);
    } else {
        av1v3_write_coeffs(t, m->is_inter, m->mode, bsize, 0u, c_mi, r_mi, AV1V3_TX8, rec->levels_y[r8][c8]);
        int sub = ((r8 & 1) * 2) + (c8 & 1);
        av1v3_write_coeffs(t, m->is_inter, m->mode, bsize, 1u, c_mi >> 1, r_mi >> 1, AV1V3_TX4, rec->levels_u[r8 >> 1][c8 >> 1] + sub * 16);
        av1v3_write_coeffs(t, m->is_inter, m->mode, bsize, 2u, c_mi >> 1, r_mi >> 1, AV1V3_TX4, rec->levels_v[r8 >> 1][c8 >> 1] + sub * 16);
    }
}

static __attribute__((noinline, AV1_EC_OPT)) void av1v3_write_part(
    Av1V3TileCtx *t, int r_mi, int c_mi, int bsize, unsigned part_sym)
{
    unsigned n = av1v3_mi_log2((unsigned)bsize);
    int half = (int)av1v3_mi_dim((unsigned)bsize) >> 1;
    int rows = (r_mi + half < t->tr1), cols = (c_mi + half < t->tc1);
    if (!rows && !cols) return;
    const Av1V3Mi8 *ab = av1v3_nb_get(&t->nb, t->tr0, t->tc0, t->tr1, t->tc1, r_mi - 1, c_mi);
    const Av1V3Mi8 *lf = av1v3_nb_get(&t->nb, t->tr0, t->tc0, t->tr1, t->tc1, r_mi, c_mi - 1);
    unsigned top = ab && (av1v3_mi_log2(av1v3_bsize_dec(ab->bsize)) < n);
    unsigned left = lf && (av1v3_mi_log2(av1v3_bsize_dec(lf->bsize)) < n);
    unsigned ctx = 2u * left + top;
    uint16_t *cdf = (n == 1u) ? t->cdf.part_w8[ctx] : (n == 2u) ? t->cdf.part_w16[ctx]
                  : (n == 3u) ? t->cdf.part_w32[ctx] : t->cdf.part_w64[ctx];
    if (rows && cols) {
        av1_ec_symbol(&t->enc, cdf, part_sym, n == 1u ? 4u : 10u);
    } else {
        unsigned mask = cols ? ((1u<<2)|(1u<<3)|(1u<<4)|(1u<<6)|(1u<<7)|(1u<<9))
                             : ((1u<<1)|(1u<<3)|(1u<<4)|(1u<<5)|(1u<<6)|(1u<<8));
        unsigned prob = 0u;
        for (unsigned i = 1u; i < 10u; ++i)
            if ((mask >> i) & 1u) prob += cdf[i] - cdf[i - 1u];
        uint16_t edge[3] = { (uint16_t)(32768u - prob), 32768u, 0u };
        av1_ec_symbol_fixed(&t->enc, edge, 1u, 2u);
    }
}

static __attribute__((noinline, AV1_EC_OPT)) void av1v3_tile_write_part(
    Av1V3TileCtx *t, const Av1V3SbRecord *rec, int sby, int sbx, int r_mi, int c_mi, int bsize)
{
    if (r_mi >= t->tr1 || c_mi >= t->tc1) return;
    int r8 = (r_mi >> 1) - sby * 8, c8 = (c_mi >> 1) - sbx * 8;
    int actual = (int)av1v3_bsize_dec(rec->mi[r8][c8].bsize);
    if (actual == bsize) {
        av1v3_write_part(t, r_mi, c_mi, bsize, 0u);
        av1v3_tile_write_block(t, rec, sby, sbx, r_mi, c_mi, bsize);
    } else {
        av1v3_write_part(t, r_mi, c_mi, bsize, 3u);
        int sub = (bsize == AV1V3_B64) ? AV1V3_B32 : (bsize == AV1V3_B32) ? AV1V3_B16 : AV1V3_B8;
        int half = (int)av1v3_mi_dim((unsigned)bsize) >> 1;
        av1v3_tile_write_part(t, rec, sby, sbx, r_mi, c_mi, sub);
        av1v3_tile_write_part(t, rec, sby, sbx, r_mi, c_mi + half, sub);
        av1v3_tile_write_part(t, rec, sby, sbx, r_mi + half, c_mi, sub);
        av1v3_tile_write_part(t, rec, sby, sbx, r_mi + half, c_mi + half, sub);
    }
}

static __attribute__((noinline, AV1_EC_OPT)) void av1v3_tile_write_sb(
    Av1V3TileCtx *t, const Av1V3SbRecord *rec, int sby, int sbx)
{
    int lx = sbx - t->sb_x0;
    if (sbx == t->sb_x0) {
        memset(t->left_lvl, 0, sizeof(t->left_lvl));
        memset(t->left_dc, 0, sizeof(t->left_dc));
        memset(t->left_tx, 0, sizeof(t->left_tx));
        t->nb.has_lft = 0; t->nb.has_al = 0;
    } else {
        t->nb.has_lft = 1;
        t->nb.has_al = (sby > t->sb_y0);
        if (t->nb.has_al) memcpy(t->nb.al, t->prev_al, sizeof(t->nb.al));
    }
    t->nb.sby = sby; t->nb.sbx = sbx;
    t->nb.has_abv = (sby > t->sb_y0);
    t->nb.has_ar = (sby > t->sb_y0 && sbx + 1 < t->sb_x1);
    if (t->nb.has_abv) memcpy(t->nb.abv, t->row_abv[lx], sizeof(t->nb.abv));
    if (t->nb.has_ar) t->nb.ar = t->row_abv[lx + 1][2][0];
    memset(t->nb.cur, 0, sizeof(t->nb.cur));

    /* Save bottom-right 3x3 of row_abv[lx] before it gets overwritten (for next SB's al!) */
    if (t->nb.has_abv) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) t->prev_al[r][c] = t->row_abv[lx][r][5 + c];
    }

    av1v3_tile_write_part(t, rec, sby, sbx, sby * 16, sbx * 16, AV1V3_B64);

    /* Shift left + row_abv caches */
    if (sbx > t->sb_x0) {
        memcpy(t->row_abv[lx - 1], t->pend_abv, sizeof(t->pend_abv));
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 8; ++c) t->pend_abv[r][c] = t->nb.cur[5 + r][c];
    if (sbx + 1 == t->sb_x1) {
        memcpy(t->row_abv[lx], t->pend_abv, sizeof(t->pend_abv));
    }
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 3; ++c) t->nb.lft[r][c] = t->nb.cur[r][5 + c];
}

#endif /* AV1ENC_NO_EC */

#endif /* AV1ENC_V3_TILE_H */
