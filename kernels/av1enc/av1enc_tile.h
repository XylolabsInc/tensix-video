#ifndef AV1ENC_TILE_H
#define AV1ENC_TILE_H
#include <stdint.h>
#include "av1enc_tables.h"
#include "av1enc_ec.h"
#include "av1enc_math.h"

/* AV1 Stage A2 superblock record (20,480 B = 20 * 1024 B, 64B aligned),
 * exact AV1 ref_mv_stack (BLOCK_16X16, single-ref REF_LAST), and tile symbol coder. */

enum {
    AV1ENC_MAX_MI_COLS = 480, /* up to 1920 px (1080p) */
    AV1ENC_MAX_B16_COLS = 120, /* up to 1920 px / 16 */
    AV1ENC_PART_NONE = 0,
    AV1ENC_PART_HORZ = 1,
    AV1ENC_PART_VERT = 2,
    AV1ENC_PART_SPLIT = 3,
    AV1ENC_PART_HORZ_A = 4,
    AV1ENC_PART_HORZ_B = 5,
    AV1ENC_PART_VERT_A = 6,
    AV1ENC_PART_VERT_B = 7,
    AV1ENC_PART_HORZ_4 = 8,
    AV1ENC_PART_VERT_4 = 9,
    AV1ENC_NEIGHBOR_WEIGHT = 640,
};

typedef struct {
    int16_t mv_y;      /* in 1/8-pel units (0 if intra) */
    int16_t mv_x;      /* in 1/8-pel units (0 if intra) */
    uint8_t is_inter;  /* 0=INTRA, 1=INTER (REF_LAST) */
    uint8_t mode;      /* INTRA: 0=DC,1=V,2=H; INTER: 0=GLOBAL,1=NEAREST,2=NEW,3=NEAR */
    uint8_t uv_mode;   /* 0=DC */
    uint8_t skip;      /* 0=coded, 1=skip */
    uint8_t pad[4];
} Av1B16Info; /* 12 bytes */

typedef struct __attribute__((aligned(64))) {
    uint32_t ready;
    uint32_t sby;
    uint32_t sbx;
    uint32_t reserved[13];         /* 64 B header */
    uint8_t bottom_y[64];          /* 64 B (offset 64) */
    uint8_t bottom_u[32];          /* 32 B */
    uint8_t bottom_v[32];          /* 32 B */
    Av1B16Info b16[4][4];          /* 192 B (offset 192; 128+192=320 B = 5*64 B) */
    int16_t levels_y[8][8][64];    /* 8192 B: [r8][c8][pos] */
    int16_t levels_u[4][4][64];    /* 2048 B: [r8][c8][pos] */
    int16_t levels_v[4][4][64];    /* 2048 B: [r8][c8][pos] */
    uint8_t recon_y[64 * 64];      /* 4096 B */
    uint8_t recon_u[32 * 32];      /* 1024 B */
    uint8_t recon_v[32 * 32];      /* 1024 B */
    uint8_t right_y[64];           /* 64 B (64B aligned for multi-core wavefront left reads) */
    uint8_t right_u[32];           /* 32 B */
    uint8_t right_v[32];           /* 32 B */
    uint8_t pad[1536];             /* Pad to exactly 20,480 B (20 * 1024 B) */
} Av1SbRecord;

typedef struct {
    int16_t y, x;
} Av1Mv;

typedef struct {
    Av1Mv mv[8];
    uint32_t weight[8];
    uint32_t n;
    uint32_t nnew;
    uint32_t found;
    uint32_t new_ctx;
    uint32_t zero_ctx;
    uint32_t ref_ctx;
} Av1MvStack;

/* Neighbor neighborhood for one 64x64 SB (shared identically by worker NCRISC and entropy BRISC). */
typedef struct {
    Av1B16Info above[2][4];     /* rows sby*4-2 (idx 0) and sby*4-1 (idx 1) for this SB's 4 cols */
    Av1B16Info above_left;      /* (sby*4-1, sbx*4-1) */
    Av1B16Info above_right;     /* (sby*4-1, sbx*4+4) */
    Av1B16Info left[4][2];      /* cols sbx*4-2 (idx 0) and sbx*4-1 (idx 1) for this SB's 4 rows */
    Av1B16Info cur[4][4];       /* already-coded blocks inside current SB */
    uint32_t sby, sbx;
    uint32_t b16_rows, b16_cols;
    uint32_t b16_r0, b16_r1;
    uint32_t b16_c0, b16_c1;
} Av1SbNbrs;

static inline const Av1B16Info *av1enc_get_b16_nbr(const Av1SbNbrs *nb, int32_t r, int32_t c) {
    if (r < (int32_t)nb->b16_r0 || c < (int32_t)nb->b16_c0 || r >= (int32_t)nb->b16_r1 || c >= (int32_t)nb->b16_c1) return 0;
    int32_t lr = r - (int32_t)(nb->sby * 4u);
    int32_t lc = c - (int32_t)(nb->sbx * 4u);
    if (lr >= 0 && lr < 4 && lc >= 0 && lc < 4) return &nb->cur[lr][lc];
    if (lr == -1 && lc == -1) return &nb->above_left;
    if (lr == -1 && lc == 4) return &nb->above_right;
    if (lr >= -2 && lr <= -1 && lc >= 0 && lc < 4) return &nb->above[lr + 2][lc];
    if (lr >= 0 && lr < 4 && lc >= -2 && lc <= -1) return &nb->left[lr][lc + 2];
    return 0;
}

static inline void av1enc_stack_add(Av1MvStack *st, Av1Mv mv, uint32_t weight) {
    for (uint32_t i = 0; i < st->n; ++i) {
        if (st->mv[i].y == mv.y && st->mv[i].x == mv.x) {
            st->weight[i] += weight;
            return;
        }
    }
    if (st->n < 8u) {
        st->mv[st->n] = mv;
        st->weight[st->n] = weight;
        ++st->n;
    }
}

static inline void av1enc_spatial_cand(Av1MvStack *st, const Av1B16Info *m, uint32_t weight) {
    if (!m || !m->is_inter) return;
    /* All MVs in A2 are integer-pel (multiples of 8), so lower_precision(high_precision=0) is a no-op. */
    Av1Mv mv = { m->mv_y, m->mv_x };
    av1enc_stack_add(st, mv, weight);
    st->nnew += (m->mode == AV1ENC_INTER_NEW);
    st->found = 1u;
}

static inline void av1enc_sort_span(Av1MvStack *st, uint32_t first, uint32_t end) {
    for (uint32_t i = first + 1u; i < end; ++i) {
        Av1Mv sm = st->mv[i];
        uint32_t sw = st->weight[i];
        uint32_t j = i;
        while (j > first && st->weight[j - 1u] < sw) {
            st->mv[j] = st->mv[j - 1u];
            st->weight[j] = st->weight[j - 1u];
            --j;
        }
        st->mv[j] = sm;
        st->weight[j] = sw;
    }
}

/* Exact AV1 Section 7.10.2 find_mv_stack for BLOCK_16X16 (bw=4, bh=4), single-ref REF_LAST,
 * enable_order_hint=0 (ref_mvs=0), global_mv=(0,0). */
static inline void av1enc_find_mv_stack(const Av1SbNbrs *nb, uint32_t br, uint32_t bc, Av1MvStack *st) {
    st->n = 0u; st->nnew = 0u; st->found = 0u;
    st->new_ctx = 0u; st->zero_ctx = 0u; st->ref_ctx = 0u;
    int32_t gr = (int32_t)(nb->sby * 4u + br);
    int32_t gc = (int32_t)(nb->sbx * 4u + bc);

    /* Direct above (offset=-1, step=4, weight=8) */
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr - 1, gc), 8u);
    uint32_t up = st->found;
    st->found = 0u;

    /* Direct left (offset=-1, step=4, weight=8) */
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr, gc - 1), 8u);
    uint32_t left = st->found;
    st->found = 0u;

    /* Top-right (row-1, col+4 -> gr-1, gc+1, weight=4) */
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr - 1, gc + 1), 4u);
    up |= st->found;

    uint32_t close = up + left;
    uint32_t nearest = st->n;
    uint32_t fresh = st->nnew;
    for (uint32_t i = 0; i < nearest; ++i) st->weight[i] += AV1ENC_NEIGHBOR_WEIGHT;

    /* Outer scan: top-left (gr-1, gc-1, weight=4), above offset=-3 (same gr-1, gc, weight=8),
     * above offset=-5 (gr-2, gc, weight=8), left offset=-3 (gr, gc-1, weight=8),
     * left offset=-5 (gr, gc-2, weight=8). */
    st->found = 0u;
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr - 1, gc - 1), 4u);
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr - 1, gc), 8u);
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr - 2, gc), 8u);
    up |= st->found;

    st->found = 0u;
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr, gc - 1), 8u);
    av1enc_spatial_cand(st, av1enc_get_b16_nbr(nb, gr, gc - 2), 8u);
    left |= st->found;

    uint32_t total = up + left;
    av1enc_sort_span(st, 0u, nearest);
    av1enc_sort_span(st, nearest, st->n);

    /* extend_stack: in A2 all inter neighbors use REF_LAST, so any neighbor MV is already in st;
     * fill st->mv[st->n..1] with global_mv (0,0). Note st->n itself is NOT incremented! */
    for (uint32_t i = st->n; i < 2u; ++i) {
        st->mv[i].y = 0;
        st->mv[i].x = 0;
        st->weight[i] = 0u;
    }

    st->new_ctx = close ? (2u * close + 1u - (fresh != 0u)) : (total ? 1u : 0u);
    st->ref_ctx = (close == 2u) ? 5u : (2u * close + total);

    int32_t row_mi = gr * 4, col_mi = gc * 4;
    int32_t mi_rows = (int32_t)(nb->b16_rows * 4u);
    int32_t mi_cols = (int32_t)(nb->b16_cols * 4u);
    int32_t min_y = -32 * (row_mi + 4) - 128, max_y = 32 * (mi_rows - row_mi) + 128;
    int32_t min_x = -32 * (col_mi + 4) - 128, max_x = 32 * (mi_cols - col_mi) + 128;
    for (uint32_t i = 0; i < st->n; ++i) {
        st->mv[i].y = (int16_t)av1enc_clamp_i32(st->mv[i].y, min_y, max_y);
        st->mv[i].x = (int16_t)av1enc_clamp_i32(st->mv[i].x, min_x, max_x);
    }
}

#ifndef AV1ENC_NO_TILE_CODER

typedef struct {
    uint16_t part_w64[4][11];
    uint16_t part_w32[4][11];
    uint16_t part_w16[4][11];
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
    uint16_t inter_y_mode[14];
    uint16_t uv_mode[3][15];
    uint16_t angle_delta[2][8];
    uint16_t tx_16x16[3][4];
    uint16_t txfm_split[6][3];
    uint16_t intra_tx_type_set2[3][6];
    uint16_t inter_tx_type_set3[3];
    uint16_t txb_skip[13][3];
    uint16_t eob_pt_64[2][8];
    uint16_t eob_extra[2][5][3];
    uint16_t dc_sign[2][3][3];
    uint16_t coeff_base_eob[2][4][4];
    uint16_t coeff_base[2][26][5];
    uint16_t coeff_br[2][21][5];
} Av1ActiveCdf;

typedef struct {
    Av1ActiveCdf cdf;
    uint32_t mi_cols;
    uint32_t mi_rows;
    uint32_t b16_cols;
    uint32_t b16_rows;
    uint32_t mi_r0, mi_r1, mi_c0, mi_c1;
    uint32_t b16_r0, b16_r1, b16_c0, b16_c1;
    uint32_t sb_y0, sb_x0;
    uint32_t is_inter_frame;
    uint32_t allow_hp_mv;
    /* Two above rows of 16x16 blocks (idx 0 = sby*4-2, idx 1 = sby*4-1) + left 2 cols per SB row */
    Av1B16Info above_b16[2][AV1ENC_MAX_B16_COLS];
    Av1B16Info prev_above_left; /* (sby*4-1, sbx*4-1) across SB boundaries */
    Av1B16Info left_b16[4][2];
    /* Coefficient contexts at 4x4 granularity: luma [mi_cols], chroma [mi_cols/2] */
    uint8_t above_level[3][AV1ENC_MAX_MI_COLS];
    uint8_t left_level[3][16];
    int8_t above_dc[3][AV1ENC_MAX_MI_COLS];
    int8_t left_dc[3][16];
} Av1TileCtx;

static __attribute__((noinline, optimize("Os"), unused)) void av1enc_copy_u16(uint16_t *dst, const uint16_t *src, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) dst[i] = src[i];
}

static inline void av1enc_zero_b16(Av1B16Info *b) {
    b->mv_y = 0; b->mv_x = 0; b->is_inter = 0; b->mode = 0; b->uv_mode = 0; b->skip = 0;
}

static __attribute__((noinline, optimize("Os"), unused)) void av1enc_tile_init(
    Av1TileCtx *t, uint32_t width, uint32_t height,
    uint32_t base_q_idx, uint32_t is_inter_frame, uint32_t allow_hp_mv) {
    t->mi_cols = 2u * ((width + 7u) >> 3);
    t->mi_rows = 2u * ((height + 7u) >> 3);
    t->b16_cols = t->mi_cols >> 2;
    t->b16_rows = t->mi_rows >> 2;
    t->mi_r0 = 0u; t->mi_r1 = t->mi_rows;
    t->mi_c0 = 0u; t->mi_c1 = t->mi_cols;
    t->b16_r0 = 0u; t->b16_r1 = t->b16_rows;
    t->b16_c0 = 0u; t->b16_c1 = t->b16_cols;
    t->sb_y0 = 0u; t->sb_x0 = 0u;
    t->is_inter_frame = is_inter_frame;
    t->allow_hp_mv = allow_hp_mv;
    unsigned q = (base_q_idx > 20u) + (base_q_idx > 60u) + (base_q_idx > 120u);

    av1enc_copy_u16(&t->cdf.part_w64[0][0], &av1enc_def_part_w64[0][0], 4u * 11u);
    av1enc_copy_u16(&t->cdf.part_w32[0][0], &av1enc_def_part_w32[0][0], 4u * 11u);
    av1enc_copy_u16(&t->cdf.part_w16[0][0], &av1enc_def_part_w16[0][0], 4u * 11u);
    av1enc_copy_u16(&t->cdf.skip[0][0], &av1enc_def_skip[0][0], 3u * 3u);
    av1enc_copy_u16(&t->cdf.is_inter[0][0], &av1enc_def_is_inter[0][0], 4u * 3u);
    av1enc_copy_u16(&t->cdf.single_ref[0][0][0], &av1enc_def_single_ref[0][0][0], 3u * 6u * 3u);
    av1enc_copy_u16(&t->cdf.new_mv[0][0], &av1enc_def_new_mv[0][0], 6u * 3u);
    av1enc_copy_u16(&t->cdf.zero_mv[0][0], &av1enc_def_zero_mv[0][0], 2u * 3u);
    av1enc_copy_u16(&t->cdf.ref_mv[0][0], &av1enc_def_ref_mv[0][0], 6u * 3u);
    av1enc_copy_u16(&t->cdf.drl_mode[0][0], &av1enc_def_drl_mode[0][0], 3u * 3u);
    av1enc_copy_u16(t->cdf.mv_joint, av1enc_def_mv_joint, 5u);
    for (unsigned a = 0; a < 2u; ++a) {
        av1enc_copy_u16(t->cdf.mv_sign[a], av1enc_def_mv_sign, 3u);
        av1enc_copy_u16(t->cdf.mv_class[a], av1enc_def_mv_class[a], 12u);
        av1enc_copy_u16(t->cdf.mv_class0_bit[a], av1enc_def_mv_class0_bit, 3u);
        av1enc_copy_u16(&t->cdf.mv_bit[a][0][0], &av1enc_def_mv_bit[0][0], 10u * 3u);
        av1enc_copy_u16(&t->cdf.mv_class0_fr[a][0][0], &av1enc_def_mv_class0_fr[a][0][0], 2u * 5u);
        av1enc_copy_u16(t->cdf.mv_fr[a], av1enc_def_mv_fr[a], 5u);
        av1enc_copy_u16(t->cdf.mv_class0_hp[a], av1enc_def_mv_class0_hp, 3u);
        av1enc_copy_u16(t->cdf.mv_hp[a], av1enc_def_mv_hp, 3u);
    }
    av1enc_copy_u16(&t->cdf.intra_y_mode[0][0][0], &av1enc_def_intra_y_mode[0][0][0], 5u * 5u * 14u);
    av1enc_copy_u16(t->cdf.inter_y_mode, av1enc_def_inter_y_mode, 14u);
    av1enc_copy_u16(&t->cdf.uv_mode[0][0], &av1enc_def_uv_mode[0][0], 3u * 15u);
    av1enc_copy_u16(&t->cdf.angle_delta[0][0], &av1enc_def_angle_delta[0][0], 2u * 8u);
    av1enc_copy_u16(&t->cdf.tx_16x16[0][0], &av1enc_def_tx_16x16[0][0], 3u * 4u);
    av1enc_copy_u16(&t->cdf.txfm_split[0][0], &av1enc_def_txfm_split[0][0], 6u * 3u);
    av1enc_copy_u16(&t->cdf.intra_tx_type_set2[0][0], &av1enc_def_intra_tx_type_set2[0][0], 3u * 6u);
    av1enc_copy_u16(t->cdf.inter_tx_type_set3, av1enc_def_inter_tx_type_set3, 3u);

    av1enc_copy_u16(&t->cdf.txb_skip[0][0], &av1enc_def_txb_skip[q][0][0], 13u * 3u);
    av1enc_copy_u16(&t->cdf.eob_pt_64[0][0], &av1enc_def_eob_pt_64[q][0][0], 2u * 8u);
    av1enc_copy_u16(&t->cdf.eob_extra[0][0][0], &av1enc_def_eob_extra[q][0][0][0], 2u * 5u * 3u);
    av1enc_copy_u16(&t->cdf.dc_sign[0][0][0], &av1enc_def_dc_sign[q][0][0][0], 2u * 3u * 3u);
    av1enc_copy_u16(&t->cdf.coeff_base_eob[0][0][0], &av1enc_def_coeff_base_eob[q][0][0][0], 2u * 4u * 4u);
    av1enc_copy_u16(&t->cdf.coeff_base[0][0][0], &av1enc_def_coeff_base[q][0][0][0], 2u * 26u * 5u);
    av1enc_copy_u16(&t->cdf.coeff_br[0][0][0], &av1enc_def_coeff_br[q][0][0][0], 2u * 21u * 5u);

    for (uint32_t i = 0; i < t->b16_cols; ++i) {
        av1enc_zero_b16(&t->above_b16[0][i]);
        av1enc_zero_b16(&t->above_b16[1][i]);
    }
    av1enc_zero_b16(&t->prev_above_left);
    for (uint32_t r = 0; r < 4u; ++r) {
        av1enc_zero_b16(&t->left_b16[r][0]);
        av1enc_zero_b16(&t->left_b16[r][1]);
    }
    for (uint32_t i = 0; i < t->mi_cols; ++i) {
        t->above_level[0][i] = t->above_level[1][i] = t->above_level[2][i] = 0;
        t->above_dc[0][i] = t->above_dc[1][i] = t->above_dc[2][i] = 0;
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        t->left_level[0][i] = t->left_level[1][i] = t->left_level[2][i] = 0;
        t->left_dc[0][i] = t->left_dc[1][i] = t->left_dc[2][i] = 0;
    }
}

static inline unsigned av1enc_base_ctx_8x8(const uint8_t qmag[64], unsigned pos) {
    if (!pos) return 0u;
    unsigned row = pos >> 3, col = pos & 7u, mag = 0u;
    if (col + 1u < 8u) { unsigned v = qmag[pos + 1u]; mag += v < 3u ? v : 3u; }
    if (row + 1u < 8u) { unsigned v = qmag[pos + 8u]; mag += v < 3u ? v : 3u; }
    if (col + 1u < 8u && row + 1u < 8u) { unsigned v = qmag[pos + 9u]; mag += v < 3u ? v : 3u; }
    if (col + 2u < 8u) { unsigned v = qmag[pos + 2u]; mag += v < 3u ? v : 3u; }
    if (row + 2u < 8u) { unsigned v = qmag[pos + 16u]; mag += v < 3u ? v : 3u; }
    unsigned ctx = (mag + 1u) >> 1;
    if (ctx > 4u) ctx = 4u;
    unsigned rr = row < 4u ? row : 4u;
    unsigned cc = col < 4u ? col : 4u;
    return ctx + av1enc_coeff_base_ctx_8x8[rr][cc];
}

static inline unsigned av1enc_br_ctx_8x8(const uint8_t qmag[64], unsigned pos) {
    unsigned row = pos >> 3, col = pos & 7u, mag = 0u;
    if (col + 1u < 8u) { unsigned v = qmag[pos + 1u]; mag += v < 15u ? v : 15u; }
    if (row + 1u < 8u) { unsigned v = qmag[pos + 8u]; mag += v < 15u ? v : 15u; }
    if (col + 1u < 8u && row + 1u < 8u) { unsigned v = qmag[pos + 9u]; mag += v < 15u ? v : 15u; }
    unsigned ctx = (mag + 1u) >> 1;
    if (ctx > 6u) ctx = 6u;
    if (!pos) return ctx;
    return ctx + (row < 2u && col < 2u ? 7u : 14u);
}

static inline void av1enc_golomb(Av1RangeEnc *e, uint32_t val) {
    unsigned zeros = av1enc_log2(val);
    for (unsigned i = 0; i < zeros; ++i) av1_ec_literal(e, 0u, 1u);
    av1_ec_literal(e, 1u, 1u);
    if (zeros) av1_ec_literal(e, val - (1u << zeros), zeros);
}

static inline void av1enc_write_mv_comp(Av1TileCtx *t, Av1RangeEnc *e, unsigned axis, int32_t diff) {
    /* diff != 0 in 1/8-pel units. When allow_hp_mv=1, code 1/8-pel hp bit; else half=1 implicit. */
    unsigned neg = diff < 0;
    uint32_t mag = (uint32_t)(neg ? -diff : diff);
    uint32_t u = mag - 1u;
    uint32_t m = u >> 3;
    unsigned frac = (u >> 1) & 3u;
    unsigned hp = u & 1u;
    av1_ec_bool(e, t->cdf.mv_sign[axis], neg);
    if (m < 2u) {
        av1_ec_symbol(e, t->cdf.mv_class[axis], 0u, 11u);
        av1_ec_bool(e, t->cdf.mv_class0_bit[axis], m);
        av1_ec_symbol(e, t->cdf.mv_class0_fr[axis][m], frac, 4u);
        if (t->allow_hp_mv) av1_ec_bool(e, t->cdf.mv_class0_hp[axis], hp);
    } else {
        unsigned cls = av1enc_log2(m);
        uint32_t d = m - (1u << cls);
        av1_ec_symbol(e, t->cdf.mv_class[axis], cls, 11u);
        for (unsigned i = 0; i < cls; ++i)
            av1_ec_bool(e, t->cdf.mv_bit[axis][i], (d >> i) & 1u);
        av1_ec_symbol(e, t->cdf.mv_fr[axis], frac, 4u);
        if (t->allow_hp_mv) av1_ec_bool(e, t->cdf.mv_hp[axis], hp);
    }
}

static inline void av1enc_write_mv_diff(Av1TileCtx *t, Av1RangeEnc *e, int32_t dy, int32_t dx) {
    unsigned joint = ((dy != 0) ? 2u : 0u) | ((dx != 0) ? 1u : 0u);
    av1_ec_symbol(e, t->cdf.mv_joint, joint, 4u);
    if (dy != 0) av1enc_write_mv_comp(t, e, 0u, dy);
    if (dx != 0) av1enc_write_mv_comp(t, e, 1u, dx);
}

static inline void av1enc_write_txb_8x8(Av1TileCtx *t, Av1RangeEnc *e, unsigned plane,
                                        unsigned x4, unsigned y4_local,
                                        unsigned is_inter, unsigned y_mode,
                                        const int16_t levels[64]) {
    unsigned uv = plane != 0u;
    unsigned top = t->above_level[plane][x4];
    if (t->above_level[plane][x4 + 1u] > top) top = t->above_level[plane][x4 + 1u];
    unsigned left = t->left_level[plane][y4_local];
    if (t->left_level[plane][y4_local + 1u] > left) left = t->left_level[plane][y4_local + 1u];
    int dc_sum = (int)t->above_dc[plane][x4] + (int)t->above_dc[plane][x4 + 1u]
               + (int)t->left_dc[plane][y4_local] + (int)t->left_dc[plane][y4_local + 1u];

    unsigned skip_ctx;
    if (uv) {
        skip_ctx = 7u + (top != 0u) + (left != 0u);
    } else if (!top && !left) {
        skip_ctx = 1u;
    } else if (!top || !left) {
        skip_ctx = 2u + ((top > left ? top : left) > 3u);
    } else {
        unsigned mx = top > left ? top : left;
        unsigned mn = top < left ? top : left;
        skip_ctx = mx <= 3u ? 4u : mn <= 3u ? 5u : 6u;
    }

    unsigned eob = 0;
    for (int c = 63; c >= 0; --c) {
        if (levels[av1enc_scan_8x8[c]] != 0) { eob = (unsigned)(c + 1); break; }
    }

    unsigned empty = (eob == 0u);
    av1_ec_bool(e, t->cdf.txb_skip[skip_ctx], empty);

    unsigned total = 0;
    int8_t dc_sign_out = 0;
    if (!empty) {
        if (!uv) {
            if (is_inter) av1_ec_bool(e, t->cdf.inter_tx_type_set3, 1u);
            else av1_ec_symbol(e, t->cdf.intra_tx_type_set2[y_mode], 1u, 5u);
        }
        unsigned eob_pt;
        if (eob == 1u) eob_pt = 1u;
        else if (eob == 2u) eob_pt = 2u;
        else if (eob <= 4u) eob_pt = 3u;
        else if (eob <= 8u) eob_pt = 4u;
        else if (eob <= 16u) eob_pt = 5u;
        else if (eob <= 32u) eob_pt = 6u;
        else eob_pt = 7u;
        av1_ec_symbol(e, t->cdf.eob_pt_64[uv], eob_pt - 1u, 7u);
        if (eob_pt > 2u) {
            unsigned n = eob_pt - 3u;
            unsigned extra = eob - ((1u << (eob_pt - 2u)) + 1u);
            av1_ec_bool(e, t->cdf.eob_extra[uv][n], (extra >> n) & 1u);
            if (n > 0u) av1_ec_literal(e, extra & ((1u << n) - 1u), n);
        }

        uint32_t qmag_w[16] = { 0 };
        uint8_t *qmag = (uint8_t *)qmag_w;

        for (unsigned i = eob; i > 0u; --i) {
            unsigned c = i - 1u;
            unsigned pos = av1enc_scan_8x8[c];
            int32_t v = levels[pos];
            uint32_t mag = (uint32_t)(v < 0 ? -v : v);
            uint32_t base_sym = mag < 3u ? mag : 3u;
            if (i == eob) {
                /* area=64: c==0 -> 0, c<=8 -> 1, c<=16 -> 2, else 3 */
                unsigned ctx = (c == 0u) ? 0u : (c <= 8u) ? 1u : (c <= 16u) ? 2u : 3u;
                av1_ec_symbol(e, t->cdf.coeff_base_eob[uv][ctx], base_sym - 1u, 3u);
            } else {
                unsigned ctx = av1enc_base_ctx_8x8(qmag, pos);
                av1_ec_symbol(e, t->cdf.coeff_base[uv][ctx], base_sym, 4u);
            }
            if (mag > 2u) {
                unsigned ctx = av1enc_br_ctx_8x8(qmag, pos);
                uint32_t rem = mag - 3u;
                for (unsigned k = 0; k < 4u; ++k) {
                    uint32_t s = rem < 3u ? rem : 3u;
                    av1_ec_symbol(e, t->cdf.coeff_br[uv][ctx], s, 4u);
                    rem -= s;
                    if (s < 3u) break;
                }
            }
            qmag[pos] = (uint8_t)(mag < 15u ? mag : 15u);
        }

        for (unsigned c = 0; c < eob; ++c) {
            unsigned pos = av1enc_scan_8x8[c];
            int32_t v = levels[pos];
            if (!v) continue;
            uint32_t mag = (uint32_t)(v < 0 ? -v : v);
            unsigned sign = v < 0;
            if (c == 0u) {
                unsigned dctx = dc_sum < 0 ? 1u : dc_sum > 0 ? 2u : 0u;
                av1_ec_bool(e, t->cdf.dc_sign[uv][dctx], sign);
            } else {
                av1_ec_literal(e, sign, 1u);
            }
            if (mag > 14u) av1enc_golomb(e, mag - 14u);
            total += mag;
            if (pos == 0u) dc_sign_out = sign ? -1 : 1;
        }
    }

    if (total > 63u) total = 63u;
    t->above_level[plane][x4] = t->above_level[plane][x4 + 1u] = (uint8_t)total;
    t->left_level[plane][y4_local] = t->left_level[plane][y4_local + 1u] = (uint8_t)total;
    t->above_dc[plane][x4] = t->above_dc[plane][x4 + 1u] = dc_sign_out;
    t->left_dc[plane][y4_local] = t->left_dc[plane][y4_local + 1u] = dc_sign_out;
}

static inline void av1enc_write_b16(Av1TileCtx *t, Av1RangeEnc *e, Av1SbNbrs *nb,
                                    const Av1SbRecord *sb, uint32_t br, uint32_t bc) {
    uint32_t gr = sb->sby * 4u + br;
    uint32_t gc = sb->sbx * 4u + bc;
    if (gr >= t->b16_r1 || gc >= t->b16_c1) return;

    const Av1B16Info *info = &sb->b16[br][bc];
    const Av1B16Info *up = av1enc_get_b16_nbr(nb, (int32_t)gr - 1, (int32_t)gc);
    const Av1B16Info *left = av1enc_get_b16_nbr(nb, (int32_t)gr, (int32_t)gc - 1);

    /* 1. skip */
    unsigned skip_ctx = (up ? up->skip : 0u) + (left ? left->skip : 0u);
    av1_ec_bool(e, t->cdf.skip[skip_ctx], info->skip);

    /* 2. is_inter (INTER_FRAME only) */
    if (t->is_inter_frame) {
        unsigned u_intra = (up && !up->is_inter);
        unsigned l_intra = (left && !left->is_inter);
        unsigned ictx = (up && left) ? (u_intra && l_intra ? 3u : (u_intra || l_intra))
                                     : ((u_intra || l_intra) ? 2u : 0u);
        av1_ec_bool(e, t->cdf.is_inter[ictx], info->is_inter);
    }

    if (info->is_inter) {
        /* 3a. Single_Ref = REF_LAST (1) */
        unsigned cnt_last = (up && up->is_inter ? 1u : 0u) + (left && left->is_inter ? 1u : 0u);
        unsigned rctx = cnt_last > 0u ? 2u : 1u;
        av1_ec_bool(e, t->cdf.single_ref[rctx][0], 0u);
        av1_ec_bool(e, t->cdf.single_ref[rctx][2], 0u);
        av1_ec_bool(e, t->cdf.single_ref[rctx][3], 0u);

        /* 3b. MV stack + mode + mv_diff */
        Av1MvStack st;
        av1enc_find_mv_stack(nb, br, bc, &st);
        if (info->mode == AV1ENC_INTER_NEW) {
            av1_ec_bool(e, t->cdf.new_mv[st.new_ctx], 0u);
            if (st.n > 1u) {
                unsigned dctx = st.weight[0] < AV1ENC_NEIGHBOR_WEIGHT ? 2u :
                                (st.weight[1] < AV1ENC_NEIGHBOR_WEIGHT ? 1u : 0u);
                av1_ec_bool(e, t->cdf.drl_mode[dctx], 0u);
            }
            int32_t dy = (int32_t)info->mv_y - (int32_t)st.mv[0].y;
            int32_t dx = (int32_t)info->mv_x - (int32_t)st.mv[0].x;
            av1enc_write_mv_diff(t, e, dy, dx);
        } else if (info->mode == AV1ENC_INTER_GLOBAL) {
            av1_ec_bool(e, t->cdf.new_mv[st.new_ctx], 1u);
            av1_ec_bool(e, t->cdf.zero_mv[st.zero_ctx], 0u);
        } else if (info->mode == AV1ENC_INTER_NEAR) {
            av1_ec_bool(e, t->cdf.new_mv[st.new_ctx], 1u);
            av1_ec_bool(e, t->cdf.zero_mv[st.zero_ctx], 1u);
            av1_ec_bool(e, t->cdf.ref_mv[st.ref_ctx], 1u);
            if (st.n > 2u) {
                unsigned dctx = st.weight[1] < AV1ENC_NEIGHBOR_WEIGHT ? 2u :
                                (st.weight[2] < AV1ENC_NEIGHBOR_WEIGHT ? 1u : 0u);
                av1_ec_bool(e, t->cdf.drl_mode[dctx], 0u);
            }
        } else {
            /* AV1ENC_INTER_NEAREST */
            av1_ec_bool(e, t->cdf.new_mv[st.new_ctx], 1u);
            av1_ec_bool(e, t->cdf.zero_mv[st.zero_ctx], 1u);
            av1_ec_bool(e, t->cdf.ref_mv[st.ref_ctx], 0u);
        }

        /* 3c. var_tx for !skip: split 16x16 -> 4x 8x8, do not split 8x8 -> 4x4 */
        if (!info->skip) {
            unsigned a_lt = (up != 0) && !(up->is_inter && up->skip);
            unsigned l_lt = (left != 0) && !(left->is_inter && left->skip);
            av1_ec_bool(e, t->cdf.txfm_split[a_lt + l_lt], 1u);
            for (unsigned q = 0; q < 4u; ++q)
                av1_ec_bool(e, t->cdf.txfm_split[3u], 0u);
        }
    } else {
        /* 3d. Intra modes */
        unsigned ym = info->mode;
        if (!t->is_inter_frame) {
            unsigned up_m = (up && !up->is_inter) ? up->mode : 0u;
            unsigned lt_m = (left && !left->is_inter) ? left->mode : 0u;
            av1_ec_symbol(e, t->cdf.intra_y_mode[av1enc_intra_mode_ctx[up_m]][av1enc_intra_mode_ctx[lt_m]], ym, 13u);
        } else {
            av1_ec_symbol(e, t->cdf.inter_y_mode, ym, 13u);
        }
        if (ym == AV1ENC_V || ym == AV1ENC_H) {
            av1_ec_symbol(e, t->cdf.angle_delta[ym - 1u], 3u, 7u); /* delta = 0 */
        }
        av1_ec_symbol(e, t->cdf.uv_mode[ym], 0u, 14u); /* UV = DC_PRED (0) */

        /* 3e. Intra tx_size = TX_8X8 (steps = 1 in Tx_16x16) */
        unsigned tctx = (up && up->is_inter ? 1u : 0u) + (left && left->is_inter ? 1u : 0u);
        av1_ec_symbol(e, t->cdf.tx_16x16[tctx], 1u, 3u);
    }

    /* Update current-SB neighbor record BEFORE coding residual (residual uses level/dc arrays). */
    nb->cur[br][bc] = *info;

    uint32_t x4_base = gc * 4u;
    uint32_t y4_base = br * 4u;
    uint32_t cx4_base = gc * 2u;
    uint32_t cy4_base = br * 2u;

    if (info->skip) {
        for (uint32_t i = 0; i < 4u; ++i) {
            t->above_level[0][x4_base + i] = 0; t->above_dc[0][x4_base + i] = 0;
            t->left_level[0][y4_base + i] = 0;  t->left_dc[0][y4_base + i] = 0;
        }
        for (uint32_t p = 1u; p < 3u; ++p) {
            for (uint32_t i = 0; i < 2u; ++i) {
                t->above_level[p][cx4_base + i] = 0; t->above_dc[p][cx4_base + i] = 0;
                t->left_level[p][cy4_base + i] = 0;  t->left_dc[p][cy4_base + i] = 0;
            }
        }
    } else {
        for (uint32_t dy = 0; dy < 2u; ++dy)
            for (uint32_t dx = 0; dx < 2u; ++dx)
                av1enc_write_txb_8x8(t, e, 0u, x4_base + dx * 2u, y4_base + dy * 2u,
                                     info->is_inter, info->mode,
                                     sb->levels_y[br * 2u + dy][bc * 2u + dx]);
        av1enc_write_txb_8x8(t, e, 1u, cx4_base, cy4_base, info->is_inter, info->mode, sb->levels_u[br][bc]);
        av1enc_write_txb_8x8(t, e, 2u, cx4_base, cy4_base, info->is_inter, info->mode, sb->levels_v[br][bc]);
    }
}

static inline void av1enc_write_partition_a2(Av1TileCtx *t, Av1RangeEnc *e, Av1SbNbrs *nb,
                                             const Av1SbRecord *sb,
                                             uint32_t r_mi, uint32_t c_mi, uint32_t size_mi) {
    if (r_mi >= t->mi_r1 || c_mi >= t->mi_c1) return;
    uint32_t half = size_mi >> 1;
    unsigned has_rows = (r_mi + half < t->mi_r1);
    unsigned has_cols = (c_mi + half < t->mi_c1);

    unsigned top = (r_mi > t->mi_r0) && (size_mi > 4u);
    unsigned left = (c_mi > t->mi_c0) && (size_mi > 4u);
    unsigned ctx = 2u * left + top;
    uint16_t *part_cdf = (size_mi == 16u) ? t->cdf.part_w64[ctx]
                       : (size_mi == 8u)  ? t->cdf.part_w32[ctx]
                                          : t->cdf.part_w16[ctx];

    unsigned sym = (size_mi == 4u) ? AV1ENC_PART_NONE : AV1ENC_PART_SPLIT;
    if (has_rows && has_cols) {
        av1_ec_symbol(e, part_cdf, sym, 10u);
    } else if (has_rows || has_cols) {
        unsigned mask = has_cols
            ? ((1u << AV1ENC_PART_VERT) | (1u << AV1ENC_PART_SPLIT) | (1u << AV1ENC_PART_HORZ_A)
               | (1u << AV1ENC_PART_VERT_A) | (1u << AV1ENC_PART_VERT_B) | (1u << AV1ENC_PART_VERT_4))
            : ((1u << AV1ENC_PART_HORZ) | (1u << AV1ENC_PART_SPLIT) | (1u << AV1ENC_PART_HORZ_A)
               | (1u << AV1ENC_PART_HORZ_B) | (1u << AV1ENC_PART_VERT_A) | (1u << AV1ENC_PART_HORZ_4));
        uint32_t prob = 0u;
        for (unsigned i = 1u; i < 10u; ++i)
            if ((mask >> i) & 1u) prob += (uint32_t)part_cdf[i] - (uint32_t)part_cdf[i - 1u];
        uint16_t edge[3] = { (uint16_t)(32768u - prob), 32768u, 0u };
        av1_ec_symbol_fixed(e, edge, 1u, 2u); /* PART_SPLIT */
    }

    if (size_mi == 4u) {
        uint32_t br = (r_mi - sb->sby * 16u) >> 2;
        uint32_t bc = (c_mi - sb->sbx * 16u) >> 2;
        av1enc_write_b16(t, e, nb, sb, br, bc);
    } else {
        av1enc_write_partition_a2(t, e, nb, sb, r_mi,        c_mi,        half);
        av1enc_write_partition_a2(t, e, nb, sb, r_mi,        c_mi + half, half);
        av1enc_write_partition_a2(t, e, nb, sb, r_mi + half, c_mi,        half);
        av1enc_write_partition_a2(t, e, nb, sb, r_mi + half, c_mi + half, half);
    }
}

static inline void av1enc_encode_sb(Av1TileCtx *t, Av1RangeEnc *e, const Av1SbRecord *sb) {
    if (sb->sbx == t->sb_x0) {
        for (uint32_t r = 0; r < 4u; ++r) {
            av1enc_zero_b16(&t->left_b16[r][0]);
            av1enc_zero_b16(&t->left_b16[r][1]);
        }
        av1enc_zero_b16(&t->prev_above_left);
        for (uint32_t i = 0; i < 16u; ++i) {
            t->left_level[0][i] = t->left_level[1][i] = t->left_level[2][i] = 0;
            t->left_dc[0][i] = t->left_dc[1][i] = t->left_dc[2][i] = 0;
        }
    }

    Av1SbNbrs nb;
    nb.sby = sb->sby;
    nb.sbx = sb->sbx;
    nb.b16_rows = t->b16_rows;
    nb.b16_cols = t->b16_cols;
    nb.b16_r0 = t->b16_r0;
    nb.b16_r1 = t->b16_r1;
    nb.b16_c0 = t->b16_c0;
    nb.b16_c1 = t->b16_c1;
    for (uint32_t c = 0; c < 4u; ++c) {
        uint32_t gc = sb->sbx * 4u + c;
        if (gc < t->b16_cols) {
            nb.above[0][c] = t->above_b16[0][gc];
            nb.above[1][c] = t->above_b16[1][gc];
        } else {
            av1enc_zero_b16(&nb.above[0][c]);
            av1enc_zero_b16(&nb.above[1][c]);
        }
    }
    nb.above_left = t->prev_above_left;
    if (sb->sbx * 4u + 4u < t->b16_c1) nb.above_right = t->above_b16[1][sb->sbx * 4u + 4u];
    else av1enc_zero_b16(&nb.above_right);
    for (uint32_t r = 0; r < 4u; ++r) {
        nb.left[r][0] = t->left_b16[r][0];
        nb.left[r][1] = t->left_b16[r][1];
        for (uint32_t c = 0; c < 4u; ++c) av1enc_zero_b16(&nb.cur[r][c]);
    }

    av1enc_write_partition_a2(t, e, &nb, sb, sb->sby * 16u, sb->sbx * 16u, 16u);

    /* Save prev_above_left for next SB on this row BEFORE overwriting above_b16[1] */
    if (sb->sbx * 4u + 3u < t->b16_cols) {
        t->prev_above_left = t->above_b16[1][sb->sbx * 4u + 3u];
    }
    /* Update above_b16 (bottom two 16x16 rows of this SB) and left_b16 (rightmost two cols) */
    for (uint32_t c = 0; c < 4u; ++c) {
        uint32_t gc = sb->sbx * 4u + c;
        if (gc < t->b16_cols) {
            t->above_b16[0][gc] = nb.cur[2][c];
            t->above_b16[1][gc] = nb.cur[3][c];
        }
    }
    for (uint32_t r = 0; r < 4u; ++r) {
        t->left_b16[r][0] = nb.cur[r][2];
        t->left_b16[r][1] = nb.cur[r][3];
    }
}

#endif /* AV1ENC_NO_TILE_CODER */
#endif
