#include "inter_pred.h"
#include "inter_tables.h"
#include "inter_warp.h"
#include "bits.h"

static inline int32_t floor_shr10(int32_t v) {
    return v >= 0 ? (v >> 10) : -(((-v) + 1023) >> 10);
}

static inline int32_t floor_shr16_i64(int64_t v) {
    return (int32_t)(v >= 0 ? (v >> 16) : -(((-v) + 65535) >> 16));
}

/* AV1 Section 7.11.3.3 Motion vector scaling process */
static void mv_scale(const Av1IntraState *s, const Av1RefPic *ref,
                     unsigned plane, int x, int y, int16_t mvy, int16_t mvx,
                     int32_t *start_x, int32_t *start_y, int32_t *step_x, int32_t *step_y) {
    unsigned sub = plane != 0;
    int64_t x_scale = (((int64_t)ref->width << 14) + (int64_t)(s->tile.width / 2)) / (int64_t)s->tile.width;
    int64_t y_scale = (((int64_t)ref->height << 14) + (int64_t)(s->tile.height / 2)) / (int64_t)s->tile.height;
    int64_t orig_x = ((int64_t)x << 4) + (sub ? (int64_t)mvx : (int64_t)2 * mvx) + 8;
    int64_t orig_y = ((int64_t)y << 4) + (sub ? (int64_t)mvy : (int64_t)2 * mvy) + 8;
    int64_t base_x = orig_x * x_scale - (INT64_C(8) << 14);
    int64_t base_y = orig_y * y_scale - (INT64_C(8) << 14);
    *start_x = av1_round2_signed_i64(base_x, 8) + 32;
    *start_y = av1_round2_signed_i64(base_y, 8) + 32;
    *step_x = av1_round2_signed_i64(x_scale, 4);
    *step_y = av1_round2_signed_i64(y_scale, 4);
}

static inline unsigned subpel_filter_idx(unsigned filt, unsigned dim) {
    if (dim <= 4) {
        if (filt == 0 || filt == 2) return 4;
        if (filt == 1) return 5;
    }
    return filt;
}

/* AV1 Section 7.11.3.4 Block inter prediction process (chunk w<=64, h<=64; intermediateHeight<=72) */
static void block_mc(const Av1RefPic *ref, unsigned plane,
                     int32_t start_x, int32_t start_y, int32_t step_x, int32_t step_y,
                     unsigned w, unsigned h, const uint8_t filter[2],
                     unsigned inter_round1, int16_t *inter_buf, int16_t *pred_out) {
    unsigned sub = plane != 0;
    int last_x = (int)((ref->width + sub) >> sub) - 1;
    int last_y = (int)((ref->height + sub) >> sub) - 1;
    unsigned ref_stride = ref->stride >> sub;
    const uint8_t *rp = ref->plane[plane];
    unsigned inter_h = (unsigned)((((int32_t)(h - 1) * step_y + 1023) >> 10) + 8);
    unsigned fx = subpel_filter_idx(filter[1], w);
    unsigned fy = subpel_filter_idx(filter[0], h);
    int32_t y_int = floor_shr10(start_y);

    for (unsigned r = 0; r < inter_h; ++r) {
        int ry = av1_clip(y_int + (int)r - 3, 0, last_y);
        const uint8_t *row = rp + (unsigned)ry * ref_stride;
        for (unsigned c = 0; c < w; ++c) {
            int32_t p = start_x + step_x * (int32_t)c;
            unsigned phase = (unsigned)((p >> 6) & 15);
            int x0 = floor_shr10(p) - 3;
            int16_t taps[8];
            av1_get_subpel_taps(fx, phase, taps);
            int32_t sum = 0;
            if (x0 >= 0 && x0 + 7 <= last_x) {
                for (unsigned t = 0; t < 8; ++t) sum += taps[t] * row[x0 + (int)t];
            } else {
                for (unsigned t = 0; t < 8; ++t)
                    sum += taps[t] * row[av1_clip(x0 + (int)t, 0, last_x)];
            }
            inter_buf[r * w + c] = (int16_t)av1_round2_i32(sum, 3);
        }
    }

    int32_t y_frac = start_y & 1023;
    for (unsigned r = 0; r < h; ++r) {
        int32_t p = y_frac + step_y * (int32_t)r;
        unsigned phase = (unsigned)((p >> 6) & 15);
        unsigned y0 = (unsigned)(p >> 10);
        int16_t taps[8];
        av1_get_subpel_taps(fy, phase, taps);
        for (unsigned c = 0; c < w; ++c) {
            int32_t sum = 0;
            for (unsigned t = 0; t < 8; ++t) sum += taps[t] * inter_buf[(y0 + t) * w + c];
            pred_out[r * w + c] = (int16_t)av1_round2_i32(sum, inter_round1);
        }
    }
}

/* AV1 Section 7.11.3.5 Block warp process */
static void block_warp(const Av1RefPic *ref, unsigned plane, const int32_t wp[6],
                       unsigned x, unsigned y, unsigned w, unsigned h,
                       unsigned inter_round1, int16_t *pred_out) {
    unsigned sub = plane != 0;
    int last_x = (int)((ref->width + sub) >> sub) - 1;
    int last_y = (int)((ref->height + sub) >> sub) - 1;
    unsigned ref_stride = ref->stride >> sub;
    const uint8_t *rp = ref->plane[plane];
    int32_t alpha = 0, beta = 0, gamma = 0, delta = 0;
    av1_setup_shear(wp, &alpha, &beta, &gamma, &delta);
    int16_t tmp[15 * 8];

    for (unsigned i8 = 0; i8 < (h + 7) / 8; ++i8) {
        for (unsigned j8 = 0; j8 < (w + 7) / 8; ++j8) {
            int64_t src_x = (int64_t)(x + j8 * 8 + 4) << sub;
            int64_t src_y = (int64_t)(y + i8 * 8 + 4) << sub;
            int64_t dst_x = (int64_t)wp[2] * src_x + (int64_t)wp[3] * src_y + wp[0];
            int64_t dst_y = (int64_t)wp[4] * src_x + (int64_t)wp[5] * src_y + wp[1];
            int64_t x4 = sub ? (dst_x >= 0 ? (dst_x >> 1) : -(((-dst_x) + 1) >> 1)) : dst_x;
            int64_t y4 = sub ? (dst_y >= 0 ? (dst_y >> 1) : -(((-dst_y) + 1) >> 1)) : dst_y;
            int32_t ix4 = floor_shr16_i64(x4);
            int32_t sx4 = (int32_t)(x4 - ((int64_t)ix4 << 16));
            int32_t iy4 = floor_shr16_i64(y4);
            int32_t sy4 = (int32_t)(y4 - ((int64_t)iy4 << 16));

            for (int i1 = -7; i1 < 8; ++i1) {
                int ry = av1_clip(iy4 + i1, 0, last_y);
                const uint8_t *row = rp + (unsigned)ry * ref_stride;
                for (int i2 = -4; i2 < 4; ++i2) {
                    int32_t sx = sx4 + alpha * i2 + beta * i1;
                    int offs = av1_clip(av1_round2_i32(sx, 10) + 64, 0, 192);
                    int8_t taps[8];
                    av1_get_warped_taps(offs, taps);
                    int32_t sum = 0;
                    for (int i3 = 0; i3 < 8; ++i3)
                        sum += taps[i3] * row[av1_clip(ix4 + i2 - 3 + i3, 0, last_x)];
                    tmp[(i1 + 7) * 8 + (i2 + 4)] = (int16_t)av1_round2_i32(sum, 3);
                }
            }

            int r_end = (int)av1_min(4, (int)h - (int)(i8 * 8) - 4);
            int c_end = (int)av1_min(4, (int)w - (int)(j8 * 8) - 4);
            for (int i1 = -4; i1 < r_end; ++i1) {
                for (int i2 = -4; i2 < c_end; ++i2) {
                    int32_t sy = sy4 + gamma * i2 + delta * i1;
                    int offs = av1_clip(av1_round2_i32(sy, 10) + 64, 0, 192);
                    int8_t taps[8];
                    av1_get_warped_taps(offs, taps);
                    int32_t sum = 0;
                    for (int i3 = 0; i3 < 8; ++i3)
                        sum += taps[i3] * tmp[(i1 + i3 + 4) * 8 + (i2 + 4)];
                    pred_out[(i8 * 8 + (unsigned)(i1 + 4)) * w + (j8 * 8 + (unsigned)(i2 + 4))] =
                        (int16_t)av1_round2_i32(sum, inter_round1);
                }
            }
        }
    }
}

/* On-the-fly AV1 Section 7.11.3.11 MasterMask sample */
static inline uint8_t wedge_oblique63(int y, int x) {
    int shift = 16 - (y >> 1);
    if (y & 1) {
        return av1_wedge_oblique_odd[av1_clip(x - (shift - 1), 0, 63)];
    }
    return av1_wedge_oblique_even[av1_clip(x - shift, 0, 63)];
}

static inline uint8_t wedge_master(unsigned dir, int y, int x) {
    switch (dir) {
    case 0: return av1_wedge_vertical[y];                      /* WEDGE_HORIZONTAL */
    case 1: return av1_wedge_vertical[x];                      /* WEDGE_VERTICAL */
    case 2: return wedge_oblique63(x, y);                      /* WEDGE_OBLIQUE27 */
    case 3: return wedge_oblique63(y, x);                      /* WEDGE_OBLIQUE63 */
    case 4: return (uint8_t)(64 - wedge_oblique63(y, 63 - x)); /* WEDGE_OBLIQUE117 */
    default: return (uint8_t)(64 - wedge_oblique63(x, 63 - y));/* WEDGE_OBLIQUE153 */
    }
}

static void build_wedge_mask(unsigned bw, unsigned bh, unsigned w, unsigned h,
                             unsigned wedge_idx, unsigned wedge_sign, uint8_t *mask) {
    unsigned shape = bh > bw ? 0u : bh < bw ? 1u : 2u;
    unsigned dir = av1_wedge_codebook[shape][wedge_idx][0];
    int xoff = 32 - (int)((av1_wedge_codebook[shape][wedge_idx][1] * w) >> 3);
    int yoff = 32 - (int)((av1_wedge_codebook[shape][wedge_idx][2] * h) >> 3);
    unsigned sum = 0;
    for (unsigned i = 0; i < w; ++i) sum += wedge_master(dir, yoff, xoff + (int)i);
    for (unsigned i = 1; i < h; ++i) sum += wedge_master(dir, yoff + (int)i, xoff);
    unsigned denom = w + h - 1;
    unsigned avg = (sum + denom / 2) / denom;
    unsigned flip = avg < 32;
    unsigned invert = wedge_sign != flip;
    for (unsigned r = 0; r < h; ++r) {
        for (unsigned c = 0; c < w; ++c) {
            uint8_t v = wedge_master(dir, yoff + (int)r, xoff + (int)c);
            mask[r * w + c] = invert ? (uint8_t)(64 - v) : v;
        }
    }
}

static void build_diffwtd_mask(const int16_t *p0, const int16_t *p1,
                               unsigned w, unsigned h, unsigned post_round,
                               unsigned mask_type, uint8_t *mask) {
    for (unsigned i = 0; i < w * h; ++i) {
        int32_t d = (int32_t)p0[i] - (int32_t)p1[i];
        if (d < 0) d = -d;
        d = av1_round2_i32(d, post_round);
        uint8_t m = (uint8_t)av1_clip(38 + d / 16, 0, 64);
        mask[i] = mask_type ? (uint8_t)(64 - m) : m;
    }
}

static void build_ii_mask(unsigned w, unsigned h, unsigned ii_mode, uint8_t *mask) {
    unsigned scale = 128u / av1_max(w, h);
    for (unsigned r = 0; r < h; ++r) {
        for (unsigned c = 0; c < w; ++c) {
            uint8_t m;
            if (ii_mode == 1) m = av1_ii_weights_1d[r * scale];
            else if (ii_mode == 2) m = av1_ii_weights_1d[c * scale];
            else if (ii_mode == 3) m = av1_ii_weights_1d[av1_min(r, c) * scale];
            else m = 32;
            mask[r * w + c] = m;
        }
    }
}

static const uint8_t *obmc_mask_for(unsigned len) {
    if (len == 2) return av1_obmc_mask_2;
    if (len == 4) return av1_obmc_mask_4;
    if (len == 8) return av1_obmc_mask_8;
    if (len == 16) return av1_obmc_mask_16;
    return av1_obmc_mask_32;
}

/* Predict one chunk (x, y, w, h) where w<=64, h<=64; uses s->residual as int16 pred0/pred1
 * and s->palette_map as int16 intermediate buffer (up to 72*64 = 9216 bytes). */
static int predict_chunk(Av1IntraState *s, const Av1ReconInter *rec,
                         unsigned plane, unsigned x, unsigned y, unsigned w, unsigned h,
                         unsigned mask_stride, const uint8_t *mask_base) {
    unsigned sub = plane != 0;
    unsigned is_comp = rec->is_compound;
    unsigned inter_round1 = is_comp ? 7u : 11u;
    unsigned post_round = is_comp ? 4u : 0u;
    int16_t *pred0 = (int16_t *)s->residual;
    int16_t *pred1 = pred0 + 64 * 64;
    int16_t *inter_buf = (int16_t *)s->palette_map;

    for (unsigned list = 0; list < 1u + is_comp; ++list) {
        unsigned slot = rec->ref_slot[list];
        if (slot >= 8 || !s->refs || !s->refs[slot].valid) return 0;
        const Av1RefPic *ref = &s->refs[slot];
        int16_t *dst_pred = list ? pred1 : pred0;
        unsigned warp = (w >= 8 && h >= 8) ? rec->use_warp[list] : 0;
        if (warp) {
            block_warp(ref, plane, rec->warp_params[list], x, y, w, h, inter_round1, dst_pred);
        } else {
            int32_t sx, sy, step_x, step_y;
            mv_scale(s, ref, plane, (int)x, (int)y, rec->mv[list][0], rec->mv[list][1],
                     &sx, &sy, &step_x, &step_y);
            if (step_x != 1024 || step_y != 1024) ++s->inter_counts.scaled_blocks;
            /* palette_map holds 4096 int16_t: 63*64=4032 (ch<=56 at 1x), 55*64=3520 (ch<=24 at 2x) */
            unsigned max_ch = step_y > 1024 ? 24u : 56u;
            for (unsigned cy = 0; cy < h; cy += max_ch) {
                unsigned ch = av1_min(max_ch, h - cy);
                int32_t c_sy = sy + step_y * (int32_t)cy;
                block_mc(ref, plane, sx, c_sy, step_x, step_y, w, ch, rec->filter,
                         inter_round1, inter_buf, dst_pred + cy * w);
            }
        }
    }

    if (plane == 0) {
        if (rec->compound_type == AV1_COMP_WEDGE) {
            build_wedge_mask(rec->bw, rec->bh, w, h, rec->wedge_index,
                             rec->interintra ? 0u : rec->wedge_sign_or_mask, s->inter_mask);
        } else if (rec->compound_type == AV1_COMP_DIFFWTD) {
            build_diffwtd_mask(pred0, pred1, w, h, post_round, rec->wedge_sign_or_mask, s->inter_mask);
        } else if (rec->compound_type == AV1_COMP_INTRA) {
            build_ii_mask(w, h, rec->interintra_mode, s->inter_mask);
        }
    } else if (rec->compound_type == AV1_COMP_INTRA) {
        build_ii_mask(w, h, rec->interintra_mode, s->inter_mask);
    }

    unsigned stride = s->stride >> sub;
    uint8_t *dst = s->frame[plane] + y * stride + x;

    if (!is_comp && !rec->interintra) {
        for (unsigned r = 0; r < h; ++r)
            for (unsigned c = 0; c < w; ++c)
                dst[r * stride + c] = (uint8_t)av1_clip(pred0[r * w + c], 0, 255);
    } else if (rec->compound_type == AV1_COMP_AVERAGE) {
        for (unsigned r = 0; r < h; ++r)
            for (unsigned c = 0; c < w; ++c)
                dst[r * stride + c] = (uint8_t)av1_clip(
                    av1_round2_i32((int32_t)pred0[r * w + c] + (int32_t)pred1[r * w + c], 1 + post_round), 0, 255);
    } else if (rec->compound_type == AV1_COMP_DISTANCE) {
        int32_t fw = rec->fwd_weight, bw = rec->bck_weight;
        for (unsigned r = 0; r < h; ++r)
            for (unsigned c = 0; c < w; ++c)
                dst[r * stride + c] = (uint8_t)av1_clip(
                    av1_round2_i32(fw * (int32_t)pred0[r * w + c] + bw * (int32_t)pred1[r * w + c], 4 + post_round), 0, 255);
    } else {
        /* Mask blend: COMPOUND_WEDGE, COMPOUND_DIFFWTD, COMPOUND_INTRA */
        const uint8_t *mptr = (sub && !(rec->interintra && !rec->wedge_interintra)) ? mask_base : s->inter_mask;
        for (unsigned r = 0; r < h; ++r) {
            for (unsigned c = 0; c < w; ++c) {
                unsigned m;
                if (!sub || (rec->interintra && !rec->wedge_interintra)) {
                    m = mptr[r * w + c];
                } else {
                    unsigned s4 = (unsigned)mptr[(2 * r) * mask_stride + (2 * c)] +
                                  (unsigned)mptr[(2 * r) * mask_stride + (2 * c + 1)] +
                                  (unsigned)mptr[(2 * r + 1) * mask_stride + (2 * c)] +
                                  (unsigned)mptr[(2 * r + 1) * mask_stride + (2 * c + 1)];
                    m = (s4 + 2) >> 2;
                }
                if (rec->interintra) {
                    int32_t p0 = av1_clip(av1_round2_i32(pred0[r * w + c], post_round), 0, 255);
                    int32_t p1 = dst[r * stride + c]; /* intra prediction already written */
                    dst[r * stride + c] = (uint8_t)av1_round2_i32((int32_t)m * p1 + (int32_t)(64 - m) * p0, 6);
                } else {
                    int32_t p0 = pred0[r * w + c], p1 = pred1[r * w + c];
                    dst[r * stride + c] = (uint8_t)av1_clip(
                        av1_round2_i32((int32_t)m * p0 + (int32_t)(64 - m) * p1, 6 + post_round), 0, 255);
                }
            }
        }
    }
    return 1;
}

static int apply_obmc(Av1IntraState *s, const Av1ReconInter *rec, unsigned plane) {
    unsigned sub = plane != 0;
    unsigned w = av1_max(4, (rec->bw * 4u) >> sub);
    unsigned h = av1_max(4, (rec->bh * 4u) >> sub);
    unsigned stride = s->stride >> sub;
    int16_t *obmc_pred = (int16_t *)s->residual;
    int16_t *inter_buf = (int16_t *)s->palette_map;

    /* Above pass: requires planeSz >= BLOCK_8X8 (i.e. not 4x4, 4x8, 8x4) */
    unsigned allow_above = !sub || (rec->bw >= 4 && rec->bh >= 4) ||
                           (rec->bw >= 2 && rec->bh >= 8) || (rec->bw >= 8 && rec->bh >= 2);
    if (allow_above && rec->obmc_above_n) {
        for (unsigned k = 0; k < rec->obmc_above_n; ++k) {
            const Av1ObmcCand *c = &rec->obmc_above[k];
            if (c->ref_slot >= 8 || !s->refs || !s->refs[c->ref_slot].valid) return 0;
            const Av1RefPic *ref = &s->refs[c->ref_slot];
            unsigned pred_x = (c->x4 * 4u) >> sub;
            unsigned pred_y = (c->y4 * 4u) >> sub;
            unsigned pred_w = av1_min(w, ((unsigned)c->step4 * 4u) >> sub);
            unsigned pred_h = av1_min(h >> 1, 32u >> sub);
            const uint8_t *mask = obmc_mask_for(pred_h);
            int32_t sx, sy, step_x, step_y;
            mv_scale(s, ref, plane, (int)pred_x, (int)pred_y, c->mv[0], c->mv[1],
                     &sx, &sy, &step_x, &step_y);
            unsigned max_ch = step_y > 1024 ? 24u : 32u;
            for (unsigned cy = 0; cy < pred_h; cy += max_ch) {
                unsigned ch = av1_min(max_ch, pred_h - cy);
                block_mc(ref, plane, sx, sy + step_y * (int32_t)cy, step_x, step_y,
                         pred_w, ch, c->filter, 11u, inter_buf, obmc_pred + cy * pred_w);
            }
            uint8_t *dst = s->frame[plane] + pred_y * stride + pred_x;
            for (unsigned i = 0; i < pred_h; ++i) {
                int32_t m = mask[i];
                for (unsigned j = 0; j < pred_w; ++j) {
                    int32_t op = av1_clip(obmc_pred[i * pred_w + j], 0, 255);
                    dst[i * stride + j] = (uint8_t)av1_round2_i32(m * dst[i * stride + j] + (64 - m) * op, 6);
                }
            }
        }
    }
    /* Left pass */
    if (rec->obmc_left_n) {
        for (unsigned k = 0; k < rec->obmc_left_n; ++k) {
            const Av1ObmcCand *c = &rec->obmc_left[k];
            if (c->ref_slot >= 8 || !s->refs || !s->refs[c->ref_slot].valid) return 0;
            const Av1RefPic *ref = &s->refs[c->ref_slot];
            unsigned pred_x = (c->x4 * 4u) >> sub;
            unsigned pred_y = (c->y4 * 4u) >> sub;
            unsigned pred_w = av1_min(w >> 1, 32u >> sub);
            unsigned pred_h = av1_min(h, ((unsigned)c->step4 * 4u) >> sub);
            const uint8_t *mask = obmc_mask_for(pred_w);
            int32_t sx, sy, step_x, step_y;
            mv_scale(s, ref, plane, (int)pred_x, (int)pred_y, c->mv[0], c->mv[1],
                     &sx, &sy, &step_x, &step_y);
            unsigned max_ch = step_y > 1024 ? 32u : 64u;
            for (unsigned cy = 0; cy < pred_h; cy += max_ch) {
                unsigned ch = av1_min(max_ch, pred_h - cy);
                block_mc(ref, plane, sx, sy + step_y * (int32_t)cy, step_x, step_y,
                         pred_w, ch, c->filter, 11u, inter_buf, obmc_pred + cy * pred_w);
            }
            uint8_t *dst = s->frame[plane] + pred_y * stride + pred_x;
            for (unsigned i = 0; i < pred_h; ++i) {
                for (unsigned j = 0; j < pred_w; ++j) {
                    int32_t m = mask[j];
                    int32_t op = av1_clip(obmc_pred[i * pred_w + j], 0, 255);
                    dst[i * stride + j] = (uint8_t)av1_round2_i32(m * dst[i * stride + j] + (64 - m) * op, 6);
                }
            }
        }
    }
    return 1;
}

static int predict_sub_chroma(Av1IntraState *s, const Av1ReconInter *rec, unsigned plane) {
    unsigned base_x = (rec->col >> 1) * 4u;
    unsigned base_y = (rec->row >> 1) * 4u;
    unsigned pw = rec->bw == 1 ? 2u : (rec->bw * 2u);
    unsigned ph = rec->bh == 1 ? 2u : (rec->bh * 2u);
    unsigned nw = rec->bw == 1 ? 2u : 1u;
    unsigned nh = rec->bh == 1 ? 2u : 1u;
    unsigned stride = s->stride >> 1;
    int16_t *pred0 = (int16_t *)s->residual;
    int16_t *pred1 = pred0 + 64 * 64;
    int16_t *inter_buf = (int16_t *)s->palette_map;

    for (unsigned r = 0; r < nh; ++r) {
        for (unsigned c = 0; c < nw; ++c) {
            const Av1SubInter *sub = &rec->sub_mv[r * nw + c];
            unsigned x = base_x + c * pw, y = base_y + r * ph;
            unsigned ir1 = sub->is_compound ? 7u : 11u;
            for (unsigned list = 0; list < 1u + sub->is_compound; ++list) {
                unsigned slot = sub->ref_slot[list];
                if (slot >= 8 || !s->refs || !s->refs[slot].valid) return 0;
                const Av1RefPic *ref = &s->refs[slot];
                int32_t sx, sy, step_x, step_y;
                mv_scale(s, ref, plane, (int)x, (int)y, sub->mv[list][0], sub->mv[list][1],
                         &sx, &sy, &step_x, &step_y);
                block_mc(ref, plane, sx, sy, step_x, step_y, pw, ph, sub->filter,
                         ir1, inter_buf, list ? pred1 : pred0);
            }
            uint8_t *dst = s->frame[plane] + y * stride + x;
            for (unsigned j = 0; j < ph; ++j) {
                for (unsigned i = 0; i < pw; ++i) {
                    int32_t v = sub->is_compound
                                ? av1_round2_i32((int32_t)pred0[j * pw + i] + (int32_t)pred1[j * pw + i], 5)
                                : (int32_t)pred0[j * pw + i];
                    dst[j * stride + i] = (uint8_t)av1_clip(v, 0, 255);
                }
            }
        }
    }
    return 1;
}

int av1_inter_reconstruct(Av1IntraState *s, const Av1ReconInter *rec) {
    av1_intra_begin_inter(s, rec->row, rec->col, rec->bw, rec->bh);
    ++s->inter_counts.inter_blocks;
    if (rec->is_compound) ++s->inter_counts.compound_blocks;
    if (rec->motion_mode == AV1_MOTION_OBMC) ++s->inter_counts.obmc_blocks;
    if (rec->use_warp[0] == 1) ++s->inter_counts.local_warp_blocks;
    if (rec->use_warp[0] == 2 || rec->use_warp[1] == 2) ++s->inter_counts.global_warp_blocks;
    if (rec->compound_type == AV1_COMP_WEDGE) ++s->inter_counts.wedge_blocks;
    if (rec->compound_type == AV1_COMP_DIFFWTD) ++s->inter_counts.diffwtd_blocks;
    if (rec->compound_type == AV1_COMP_DISTANCE) ++s->inter_counts.distwtd_blocks;
    if (rec->interintra) ++s->inter_counts.interintra_blocks;

    unsigned luma_x = rec->col * 4u, luma_y = rec->row * 4u;
    unsigned luma_w = rec->bw * 4u, luma_h = rec->bh * 4u;

    /* For interintra, write intra prediction directly into CurrFrame first (blocks <= 32x32) */
    if (rec->interintra) {
        for (unsigned p = 0; p < 1u + (rec->chroma ? 2u : 0u); ++p) {
            unsigned sub = p != 0;
            unsigned px = (rec->col >> sub) * 4u, py = (rec->row >> sub) * 4u;
            unsigned pw = av1_max(4, luma_w >> sub), ph = av1_max(4, luma_h >> sub);
            av1_intra_predict_ii(s, p, px, py, pw, ph, rec->interintra_mode,
                                 sub ? rec->above_chroma_avail : rec->above_avail,
                                 sub ? rec->left_chroma_avail : rec->left_avail,
                                 s->prediction);
            unsigned stride = s->stride >> sub;
            uint8_t *dst = s->frame[p] + py * stride + px;
            for (unsigned r = 0; r < ph; ++r)
                for (unsigned c = 0; c < pw; ++c)
                    dst[r * stride + c] = s->prediction[r * pw + c];
        }
    }

    if (luma_w <= 64 && luma_h <= 64) {
        if (!predict_chunk(s, rec, 0, luma_x, luma_y, luma_w, luma_h, luma_w, s->inter_mask))
            return 0;
        if (rec->chroma) {
            for (unsigned p = 1; p <= 2; ++p) {
                if (rec->sub_chroma) {
                    if (!predict_sub_chroma(s, rec, p)) return 0;
                } else {
                    unsigned px = (rec->col >> 1) * 4u, py = (rec->row >> 1) * 4u;
                    unsigned pw = av1_max(4, luma_w >> 1), ph = av1_max(4, luma_h >> 1);
                    if (!predict_chunk(s, rec, p, px, py, pw, ph, luma_w, s->inter_mask))
                        return 0;
                }
            }
        }
    } else {
        /* 128x64, 64x128, 128x128: process in 64x64 luma + 32x32 chroma chunks so diffwtd mask fits in 4 KiB */
        for (unsigned cy = 0; cy < luma_h; cy += 64) {
            unsigned ch = av1_min(64, luma_h - cy);
            for (unsigned cx = 0; cx < luma_w; cx += 64) {
                unsigned cw = av1_min(64, luma_w - cx);
                if (!predict_chunk(s, rec, 0, luma_x + cx, luma_y + cy, cw, ch, cw, s->inter_mask))
                    return 0;
                if (rec->chroma) {
                    for (unsigned p = 1; p <= 2; ++p) {
                        if (!predict_chunk(s, rec, p, (luma_x + cx) >> 1, (luma_y + cy) >> 1,
                                           cw >> 1, ch >> 1, cw, s->inter_mask))
                            return 0;
                    }
                }
            }
        }
    }

    if (rec->motion_mode == AV1_MOTION_OBMC) {
        for (unsigned p = 0; p < 1u + (rec->chroma ? 2u : 0u); ++p) {
            if (!apply_obmc(s, rec, p)) return 0;
        }
    }

    /* Mark decoded flags for intra/interintra neighbors in this superblock */
    av1_intra_mark_decoded(s, 0, luma_x, luma_y, luma_w, luma_h);
    if (rec->chroma) {
        unsigned px = (rec->col >> 1) * 4u, py = (rec->row >> 1) * 4u;
        unsigned pw = av1_max(4, luma_w >> 1), ph = av1_max(4, luma_h >> 1);
        av1_intra_mark_decoded(s, 1, px, py, pw, ph);
        av1_intra_mark_decoded(s, 2, px, py, pw, ph);
    }
    return 1;
}
