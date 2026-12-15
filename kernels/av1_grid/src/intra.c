// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "intra.h"
#include "bits.h"
#include "itx.h"

/* AV1 7.11.2 and 7.11.4. These tables are defined in 9.3. */
static const uint8_t mode_angle[AV1_D67 + 1] = {0, 90, 180, 45, 135, 113, 157, 203, 67};
static const uint16_t derivative[90] = {
      0, 0, 0, 1023, 0, 0, 547, 0, 0, 372, 0, 0, 0, 0, 273, 0, 0, 215,
      0, 0, 178, 0, 0, 151, 0, 0, 132, 0, 0, 116, 0, 0, 102, 0, 0, 0,
     90, 0, 0, 80, 0, 0, 71, 0, 0, 64, 0, 0, 57, 0, 0, 51, 0, 0,
     45, 0, 0, 0, 40, 0, 0, 35, 0, 0, 31, 0, 0, 27, 0, 0, 23, 0,
      0, 19, 0, 0, 15, 0, 0, 0, 0, 11, 0, 0, 7, 0, 0, 3, 0, 0
};
static const uint8_t smooth_weights[] = {
    /* Indexed at block size minus four. */
    255, 149, 85, 64,
    255, 197, 146, 105, 73, 50, 37, 32,
    255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
    255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74,
    66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
    255, 248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150,
    144, 138, 133, 127, 121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69,
    65, 61, 57, 54, 50, 47, 44, 41, 38, 35, 32, 29, 27, 25, 22, 20,
    18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4
};
static const int8_t recursive_taps[5][8][7] = {
    {{-6,10,0,0,0,12,0}, {-5,2,10,0,0,9,0}, {-3,1,1,10,0,7,0}, {-3,1,1,2,10,5,0},
     {-4,6,0,0,0,2,12}, {-3,2,6,0,0,2,9}, {-3,2,2,6,0,2,7}, {-3,1,2,2,6,3,5}},
    {{-10,16,0,0,0,10,0}, {-6,0,16,0,0,6,0}, {-4,0,0,16,0,4,0}, {-2,0,0,0,16,2,0},
     {-10,16,0,0,0,0,10}, {-6,0,16,0,0,0,6}, {-4,0,0,16,0,0,4}, {-2,0,0,0,16,0,2}},
    {{-8,8,0,0,0,16,0}, {-8,0,8,0,0,16,0}, {-8,0,0,8,0,16,0}, {-8,0,0,0,8,16,0},
     {-4,4,0,0,0,0,16}, {-4,0,4,0,0,0,16}, {-4,0,0,4,0,0,16}, {-4,0,0,0,4,0,16}},
    {{-2,8,0,0,0,10,0}, {-1,3,8,0,0,6,0}, {-1,2,3,8,0,4,0}, {0,1,2,3,8,2,0},
     {-1,4,0,0,0,3,10}, {-1,3,4,0,0,4,6}, {-1,2,3,4,0,4,4}, {-1,2,2,3,4,3,3}},
    {{-12,14,0,0,0,14,0}, {-10,0,14,0,0,12,0}, {-9,0,0,14,0,11,0}, {-8,0,0,0,14,10,0},
     {-10,12,0,0,0,0,14}, {-9,1,12,0,0,0,12}, {-8,0,0,12,0,1,11}, {-7,0,0,1,12,1,9}}
};

static int intra_abs(int n) { return n < 0 ? -n : n; }

static int round_signed(int n, unsigned shift) {
    int magnitude = (intra_abs(n) + (1 << (shift - 1))) >> shift;
    return n < 0 ? -magnitude : magnitude;
}

typedef struct {
    unsigned above, left, above_right, below_left, smooth;
} Av1Edges;

static unsigned is_smooth(unsigned mode) {
    return mode >= AV1_SMOOTH && mode <= AV1_SMOOTH_H;
}

static Av1Edges edge_availability(const Av1IntraState *s, const Av1ReconTx *tx) {
    unsigned sub = tx->plane != 0;
    unsigned bx = s->block.col >> sub, by = s->block.row >> sub;
    unsigned tx_col = tx->x / 4, tx_row = tx->y / 4;
    unsigned col = tx_col - (s->sb_col >> sub) + 1;
    unsigned row = tx_row - (s->sb_row >> sub) + 1;
    unsigned above = by > (s->tile.row_start >> sub);
    unsigned left = bx > (s->tile.col_start >> sub);
    unsigned mode_stride = s->tile.mi_cols;
    const uint8_t *modes = s->modes[sub];
    unsigned smooth = 0;
    if (above) {
        unsigned r = s->block.row - 1, c = s->block.col;
        if (sub) {
            r -= s->block.row & 1;
            c |= 1;
        }
        smooth = is_smooth(modes[r * mode_stride + c]);
    }
    if (left) {
        unsigned r = s->block.row, c = s->block.col - 1;
        if (sub) {
            r |= 1;
            c -= s->block.col & 1;
        }
        smooth |= is_smooth(modes[r * mode_stride + c]);
    }
    Av1Edges edge = {
        above || tx_row > by,
        left || tx_col > bx,
        s->decoded[tx->plane][row - 1][col + tx->width / 4],
        s->decoded[tx->plane][row + tx->height / 4][col - 1],
        smooth
    };
    return edge;
}

static void reset_decoded(Av1IntraState *s) {
    av1_zero(s->decoded, sizeof(s->decoded));
    for (unsigned p = 0; p < 3; ++p) {
        unsigned sub = p != 0;
        unsigned side = s->tile.sb_size >> sub;
        unsigned w = (s->tile.col_end - s->sb_col) >> sub;
        unsigned h = (s->tile.row_end - s->sb_row) >> sub;
        for (unsigned i = 0; i <= av1_min(w, side); ++i) s->decoded[p][0][i] = 1;
        for (unsigned i = 0; i <= av1_min(h, side); ++i) s->decoded[p][i][0] = 1;
        if (w > side) s->decoded[p][0][side + 1] = 1;
    }
}

void av1_intra_tile(Av1IntraState *s, const Av1ReconTile *tile, uint8_t *picture) {
    s->tile = *tile;
    s->sb_row = s->sb_col = AV1_MI_CAPACITY;
    s->stride = (tile->mi_cols * 4 + 63) & ~63u;
    s->height = (tile->mi_rows * 4 + 63) & ~63u;
    unsigned luma = s->stride * s->height;
    s->frame[0] = picture;
    s->frame[1] = picture + luma;
    s->frame[2] = picture + luma + luma / 4;
}

void av1_intra_block(Av1IntraState *s, const Av1ReconBlock *block) {
    s->block = *block;
    s->block_is_inter = 0;
    ++s->counts.blocks;
    unsigned mask = ~(s->tile.sb_size - 1);
    unsigned sb_row = block->row & mask, sb_col = block->col & mask;
    if (sb_row != s->sb_row || sb_col != s->sb_col) {
        s->sb_row = sb_row;
        s->sb_col = sb_col;
        reset_decoded(s);
    }
    unsigned stride = s->tile.mi_cols;
    unsigned bottom = av1_min(block->row + block->height, s->tile.row_end);
    unsigned right = av1_min(block->col + block->width, s->tile.col_end);
    for (unsigned y = block->row; y < bottom; ++y) {
        for (unsigned x = block->col; x < right; ++x) {
            s->modes[0][y * stride + x] = block->mode[0];
            s->modes[1][y * stride + x] = block->mode[1];
        }
    }
}

void av1_intra_begin_inter(Av1IntraState *s, unsigned row, unsigned col, unsigned bw, unsigned bh) {
    s->block_is_inter = 1;
    ++s->counts.blocks;
    unsigned mask = ~(s->tile.sb_size - 1);
    unsigned sb_row = row & mask, sb_col = col & mask;
    if (sb_row != s->sb_row || sb_col != s->sb_col) {
        s->sb_row = sb_row;
        s->sb_col = sb_col;
        reset_decoded(s);
    }
    unsigned stride = s->tile.mi_cols;
    unsigned bottom = av1_min(row + bh, s->tile.row_end);
    unsigned right = av1_min(col + bw, s->tile.col_end);
    for (unsigned y = row; y < bottom; ++y) {
        for (unsigned x = col; x < right; ++x) {
            s->modes[0][y * stride + x] = AV1_DC;
            s->modes[1][y * stride + x] = AV1_DC;
        }
    }
}

void av1_intra_mark_decoded(Av1IntraState *s, unsigned plane, unsigned x, unsigned y, unsigned w, unsigned h) {
    unsigned sub = plane != 0;
    unsigned col = x / 4 - (s->sb_col >> sub) + 1;
    unsigned row = y / 4 - (s->sb_row >> sub) + 1;
    unsigned bw = av1_max(1, w / 4), bh = av1_max(1, h / 4);
    for (unsigned j = 0; j < bh; ++j)
        for (unsigned i = 0; i < bw; ++i)
            if (row + j < AV1_RECON_SB_BORDER && col + i < AV1_RECON_SB_BORDER)
                s->decoded[plane][row + j][col + i] = 1;
    if (!plane) {
        s->max_luma_x = x + w;
        s->max_luma_y = y + h;
    }
}

void av1_intra_palette(Av1IntraState *s, const Av1ReconPalette *map, const uint8_t *tokens) {
    unsigned chroma = map->chroma;
    s->palette_width[chroma] = map->width;
    s->palette_height[chroma] = map->height;
    for (unsigned i = 0; i < map->width * map->height; ++i) s->palette_map[chroma][i] = tokens[i];
}

static uint8_t dc_value(const uint8_t *above, const uint8_t *left, unsigned w, unsigned h,
                        Av1Edges edge) {
    unsigned count = 0, sum = 0;
    if (edge.above) {
        for (unsigned i = 0; i < w; ++i) sum += above[i];
        count += w;
    }
    if (edge.left) {
        for (unsigned i = 0; i < h; ++i) sum += left[i];
        count += h;
    }
    return count ? (uint8_t)((sum + count / 2) / count) : 128;
}

static uint8_t paeth(int top, int left, int corner) {
    int dl = intra_abs(top - corner), dt = intra_abs(left - corner);
    int dc = intra_abs(top + left - 2 * corner);
    return (uint8_t)(dl <= dt && dl <= dc ? left : dt <= dc ? top : corner);
}

static void smooth(uint8_t *pred, const uint8_t *above, const uint8_t *left,
                   unsigned w, unsigned h, unsigned mode) {
    const uint8_t *wx = smooth_weights + w - 4, *wy = smooth_weights + h - 4;
    const int right = above[w - 1], bottom = left[h - 1];
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            int v = wy[y] * ((int)above[x] - bottom) + 256 * bottom;
            int u = wx[x] * ((int)left[y] - right) + 256 * right;
            pred[y * w + x] = (uint8_t)(mode == AV1_SMOOTH ? (u + v + 256) >> 9 :
                ((mode == AV1_SMOOTH_V ? v : u) + 128) >> 8);
        }
    }
}

static void recursive(uint8_t *pred, const uint8_t *above, const uint8_t *left,
                      unsigned w, unsigned h, unsigned mode) {
    for (unsigned y = 0; y < h; y += 2) {
        for (unsigned x = 0; x < w; x += 4) {
            const uint8_t *top = y ? pred + (y - 1) * w : above;
            int p[7];
            p[0] = (y && !x) ? left[y - 1] : top[(int)x - 1];
            for (unsigned i = 0; i < 4; ++i) p[i + 1] = top[x + i];
            p[5] = x ? pred[y * w + x - 1] : left[y];
            p[6] = x ? pred[(y + 1) * w + x - 1] : left[y + 1];
            for (unsigned i = 0; i < 8; ++i) {
                int sum = 0;
                for (unsigned k = 0; k < 7; ++k) sum += recursive_taps[mode][i][k] * p[k];
                pred[(y + i / 4) * w + x + i % 4] = (uint8_t)av1_clip(round_signed(sum, 4), 0, 255);
            }
        }
    }
}

static unsigned edge_strength(unsigned extent, unsigned smooth_mode, unsigned d) {
    if (smooth_mode) {
        if (extent <= 8) return (d >= 40) + (d >= 64);
        if (extent <= 16) return (d >= 20) + (d >= 48);
        return extent > 24 || d >= 4 ? 3 : 0;
    }
    if (extent <= 8) return d >= 56;
    if (extent <= 16) return d >= 40;
    if (extent <= 24) return (d >= 8) + (d >= 16) + (d >= 32);
    if (extent <= 32) return 1 + (d >= 4) + (d >= 32);
    return 3;
}

static void filter_edge(uint8_t *samples, unsigned n, unsigned strength) {
    static const uint8_t taps[3][5] = {{0, 4, 8, 4, 0}, {0, 5, 6, 5, 0}, {2, 4, 4, 4, 2}};
    uint8_t original[129];
    for (unsigned i = 0; i < n; ++i) original[i] = samples[(int)i - 1];
    for (int i = 1; i < (int)n; ++i) {
        int sum = 0;
        for (int j = 0; j < 5; ++j) sum += taps[strength - 1][j] * original[av1_clip(i - 2 + j, 0, n - 1)];
        samples[i - 1] = (uint8_t)((sum + 8) >> 4);
    }
}

static void upsample_edge(uint8_t *samples, unsigned n) {
    uint8_t original[131];
    original[0] = samples[-1];
    for (unsigned i = 0; i <= n; ++i) original[i + 1] = samples[(int)i - 1];
    original[n + 2] = samples[n - 1];
    samples[-2] = original[0];
    for (int i = 0; i < (int)n; ++i) {
        int sum = 9 * (original[i + 1] + original[i + 2]) - original[i] - original[i + 3];
        samples[2 * i - 1] = (uint8_t)av1_clip((sum + 8) >> 4, 0, 255);
        samples[2 * i] = original[i + 2];
    }
}

static unsigned prepare_edge(Av1IntraState *s, uint8_t *samples, unsigned visible,
                             unsigned n, unsigned extra, unsigned extent,
                             unsigned usable, unsigned smooth_mode, unsigned d) {
    unsigned strength = usable ? edge_strength(extent, smooth_mode, d) : 0;
    if (strength) {
        filter_edge(samples, visible + extra + 1, strength);
        ++s->counts.filtered_edges;
    }
    unsigned up = d > 0 && d < 40 && extent <= (smooth_mode ? 8u : 16u);
    if (up) {
        upsample_edge(samples, n + extra);
        ++s->counts.upsampled_edges;
    }
    return up;
}

static uint8_t interpolate(const uint8_t *edge, int base, int index, unsigned up) {
    int weight = ((index * (1 << up)) >> 1) & 31;
    return (uint8_t)((edge[base] * (32 - weight) + edge[base + 1] * weight + 16) >> 5);
}

static void directional(Av1IntraState *s, const Av1ReconTx *tx, Av1Edges edge,
                        uint8_t *above, uint8_t *left, unsigned mode) {
    unsigned w = tx->width, h = tx->height, sub = tx->plane != 0;
    int delta = s->block.angle[sub], angle = mode_angle[mode] + delta * 3;
    s->counts.angles += delta != 0;
    if (angle == 90 || angle == 180) {
        for (unsigned y = 0; y < h; ++y)
            for (unsigned x = 0; x < w; ++x)
                s->prediction[y * w + x] = angle == 90 ? above[x] : left[y];
        return;
    }
    unsigned up_a = 0, up_l = 0;
    if (s->tile.intra_edge) {
        if (angle > 90 && angle < 180 && w + h >= 24)
            above[-1] = left[-1] = (uint8_t)((5 * left[0] + 6 * above[-1] + 5 * above[0] + 8) >> 4);
        unsigned pw = (4 * s->tile.mi_cols) >> sub, ph = (4 * s->tile.mi_rows) >> sub;
        if (angle < 180)
            up_a = prepare_edge(s, above, av1_min(w, pw - tx->x), w, angle < 90 ? h : 0,
                                w + h, edge.above, edge.smooth, intra_abs(angle - 90));
        if (angle > 90)
            up_l = prepare_edge(s, left, av1_min(h, ph - tx->y), h, angle > 180 ? w : 0,
                                w + h, edge.left, edge.smooth, intra_abs(angle - 180));
    }
    if (angle < 90) {
        int dx = derivative[angle];
        int last = (int)((w + h - 1) << up_a);
        for (unsigned y = 0; y < h; ++y) {
            int index = (int)(y + 1) * dx;
            for (unsigned x = 0; x < w; ++x) {
                int base = (index >> (6 - up_a)) + (int)(x << up_a);
                s->prediction[y * w + x] = base < last ? interpolate(above, base, index, up_a) : above[last];
            }
        }
    } else if (angle < 180) {
        int dx = derivative[180 - angle], dy = derivative[angle - 90];
        for (unsigned y = 0; y < h; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                int index = (int)(x * 64) - (int)(y + 1) * dx;
                int base = index >> (6 - up_a);
                if (base >= -(1 << up_a)) {
                    s->prediction[y * w + x] = interpolate(above, base, index, up_a);
                } else {
                    index = (int)(y * 64) - (int)(x + 1) * dy;
                    base = index >> (6 - up_l);
                    s->prediction[y * w + x] = interpolate(left, base, index, up_l);
                }
            }
        }
    } else {
        int dy = derivative[270 - angle];
        for (unsigned x = 0; x < w; ++x) {
            int index = (int)(x + 1) * dy;
            for (unsigned y = 0; y < h; ++y) {
                int base = (index >> (6 - up_l)) + (int)(y << up_l);
                s->prediction[y * w + x] = interpolate(left, base, index, up_l);
            }
        }
    }
}

static void chroma_from_luma(Av1IntraState *s, const Av1ReconTx *tx, uint8_t dc) {
    const int alpha = s->block.alpha[tx->plane - 1];
    const unsigned area = tx->width * tx->height;
    if (!alpha) {
        for (unsigned i = 0; i < area; ++i) s->prediction[i] = dc;
        return;
    }
    unsigned sum = 0, index = 0;
    for (unsigned y = 0; y < tx->height; ++y) {
        unsigned yy = av1_min(2 * (tx->y + y), s->max_luma_y - 2);
        const uint8_t *row = s->frame[0] + yy * s->stride;
        const uint8_t *next = row + s->stride;
        for (unsigned x = 0; x < tx->width; ++x) {
            unsigned xx = av1_min(2 * (tx->x + x), s->max_luma_x - 2);
            unsigned luma = 2u * (row[xx] + row[xx + 1] + next[xx] + next[xx + 1]);
            s->residual[index++] = (int32_t)luma;
            sum += luma;
        }
    }
    int mean = (int)((sum + area / 2) / area);
    for (unsigned i = 0; i < area; ++i) {
        int scaled = round_signed(alpha * (s->residual[i] - mean), 6);
        s->prediction[i] = (uint8_t)av1_clip(dc + scaled, 0, 255);
    }
}

static void predict(Av1IntraState *s, const Av1ReconTx *tx) {
    const unsigned p = tx->plane, sub = p != 0, w = tx->width, h = tx->height;
    if (s->block.palette_size[sub]) {
        unsigned bw = s->palette_width[sub], bh = s->palette_height[sub];
        unsigned x0 = tx->x - 4 * (s->block.col >> sub);
        unsigned y0 = tx->y - 4 * (s->block.row >> sub);
        const uint8_t *colors = s->block.colors[p];
        if (x0 + w <= bw && y0 + h <= bh) {
            for (unsigned y = 0; y < h; ++y) {
                const uint8_t *map = s->palette_map[sub] + (y0 + y) * bw + x0;
                uint8_t *dst = s->prediction + y * w;
                for (unsigned x = 0; x < w; ++x) dst[x] = colors[map[x]];
            }
        } else {
            for (unsigned y = 0; y < h; ++y) {
                const uint8_t *map = s->palette_map[sub] + av1_min(y0 + y, bh - 1) * bw;
                for (unsigned x = 0; x < w; ++x)
                    s->prediction[y * w + x] = colors[map[av1_min(x0 + x, bw - 1)]];
            }
        }
        ++s->counts.palette;
        return;
    }

    const Av1Edges edge = edge_availability(s, tx);
    const unsigned stride = s->stride >> sub;
    const unsigned x = tx->x, y = tx->y;
    const uint8_t *plane = s->frame[p];
    uint8_t above_storage[258], left_storage[258];
    uint8_t *above = above_storage + 2, *left = left_storage + 2;
    unsigned mode = s->block.mode[sub];
    int filter = sub ? -1 : s->block.filter;
    unsigned has_angle = mode > AV1_DC && mode <= AV1_D67;
    unsigned copy_above = has_angle ? w + h : w, copy_left = has_angle ? w + h : h;
    const unsigned pw = (s->tile.mi_cols * 4) >> sub, ph = (s->tile.mi_rows * 4) >> sub;
    const unsigned ax = av1_min(pw - 1, x + w * (1 + edge.above_right) - 1);
    const unsigned ly = av1_min(ph - 1, y + h * (1 + edge.below_left) - 1);
    const uint8_t *top_row = edge.above ? plane + (y - 1) * stride : NULL;
    unsigned top = edge.above ? top_row[x] : 127;
    unsigned side = edge.left ? plane[y * stride + x - 1] : 129;
    above[-1] = left[-1] = (uint8_t)(edge.above && edge.left ? top_row[x - 1] :
                                    edge.above ? top : edge.left ? side : 128);

    for (unsigned i = 0; i < copy_above; ++i)
        above[i] = (uint8_t)(edge.above ? top_row[av1_min(ax, x + i)] : edge.left ? side : 127);
    for (unsigned i = 0; i < copy_left; ++i)
        left[i] = (uint8_t)(edge.left ? plane[av1_min(ly, y + i) * stride + x - 1] : edge.above ? top : 129);

    ++s->counts.modes[mode];
    if (filter >= 0) {
        ++s->counts.recursive;
        recursive(s->prediction, above, left, w, h, (unsigned)filter);
    } else if (has_angle) {
        directional(s, tx, edge, above, left, mode);
    } else if (mode == AV1_DC || mode == AV1_CFL) {
        uint8_t dc = dc_value(above, left, w, h, edge);
        if (mode == AV1_CFL) chroma_from_luma(s, tx, dc);
        else for (unsigned i = 0; i < w * h; ++i) s->prediction[i] = dc;
    } else if (mode == AV1_PAETH) {
        for (unsigned j = 0; j < h; ++j)
            for (unsigned i = 0; i < w; ++i)
                s->prediction[j * w + i] = paeth(above[i], left[j], above[-1]);
    } else {
        smooth(s->prediction, above, left, w, h, mode);
    }
}

int av1_intra_reconstruct(Av1IntraState *s, const Av1ReconTx *tx, const uint32_t *sparse) {
    unsigned p = tx->plane, sub = p != 0, w = tx->width, h = tx->height;
    unsigned x = tx->x, y = tx->y;
    unsigned stride = s->stride >> sub;
    if (p > 2 || !w || !h || w > 64 || h > 64 || x + w > stride || y + h > (s->height >> sub))
        return 0;
    unsigned nnz = sparse ? tx->nnz : 0u;
    if (s->block_is_inter) {
        if (!nnz) return 1;
        const uint8_t *src = s->frame[p] + y * stride + x;
        for (unsigned j = 0; j < h; ++j) {
            av1_copy(s->prediction + j * w, src, w);
            src += stride;
        }
    } else {
        predict(s, tx);
    }
    if (nnz && !av1_itx_sparse(w, h, tx->type, tx->lossless, sparse, nnz, s->prediction, s->residual, s->prediction))
        return 0;
    uint8_t *dst = s->frame[p] + y * stride + x;
    for (unsigned j = 0; j < h; ++j) {
        av1_copy(dst, s->prediction + j * w, w);
        dst += stride;
    }
    if (!s->block_is_inter) av1_intra_mark_decoded(s, p, x, y, w, h);
    ++s->counts.transforms;
    return 1;
}

void av1_intra_predict_ii(Av1IntraState *s, unsigned plane, unsigned x, unsigned y,
                          unsigned w, unsigned h, unsigned ii_mode,
                          unsigned above_avail, unsigned left_avail, uint8_t *dst) {
    static const uint8_t ii_map[4] = {AV1_DC, AV1_PRED_V, AV1_PRED_H, AV1_SMOOTH};
    unsigned mode = ii_map[ii_mode & 3u];
    unsigned sub = plane != 0;
    unsigned stride = s->stride >> sub;
    const uint8_t *buf = s->frame[plane];
    uint8_t above_storage[66], left_storage[66];
    uint8_t *above = above_storage + 2, *left = left_storage + 2;
    const unsigned pw = (s->tile.mi_cols * 4) >> sub, ph = (s->tile.mi_rows * 4) >> sub;
    const unsigned ax = av1_min(pw - 1, x + w - 1);
    const unsigned ly = av1_min(ph - 1, y + h - 1);
    const uint8_t *top_row = above_avail ? buf + (y - 1) * stride : NULL;
    unsigned top = above_avail ? top_row[x] : 127;
    unsigned side = left_avail ? buf[y * stride + x - 1] : 129;
    for (unsigned i = 0; i < w; ++i)
        above[i] = (uint8_t)(above_avail ? top_row[av1_min(ax, x + i)] : left_avail ? side : 127);
    for (unsigned i = 0; i < h; ++i)
        left[i] = (uint8_t)(left_avail ? buf[av1_min(ly, y + i) * stride + x - 1] : above_avail ? top : 129);
    if (mode == AV1_DC) {
        Av1Edges edge = {above_avail, left_avail, 0, 0, 0};
        uint8_t dc = dc_value(above, left, w, h, edge);
        for (unsigned i = 0; i < w * h; ++i) dst[i] = dc;
    } else if (mode == AV1_PRED_V) {
        for (unsigned j = 0; j < h; ++j)
            for (unsigned i = 0; i < w; ++i) dst[j * w + i] = above[i];
    } else if (mode == AV1_PRED_H) {
        for (unsigned j = 0; j < h; ++j)
            for (unsigned i = 0; i < w; ++i) dst[j * w + i] = left[j];
    } else {
        smooth(dst, above, left, w, h, AV1_SMOOTH);
    }
}
