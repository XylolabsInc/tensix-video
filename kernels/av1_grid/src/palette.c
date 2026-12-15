// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "tile_internal.h"

static unsigned palette_cache(Tile *s, const Block *b, unsigned p, uint8_t *cache) {
    unsigned above = b->above && (b->row & 15) ? cell_index(s, b->row - 1, b->col) : AV1_MI_CELLS;
    unsigned left = b->left ? cell_index(s, b->row, b->col - 1) : AV1_MI_CELLS;
    unsigned counts[2] = {above < AV1_MI_CELLS ? s->state->palette_size[p][above] : 0u,
                          left < AV1_MI_CELLS ? s->state->palette_size[p][left] : 0u};
    unsigned n = 0, a = 0, l = 0;
    while (a < counts[0] || l < counts[1]) {
        unsigned ac = a < counts[0] ? s->state->palette_color[p][above][a] : 256;
        unsigned lc = l < counts[1] ? s->state->palette_color[p][left][l] : 256;
        unsigned next = av1_min(ac, lc);
        a += ac == next;
        l += lc == next;
        if (!n || cache[n - 1] != next) cache[n++] = (uint8_t)next;
    }
    return n;
}

static __attribute__((optimize("Os"), noinline)) void palette_colors(Tile *s, Block *b, unsigned p) {
    uint8_t cache[16], *color = b->color[p];
    unsigned n = palette_cache(s, b, p, cache), count = b->palette[p], i = 0;
    for (unsigned k = 0; k < n && i < count; ++k)
        if (literal(s, 1)) color[i++] = cache[k];
    if (i < count) color[i++] = (uint8_t)literal(s, 8);
    if (i < count) {
        unsigned bits = 5 + literal(s, 2);
        for (; i < count; ++i) {
            unsigned value = color[i - 1] + literal(s, bits) + (p == 0);
            color[i] = (uint8_t)av1_min(value, 255);
            unsigned range = 256 - color[i] - (p == 0);
            bits = av1_min(bits, range > 1 ? av1_log2(range - 1) + 1 : 0);
        }
    }
    for (i = 1; i < count; ++i) {
        uint8_t v = color[i];
        unsigned j = i;
        while (j && color[j - 1] > v) {
            color[j] = color[j - 1];
            --j;
        }
        color[j] = v;
    }
}

__attribute__((optimize("Os"), noinline)) void av1_read_palette(Tile *s, Block *b) {
    Av1ModeCdf *cdf = &s->cdf->mode;
    unsigned ctx = s->t->Mi_Width_Log2[b->size] + s->t->Mi_Height_Log2[b->size] - 2;
    if (b->mode.mode == 0) {
        unsigned left = b->left && s->state->palette_size[0][cell_index(s, b->row, b->col - 1)];
        unsigned above = b->above && s->state->palette_size[0][cell_index(s, b->row - 1, b->col)];
        if (symbol(s, cdf->Palette_Y_Mode[ctx][left + above], 2)) {
            b->palette[0] = 2 + symbol(s, cdf->Palette_Y_Size[ctx], 7);
            palette_colors(s, b, 0);
        }
    }
    if (b->chroma && b->mode.uv == 0 && symbol(s, cdf->Palette_Uv_Mode[b->palette[0] != 0], 2)) {
        b->palette[1] = 2 + symbol(s, cdf->Palette_Uv_Size[ctx], 7);
        palette_colors(s, b, 1);
        if (literal(s, 1)) {
            unsigned bits = 4 + literal(s, 2);
            b->palette_v[0] = (uint8_t)literal(s, 8);
            for (unsigned i = 1; i < b->palette[1]; ++i) {
                int delta = (int)literal(s, bits);
                if (delta && literal(s, 1)) delta = -delta;
                b->palette_v[i] = (uint8_t)(b->palette_v[i - 1] + delta);
            }
        } else {
            for (unsigned i = 0; i < b->palette[1]; ++i)
                b->palette_v[i] = (uint8_t)literal(s, 8);
        }
    }
}

static uint16_t *color_cdf(Av1ModeCdf *cdf, unsigned p, unsigned count, unsigned ctx) {
    switch (count) {
    case 2: return p ? cdf->Palette_Size_2_Uv_Color[ctx] : cdf->Palette_Size_2_Y_Color[ctx];
    case 3: return p ? cdf->Palette_Size_3_Uv_Color[ctx] : cdf->Palette_Size_3_Y_Color[ctx];
    case 4: return p ? cdf->Palette_Size_4_Uv_Color[ctx] : cdf->Palette_Size_4_Y_Color[ctx];
    case 5: return p ? cdf->Palette_Size_5_Uv_Color[ctx] : cdf->Palette_Size_5_Y_Color[ctx];
    case 6: return p ? cdf->Palette_Size_6_Uv_Color[ctx] : cdf->Palette_Size_6_Y_Color[ctx];
    case 7: return p ? cdf->Palette_Size_7_Uv_Color[ctx] : cdf->Palette_Size_7_Y_Color[ctx];
    default: return p ? cdf->Palette_Size_8_Uv_Color[ctx] : cdf->Palette_Size_8_Y_Color[ctx];
    }
}

static inline unsigned map_sym1(unsigned sym, unsigned a) {
    return sym == 0u ? a : (sym <= a ? sym - 1u : sym);
}

static inline unsigned map_sym2(unsigned sym, unsigned a, unsigned b) {
    if (sym == 0u) return a;
    if (sym == 1u) return b;
    unsigned col = sym - 2u;
    unsigned lo = a < b ? a : b;
    unsigned hi = a < b ? b : a;
    if (col >= lo) ++col;
    if (col >= hi) ++col;
    return col;
}

static inline unsigned map_sym3(unsigned sym, unsigned a, unsigned b, unsigned c) {
    if (sym == 0u) return a;
    if (sym == 1u) return b;
    if (sym == 2u) return c;
    unsigned col = sym - 3u;
    unsigned s0 = a, s1 = b, s2 = c, tmp;
    if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
    if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }
    if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
    if (col >= s0) ++col;
    if (col >= s1) ++col;
    if (col >= s2) ++col;
    return col;
}

void av1_read_palette_tokens(Tile *s, const Block *b) {
    if (!b->palette[0] && !b->palette[1]) return;
    uint8_t *map = s->state->palette_tokens;
    unsigned width = 4 * av1_min(b->bw, s->f->mi_cols - b->col);
    unsigned height = 4 * av1_min(b->bh, s->f->mi_rows - b->row);
    Av1ModeCdf *mcdf = &s->cdf->mode;
    const int8_t *pctx = s->t->Palette_Color_Context;
    for (unsigned p = 0; p < 2; ++p) {
        unsigned count = b->palette[p];
        if (!count) continue;
        unsigned w = p ? av1_max(4, width / 2) : width;
        unsigned h = p ? av1_max(4, height / 2) : height;
        uint16_t *cdfs[5];
        for (unsigned c = 0; c < 5; ++c) cdfs[c] = color_cdf(mcdf, p, count, c);
        uint16_t *cdf_h2 = cdfs[pctx[2]];
        uint16_t *cdf_h5 = cdfs[pctx[5]];
        uint16_t *cdf_h6 = cdfs[pctx[6]];
        uint16_t *cdf_h7 = cdfs[pctx[7]];
        uint16_t *cdf_h8 = cdfs[pctx[8]];

        map[0] = (uint8_t)literal_uniform(s, count);
        for (unsigned diag = 1; diag < w + h - 1 && s->e.bits.status == AV1_OK; ++diag) {
            int last = diag >= h ? (int)(diag - h + 1) : 0;
            int x = (int)av1_min(diag, w - 1);
            /* Top border pixel (y == 0) if present on this diagonal. */
            if (diag < w) {
                unsigned l = map[diag - 1];
                unsigned sym = av1_symbol(&s->e, cdf_h2, count);
                map[diag] = (uint8_t)map_sym1(sym, l);
                --x;
            }
            /* Interior pixels (x > 0 && y > 0): 5 exact cases, zero sorting! */
            int x_end = last > 0 ? last : 1;
            for (; x >= x_end && s->e.bits.status == AV1_OK; --x) {
                unsigned y = diag - (unsigned)x;
                unsigned pos = y * w + (unsigned)x;
                unsigned l = map[pos - 1];
                unsigned t = map[pos - w];
                unsigned tl = map[pos - w - 1];
                unsigned col;
                if (l == t) {
                    if (l == tl) {
                        col = map_sym1(av1_symbol(&s->e, cdf_h5, count), l);
                    } else {
                        col = map_sym2(av1_symbol(&s->e, cdf_h6, count), l, tl);
                    }
                } else if (l == tl) {
                    col = map_sym2(av1_symbol(&s->e, cdf_h7, count), l, t);
                } else if (t == tl) {
                    col = map_sym2(av1_symbol(&s->e, cdf_h7, count), t, l);
                } else {
                    unsigned a = l < t ? l : t;
                    unsigned bb = l < t ? t : l;
                    col = map_sym3(av1_symbol(&s->e, cdf_h8, count), a, bb, tl);
                }
                map[pos] = (uint8_t)col;
            }
            /* Left border pixel (x == 0, y == diag) if present on this diagonal. */
            if (last == 0 && s->e.bits.status == AV1_OK) {
                unsigned pos = diag * w;
                unsigned t = map[pos - w];
                unsigned sym = av1_symbol(&s->e, cdf_h2, count);
                map[pos] = (uint8_t)map_sym1(sym, t);
            }
        }
        if (s->state->reconstruct && s->e.bits.status == AV1_OK) {
            Av1ReconPalette record = {p, w, h};
            enum Av1Status status = s->state->reconstruct(s->state->recon_context, AV1_RECON_PALETTE, &record, map);
            if (status != AV1_OK) {
                fail(s, status);
                return;
            }
        }
    }
}
