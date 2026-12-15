// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "tile_internal.h"
#ifdef AV1_COLLECT_FILTERS
#include "loop_filter.h"
#endif

static unsigned tx_for(const Tile *s, unsigned w, unsigned h) {
    for (unsigned tx = 0; tx < 19; ++tx)
        if (txwidth(s, tx) == w && txheight(s, tx) == h) return tx;
    return TX_4X4;
}

static unsigned above_tx(Tile *s, const Block *b, unsigned row, unsigned col) {
    if (row == s->row0) return 16;
    const Av1Mi *up = cell(s, row - 1, col);
    if (row == b->row && up->inter && up->skip) return bwidth(s, up->block_size);
    return txwidth(s, up->tx_size);
}

static unsigned left_tx(Tile *s, const Block *b, unsigned row, unsigned col) {
    if (col == s->col0) return 16;
    const Av1Mi *left = cell(s, row, col - 1);
    if (col == b->col && left->inter && left->skip) return bheight(s, left->block_size);
    return txheight(s, left->tx_size);
}

static void mark_tx(Tile *s, unsigned row, unsigned col, unsigned w, unsigned h, unsigned size) {
    unsigned end_r = av1_min(row + h, s->row1), end_c = av1_min(col + w, s->col1);
    for (unsigned r = row; r < end_r; ++r)
        for (unsigned c = col; c < end_c; ++c) cell(s, r, c)->tx_size = (uint8_t)size;
}

static void var_tx(Tile *s, Block *b, unsigned r, unsigned c, unsigned tx, unsigned depth) {
    if (r >= s->row1 || c >= s->col1 || s->e.bits.status != AV1_OK) return;
    unsigned w = txwidth(s, tx), h = txheight(s, tx);
    unsigned split = 0;
    if (tx != TX_4X4 && depth < 2) {
        unsigned max_tx = s->t->Tx_Size_Sqr_Up[s->t->Max_Tx_Size_Rect[b->size]];
        unsigned ctx = (s->t->Tx_Size_Sqr_Up[tx] != max_tx) * 3 + (TX_64X64 - max_tx) * 6;
        ctx += (above_tx(s, b, r, c) < w) + (left_tx(s, b, r, c) < h);
        split = symbol(s, s->cdf->mode.Txfm_Split[ctx], 2);
    }
    if (!split) {
        mark_tx(s, r, c, w, h, tx);
        b->tx = tx;
        return;
    }
    unsigned sub = s->t->Split_Tx_Size[tx];
    for (unsigned y = 0; y < h; y += txheight(s, sub))
        for (unsigned x = 0; x < w; x += txwidth(s, sub))
            var_tx(s, b, r + y, c + x, sub, depth + 1);
}

static void read_tx_size(Tile *s, Block *b) {
    unsigned tx = s->t->Max_Tx_Size_Rect[b->size];
    if (b->lossless) {
        tx = TX_4X4;
    } else if (s->f->tx_mode == 2 && b->size != BLOCK_4X4) {
        unsigned w = txwidth(s, tx), h = txheight(s, tx);
        if (b->mode.inter && !b->mode.skip) {
            for (unsigned r = b->row; r < b->row + b->bh; r += h)
                for (unsigned c = b->col; c < b->col + b->bw; c += w) var_tx(s, b, r, c, tx, 0);
            return;
        }
        if (!b->mode.inter) {
            unsigned above = !b->above ? 0 : b->above->inter ? bwidth(s, b->above->block_size)
                             : above_tx(s, b, b->row, b->col);
            unsigned left = !b->left ? 0 : b->left->inter ? bheight(s, b->left->block_size)
                            : left_tx(s, b, b->row, b->col);
            unsigned ctx = (above >= w) + (left >= h);
            unsigned limit = s->t->Max_Tx_Depth[b->size];
            Av1ModeCdf *cdf = &s->cdf->mode;
            uint16_t *model = limit == 4 ? cdf->Tx_64x64[ctx] : limit == 3 ? cdf->Tx_32x32[ctx]
                            : limit == 2 ? cdf->Tx_16x16[ctx] : cdf->Tx_8x8[ctx];
            unsigned steps = symbol(s, model, 1 + av1_min(limit, 2));
            for (unsigned i = 0; i < steps; ++i) tx = s->t->Split_Tx_Size[tx];
        }
    }
    b->tx = tx;
    mark_tx(s, b->row, b->col, b->bw, b->bh, tx);
}

static void transform_tree(Tile *s, const Block *b, unsigned x, unsigned y, unsigned w, unsigned h) {
    if (x >= s->col1 || y >= s->row1 || s->e.bits.status != AV1_OK) return;
    unsigned tx = cell(s, y, x)->tx_size;
    if (w <= txwidth(s, tx) && h <= txheight(s, tx)) {
        av1_read_coeffs(s, b, 0, x, y, tx_for(s, w, h));
    } else {
        unsigned step_x = w >= h ? w / 2 : w, step_y = h >= w ? h / 2 : h;
        for (unsigned dy = 0; dy < h; dy += step_y)
            for (unsigned dx = 0; dx < w; dx += step_x)
                transform_tree(s, b, x + dx, y + dy, step_x, step_y);
    }
}

static void residual(Tile *s, const Block *b) {
    unsigned chunks_w = av1_max(1, b->bw / 16), chunks_h = av1_max(1, b->bh / 16);
    unsigned chunk_size = chunks_w > 1 || chunks_h > 1 ? BLOCK_64X64 : b->size;
    for (unsigned row = 0; row < chunks_h; ++row) {
        for (unsigned col = 0; col < chunks_w; ++col) {
            for (unsigned p = 0; p < 1u + b->chroma * 2; ++p) {
                unsigned uv = p > 0;
                unsigned x0 = (b->col + 16 * col) >> uv, y0 = (b->row + 16 * row) >> uv;
                unsigned size = plane_block(s, chunk_size, p);
                unsigned full = plane_block(s, b->size, p);
                if (size == BLOCK_INVALID || full == BLOCK_INVALID) {
                    fail(s, AV1_INVALID);
                    return;
                }
                unsigned w = bwidth(s, size), h = bheight(s, size);
                unsigned tx = b->lossless ? TX_4X4 : b->tx;
                if (p && !b->lossless) {
                    tx = s->t->Max_Tx_Size_Rect[full];
                    unsigned tw = av1_min(txwidth(s, tx), 8), th = av1_min(txheight(s, tx), 8);
                    tx = tx_for(s, tw, th);
                }
                if (!p && b->mode.inter && !b->lossless) {
                    transform_tree(s, b, x0, y0, w, h);
                } else {
                    for (unsigned y = y0; y < y0 + h && y < (s->row1 >> uv); y += txheight(s, tx)) {
                        for (unsigned x = x0; x < x0 + w && x < (s->col1 >> uv); x += txwidth(s, tx)) {
                            if (b->mode.skip) emit_intra_tx(s, b, p, x, y, tx, AV1_DCT_DCT, NULL, 0);
                            else av1_read_coeffs(s, b, p, x, y, tx);
                        }
                    }
                }
            }
        }
    }
}

static void reset_coeffs(Tile *s, const Block *b) {
    for (unsigned p = 0; p < 1u + b->chroma * 2; ++p) {
        unsigned uv = p != 0;
        unsigned x = b->col >> uv, y = b->row >> uv;
        unsigned w = av1_max(1, b->bw >> uv), h = av1_max(1, b->bh >> uv);
        for (unsigned i = x; i < x + w && i < (s->col1 >> uv); ++i)
            s->state->above_level[p][i] = s->state->above_dc[p][i] = 0;
        for (unsigned i = y; i < y + h && i < (s->row1 >> uv); ++i)
            s->state->left_level[p][i] = s->state->left_dc[p][i] = 0;
    }
}

static void block(Tile *s, unsigned row, unsigned col, unsigned size) {
    if (s->e.bits.status != AV1_OK || row >= s->row1 || col >= s->col1) return;
    if (size == BLOCK_INVALID) {
        fail(s, AV1_INVALID);
        return;
    }
    Block b;
    av1_zero(&b, sizeof(b));
    b.row = row;
    b.col = col;
    b.mode.block_size = (uint8_t)size;
    b.mode.ref[1] = REF_NONE;
    b.size = size;
    b.bw = bwidth(s, size);
    b.bh = bheight(s, size);
    b.chroma = !s->parser->seq.monochrome && (b.bw > 1 || (col & 1)) && (b.bh > 1 || (row & 1));
    b.above = row > s->row0 ? cell(s, row - 1, col) : NULL;
    b.left = col > s->col0 ? cell(s, row, col - 1) : NULL;
    b.filter_intra = -1;
    av1_read_modes(s, &b);
    if (s->e.bits.status != AV1_OK) return;
    if (s->state->reconstruct) {
        if (b.intrabc) {
            fail(s, AV1_UNSUPPORTED);
            return;
        }
        if (!b.mode.inter) {
            Av1ReconBlock record = {row, col, b.bw, b.bh,
                                    {b.mode.mode, b.mode.uv}, {(uint8_t)b.palette[0], (uint8_t)b.palette[1]},
                                    {{0}, {0}, {0}}, {b.angle[0], b.angle[1]},
                                    {b.alpha[0], b.alpha[1]}, (int8_t)b.filter_intra};
            for (unsigned j = 0; j < 8; ++j) {
                record.colors[0][j] = b.color[0][j];
                record.colors[1][j] = b.color[1][j];
                record.colors[2][j] = b.palette_v[j];
            }
            enum Av1Status status = s->state->reconstruct(s->state->recon_context, AV1_RECON_BLOCK, &record, NULL);
            if (status != AV1_OK) {
                fail(s, status);
                return;
            }
        }
    }
    av1_read_palette_tokens(s, &b);
    read_tx_size(s, &b);
    if (s->e.bits.status != AV1_OK) return;
    ++s->result->blocks;
    if (s->state->observe_mode) s->state->observe_mode(s->state->observer, row, col, &b.mode);
    unsigned r1 = av1_min(row + b.bh, s->row1), c1 = av1_min(col + b.bw, s->col1);
    unsigned mi_cols = s->f->mi_cols;
    unsigned has_pal = b.palette[0] | b.palette[1];
    for (unsigned r = row; r < r1; ++r) {
        unsigned base = r * mi_cols;
        Av1Mi *grow = s->state->grid + base;
        for (unsigned c = col; c < c1; ++c) {
            unsigned index = base + c;
            b.mode.tx_size = grow[c].tx_size;
            grow[c] = b.mode;
            s->state->palette_size[0][index] = (uint8_t)b.palette[0];
            s->state->palette_size[1][index] = (uint8_t)b.palette[1];
            if (has_pal) {
                for (unsigned j = 0; j < b.palette[0]; ++j)
                    s->state->palette_color[0][index][j] = b.color[0][j];
                for (unsigned j = 0; j < b.palette[1]; ++j)
                    s->state->palette_color[1][index][j] = b.color[1][j];
            }
        }
    }
    if (s->state->reconstruct && b.mode.inter) {
        Av1ReconInter irec;
        av1_build_inter_record(s, &b, &irec);
        enum Av1Status status = s->state->reconstruct(s->state->recon_context, AV1_RECON_INTER, &irec, NULL);
        if (status != AV1_OK) {
            fail(s, status);
            return;
        }
    }
    if (b.mode.skip) reset_coeffs(s, &b);
    if (!b.mode.skip || (s->state->reconstruct && !b.mode.inter)) residual(s, &b);
}

static unsigned partition_type(Tile *s, unsigned r, unsigned c, unsigned size, unsigned rows, unsigned cols) {
    unsigned n = s->t->Mi_Width_Log2[size];
    if (!n) return PART_NONE;
    if (!rows && !cols) return PART_SPLIT;
    unsigned top = r > s->row0 && s->t->Mi_Width_Log2[cell(s, r - 1, c)->block_size] < n;
    unsigned left = c > s->col0 && s->t->Mi_Height_Log2[cell(s, r, c - 1)->block_size] < n;
    unsigned ctx = 2 * left + top;
    Av1ModeCdf *m = &s->cdf->mode;
    uint16_t *cdf = n == 1 ? m->Partition_W8[ctx] : n == 2 ? m->Partition_W16[ctx]
                  : n == 3 ? m->Partition_W32[ctx] : n == 4 ? m->Partition_W64[ctx] : m->Partition_W128[ctx];
    if (rows && cols) return symbol(s, cdf, n == 1 ? 4 : n == 5 ? 8 : 10);
    unsigned probability = 0;
    unsigned mask = cols ? (1u << PART_VERT) | (1u << PART_SPLIT) | (1u << PART_HORZ_A) |
                           (1u << PART_VERT_A) | (1u << PART_VERT_B)
                         : (1u << PART_HORZ) | (1u << PART_SPLIT) | (1u << PART_HORZ_A) |
                           (1u << PART_HORZ_B) | (1u << PART_VERT_A);
    if (n < 5) mask |= 1u << (cols ? PART_VERT_4 : PART_HORZ_4);
    for (unsigned i = 1; i < 10; ++i)
        if ((mask >> i) & 1) probability += cdf[i] - cdf[i - 1];
    uint16_t edge[3] = {(uint16_t)(32768 - probability), 32768, 0};
    return symbol(s, edge, 2) ? PART_SPLIT : cols ? PART_HORZ : PART_VERT;
}

static void partition(Tile *s, unsigned r, unsigned c, unsigned size) {
    if (r >= s->row1 || c >= s->col1 || s->e.bits.status != AV1_OK) return;
    unsigned half = bwidth(s, size) / 2;
    unsigned rows = r + half < s->row1, cols = c + half < s->col1;
    unsigned part = partition_type(s, r, c, size, rows, cols);
    unsigned sub = s->t->Partition_Subsize[part][size], square = s->t->Partition_Subsize[PART_SPLIT][size];
    switch (part) {
    case PART_NONE:
        block(s, r, c, sub);
        break;
    case PART_HORZ:
    case PART_VERT:
        block(s, r, c, sub);
        block(s, r + (part == PART_HORZ ? half : 0), c + (part == PART_VERT ? half : 0), sub);
        break;
    case PART_SPLIT:
        if (square == BLOCK_INVALID) {
            fail(s, AV1_INVALID);
            return;
        }
        partition(s, r, c, square);
        partition(s, r, c + half, square);
        partition(s, r + half, c, square);
        partition(s, r + half, c + half, square);
        break;
    case PART_HORZ_A:
        block(s, r, c, square);
        block(s, r, c + half, square);
        block(s, r + half, c, sub);
        break;
    case PART_HORZ_B:
        block(s, r, c, sub);
        block(s, r + half, c, square);
        block(s, r + half, c + half, square);
        break;
    case PART_VERT_A:
        block(s, r, c, square);
        block(s, r + half, c, square);
        block(s, r, c + half, sub);
        break;
    case PART_VERT_B:
        block(s, r, c, sub);
        block(s, r, c + half, square);
        block(s, r + half, c + half, square);
        break;
    default:
        for (unsigned i = 0; i < 4; ++i) {
            unsigned offset = i * (half / 2);
            block(s, r + (part == PART_HORZ_4 ? offset : 0),
                     c + (part == PART_VERT_4 ? offset : 0), sub);
        }
    }
}

static int restoration_ref(Tile *s, int lo, int hi, unsigned k, int ref) {
    unsigned n = (unsigned)(hi - lo + 1), code = 0;
    for (unsigned i = 0; ; ++i) {
        unsigned bits = i ? k + i - 1 : k;
        unsigned span = 1u << bits;
        if (n <= code + 3 * span) {
            code += literal_uniform(s, n - code);
            break;
        }
        if (!literal(s, 1)) {
            code += literal(s, bits);
            break;
        }
        code += span;
    }
    unsigned center = (unsigned)(ref - lo);
    unsigned reflect = 2 * center > n;
    if (reflect) center = n - 1 - center;
    unsigned value = code > 2 * center ? code : code & 1 ? center - (code + 1) / 2 : center + code / 2;
    return lo + (int)(reflect ? n - 1 - value : value);
}

static void lr_unit(Tile *s, unsigned p, unsigned row, unsigned col) {
    Av1ModeCdf *cdf = &s->cdf->mode;
    unsigned kind = s->f->lr_type[p];
    if (kind == AV1_RESTORE_SWITCHABLE) kind = symbol(s, cdf->Restoration_Type, 3);
    else if (!symbol(s, kind == AV1_RESTORE_WIENER ? cdf->Use_Wiener : cdf->Use_Sgrproj, 2))
        kind = AV1_RESTORE_NONE;
    unsigned set = 0;
    if (kind == AV1_RESTORE_WIENER) {
        for (unsigned axis = 0; axis < 2; ++axis) {
            for (unsigned i = p != 0; i < 3; ++i) {
                int *ref = &s->wiener[p][axis][i];
                *ref = restoration_ref(s, s->t->Wiener_Taps_Min[i], s->t->Wiener_Taps_Max[i],
                                       (unsigned)s->t->Wiener_Taps_K[i], *ref);
            }
        }
    } else if (kind == AV1_RESTORE_SGRPROJ) {
        set = literal(s, 4);
        for (unsigned i = 0; i < 2; ++i) {
            int lo = s->t->Sgrproj_Xqd_Min[i], hi = s->t->Sgrproj_Xqd_Max[i];
            s->sgr[p][i] = s->t->Sgr_Params[set][2*i] ?
                restoration_ref(s, lo, hi, 4, s->sgr[p][i]) :
                i == 0 ? 0 : av1_clip(128 - s->sgr[p][0], lo, hi);
        }
    }
#ifdef AV1_COLLECT_FILTERS
    if (s->state->filters) {
        Av1FilterUnit *unit = &s->state->filters->lr[p][row][col];
        unit->type = (uint8_t)kind;
        unit->sgr_set = (uint8_t)set;
        for (unsigned i = 0; i < 2; ++i) {
            unit->sgr[i] = (int8_t)s->sgr[p][i];
            if (p) unit->wiener[i][0] = 0;
            for (unsigned j = p != 0; j < 3; ++j) unit->wiener[i][j] = (int8_t)s->wiener[p][i][j];
        }
    }
#else
    (void)row;
    (void)col;
#endif
}

static void restoration(Tile *s, unsigned row, unsigned col) {
    for (unsigned p = 0; p < 3; ++p) {
        if (!s->f->lr_type[p]) continue;
        unsigned sub = p != 0, unit = s->f->lr_size[p], factor = 4u >> sub;
        unsigned width = (s->f->upscaled_width + sub) >> sub, height = (s->f->height + sub) >> sub;
        unsigned cols = av1_max(1, (width + unit / 2) / unit);
        unsigned rows = av1_max(1, (height + unit / 2) / unit);
        unsigned den = unit * 8, num = factor * s->f->superres_denom;
        unsigned r0 = (row * factor + unit - 1) / unit, c0 = (col * num + den - 1) / den;
        unsigned r1 = av1_min(rows, ((row + s->sb) * factor + unit - 1) / unit);
        unsigned c1 = av1_min(cols, ((col + s->sb) * num + den - 1) / den);
        for (unsigned r = r0; r < r1; ++r)
            for (unsigned c = c0; c < c1; ++c) lr_unit(s, p, r, c);
    }
}

#ifdef AV1_COLLECT_FILTERS
static uint8_t filter_dimensions(unsigned width, unsigned height) {
    return (uint8_t)(av1_log2(width) | (av1_log2(height) << 3));
}

static void save_filter_cells(Tile *s) {
    const Av1Tables *t = s->t;
    const Av1Frame *f = s->f;
    unsigned mi_cols = f->mi_cols;
    for (unsigned r = s->row0; r < s->row1; ++r) {
        unsigned base = r * mi_cols;
        const Av1Mi *grow = s->state->grid + base;
        Av1FilterCell *drow = s->state->filters->mi + base;
        for (unsigned c = s->col0; c < s->col1; ++c) {
            const Av1Mi *mode = &grow[c];
            unsigned size = mode->block_size, tx = mode->tx_size;
            unsigned uv_size = t->Subsampled_Size[size][1][1];
            if (uv_size == BLOCK_INVALID) uv_size = BLOCK_4X4;
            unsigned uv_tx = f->lossless[mode->segment] ? TX_4X4 : t->Max_Tx_Size_Rect[uv_size];
            Av1FilterCell *dst = &drow[c];
            dst->block[0] = (uint8_t)(t->Mi_Width_Log2[size] | (t->Mi_Height_Log2[size] << 3));
            dst->block[1] = (uint8_t)(t->Mi_Width_Log2[uv_size] | (t->Mi_Height_Log2[uv_size] << 3));
            unsigned tw = t->Tx_Width[tx] >> 2, th = t->Tx_Height[tx] >> 2;
            dst->tx[0] = (uint8_t)(av1_log2(tw) | (av1_log2(th) << 3));
            unsigned utw = t->Tx_Width[uv_tx] >> 2, uth = t->Tx_Height[uv_tx] >> 2;
            if (utw > 8u) utw = 8u;
            if (uth > 8u) uth = 8u;
            dst->tx[1] = (uint8_t)(av1_log2(utw) | (av1_log2(uth) << 3));
            dst->segment_ref = (uint8_t)(mode->segment | (mode->ref[0] << 3));
            unsigned motion = mode->mode >= MODE_NEAREST && mode->mode != MODE_GLOBAL && mode->mode != MODE_GLOBALGLOBAL;
            dst->flags = (uint8_t)((mode->skip ? AV1_FILTER_SKIP : 0) | (motion ? AV1_FILTER_MOTION_MODE : 0));
        }
    }
}
#endif

static uint8_t alloc_cdf_slot(const Av1TileState *state, unsigned keep_mask) {
    unsigned used = keep_mask;
    for (unsigned i = 0; i < 8; ++i) {
        if (state->reference_valid[i]) used |= (1u << state->ref_cdf_idx[i]);
    }
    for (uint8_t idx = 0; idx < 11; ++idx) {
        if (!(used & (1u << idx))) return idx;
    }
    return 10;
}

static void initial_cdfs(Tile *s, Av1Cdfs *dst) {
    Av1TileState *state = s->state;
    if (s->f->primary < 7) {
        unsigned slot = s->f->refs[s->f->primary];
        if (!valid_reference(s, slot)) {
            fail(s, AV1_INVALID);
            return;
        }
        av1_copy(dst, &state->cdf_pool[state->ref_cdf_idx[slot]], sizeof(*dst));
        uint16_t *w = (uint16_t *)dst;
        size_t n16 = sizeof(*dst) / sizeof(uint16_t);
        for (size_t i = 0; i + 1 < n16; ++i)
            if (w[i] == 32768u) w[++i] = 0;
        return;
    }
    av1_copy(&dst->mode, state->mode_defaults, sizeof(dst->mode));
    unsigned q = (s->f->q > 20) + (s->f->q > 60) + (s->f->q > 120);
    const Av1CoeffDefaults *d = state->coeff_defaults;
    for (unsigned k = 0; k < 4; ++k)
        for (unsigned i = 0; i < 5; ++i) dst->delta_lf[k][i] = dst->mode.Delta_Lf[i];
#define COPY_FIELD(field) av1_copy(&dst->coeff.field, &d->field[q], sizeof(dst->coeff.field))
    COPY_FIELD(Txb_Skip);
    COPY_FIELD(Eob_Pt_16);
    COPY_FIELD(Eob_Pt_32);
    COPY_FIELD(Eob_Pt_64);
    COPY_FIELD(Eob_Pt_128);
    COPY_FIELD(Eob_Pt_256);
    COPY_FIELD(Eob_Pt_512);
    COPY_FIELD(Eob_Pt_1024);
    COPY_FIELD(Eob_Extra);
    COPY_FIELD(Dc_Sign);
    COPY_FIELD(Coeff_Base_Eob);
    COPY_FIELD(Coeff_Base);
    COPY_FIELD(Coeff_Br);
#undef COPY_FIELD
    for (unsigned i = 0; i < 2; ++i) {
        for (unsigned v = 0; v < 5; ++v) dst->mv_joint[i][v] = dst->mode.Mv_Joint[v];
        for (unsigned j = 0; j < 2; ++j) {
            for (unsigned v = 0; v < 12; ++v) dst->mv_class[i][j][v] = dst->mode.Mv_Class[j][v];
            for (unsigned v = 0; v < 5; ++v) {
                dst->mv_fr[i][j][v] = dst->mode.Mv_Fr[j][v];
                for (unsigned c = 0; c < 2; ++c)
                    dst->mv_class0_fr[i][j][c][v] = dst->mode.Mv_Class0_Fr[j][c][v];
            }
            for (unsigned v = 0; v < 3; ++v) {
                dst->mv_class0_bit[i][j][v] = dst->mode.Mv_Class0_Bit[v];
                dst->mv_sign[i][j][v] = dst->mode.Mv_Sign[v];
                dst->mv_hp[i][j][v] = dst->mode.Mv_Hp[v];
                dst->mv_class0_hp[i][j][v] = dst->mode.Mv_Class0_Hp[v];
                for (unsigned bit = 0; bit < 10; ++bit)
                    dst->mv_bit[i][j][bit][v] = dst->mode.Mv_Bit[bit][v];
            }
        }
    }
}

enum Av1Status av1_decode_tile(void *context, const Av1Parser *parser, unsigned index,
                             const uint8_t *data, size_t length, Av1FrameResult *result) {
    Av1TileState *state = (Av1TileState *)context;
    const Av1Frame *f = &parser->frame;
    if (f->mi_rows > AV1_MI_CAPACITY || f->mi_cols > AV1_MI_CAPACITY) return AV1_CAPACITY;
#ifdef AV1_COLLECT_FILTERS
    if (state->filters && f->upscaled_width > AV1_FILTER_SIDE) return AV1_CAPACITY;
#endif
    Tile s;
    av1_zero(&s, sizeof(s));
    s.state = state;
    s.parser = parser;
    s.f = f;
    s.t = state->tables;
    s.result = result;
    s.sb = parser->seq.sb128 ? 32 : 16;
    unsigned tile_r = index / f->tile_cols, tile_c = index % f->tile_cols;
    s.row0 = f->row_start[tile_r];
    s.row1 = f->row_start[tile_r + 1];
    s.col0 = f->col_start[tile_c];
    s.col1 = f->col_start[tile_c + 1];
    s.q = f->q;
    if (state->reconstruct) {
        Av1ReconTile record = {f->width, f->height, f->mi_cols, f->mi_rows, s.row0, s.row1,
                               s.col0, s.col1, s.sb, parser->seq.intra_edge, parser->seq.monochrome};
        enum Av1Status status = state->reconstruct(state->recon_context, AV1_RECON_TILE, &record, NULL);
        if (status != AV1_OK) return status;
    }
    av1_entropy_init(&s.e, data, length, !f->disable_cdf);
    const unsigned single_tile_inplace = (f->tile_cols * f->tile_rows == 1u) && !f->disable_end_cdf;
    if (!index) {
        state->initial_idx = alloc_cdf_slot(state, 0u);
        state->saved_idx = state->initial_idx;
        initial_cdfs(&s, &state->cdf_pool[state->initial_idx]);
        av1_zero(state->grid, (size_t)f->mi_rows * f->mi_cols * sizeof(state->grid[0]));
        if (f->ref_mvs) av1_project_motion(&s);
    }
    if (s.e.bits.status != AV1_OK) return s.e.bits.status;
    if (single_tile_inplace) {
        state->active_idx = state->initial_idx;
    } else {
        unsigned keep = (1u << state->initial_idx) | (1u << state->saved_idx);
        state->active_idx = alloc_cdf_slot(state, keep);
        av1_copy(&state->cdf_pool[state->active_idx], &state->cdf_pool[state->initial_idx], sizeof(Av1Cdfs));
    }
    s.cdf = &state->cdf_pool[state->active_idx];
    av1_zero(state->above_level, sizeof(state->above_level));
    av1_zero(state->above_dc, sizeof(state->above_dc));
    for (unsigned p = 0; p < 3; ++p) {
        for (unsigned axis = 0; axis < 2; ++axis) {
            s.sgr[p][axis] = s.t->Sgrproj_Xqd_Mid[axis];
            for (unsigned i = 0; i < 3; ++i) s.wiener[p][axis][i] = s.t->Wiener_Taps_Mid[i];
        }
    }
    unsigned size = parser->seq.sb128 ? BLOCK_128X128 : BLOCK_64X64;
    for (unsigned r = s.row0; r < s.row1 && s.e.bits.status == AV1_OK; r += s.sb) {
        av1_zero(state->left_level, sizeof(state->left_level));
        av1_zero(state->left_dc, sizeof(state->left_dc));
        for (unsigned c = s.col0; c < s.col1 && s.e.bits.status == AV1_OK; c += s.sb) {
            s.sb_row = r;
            s.sb_col = c;
            s.deltas = f->delta_q;
            for (unsigned i = 0; i < 2; ++i) s.cdef[i][0] = s.cdef[i][1] = 255;
            if (state->reconstruct) {
                Av1ReconSb sb_rec = {(uint16_t)index, (uint16_t)(r / s.sb), (uint16_t)(c / s.sb), 0};
                enum Av1Status status = state->reconstruct(state->recon_context, AV1_RECON_SB, &sb_rec, NULL);
                if (status != AV1_OK) return status;
            }
            restoration(&s, r, c);
            partition(&s, r, c, size);
#ifdef AV1_COLLECT_FILTERS
            if (state->filters) {
                for (unsigned y = 0; y < s.sb / 16 && r + 16 * y < s.row1; ++y) {
                    for (unsigned x = 0; x < s.sb / 16 && c + 16 * x < s.col1; ++x) {
                        Av1FilterSb64 *dst = &state->filters->sb64[r / 16 + y][c / 16 + x];
                        dst->cdef = s.cdef[y][x];
                        for (unsigned i = 0; i < 4; ++i) dst->delta[i] = (int8_t)s.lf[i];
                    }
                }
            }
#endif
        }
    }
    enum Av1Status error = av1_entropy_finish(&s.e);
    result->symbols += s.e.symbols;
    if (error != AV1_OK) return error;
#ifdef AV1_COLLECT_FILTERS
    if (state->filters) save_filter_cells(&s);
#endif
    if (!f->disable_end_cdf && index == f->context_tile) state->saved_idx = state->active_idx;
    return AV1_OK;
}

enum Av1Status av1_finish_tiles(void *context, const Av1Parser *parser) {
    Av1TileState *state = (Av1TileState *)context;
    const Av1Frame *f = &parser->frame;
    unsigned from = f->existing_index;
    if (f->existing && (!parser->ref[from].valid || !state->reference_valid[from])) return AV1_INVALID;

    Tile s;
    s.state = state;
    s.parser = parser;
    s.f = f;
    unsigned rows = f->existing ? state->ref_rows[from] : f->mi_rows;
    unsigned cols = f->existing ? state->ref_cols[from] : f->mi_cols;
    uint8_t src_cdf = f->existing ? state->ref_cdf_idx[from]
                                  : (f->disable_end_cdf ? state->initial_idx : state->saved_idx);
    int first_refreshed = -1;
    size_t seg_bytes = (size_t)rows * cols;
    size_t mot_bytes = (size_t)(rows / 2) * (cols / 2) * sizeof(Av1Motion);
    for (unsigned i = 0; i < 8; ++i) {
        if (!(f->refresh & (1u << i))) {
            state->reference_valid[i] &= parser->ref[i].valid;
            continue;
        }
        state->reference_valid[i] = 1;
        if (f->existing && i == from) continue;
        state->ref_rows[i] = (uint16_t)rows;
        state->ref_cols[i] = (uint16_t)cols;
        state->ref_cdf_idx[i] = src_cdf;
        if (f->existing) {
            for (unsigned k = 0; k < 8; ++k) state->ref_hints[i][k] = state->ref_hints[from][k];
            av1_copy(state->segmap[i], state->segmap[from], seg_bytes);
            av1_copy(state->ref_motion[i], state->ref_motion[from], mot_bytes);
        } else if (first_refreshed < 0) {
            first_refreshed = (int)i;
            av1_save_motion(&s, i);
            for (size_t k = 0; k < seg_bytes; ++k) state->segmap[i][k] = state->grid[k].segment;
        } else {
            for (unsigned k = 0; k < 8; ++k) state->ref_hints[i][k] = state->ref_hints[first_refreshed][k];
            av1_copy(state->segmap[i], state->segmap[first_refreshed], seg_bytes);
            av1_copy(state->ref_motion[i], state->ref_motion[first_refreshed], mot_bytes);
        }
    }
    return AV1_OK;
}
