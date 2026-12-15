// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "bits.h"

/* Sequence and uncompressed frame headers (sections 5.5 and 5.9). */
void av1_read_sequence(Av1Bits *b, Av1Sequence *s) {
    av1_zero(s, sizeof(*s));
    unsigned profile = av1_bits(b, 3);
    if (profile != 0) {
        b->status = AV1_UNSUPPORTED;
        return;
    }
    s->still = av1_bits(b, 1);
    s->reduced = av1_bits(b, 1);
    if (s->reduced) {
        if (!s->still) {
            b->status = AV1_INVALID;
            return;
        }
        s->op_count = 1;
        av1_bits(b, 5);
    } else {
        unsigned model = 0, delay_bits = 0;
        if (av1_bits(b, 1)) {
            av1_bits(b, 32);
            av1_bits(b, 32);
            s->equal_interval = av1_bits(b, 1);
            if (s->equal_interval) {
                unsigned zeroes = 0;
                while (av1_bits(b, 1) == 0 && b->status == AV1_OK && zeroes < 32) ++zeroes;
                if (zeroes < 32) av1_bits(b, zeroes);
            }
            model = av1_bits(b, 1);
            if (model) {
                delay_bits = av1_bits(b, 5) + 1;
                av1_bits(b, 32);
                s->removal_bits = av1_bits(b, 5) + 1;
                s->presentation_bits = av1_bits(b, 5) + 1;
            }
        }
        unsigned display_delay = av1_bits(b, 1);
        s->op_count = av1_bits(b, 5) + 1;
        for (unsigned i = 0; i < s->op_count; ++i) {
            s->op_idc[i] = av1_bits(b, 12);
            if (av1_bits(b, 5) > 7) av1_bits(b, 1);
            if (model && (s->model[i] = av1_bits(b, 1))) {
                av1_bits(b, delay_bits);
                av1_bits(b, delay_bits);
                av1_bits(b, 1);
            }
            if (display_delay && av1_bits(b, 1)) av1_bits(b, 4);
        }
    }
    s->width_bits = av1_bits(b, 4) + 1;
    s->height_bits = av1_bits(b, 4) + 1;
    s->max_width = av1_bits(b, s->width_bits) + 1;
    s->max_height = av1_bits(b, s->height_bits) + 1;
    if (!s->reduced && av1_bits(b, 1)) {
        s->delta_id_bits = av1_bits(b, 4) + 2;
        s->frame_id_bits = av1_bits(b, 3) + s->delta_id_bits + 1;
        if (s->frame_id_bits > 16) {
            b->status = AV1_INVALID;
            return;
        }
    }
    s->sb128 = av1_bits(b, 1);
    s->filter_intra = av1_bits(b, 1);
    s->intra_edge = av1_bits(b, 1);
    /* Reduced headers infer SELECT_SCREEN_CONTENT_TOOLS and SELECT_INTEGER_MV. */
    s->screen = s->integer_mv = 2;
    if (!s->reduced) {
        s->interintra = av1_bits(b, 1);
        s->masked = av1_bits(b, 1);
        s->warped = av1_bits(b, 1);
        s->dual_filter = av1_bits(b, 1);
        unsigned use_hint = av1_bits(b, 1);
        if (use_hint) {
            s->joint = av1_bits(b, 1);
            s->ref_mvs = av1_bits(b, 1);
        }
        if (!av1_bits(b, 1)) s->screen = av1_bits(b, 1);
        if (s->screen && !av1_bits(b, 1)) s->integer_mv = av1_bits(b, 1);
        if (use_hint) s->hint_bits = av1_bits(b, 3) + 1;
    }
    s->superres = av1_bits(b, 1);
    s->cdef = av1_bits(b, 1);
    s->restoration = av1_bits(b, 1);
    if (av1_bits(b, 1)) {
        b->status = AV1_UNSUPPORTED;
        return;
    }
    s->monochrome = av1_bits(b, 1);
    unsigned primaries = 2, transfer = 2, matrix = 2;
    if (av1_bits(b, 1)) {
        primaries = av1_bits(b, 8);
        transfer = av1_bits(b, 8);
        matrix = av1_bits(b, 8);
    }
    if (!s->monochrome && primaries == 1 && transfer == 13 && matrix == 0) {
        b->status = AV1_UNSUPPORTED;
        return;
    }
    s->identity_matrix = matrix == 0;
    av1_bits(b, 1); /* Color range. */
    if (!s->monochrome) {
        av1_bits(b, 2); /* Chroma sample position for 4:2:0. */
        s->separate_uv_q = av1_bits(b, 1);
    }
    s->grain = av1_bits(b, 1);
}

static int hint_distance(const Av1Sequence *s, unsigned a, unsigned b) {
    if (!s->hint_bits) return 0;
    unsigned sign = 1u << (s->hint_bits - 1);
    unsigned delta = a - b;
    return (int)(delta & (sign - 1)) - (int)(delta & sign);
}

static int pick_ref(const int *dist, unsigned used, int backward, int latest) {
    int best = -1;
    for (unsigned i = 0; i < 8; ++i) {
        if ((used & (1u << i)) || (dist[i] >= 0) != backward) continue;
        if (best < 0 || (latest ? dist[i] >= dist[best] : dist[i] < dist[best])) best = (int)i;
    }
    return best;
}

static void short_refs(Av1Parser *p, unsigned last, unsigned golden) {
    Av1Frame *f = &p->frame;
    int dist[8], earliest = 0;
    for (unsigned i = 0; i < 8; ++i) {
        dist[i] = hint_distance(&p->seq, p->ref[i].order_hint, f->order_hint);
        if (dist[i] < dist[earliest]) earliest = (int)i;
    }
    for (unsigned i = 0; i < 7; ++i) f->refs[i] = 255;
    f->refs[0] = (uint8_t)last;
    f->refs[3] = (uint8_t)golden;
    unsigned used = (1u << last) | (1u << golden);
    const uint8_t backward_slots[3] = {6, 4, 5};
    for (unsigned i = 0; i < 3; ++i) {
        int ref = pick_ref(dist, used, 1, i == 0);
        if (ref >= 0) {
            f->refs[backward_slots[i]] = (uint8_t)ref;
            used |= 1u << ref;
        }
    }
    for (unsigned i = 0; i < 7; ++i) {
        if (f->refs[i] != 255) continue;
        int ref = pick_ref(dist, used, 0, 1);
        if (ref >= 0) used |= 1u << ref;
        f->refs[i] = (uint8_t)(ref < 0 ? earliest : ref);
    }
}

static void dimensions(Av1Bits *b, Av1Parser *p, unsigned override, unsigned intra) {
    Av1Frame *f = &p->frame;
    const Av1Sequence *s = &p->seq;
    const Av1Ref *from = NULL;
    if (override && !intra && !f->resilient) {
        for (unsigned i = 0; i < 7; ++i) {
            if (av1_bits(b, 1)) {
                from = &p->ref[f->refs[i]];
                break;
            }
        }
    }
    if (from) {
        f->upscaled_width = from->upscaled_width;
        f->height = from->height;
        f->render_width = from->render_width;
        f->render_height = from->render_height;
    } else {
        f->upscaled_width = override ? av1_bits(b, s->width_bits) + 1 : s->max_width;
        f->height = override ? av1_bits(b, s->height_bits) + 1 : s->max_height;
    }
    unsigned denominator = 8;
    if (s->superres && av1_bits(b, 1)) denominator = av1_bits(b, 3) + 9;
    f->superres_denom = (uint8_t)denominator;
    f->width = (f->upscaled_width * 8 + denominator / 2) / denominator;
    f->mi_cols = (uint16_t)(2 * ((f->width + 7) >> 3));
    f->mi_rows = (uint16_t)(2 * ((f->height + 7) >> 3));
    if (!from) {
        if (av1_bits(b, 1)) {
            f->render_width = av1_bits(b, 16) + 1;
            f->render_height = av1_bits(b, 16) + 1;
        } else {
            f->render_width = f->upscaled_width;
            f->render_height = f->height;
        }
    }
    if (!f->width || !f->height) b->status = AV1_INVALID;
}

static unsigned tile_log(unsigned unit, unsigned limit) {
    unsigned k = 0;
    while ((unit << k) < limit) ++k;
    return k;
}

static unsigned tile_starts(Av1Bits *b, uint16_t *starts, unsigned end, unsigned shift,
                            unsigned count, unsigned max_span, unsigned uniform, unsigned *widest) {
    unsigned i = 0, sb = 0;
    for (; sb < count && i < 64; ++i) {
        starts[i] = (uint16_t)(sb << shift);
        unsigned span = uniform ? max_span : av1_ns(b, av1_min(max_span, count - sb)) + 1;
        if (span > *widest) *widest = span;
        sb += span;
    }
    starts[i] = (uint16_t)end;
    if (sb < count) b->status = AV1_INVALID;
    return i;
}

static void tiles(Av1Bits *b, Av1Frame *f, const Av1Sequence *s) {
    unsigned shift = s->sb128 ? 5 : 4;
    unsigned sb = 1u << shift;
    unsigned cols = (f->mi_cols + sb - 1) >> shift;
    unsigned rows = (f->mi_rows + sb - 1) >> shift;
    unsigned max_width = 4096u >> (shift + 2);
    unsigned max_area = (4096u * 2304u) >> (2 * (shift + 2));
    unsigned min_cols = tile_log(max_width, cols);
    unsigned min_total = av1_max(min_cols, tile_log(max_area, cols * rows));
    unsigned uniform = av1_bits(b, 1), widest = 0, ignored = 0;
    if (uniform) {
        f->log_cols = (uint8_t)min_cols;
        unsigned max_cols = tile_log(1, av1_min(cols, 64));
        while (f->log_cols < max_cols && av1_bits(b, 1)) ++f->log_cols;
        unsigned width = (cols + (1u << f->log_cols) - 1) >> f->log_cols;
        f->tile_cols = (uint8_t)tile_starts(b, f->col_start, f->mi_cols, shift, cols, width, 1, &widest);
        f->log_rows = (uint8_t)(min_total > f->log_cols ? min_total - f->log_cols : 0);
        unsigned max_rows = tile_log(1, av1_min(rows, 64));
        while (f->log_rows < max_rows && av1_bits(b, 1)) ++f->log_rows;
        unsigned height = (rows + (1u << f->log_rows) - 1) >> f->log_rows;
        f->tile_rows = (uint8_t)tile_starts(b, f->row_start, f->mi_rows, shift, rows, height, 1, &ignored);
    } else {
        f->tile_cols = (uint8_t)tile_starts(b, f->col_start, f->mi_cols, shift, cols, max_width, 0, &widest);
        unsigned area = min_total ? (rows * cols) >> (min_total + 1) : rows * cols;
        unsigned height = av1_max(area / widest, 1);
        f->tile_rows = (uint8_t)tile_starts(b, f->row_start, f->mi_rows, shift, rows, height, 0, &ignored);
        f->log_cols = (uint8_t)tile_log(1, f->tile_cols);
        f->log_rows = (uint8_t)tile_log(1, f->tile_rows);
    }
    if (f->log_cols + f->log_rows) {
        f->context_tile = (uint16_t)av1_bits(b, f->log_cols + f->log_rows);
        f->tile_size_bytes = av1_bits(b, 2) + 1;
    }
}

static int delta_q(Av1Bits *b) {
    return av1_bits(b, 1) ? av1_signed(b, 7) : 0;
}

static void quantization(Av1Bits *b, Av1Frame *f, const Av1Sequence *s) {
    f->q = av1_bits(b, 8);
    f->dc[0] = (int8_t)delta_q(b);
    if (!s->monochrome) {
        unsigned separate = s->separate_uv_q && av1_bits(b, 1);
        f->dc[1] = (int8_t)delta_q(b);
        f->ac[1] = (int8_t)delta_q(b);
        f->dc[2] = separate ? (int8_t)delta_q(b) : f->dc[1];
        f->ac[2] = separate ? (int8_t)delta_q(b) : f->ac[1];
    }
    f->using_qmatrix = av1_bits(b, 1);
    if (f->using_qmatrix) {
        /* Section 5.9.12 transmits qm_u even for monochrome. */
        f->qm[0] = av1_bits(b, 4);
        f->qm[1] = av1_bits(b, 4);
        f->qm[2] = s->separate_uv_q ? av1_bits(b, 4) : f->qm[1];
    }
}

static void segmentation(Av1Bits *b, Av1Frame *f, const Av1Ref *primary) {
    static const uint8_t widths[8] = {8, 6, 6, 6, 6, 3, 0, 0};
    static const uint8_t limits[8] = {255, 63, 63, 63, 63, 7, 0, 0};
    f->segmented = av1_bits(b, 1);
    if (!f->segmented) return;
    f->update_map = !primary || av1_bits(b, 1);
    f->temporal_map = primary && f->update_map && av1_bits(b, 1);
    if (!primary || av1_bits(b, 1)) {
        for (unsigned seg = 0; seg < 8; ++seg) {
            for (unsigned feature = 0; feature < 8; ++feature) {
                if (!(f->segments.enabled[seg][feature] = av1_bits(b, 1))) continue;
                int limit = limits[feature];
                int value = feature < 5 ? av1_signed(b, widths[feature] + 1)
                                        : (int)av1_bits(b, widths[feature]);
                f->segments.value[seg][feature] = (int16_t)av1_clip(value, -limit, limit);
            }
        }
    } else {
        f->segments = primary->segments;
    }
    for (unsigned seg = 0; seg < 8; ++seg) {
        for (unsigned feature = 0; feature < 8; ++feature) {
            if (f->segments.enabled[seg][feature]) {
                f->last_seg = (uint8_t)seg;
                f->seg_preskip |= feature >= 5;
            }
        }
    }
}

static void filters(Av1Bits *b, Av1Frame *f, const Av1Sequence *s, const Av1Ref *primary) {
    const int8_t ref_delta[8] = {1, 0, 0, 0, -1, 0, -1, -1};
    for (unsigned i = 0; i < 8; ++i) f->lf.ref_delta[i] = ref_delta[i];
    if (!f->coded_lossless && !f->intrabc) {
        if (primary) {
            for (unsigned i = 0; i < 8; ++i) f->lf.ref_delta[i] = primary->lf.ref_delta[i];
            for (unsigned i = 0; i < 2; ++i) f->lf.mode_delta[i] = primary->lf.mode_delta[i];
        }
        f->lf.level[0] = av1_bits(b, 6);
        f->lf.level[1] = av1_bits(b, 6);
        if (!s->monochrome && (f->lf.level[0] || f->lf.level[1])) {
            f->lf.level[2] = av1_bits(b, 6);
            f->lf.level[3] = av1_bits(b, 6);
        }
        f->lf.sharpness = av1_bits(b, 3);
        f->lf.delta_enabled = av1_bits(b, 1);
        if (f->lf.delta_enabled && av1_bits(b, 1)) {
            for (unsigned i = 0; i < 8; ++i)
                if (av1_bits(b, 1)) f->lf.ref_delta[i] = (int8_t)av1_signed(b, 7);
            for (unsigned i = 0; i < 2; ++i)
                if (av1_bits(b, 1)) f->lf.mode_delta[i] = (int8_t)av1_signed(b, 7);
        }
    }
    f->damping = 3;
    if (s->cdef && !f->coded_lossless && !f->intrabc) {
        f->damping += av1_bits(b, 2);
        f->cdef_bits = av1_bits(b, 2);
        for (unsigned i = 0; i < (1u << f->cdef_bits); ++i) {
            for (unsigned k = 0; k < (s->monochrome ? 1u : 2u); ++k) {
                f->cdef_pri[k][i] = av1_bits(b, 4);
                unsigned strength = av1_bits(b, 2);
                f->cdef_sec[k][i] = (uint8_t)(strength + (strength == 3));
            }
        }
    }
    if (s->restoration && !f->all_lossless && !f->intrabc) {
        static const uint8_t order[4] = {AV1_RESTORE_NONE, AV1_RESTORE_SWITCHABLE,
                                       AV1_RESTORE_WIENER, AV1_RESTORE_SGRPROJ};
        for (unsigned i = 0; i < (s->monochrome ? 1u : 3u); ++i)
            f->lr_type[i] = order[av1_bits(b, 2)];
        unsigned chroma = f->lr_type[1] || f->lr_type[2];
        if (f->lr_type[0] || chroma) {
            unsigned shift = av1_bits(b, 1);
            if (s->sb128) ++shift;
            else if (shift) shift += av1_bits(b, 1);
            f->lr_size[0] = (uint16_t)(64u << shift);
            unsigned uv_shift = chroma && av1_bits(b, 1);
            f->lr_size[1] = f->lr_size[2] = f->lr_size[0] >> uv_shift;
        }
    }
}

static void skip_parameters(Av1Bits *b, Av1Parser *p) {
    Av1Frame *f = &p->frame;
    if (!f->ref_select || !p->seq.hint_bits) return;
    int distance[7];
    int forward = -1, backward = -1;
    for (unsigned i = 0; i < 7; ++i) {
        distance[i] = hint_distance(&p->seq, p->ref[f->refs[i]].order_hint, f->order_hint);
        if (distance[i] < 0 && (forward < 0 || distance[i] > distance[forward])) forward = (int)i;
        if (distance[i] > 0 && (backward < 0 || distance[i] < distance[backward])) backward = (int)i;
    }
    if (forward < 0) return;
    if (backward < 0) {
        for (unsigned i = 0; i < 7; ++i) {
            int earlier = hint_distance(&p->seq, p->ref[f->refs[i]].order_hint,
                                        p->ref[f->refs[forward]].order_hint);
            if (earlier < 0 && (backward < 0 ||
                hint_distance(&p->seq, p->ref[f->refs[i]].order_hint,
                              p->ref[f->refs[backward]].order_hint) > 0))
                backward = (int)i;
        }
    }
    if (backward < 0) return;
    f->skip_mode = av1_bits(b, 1);
    f->skip_refs[0] = (uint8_t)(1 + av1_min((unsigned)forward, (unsigned)backward));
    f->skip_refs[1] = (uint8_t)(1 + av1_max((unsigned)forward, (unsigned)backward));
}

static unsigned subexp(Av1Bits *b, unsigned n) {
    unsigned consumed = 0;
    for (unsigned k = 3; ; ++k) {
        unsigned span = 1u << k;
        if (n <= consumed + 3 * span) return consumed + av1_ns(b, n - consumed);
        if (!av1_bits(b, 1)) return consumed + av1_bits(b, k);
        consumed += span;
        if (consumed == 8) --k; /* First two groups both have width three. */
    }
}

static unsigned recenter(unsigned ref, unsigned code) {
    if (code > 2 * ref) return code;
    return code & 1 ? ref - ((code + 1) >> 1) : ref + (code >> 1);
}

static void global_param(Av1Bits *b, Av1Frame *f, const Av1Ref *primary,
                         unsigned ref, unsigned index) {
    unsigned type = f->gm_type[ref];
    unsigned precision = 15, magnitude = 12;
    if (index < 2) {
        precision = type == 1 ? 3u - !f->high_precision : 6u;
        magnitude = type == 1 ? 9u - !f->high_precision : 12u;
    }
    unsigned shift = 16 - precision;
    unsigned diagonal = index == 2 || index == 5;
    int bias = diagonal ? 65536 : 0;
    int max = 1 << magnitude;
    int previous = primary ? primary->gm[ref][index] : bias;
    unsigned center = (unsigned)(((previous - bias) >> shift) + max);
    unsigned n = (unsigned)(max * 2 + 1), code = subexp(b, n);
    unsigned value = 2 * center <= n ? recenter(center, code)
                                      : n - 1 - recenter(n - 1 - center, code);
    f->gm[ref][index] = ((int)value - max) * (1 << shift) + bias;
}

static void global_motion(Av1Bits *b, Av1Frame *f, const Av1Ref *primary, unsigned intra) {
    for (unsigned i = 0; i < 7; ++i) {
        f->gm[i][2] = f->gm[i][5] = 65536;
        if (intra || !av1_bits(b, 1)) continue;
        unsigned type = av1_bits(b, 1) ? 2 : av1_bits(b, 1) ? 1 : 3;
        f->gm_type[i] = (uint8_t)type;
        if (type >= 2) {
            global_param(b, f, primary, i, 2);
            global_param(b, f, primary, i, 3);
            if (type == 3) {
                global_param(b, f, primary, i, 4);
                global_param(b, f, primary, i, 5);
            } else {
                f->gm[i][4] = -f->gm[i][3];
                f->gm[i][5] = f->gm[i][2];
            }
        }
        global_param(b, f, primary, i, 0);
        global_param(b, f, primary, i, 1);
    }
}

static void grain_points(Av1Bits *b, Av1Grain *g, unsigned plane) {
    g->points[plane] = av1_bits(b, 4);
    if (g->points[plane] > (plane ? 10 : 14)) {
        b->status = AV1_INVALID;
        return;
    }
    for (unsigned i = 0; i < g->points[plane]; ++i) {
        g->point[plane][i][0] = av1_bits(b, 8);
        g->point[plane][i][1] = av1_bits(b, 8);
    }
}

static void film_grain(Av1Bits *b, Av1Parser *p) {
    Av1Frame *f = &p->frame;
    Av1Grain *g = &f->grain;
    if (!p->seq.grain || !(f->show || f->showable) || !av1_bits(b, 1)) return;
    g->apply = 1;
    g->seed = (uint16_t)av1_bits(b, 16);
    if (f->type == AV1_INTER && !av1_bits(b, 1)) {
        unsigned index = av1_bits(b, 3);
        uint16_t seed = g->seed;
        *g = p->ref[index].grain;
        g->seed = seed;
        if (!p->ref[index].valid) b->status = AV1_INVALID;
        return;
    }
    grain_points(b, g, 0);
    if (!p->seq.monochrome) g->scaling_from_luma = av1_bits(b, 1);
    if (!p->seq.monochrome && g->points[0] && !g->scaling_from_luma) {
        grain_points(b, g, 1);
        grain_points(b, g, 2);
    }
    g->scaling = av1_bits(b, 2) + 8;
    g->lag = av1_bits(b, 2);
    unsigned luma = 2u * g->lag * (g->lag + 1u);
    for (unsigned plane = 0; plane < 3; ++plane) {
        if (g->points[plane] || (plane && g->scaling_from_luma)) {
            unsigned n = luma + (plane && g->points[0]);
            for (unsigned i = 0; i < n; ++i)
                g->ar[plane][i] = (int16_t)((int)av1_bits(b, 8) - 128);
        }
    }
    g->ar_shift = av1_bits(b, 2) + 6;
    g->scale_shift = av1_bits(b, 2);
    for (unsigned c = 0; c < 2; ++c) {
        if (g->points[c + 1]) {
            g->mult[c] = av1_bits(b, 8);
            g->luma_mult[c] = av1_bits(b, 8);
            g->offset[c] = (uint16_t)av1_bits(b, 9);
        }
    }
    g->overlap = av1_bits(b, 1);
    g->restricted = av1_bits(b, 1);
}

void av1_read_frame_header(Av1Bits *b, Av1Parser *p, unsigned temporal, unsigned spatial) {
    const Av1Sequence *s = &p->seq;
    Av1Frame *f = &p->frame;
    av1_zero(f, sizeof(*f));
    f->show = 1;
    if (!s->reduced) {
        f->existing = av1_bits(b, 1);
        if (f->existing) {
            f->existing_index = av1_bits(b, 3);
            const Av1Ref *ref = &p->ref[f->existing_index];
            if (!s->equal_interval) av1_bits(b, s->presentation_bits);
            unsigned id = av1_bits(b, s->frame_id_bits);
            if (b->status != AV1_OK) return;
            if (!ref->valid || !ref->showable || (s->frame_id_bits && id != ref->id)) {
                b->status = AV1_INVALID;
                return;
            }
            f->type = ref->type;
            f->refresh = ref->type == AV1_KEY ? 255 : 0;
            f->id = ref->id;
            f->order_hint = ref->order_hint;
            f->width = f->upscaled_width = ref->upscaled_width;
            f->height = ref->height;
            f->render_width = ref->render_width;
            f->render_height = ref->render_height;
            f->grain = ref->grain;
            return;
        }
        f->type = av1_bits(b, 2);
        f->show = av1_bits(b, 1);
        if (f->show && !s->equal_interval) av1_bits(b, s->presentation_bits);
        f->showable = f->show ? f->type != AV1_KEY : av1_bits(b, 1);
    }
    unsigned intra = f->type == AV1_KEY || f->type == AV1_INTRA_ONLY;
    f->resilient = f->type == AV1_SWITCH || (f->type == AV1_KEY && f->show) || av1_bits(b, 1);
    if (f->type == AV1_KEY && f->show) {
        for (unsigned i = 0; i < 8; ++i) p->ref[i].valid = p->ref[i].order_hint = 0;
    }
    f->disable_cdf = av1_bits(b, 1);
    f->screen = s->screen == 2 ? av1_bits(b, 1) : s->screen;
    if (f->screen) f->integer_mv = s->integer_mv == 2 ? av1_bits(b, 1) : s->integer_mv;
    if (intra) f->integer_mv = 1;
    f->id = (uint16_t)av1_bits(b, s->frame_id_bits);
    if (s->frame_id_bits) {
        unsigned mask = (1u << s->frame_id_bits) - 1;
        unsigned limit = 1u << s->delta_id_bits;
        for (unsigned i = 0; i < 8; ++i)
            if (((f->id - p->ref[i].id) & mask) > limit) p->ref[i].valid = 0;
    }
    unsigned override = f->type == AV1_SWITCH || (!s->reduced && av1_bits(b, 1));
    f->order_hint = av1_bits(b, s->hint_bits);
    f->primary = intra || f->resilient ? 7 : av1_bits(b, 3);
    if (s->removal_bits && av1_bits(b, 1)) {
        for (unsigned i = 0; i < s->op_count; ++i) {
            unsigned idc = s->op_idc[i];
            if (s->model[i] && (!idc || ((idc >> temporal) & (idc >> (spatial + 8)) & 1)))
                av1_bits(b, s->removal_bits);
        }
    }
    f->refresh = f->type == AV1_SWITCH || (f->type == AV1_KEY && f->show) ? 255 : av1_bits(b, 8);
    if (f->type == AV1_INTRA_ONLY && f->refresh == 255) {
        b->status = AV1_INVALID;
        return;
    }
    if ((!intra || f->refresh != 255) && f->resilient && s->hint_bits) {
        for (unsigned i = 0; i < 8; ++i) {
            unsigned hint = av1_bits(b, s->hint_bits);
            if (hint != p->ref[i].order_hint) p->ref[i].valid = 0;
        }
    }
    if (!intra) {
        unsigned abbreviated = s->hint_bits && av1_bits(b, 1);
        if (abbreviated) {
            unsigned last = av1_bits(b, 3);
            unsigned golden = av1_bits(b, 3);
            short_refs(p, last, golden);
        }
        for (unsigned i = 0; i < 7; ++i) {
            if (!abbreviated) f->refs[i] = av1_bits(b, 3);
            const Av1Ref *r = &p->ref[f->refs[i]];
            unsigned delta = av1_bits(b, s->delta_id_bits) + 1;
            unsigned mask = (1u << s->frame_id_bits) - 1;
            if (b->status == AV1_OK && (!r->valid || (s->frame_id_bits && r->id != ((f->id - delta) & mask))))
                b->status = AV1_INVALID;
        }
    }
    dimensions(b, p, override, intra);
    if (b->status != AV1_OK) return;
    if (intra) {
        if (f->screen && f->width == f->upscaled_width) f->intrabc = av1_bits(b, 1);
    } else {
        f->high_precision = !f->integer_mv && av1_bits(b, 1);
        f->filter = av1_bits(b, 1) ? 4 : av1_bits(b, 2);
        f->motion_switchable = av1_bits(b, 1);
        f->ref_mvs = !f->resilient && s->ref_mvs && av1_bits(b, 1);
    }
    f->disable_end_cdf = s->reduced || f->disable_cdf || av1_bits(b, 1);
    const Av1Ref *primary = f->primary < 7 ? &p->ref[f->refs[f->primary]] : NULL;
    tiles(b, f, s);
    quantization(b, f, s);
    segmentation(b, f, primary);
    f->delta_q = f->q && av1_bits(b, 1);
    if (f->delta_q) {
        f->delta_q_res = av1_bits(b, 2);
        f->delta_lf = !f->intrabc && av1_bits(b, 1);
        if (f->delta_lf) {
            f->delta_lf_res = av1_bits(b, 2);
            f->delta_lf_multi = av1_bits(b, 1);
        }
    }
    f->coded_lossless = 1;
    unsigned zero_deltas = !(f->dc[0] || f->dc[1] || f->ac[1] || f->dc[2] || f->ac[2]);
    for (unsigned seg = 0; seg < 8; ++seg) {
        int q = f->q + f->segments.value[seg][0];
        f->lossless[seg] = q <= 0 && zero_deltas;
        f->coded_lossless &= f->lossless[seg];
    }
    f->all_lossless = f->coded_lossless && f->width == f->upscaled_width;
    filters(b, f, s, primary);
    f->tx_mode = f->coded_lossless ? 0 : 1 + av1_bits(b, 1);
    f->ref_select = !intra && av1_bits(b, 1);
    skip_parameters(b, p);
    f->warped = !intra && !f->resilient && s->warped && av1_bits(b, 1);
    f->reduced_tx = av1_bits(b, 1);
    global_motion(b, f, primary, intra);
    film_grain(b, p);
}
