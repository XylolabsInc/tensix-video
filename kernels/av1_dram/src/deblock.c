// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "filter_samples.h"

static unsigned deblock_level(const Av1FilterFrame *metadata, unsigned row, unsigned col,
                              unsigned index) {
    const Av1Frame *frame = &metadata->frame;
    const Av1FilterCell cell_value = filter_cell(row * frame->mi_cols + col, false);
    const Av1FilterCell *cell = &cell_value;
    unsigned segment = cell->segment_ref & 7;
    unsigned reference = cell->segment_ref >> 3;
    unsigned delta_index = frame->delta_lf_multi ? index : 0;
    int delta = filter_sb(row / 16, col / 16, false).delta[delta_index];
    int level = av1_clip(frame->lf.level[index] + delta, 0, 63);
    if (frame->segments.enabled[segment][1 + index])
        level = av1_clip(level + frame->segments.value[segment][1 + index], 0, 63);
    if (frame->lf.delta_enabled) {
        int correction = frame->lf.ref_delta[reference];
        if (reference > 0) correction += frame->lf.mode_delta[!!(cell->flags & AV1_FILTER_MOTION_MODE)];
        level = av1_clip(level + correction * (1 << (level >> 5)), 0, 63);
    }
    return (unsigned)level;
}

static void deblock_narrow(Pixels edge, int step, const uint8_t *samples, unsigned hev) {
    int correction = hev ? av1_clip(samples[-2] - samples[1], -128, 127) : 0;
    correction = av1_clip(correction + 3 * (samples[0] - samples[-1]), -128, 127);
    int right = av1_clip(correction + 4, -128, 127) >> 3;
    int left = av1_clip(correction + 3, -128, 127) >> 3;
    edge[0] = (uint8_t)av1_clip(samples[0] - right, 0, 255);
    edge[-step] = (uint8_t)av1_clip(samples[-1] + left, 0, 255);
    if (!hev) {
        int outer = filter_round(right, 1);
        edge[step] = (uint8_t)av1_clip(samples[1] - outer, 0, 255);
        edge[-2 * step] = (uint8_t)av1_clip(samples[-2] + outer, 0, 255);
    }
}

static void deblock_wide(Pixels edge, int step, const uint8_t *samples, int radius,
                         unsigned shift, int extra) {
    int box_sum = 0;
    for (int k = -2 * radius; k <= 0; ++k) box_sum += samples[av1_clip(k, -radius - 1, radius)];
    for (int k = -radius; k < radius; ++k) {
        int sum = box_sum + samples[k];
        if (extra) sum += samples[k - 1] + samples[k + 1];
        edge[k * step] = (uint8_t)filter_round(sum, shift);
        box_sum += samples[av1_clip(k + radius + 1, -radius - 1, radius)] -
                   samples[av1_clip(k - radius, -radius - 1, radius)];
    }
}

static void deblock_sample(Pixels edge, int step, unsigned span, unsigned level,
                           unsigned limit, unsigned chroma, Av1LoopCounts *counts) {
    uint8_t buffer[14];
    uint8_t *samples = buffer + 7;
    unsigned depth = span == 4 ? 2 : chroma ? 3 : 4;
    for (unsigned i = 0; i < depth; ++i) {
        samples[-1 - (int)i] = edge[-(1 + (int)i) * step];
        samples[i] = edge[(int)i * step];
    }
    if (2 * filter_abs(samples[-1] - samples[0]) + filter_abs(samples[-2] - samples[1]) / 2 >
        2 * (level + 2) + limit) return;
    for (unsigned i = 1; i < depth; ++i) {
        if (filter_abs(samples[-1 - (int)i] - samples[-(int)i]) > limit ||
            filter_abs(samples[i] - samples[i - 1]) > limit) return;
    }
    unsigned flat = span > 4;
    for (unsigned i = 1; flat && i < depth; ++i)
        flat = filter_abs(samples[-1 - (int)i] - samples[-1]) <= 1 &&
               filter_abs(samples[i] - samples[0]) <= 1;
    if (!flat) {
        unsigned hev = filter_abs(samples[-2] - samples[-1]) > (level >> 4) ||
                       filter_abs(samples[1] - samples[0]) > (level >> 4);
        deblock_narrow(edge, step, samples, hev);
        ++counts->deblock_samples[0];
        return;
    }
    unsigned outer_flat = span == 16;
    for (int i = 4; outer_flat && i < 7; ++i) {
        samples[-1 - i] = edge[-(1 + i) * step];
        samples[i] = edge[i * step];
        outer_flat = filter_abs(samples[-1 - i] - samples[-1]) <= 1 &&
                     filter_abs(samples[i] - samples[0]) <= 1;
    }
    if (outer_flat) deblock_wide(edge, step, samples, 6, 4, 1);
    else deblock_wide(edge, step, samples, chroma ? 2 : 3, 3, (int)chroma);
    ++counts->deblock_samples[outer_flat ? 3 : chroma ? 1 : 2];
}

static unsigned dimension(unsigned packed, unsigned horizontal_edge) {
    return 4u << ((packed >> (3 * horizontal_edge)) & 7);
}

static void deblock_edge(const Av1FilterFrame *metadata, Pixels plane, unsigned stride,
                         unsigned p, unsigned sub, unsigned pass, unsigned y, unsigned x,
                         unsigned sharp, unsigned sharp_shift, Av1LoopCounts *counts) {
    const Av1Frame *frame = &metadata->frame;
    unsigned edge = (pass ? y : x) >> sub;
    if (!edge) return;
    unsigned row = y / 4 + sub, col = x / 4 + sub;
    const Av1FilterCell cell_value = filter_cell(row * frame->mi_cols + col, false);
    const Av1FilterCell *cell = &cell_value;
    unsigned tx = dimension(cell->tx[sub], pass);
    if (edge & (tx - 1)) return;
    unsigned block = dimension(cell->block[sub], pass);
    if ((edge & (block - 1)) && (cell->flags & AV1_FILTER_SKIP) && (cell->segment_ref >> 3))
        return;
    unsigned py = row - (pass << sub), px = col - ((1 - pass) << sub);
    const Av1FilterCell previous_value = filter_cell(py * frame->mi_cols + px, false);
    const Av1FilterCell *previous = &previous_value;
    unsigned index = sub ? p + 1 : pass;
    unsigned level = deblock_level(metadata, row, col, index);
    if (!level) level = deblock_level(metadata, py, px, index);
    if (!level) return;
    unsigned span = av1_min(sub ? 8 : 16, av1_min(tx, dimension(previous->tx[sub], pass)));
    unsigned limit = (unsigned)av1_clip(level >> sharp_shift, 1, sharp ? 9 - sharp : 63);
    unsigned step = pass ? stride : 1, lane = pass ? 1 : stride;
    Pixels first = plane + (y >> sub) * stride + (x >> sub);
    for (unsigned i = 0; i < 4; ++i)
        deblock_sample(first + i * lane, (int)step, span, level, limit, sub, counts);
}

void av1_deblock_pass_slice(const Av1FilterFrame *metadata, Pixels pixels, Av1PictureLayout layout,
                            unsigned pass, uint32_t rank, uint32_t n_workers, Av1LoopCounts *counts) {
    const Av1Frame *frame = &metadata->frame;
    if (!(frame->lf.level[0] || frame->lf.level[1])) return;
    unsigned sharp = frame->lf.sharpness;
    unsigned sharp_shift = (sharp > 0) + (sharp > 4);
    unsigned planes = metadata->monochrome ? 1u : 3u;
    if (pass == 0) {
        unsigned strips = (frame->height + 7u) / 8u;
        for (unsigned strip = rank; strip < strips; strip += n_workers) {
            unsigned y0 = strip * 8u;
            unsigned y1 = av1_min(frame->height, y0 + 8u);
            for (unsigned p = 0; p < planes; ++p) {
                unsigned sub = p != 0;
                if (sub && !frame->lf.level[1 + p]) continue;
                unsigned stride = layout.stride >> sub;
                Pixels plane = pixels + filter_plane_offset(layout, p);
                for (unsigned y = y0; y < y1; y += 4u << sub)
                    for (unsigned x = 0; x < frame->width; x += 4u << sub)
                        deblock_edge(metadata, plane, stride, p, sub, 0, y, x, sharp, sharp_shift, counts);
            }
        }
    } else {
        uint32_t task = 0;
        for (unsigned p = 0; p < planes; ++p) {
            unsigned sub = p != 0;
            unsigned stride = layout.stride >> sub;
            unsigned chunk_w = stride % 64u == 0 ? 64u : stride;
            unsigned chunks = stride / chunk_w;
            Pixels plane = pixels + filter_plane_offset(layout, p);
            for (unsigned ch = 0; ch < chunks; ++ch) {
                if (task++ % n_workers != rank) continue;
                if (sub && !frame->lf.level[1 + p]) continue;
                unsigned x0 = (ch * chunk_w) << sub;
                unsigned x1 = av1_min(frame->width, ((ch + 1u) * chunk_w) << sub);
                for (unsigned y = 0; y < frame->height; y += 4u << sub)
                    for (unsigned x = x0; x < x1; x += 4u << sub)
                        deblock_edge(metadata, plane, stride, p, sub, 1, y, x, sharp, sharp_shift, counts);
            }
        }
    }
}

void av1_deblock(const Av1FilterFrame *metadata, Pixels pixels, Av1PictureLayout layout,
                 Av1LoopCounts *counts) {
    av1_deblock_pass_slice(metadata, pixels, layout, 0, 0, 1, counts);
    av1_deblock_pass_slice(metadata, pixels, layout, 1, 0, 1, counts);
}
