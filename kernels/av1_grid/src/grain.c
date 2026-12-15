// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "filter_samples.h"
#include "grain_gaussian.h"

static unsigned grain_random(unsigned *state, unsigned bits) {
    unsigned s = *state;
    unsigned feedback = (s ^ (s >> 1) ^ (s >> 3) ^ (s >> 12)) & 1;
    *state = (s >> 1) | (feedback << 15);
    return *state >> (16 - bits);
}

static int grain_gaussian_value(unsigned index) {
    unsigned packed = (grain_gaussian[index / 3] >> (10 * (index % 3))) & 1023;
    return 4 * ((int)(packed ^ 512) - 512);
}

static void grain_template(Av1GrainScratch *scratch, const Av1Grain *grain, unsigned plane) {
    static const unsigned seed_mask[3] = {0, 0xb524, 0x49d8};
    int width = plane ? AV1_GRAIN_UV_W : AV1_GRAIN_LUMA_W;
    int height = plane ? AV1_GRAIN_UV_H : AV1_GRAIN_LUMA_H;
    int8_t *samples = plane ? scratch->chroma[plane - 1] : scratch->luma;
    unsigned state = grain->seed ^ seed_mask[plane];
    for (int i = 0; i < width * height; ++i)
        samples[i] = (int8_t)filter_round(grain_gaussian_value(grain_random(&state, 11)), 4 + grain->scale_shift);

    int lag = grain->lag;
    for (int y = 3; y < height; ++y) {
        for (int x = 3; x < width - 3; ++x) {
            int sum = 0;
            unsigned pos = 0;
            for (int dy = -lag; dy <= 0; ++dy) {
                int end = dy == 0 ? 0 : lag + 1;
                for (int dx = -lag; dx < end; ++dx)
                    sum += samples[(y + dy) * width + x + dx] * grain->ar[plane][pos++];
            }
            if (plane && grain->points[0]) {
                int lx = 2 * x - 3, ly = 2 * y - 3;
                const int8_t *luma = scratch->luma + ly * AV1_GRAIN_LUMA_W + lx;
                int average = filter_round(luma[0] + luma[1] + luma[AV1_GRAIN_LUMA_W] + luma[AV1_GRAIN_LUMA_W + 1], 2);
                sum += average * grain->ar[plane][pos];
            }
            int index = y * width + x;
            samples[index] = (int8_t)av1_clip(samples[index] + filter_round(sum, grain->ar_shift), -128, 127);
        }
    }
}

static void grain_lut(uint8_t points[256], const uint8_t scaling[][2], unsigned count) {
    if (!count) {
        av1_zero(points, 256);
        return;
    }
    int index = 0;
    for (; index < scaling[0][0]; ++index) points[index] = scaling[0][1];
    for (unsigned i = 1; i < count; ++i) {
        int first = scaling[i - 1][0], next = scaling[i][0];
        int distance = next - first;
        int slope = (scaling[i][1] - scaling[i - 1][1]) * ((65536 + distance / 2) / distance);
        for (; index < next; ++index)
            points[index] = (uint8_t)(scaling[i - 1][1] + filter_round((index - first) * slope, 16));
    }
    for (; index < 256; ++index) points[index] = scaling[count - 1][1];
}

static int grain_blend(int previous, int current, unsigned sub, unsigned offset) {
    int old = sub ? 23 : offset ? 17 : 27;
    int fresh = sub ? 22 : offset ? 27 : 17;
    return av1_clip(filter_round(previous * old + current * fresh, 5), -128, 127);
}

static int grain_sample(const int8_t *samples, unsigned sub, unsigned offset, unsigned x, unsigned y) {
    unsigned base = sub ? 6 : 9, scale = 2 - sub;
    unsigned pitch = sub ? AV1_GRAIN_UV_W : AV1_GRAIN_LUMA_W;
    unsigned tx = base + scale * (offset >> 4) + x;
    unsigned ty = base + scale * (offset & 15) + y;
    return samples[ty * pitch + tx];
}

static int grain_from_stripe(const Av1GrainScratch *scratch, const int8_t *samples, unsigned sub,
                             unsigned row, unsigned col, unsigned x, unsigned y, unsigned overlap) {
    int value = grain_sample(samples, sub, scratch->offset[row][col], x, y);
    if (overlap && col && x < (2u >> sub)) {
        int previous = grain_sample(samples, sub, scratch->offset[row][col - 1], (32u >> sub) + x, y);
        value = grain_blend(previous, value, sub, x);
    }
    return value;
}

void av1_synthesize_grain(const Av1FilterFrame *metadata, const uint8_t *reference, uint8_t *display,
                          Av1PictureLayout layout, Av1GrainScratch *scratch) {
    const Av1Grain *grain = &metadata->frame.grain;
    filter_copy(display, reference, filter_picture_bytes(layout, metadata->monochrome));
    if (!grain->apply) return;
    unsigned width = metadata->frame.upscaled_width, height = metadata->frame.height;
    for (unsigned row = 0; row * 32 < height; ++row) {
        unsigned seed = grain->seed ^ (((37 * row + 178) & 255) << 8) ^ ((173 * row + 105) & 255);
        for (unsigned col = 0; col * 32 < width; ++col)
            scratch->offset[row][col] = (uint8_t)grain_random(&seed, 8);
    }
    if (grain->scaling_from_luma)
        grain_lut(scratch->scaling[0], grain->point[0], grain->points[0]);
    for (unsigned p = 0; p < (metadata->monochrome ? 1u : 3u); ++p) {
        unsigned sub = p != 0;
        unsigned lut = grain->scaling_from_luma ? 0 : p;
        if (!grain->points[p] && !(sub && grain->scaling_from_luma)) continue;
        if (!grain->scaling_from_luma) grain_lut(scratch->scaling[p], grain->point[p], grain->points[p]);
        grain_template(scratch, grain, p);

        int minimum = grain->restricted ? 16 : 0;
        int maximum = grain->restricted ? (sub && !metadata->identity_matrix ? 240 : 235) : 255;
        const int8_t *samples = sub ? scratch->chroma[p - 1] : scratch->luma;
        unsigned stride = layout.stride >> sub, block = 32u >> sub;
        unsigned base = filter_plane_offset(layout, p);
        for (unsigned y = 0; y < (height + sub) >> sub; ++y) {
            unsigned row = y / block, yy = y % block;
            for (unsigned x = 0; x < (width + sub) >> sub; ++x) {
                unsigned col = x / block, xx = x % block;
                int current = grain_from_stripe(scratch, samples, sub, row, col, xx, yy, grain->overlap);
                if (grain->overlap && row && yy < (2u >> sub)) {
                    int previous = grain_from_stripe(scratch, samples, sub, row - 1, col, xx, yy + block, 1);
                    current = grain_blend(previous, current, sub, yy);
                }
                unsigned index = base + y * stride + x;
                int original = reference[index], scale_index = original;
                if (sub) {
                    const uint8_t *luma = reference + 2 * y * layout.stride;
                    int average = filter_round(luma[2 * x] + luma[av1_min(2 * x + 1, width - 1)], 1);
                    int mixture = average * (grain->luma_mult[p - 1] - 128) + original * (grain->mult[p - 1] - 128);
                    scale_index = grain->scaling_from_luma ? average :
                        av1_clip((mixture >> 6) + grain->offset[p - 1] - 256, 0, 255);
                }
                int noise = filter_round(scratch->scaling[lut][scale_index] * current, grain->scaling);
                display[index] = (uint8_t)av1_clip(original + noise, minimum, maximum);
            }
        }
    }
}
