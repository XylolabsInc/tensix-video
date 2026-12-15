// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "filter_samples.h"

enum { LR_WIDTH = 32, LR_HEIGHT = 8, LR_HALO = 3 };
typedef uint8_t RestorationPatch[LR_HEIGHT + 2 * LR_HALO][LR_WIDTH + 2 * LR_HALO];

typedef struct {
    const uint8_t *deblocked, *cdef;
    unsigned stride;
    int width, height, first, last;
} RestorationSource;

static void restoration_patch(const RestorationSource *src, RestorationPatch patch,
                              int x, int y, int width, int height) {
    for (int i = 0; i < height + 2 * LR_HALO; ++i) {
        int row = av1_clip(y + i - LR_HALO, 0, src->height - 1);
        const uint8_t *plane = src->cdef;
        /* The deblocked snapshot remains in L1. Each interior stripe uses only its two saved halo rows. */
        if (row < src->first || row > src->last) {
            row = av1_clip(row, src->first - 2, src->last + 2);
            plane = src->deblocked;
        }
        const uint8_t *line = plane + row * (int)src->stride;
        for (int j = 0; j < width + 2 * LR_HALO; ++j)
            patch[i][j] = line[av1_clip(x + j - LR_HALO, 0, src->width - 1)];
    }
}

static void restoration_wiener(const Av1FilterUnit *unit, const RestorationPatch patch,
                               uint8_t *output, unsigned stride, int width, int height) {
    int intermediate[LR_HEIGHT + 2 * LR_HALO][LR_WIDTH];
    int center[2];
    for (unsigned axis = 0; axis < 2; ++axis)
        center[axis] = 128 - 2 * (unit->wiener[axis][0] + unit->wiener[axis][1] + unit->wiener[axis][2]);
    for (int r = 0; r < height + 6; ++r) {
        for (int c = 0; c < width; ++c) {
            const uint8_t *sample = &patch[r][c];
            int sum = center[1] * sample[3];
            for (unsigned k = 0; k < 3; ++k)
                sum += unit->wiener[1][k] * (sample[k] + sample[6 - k]);
            intermediate[r][c] = av1_clip(filter_round(sum, 3), -2048, 6143);
        }
    }
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            int sum = center[0] * intermediate[r + 3][c];
            for (unsigned k = 0; k < 3; ++k)
                sum += unit->wiener[0][k] * (intermediate[r + k][c] + intermediate[r + 6 - k][c]);
            output[r * (int)stride + c] = (uint8_t)av1_clip(filter_round(sum, 11), 0, 255);
        }
    }
}

enum { SGR_PREFIX_WIDTH = LR_WIDTH + 2 * LR_HALO + 1, SGR_RESTORED_BITS = 4, SGR_PROJECTION_BITS = 7 };
typedef uint32_t SgrPrefix[LR_HEIGHT + 2 * LR_HALO + 1][SGR_PREFIX_WIDTH];
typedef int SgrProjection[LR_HEIGHT][LR_WIDTH];
typedef struct { unsigned a, b; } SgrGuide;

static unsigned sgr_rectangle(const SgrPrefix prefix, int row, int col, int side) {
    return prefix[row + side][col + side] + prefix[row][col] -
           prefix[row + side][col] - prefix[row][col + side];
}

static void restoration_sgr_pass(const RestorationPatch patch, const SgrPrefix sum, const SgrPrefix squares,
                                 SgrProjection projection, int w, int h, int radius, unsigned epsilon,
                                 int weight, unsigned wide) {
    if (!radius || !weight) return;
    SgrGuide guide[LR_HEIGHT + 2][LR_WIDTH + 2];
    int side = 2 * radius + 1;
    unsigned n = (unsigned)(side * side), scale_divisor = n * n * epsilon;
    unsigned scale = ((1u << 20) + scale_divisor / 2) / scale_divisor;
    unsigned reciprocal = ((1u << 12) + n / 2) / n;
    for (int row = 0; row < h + 2; row += 1 + wide) {
        for (int col = 0; col < w + 2; ++col) {
            unsigned mean = sgr_rectangle(sum, row + 2 - radius, col + 2 - radius, side);
            unsigned variance = n * sgr_rectangle(squares, row + 2 - radius, col + 2 - radius, side) - mean * mean;
            unsigned z = (variance * scale + (1u << 19)) >> 20;
            unsigned coefficient = z == 0 ? 1 : z >= 255 ? 256 : ((z << 8) + z / 2) / (z + 1);
            guide[row][col].a = coefficient;
            guide[row][col].b = ((256 - coefficient) * mean * reciprocal + (1u << 11)) >> 12;
        }
    }
    for (int row = 0; row < h; ++row) {
        unsigned single = wide && (row & 1);
        int step = wide ? 2 : 1, first = single ? 1 : 0, last = single ? 1 : 2;
        for (int col = 0; col < w; ++col) {
            unsigned a = 0, b = 0;
            for (int dy = first; dy <= last; dy += step) {
                for (int dx = 0; dx < 3; ++dx) {
                    unsigned tap = wide ? (dx == 1 ? 6 : 5) : (dx == 1 || dy == 1 ? 4 : 3);
                    a += tap * guide[row + dy][col + dx].a;
                    b += tap * guide[row + dy][col + dx].b;
                }
            }
            int original = patch[row + LR_HALO][col + LR_HALO];
            int guided = filter_round((int)(a * original + b), 8 + 5 - single - SGR_RESTORED_BITS);
            projection[row][col] += weight * (guided - (original << SGR_RESTORED_BITS));
        }
    }
}

static void restoration_sgr(const Av1FilterUnit *unit, const RestorationPatch patch,
                            uint8_t *output, unsigned stride, int width, int height) {
    static const uint8_t parameters[16][4] = {
        {2, 12, 1, 4}, {2, 15, 1, 6}, {2, 18, 1, 8}, {2, 21, 1, 9},
        {2, 24, 1, 10}, {2, 29, 1, 11}, {2, 36, 1, 12}, {2, 45, 1, 13},
        {2, 56, 1, 14}, {2, 68, 1, 15}, {0, 0, 1, 5}, {0, 0, 1, 8},
        {0, 0, 1, 11}, {0, 0, 1, 14}, {2, 30, 0, 0}, {2, 75, 0, 0}
    };
    SgrPrefix sum, squares;
    SgrProjection projection;
    for (int c = 0; c <= width + 2 * LR_HALO; ++c) sum[0][c] = squares[0][c] = 0;
    for (int r = 0; r < height + 2 * LR_HALO; ++r) {
        unsigned total = 0, square_total = 0;
        sum[r + 1][0] = squares[r + 1][0] = 0;
        for (int c = 0; c < width + 2 * LR_HALO; ++c) {
            unsigned sample = patch[r][c];
            total += sample;
            square_total += sample * sample;
            sum[r + 1][c + 1] = total + sum[r][c + 1];
            squares[r + 1][c + 1] = square_total + squares[r][c + 1];
        }
    }
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c)
            projection[r][c] = patch[r + LR_HALO][c + LR_HALO] << (SGR_PROJECTION_BITS + SGR_RESTORED_BITS);

    const uint8_t *params = parameters[unit->sgr_set];
    restoration_sgr_pass(patch, sum, squares, projection, width, height, params[0], params[1], unit->sgr[0], 1);
    restoration_sgr_pass(patch, sum, squares, projection, width, height, params[2], params[3],
                         (1 << SGR_PROJECTION_BITS) - unit->sgr[0] - unit->sgr[1], 0);
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            int value = filter_round(projection[r][c], SGR_PROJECTION_BITS + SGR_RESTORED_BITS);
            output[r * (int)stride + c] = (uint8_t)av1_clip(value, 0, 255);
        }
    }
}

void av1_restore_slice(const Av1FilterFrame *metadata, const uint8_t *deblocked, const uint8_t *cdef,
                       uint8_t *result, Av1PictureLayout layout, uint32_t rank, uint32_t n_workers,
                       Av1LoopCounts *counts) {
    const Av1Frame *frame = &metadata->frame;
    unsigned planes = metadata->monochrome ? 1u : 3u;
    uint32_t task = 0;
    for (unsigned p = 0; p < planes; ++p) {
        unsigned sub = p != 0, stride = layout.stride >> sub, plane_rows = layout.rows >> sub;
        unsigned base = filter_plane_offset(layout, p);
        if (!frame->lr_type[p]) {
            unsigned step = 8u >> sub;
            for (unsigned y = 0; y < plane_rows; y += step) {
                if (task++ % n_workers != rank) continue;
                filter_copy(result + base + y * stride, cdef + base + y * stride, step * stride);
            }
            continue;
        }
        unsigned width = (frame->upscaled_width + sub) >> sub, height = (frame->height + sub) >> sub;
        unsigned unit = frame->lr_size[p], distance = 64u >> sub, offset = 8u >> sub;
        unsigned cols = av1_max(1, (width + unit / 2) / unit);
        unsigned rows = av1_max(1, (height + unit / 2) / unit);
        RestorationSource source = {deblocked + base, cdef + base, stride, (int)width, (int)height, 0, 0};
        for (unsigned r = 0; r < rows; ++r) {
            unsigned y0 = r ? r * unit - offset : 0;
            unsigned y1 = r + 1 == rows ? height : (r + 1) * unit - offset;
            unsigned y = y0;
            while (y < y1) {
                unsigned stripe = (y + offset) / distance;
                source.first = (int)(stripe * distance) - (int)offset;
                source.last = source.first + (int)distance - 1;
                unsigned end = av1_min(y1, (unsigned)(source.last + 1));
                unsigned stripe_start = y;
                for (; y < end; y += LR_HEIGHT) {
                    unsigned h = av1_min(LR_HEIGHT, end - y);
                    unsigned is_last = (r + 1 == rows) && (y + h == height);
                    if (task++ % n_workers == rank) {
                        unsigned copy_rows = is_last ? (plane_rows - y) : h;
                        filter_copy(result + base + y * stride, cdef + base + y * stride, copy_rows * stride);
                        for (unsigned c = 0; c < cols; ++c) {
                            const Av1FilterUnit *params = &metadata->lr[p][r][c];
                            if (params->type == AV1_RESTORE_NONE) {
                                if (y == y0) ++counts->none_units;
                                continue;
                            }
                            if (y == y0) {
                                if (params->type == AV1_RESTORE_WIENER) ++counts->wiener_units;
                                else ++counts->sgr_units;
                            }
                            if (y == stripe_start && (source.first > 0 || source.last + 1 < (int)height))
                                ++counts->boundaries;
                            unsigned x1 = c + 1 == cols ? width : (c + 1) * unit;
                            for (unsigned x = c * unit; x < x1; x += LR_WIDTH) {
                                unsigned w = av1_min(LR_WIDTH, x1 - x);
                                RestorationPatch patch;
                                restoration_patch(&source, patch, (int)x, (int)y, (int)w, (int)h);
                                uint8_t *output = result + base + y * stride + x;
                                if (params->type == AV1_RESTORE_WIENER)
                                    restoration_wiener(params, patch, output, stride, (int)w, (int)h);
                                else
                                    restoration_sgr(params, patch, output, stride, (int)w, (int)h);
                            }
                        }
                    }
                    if (h < LR_HEIGHT) {
                        y = end;
                        break;
                    }
                }
            }
        }
    }
}

void av1_restore(const Av1FilterFrame *metadata, const uint8_t *deblocked, const uint8_t *cdef,
                 uint8_t *result, Av1PictureLayout layout, Av1LoopCounts *counts) {
    av1_restore_slice(metadata, deblocked, cdef, result, layout, 0, 1, counts);
}
