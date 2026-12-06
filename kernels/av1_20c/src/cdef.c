#include "filter_samples.h"

typedef struct {
    unsigned direction, variance;
} CdefDirection;

static CdefDirection cdef_direction(const uint8_t *pixels, unsigned stride) {
    int line[8][15] = {{0}};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            int sample = pixels[row * (int)stride + col] - 128;
            line[0][row + col] += sample;
            line[1][row + col / 2] += sample;
            line[2][row] += sample;
            line[3][3 + row - col / 2] += sample;
            line[4][7 + row - col] += sample;
            line[5][3 + col - row / 2] += sample;
            line[6][col] += sample;
            line[7][col + row / 2] += sample;
        }
    }
    static const uint32_t weights[9] = {0, 840, 420, 280, 210, 168, 140, 120, 105};
    uint32_t cost[8] = {0};
    unsigned best = 0;
    for (unsigned dir = 0; dir < 8; ++dir) {
        unsigned end = (dir & 1) ? 11 : (dir & 2) ? 8 : 15;
        for (unsigned i = 0; i < end; ++i) {
            unsigned distance = av1_min(i + 1, end - i);
            unsigned length = (dir & 1) ? av1_min(8, distance * 2) : (dir & 2) ? 8 : distance;
            cost[dir] += (uint32_t)(line[dir][i] * line[dir][i]) * weights[length];
        }
        if (cost[dir] > cost[best]) best = dir;
    }
    CdefDirection result = {best, (cost[best] - cost[best ^ 4]) >> 10};
    return result;
}

static int cdef_constrain(int difference, unsigned strength, unsigned shift) {
    unsigned distance = filter_abs(difference);
    int magnitude = av1_clip((int)strength - (int)(distance >> shift), 0, (int)distance);
    return difference < 0 ? -magnitude : magnitude;
}

static void cdef_filter(const uint8_t *plane, uint8_t *result, unsigned stride, int width, int height,
                        int x0, int y0, int side, unsigned direction, unsigned primary,
                        unsigned secondary, unsigned damping) {
    if (!(primary || secondary)) return;
    static const int8_t offsets[8][2][2] = {
        {{1, -1}, {2, -2}}, {{1, 0}, {2, -1}}, {{1, 0}, {2, 0}}, {{1, 0}, {2, 1}},
        {{1, 1}, {2, 2}}, {{0, 1}, {1, 2}}, {{0, 1}, {0, 2}}, {{0, 1}, {-1, 2}}
    };
    unsigned pri_shift = damping - av1_min(damping, av1_log2(primary));
    unsigned sec_shift = damping - av1_min(damping, av1_log2(secondary));
    unsigned pri_taps[2] = {4 - (primary & 1), 2 + (primary & 1)};
    for (int y = y0; y < y0 + side; ++y) {
        for (int x = x0; x < x0 + side; ++x) {
            unsigned center = (unsigned)y * stride + (unsigned)x;
            int value = plane[center], low = value, high = value, sum = 0;
            for (int side_dir = -2; side_dir <= 2; side_dir += 2) {
                unsigned dir = (direction + side_dir) & 7;
                unsigned strength = side_dir ? secondary : primary;
                unsigned shift = side_dir ? sec_shift : pri_shift;
                if (!strength) continue;
                for (unsigned tap = 0; tap < 2; ++tap) {
                    unsigned weight = side_dir ? 2 - tap : pri_taps[tap];
                    for (int sign = -1; sign <= 1; sign += 2) {
                        int nx = x + sign * offsets[dir][tap][0], ny = y + sign * offsets[dir][tap][1];
                        if ((unsigned)nx >= (unsigned)width || (unsigned)ny >= (unsigned)height) continue;
                        int neighbor = plane[ny * (int)stride + nx];
                        if (neighbor < low) low = neighbor;
                        if (neighbor > high) high = neighbor;
                        sum += (int)weight * cdef_constrain(neighbor - value, strength, shift);
                    }
                }
            }
            result[center] = (uint8_t)av1_clip(value + ((sum + 8 - (sum < 0)) >> 4), low, high);
        }
    }
}

void av1_cdef_slice(const Av1FilterFrame *metadata, const uint8_t *pixels, uint8_t *result,
                    Av1PictureLayout layout, uint32_t rank, uint32_t n_workers, Av1LoopCounts *counts) {
    const Av1Frame *frame = &metadata->frame;
    unsigned planes = metadata->monochrome ? 1u : 3u;
    unsigned total_strips = layout.rows / 8u;
    for (unsigned strip = rank; strip < total_strips; strip += n_workers) {
        for (unsigned p = 0; p < planes; ++p) {
            unsigned sub = p != 0;
            unsigned stride = layout.stride >> sub;
            unsigned row_off = (strip * (8u >> sub)) * stride;
            unsigned strip_bytes = (8u >> sub) * stride;
            unsigned base = filter_plane_offset(layout, p) + row_off;
            filter_copy(result + base, pixels + base, strip_bytes);
        }
        unsigned r = strip * 2u;
        if (!metadata->cdef || r >= frame->mi_rows) continue;
        for (unsigned c = 0; c < frame->mi_cols; c += 2) {
            unsigned strength = metadata->sb64[r / 16][c / 16].cdef;
            const Av1FilterCell *cell = &metadata->mi[r * frame->mi_cols + c];
            if (strength == 255 || (cell[0].flags & cell[1].flags & cell[frame->mi_cols].flags &
                                    cell[frame->mi_cols + 1].flags & AV1_FILTER_SKIP)) {
                ++counts->cdef_skips;
                continue;
            }
            unsigned luma_primary = frame->cdef_pri[0][strength];
            unsigned uv_primary = frame->cdef_pri[1][strength];
            unsigned luma_secondary = frame->cdef_sec[0][strength];
            unsigned uv_secondary = frame->cdef_sec[1][strength];
            if (!(luma_primary || luma_secondary || uv_primary || uv_secondary)) continue;
            ++counts->cdef_blocks;
            CdefDirection info = cdef_direction(pixels + 4 * (r * layout.stride + c), layout.stride);
            unsigned adjustment = av1_min(12, av1_log2(info.variance >> 6));
            unsigned adjusted = info.variance ? (luma_primary * (4 + adjustment) + 8) >> 4 : 0;
            for (unsigned p = 0; p < planes; ++p) {
                unsigned sub = p != 0;
                unsigned offset = filter_plane_offset(layout, p);
                /* The filter region is the whole padded picture, including across tile seams. */
                cdef_filter(pixels + offset, result + offset, layout.stride >> sub,
                            (frame->mi_cols * 4) >> sub, (frame->mi_rows * 4) >> sub,
                            (c * 4) >> sub, (r * 4) >> sub, 8 >> sub,
                            (sub ? uv_primary : luma_primary) ? info.direction : 0,
                            sub ? uv_primary : adjusted, sub ? uv_secondary : luma_secondary,
                            frame->damping - sub);
            }
        }
    }
}

void av1_cdef(const Av1FilterFrame *metadata, const uint8_t *pixels, uint8_t *result,
              Av1PictureLayout layout, Av1LoopCounts *counts) {
    av1_cdef_slice(metadata, pixels, result, layout, 0, 1, counts);
}
