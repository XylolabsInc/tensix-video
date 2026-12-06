// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#pragma once
#include "noc.hpp"
#include "pixels.hpp"
#include "tile_layout.hpp"

namespace h264enc {

class TileMath {
    int32_t *tile[4];

    void begin(Operation op) {
        for (unsigned i = 0; i < inputs(op); ++i) {
            cb_reserve_back(i, 1);
            tile[i] = reinterpret_cast<int32_t *>(get_write_ptr(i));
        }
    }

    void put(unsigned input, unsigned pos, unsigned lane, int32_t value) {
        tile[input][lane_offset(pos, lane)] = value;
    }

    const int32_t *run(Operation op, unsigned groups = 0) {
        for (unsigned i = 0; i < inputs(op); ++i)
            cb_push_back(i, 1);
        command(op, groups);
        cb_wait_front(result_cb, 1);
        return reinterpret_cast<const int32_t *>(get_read_ptr(result_cb));
    }

    void command(Operation op, unsigned groups) {
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) = op | (groups << 8);
        cb_push_back(control_cb, 1);
    }

    void release() { cb_pop_front(result_cb, 1); }

    template<class Visit>
    void pixels(Visit visit) {
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned span = p ? 8 : 16, off = pixel_offset(p);
            for (unsigned y = 0; y < span; ++y) {
                for (unsigned x = 0; x < span; ++x) {
                    const unsigned block = block_offset(p) + (y / 4) * (span / 4) + x / 4;
                    visit(off + y * span + x, 4 * (y % 4) + x % 4, block);
                }
            }
        }
    }

public:
    unsigned sad(const uint8_t *source, const uint8_t *pred, unsigned count) {
        begin(tile_sad);
        for (unsigned i = 0; i < count; ++i) {
            put(0, i / 32, i % 32, source[i]);
            put(1, i / 32, i % 32, pred[i]);
        }
        const auto *out = run(tile_sad, count / 32);
        unsigned cost = 0;
        for (unsigned lane = 0; lane < 32; ++lane)
            cost += out[lane_offset(0, lane)];
        release();
        return cost;
    }

    void transform(int blocks[24][16], const uint8_t *src, const uint8_t *pred) {
        begin(tile_forward);
        pixels([&](unsigned i, unsigned pos, unsigned block) {
            put(0, pos, block, src[i]);
            put(1, pos, block, pred[i]);
        });
        const auto *out = run(tile_forward);
        for (unsigned b = 0; b < 24; ++b)
            for (unsigned i = 0; i < 16; ++i)
                blocks[b][i] = out[lane_offset(i, b)];
        release();
    }

    void scale_ac(Record &record, int blocks[24][16], int luma, int chroma) {
        begin(tile_quantize);
        for (unsigned b = 0; b < 24; ++b) {
            const int qp = b < 16 ? luma : chroma;
            const unsigned shift = 15 + qp / 6;
            for (unsigned i = 1; i < 16; ++i) {
                put(0, i, b, magnitude(blocks[b][i]));
                put(1, i, b, multiplier[qp % 6][coefficient_class(i)]);
                put(2, i, b, 1 << (shift - 1));
                put(3, i, b, shift);
            }
        }
        const auto *quantized = run(tile_quantize);
        begin(tile_scale);
        for (unsigned b = 0; b < 24; ++b) {
            const int qp = b < 16 ? luma : chroma;
            const int factor = 1 << (qp / 6);
            record.ac[b][0] = 0;
            record.nz[b] = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const int a = quantized[lane_offset(i, b)];
                const int level = level_bound(blocks[b][i] < 0 ? -a : a);
                record.ac[b][i] = int16_t(level);
                record.nz[b] += level != 0;
                put(0, i, b, level);
                put(1, i, b, factor * inverse_multiplier[qp % 6][coefficient_class(i)]);
            }
        }
        release();
        const auto *scaled = run(tile_scale);
        for (unsigned b = 0; b < 24; ++b)
            for (unsigned i = 1; i < 16; ++i)
                blocks[b][i] = scaled[lane_offset(i, b)];
        release();
    }

    void reconstruct(uint8_t *dst, int blocks[24][16], const uint8_t *pred) {
        begin(tile_inverse);
        pixels([&](unsigned i, unsigned pos, unsigned block) {
            put(0, pos, block, blocks[block][pos]);
            put(1, pos, block, pred[i]);
        });
        const auto *out = run(tile_inverse);
        pixels([&](unsigned i, unsigned pos, unsigned block) {
            dst[i] = uint8_t(out[lane_offset(pos, block)]);
        });
        release();
    }

    void finish() { command(tile_end, 0); }
};

}  // namespace h264enc
