// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "deblock.hpp"
#include "noc.hpp"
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
            cost += unsigned(out[lane_offset(0, lane)]);
        release();
        return cost;
    }

    void sad_window(const uint8_t *source, const uint8_t *ref_y,
                    const int *dx, const int *dy, unsigned count, unsigned *out) {
        begin(tile_sad);
        for (unsigned k = 0; k < 4; ++k) {
            const bool valid = k < count;
            const unsigned ox = valid ? unsigned(dx[k] + search_range) : 0u;
            const unsigned oy = valid ? unsigned(dy[k] + search_range) : 0u;
            for (unsigned idx = 0; idx < 256; ++idx) {
                const unsigned pos = idx / 8, lane = 8 * k + (idx % 8);
                if (valid) {
                    const unsigned y = idx / 16, x = idx % 16;
                    put(0, pos, lane, source[idx]);
                    put(1, pos, lane, ref_y[(oy + y) * ref_luma_span + ox + x]);
                } else {
                    put(0, pos, lane, 0);
                    put(1, pos, lane, 0);
                }
            }
        }
        const auto *res = run(tile_sad, 32);
        for (unsigned k = 0; k < count; ++k) {
            unsigned cost = 0;
            for (unsigned j = 0; j < 8; ++j)
                cost += unsigned(res[lane_offset(0, 8 * k + j)]);
            out[k] = cost;
        }
        release();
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

    void scale_ac(Record &record, int blocks[24][16], int luma, int chroma, bool inter = false) {
        begin(tile_quantize);
        for (unsigned b = 0; b < 24; ++b) {
            const int qp = b < 16 ? luma : chroma;
            const unsigned shift = 15 + qp / 6;
            const unsigned first = (inter && b < 16) ? 0u : 1u;
            if (first) {
                put(0, 0, b, 0);
                put(1, 0, b, 0);
                put(2, 0, b, 0);
                put(3, 0, b, 0);
            }
            for (unsigned i = first; i < 16; ++i) {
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
            const unsigned first = (inter && b < 16) ? 0u : 1u;
            record.ac[b][0] = 0;
            record.info.nz[b] = 0;
            if (first) {
                put(0, 0, b, 0);
                put(1, 0, b, 0);
            }
            for (unsigned i = first; i < 16; ++i) {
                const int a = quantized[lane_offset(i, b)];
                const int level = level_bound(blocks[b][i] < 0 ? -a : a);
                record.ac[b][i] = int16_t(level);
                record.info.nz[b] += level != 0;
                put(0, i, b, level);
                put(1, i, b, factor * inverse_multiplier[qp % 6][coefficient_class(i)]);
            }
        }
        release();
        const auto *scaled = run(tile_scale);
        for (unsigned b = 0; b < 24; ++b) {
            const unsigned first = (inter && b < 16) ? 0u : 1u;
            for (unsigned i = first; i < 16; ++i)
                blocks[b][i] = scaled[lane_offset(i, b)];
        }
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

    void deblock_mb(const DeblockPlanes &planes, const Neighbor &cur, const Neighbor *prior,
                    unsigned dir, int luma_qp, int uv_qp) {
        const bool has_prior = prior != nullptr;
        begin(tile_deblock);
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned p = j < 16 ? 0u : j < 24 ? 1u : 2u;
            const unsigned along = j < 16 ? j : j < 24 ? j - 16 : j - 24;
            const unsigned side = p ? 8u : 16u;
            const int qp = p ? uv_qp : luma_qp;
            const int step = dir ? int(planes.stride[p]) : 1;
            const uint8_t *center = planes.base[p] + along * (dir ? 1u : planes.stride[p]);
            for (int i = -4; i < 16; ++i)
                put(0, unsigned(i + 4), j, (i < int(side) && (has_prior || i >= 0)) ? center[i * step] : 0);
            put(0, 20, j, alpha[qp]);
            put(0, 21, j, beta[qp]);
            put(0, 22, j, tc1[qp]);
            put(0, 23, j, tc2[qp]);
            put(0, 24, j, tc3[qp]);
            put(0, 25, j, p ? 1 : 0);
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned edge = p ? 2 * e : e;
                const unsigned b = 7 * e;
                if (edge >= 4 || (!edge && !has_prior)) {
                    for (unsigned k = 0; k < 7; ++k)
                        put(1, b + k, j, 0);
                    continue;
                }
                const Neighbor &pm = edge ? cur : *prior;
                const unsigned seg = along / (p ? 2u : 4u);
                const unsigned qcell = dir ? edge * 4 + seg : 4 * seg + edge;
                const unsigned pcell = dir ? (edge ? edge - 1 : 3) * 4 + seg
                                           : 4 * seg + (edge ? edge - 1 : 3);
                put(1, b + 0, j, edge ? 1 : 2);
                put(1, b + 1, j, pm.motion.ref);
                put(1, b + 2, j, cur.motion.ref);
                put(1, b + 3, j, pm.nz[pcell]);
                put(1, b + 4, j, cur.nz[qcell]);
                put(1, b + 5, j, int(pm.motion.mv_x) - int(cur.motion.mv_x));
                put(1, b + 6, j, int(pm.motion.mv_y) - int(cur.motion.mv_y));
            }
        }
        const auto *out = run(tile_deblock);
        const int first = has_prior ? -3 : 0;
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned p = j < 16 ? 0u : j < 24 ? 1u : 2u;
            const unsigned along = j < 16 ? j : j < 24 ? j - 16 : j - 24;
            const int step = dir ? int(planes.stride[p]) : 1;
            uint8_t *center = planes.base[p] + along * (dir ? 1u : planes.stride[p]);
            const int limit = p ? 8 : 15;
            for (int i = first; i < limit; ++i)
                center[i * step] = uint8_t(out[lane_offset(unsigned(i + 4), j)]);
        }
        release();
    }

    void finish() { command(tile_end, 0); }
};

}  // namespace h264enc
