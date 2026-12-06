// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#pragma once
#include "noc.hpp"
#include "pixels.hpp"
#include "tile_layout.hpp"

namespace h264enc {

class TileMath {
    volatile int32_t *tile[3];

    void begin(unsigned mask) {
        for (unsigned i = 0; i < 3; ++i) {
            if (mask & (1u << i)) {
                cb_reserve_back(i, 1);
                tile[i] = reinterpret_cast<volatile int32_t *>(get_write_ptr(i));
            }
        }
    }

    inline void put(unsigned input, unsigned pos, unsigned lane, int32_t value) {
        tile[input][lane_offset(pos, lane)] = value;
    }

    static void signal(uint32_t word) {
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) = word;
        cb_push_back(control_cb, 1);
    }

    const volatile int32_t *run(uint32_t cmd, unsigned mask) {
        for (unsigned i = 0; i < 3; ++i) {
            if (mask & (1u << i))
                cb_push_back(i, 1);
        }
        signal(cmd | (mask << 8));
        cb_wait_front(result_cb, 1);
        invalidate_l1_cache();
        return reinterpret_cast<const volatile int32_t *>(get_read_ptr(result_cb));
    }

    static void release() { cb_pop_front(result_cb, 1); }

    // Unrolled 24-block (16 Y + 4 U + 4 V) 4x4 packer eliminating y/4, y%4, x/4, x%4 ops.
    inline void pack_24_pair(const uint8_t *src, const uint8_t *pred) {
        volatile int32_t *t0 = tile[0];
        volatile int32_t *t1 = tile[1];
        for (unsigned by = 0; by < 4; ++by) {
            for (unsigned bx = 0; bx < 4; ++bx) {
                const unsigned blk = by * 4 + bx;
                const uint8_t *sp = src + by * 64 + bx * 4;
                const uint8_t *pp = pred + by * 64 + bx * 4;
                for (unsigned r = 0; r < 4; ++r) {
                    const uint8_t *sr = sp + r * 16;
                    const uint8_t *pr = pp + r * 16;
                    const unsigned pos = r * 4;
                    t0[lane_offset(pos + 0, blk)] = sr[0];
                    t1[lane_offset(pos + 0, blk)] = pr[0];
                    t0[lane_offset(pos + 1, blk)] = sr[1];
                    t1[lane_offset(pos + 1, blk)] = pr[1];
                    t0[lane_offset(pos + 2, blk)] = sr[2];
                    t1[lane_offset(pos + 2, blk)] = pr[2];
                    t0[lane_offset(pos + 3, blk)] = sr[3];
                    t1[lane_offset(pos + 3, blk)] = pr[3];
                }
            }
        }
        for (unsigned p = 1; p < 3; ++p) {
            const unsigned off = pixel_offset(p), bbase = block_offset(p);
            for (unsigned by = 0; by < 2; ++by) {
                for (unsigned bx = 0; bx < 2; ++bx) {
                    const unsigned blk = bbase + by * 2 + bx;
                    const uint8_t *sp = src + off + by * 32 + bx * 4;
                    const uint8_t *pp = pred + off + by * 32 + bx * 4;
                    for (unsigned r = 0; r < 4; ++r) {
                        const uint8_t *sr = sp + r * 8;
                        const uint8_t *pr = pp + r * 8;
                        const unsigned pos = r * 4;
                        t0[lane_offset(pos + 0, blk)] = sr[0];
                        t1[lane_offset(pos + 0, blk)] = pr[0];
                        t0[lane_offset(pos + 1, blk)] = sr[1];
                        t1[lane_offset(pos + 1, blk)] = pr[1];
                        t0[lane_offset(pos + 2, blk)] = sr[2];
                        t1[lane_offset(pos + 2, blk)] = pr[2];
                        t0[lane_offset(pos + 3, blk)] = sr[3];
                        t1[lane_offset(pos + 3, blk)] = pr[3];
                    }
                }
            }
        }
    }

public:
    unsigned sad(const uint8_t *source, const uint8_t *pred, unsigned count) {
        return fast_sad_u8(source, pred, count);
    }

    unsigned sse(const uint8_t *source, const uint8_t *recon, unsigned count) {
        return fast_sse_u8(source, recon, count);
    }

    void transform(int blocks[24][16], const uint8_t *src, const uint8_t *pred) {
        begin(3);
        pack_24_pair(src, pred);
        const auto *out = run(op_forward, 3);
        for (unsigned b = 0; b < 24; ++b) {
            int *dst = blocks[b];
            for (unsigned i = 0; i < 16; ++i)
                dst[i] = out[lane_offset(i, b)];
        }
        release();
    }

    void scale_ac(Record &record, int blocks[24][16], int luma, int chroma) {
        const unsigned s_luma = 15 + unsigned(luma) / 6;
        const unsigned s_chroma = 15 + unsigned(chroma) / 6;
        const int luma_bias = 1 << (s_luma - 1);
        const int chroma_bias = 1 << (s_chroma - 1);
        const int luma_fac = 1 << (luma / 6);
        const int chroma_fac = 1 << (chroma / 6);
        const int *luma_m = multiplier[luma % 6];
        const int *chroma_m = multiplier[chroma % 6];
        const int *luma_inv = inverse_multiplier[luma % 6];
        const int *chroma_inv = inverse_multiplier[chroma % 6];
        const int luma_deq[3] = {luma_fac * luma_inv[0], luma_fac * luma_inv[1], luma_fac * luma_inv[2]};
        const int chroma_deq[3] = {chroma_fac * chroma_inv[0], chroma_fac * chroma_inv[1], chroma_fac * chroma_inv[2]};
        for (unsigned b = 0; b < 24; ++b) {
            const bool is_y = b < 16;
            const unsigned shift = is_y ? s_luma : s_chroma;
            const int bias = is_y ? luma_bias : chroma_bias;
            const int *m_row = is_y ? luma_m : chroma_m;
            const int *deq_row = is_y ? luma_deq : chroma_deq;
            int *blk = blocks[b];
            int16_t *ac = record.ac[b];
            ac[0] = 0;
            unsigned nz = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const int v = blk[i];
                const unsigned cls = coefficient_class(i);
                const int a = ((v < 0 ? -v : v) * m_row[cls] + bias) >> shift;
                if (a) {
                    const int level = level_bound(v < 0 ? -a : a);
                    ac[i] = int16_t(level);
                    ++nz;
                    blk[i] = level * deq_row[cls];
                } else {
                    ac[i] = 0;
                    blk[i] = 0;
                }
            }
            record.nz[b] = uint8_t(nz);
        }
    }

    void scale_inter(Record &record, int blocks[24][16], int luma, int chroma) {
        const unsigned s_luma = 15 + unsigned(luma) / 6;
        const unsigned s_chroma = 15 + unsigned(chroma) / 6;
        const int luma_bias = 1 << (s_luma - 1);
        const int chroma_bias = 1 << (s_chroma - 1);
        const int luma_fac = 1 << (luma / 6);
        const int chroma_fac = 1 << (chroma / 6);
        const int *luma_m = multiplier[luma % 6];
        const int *chroma_m = multiplier[chroma % 6];
        const int *luma_inv = inverse_multiplier[luma % 6];
        const int *chroma_inv = inverse_multiplier[chroma % 6];
        const int luma_deq[3] = {luma_fac * luma_inv[0], luma_fac * luma_inv[1], luma_fac * luma_inv[2]};
        const int chroma_deq[3] = {chroma_fac * chroma_inv[0], chroma_fac * chroma_inv[1], chroma_fac * chroma_inv[2]};
        for (unsigned b = 0; b < 24; ++b) {
            const bool is_y = b < 16;
            const unsigned shift = is_y ? s_luma : s_chroma;
            const int bias = is_y ? luma_bias : chroma_bias;
            const int *m_row = is_y ? luma_m : chroma_m;
            const int *deq_row = is_y ? luma_deq : chroma_deq;
            const unsigned start = is_y ? 0 : 1;
            int *blk = blocks[b];
            int16_t *ac = record.ac[b];
            if (start)
                ac[0] = 0;
            unsigned nz = 0;
            for (unsigned i = start; i < 16; ++i) {
                const int v = blk[i];
                const unsigned cls = coefficient_class(i);
                const int a = ((v < 0 ? -v : v) * m_row[cls] + bias) >> shift;
                if (a) {
                    const int level = level_bound(v < 0 ? -a : a);
                    ac[i] = int16_t(level);
                    ++nz;
                    blk[i] = level * deq_row[cls];
                } else {
                    ac[i] = 0;
                    blk[i] = 0;
                }
            }
            record.nz[b] = uint8_t(nz);
        }
    }

    void reconstruct(uint8_t *dst, int blocks[24][16], const uint8_t *pred) {
        begin(3);
        volatile int32_t *t0 = tile[0];
        volatile int32_t *t1 = tile[1];
        for (unsigned by = 0; by < 4; ++by) {
            for (unsigned bx = 0; bx < 4; ++bx) {
                const unsigned blk = by * 4 + bx;
                const int *bp = blocks[blk];
                const uint8_t *pp = pred + by * 64 + bx * 4;
                for (unsigned r = 0; r < 4; ++r) {
                    const uint8_t *pr = pp + r * 16;
                    const unsigned pos = r * 4;
                    t0[lane_offset(pos + 0, blk)] = bp[pos + 0];
                    t1[lane_offset(pos + 0, blk)] = pr[0];
                    t0[lane_offset(pos + 1, blk)] = bp[pos + 1];
                    t1[lane_offset(pos + 1, blk)] = pr[1];
                    t0[lane_offset(pos + 2, blk)] = bp[pos + 2];
                    t1[lane_offset(pos + 2, blk)] = pr[2];
                    t0[lane_offset(pos + 3, blk)] = bp[pos + 3];
                    t1[lane_offset(pos + 3, blk)] = pr[3];
                }
            }
        }
        for (unsigned p = 1; p < 3; ++p) {
            const unsigned off = pixel_offset(p), bbase = block_offset(p);
            for (unsigned by = 0; by < 2; ++by) {
                for (unsigned bx = 0; bx < 2; ++bx) {
                    const unsigned blk = bbase + by * 2 + bx;
                    const int *bp = blocks[blk];
                    const uint8_t *pp = pred + off + by * 32 + bx * 4;
                    for (unsigned r = 0; r < 4; ++r) {
                        const uint8_t *pr = pp + r * 8;
                        const unsigned pos = r * 4;
                        t0[lane_offset(pos + 0, blk)] = bp[pos + 0];
                        t1[lane_offset(pos + 0, blk)] = pr[0];
                        t0[lane_offset(pos + 1, blk)] = bp[pos + 1];
                        t1[lane_offset(pos + 1, blk)] = pr[1];
                        t0[lane_offset(pos + 2, blk)] = bp[pos + 2];
                        t1[lane_offset(pos + 2, blk)] = pr[2];
                        t0[lane_offset(pos + 3, blk)] = bp[pos + 3];
                        t1[lane_offset(pos + 3, blk)] = pr[3];
                    }
                }
            }
        }
        const auto *out = run(op_inverse, 3);
        for (unsigned by = 0; by < 4; ++by) {
            for (unsigned bx = 0; bx < 4; ++bx) {
                const unsigned blk = by * 4 + bx;
                uint8_t *dp = dst + by * 64 + bx * 4;
                for (unsigned r = 0; r < 4; ++r) {
                    uint8_t *dr = dp + r * 16;
                    const unsigned pos = r * 4;
                    dr[0] = uint8_t(out[lane_offset(pos + 0, blk)]);
                    dr[1] = uint8_t(out[lane_offset(pos + 1, blk)]);
                    dr[2] = uint8_t(out[lane_offset(pos + 2, blk)]);
                    dr[3] = uint8_t(out[lane_offset(pos + 3, blk)]);
                }
            }
        }
        for (unsigned p = 1; p < 3; ++p) {
            const unsigned off = pixel_offset(p), bbase = block_offset(p);
            for (unsigned by = 0; by < 2; ++by) {
                for (unsigned bx = 0; bx < 2; ++bx) {
                    const unsigned blk = bbase + by * 2 + bx;
                    uint8_t *dp = dst + off + by * 32 + bx * 4;
                    for (unsigned r = 0; r < 4; ++r) {
                        uint8_t *dr = dp + r * 8;
                        const unsigned pos = r * 4;
                        dr[0] = uint8_t(out[lane_offset(pos + 0, blk)]);
                        dr[1] = uint8_t(out[lane_offset(pos + 1, blk)]);
                        dr[2] = uint8_t(out[lane_offset(pos + 2, blk)]);
                        dr[3] = uint8_t(out[lane_offset(pos + 3, blk)]);
                    }
                }
            }
        }
        release();
    }

    static void finish() { signal(cmd_finish); }
};

}  // namespace h264enc
