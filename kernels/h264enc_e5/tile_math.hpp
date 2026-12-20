// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "noc.hpp"
#include "pixels.hpp"
#include "tile_layout.hpp"

namespace h264enc {

class TileMath {
    int32_t *tile[3];

    void begin(unsigned mask) {
        for (unsigned i = 0; i < 3; ++i) {
            if (mask & (1u << i)) {
                cb_reserve_back(i, 1);
                tile[i] = reinterpret_cast<int32_t *>(get_write_ptr(i));
            }
        }
    }

    static void signal(uint32_t word) {
        cb_reserve_back(control_cb, 1);
        *reinterpret_cast<volatile uint32_t *>(get_write_ptr(control_cb)) = word;
        asm volatile("fence" ::: "memory");
        cb_push_back(control_cb, 1);
    }

    const int32_t *run(uint32_t cmd, unsigned mask) {
        asm volatile("fence" ::: "memory");
        for (unsigned i = 0; i < 3; ++i) {
            if (mask & (1u << i))
                cb_push_back(i, 1);
        }
        signal(cmd | (mask << 8));
        cb_wait_front(result_cb, 1);
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        return reinterpret_cast<const int32_t *>(get_read_ptr(result_cb));
    }

    static void release() { cb_pop_front(result_cb, 1); }

    inline void pack_24_pair(const uint8_t * __restrict__ src, const uint8_t * __restrict__ pred) {
        int32_t * __restrict__ t0 = tile[0];
        int32_t * __restrict__ t1 = tile[1];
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

    static inline constexpr uint8_t cls_lut[16] = {0, 2, 0, 2, 2, 1, 2, 1, 0, 2, 0, 2, 2, 1, 2, 1};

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
        const int32_t * __restrict__ out = run(op_forward, 3);
        for (unsigned b = 0; b < 24; ++b) {
            int * __restrict__ dst = blocks[b];
            for (unsigned i = 0; i < 16; ++i)
                dst[i] = out[lane_offset(i, b)];
        }
        release();
    }

    void scale_ac(Record &record, int blocks[24][16], int luma, int chroma) {
        const unsigned s_chroma = 15 + unsigned(chroma) / 6;
        const int chroma_fac = 1 << (chroma / 6);
        int cm[16], cd[16];
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned c = cls_lut[i];
            cm[i] = multiplier[chroma % 6][c];
            cd[i] = inverse_multiplier[chroma % 6][c] * chroma_fac;
        }
        const RdoqLumaParams lp = make_rdoq_luma_params(luma, 341u);
        for (unsigned b = 0; b < 16; ++b)
            rdoq_block_luma_fast(record.ac[b], blocks[b], record.nz[b], 1, lp);
        for (unsigned b = 16; b < 24; ++b) {
            int *blk = blocks[b];
            int16_t *ac = record.ac[b];
            ac[0] = 0;
            unsigned nz = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const int level = quantize(blk[i], cm[i], s_chroma);
                ac[i] = int16_t(level);
                nz += level != 0;
                blk[i] = level * cd[i];
            }
            record.nz[b] = uint8_t(nz);
        }
    }

    void scale_inter(Record &record, int blocks[24][16], int luma, int chroma) {
        const unsigned s_chroma = 15 + unsigned(chroma) / 6;
        const int chroma_fac = 1 << (chroma / 6);
        int cm[16], cd[16];
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned c = cls_lut[i];
            cm[i] = multiplier[chroma % 6][c];
            cd[i] = inverse_multiplier[chroma % 6][c] * chroma_fac;
        }
        const RdoqLumaParams lp = make_rdoq_luma_params(luma, 256u);
        for (unsigned b = 0; b < 16; ++b)
            rdoq_block_luma_fast(record.ac[b], blocks[b], record.nz[b], 0, lp);
        for (unsigned b = 16; b < 24; ++b) {
            int *blk = blocks[b];
            int16_t *ac = record.ac[b];
            ac[0] = 0;
            unsigned nz = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const int level = quantize_chroma_inter(blk[i], cm[i], s_chroma);
                ac[i] = int16_t(level);
                nz += level != 0;
                blk[i] = level * cd[i];
            }
            record.nz[b] = uint8_t(nz);
        }
    }

    void reconstruct(uint8_t * __restrict__ dst, int blocks[24][16], const uint8_t * __restrict__ pred) {
        begin(3);
        int32_t * __restrict__ t0 = tile[0];
        int32_t * __restrict__ t1 = tile[1];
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
        const int32_t * __restrict__ out = run(op_inverse, 3);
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
