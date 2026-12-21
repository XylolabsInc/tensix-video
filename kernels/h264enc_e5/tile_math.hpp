// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "noc.hpp"
#include "pixels.hpp"
#include "tile_layout.hpp"

namespace h264enc {

class TileMath {
    int32_t *tile[3];
    int cached_ac_qp = -1;
    int cached_inter_qp = -1;
    int cached_chroma_qp = -1;
    RdoqLumaParams cached_ac_lp{};
    RdoqLumaParams cached_inter_lp{};
    unsigned cached_s_chroma = 0;
    int cached_cm_c[3]{};
    int cached_cd_c[3]{};
    int cached_c_thr = 0;
    uint32_t cached_c_span = 0;

    static inline unsigned lane_base(unsigned lane) {
        return ((lane >> 3) << 4) + ((lane & 7u) << 1);
    }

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

    static inline void pack_4x4_u8(int32_t * __restrict__ a, const uint8_t * __restrict__ sp, unsigned stride) {
        const uint8_t *r0 = sp, *r1 = sp + stride, *r2 = sp + 2 * stride, *r3 = sp + 3 * stride;
        a[0]   = r0[0]; a[1]   = r0[1]; a[64]  = r0[2]; a[65]  = r0[3];
        a[128] = r1[0]; a[129] = r1[1]; a[192] = r1[2]; a[193] = r1[3];
        a[256] = r2[0]; a[257] = r2[1]; a[320] = r2[2]; a[321] = r2[3];
        a[384] = r3[0]; a[385] = r3[1]; a[448] = r3[2]; a[449] = r3[3];
    }

    static inline void pack_4x4_i32(int32_t * __restrict__ a, const int * __restrict__ bp) {
        a[0]   = bp[0];  a[1]   = bp[1];  a[64]  = bp[2];  a[65]  = bp[3];
        a[128] = bp[4];  a[129] = bp[5];  a[192] = bp[6];  a[193] = bp[7];
        a[256] = bp[8];  a[257] = bp[9];  a[320] = bp[10]; a[321] = bp[11];
        a[384] = bp[12]; a[385] = bp[13]; a[448] = bp[14]; a[449] = bp[15];
    }

    static inline void unpack_4x4_u8(uint8_t * __restrict__ dp, const int32_t * __restrict__ o, unsigned stride) {
        uint8_t *r0 = dp, *r1 = dp + stride, *r2 = dp + 2 * stride, *r3 = dp + 3 * stride;
        r0[0] = uint8_t(o[0]);   r0[1] = uint8_t(o[1]);   r0[2] = uint8_t(o[64]);  r0[3] = uint8_t(o[65]);
        r1[0] = uint8_t(o[128]); r1[1] = uint8_t(o[129]); r1[2] = uint8_t(o[192]); r1[3] = uint8_t(o[193]);
        r2[0] = uint8_t(o[256]); r2[1] = uint8_t(o[257]); r2[2] = uint8_t(o[320]); r2[3] = uint8_t(o[321]);
        r3[0] = uint8_t(o[384]); r3[1] = uint8_t(o[385]); r3[2] = uint8_t(o[448]); r3[3] = uint8_t(o[449]);
    }

    static __attribute__((noinline)) void scalar_idct4_add_block(uint8_t * __restrict__ dp, const int * __restrict__ bp,
                                              const uint8_t * __restrict__ pp, unsigned stride) {
        int t[16];
        for (unsigned r = 0; r < 4; ++r) {
            const int x0 = bp[4 * r + 0], x1 = bp[4 * r + 1], x2 = bp[4 * r + 2], x3 = bp[4 * r + 3];
            const int e0 = x0 + x2, e1 = x0 - x2;
            const int o1 = (x1 >> 1) - x3, o0 = x1 + (x3 >> 1);
            t[4 * r + 0] = e0 + o0;
            t[4 * r + 1] = e1 + o1;
            t[4 * r + 2] = e1 - o1;
            t[4 * r + 3] = e0 - o0;
        }
        uint8_t *r0 = dp, *r1 = dp + stride, *r2 = dp + 2 * stride, *r3 = dp + 3 * stride;
        const uint8_t *p0 = pp, *p1 = pp + stride, *p2 = pp + 2 * stride, *p3 = pp + 3 * stride;
        for (unsigned c = 0; c < 4; ++c) {
            const int x0 = t[c], x1 = t[c + 4], x2 = t[c + 8], x3 = t[c + 12];
            const int e0 = x0 + x2, e1 = x0 - x2;
            const int o1 = (x1 >> 1) - x3, o0 = x1 + (x3 >> 1);
            r0[c] = clip_u8(int(p0[c]) + ((e0 + o0 + 32) >> 6));
            r1[c] = clip_u8(int(p1[c]) + ((e1 + o1 + 32) >> 6));
            r2[c] = clip_u8(int(p2[c]) + ((e1 - o1 + 32) >> 6));
            r3[c] = clip_u8(int(p3[c]) + ((e0 - o0 + 32) >> 6));
        }
    }

    static inline void scalar_dc_add_block(uint8_t * __restrict__ dp, int delta,
                                           const uint8_t * __restrict__ pp, unsigned stride) {
        if (delta == 0) return;
        for (unsigned r = 0; r < 4; ++r) {
            uint8_t *dr = dp + r * stride;
            const uint8_t *pr = pp + r * stride;
            dr[0] = clip_u8(int(pr[0]) + delta);
            dr[1] = clip_u8(int(pr[1]) + delta);
            dr[2] = clip_u8(int(pr[2]) + delta);
            dr[3] = clip_u8(int(pr[3]) + delta);
        }
    }

    static inline void pack_4x4_diff(int32_t * __restrict__ a, const uint8_t * __restrict__ sp,
                                     const uint8_t * __restrict__ pp, unsigned stride) {
        const uint8_t *s0 = sp, *s1 = sp + stride, *s2 = sp + 2 * stride, *s3 = sp + 3 * stride;
        const uint8_t *p0 = pp, *p1 = pp + stride, *p2 = pp + 2 * stride, *p3 = pp + 3 * stride;
        a[0]   = int(s0[0]) - int(p0[0]); a[1]   = int(s0[1]) - int(p0[1]); a[64]  = int(s0[2]) - int(p0[2]); a[65]  = int(s0[3]) - int(p0[3]);
        a[128] = int(s1[0]) - int(p1[0]); a[129] = int(s1[1]) - int(p1[1]); a[192] = int(s1[2]) - int(p1[2]); a[193] = int(s1[3]) - int(p1[3]);
        a[256] = int(s2[0]) - int(p2[0]); a[257] = int(s2[1]) - int(p2[1]); a[320] = int(s2[2]) - int(p2[2]); a[321] = int(s2[3]) - int(p2[3]);
        a[384] = int(s3[0]) - int(p3[0]); a[385] = int(s3[1]) - int(p3[1]); a[448] = int(s3[2]) - int(p3[2]); a[449] = int(s3[3]) - int(p3[3]);
    }

    inline void pack_24_diff(const uint8_t * __restrict__ src, const uint8_t * __restrict__ pred) {
        int32_t * __restrict__ t0 = tile[0];
        for (unsigned by = 0; by < 4; ++by) {
            for (unsigned bx = 0; bx < 4; ++bx) {
                const unsigned lb = lane_base(by * 4 + bx);
                const unsigned off = by * 64 + bx * 4;
                pack_4x4_diff(t0 + lb, src + off, pred + off, 16);
            }
        }
        for (unsigned p = 1; p < 3; ++p) {
            const unsigned poff = pixel_offset(p), bbase = block_offset(p);
            for (unsigned by = 0; by < 2; ++by) {
                for (unsigned bx = 0; bx < 2; ++bx) {
                    const unsigned lb = lane_base(bbase + by * 2 + bx);
                    const unsigned off = poff + by * 32 + bx * 4;
                    pack_4x4_diff(t0 + lb, src + off, pred + off, 8);
                }
            }
        }
    }

    __attribute__((noinline)) void scale_chroma_blocks(Record &record, int blocks[24][16], int chroma) {
        if (chroma != cached_chroma_qp) {
            cached_chroma_qp = chroma;
            const unsigned s_chroma = 15u + unsigned(chroma) / 6u;
            const int rem = chroma % 6;
            const int chroma_fac = 1 << (chroma / 6);
            cached_s_chroma = s_chroma;
            cached_cm_c[0] = multiplier[rem][0];
            cached_cm_c[1] = multiplier[rem][1];
            cached_cm_c[2] = multiplier[rem][2];
            cached_cd_c[0] = inverse_multiplier[rem][0] * chroma_fac;
            cached_cd_c[1] = inverse_multiplier[rem][1] * chroma_fac;
            cached_cd_c[2] = inverse_multiplier[rem][2] * chroma_fac;
            const uint32_t c_bias = 341u << (s_chroma - 10u);
            const uint32_t c_min = ((1u << s_chroma) - c_bias + uint32_t(cached_cm_c[0]) - 1u) / uint32_t(cached_cm_c[0]);
            cached_c_thr = int(c_min) - 1;
            cached_c_span = uint32_t(cached_c_thr) << 1;
        }
        const unsigned s_chroma = cached_s_chroma;
        const int c_thr = cached_c_thr;
        const uint32_t c_span = cached_c_span;

        for (unsigned b = 16; b < 24; ++b) {
            int * __restrict__ blk = blocks[b];
            int16_t * __restrict__ ac = record.ac[b];
            ac[0] = 0;
            unsigned nz = 0;
            for (unsigned i = 1; i < 16; ++i) {
                const int v = blk[i];
                if (uint32_t(v + c_thr) <= c_span) {
                    ac[i] = 0;
                    blk[i] = 0;
                    continue;
                }
                const unsigned p0 = i & 1u, p1 = (i >> 2) & 1u;
                const unsigned c = (p0 ^ p1) ? 2u : p0;
                const int level = quantize(v, cached_cm_c[c], s_chroma);
                ac[i] = int16_t(level);
                nz += (level != 0);
                blk[i] = level * cached_cd_c[c];
            }
            record.nz[b] = uint8_t(nz);
        }
    }

public:
    unsigned sad(const uint8_t *source, const uint8_t *pred, unsigned count) {
        return fast_sad_u8(source, pred, count);
    }

    unsigned sse(const uint8_t *source, const uint8_t *recon, unsigned count) {
        return fast_sse_u8(source, recon, count);
    }

    __attribute__((noinline)) void transform(int blocks[24][16], const uint8_t *src, const uint8_t *pred) {
        begin(1);
        pack_24_diff(src, pred);
        const int32_t * __restrict__ out = run(op_forward, 1);
        for (unsigned b = 0; b < 24; ++b) {
            const int32_t * __restrict__ o = out + lane_base(b);
            int * __restrict__ dst = blocks[b];
            dst[0]  = o[0];   dst[1]  = o[1];   dst[2]  = o[64];  dst[3]  = o[65];
            dst[4]  = o[128]; dst[5]  = o[129]; dst[6]  = o[192]; dst[7]  = o[193];
            dst[8]  = o[256]; dst[9]  = o[257]; dst[10] = o[320]; dst[11] = o[321];
            dst[12] = o[384]; dst[13] = o[385]; dst[14] = o[448]; dst[15] = o[449];
        }
        release();
    }

    void scale_ac(Record &record, int blocks[24][16], int luma, int chroma) {
        if (luma != cached_ac_qp) {
            cached_ac_qp = luma;
            cached_ac_lp = make_rdoq_luma_params(luma, 341u);
        }
        for (unsigned b = 0; b < 16; ++b)
            rdoq_block_luma_fast(record.ac[b], blocks[b], record.nz[b], 1, cached_ac_lp);
        scale_chroma_blocks(record, blocks, chroma);
    }

    void scale_inter(Record &record, int blocks[24][16], int luma, int chroma) {
        if (luma != cached_inter_qp) {
            cached_inter_qp = luma;
            cached_inter_lp = make_rdoq_luma_params(luma, 256u);
        }
        for (unsigned b = 0; b < 16; ++b)
            rdoq_block_luma_fast(record.ac[b], blocks[b], record.nz[b], 0, cached_inter_lp);
        scale_chroma_blocks(record, blocks, chroma);
    }

    __attribute__((noinline)) void reconstruct(uint8_t * __restrict__ dst, int blocks[24][16],
                                               const uint8_t * __restrict__ pred,
                                               const Record *record = nullptr, bool is_inter = false) {
        uint32_t ac_mask = 0u, dc_mask = 0u;
        unsigned n_ac = 0u;
        if (record) {
            if (is_inter) {
                for (unsigned b = 0; b < 16; ++b) {
                    const unsigned nz = record->nz[b];
                    if (!nz) continue;
                    if (nz == 1u && blocks[b][0] != 0) dc_mask |= (1u << b);
                    else { ac_mask |= (1u << b); ++n_ac; }
                }
                for (unsigned b = 16; b < 24; ++b) {
                    if (record->nz[b]) { ac_mask |= (1u << b); ++n_ac; }
                    else if (blocks[b][0] != 0) dc_mask |= (1u << b);
                }
            } else {
                for (unsigned b = 0; b < 24; ++b) {
                    if (record->nz[b]) { ac_mask |= (1u << b); ++n_ac; }
                    else if (blocks[b][0] != 0) dc_mask |= (1u << b);
                }
            }
        } else {
            for (unsigned b = 0; b < 24; ++b) {
                const int * __restrict__ bp = blocks[b];
                int ac_or = bp[1] | bp[2] | bp[3] | bp[4] | bp[5] | bp[6] | bp[7] |
                            bp[8] | bp[9] | bp[10] | bp[11] | bp[12] | bp[13] | bp[14] | bp[15];
                if (ac_or != 0) {
                    ac_mask |= (1u << b);
                    ++n_ac;
                } else if (bp[0] != 0) {
                    dc_mask |= (1u << b);
                }
            }
        }
        if (n_ac <= 8u) {
            if (dst != pred) std::memcpy(dst, pred, 384);
            uint32_t active = ac_mask | dc_mask;
            while (active) {
                const unsigned b = unsigned(__builtin_ctz(active));
                active &= active - 1u;
                unsigned off, stride;
                if (b < 16u) {
                    off = (b >> 2) * 64u + (b & 3u) * 4u;
                    stride = 16u;
                } else {
                    const unsigned c = b - 16u;
                    off = ((c >= 4u) ? 320u : 256u) + ((c & 2u) ? 32u : 0u) + ((c & 1u) ? 4u : 0u);
                    stride = 8u;
                }
                if (ac_mask & (1u << b)) {
                    scalar_idct4_add_block(dst + off, blocks[b], pred + off, stride);
                } else {
                    scalar_dc_add_block(dst + off, (blocks[b][0] + 32) >> 6, pred + off, stride);
                }
            }
            return;
        }
        begin(3);
        int32_t * __restrict__ t0 = tile[0];
        int32_t * __restrict__ t1 = tile[1];
        for (unsigned by = 0; by < 4; ++by) {
            for (unsigned bx = 0; bx < 4; ++bx) {
                const unsigned blk = by * 4 + bx;
                const unsigned lb = lane_base(blk);
                const unsigned off = by * 64 + bx * 4;
                pack_4x4_i32(t0 + lb, blocks[blk]);
                pack_4x4_u8(t1 + lb, pred + off, 16);
            }
        }
        for (unsigned p = 1; p < 3; ++p) {
            const unsigned poff = pixel_offset(p), bbase = block_offset(p);
            for (unsigned by = 0; by < 2; ++by) {
                for (unsigned bx = 0; bx < 2; ++bx) {
                    const unsigned blk = bbase + by * 2 + bx;
                    const unsigned lb = lane_base(blk);
                    const unsigned off = poff + by * 32 + bx * 4;
                    pack_4x4_i32(t0 + lb, blocks[blk]);
                    pack_4x4_u8(t1 + lb, pred + off, 8);
                }
            }
        }
        const int32_t * __restrict__ out = run(op_inverse, 3);
        for (unsigned by = 0; by < 4; ++by) {
            for (unsigned bx = 0; bx < 4; ++bx) {
                const unsigned lb = lane_base(by * 4 + bx);
                unpack_4x4_u8(dst + by * 64 + bx * 4, out + lb, 16);
            }
        }
        for (unsigned p = 1; p < 3; ++p) {
            const unsigned poff = pixel_offset(p), bbase = block_offset(p);
            for (unsigned by = 0; by < 2; ++by) {
                for (unsigned bx = 0; bx < 2; ++bx) {
                    const unsigned lb = lane_base(bbase + by * 2 + bx);
                    unpack_4x4_u8(dst + poff + by * 32 + bx * 4, out + lb, 8);
                }
            }
        }
        release();
    }

    static void finish() { signal(cmd_finish); }
};

}  // namespace h264enc
