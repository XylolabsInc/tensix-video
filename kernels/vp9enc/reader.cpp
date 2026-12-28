// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#if defined(VP9ENC_ROLE_WORKER) && !defined(VP9ENC_NO_WPP_LF)
#pragma GCC optimize("Os")
#else
#pragma GCC optimize("O2")
#endif

#if defined(VP9ENC_ROLE_WORKER)
#define VP9ENC_NO_TILE_WRITER
#elif defined(VP9ENC_ROLE_LF)
#define VP9ENC_NO_MC_ME
#define VP9ENC_NO_TILE_WRITER
#elif defined(VP9ENC_ROLE_BOOL)
#define VP9ENC_NO_MC_ME
#define VP9ENC_NO_TILE_WRITER
#endif

// VP9ENC_INCLUDE_TABLES
// VP9ENC_INCLUDE_BOOL
// VP9ENC_INCLUDE_MATH
// VP9ENC_INCLUDE_V2_TABLES
// VP9ENC_INCLUDE_V5_TABLES
// VP9ENC_INCLUDE_V3_TABLES
// VP9ENC_INCLUDE_V3_MATH
// VP9ENC_INCLUDE_V3_TILE
// VP9ENC_INCLUDE_COMMON

namespace {
using namespace vp9enc;

#if defined(VP9ENC_ROLE_WORKER) || defined(VP9ENC_ROLE_LF)

/* Reuses CB 9 memory after Phase A SB encoding finishes (zero extra L1 bytes). */
struct alignas(64) LoopScratch {
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hs_line[16];
    alignas(64) uint8_t mi_ref[64];
    alignas(64) uint8_t mi_bsize[64];
    alignas(64) uint8_t mi_skip[64];
    alignas(64) uint8_t prev_y[64][64];
    alignas(64) uint8_t dma_y[64][64];
    alignas(64) uint8_t top_y[4][64];
    alignas(64) uint8_t top_pair_u[4][64];
    alignas(64) uint8_t top_pair_v[4][64];
    alignas(64) uint8_t strip_u[32][64];
    alignas(64) uint8_t strip_v[32][64];
    alignas(64) uint8_t buf_a[1024];
    uint8_t tile[68][68];
    uint8_t even_u[32][32];
    uint8_t odd_u[32][32];
    uint8_t even_v[32][32];
    uint8_t odd_v[32][32];
};
static_assert(sizeof(LoopScratch) <= 65536u, "LoopScratch exceeds CB 9");

static inline uint32_t vp9v3_det_lf_level(uint32_t q) {
    uint32_t lf = q >> 2;
    return lf > 63u ? 63u : lf;
}

#endif /* VP9ENC_ROLE_WORKER || VP9ENC_ROLE_LF */

#if defined(VP9ENC_ROLE_WORKER)

#ifdef VP9ENC_NO_WPP_LF
#define VP9_HOT_OPT optimize("O2")
#else
#define VP9_HOT_OPT optimize("Os")
#endif

struct Vp9V3SkipCand {
    uint64_t cost;
    Vp9V3Mv mv;
    uint8_t mode, ref, skip, tx_size;
};

struct Vp9V3Cand16 {
    uint64_t cost;
    Vp9V3Mv mv;
    uint8_t mode, ref, skip, tx_size;
    uint8_t ry[16 * 16];
    uint8_t ru[8 * 8];
    uint8_t rv[8 * 8];
    int16_t ly[2][2][64];
    int16_t lu[64];
    int16_t lv[64];
};

struct Vp9V3Cand8 {
    uint64_t cost;
    Vp9V3Mv mv;
    uint8_t mode, ref, skip, tx_size;
    uint8_t ry[8 * 8];
    uint8_t ru[4 * 4];
    uint8_t rv[4 * 4];
    int16_t ly[64];
    int16_t lu[16];
    int16_t lv[16];
};

struct alignas(64) WorkerScratch {
    Vp9MeHandoff me;
    alignas(64) uint32_t ready_line[16];
    alignas(64) Vp9V3RateControl rc_tmp;
    alignas(64) uint8_t dma_page[PAGE_BYTES];
    alignas(64) Vp9V3SbMiMeta prev_mi;
    alignas(64) Vp9V3SbMiMeta abv_mi;
    alignas(64) Vp9V3SbMiMeta lft_mi;
    alignas(64) Vp9V3SbMiMeta al_mi;
    uint8_t abv_y[64], abv_u[32], abv_v[32];
    uint8_t lft_y[64], lft_u[32], lft_v[32];
    uint8_t al_y, al_u, al_v, pad_b;
    uint32_t cur_sb_seq;
    alignas(64) Vp9V3SbSource src;
    alignas(64) Vp9V3RefWindow rw;
    union {
        alignas(64) uint8_t dma_strip[32][192];
        struct {
            Vp9V3SkipCand c64;
            Vp9V3SkipCand c32;
            Vp9V3Cand16 c16;
            Vp9V3Cand8 c8;
            uint8_t py[16 * 16];
            uint8_t pu[32 * 32];
            uint8_t pv[32 * 32];
            uint8_t cry[16 * 16];
            uint8_t cru[8 * 8];
            uint8_t crv[8 * 8];
            uint8_t sy_b[16 * 16];
            uint8_t su_b[8 * 8];
            uint8_t sv_b[8 * 8];
            int16_t cly[2][2][64];
            int16_t clu[64];
            int16_t clv[64];
            uint8_t sb8[4][64];
            uint8_t pb8[4][64];
            uint8_t rb8[4][64];
            uint8_t im_scratch[71 * 64];
        } enc;
    } u;
};

static_assert(sizeof(Vp9V3SbMiMeta) == 384u, "Vp9V3SbMiMeta must be 384 B");
static_assert(sizeof(Vp9V3RateControl) == 64u, "Vp9V3RateControl must be 64 B");
static_assert(sizeof(Vp9V3SbRecord) == SB_SLOT_BYTES, "Vp9V3SbRecord must be 20480 B");
static_assert(offsetof(WorkerScratch, me) == 0u, "Vp9MeHandoff must sit at offset 0 of CB 9");
static_assert(sizeof(WorkerScratch) <= 65536u, "WorkerScratch exceeds CB 9 (64 KiB)");
static_assert(sizeof(LoopScratch) <= 65536u, "LoopScratch exceeds CB 9 (64 KiB)");

static inline void wait_brisc_me_ack(WorkerScratch *ws, uint32_t sb_seq) {
    for (;;) {
        invalidate_l1_cache();
        if (ws->me.ack_seq == sb_seq) break;
        asm volatile("nop");
    }
}

static inline bool wait_brisc_me_blk(WorkerScratch *ws, uint32_t sb_seq, unsigned idx, Vp9V3Mv *out_mv) {
    for (;;) {
        invalidate_l1_cache();
        if (ws->me.blk_tok[idx] == sb_seq) break;
        asm volatile("nop");
    }
    invalidate_l1_cache();
    if (ws->me.blk_valid[idx]) {
        *out_mv = ws->me.mv[idx];
        return true;
    }
    return false;
}
static_assert((offsetof(WorkerScratch, dma_page) & 63u) == 0u, "dma_page align");
static_assert((offsetof(WorkerScratch, prev_mi) & 63u) == 0u, "prev_mi align");
static_assert((offsetof(WorkerScratch, src) & 63u) == 0u, "src align");
static_assert((offsetof(WorkerScratch, u) & 63u) == 0u, "u align");
static_assert((offsetof(LoopScratch, mi_ref) & 63u) == 0u, "mi_ref align");
static_assert((offsetof(LoopScratch, prev_y) & 63u) == 0u, "prev_y align");
static_assert((offsetof(LoopScratch, dma_y) & 63u) == 0u, "dma_y align");
static_assert((offsetof(LoopScratch, buf_a) & 63u) == 0u, "buf_a align");

static inline int32_t *produce_tile(uint32_t cb) {
    cb_reserve_back(cb, 1);
    return reinterpret_cast<int32_t *>(get_write_ptr(cb));
}

static inline const int32_t *consume_tile(uint32_t cb) {
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    return reinterpret_cast<const int32_t *>(get_read_ptr(cb));
}

static inline void send_cmd(uint32_t cmd) {
    cb_reserve_back(4, 1);
    *reinterpret_cast<volatile int32_t *>(get_write_ptr(4)) = static_cast<int32_t>(cmd);
    fence_memory();
    cb_push_back(4, 1);
}

static inline int vp9v3_clamp_i(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline uint32_t vp9v3_lambda_from_ac_q(uint32_t ac_q) {
    uint32_t l = static_cast<uint32_t>((static_cast<uint64_t>(ac_q) * static_cast<uint64_t>(ac_q)) >> 9);
    return l ? l : 1u;
}

static inline void load_sfpu_code_and_quant(uint32_t base_q_idx) {
    constexpr uint32_t code_pages = get_compile_time_arg_val(CT_CODE_PAGES);
    const auto code_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_CODE_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_CODE_ADDR), CODE_PAGE_BYTES);
    cb_reserve_back(2, code_pages);
    uint32_t dst = get_write_ptr(2);
    for (uint32_t p = 0u; p < code_pages; ++p) {
        noc_async_read_page(p, code_acc, dst + p * CODE_PAGE_BYTES);
    }
    noc_async_read_barrier();
    fence_memory();
    cb_push_back(2, code_pages);

    uint32_t dc_q = vp9enc_dc_step[base_q_idx];
    uint32_t ac_q = vp9enc_ac_step[base_q_idx];
    uint32_t dc_rec = ((1u << 24) + dc_q - 1u) / dc_q;
    uint32_t ac_rec = ((1u << 24) + ac_q - 1u) / ac_q;
    uint32_t dc_bias = (dc_q * 5u) >> 4;
    uint32_t ac_bias = (ac_q * 5u) >> 4;
    uint32_t dc_t1 = (dc_q * 3u) >> 2;
    uint32_t ac_t1 = (ac_q * 7u) >> 3;

    int32_t *pred = produce_tile(1);
    for (unsigned r = 0u; r < 8u; ++r) {
        for (unsigned lane = 0u; lane < 32u; ++lane) {
            bool is_dc = (r == 0u && (lane & 14u) == 0u);
            pred[sfpu_word(r, lane)] = static_cast<int32_t>(is_dc ? dc_q : ac_q);
            pred[sfpu_word(8u + r, lane)] = static_cast<int32_t>(is_dc ? dc_bias : ac_bias);
            pred[sfpu_word(16u + r, lane)] = static_cast<int32_t>(is_dc ? dc_rec : ac_rec);
            pred[sfpu_word(24u + r, lane)] = static_cast<int32_t>(is_dc ? dc_t1 : ac_t1);
        }
    }
    fence_memory();
    cb_push_back(1, 1);
}

static inline uint32_t sse_u8(const uint8_t *a, const uint8_t *b, unsigned n) {
    uint32_t s = 0u;
    unsigned i = 0u;
    for (; i + 4u <= n; i += 4u) {
        int32_t d0 = static_cast<int32_t>(a[i + 0u]) - static_cast<int32_t>(b[i + 0u]);
        int32_t d1 = static_cast<int32_t>(a[i + 1u]) - static_cast<int32_t>(b[i + 1u]);
        int32_t d2 = static_cast<int32_t>(a[i + 2u]) - static_cast<int32_t>(b[i + 2u]);
        int32_t d3 = static_cast<int32_t>(a[i + 3u]) - static_cast<int32_t>(b[i + 3u]);
        s += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    }
    for (; i < n; ++i) {
        int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        s += static_cast<uint32_t>(d * d);
    }
    return s;
}

static inline void vp9v3_copy_8x8_strided(uint8_t * __restrict dst, unsigned d_str,
                                          const uint8_t * __restrict src, unsigned s_str) {
    if (d_str == 8u && s_str == 8u) {
        memcpy(dst, src, 64u);
    } else {
        for (unsigned r = 0u; r < 8u; ++r) memcpy(dst + r * d_str, src + r * s_str, 8u);
    }
}

/* 1-handshake dual-face fused 2D 8x8 SFPU batch using in-DST transpose_dest (1..8 blocks, 100% bit-exact). */
static __attribute__((noinline)) void vp9v3_sfpu_tx8_batch(
    unsigned n_blk,
    const uint8_t *const src_b[8], uint32_t src_str16_mask,
    const uint8_t *const pred_b[8], uint32_t pred_str16_mask,
    unsigned tx_type, uint32_t lambda,
    int16_t *const lvl_b[8],
    uint8_t *const rec_b[8], uint32_t rec_str16_mask,
    uint32_t nz_out[8], uint32_t sse_out[8], uint32_t bits_out[8],
    const uint32_t *pre_sse_skip = nullptr)
{
    static constexpr uint16_t kOff[8] = { 0u, 1u, 64u, 65u, 128u, 129u, 192u, 193u };
    static constexpr uint16_t g0_lb[8] = { 0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u };
    static constexpr uint16_t gb_in[4] = { 0u, 32u, 2u, 34u };
    static constexpr uint16_t gb_out[4] = { 0u, 2u, 32u, 34u };

    uint32_t r_adst = (tx_type == 2u || tx_type == 3u) ? 1u : 0u;
    uint32_t c_adst = (tx_type == 1u || tx_type == 3u) ? 1u : 0u;
    uint32_t sse_skip[8];
    uint8_t act_idx[8];
    unsigned n_act = 0u;
    const uint64_t blk_min_cost = static_cast<uint64_t>(lambda) * 6ULL;
    for (unsigned b = 0u; b < n_blk; ++b) {
        const unsigned s_str = ((src_str16_mask >> b) & 1u) ? 16u : 8u;
        const unsigned p_str = ((pred_str16_mask >> b) & 1u) ? 16u : 8u;
        const unsigned r_str = ((rec_str16_mask >> b) & 1u) ? 16u : 8u;
        uint32_t ss;
        if (pre_sse_skip && pre_sse_skip[b] != ~0u) {
            ss = pre_sse_skip[b];
        } else {
            const uint8_t * __restrict sb = src_b[b];
            const uint8_t * __restrict pb = pred_b[b];
            ss = 0u;
            for (unsigned r = 0u; r < 8u; ++r) {
                for (unsigned c = 0u; c < 8u; c += 4u) {
                    int32_t d0 = static_cast<int32_t>(sb[c + 0u]) - static_cast<int32_t>(pb[c + 0u]);
                    int32_t d1 = static_cast<int32_t>(sb[c + 1u]) - static_cast<int32_t>(pb[c + 1u]);
                    int32_t d2 = static_cast<int32_t>(sb[c + 2u]) - static_cast<int32_t>(pb[c + 2u]);
                    int32_t d3 = static_cast<int32_t>(sb[c + 3u]) - static_cast<int32_t>(pb[c + 3u]);
                    ss += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
                }
                sb += s_str; pb += p_str;
            }
        }
        sse_skip[b] = ss;
        if (static_cast<uint64_t>(ss) > blk_min_cost) {
            act_idx[n_act++] = static_cast<uint8_t>(b);
        } else {
            memset(lvl_b[b], 0, 64u * sizeof(int16_t));
            vp9v3_copy_8x8_strided(rec_b[b], r_str, pred_b[b], p_str);
            nz_out[b] = 0u;
            sse_out[b] = ss;
            bits_out[b] = 2u;
        }
    }
    if (n_act == 0u) return;

    int32_t * __restrict in0 = produce_tile(0);
    for (unsigned slot = 0u; slot < n_act; ++slot) {
        const unsigned b = act_idx[slot];
        const unsigned s_str = ((src_str16_mask >> b) & 1u) ? 16u : 8u;
        const unsigned p_str = ((pred_str16_mask >> b) & 1u) ? 16u : 8u;
        const uint8_t * __restrict sb = src_b[b];
        const uint8_t * __restrict pb = pred_b[b];
        const unsigned bo = ((slot & 4u) ? 512u : 0u) + gb_in[slot & 3u];
        for (unsigned r = 0u; r < 8u; ++r) {
            int32_t * __restrict ds = in0 + bo + g0_lb[r];
            int32_t * __restrict dp = ds + 256u;
            ds[0]   = sb[0]; ds[1]   = sb[1]; ds[64]  = sb[2]; ds[65]  = sb[3];
            ds[128] = sb[4]; ds[129] = sb[5]; ds[192] = sb[6]; ds[193] = sb[7];
            dp[0]   = pb[0]; dp[1]   = pb[1]; dp[64]  = pb[2]; dp[65]  = pb[3];
            dp[128] = pb[4]; dp[129] = pb[5]; dp[192] = pb[6]; dp[193] = pb[7];
            sb += s_str; pb += p_str;
        }
    }
    fence_memory();
    cb_push_back(0, 1);
    send_cmd(((n_act > 4u) ? 4u : 0u) | (r_adst << 1) | c_adst);

    const int32_t * __restrict out = consume_tile(16);
    for (unsigned slot = 0u; slot < n_act; ++slot) {
        const unsigned b = act_idx[slot];
        const unsigned s_str = ((src_str16_mask >> b) & 1u) ? 16u : 8u;
        const unsigned p_str = ((pred_str16_mask >> b) & 1u) ? 16u : 8u;
        const unsigned r_str = ((rec_str16_mask >> b) & 1u) ? 16u : 8u;
        int16_t * __restrict lb = lvl_b[b];
        const unsigned bo = ((slot & 4u) ? 512u : 0u) + gb_out[slot & 3u];
        uint32_t nz = 0u, nb = 0u;
        auto acc_lv = [&](int32_t lv) {
            if (lv != 0) {
                ++nz;
                uint32_t mag = static_cast<uint32_t>(lv < 0 ? -lv : lv);
                nb += 3u + (mag <= 3u ? mag : (4u + (31u - static_cast<uint32_t>(__builtin_clz(mag)))));
            }
        };
        for (unsigned r = 0u; r < 8u; ++r) {
            const int32_t * __restrict sr = out + kOff[r] + bo;
            int16_t * __restrict lr = lb + r * 8u;
            const int32_t v0 = sr[0], v1 = sr[16], v2 = sr[4],  v3 = sr[20];
            const int32_t v4 = sr[8], v5 = sr[24], v6 = sr[12], v7 = sr[28];
            lr[0] = static_cast<int16_t>(v0); lr[1] = static_cast<int16_t>(v1);
            lr[2] = static_cast<int16_t>(v2); lr[3] = static_cast<int16_t>(v3);
            lr[4] = static_cast<int16_t>(v4); lr[5] = static_cast<int16_t>(v5);
            lr[6] = static_cast<int16_t>(v6); lr[7] = static_cast<int16_t>(v7);
            if (v0 | v1 | v2 | v3) { acc_lv(v0); acc_lv(v1); acc_lv(v2); acc_lv(v3); }
            if (v4 | v5 | v6 | v7) { acc_lv(v4); acc_lv(v5); acc_lv(v6); acc_lv(v7); }
        }
        if (nz == 0u) {
            vp9v3_copy_8x8_strided(rec_b[b], r_str, pred_b[b], p_str);
            nz_out[b] = 0u;
            sse_out[b] = sse_skip[b];
            bits_out[b] = 2u;
            continue;
        }
        const uint64_t rate_pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(nb + 2u);
        if (static_cast<uint64_t>(sse_skip[b]) <= rate_pen) {
            memset(lb, 0, 64u * sizeof(int16_t));
            vp9v3_copy_8x8_strided(rec_b[b], r_str, pred_b[b], p_str);
            nz_out[b] = 0u;
            sse_out[b] = sse_skip[b];
            bits_out[b] = 2u;
            continue;
        }
        const uint32_t max_sse_coded = static_cast<uint32_t>(static_cast<uint64_t>(sse_skip[b]) - rate_pen);
        const uint8_t * __restrict sb = src_b[b];
        uint8_t * __restrict rb = rec_b[b];
        uint32_t sse_coded = 0u;
        for (unsigned r = 0u; r < 8u; ++r) {
            const int32_t * __restrict rr_in = out + 256u + kOff[r] + bo;
            uint8_t * __restrict rr = rb + r * r_str;
            const uint8_t * __restrict ss = sb + r * s_str;
            const uint8_t r0 = static_cast<uint8_t>(rr_in[0]),  r1 = static_cast<uint8_t>(rr_in[16]);
            const uint8_t r2 = static_cast<uint8_t>(rr_in[4]),  r3 = static_cast<uint8_t>(rr_in[20]);
            const uint8_t r4 = static_cast<uint8_t>(rr_in[8]),  r5 = static_cast<uint8_t>(rr_in[24]);
            const uint8_t r6 = static_cast<uint8_t>(rr_in[12]), r7 = static_cast<uint8_t>(rr_in[28]);
            rr[0] = r0; rr[1] = r1; rr[2] = r2; rr[3] = r3;
            rr[4] = r4; rr[5] = r5; rr[6] = r6; rr[7] = r7;
            const int32_t d0 = static_cast<int32_t>(ss[0]) - static_cast<int32_t>(r0);
            const int32_t d1 = static_cast<int32_t>(ss[1]) - static_cast<int32_t>(r1);
            const int32_t d2 = static_cast<int32_t>(ss[2]) - static_cast<int32_t>(r2);
            const int32_t d3 = static_cast<int32_t>(ss[3]) - static_cast<int32_t>(r3);
            const int32_t d4 = static_cast<int32_t>(ss[4]) - static_cast<int32_t>(r4);
            const int32_t d5 = static_cast<int32_t>(ss[5]) - static_cast<int32_t>(r5);
            const int32_t d6 = static_cast<int32_t>(ss[6]) - static_cast<int32_t>(r6);
            const int32_t d7 = static_cast<int32_t>(ss[7]) - static_cast<int32_t>(r7);
            sse_coded += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
                                               d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7);
            if (sse_coded >= max_sse_coded) break;
        }
        if (sse_coded >= max_sse_coded) {
            memset(lb, 0, 64u * sizeof(int16_t));
            vp9v3_copy_8x8_strided(rb, r_str, pred_b[b], p_str);
            nz_out[b] = 0u;
            sse_out[b] = sse_skip[b];
            bits_out[b] = 2u;
        } else {
            nz_out[b] = nz;
            sse_out[b] = sse_coded;
            bits_out[b] = nb + 2u;
        }
    }
    cb_pop_front(16, 1);
}

/* Compact RV32 4x4 DCT_DCT + DZ(5/16) + level-1 RDOQ + dequant + recon + BLK_ZERO (for 8x8 chroma). */
static __attribute__((noinline, VP9_HOT_OPT)) uint32_t vp9v3_tx4_rv32(
    const uint8_t src[16], const uint8_t pred[16],
    uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec, uint32_t lambda,
    int16_t levels[16], uint8_t recon[16],
    uint32_t *sse_out, uint32_t *sse_skip_out, uint32_t *bits_out)
{
    uint32_t sse_skip = sse_u8(src, pred, 16u);
    if (sse_skip_out) *sse_skip_out = sse_skip;
    if (static_cast<uint64_t>(sse_skip) <= static_cast<uint64_t>(lambda) * 6ULL) {
        memset(levels, 0, 16u * sizeof(int16_t));
        memcpy(recon, pred, 16u);
        *sse_out = sse_skip;
        *bits_out = 2u;
        return 0u;
    }
    int32_t tmp[16], coeff[16], dq[16], row[16];
    for (int r = 0; r < 4; ++r) {
        int32_t in[4], out[4];
        for (int c = 0; c < 4; ++c) {
            int32_t d = static_cast<int32_t>(src[r * 4 + c]) - static_cast<int32_t>(pred[r * 4 + c]);
            in[c] = d << 4;
        }
        vp9enc_fdct4_1d(in, out);
        for (int c = 0; c < 4; ++c) tmp[r * 4 + c] = (out[c] + 2) >> 2;
    }
    for (int c = 0; c < 4; ++c) {
        int32_t in[4], out[4];
        for (int r = 0; r < 4; ++r) in[r] = tmp[r * 4 + c];
        vp9enc_fdct4_1d(in, out);
        for (int r = 0; r < 4; ++r) coeff[r * 4 + c] = out[r];
    }
    uint32_t dc_bias = (dc_q * 5u) >> 4, ac_bias = (ac_q * 5u) >> 4;
    uint32_t dc_t1 = (dc_q * 3u) >> 2, ac_t1 = (ac_q * 7u) >> 3;
    uint32_t nz = 0u, nz_bits = 0u, row_mask = 0u;
    for (int i = 0; i < 16; ++i) {
        uint32_t t1 = (i == 0) ? dc_t1 : ac_t1;
        int32_t v = coeff[i];
        uint32_t a = static_cast<uint32_t>(v < 0 ? -v : v);
        if (a < t1) {
            levels[i] = 0;
            dq[i] = 0;
            continue;
        }
        uint32_t step = (i == 0) ? dc_q : ac_q;
        uint32_t bias = (i == 0) ? dc_bias : ac_bias;
        uint32_t rec24 = (i == 0) ? dc_rec : ac_rec;
        uint32_t mag = static_cast<uint32_t>((static_cast<uint64_t>(a + bias) * rec24) >> 24);
        int32_t lv = v < 0 ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
        levels[i] = static_cast<int16_t>(lv);
        dq[i] = lv * static_cast<int32_t>(step);
        if (mag) {
            ++nz;
            row_mask |= (1u << (i >> 2));
            nz_bits += 3u + (mag <= 3u ? mag : (4u + (31u - static_cast<uint32_t>(__builtin_clz(mag)))));
        }
    }
    const uint64_t rate_pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(nz_bits + 2u);
    if (!nz || static_cast<uint64_t>(sse_skip) <= rate_pen) {
        if (nz) memset(levels, 0, 16u * sizeof(int16_t));
        memcpy(recon, pred, 16u);
        *sse_out = sse_skip;
        *bits_out = 2u;
        return 0u;
    }
    const uint32_t max_sse_coded = static_cast<uint32_t>(static_cast<uint64_t>(sse_skip) - rate_pen);
    uint32_t sse_coded = 0u;
    if (nz == 1u && dq[0] != 0) {
        int32_t r0 = vp9enc_round2(dq[0] * 11585, 14);
        int32_t res_dc = (vp9enc_round2(r0 * 11585, 14) + 8) >> 4;
        for (int i = 0; i < 16; ++i) {
            int32_t p = static_cast<int32_t>(pred[i]) + res_dc;
            uint8_t rv = static_cast<uint8_t>(p < 0 ? 0 : p > 255 ? 255 : p);
            recon[i] = rv;
            int32_t d = static_cast<int32_t>(src[i]) - static_cast<int32_t>(rv);
            sse_coded += static_cast<uint32_t>(d * d);
        }
    } else {
        for (int r = 0; r < 4; ++r) {
            if (!(row_mask & (1u << r))) {
                row[r * 4 + 0] = row[r * 4 + 1] = row[r * 4 + 2] = row[r * 4 + 3] = 0;
                continue;
            }
            int32_t out[4];
            vp9enc_idct4_1d(dq + r * 4, out);
            for (int c = 0; c < 4; ++c) row[r * 4 + c] = out[c];
        }
        for (int c = 0; c < 4; ++c) {
            int32_t in[4], out[4];
            for (int r = 0; r < 4; ++r) in[r] = row[r * 4 + c];
            vp9enc_idct4_1d(in, out);
            for (int r = 0; r < 4; ++r) {
                int32_t p = static_cast<int32_t>(pred[r * 4 + c]) + ((out[r] + 8) >> 4);
                uint8_t rv = static_cast<uint8_t>(p < 0 ? 0 : p > 255 ? 255 : p);
                recon[r * 4 + c] = rv;
                int32_t d = static_cast<int32_t>(src[r * 4 + c]) - static_cast<int32_t>(rv);
                sse_coded += static_cast<uint32_t>(d * d);
            }
            if (sse_coded >= max_sse_coded) break;
        }
    }
    if (sse_coded >= max_sse_coded) {
        memset(levels, 0, 16u * sizeof(int16_t));
        memcpy(recon, pred, 16u);
        *sse_out = sse_skip;
        *bits_out = 2u;
        return 0u;
    }
    *sse_out = sse_coded;
    *bits_out = nz_bits + 2u;
    return nz;
}

template <class Access>
static __attribute__((noinline, optimize("Os"))) void read_sb_source(
    const Access &src_acc, uint32_t width, uint32_t height,
    uint32_t sbx, uint32_t sby, WorkerScratch *ws)
{
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1;
    const uint32_t ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const uint32_t lx_off = sbx * 64u;
    if (lx_off + 64u <= width) {
        for (uint32_t y = 0u; y < 64u; ++y) {
            uint32_t py = min_u32(sby * 64u + y, height - 1u);
            read_dram_bytes(src_acc, py * y_stride + lx_off, &ws->src.y[y * 64u], DMA_ALIGN);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    } else {
        uint32_t read_x = (lx_off < y_stride) ? lx_off : (y_stride - DMA_ALIGN);
        for (uint32_t y = 0u; y < 64u; ++y) {
            uint32_t py = min_u32(sby * 64u + y, height - 1u);
            read_dram_bytes(src_acc, py * y_stride + read_x, &ws->src.y[y * 64u], DMA_ALIGN);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t vis = (lx_off < width) ? (width - lx_off) : 0u;
        uint32_t base_col = lx_off - read_x;
        for (uint32_t y = 0u; y < 64u; ++y) {
            uint8_t *row = &ws->src.y[y * 64u];
            uint8_t last = row[base_col + (vis ? vis - 1u : 0u)];
            if (base_col != 0u) {
                for (uint32_t x = 0u; x < vis; ++x) row[x] = row[base_col + x];
            }
            for (uint32_t x = vis; x < 64u; ++x) row[x] = last;
        }
    }

    const uint32_t cx_off = sbx * 32u;
    const uint32_t c_read_x = (cx_off / DMA_ALIGN) * DMA_ALIGN;
    const uint32_t rx = (c_read_x < uv_stride) ? c_read_x : (uv_stride - DMA_ALIGN);
    const bool c_interior = (cx_off + 32u <= cw);
    const uint32_t c_delta = cx_off - rx;
    for (uint32_t plane = 0u; plane < 2u; ++plane) {
        const uint32_t p_off = plane ? v_off : u_off;
        uint8_t *dst_plane = plane ? ws->src.v : ws->src.u;
        for (uint32_t y = 0u; y < 32u; ++y) {
            uint32_t py = min_u32(sby * 32u + y, ch - 1u);
            read_dram_bytes(src_acc, p_off + py * uv_stride + rx, ws->u.dma_strip[y], DMA_ALIGN);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (c_interior) {
            for (uint32_t y = 0u; y < 32u; ++y) {
                const auto *sr = reinterpret_cast<const uint32_t *>(ws->u.dma_strip[y] + c_delta);
                auto *dr = reinterpret_cast<uint32_t *>(&dst_plane[y * 32u]);
                for (uint32_t w = 0u; w < 8u; ++w) dr[w] = sr[w];
            }
        } else {
            for (uint32_t y = 0u; y < 32u; ++y) {
                const uint8_t *sr = ws->u.dma_strip[y];
                uint8_t *dr = &dst_plane[y * 32u];
                for (uint32_t x = 0u; x < 32u; ++x) {
                    uint32_t px = min_u32(cx_off + x, cw - 1u);
                    dr[x] = sr[px - rx];
                }
            }
        }
    }
}

template <class Access>
static __attribute__((noinline, optimize("Os"))) void read_sb_ref_window(
    const Access &ref_acc, uint32_t width, uint32_t height,
    uint32_t sbx, uint32_t sby, WorkerScratch *ws)
{
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1;
    const uint32_t ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    int lx_lo = static_cast<int>(sbx * 64u) - 19;
    int ly_lo = static_cast<int>(sby * 64u) - 19;
    int min_x = vp9v3_clamp_i(lx_lo, 0, static_cast<int>(width) - 1);
    int max_x = vp9v3_clamp_i(lx_lo + 103, 0, static_cast<int>(width) - 1);
    uint32_t rx0 = (static_cast<uint32_t>(min_x) / DMA_ALIGN) * DMA_ALIGN;
    uint32_t rx1 = align_up(static_cast<uint32_t>(max_x) + 1u, DMA_ALIGN);
    if (rx1 > y_stride) rx1 = y_stride;
    uint32_t rlen = rx1 - rx0;
    const bool y_interior = (lx_lo >= 0 && lx_lo + 104 <= static_cast<int>(width));

    for (uint32_t base_r = 0u; base_r < 104u; base_r += 32u) {
        uint32_t batch = min_u32(32u, 104u - base_r);
        for (uint32_t i = 0u; i < batch; ++i) {
            uint32_t py = static_cast<uint32_t>(
                vp9v3_clamp_i(ly_lo + static_cast<int>(base_r + i), 0, static_cast<int>(height) - 1));
            read_dram_bytes(ref_acc, py * y_stride + rx0, ws->u.dma_strip[i], rlen);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (y_interior) {
            uint32_t off = static_cast<uint32_t>(lx_lo) - rx0;
            for (uint32_t i = 0u; i < batch; ++i) {
                memcpy(&ws->rw.y[(base_r + i) * 104u], ws->u.dma_strip[i] + off, 104u);
            }
        } else {
            for (uint32_t i = 0u; i < batch; ++i) {
                uint8_t *dst = &ws->rw.y[(base_r + i) * 104u];
                const uint8_t *sr = ws->u.dma_strip[i];
                for (uint32_t c = 0u; c < 104u; ++c) {
                    int px = vp9v3_clamp_i(lx_lo + static_cast<int>(c), 0, static_cast<int>(width) - 1);
                    dst[c] = sr[static_cast<uint32_t>(px) - rx0];
                }
            }
        }
    }

    int cx_lo = static_cast<int>(sbx * 32u) - 11;
    int cy_lo = static_cast<int>(sby * 32u) - 11;
    int cmin_x = vp9v3_clamp_i(cx_lo, 0, static_cast<int>(cw) - 1);
    int cmax_x = vp9v3_clamp_i(cx_lo + 55, 0, static_cast<int>(cw) - 1);
    uint32_t crx0 = (static_cast<uint32_t>(cmin_x) / DMA_ALIGN) * DMA_ALIGN;
    uint32_t crx1 = align_up(static_cast<uint32_t>(cmax_x) + 1u, DMA_ALIGN);
    if (crx1 > uv_stride) crx1 = uv_stride;
    uint32_t crlen = crx1 - crx0;
    const bool c_interior = (cx_lo >= 0 && cx_lo + 56 <= static_cast<int>(cw));

    for (uint32_t pl = 0u; pl < 2u; ++pl) {
        const uint32_t p_off = pl ? v_off : u_off;
        uint8_t *dst_pl = pl ? ws->rw.v : ws->rw.u;
        for (uint32_t base_r = 0u; base_r < 56u; base_r += 32u) {
            uint32_t batch = min_u32(32u, 56u - base_r);
            for (uint32_t i = 0u; i < batch; ++i) {
                uint32_t py = static_cast<uint32_t>(
                    vp9v3_clamp_i(cy_lo + static_cast<int>(base_r + i), 0, static_cast<int>(ch) - 1));
                read_dram_bytes(ref_acc, p_off + py * uv_stride + crx0, ws->u.dma_strip[i], crlen);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            if (c_interior) {
                uint32_t off = static_cast<uint32_t>(cx_lo) - crx0;
                for (uint32_t i = 0u; i < batch; ++i) {
                    memcpy(&dst_pl[(base_r + i) * 56u], ws->u.dma_strip[i] + off, 56u);
                }
            } else {
                for (uint32_t i = 0u; i < batch; ++i) {
                    uint8_t *dst = &dst_pl[(base_r + i) * 56u];
                    const uint8_t *sr = ws->u.dma_strip[i];
                    for (uint32_t c = 0u; c < 56u; ++c) {
                        int px = vp9v3_clamp_i(cx_lo + static_cast<int>(c), 0, static_cast<int>(cw) - 1);
                        dst[c] = sr[static_cast<uint32_t>(px) - crx0];
                    }
                }
            }
        }
    }
}

static __attribute__((noinline, VP9_HOT_OPT)) uint32_t sse_rect_u8(const uint8_t *a, unsigned a_str, const uint8_t *b, unsigned b_str, unsigned N, uint32_t limit = ~0u) {
    uint32_t s = 0u;
    for (unsigned r = 0u; r < N; ++r) {
        const uint8_t *ar = a + r * a_str;
        const uint8_t *br = b + r * b_str;
        for (unsigned c = 0u; c < N; c += 4u) {
            int32_t d0 = static_cast<int32_t>(ar[c + 0u]) - static_cast<int32_t>(br[c + 0u]);
            int32_t d1 = static_cast<int32_t>(ar[c + 1u]) - static_cast<int32_t>(br[c + 1u]);
            int32_t d2 = static_cast<int32_t>(ar[c + 2u]) - static_cast<int32_t>(br[c + 2u]);
            int32_t d3 = static_cast<int32_t>(ar[c + 3u]) - static_cast<int32_t>(br[c + 3u]);
            s += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        }
        if (s >= limit) return s;
    }
    return s;
}

static __attribute__((noinline, VP9_HOT_OPT)) uint32_t vp9v3_pick_intra_mode_sse(
    unsigned n, const uint8_t * __restrict sy,
    int have_above, int have_left,
    const uint8_t * __restrict top, const uint8_t * __restrict left, uint8_t tl,
    uint8_t *out_mode)
{
    const unsigned sh = (n == 8u) ? 3u : 4u;
    int dc;
    if (have_above && have_left) {
        uint32_t sum = n;
        for (unsigned i = 0u; i < n; ++i) sum += top[i] + left[i];
        dc = static_cast<int>(sum >> (sh + 1u));
    } else if (have_above) {
        uint32_t sum = n >> 1;
        for (unsigned i = 0u; i < n; ++i) sum += top[i];
        dc = static_cast<int>(sum >> sh);
    } else if (have_left) {
        uint32_t sum = n >> 1;
        for (unsigned i = 0u; i < n; ++i) sum += left[i];
        dc = static_cast<int>(sum >> sh);
    } else {
        dc = 128;
    }
    int av_arr[16];
    for (unsigned c = 0u; c < n; ++c) av_arr[c] = have_above ? static_cast<int>(top[c]) : 127;
    const int tlv = (have_above && have_left) ? static_cast<int>(tl) : (!have_above ? 127 : 129);
    uint32_t sum_sq = 0u, s_v = 0u, s_tm = 0u;
    int32_t tot_sum = 0, h_adj = 0;
    const int32_t ni = static_cast<int32_t>(n);
    for (unsigned r = 0u; r < n; ++r) {
        const uint8_t * __restrict sr = sy + r * n;
        const int lv = have_left ? static_cast<int>(left[r]) : 129;
        const int base = lv - tlv;
        int32_t row_sum = 0;
        for (unsigned c = 0u; c < n; ++c) {
            const int s = static_cast<int>(sr[c]);
            const int av = av_arr[c];
            row_sum += s;
            sum_sq += static_cast<uint32_t>(s * s);
            const int d1 = s - av;
            int tm = base + av;
            if (tm < 0) tm = 0; else if (tm > 255) tm = 255;
            const int d3 = s - tm;
            s_v  += static_cast<uint32_t>(d1 * d1);
            s_tm += static_cast<uint32_t>(d3 * d3);
        }
        tot_sum += row_sum;
        h_adj += ni * lv * lv - ((lv * row_sum) << 1);
    }
    const uint32_t s_dc = static_cast<uint32_t>(static_cast<int32_t>(sum_sq) + (ni * ni) * dc * dc - ((dc * tot_sum) << 1));
    const uint32_t s_h  = static_cast<uint32_t>(static_cast<int32_t>(sum_sq) + h_adj);
    uint32_t best = s_dc;
    uint8_t bm = 0u;
    if (s_v < best)  { best = s_v;  bm = 1u; }
    if (s_h < best)  { best = s_h;  bm = 2u; }
    if (s_tm < best) { best = s_tm; bm = 9u; }
    *out_mode = bm;
    return best;
}

static __attribute__((noinline, VP9_HOT_OPT)) void eval_skip_large_v3(
    WorkerScratch *ws, const Vp9V3SbRecord *rec,
    const Vp9V3SbMiMeta *abv_mi, const Vp9V3SbMiMeta *lft_mi, const Vp9V3SbMiMeta *al_mi,
    const Vp9V3SbMiMeta *prev_mi, int use_prev_mvs, int allow_hp,
    unsigned mi_rows, unsigned mi_cols, unsigned t_sbx0, unsigned t_sbx1,
    unsigned sbx, unsigned sby, unsigned bx_mi, unsigned by_mi, unsigned bsize,
    uint32_t lambda, uint64_t *out_cost, Vp9V3Mv *out_mv, uint8_t *out_mode)
{
    unsigned dim_mi = 1u << bsize;
    unsigned N = dim_mi * 8u, cN = N >> 1;
    unsigned lx0 = bx_mi * 8u, ly0 = by_mi * 8u, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    const uint8_t *sy0 = ws->src.y + ly0 * 64u + lx0;
    const uint8_t *su0 = ws->src.u + cly0 * 32u + clx0;
    const uint8_t *sv0 = ws->src.v + cly0 * 32u + clx0;

    Vp9V3Mv base[2];
    vp9v3_find_mv_cands_sb(&rec->mi, abv_mi, lft_mi, al_mi, prev_mi, use_prev_mvs, allow_hp,
                           mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, bx_mi, by_mi, dim_mi, dim_mi, base);
    Vp9V3Mv c_mv[3]; uint8_t c_mode[3]; int nc = 0;
    c_mode[nc] = VP9V3_MODE_ZERO; c_mv[nc] = {0, 0}; nc++;
    if ((base[0].row || base[0].col) && ((base[0].row & 7) == 0 && (base[0].col & 7) == 0) &&
        base[0].row >= -128 && base[0].row <= 128 && base[0].col >= -128 && base[0].col <= 128) {
        c_mode[nc] = VP9V3_MODE_NEAREST; c_mv[nc] = base[0]; nc++;
    }
    if ((base[1].row || base[1].col) && ((base[1].row & 7) == 0 && (base[1].col & 7) == 0) &&
        (base[1].row != base[0].row || base[1].col != base[0].col) &&
        base[1].row >= -128 && base[1].row <= 128 && base[1].col >= -128 && base[1].col <= 128) {
        c_mode[nc] = VP9V3_MODE_NEAR; c_mv[nc] = base[1]; nc++;
    }

    *out_cost = ~0ULL;
    for (int i = 0; i < nc; ++i) {
        uint32_t mb = (c_mode[i] == VP9V3_MODE_ZERO || c_mode[i] == VP9V3_MODE_NEAREST) ? 2u : 3u;
        uint64_t pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(mb + 2u);
        if (pen >= *out_cost) continue;
        uint64_t rem64 = *out_cost - pen;
        uint32_t rem = (rem64 > 0xffffffffULL) ? ~0u : static_cast<uint32_t>(rem64);
        int dy = c_mv[i].row >> 3, dx = c_mv[i].col >> 3;
        uint32_t sse_y = sse_rect_u8(sy0, 64u, ws->rw.y + (static_cast<int>(ly0) + 19 + dy) * 104 + (static_cast<int>(lx0) + 19 + dx), 104u, N, rem);
        if (sse_y >= rem) continue;
        uint32_t rem_uv = rem - sse_y;
        uint32_t sse_u, sse_v;
        if (((c_mv[i].row | c_mv[i].col) & 15) == 0) {
            int cdy = c_mv[i].row >> 4, cdx = c_mv[i].col >> 4;
            sse_u = sse_rect_u8(su0, 32u, ws->rw.u + (static_cast<int>(cly0) + 11 + cdy) * 56 + (static_cast<int>(clx0) + 11 + cdx), 56u, cN, rem_uv);
            if (sse_u >= rem_uv) continue;
            sse_v = sse_rect_u8(sv0, 32u, ws->rw.v + (static_cast<int>(cly0) + 11 + cdy) * 56 + (static_cast<int>(clx0) + 11 + cdx), 56u, cN, rem_uv - sse_u);
            if (sse_v >= rem_uv - sse_u) continue;
        } else {
            vp9v3_mc_chroma_win(ws->u.enc.pu, cN, cN, ws->rw.u, clx0, cly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
            sse_u = sse_rect_u8(su0, 32u, ws->u.enc.pu, cN, cN, rem_uv);
            if (sse_u >= rem_uv) continue;
            vp9v3_mc_chroma_win(ws->u.enc.pv, cN, cN, ws->rw.v, clx0, cly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
            sse_v = sse_rect_u8(sv0, 32u, ws->u.enc.pv, cN, cN, rem_uv - sse_u);
            if (sse_v >= rem_uv - sse_u) continue;
        }
        uint64_t cost = static_cast<uint64_t>(sse_y + sse_u + sse_v) + pen;
        if (cost < *out_cost) {
            *out_cost = cost; *out_mv = c_mv[i]; *out_mode = c_mode[i];
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void eval_b16_intra_v3(
    WorkerScratch *ws, const Vp9V3SbRecord *rec,
    int is_key, unsigned t_sbx0, unsigned sbx, unsigned sby,
    unsigned lx0, unsigned ly0, uint32_t lambda, Vp9V3Cand16 *best)
{
    const unsigned clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    const uint8_t *sy = ws->u.enc.sy_b, *su = ws->u.enc.su_b, *sv = ws->u.enc.sv_b;
    /* Intra evaluation (open-loop SSE picks best 1 of 4 modes -> batched SFPU!) */
    int has_ab = (sby > 0u || ly0 > 0u);
    int has_lf = (sbx > t_sbx0 || lx0 > 0u);
    uint8_t aby[16], lfy[16], abu[8], lfu[8], abv[8], lfv[8];
    uint8_t tly = 128u;
    if (has_ab) {
        if (ly0 == 0u) { memcpy(aby, ws->abv_y + lx0, 16u); memcpy(abu, ws->abv_u + clx0, 8u); memcpy(abv, ws->abv_v + clx0, 8u); }
        else { memcpy(aby, rec->recon_y + (ly0 - 1u) * 64u + lx0, 16u); memcpy(abu, rec->recon_u + (cly0 - 1u) * 32u + clx0, 8u); memcpy(abv, rec->recon_v + (cly0 - 1u) * 32u + clx0, 8u); }
    }
    if (has_lf) {
        if (lx0 == 0u) { memcpy(lfy, ws->lft_y + ly0, 16u); memcpy(lfu, ws->lft_u + cly0, 8u); memcpy(lfv, ws->lft_v + cly0, 8u); }
        else {
            for (unsigned r = 0u; r < 16u; ++r) lfy[r] = rec->recon_y[(ly0 + r) * 64u + (lx0 - 1u)];
            for (unsigned r = 0u; r < 8u; ++r) { lfu[r] = rec->recon_u[(cly0 + r) * 32u + (clx0 - 1u)]; lfv[r] = rec->recon_v[(cly0 + r) * 32u + (clx0 - 1u)]; }
        }
    }
    if (has_ab && has_lf) {
        if (ly0 == 0u && lx0 == 0u) tly = ws->al_y;
        else if (ly0 == 0u) tly = ws->abv_y[lx0 - 1u];
        else if (lx0 == 0u) tly = ws->lft_y[ly0 - 1u];
        else tly = rec->recon_y[(ly0 - 1u) * 64u + (lx0 - 1u)];
    }

    uint8_t best_im = 0u;
    uint32_t best_psse = vp9v3_pick_intra_mode_sse(16u, sy, has_ab, has_lf, aby, lfy, tly, &best_im);
    if (!is_key && static_cast<uint64_t>(best_psse) > best->cost * 3ULL) return;
    unsigned m = best_im;
    unsigned tx_type = vp9v3_mode_tx_type(m);

    vp9v3_predict_nxn(8u, 0u, has_ab, has_lf, abu, lfu, 128u, ws->u.enc.pu);
    vp9v3_predict_nxn(8u, 0u, has_ab, has_lf, abv, lfv, 128u, ws->u.enc.pv);
    vp9v3_predict_nxn(8u, m, has_ab, has_lf, aby, lfy, tly, ws->u.enc.pb8[0]);
    const uint8_t *sp[8], *pp[8]; int16_t *lp[8]; uint8_t *rp[8];
    uint32_t nzo[8], sseo[8], bito[8];
    uint32_t nz_uv, bits_uv, sse_uv_coded, nz_y = 0u, bits_y = 0u, sse_y = 0u;
    if (tx_type == 0u) {
        /* Batch U + V + Y(0,0) in ONE 3-block SFPU handshake (zero repack memcpy)! */
        sp[0] = su; pp[0] = ws->u.enc.pu; lp[0] = ws->u.enc.clu; rp[0] = ws->u.enc.cru;
        sp[1] = sv; pp[1] = ws->u.enc.pv; lp[1] = ws->u.enc.clv; rp[1] = ws->u.enc.crv;
        sp[2] = sy; pp[2] = ws->u.enc.pb8[0]; lp[2] = ws->u.enc.cly[0][0]; rp[2] = ws->u.enc.cry;
        vp9v3_sfpu_tx8_batch(3u, sp, 4u, pp, 0u, 0u, lambda, lp, rp, 4u, nzo, sseo, bito);
        nz_uv = nzo[0] + nzo[1]; bits_uv = bito[0] + bito[1]; sse_uv_coded = sseo[0] + sseo[1];
        nz_y += nzo[2]; bits_y += bito[2]; sse_y += sseo[2];
    } else {
        sp[0] = su; pp[0] = ws->u.enc.pu; lp[0] = ws->u.enc.clu; rp[0] = ws->u.enc.cru;
        sp[1] = sv; pp[1] = ws->u.enc.pv; lp[1] = ws->u.enc.clv; rp[1] = ws->u.enc.crv;
        vp9v3_sfpu_tx8_batch(2u, sp, 0u, pp, 0u, 0u, lambda, lp, rp, 0u, nzo, sseo, bito);
        nz_uv = nzo[0] + nzo[1]; bits_uv = bito[0] + bito[1]; sse_uv_coded = sseo[0] + sseo[1];
        sp[0] = sy; pp[0] = ws->u.enc.pb8[0]; lp[0] = ws->u.enc.cly[0][0]; rp[0] = ws->u.enc.cry;
        vp9v3_sfpu_tx8_batch(1u, sp, 1u, pp, 0u, tx_type, lambda, lp, rp, 1u, nzo, sseo, bito);
        nz_y += nzo[0]; bits_y += bito[0]; sse_y += sseo[0];
    }
    /* Wavefront 1: (0,1) and (1,0) in parallel (2-block SFPU batch!) */
    {
        uint8_t l8_01[8];
        for (unsigned r = 0u; r < 8u; ++r) l8_01[r] = ws->u.enc.cry[r * 16u + 7u];
        vp9v3_predict_nxn(8u, m, has_ab, 1, aby + 8u, l8_01, has_ab ? aby[7] : 128u, ws->u.enc.pb8[0]);
        vp9v3_predict_nxn(8u, m, 1, has_lf, ws->u.enc.cry + 7u * 16u, lfy + 8u, has_lf ? lfy[7] : 128u, ws->u.enc.pb8[1]);
        sp[0] = sy + 8u;   pp[0] = ws->u.enc.pb8[0]; lp[0] = ws->u.enc.cly[0][1]; rp[0] = ws->u.enc.cry + 8u;
        sp[1] = sy + 128u; pp[1] = ws->u.enc.pb8[1]; lp[1] = ws->u.enc.cly[1][0]; rp[1] = ws->u.enc.cry + 128u;
        vp9v3_sfpu_tx8_batch(2u, sp, 3u, pp, 0u, tx_type, lambda, lp, rp, 3u, nzo, sseo, bito);
        nz_y += nzo[0] + nzo[1]; bits_y += bito[0] + bito[1]; sse_y += sseo[0] + sseo[1];
    }
    /* Wavefront 2: (1,1) */
    {
        uint8_t l8_11[8];
        for (unsigned r = 0u; r < 8u; ++r) l8_11[r] = ws->u.enc.cry[(8u + r) * 16u + 7u];
        vp9v3_predict_nxn(8u, m, 1, 1, ws->u.enc.cry + 7u * 16u + 8u, l8_11, ws->u.enc.cry[7u * 16u + 7u], ws->u.enc.pb8[0]);
        sp[0] = sy + 136u; pp[0] = ws->u.enc.pb8[0]; lp[0] = ws->u.enc.cly[1][1]; rp[0] = ws->u.enc.cry + 136u;
        vp9v3_sfpu_tx8_batch(1u, sp, 1u, pp, 0u, tx_type, lambda, lp, rp, 1u, nzo, sseo, bito);
        nz_y += nzo[0]; bits_y += bito[0]; sse_y += sseo[0];
    }

    uint32_t is_skip = (nz_y == 0u && nz_uv == 0u);
    uint32_t mb = is_key ? 3u : 8u;
    uint32_t sse = sse_y + sse_uv_coded;
    uint32_t bits = mb + (is_skip ? 1u : (bits_y + bits_uv + 2u));
    uint64_t cost = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
    if (cost < best->cost) {
        best->cost = cost; best->ref = VP9V3_REF_INTRA; best->mode = static_cast<uint8_t>(m);
        best->skip = static_cast<uint8_t>(is_skip); best->tx_size = VP9V3_TX8; best->mv = {0, 0};
        memcpy(best->ry, ws->u.enc.cry, 256u);
        memcpy(best->ru, is_skip ? ws->u.enc.pu : ws->u.enc.cru, 64u);
        memcpy(best->rv, is_skip ? ws->u.enc.pv : ws->u.enc.crv, 64u);
        if (!is_skip) {
            memcpy(best->ly, ws->u.enc.cly, sizeof(best->ly));
            memcpy(best->lu, ws->u.enc.clu, 128u);
            memcpy(best->lv, ws->u.enc.clv, 128u);
        }
    }
}

static __attribute__((noinline, VP9_HOT_OPT)) void eval_b16_v3(
    WorkerScratch *ws, const Vp9V3SbRecord *rec,
    const Vp9V3SbMiMeta *abv_mi, const Vp9V3SbMiMeta *lft_mi, const Vp9V3SbMiMeta *al_mi,
    const Vp9V3SbMiMeta *prev_mi, int is_key, int use_prev_mvs, int allow_hp, int enable_subpel,
    unsigned mi_rows, unsigned mi_cols, unsigned t_sbx0, unsigned t_sbx1,
    unsigned sbx, unsigned sby, unsigned bx_mi, unsigned by_mi,
    uint32_t ac_q, uint32_t lambda, Vp9V3Cand16 *best)
{
    const unsigned lx0 = bx_mi * 8u, ly0 = by_mi * 8u, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    uint8_t *sy = ws->u.enc.sy_b, *su = ws->u.enc.su_b, *sv = ws->u.enc.sv_b;
    for (unsigned r = 0u; r < 16u; ++r) memcpy(sy + r * 16u, ws->src.y + (ly0 + r) * 64u + lx0, 16u);
    for (unsigned r = 0u; r < 8u; ++r) {
        memcpy(su + r * 8u, ws->src.u + (cly0 + r) * 32u + clx0, 8u);
        memcpy(sv + r * 8u, ws->src.v + (cly0 + r) * 32u + clx0, 8u);
    }

    best->cost = ~0ULL;
    if (!is_key) {
        Vp9V3Mv base[2];
        vp9v3_find_mv_cands_sb(&rec->mi, abv_mi, lft_mi, al_mi, prev_mi, use_prev_mvs, allow_hp,
                               mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, bx_mi, by_mi, 2u, 2u, base);
        Vp9V3Mv c_mv[4]; uint8_t c_mode[4]; int nc = 0;
        c_mode[nc] = VP9V3_MODE_ZERO; c_mv[nc] = {0, 0}; nc++;
        if ((base[0].row || base[0].col) && base[0].row >= -128 && base[0].row <= 128 && base[0].col >= -128 && base[0].col <= 128) {
            c_mode[nc] = VP9V3_MODE_NEAREST; c_mv[nc] = base[0]; nc++;
        }
        if ((base[1].row || base[1].col) && (base[1].row != base[0].row || base[1].col != base[0].col) &&
            base[1].row >= -128 && base[1].row <= 128 && base[1].col >= -128 && base[1].col <= 128) {
            c_mode[nc] = VP9V3_MODE_NEAR; c_mv[nc] = base[1]; nc++;
        }
        uint32_t win_mbits = 2u; uint8_t win_mode = VP9V3_MODE_ZERO; Vp9V3Mv win_mv = {0, 0};
        uint32_t win_skip_y_sse = ~0u, win_skip_uv_sse = ~0u, win_skip_u_sse = ~0u, win_skip_v_sse = ~0u;
        bool best_ry_loaded = false, best_uv_loaded = false;
        int win_bx_y = 0, win_by_y = 0, win_bx_c = 0, win_by_c = 0;
        uint64_t early_th = static_cast<uint64_t>(lambda) * 80ULL;
        for (int pass = 0; pass < 2; ++pass) {
            int i0 = pass ? nc : 0, i1 = nc;
            if (pass == 1) {
                if (best->cost <= early_th) break;
                unsigned b_idx = (by_mi >> 1) * 4u + (bx_mi >> 1);
                Vp9V3Mv me;
                Vp9V3Mv pm;
                bool used_pre = false;
                if (wait_brisc_me_blk(ws, ws->cur_sb_seq, b_idx, &pm)) {
                    int dr = int(pm.row) - int(base[0].row);
                    int dc = int(pm.col) - int(base[0].col);
                    if ((dr < 0 ? -dr : dr) + (dc < 0 ? -dc : dc) <= 32) {
                        me = pm;
                        used_pre = true;
                    }
                }
                if (!used_pre)
                    me = vp9v3_search_mv_win(ws->src.y, ws->rw.y, lx0, ly0, 16u, 16u, base[0], ac_q, allow_hp, enable_subpel);
                if ((me.row == 0 && me.col == 0) || (me.row == base[0].row && me.col == base[0].col) ||
                    (me.row == base[1].row && me.col == base[1].col)) break;
                c_mode[nc] = VP9V3_MODE_NEW; c_mv[nc] = me; i0 = nc; i1 = nc + 1; nc++;
            }
            for (int i = i0; i < i1; ++i) {
                uint32_t mb = (c_mode[i] == VP9V3_MODE_ZERO || c_mode[i] == VP9V3_MODE_NEAREST) ? 2u :
                              (c_mode[i] == VP9V3_MODE_NEAR) ? 3u : (3u + vp9v3_est_mv_diff_bits(c_mv[i], base[0], allow_hp));
                uint64_t pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(mb + 2u);
                if (pen >= best->cost) continue;
                uint64_t rem64 = best->cost - pen;
                uint32_t rem = (rem64 > 0xffffffffULL) ? ~0u : static_cast<uint32_t>(rem64);
                int int_y = ((c_mv[i].row | c_mv[i].col) & 7) == 0;
                int by_y = static_cast<int>(ly0) + 19 + (c_mv[i].row >> 3);
                int bx_y = static_cast<int>(lx0) + 19 + (c_mv[i].col >> 3);
                uint32_t sse_y;
                if (int_y) {
                    sse_y = sse_rect_u8(sy, 16u, ws->rw.y + by_y * 104 + bx_y, 104u, 16u, rem);
                } else {
                    vp9v3_mc_luma_win(ws->u.enc.py, 16u, 16u, ws->rw.y, lx0, ly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
                    sse_y = sse_rect_u8(sy, 16u, ws->u.enc.py, 16u, 16u, rem);
                }
                if (sse_y >= rem) continue;
                uint32_t rem_uv = rem - sse_y;
                int int_uv = ((c_mv[i].row | c_mv[i].col) & 15) == 0;
                int by_c = static_cast<int>(cly0) + 11 + (c_mv[i].row >> 4);
                int bx_c = static_cast<int>(clx0) + 11 + (c_mv[i].col >> 4);
                uint32_t sse_u, sse_v;
                if (int_uv) {
                    sse_u = sse_rect_u8(su, 8u, ws->rw.u + by_c * 56 + bx_c, 56u, 8u, rem_uv);
                    if (sse_u >= rem_uv) continue;
                    sse_v = sse_rect_u8(sv, 8u, ws->rw.v + by_c * 56 + bx_c, 56u, 8u, rem_uv - sse_u);
                    if (sse_v >= rem_uv - sse_u) continue;
                } else {
                    vp9v3_mc_chroma_win(ws->u.enc.pu, 8u, 8u, ws->rw.u, clx0, cly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
                    sse_u = sse_rect_u8(su, 8u, ws->u.enc.pu, 8u, 8u, rem_uv);
                    if (sse_u >= rem_uv) continue;
                    vp9v3_mc_chroma_win(ws->u.enc.pv, 8u, 8u, ws->rw.v, clx0, cly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
                    sse_v = sse_rect_u8(sv, 8u, ws->u.enc.pv, 8u, 8u, rem_uv - sse_u);
                    if (sse_v >= rem_uv - sse_u) continue;
                }
                uint32_t sse_uv = sse_u + sse_v;
                uint32_t sse = sse_y + sse_uv;
                uint64_t cost = static_cast<uint64_t>(sse) + pen;
                if (cost < best->cost) {
                    best->cost = cost; win_mbits = mb; win_mode = c_mode[i]; win_mv = c_mv[i];
                    win_skip_y_sse = sse_y; win_skip_uv_sse = sse_uv;
                    win_skip_u_sse = sse_u; win_skip_v_sse = sse_v;
                    best->ref = VP9V3_REF_LAST; best->mode = win_mode; best->skip = 1u; best->tx_size = VP9V3_TX8; best->mv = win_mv;
                    if (int_y) {
                        win_bx_y = bx_y; win_by_y = by_y; best_ry_loaded = false;
                    } else {
                        memcpy(best->ry, ws->u.enc.py, 256u); best_ry_loaded = true;
                    }
                    if (int_uv) {
                        win_bx_c = bx_c; win_by_c = by_c; best_uv_loaded = false;
                    } else {
                        memcpy(best->ru, ws->u.enc.pu, 64u); memcpy(best->rv, ws->u.enc.pv, 64u); best_uv_loaded = true;
                    }
                }
            }
        }
        if (!best_ry_loaded) {
            for (unsigned r = 0u; r < 16u; ++r) memcpy(best->ry + r * 16u, ws->rw.y + (win_by_y + static_cast<int>(r)) * 104 + win_bx_y, 16u);
        }
        if (!best_uv_loaded) {
            for (unsigned r = 0u; r < 8u; ++r) {
                memcpy(best->ru + r * 8u, ws->rw.u + (win_by_c + static_cast<int>(r)) * 56 + win_bx_c, 8u);
                memcpy(best->rv + r * 8u, ws->rw.v + (win_by_c + static_cast<int>(r)) * 56 + win_bx_c, 8u);
            }
        }
        /* Coded residual on winning MV: single dual-face 6-block SFPU batch (4 Y + U + V), zero repack memcpy! */
        if (static_cast<uint64_t>(win_skip_y_sse + win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 17ULL) {
            const uint8_t *sp[8], *pp[8]; int16_t *lp[8]; uint8_t *rp[8];
            uint32_t nzo[8], sseo[8], bito[8], pre_sse[8];
            unsigned nb_blk = 0u;
            uint32_t s_mask = 0u;
            uint32_t nz = 0u, bits = win_mbits + 3u, sse = 0u;
            int do_y = (static_cast<uint64_t>(win_skip_y_sse) > static_cast<uint64_t>(lambda) * 6ULL);
            int do_uv = (static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 6ULL);
            if (do_y) {
                for (unsigned b = 0u; b < 4u; ++b) {
                    unsigned dy = b >> 1, dx = b & 1u;
                    unsigned off = dy * 128u + dx * 8u;
                    sp[nb_blk] = sy + off; pp[nb_blk] = best->ry + off;
                    lp[nb_blk] = ws->u.enc.cly[dy][dx]; rp[nb_blk] = ws->u.enc.cry + off;
                    pre_sse[nb_blk] = ~0u;
                    s_mask |= (1u << nb_blk);
                    ++nb_blk;
                }
            } else {
                memset(ws->u.enc.cly, 0, sizeof(ws->u.enc.cly));
                memcpy(ws->u.enc.cry, best->ry, 256u);
                bits += 8u; sse += win_skip_y_sse;
            }
            if (do_uv) {
                sp[nb_blk] = su; pp[nb_blk] = best->ru; lp[nb_blk] = ws->u.enc.clu; rp[nb_blk] = ws->u.enc.cru; pre_sse[nb_blk] = win_skip_u_sse; ++nb_blk;
                sp[nb_blk] = sv; pp[nb_blk] = best->rv; lp[nb_blk] = ws->u.enc.clv; rp[nb_blk] = ws->u.enc.crv; pre_sse[nb_blk] = win_skip_v_sse; ++nb_blk;
            } else {
                memset(ws->u.enc.clu, 0, 128u); memset(ws->u.enc.clv, 0, 128u);
                memcpy(ws->u.enc.cru, best->ru, 64u); memcpy(ws->u.enc.crv, best->rv, 64u);
                bits += 4u; sse += win_skip_uv_sse;
            }
            if (nb_blk) {
                vp9v3_sfpu_tx8_batch(nb_blk, sp, s_mask, pp, s_mask, 0u, lambda, lp, rp, s_mask, nzo, sseo, bito, pre_sse);
                for (unsigned b = 0u; b < nb_blk; ++b) {
                    nz += nzo[b]; sse += sseo[b]; bits += bito[b];
                }
            }
            if (nz) {
                uint64_t cost = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
                if (cost < best->cost) {
                    best->cost = cost; best->ref = VP9V3_REF_LAST; best->mode = win_mode; best->skip = 0u; best->tx_size = VP9V3_TX8; best->mv = win_mv;
                    memcpy(best->ry, ws->u.enc.cry, 256u); memcpy(best->ru, ws->u.enc.cru, 64u); memcpy(best->rv, ws->u.enc.crv, 64u);
                    memcpy(best->ly, ws->u.enc.cly, sizeof(best->ly)); memcpy(best->lu, ws->u.enc.clu, 128u); memcpy(best->lv, ws->u.enc.clv, 128u);
                }
            }
        }
        if (best->cost <= static_cast<uint64_t>(lambda) * 300ULL) return;
    }

    eval_b16_intra_v3(ws, rec, is_key, t_sbx0, sbx, sby, lx0, ly0, lambda, best);
}

static __attribute__((noinline, optimize("Os"))) void eval_b8_intra_v3(
    WorkerScratch *ws, const Vp9V3SbRecord *rec,
    const uint8_t *sy, const uint8_t *su, const uint8_t *sv,
    int is_key, unsigned t_sbx0, unsigned sbx, unsigned sby,
    unsigned lx0, unsigned ly0,
    uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec,
    uint32_t lambda, uint64_t b8_limit, Vp9V3Cand8 *best)
{
    const unsigned clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    int has_ab = (sby > 0u || ly0 > 0u);
    int has_lf = (sbx > t_sbx0 || lx0 > 0u);
    uint8_t aby[8], lfy[8], abu[4], lfu[4], abv[4], lfv[4];
    uint8_t tly = 128u;
    if (has_ab) {
        if (ly0 == 0u) { memcpy(aby, ws->abv_y + lx0, 8u); memcpy(abu, ws->abv_u + clx0, 4u); memcpy(abv, ws->abv_v + clx0, 4u); }
        else { memcpy(aby, rec->recon_y + (ly0 - 1u) * 64u + lx0, 8u); memcpy(abu, rec->recon_u + (cly0 - 1u) * 32u + clx0, 4u); memcpy(abv, rec->recon_v + (cly0 - 1u) * 32u + clx0, 4u); }
    }
    if (has_lf) {
        if (lx0 == 0u) { memcpy(lfy, ws->lft_y + ly0, 8u); memcpy(lfu, ws->lft_u + cly0, 4u); memcpy(lfv, ws->lft_v + cly0, 4u); }
        else {
            for (unsigned r = 0u; r < 8u; ++r) lfy[r] = rec->recon_y[(ly0 + r) * 64u + (lx0 - 1u)];
            for (unsigned r = 0u; r < 4u; ++r) { lfu[r] = rec->recon_u[(cly0 + r) * 32u + (clx0 - 1u)]; lfv[r] = rec->recon_v[(cly0 + r) * 32u + (clx0 - 1u)]; }
        }
    }
    if (has_ab && has_lf) {
        if (ly0 == 0u && lx0 == 0u) tly = ws->al_y;
        else if (ly0 == 0u) tly = ws->abv_y[lx0 - 1u];
        else if (lx0 == 0u) tly = ws->lft_y[ly0 - 1u];
        else tly = rec->recon_y[(ly0 - 1u) * 64u + (lx0 - 1u)];
    }

    uint8_t best_im = 0u;
    uint32_t best_psse = vp9v3_pick_intra_mode_sse(8u, sy, has_ab, has_lf, aby, lfy, tly, &best_im);
    if (!is_key && static_cast<uint64_t>(best_psse) > best->cost * 3ULL) return;
    uint8_t best_py[64];
    vp9v3_predict_nxn(8u, best_im, has_ab, has_lf, aby, lfy, tly, best_py);

    unsigned m = best_im;
    unsigned tx_type = vp9v3_mode_tx_type(m);
    uint8_t cry[64]; int16_t cly[64];
    const uint8_t *sp[8] = {sy};
    const uint8_t *pp[8] = {best_py};
    int16_t *lp[8] = {cly};
    uint8_t *rp[8] = {cry};
    uint32_t nzo[8], sseo[8], bito[8];
    vp9v3_sfpu_tx8_batch(1u, sp, 0u, pp, 0u, tx_type, lambda, lp, rp, 0u, nzo, sseo, bito);
    uint32_t nz_y = nzo[0];
    uint32_t bits_y = bito[0];
    uint32_t mb = is_key ? 3u : 8u;
    uint64_t cut = (best->cost < b8_limit) ? best->cost : b8_limit;
    uint64_t min_intra = static_cast<uint64_t>(sseo[0]) +
                         static_cast<uint64_t>(lambda) * static_cast<uint64_t>(mb + (nz_y ? (bits_y + 6u) : 1u));
    if (min_intra >= cut) return;

    uint8_t pu[16], pv[16], cru[16], crv[16];
    int16_t clu[16], clv[16];
    vp9v3_predict_nxn(4u, 0u, has_ab, has_lf, abu, lfu, 128u, pu);
    vp9v3_predict_nxn(4u, 0u, has_ab, has_lf, abv, lfv, 128u, pv);
    uint32_t su_c, sv_c, su_s, sv_s, bu_c, bv_c;
    uint32_t nz_uv = vp9v3_tx4_rv32(su, pu, dc_q, ac_q, dc_rec, ac_rec, lambda, clu, cru, &su_c, &su_s, &bu_c)
                   + vp9v3_tx4_rv32(sv, pv, dc_q, ac_q, dc_rec, ac_rec, lambda, clv, crv, &sv_c, &sv_s, &bv_c);
    uint32_t bits_uv = bu_c + bv_c;
    uint32_t sse_uv_coded = su_c + sv_c;
    uint32_t sse_uv_skip  = su_s + sv_s;
    uint32_t is_skip = (nz_y == 0u && nz_uv == 0u);
    uint32_t sse = sseo[0] + (is_skip ? sse_uv_skip : sse_uv_coded);
    uint32_t bits = mb + (is_skip ? 1u : (bits_y + bits_uv + 2u));
    uint64_t cost = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
    if (cost < best->cost) {
        best->cost = cost; best->ref = VP9V3_REF_INTRA; best->mode = static_cast<uint8_t>(m);
        best->skip = static_cast<uint8_t>(is_skip); best->tx_size = VP9V3_TX8; best->mv = {0, 0};
        memcpy(best->ry, cry, 64u);
        memcpy(best->ru, is_skip ? pu : cru, 16u);
        memcpy(best->rv, is_skip ? pv : crv, 16u);
        if (!is_skip) {
            memcpy(best->ly, cly, 128u);
            memcpy(best->lu, clu, 32u);
            memcpy(best->lv, clv, 32u);
        }
    }
}

static __attribute__((noinline, VP9_HOT_OPT)) void eval_b8_v3(
    WorkerScratch *ws, const Vp9V3SbRecord *rec,
    const Vp9V3SbMiMeta *abv_mi, const Vp9V3SbMiMeta *lft_mi, const Vp9V3SbMiMeta *al_mi,
    const Vp9V3SbMiMeta *prev_mi, int is_key, int use_prev_mvs, int allow_hp, int enable_subpel,
    unsigned mi_rows, unsigned mi_cols, unsigned t_sbx0, unsigned t_sbx1,
    unsigned sbx, unsigned sby, unsigned bx_mi, unsigned by_mi,
    uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec, uint32_t lambda,
    uint64_t b8_limit, Vp9V3Cand8 *best)
{
    const unsigned lx0 = bx_mi * 8u, ly0 = by_mi * 8u, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    uint8_t sy[64], su[16], sv[16];
    for (unsigned r = 0u; r < 8u; ++r) memcpy(sy + r * 8u, ws->src.y + (ly0 + r) * 64u + lx0, 8u);
    for (unsigned r = 0u; r < 4u; ++r) {
        memcpy(su + r * 4u, ws->src.u + (cly0 + r) * 32u + clx0, 4u);
        memcpy(sv + r * 4u, ws->src.v + (cly0 + r) * 32u + clx0, 4u);
    }

    best->cost = ~0ULL;
    if (!is_key) {
        Vp9V3Mv base[2];
        vp9v3_find_mv_cands_sb(&rec->mi, abv_mi, lft_mi, al_mi, prev_mi, use_prev_mvs, allow_hp,
                               mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, bx_mi, by_mi, 1u, 1u, base);
        Vp9V3Mv c_mv[4]; uint8_t c_mode[4]; int nc = 0;
        c_mode[nc] = VP9V3_MODE_ZERO; c_mv[nc] = {0, 0}; nc++;
        if ((base[0].row || base[0].col) && base[0].row >= -128 && base[0].row <= 128 && base[0].col >= -128 && base[0].col <= 128) {
            c_mode[nc] = VP9V3_MODE_NEAREST; c_mv[nc] = base[0]; nc++;
        }
        if ((base[1].row || base[1].col) && (base[1].row != base[0].row || base[1].col != base[0].col) &&
            base[1].row >= -128 && base[1].row <= 128 && base[1].col >= -128 && base[1].col <= 128) {
            c_mode[nc] = VP9V3_MODE_NEAR; c_mv[nc] = base[1]; nc++;
        }
        uint32_t win_mbits = 2u; uint8_t win_mode = VP9V3_MODE_ZERO; Vp9V3Mv win_mv = {0, 0};
        uint32_t win_skip_y_sse = ~0u, win_skip_uv_sse = ~0u;
        bool best_ry_loaded = false, best_uv_loaded = false;
        int win_bx_y = 0, win_by_y = 0, win_bx_c = 0, win_by_c = 0;
        uint8_t py[64], pu[16], pv[16];
        for (int i = 0; i < nc; ++i) {
            uint32_t mb = (c_mode[i] == VP9V3_MODE_ZERO || c_mode[i] == VP9V3_MODE_NEAREST) ? 2u : 3u;
            uint64_t pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(mb + 2u);
            if (pen >= best->cost) continue;
            uint64_t rem64 = best->cost - pen;
            uint32_t rem = (rem64 > 0xffffffffULL) ? ~0u : static_cast<uint32_t>(rem64);
            int int_y = ((c_mv[i].row | c_mv[i].col) & 7) == 0;
            int by_y = static_cast<int>(ly0) + 19 + (c_mv[i].row >> 3);
            int bx_y = static_cast<int>(lx0) + 19 + (c_mv[i].col >> 3);
            uint32_t sse_y;
            if (int_y) {
                sse_y = sse_rect_u8(sy, 8u, ws->rw.y + by_y * 104 + bx_y, 104u, 8u, rem);
            } else {
                vp9v3_mc_luma_win(py, 8u, 8u, ws->rw.y, lx0, ly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
                sse_y = sse_rect_u8(sy, 8u, py, 8u, 8u, rem);
            }
            if (sse_y >= rem) continue;
            uint32_t rem_uv = rem - sse_y;
            int int_uv = ((c_mv[i].row | c_mv[i].col) & 15) == 0;
            int by_c = static_cast<int>(cly0) + 11 + (c_mv[i].row >> 4);
            int bx_c = static_cast<int>(clx0) + 11 + (c_mv[i].col >> 4);
            uint32_t sse_u, sse_v;
            if (int_uv) {
                sse_u = sse_rect_u8(su, 4u, ws->rw.u + by_c * 56 + bx_c, 56u, 4u, rem_uv);
                if (sse_u >= rem_uv) continue;
                sse_v = sse_rect_u8(sv, 4u, ws->rw.v + by_c * 56 + bx_c, 56u, 4u, rem_uv - sse_u);
                if (sse_v >= rem_uv - sse_u) continue;
            } else {
                vp9v3_mc_chroma_win(pu, 4u, 4u, ws->rw.u, clx0, cly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
                sse_u = sse_u8(su, pu, 16u);
                if (sse_u >= rem_uv) continue;
                vp9v3_mc_chroma_win(pv, 4u, 4u, ws->rw.v, clx0, cly0, c_mv[i].row, c_mv[i].col, ws->u.enc.im_scratch);
                sse_v = sse_u8(sv, pv, 16u);
                if (sse_v >= rem_uv - sse_u) continue;
            }
            uint32_t sse_uv = sse_u + sse_v;
            uint32_t sse = sse_y + sse_uv;
            uint64_t cost = static_cast<uint64_t>(sse) + pen;
            if (cost < best->cost) {
                best->cost = cost; win_mbits = mb; win_mode = c_mode[i]; win_mv = c_mv[i];
                win_skip_y_sse = sse_y; win_skip_uv_sse = sse_uv;
                best->ref = VP9V3_REF_LAST; best->mode = win_mode; best->skip = 1u; best->tx_size = VP9V3_TX4; best->mv = win_mv;
                if (int_y) {
                    win_bx_y = bx_y; win_by_y = by_y; best_ry_loaded = false;
                } else {
                    memcpy(best->ry, py, 64u); best_ry_loaded = true;
                }
                if (int_uv) {
                    win_bx_c = bx_c; win_by_c = by_c; best_uv_loaded = false;
                } else {
                    memcpy(best->ru, pu, 16u); memcpy(best->rv, pv, 16u); best_uv_loaded = true;
                }
            }
        }
        if (!best_ry_loaded) {
            for (unsigned r = 0u; r < 8u; ++r) memcpy(best->ry + r * 8u, ws->rw.y + (win_by_y + static_cast<int>(r)) * 104 + win_bx_y, 8u);
        }
        if (!best_uv_loaded) {
            for (unsigned r = 0u; r < 4u; ++r) {
                memcpy(best->ru + r * 4u, ws->rw.u + (win_by_c + static_cast<int>(r)) * 56 + win_bx_c, 4u);
                memcpy(best->rv + r * 4u, ws->rw.v + (win_by_c + static_cast<int>(r)) * 56 + win_bx_c, 4u);
            }
        }
        if (static_cast<uint64_t>(win_skip_y_sse + win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 11ULL) {
            uint8_t cry[64], cru[16], crv[16];
            int16_t cly[64], clu[16], clv[16];
            uint32_t nz = 0u, sse_y_c = win_skip_y_sse, bits_y_c = 2u;
            if (static_cast<uint64_t>(win_skip_y_sse) > static_cast<uint64_t>(lambda) * 6ULL) {
                const uint8_t *sp[8] = {sy};
                const uint8_t *pp[8] = {best->ry};
                int16_t *lp[8] = {cly};
                uint8_t *rp[8] = {cry};
                uint32_t nzo[8], sseo[8], bito[8];
                uint32_t pre_sse[8] = {win_skip_y_sse};
                vp9v3_sfpu_tx8_batch(1u, sp, 0u, pp, 0u, 0u, lambda, lp, rp, 0u, nzo, sseo, bito, pre_sse);
                nz = nzo[0]; sse_y_c = sseo[0]; bits_y_c = bito[0];
            } else {
                memset(cly, 0, sizeof(cly));
                memcpy(cry, best->ry, 64u);
            }
            uint64_t min_inter_c = static_cast<uint64_t>(sse_y_c) +
                                   static_cast<uint64_t>(lambda) * static_cast<uint64_t>(win_mbits + 3u + bits_y_c + 4u);
            if (min_inter_c < best->cost) {
                uint32_t sse_uv_c = win_skip_uv_sse, bits_uv_c = 4u;
                if (static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 6ULL &&
                    (nz != 0u || static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 11ULL)) {
                    uint32_t su_c, sv_c, bu_c, bv_c;
                    nz += vp9v3_tx4_rv32(su, best->ru, dc_q, ac_q, dc_rec, ac_rec, lambda, clu, cru, &su_c, nullptr, &bu_c);
                    nz += vp9v3_tx4_rv32(sv, best->rv, dc_q, ac_q, dc_rec, ac_rec, lambda, clv, crv, &sv_c, nullptr, &bv_c);
                    sse_uv_c = su_c + sv_c;
                    bits_uv_c = bu_c + bv_c;
                } else {
                    memset(clu, 0, sizeof(clu)); memset(clv, 0, sizeof(clv));
                    memcpy(cru, best->ru, 16u); memcpy(crv, best->rv, 16u);
                }
                if (nz) {
                    uint32_t bits = win_mbits + 3u + bits_y_c + bits_uv_c;
                    uint32_t sse = sse_y_c + sse_uv_c;
                    uint64_t cost = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
                    if (cost < best->cost) {
                        best->cost = cost; best->ref = VP9V3_REF_LAST; best->mode = win_mode; best->skip = 0u; best->tx_size = VP9V3_TX8; best->mv = win_mv;
                        memcpy(best->ry, cry, 64u); memcpy(best->ru, cru, 16u); memcpy(best->rv, crv, 16u);
                        memcpy(best->ly, cly, 128u); memcpy(best->lu, clu, 32u); memcpy(best->lv, clv, 32u);
                    }
                }
            }
        }
        if (best->cost <= static_cast<uint64_t>(lambda) * 300ULL) return;
    }

    eval_b8_intra_v3(ws, rec, sy, su, sv, is_key, t_sbx0, sbx, sby, lx0, ly0,
                     dc_q, ac_q, dc_rec, ac_rec, lambda, b8_limit, best);
}

static __attribute__((noinline, VP9_HOT_OPT)) void commit_skip_large_v3(
    WorkerScratch *ws, Vp9V3SbRecord *rec, unsigned bx_mi, unsigned by_mi, unsigned bsize,
    uint8_t mode, Vp9V3Mv mv)
{
    unsigned dim_mi = 1u << bsize;
    unsigned N = dim_mi * 8u, cN = N >> 1;
    unsigned lx0 = bx_mi * 8u, ly0 = by_mi * 8u, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    for (unsigned dy = 0u; dy < dim_mi; ++dy) {
        for (unsigned dx = 0u; dx < dim_mi; ++dx) {
            unsigned idx = (by_mi + dy) * 8u + (bx_mi + dx);
            rec->mi.mode[idx] = mode; rec->mi.ref[idx] = VP9V3_REF_LAST;
            rec->mi.mv_row[idx] = mv.row; rec->mi.mv_col[idx] = mv.col;
            rec->bsize[idx] = static_cast<uint8_t>(bsize);
            rec->skip[idx] = 1u; rec->tx_size[idx] = VP9V3_TX8; rec->uv_mode[idx] = 0u;
        }
    }
    int mdy = mv.row >> 3, mdx = mv.col >> 3;
    for (unsigned r = 0u; r < N; ++r)
        memcpy(rec->recon_y + (ly0 + r) * 64u + lx0, ws->rw.y + (static_cast<int>(ly0 + r) + 19 + mdy) * 104 + (static_cast<int>(lx0) + 19 + mdx), N);
    if (((mv.row | mv.col) & 15) == 0) {
        int cdy = mv.row >> 4, cdx = mv.col >> 4;
        for (unsigned r = 0u; r < cN; ++r) {
            memcpy(rec->recon_u + (cly0 + r) * 32u + clx0, ws->rw.u + (static_cast<int>(cly0 + r) + 11 + cdy) * 56 + (static_cast<int>(clx0) + 11 + cdx), cN);
            memcpy(rec->recon_v + (cly0 + r) * 32u + clx0, ws->rw.v + (static_cast<int>(cly0 + r) + 11 + cdy) * 56 + (static_cast<int>(clx0) + 11 + cdx), cN);
        }
    } else {
        vp9v3_mc_chroma_win(ws->u.enc.pu, cN, cN, ws->rw.u, clx0, cly0, mv.row, mv.col, ws->u.enc.im_scratch);
        vp9v3_mc_chroma_win(ws->u.enc.pv, cN, cN, ws->rw.v, clx0, cly0, mv.row, mv.col, ws->u.enc.im_scratch);
        for (unsigned r = 0u; r < cN; ++r) {
            memcpy(rec->recon_u + (cly0 + r) * 32u + clx0, ws->u.enc.pu + r * cN, cN);
            memcpy(rec->recon_v + (cly0 + r) * 32u + clx0, ws->u.enc.pv + r * cN, cN);
        }
    }
}

static __attribute__((noinline, VP9_HOT_OPT)) void commit_b16_v3(
    Vp9V3SbRecord *rec, const Vp9V3Cand16 *c, unsigned bx_mi, unsigned by_mi)
{
    unsigned lx0 = bx_mi * 8u, ly0 = by_mi * 8u, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    for (unsigned dy = 0u; dy < 2u; ++dy) {
        for (unsigned dx = 0u; dx < 2u; ++dx) {
            unsigned idx = (by_mi + dy) * 8u + (bx_mi + dx);
            rec->mi.mode[idx] = c->mode; rec->mi.ref[idx] = c->ref;
            rec->mi.mv_row[idx] = c->mv.row; rec->mi.mv_col[idx] = c->mv.col;
            rec->bsize[idx] = VP9V3_B16; rec->skip[idx] = c->skip;
            rec->tx_size[idx] = c->tx_size; rec->uv_mode[idx] = 0u;
        }
    }
    if (!c->skip) {
        for (unsigned dy = 0u; dy < 2u; ++dy)
            for (unsigned dx = 0u; dx < 2u; ++dx)
                memcpy(rec->levels_y[by_mi + dy][bx_mi + dx], c->ly[dy][dx], 128u);
        memcpy(rec->levels_u[by_mi >> 1][bx_mi >> 1], c->lu, 128u);
        memcpy(rec->levels_v[by_mi >> 1][bx_mi >> 1], c->lv, 128u);
    }
    for (unsigned r = 0u; r < 16u; ++r) memcpy(rec->recon_y + (ly0 + r) * 64u + lx0, c->ry + r * 16u, 16u);
    for (unsigned r = 0u; r < 8u; ++r) {
        memcpy(rec->recon_u + (cly0 + r) * 32u + clx0, c->ru + r * 8u, 8u);
        memcpy(rec->recon_v + (cly0 + r) * 32u + clx0, c->rv + r * 8u, 8u);
    }
}

static __attribute__((noinline, VP9_HOT_OPT)) void commit_b8_v3(
    Vp9V3SbRecord *rec, const Vp9V3Cand8 *c, unsigned bx_mi, unsigned by_mi)
{
    unsigned idx = by_mi * 8u + bx_mi;
    rec->mi.mode[idx] = c->mode; rec->mi.ref[idx] = c->ref;
    rec->mi.mv_row[idx] = c->mv.row; rec->mi.mv_col[idx] = c->mv.col;
    rec->bsize[idx] = VP9V3_B8; rec->skip[idx] = c->skip;
    rec->tx_size[idx] = c->tx_size; rec->uv_mode[idx] = 0u;
    if (!c->skip) {
        memcpy(rec->levels_y[by_mi][bx_mi], c->ly, 128u);
        unsigned sub = ((by_mi & 1u) * 2u) + (bx_mi & 1u);
        memcpy(rec->levels_u[by_mi >> 1][bx_mi >> 1] + sub * 16u, c->lu, 32u);
        memcpy(rec->levels_v[by_mi >> 1][bx_mi >> 1] + sub * 16u, c->lv, 32u);
    }
    unsigned lx0 = bx_mi * 8u, ly0 = by_mi * 8u, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    for (unsigned r = 0u; r < 8u; ++r) memcpy(rec->recon_y + (ly0 + r) * 64u + lx0, c->ry + r * 8u, 8u);
    for (unsigned r = 0u; r < 4u; ++r) {
        memcpy(rec->recon_u + (cly0 + r) * 32u + clx0, c->ru + r * 4u, 4u);
        memcpy(rec->recon_v + (cly0 + r) * 32u + clx0, c->rv + r * 4u, 4u);
    }
}

static __attribute__((noinline, VP9_HOT_OPT)) void encode_sb_v3(
    WorkerScratch *ws, const Vp9V3SbMiMeta *abv_mi, const Vp9V3SbMiMeta *lft_mi,
    const Vp9V3SbMiMeta *al_mi, const Vp9V3SbMiMeta *prev_mi,
    int is_key, int use_prev_mvs, int allow_hp, int enable_subpel,
    unsigned mi_rows, unsigned mi_cols, unsigned t_sbx0, unsigned t_sbx1,
    unsigned sbx, unsigned sby, uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec,
    uint32_t lambda, Vp9V3SbRecord *rec)
{
    memset(rec, 0, offsetof(Vp9V3SbRecord, levels_y));
    if (sby * 8u + 8u > mi_rows || sbx * 8u + 8u > mi_cols) {
        memset(rec->recon_y, 0, sizeof(rec->recon_y));
        memset(rec->recon_u, 0, sizeof(rec->recon_u));
        memset(rec->recon_v, 0, sizeof(rec->recon_v));
    }
    rec->sby = sby; rec->sbx = sbx;
    int fit64 = (!is_key) && (sby * 8u + 8u <= mi_rows) && (sbx * 8u + 8u <= mi_cols);
    ws->u.enc.c64.cost = ~0ULL;
    if (fit64) {
        eval_skip_large_v3(ws, rec, abv_mi, lft_mi, al_mi, prev_mi, use_prev_mvs, allow_hp,
                           mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, 0u, 0u, VP9V3_B64, lambda,
                           &ws->u.enc.c64.cost, &ws->u.enc.c64.mv, &ws->u.enc.c64.mode);
        if (ws->u.enc.c64.cost <= static_cast<uint64_t>(lambda) * 200ULL) {
            commit_skip_large_v3(ws, rec, 0u, 0u, VP9V3_B64, ws->u.enc.c64.mode, ws->u.enc.c64.mv);
            goto finish_borders;
        }
    }

    {
        uint64_t sb_split_cost = fit64 ? static_cast<uint64_t>(lambda) * 2ULL : 0ULL;
        for (unsigned qy = 0u; qy < 2u; ++qy) {
            for (unsigned qx = 0u; qx < 2u; ++qx) {
                unsigned r32 = sby * 8u + qy * 4u, c32_mi = sbx * 8u + qx * 4u;
                if (r32 >= mi_rows || c32_mi >= mi_cols) continue;
                int fit32 = (!is_key) && (r32 + 4u <= mi_rows) && (c32_mi + 4u <= mi_cols);
                ws->u.enc.c32.cost = ~0ULL;
                if (fit32) {
                    eval_skip_large_v3(ws, rec, abv_mi, lft_mi, al_mi, prev_mi, use_prev_mvs, allow_hp,
                                       mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, qx * 4u, qy * 4u, VP9V3_B32, lambda,
                                       &ws->u.enc.c32.cost, &ws->u.enc.c32.mv, &ws->u.enc.c32.mode);
                    if (ws->u.enc.c32.cost <= static_cast<uint64_t>(lambda) * 60ULL) {
                        commit_skip_large_v3(ws, rec, qx * 4u, qy * 4u, VP9V3_B32, ws->u.enc.c32.mode, ws->u.enc.c32.mv);
                        sb_split_cost += ws->u.enc.c32.cost;
                        continue;
                    }
                }
                uint64_t q32_split = fit32 ? static_cast<uint64_t>(lambda) * 2ULL : 0ULL;
                bool q32_abort = false;
                for (unsigned hy = 0u; hy < 2u && !q32_abort; ++hy) {
                    for (unsigned hx = 0u; hx < 2u; ++hx) {
                        unsigned by = qy * 4u + hy * 2u, bx = qx * 4u + hx * 2u;
                        if (sby * 8u + by >= mi_rows || sbx * 8u + bx >= mi_cols) continue;
                        int fit16 = (sby * 8u + by + 1u < mi_rows) && (sbx * 8u + bx + 1u < mi_cols);
                        int use_b8 = !fit16;
                        uint64_t c8_tot = ~0ULL;
                        if (fit16) {
                            eval_b16_v3(ws, rec, abv_mi, lft_mi, al_mi, prev_mi, is_key, use_prev_mvs, allow_hp, enable_subpel,
                                        mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, bx, by, ac_q, lambda, &ws->u.enc.c16);
                        }
                        if (!fit16 || ws->u.enc.c16.cost > static_cast<uint64_t>(lambda) * static_cast<uint64_t>(VP9V3_PART8_TH)) {
                            c8_tot = fit16 ? static_cast<uint64_t>(lambda) * 4ULL : 0ULL;
                            bool b8_abort = false;
                            for (unsigned dy = 0u; dy < 2u && !b8_abort; ++dy) {
                                if (sby * 8u + by + dy >= mi_rows) continue;
                                for (unsigned dx = 0u; dx < 2u; ++dx) {
                                    if (sbx * 8u + bx + dx >= mi_cols) continue;
                                    uint64_t b8_lim = fit16 ? (ws->u.enc.c16.cost - c8_tot) : ~0ULL;
                                    eval_b8_v3(ws, rec, abv_mi, lft_mi, al_mi, prev_mi, is_key, use_prev_mvs, allow_hp, enable_subpel,
                                               mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, bx + dx, by + dy, dc_q, ac_q, dc_rec, ac_rec, lambda, b8_lim, &ws->u.enc.c8);
                                    if (fit16 && ws->u.enc.c8.cost >= b8_lim) { c8_tot = ws->u.enc.c16.cost; b8_abort = true; break; }
                                    c8_tot += ws->u.enc.c8.cost;
                                    commit_b8_v3(rec, &ws->u.enc.c8, bx + dx, by + dy);
                                }
                            }
                            if (!fit16 || c8_tot < ws->u.enc.c16.cost) use_b8 = 1;
                        }
                        if (use_b8) {
                            q32_split += c8_tot;
                        } else {
                            commit_b16_v3(rec, &ws->u.enc.c16, bx, by);
                            q32_split += ws->u.enc.c16.cost;
                        }
                        if (fit32 && q32_split >= ws->u.enc.c32.cost) { q32_abort = true; break; }
                    }
                }
                // An aborted split has 16x16 blocks that were never written, so the 32x32 block must be taken, also at equal cost.
                if (q32_abort) {
                    commit_skip_large_v3(ws, rec, qx * 4u, qy * 4u, VP9V3_B32, ws->u.enc.c32.mode, ws->u.enc.c32.mv);
                    sb_split_cost += ws->u.enc.c32.cost;
                } else {
                    sb_split_cost += q32_split;
                }
                if (fit64 && sb_split_cost >= ws->u.enc.c64.cost) {
                    commit_skip_large_v3(ws, rec, 0u, 0u, VP9V3_B64, ws->u.enc.c64.mode, ws->u.enc.c64.mv);
                    goto finish_borders;
                }
            }
        }
        if (fit64 && ws->u.enc.c64.cost < sb_split_cost) {
            commit_skip_large_v3(ws, rec, 0u, 0u, VP9V3_B64, ws->u.enc.c64.mode, ws->u.enc.c64.mv);
        }
    }

finish_borders:
    memcpy(rec->bottom_y, rec->recon_y + 63u * 64u, 64u);
    memcpy(rec->bottom_u, rec->recon_u + 31u * 32u, 32u);
    memcpy(rec->bottom_v, rec->recon_v + 31u * 32u, 32u);
    for (unsigned i = 0u; i < 64u; ++i) rec->right_y[i] = rec->recon_y[i * 64u + 63u];
    for (unsigned i = 0u; i < 32u; ++i) {
        rec->right_u[i] = rec->recon_u[i * 32u + 31u];
        rec->right_v[i] = rec->recon_v[i * 32u + 31u];
    }
}

#endif /* VP9ENC_ROLE_WORKER */

#if (defined(VP9ENC_ROLE_WORKER) && !defined(VP9ENC_NO_WPP_LF)) || defined(VP9ENC_ROLE_LF)

#ifdef VP9ENC_ROLE_LF
#define VP9_LF_OPT optimize("O2")
#else
#define VP9_LF_OPT optimize("Os")
#endif

/* Per-SB ALLOW_8X8 loop filter on 68x68 tile (100% bit-exact with apply_lf_v3). */
static __attribute__((noinline, VP9_LF_OPT)) void vp9v3_lf_sb_plane(
    uint8_t *base, int stride, unsigned is_chroma, unsigned sbx, unsigned sby,
    unsigned mi_cols, unsigned mi_rows, unsigned level,
    const uint8_t mi_bsize[64], const uint8_t mi_skip[64], const uint8_t mi_ref[64])
{
    int limit = static_cast<int>(level);
    int blimit = 2 * (limit + 2) + limit;
    int thresh = static_cast<int>(level >> 4);
    if (!is_chroma) {
        for (int horiz = 0; horiz < 2; ++horiz) {
            for (unsigned edge = 0u; edge < 16u; edge += 2u) {
                unsigned normal = (horiz ? sby : sbx) * 64u + edge * 4u;
                if (normal == 0u || normal >= (horiz ? mi_rows : mi_cols) * 8u) continue;
                for (unsigned along = 0u; along < 64u; along += 8u) {
                    unsigned x = horiz ? sbx * 64u + along : normal;
                    unsigned y0 = horiz ? normal : sby * 64u + along;
                    if (x >= mi_cols * 8u || y0 >= mi_rows * 8u) break;
                    unsigned mi_c = ((x >> 4) << 1) & 7u, mi_r = ((y0 >> 4) << 1) & 7u;
                    unsigned idx = mi_r * 8u + mi_c;
                    unsigned bdim = 8u << mi_bsize[idx];
                    int skip_inter = mi_skip[idx] && (mi_ref[idx] != VP9V3_REF_INTRA);
                    int block_edge = (normal & (bdim - 1u)) == 0u;
                    if (!block_edge && skip_inter) continue;
                    unsigned lx = x - sbx * 64u, ly = y0 - sby * 64u;
                    uint8_t *q0 = base + static_cast<int>(ly) * stride + static_cast<int>(lx);
                    if (horiz) vp9v3_lf_span_h(q0, stride, 8u, limit, blimit, thresh, 1);
                    else       vp9v3_lf_span_v(q0, stride, 8u, limit, blimit, thresh, 1);
                }
            }
        }
    } else {
        for (int horiz = 0; horiz < 2; ++horiz) {
            for (unsigned edge = 0u; edge < 8u; ++edge) {
                unsigned normal_l = (horiz ? sby : sbx) * 64u + edge * 8u;
                if (normal_l == 0u || normal_l >= (horiz ? mi_rows : mi_cols) * 8u) continue;
                for (unsigned along_c = 0u; along_c < 32u; along_c += 4u) {
                    unsigned x = horiz ? sbx * 64u + along_c * 2u : normal_l;
                    unsigned y0 = horiz ? normal_l : sby * 64u + along_c * 2u;
                    if (x >= mi_cols * 8u || y0 >= mi_rows * 8u) break;
                    unsigned mi_c = ((x >> 4) << 1) & 7u, mi_r = ((y0 >> 4) << 1) & 7u;
                    unsigned idx = mi_r * 8u + mi_c;
                    unsigned bdim = 8u << mi_bsize[idx];
                    if (bdim < 16u) bdim = 16u;
                    unsigned tx = (mi_bsize[idx] >= VP9V3_B16) ? 1u : 0u;
                    int skip_inter = mi_skip[idx] && (mi_ref[idx] != VP9V3_REF_INTRA);
                    int block_edge = (normal_l & (bdim - 1u)) == 0u;
                    int tx_edge = (edge & ((1u << tx) - 1u)) == 0u;
                    if (!block_edge && !(tx_edge && !skip_inter)) continue;
                    int kind = static_cast<int>(tx);
                    if (!(edge & 7u) && kind == 0) kind = 1;
                    unsigned lx = (x - sbx * 64u) >> 1, ly = (y0 - sby * 64u) >> 1;
                    uint8_t *q0 = base + static_cast<int>(ly) * stride + static_cast<int>(lx);
                    if (horiz) vp9v3_lf_span_h(q0, stride, 4u, limit, blimit, thresh, kind);
                    else       vp9v3_lf_span_v(q0, stride, 4u, limit, blimit, thresh, kind);
                }
            }
        }
    }
}

template <class RecAcc, class UnfiltAcc, class ReconAcc>
static __attribute__((noinline, VP9_LF_OPT)) bool filter_rows_wpp_dram(
    const RecAcc &rec_acc, const UnfiltAcc &unfilt_acc, const ReconAcc &recon_acc,
    uint32_t width, uint32_t height, uint32_t level, uint32_t tag,
    uint32_t sync_off, uint32_t slice_idx, uint32_t slice_count, uint32_t l2tc,
    uint32_t frame_start, uint32_t wait_unit, LoopScratch *ls)
{
    const uint32_t mi_cols = (width + 7u) >> 3, mi_rows = (height + 7u) >> 3;
    const uint32_t sb_cols = (mi_cols + 7u) >> 3, sb_rows = (mi_rows + 7u) >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1, ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    for (uint32_t sby = slice_idx; sby < sb_rows; sby += slice_count) {
        const uint32_t y_rows_vis = min_u32(64u, height - sby * 64u);
        const uint32_t c_rows_vis = min_u32(32u, ch - sby * 32u);
        for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
            const uint32_t sb_idx = sby * sb_cols + sbx;
            const uint32_t sb_off = sb_idx * SB_SLOT_BYTES;
            const uint32_t half = sbx & 1u;
            const uint32_t pair_col = (sbx & ~1u) * 32u;

            if (!wait_unfilt_ready(rec_acc, sb_idx, tag, ls->ready_line, frame_start, wait_unit)) return false;
            if (half == 0u && sbx + 1u < sb_cols) {
                if (!wait_unfilt_ready(rec_acc, sb_idx + 1u, tag, ls->ready_line, frame_start, wait_unit)) return false;
            }
            if (sby > 0u && half == 0u) {
                uint32_t dep_sbx = min_u32((sbx | 1u) + 1u, sb_cols - 1u);
                uint32_t dep_off = ((sby - 1u) * sb_cols + dep_sbx) * SB_SLOT_BYTES + sync_off;
                if (!wait_dram_tag(rec_acc, dep_off, tag, ls->ready_line, frame_start, wait_unit)) return false;
            }

            bool cross_tile = false;
            if (half == 0u && l2tc > 0u && sbx + 1u < sb_cols) {
                uint32_t ntc_w = 1u << l2tc;
                for (uint32_t tc_i = 1u; tc_i < ntc_w; ++tc_i) {
                    unsigned tx0 = 0u, tx1 = sb_cols;
                    vp9v3_tile_col_bounds(sb_cols, l2tc, tc_i, &tx0, &tx1);
                    if (tx0 == sbx + 1u) { cross_tile = true; break; }
                }
            }

            read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, mi) + offsetof(Vp9V3SbMiMeta, ref)), ls->mi_ref, 64u);
            read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, bsize)), ls->mi_bsize, 64u);
            read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, skip)), ls->mi_skip, 64u);
            for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                read_dram_bytes(unfilt_acc, (sby * 64u + y) * y_stride + sbx * 64u, ls->dma_y[y], DMA_ALIGN);
            }
            if (sby > 0u) {
                for (uint32_t y = 0u; y < 4u; ++y) {
                    read_dram_bytes(recon_acc, (sby * 64u - 4u + y) * y_stride + sbx * 64u, ls->top_y[y], DMA_ALIGN);
                }
            }
            if (half == 0u) {
                if (!cross_tile) {
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        uint32_t py = sby * 32u + y;
                        read_dram_bytes(unfilt_acc, u_off + py * uv_stride + pair_col, ls->strip_u[y], DMA_ALIGN);
                        read_dram_bytes(unfilt_acc, v_off + py * uv_stride + pair_col, ls->strip_v[y], DMA_ALIGN);
                    }
                } else {
                    uint32_t r_off = (sb_idx + 1u) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, recon_u)), &ls->tile[0][0], 1024u);
                    read_dram_bytes(rec_acc, r_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, recon_u)), &ls->tile[16][0], 1024u);
                    read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, recon_v)), &ls->tile[32][0], 1024u);
                    read_dram_bytes(rec_acc, r_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, recon_v)), &ls->tile[48][0], 1024u);
                }
                if (sby > 0u) {
                    for (uint32_t y = 0u; y < 4u; ++y) {
                        uint32_t py = sby * 32u - 4u + y;
                        read_dram_bytes(recon_acc, u_off + py * uv_stride + pair_col, ls->top_pair_u[y], DMA_ALIGN);
                        read_dram_bytes(recon_acc, v_off + py * uv_stride + pair_col, ls->top_pair_v[y], DMA_ALIGN);
                    }
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            if (cross_tile) {
                const uint8_t *ul = &ls->tile[0][0], *ur = &ls->tile[16][0];
                const uint8_t *vl = &ls->tile[32][0], *vr = &ls->tile[48][0];
                for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                    const auto *pu0 = reinterpret_cast<const uint32_t *>(ul + y * 32u);
                    const auto *pu1 = reinterpret_cast<const uint32_t *>(ur + y * 32u);
                    const auto *pv0 = reinterpret_cast<const uint32_t *>(vl + y * 32u);
                    const auto *pv1 = reinterpret_cast<const uint32_t *>(vr + y * 32u);
                    auto *du = reinterpret_cast<uint32_t *>(ls->strip_u[y]);
                    auto *dv = reinterpret_cast<uint32_t *>(ls->strip_v[y]);
                    for (uint32_t w = 0u; w < 8u; ++w) { du[w] = pu0[w]; du[8u + w] = pu1[w]; dv[w] = pv0[w]; dv[8u + w] = pv1[w]; }
                }
            }

            /* Plane 0: Luma Y */
            for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                auto *dst = reinterpret_cast<uint32_t *>(&ls->tile[4u + y][4]);
                const auto *src = reinterpret_cast<const uint32_t *>(ls->dma_y[y]);
                for (uint32_t w = 0u; w < 16u; ++w) dst[w] = src[w];
            }
            if (sby > 0u) {
                for (uint32_t y = 0u; y < 4u; ++y) {
                    auto *dst = reinterpret_cast<uint32_t *>(&ls->tile[y][4]);
                    const auto *src = reinterpret_cast<const uint32_t *>(ls->top_y[y]);
                    for (uint32_t w = 0u; w < 16u; ++w) dst[w] = src[w];
                }
            }
            if (sbx > 0u) {
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    ls->tile[4u + y][0] = ls->prev_y[y][60]; ls->tile[4u + y][1] = ls->prev_y[y][61];
                    ls->tile[4u + y][2] = ls->prev_y[y][62]; ls->tile[4u + y][3] = ls->prev_y[y][63];
                }
            }
            vp9v3_lf_sb_plane(&ls->tile[4][4], 68, 0u, sbx, sby, mi_cols, mi_rows, level, ls->mi_bsize, ls->mi_skip, ls->mi_ref);

            if (sby > 0u) {
                for (uint32_t y = 1u; y < 4u; ++y) {
                    auto *dst = reinterpret_cast<uint32_t *>(ls->top_y[y]);
                    const auto *src = reinterpret_cast<const uint32_t *>(&ls->tile[y][4]);
                    for (uint32_t w = 0u; w < 16u; ++w) dst[w] = src[w];
                    fence_memory();
                    write_dram_bytes(recon_acc, (sby * 64u - 4u + y) * y_stride + sbx * 64u, ls->top_y[y], DMA_ALIGN);
                }
            }
            if (sbx > 0u) {
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    ls->prev_y[y][61] = ls->tile[4u + y][1]; ls->prev_y[y][62] = ls->tile[4u + y][2]; ls->prev_y[y][63] = ls->tile[4u + y][3];
                }
                fence_memory();
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    write_dram_bytes(recon_acc, (sby * 64u + y) * y_stride + (sbx - 1u) * 64u, ls->prev_y[y], DMA_ALIGN);
                }
            }
            noc_async_write_barrier();

            for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                auto *dst = reinterpret_cast<uint32_t *>(ls->prev_y[y]);
                const auto *src = reinterpret_cast<const uint32_t *>(&ls->tile[4u + y][4]);
                for (uint32_t w = 0u; w < 16u; ++w) dst[w] = src[w];
            }
            if (sbx + 1u == sb_cols) {
                fence_memory();
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    write_dram_bytes(recon_acc, (sby * 64u + y) * y_stride + sbx * 64u, ls->prev_y[y], DMA_ALIGN);
                }
                noc_async_write_barrier();
            }

            /* Planes 1 & 2: Chroma U & V */
            for (uint32_t pl = 0u; pl < 2u; ++pl) {
                const uint32_t p_off = pl ? v_off : u_off;
                auto &strip = pl ? ls->strip_v : ls->strip_u;
                auto &top_pair = pl ? ls->top_pair_v : ls->top_pair_u;
                auto &even_c = pl ? ls->even_v : ls->even_u;
                auto &odd_c = pl ? ls->odd_v : ls->odd_u;

                for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                    auto *dst = reinterpret_cast<uint32_t *>(&ls->tile[4u + y][4]);
                    const auto *src = reinterpret_cast<const uint32_t *>(strip[y] + half * 32u);
                    for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                }
                if (sby > 0u) {
                    for (uint32_t y = 0u; y < 4u; ++y) {
                        auto *dst = reinterpret_cast<uint32_t *>(&ls->tile[y][4]);
                        const auto *src = reinterpret_cast<const uint32_t *>(top_pair[y] + half * 32u);
                        for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                    }
                }
                if (sbx > 0u) {
                    auto &prev_c = (half == 1u) ? even_c : odd_c;
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        ls->tile[4u + y][0] = prev_c[y][28]; ls->tile[4u + y][1] = prev_c[y][29];
                        ls->tile[4u + y][2] = prev_c[y][30]; ls->tile[4u + y][3] = prev_c[y][31];
                    }
                }
                vp9v3_lf_sb_plane(&ls->tile[4][4], 68, 1u, sbx, sby, mi_cols, mi_rows, level, ls->mi_bsize, ls->mi_skip, ls->mi_ref);

                if (sby > 0u) {
                    for (uint32_t y = 1u; y < 4u; ++y) {
                        auto *dst = reinterpret_cast<uint32_t *>(top_pair[y] + half * 32u);
                        const auto *src = reinterpret_cast<const uint32_t *>(&ls->tile[y][4]);
                        for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                    }
                    if (half == 1u || sbx + 1u == sb_cols) {
                        fence_memory();
                        for (uint32_t y = 1u; y < 4u; ++y) {
                            write_dram_bytes(recon_acc, p_off + (sby * 32u - 4u + y) * uv_stride + pair_col, top_pair[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                }
                if (half == 1u) {
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        even_c[y][29] = ls->tile[4u + y][1]; even_c[y][30] = ls->tile[4u + y][2]; even_c[y][31] = ls->tile[4u + y][3];
                        auto *od = reinterpret_cast<uint32_t *>(odd_c[y]);
                        const auto *ts = reinterpret_cast<const uint32_t *>(&ls->tile[4u + y][4]);
                        for (uint32_t w = 0u; w < 8u; ++w) od[w] = ts[w];
                    }
                    if (sbx + 1u == sb_cols) {
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            auto *dy = reinterpret_cast<uint32_t *>(ls->dma_y[y]);
                            const auto *ec = reinterpret_cast<const uint32_t *>(even_c[y]);
                            const auto *oc = reinterpret_cast<const uint32_t *>(odd_c[y]);
                            for (uint32_t w = 0u; w < 8u; ++w) { dy[w] = ec[w]; dy[8u + w] = oc[w]; }
                        }
                        fence_memory();
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            write_dram_bytes(recon_acc, p_off + (sby * 32u + y) * uv_stride + pair_col, ls->dma_y[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                } else {
                    if (sbx >= 2u) {
                        uint32_t prev_pair_col = (sbx - 2u) * 32u;
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            odd_c[y][29] = ls->tile[4u + y][1]; odd_c[y][30] = ls->tile[4u + y][2]; odd_c[y][31] = ls->tile[4u + y][3];
                            auto *dy = reinterpret_cast<uint32_t *>(ls->dma_y[y]);
                            const auto *ec = reinterpret_cast<const uint32_t *>(even_c[y]);
                            const auto *oc = reinterpret_cast<const uint32_t *>(odd_c[y]);
                            for (uint32_t w = 0u; w < 8u; ++w) { dy[w] = ec[w]; dy[8u + w] = oc[w]; }
                        }
                        fence_memory();
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            write_dram_bytes(recon_acc, p_off + (sby * 32u + y) * uv_stride + prev_pair_col, ls->dma_y[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        auto *ec = reinterpret_cast<uint32_t *>(even_c[y]);
                        const auto *ts = reinterpret_cast<const uint32_t *>(&ls->tile[4u + y][4]);
                        for (uint32_t w = 0u; w < 8u; ++w) ec[w] = ts[w];
                    }
                    if (sbx + 1u == sb_cols) {
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            auto *dy = reinterpret_cast<uint32_t *>(ls->dma_y[y]);
                            const auto *ec = reinterpret_cast<const uint32_t *>(even_c[y]);
                            for (uint32_t w = 0u; w < 8u; ++w) { dy[w] = ec[w]; dy[8u + w] = 0u; }
                        }
                        fence_memory();
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            write_dram_bytes(recon_acc, p_off + (sby * 32u + y) * uv_stride + pair_col, ls->dma_y[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                }
            }

            ls->hs_line[0] = tag;
            fence_memory();
            write_dram_bytes(rec_acc, sb_off + sync_off, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
    }
    return true;
}

#endif /* (VP9ENC_ROLE_WORKER && !VP9ENC_NO_WPP_LF) || VP9ENC_ROLE_LF */

#if defined(VP9ENC_ROLE_LF)

static void run_lf_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t nw_arg = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t num_workers = nw_arg & 0xffffu;
    const uint32_t num_lf_workers = nw_arg >> 16;
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);
    const int enable_lf = (flags & FLAG_LOOP_FLT) ? 1 : 0;
    const uint32_t mi_cols = (width + 7u) >> 3, mi_rows = (height + 7u) >> 3;
    const uint32_t sb_cols = (mi_cols + 7u) >> 3, sb_rows = (mi_rows + 7u) >> 3;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t l2tc = vp9v3_log2_tile_cols(sb_cols);

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto recon_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECON_ARGS)>(),
                                          get_arg_val<uint32_t>(ARG_RECON_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RC_ARGS)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

    const uint32_t frame_start = wall_units();
    cb_reserve_back(9, 1);
    auto *ls = reinterpret_cast<LoopScratch *>(get_write_ptr(9));
    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, ls->buf_a, sizeof(Vp9V3RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = reinterpret_cast<const Vp9V3RateControl *>(ls->buf_a)->cur_qindex;
    }
    const uint32_t best_lf = enable_lf ? vp9v3_det_lf_level(base_q) : 0u;
    if (best_lf == 0u) return;
    const uint32_t lf_rank = rank - num_workers;
    if (lf_rank < num_lf_workers) {
        if (!filter_rows_wpp_dram(rec_acc, unfilt_acc, recon_acc, width, height,
                                  best_lf, tag, LF_SYNC_OFFSET, lf_rank, num_lf_workers, l2tc,
                                  frame_start, wait_unit, ls)) {
            for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
            ls->hs_line[0] = STATUS_TIMEOUT;
            ls->hs_line[3] = SITE_LF_ROW;
            fence_memory();
            write_dram_bytes(rec_acc, (total_sbs - 1u) * SB_SLOT_BYTES + LF_SYNC_OFFSET, ls->hs_line, DMA_ALIGN);
            write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
    }
}

#elif defined(VP9ENC_ROLE_WORKER)

template <class SrcPicAcc, class DstPicAcc>
static void copy_picture_slice_dram(
    const SrcPicAcc &src_pic, const DstPicAcc &dst_pic,
    uint32_t picture_pages, uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    for (uint32_t p = rank; p < picture_pages; p += num_workers) {
        noc_async_read_page(p, src_pic, l1_addr(ls->buf_a));
        noc_async_read_barrier();
        fence_memory();
        noc_async_write_page(p, dst_pic, l1_addr(ls->buf_a));
        noc_async_write_barrier();
    }
}

static void run_worker_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t nw_arg = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t num_workers = nw_arg & 0xffffu;
    const uint32_t num_lf_workers = nw_arg >> 16;
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t is_key = get_arg_val<uint32_t>(ARG_IS_KEY);
    const uint32_t use_prev_mvs = get_arg_val<uint32_t>(ARG_USE_PREV_MVS);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);

    const int allow_hp = (flags & FLAG_ALLOW_HP) ? 1 : 0;
    const int enable_subpel = (flags & FLAG_SUBPEL) ? 1 : 0;
    const int enable_lf = (flags & FLAG_LOOP_FLT) ? 1 : 0;

    const uint32_t mi_cols = (width + 7u) >> 3, mi_rows = (height + 7u) >> 3;
    const uint32_t sb_cols = (mi_cols + 7u) >> 3, sb_rows = (mi_rows + 7u) >> 3;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1, ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t picture_pages = (y_stride * height + 2u * uv_stride * ch + PAGE_BYTES - 1u) / PAGE_BYTES;

    const auto src_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_SOURCE_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_SOURCE_ADDR), PAGE_BYTES);
    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto recon_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECON_ARGS)>(),
                                          get_arg_val<uint32_t>(ARG_RECON_ADDR), PAGE_BYTES);
    const auto ref_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_REF_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_REF_ADDR), PAGE_BYTES);
    const auto prev_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_PREV_MI_ARGS)>(),
                                            get_arg_val<uint32_t>(ARG_PREV_MI_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RC_ARGS)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

    const uint32_t frame_start = wall_units();
    const uint32_t l2tc = vp9v3_log2_tile_cols(sb_cols);

#ifndef VP9ENC_NO_WPP_LF
    if (rank >= num_workers) {
        /* Dedicated pipelined WPP loop-filter core: starts filtering rows at t=0 concurrently with Phase A! */
        cb_reserve_back(9, 1);
        auto *ls = reinterpret_cast<LoopScratch *>(get_write_ptr(9));
        uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
        if (target_bps != 0ULL) {
            read_dram_bytes(rc_acc, 0u, ls->buf_a, sizeof(Vp9V3RateControl));
            noc_async_read_barrier();
            invalidate_l1_cache();
            base_q = reinterpret_cast<const Vp9V3RateControl *>(ls->buf_a)->cur_qindex;
        }
        const uint32_t best_lf = enable_lf ? vp9v3_det_lf_level(base_q) : 0u;
        if (best_lf == 0u) return;
        const uint32_t lf_rank = rank - num_workers;
        if (lf_rank < num_lf_workers) {
            if (!filter_rows_wpp_dram(rec_acc, unfilt_acc, recon_acc, width, height,
                                      best_lf, tag, LF_SYNC_OFFSET, lf_rank, num_lf_workers, l2tc,
                                      frame_start, wait_unit, ls)) {
                for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
                ls->hs_line[0] = STATUS_TIMEOUT;
                ls->hs_line[3] = SITE_LF_ROW;
                fence_memory();
                write_dram_bytes(rec_acc, (total_sbs - 1u) * SB_SLOT_BYTES + LF_SYNC_OFFSET, ls->hs_line, DMA_ALIGN);
                write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
                noc_async_write_barrier();
            }
        }
        return;
    }
#endif

    cb_reserve_back(9, 1);
    auto *ws = reinterpret_cast<WorkerScratch *>(get_write_ptr(9));
    memset(&ws->me, 0, sizeof(ws->me));
    fence_memory();
    cb_push_back(9, 1);

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &ws->rc_tmp, sizeof(Vp9V3RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = ws->rc_tmp.cur_qindex;
    }

    load_sfpu_code_and_quant(base_q);

    const uint32_t dc_q = vp9enc_dc_step[base_q];
    const uint32_t ac_q = vp9enc_ac_step[base_q];
    const uint32_t dc_rec = ((1u << 24) + dc_q - 1u) / dc_q;
    const uint32_t ac_rec = ((1u << 24) + ac_q - 1u) / ac_q;
    const uint32_t lambda = vp9v3_lambda_from_ac_q(ac_q);
    bool timed_out = false;
    uint32_t timeout_site = SITE_NONE;

    const uint32_t ntc = 1u << l2tc;
    const uint32_t my_tc = rank % ntc;
    const uint32_t sub_rank = rank / ntc;
    const uint32_t sub_workers = (num_workers - my_tc + ntc - 1u) / ntc;
    unsigned t_sbx0_u = 0u, t_sbx1_u = sb_cols;
    vp9v3_tile_col_bounds(sb_cols, l2tc, my_tc, &t_sbx0_u, &t_sbx1_u);
    const uint32_t t_sbx0 = t_sbx0_u, t_sbx1 = t_sbx1_u;
    const uint32_t t_w = t_sbx1 - t_sbx0;

    uint32_t wf_idx = 0u;
    const uint32_t num_diags = t_w + sb_rows - 1u;
    for (uint32_t d = 0u; d < num_diags; ++d) {
        uint32_t y_lo = (d >= t_w) ? (d - t_w + 1u) : 0u;
        uint32_t y_hi = (d < sb_rows) ? d : (sb_rows - 1u);
        for (uint32_t sby = y_lo; sby <= y_hi; ++sby) {
            uint32_t sbx = t_sbx0 + (d - sby);
            uint32_t my_wf = wf_idx++;
            if ((my_wf % sub_workers) != sub_rank) continue;

            const uint32_t sb_idx = sby * sb_cols + sbx;

            /* 0. Load source + ref window & launch BRISC parallel pre-ME BEFORE neighbor waits! */
            const uint32_t sb_seq = (tag << 12) | (sb_idx + 1u);
            bool me_posted = false;
            ws->cur_sb_seq = sb_seq;
            if (!timed_out) {
                read_sb_source(src_acc, width, height, sbx, sby, ws);
                if (!is_key) {
                    read_sb_ref_window(ref_acc, width, height, sbx, sby, ws);
                    ws->me.mi_rows = mi_rows; ws->me.mi_cols = mi_cols;
                    ws->me.sbx = sbx; ws->me.sby = sby;
                    ws->me.ac_q = ac_q; ws->me.lambda = lambda;
                    ws->me.allow_hp = allow_hp; ws->me.enable_subpel = enable_subpel;
                    ws->me.src_y_addr = l1_addr(ws->src.y);
                    ws->me.ref_y_addr = l1_addr(ws->rw.y);
                    fence_memory();
                    ws->me.req_seq = sb_seq;
                    fence_memory();
                    me_posted = true;
                }
            }

            /* 1. Wait for left and above SBs (diagonal wavefront guarantees (sby-1, sbx-1) too!) */
            if (!timed_out && sbx > t_sbx0) {
                if (!wait_sb_ready(rec_acc, sb_idx - 1u, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_WORKER_LEFT;
                }
            }
            if (!timed_out && sby > 0u) {
                if (!wait_sb_ready(rec_acc, sb_idx - sb_cols, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_WORKER_ABOVE;
                }
            }

            if (timed_out && me_posted) {
                ws->me.cancel_seq = sb_seq;
                fence_memory();
                wait_brisc_me_ack(ws, sb_seq);
                me_posted = false;
            }

            cb_reserve_back(8, 1);
            auto *rec = reinterpret_cast<Vp9V3SbRecord *>(get_write_ptr(8));
            if (timed_out) {
                rec->ready = STATUS_TIMEOUT;
                rec->pad_hdr[0] = timeout_site;
                fence_memory();
                cb_push_back(8, 1);
                continue;
            }

            /* 2. Batch neighbor Page 0s + prev_mi behind ONE barrier (ws->u.dma_strip is 6144 B). */
            const Vp9V3SbMiMeta *abv_mi_p = nullptr;
            const Vp9V3SbMiMeta *lft_mi_p = nullptr;
            const Vp9V3SbMiMeta *al_mi_p = nullptr;
            const Vp9V3SbMiMeta *prev_mi_p = nullptr;
            ws->al_y = ws->al_u = ws->al_v = 128u;
            uint8_t *nb_pages = reinterpret_cast<uint8_t *>(ws->u.dma_strip);
            const bool want_abv = (sby > 0u);
            const bool want_lft = (sbx > t_sbx0);
            const bool want_al  = (sby > 0u && sbx > t_sbx0);
            if (want_abv)
                noc_async_read_page((sb_idx - sb_cols) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 0u * PAGE_BYTES));
            if (want_lft)
                noc_async_read_page((sb_idx - 1u) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 1u * PAGE_BYTES));
            if (want_al)
                noc_async_read_page((sb_idx - sb_cols - 1u) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 2u * PAGE_BYTES));
            if (use_prev_mvs)
                read_dram_bytes(prev_mi_acc, sb_idx * MI_SLOT_BYTES, &ws->prev_mi, sizeof(Vp9V3SbMiMeta));
            if (want_abv || want_lft || want_al || use_prev_mvs) {
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            if (want_abv) {
                const auto *nr = reinterpret_cast<const Vp9V3SbRecord *>(nb_pages + 0u * PAGE_BYTES);
                memcpy(ws->abv_y, nr->bottom_y, 64u);
                memcpy(ws->abv_u, nr->bottom_u, 32u);
                memcpy(ws->abv_v, nr->bottom_v, 32u);
                ws->abv_mi = nr->mi;
                abv_mi_p = &ws->abv_mi;
            }
            if (want_lft) {
                const auto *nr = reinterpret_cast<const Vp9V3SbRecord *>(nb_pages + 1u * PAGE_BYTES);
                memcpy(ws->lft_y, nr->right_y, 64u);
                memcpy(ws->lft_u, nr->right_u, 32u);
                memcpy(ws->lft_v, nr->right_v, 32u);
                ws->lft_mi = nr->mi;
                lft_mi_p = &ws->lft_mi;
            }
            if (want_al) {
                const auto *nr = reinterpret_cast<const Vp9V3SbRecord *>(nb_pages + 2u * PAGE_BYTES);
                ws->al_y = nr->bottom_y[63]; ws->al_u = nr->bottom_u[31]; ws->al_v = nr->bottom_v[31];
                ws->al_mi = nr->mi;
                al_mi_p = &ws->al_mi;
            }
            if (use_prev_mvs) {
                prev_mi_p = &ws->prev_mi;
            }

            /* 3. Encode SB (64/32 skip + 16x16 + gated 8x8 + 1-handshake fused 8x8 SFPU + RV32 4x4 chroma) */
            encode_sb_v3(ws, abv_mi_p, lft_mi_p, al_mi_p, prev_mi_p,
                         static_cast<int>(is_key), static_cast<int>(use_prev_mvs), allow_hp, enable_subpel,
                         mi_rows, mi_cols, t_sbx0, t_sbx1, sbx, sby, dc_q, ac_q, dc_rec, ac_rec, lambda, rec);

            if (me_posted) {
                ws->me.cancel_seq = sb_seq;
                fence_memory();
                wait_brisc_me_ack(ws, sb_seq);
            }

            fence_memory();
            cb_push_back(8, 1);
        }
    }

    send_cmd(0xffffffffu);

    /* Phase B: Pipelined WPP Loop Filter (reversed ranks: 15->row 0, 14->row 1, ...) */
    auto *ls = reinterpret_cast<LoopScratch *>(ws);
    const uint32_t best_lf = enable_lf ? vp9v3_det_lf_level(base_q) : 0u;
    if (best_lf == 0u) {
        if (!timed_out) {
            for (uint32_t i = 0u; i < total_sbs; ++i) {
                if (!wait_unfilt_ready(rec_acc, i, tag, ls->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_LF_ALL_SBS; break;
                }
            }
        }
        if (!timed_out) copy_picture_slice_dram(unfilt_acc, recon_acc, picture_pages, rank, num_workers, ls);
        for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
        ls->hs_line[0] = timed_out ? STATUS_TIMEOUT : tag;
        ls->hs_line[3] = timed_out ? timeout_site : SITE_NONE;
        fence_memory();
        write_dram_bytes(rec_acc, (total_sbs + 8u + rank) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
        noc_async_write_barrier();
        if (rank == 0u) {
            for (uint32_t r = 1u; r < num_workers && !timed_out; ++r) {
                int st = wait_dram_tag_status(rec_acc, (total_sbs + 8u + r) * SB_SLOT_BYTES, tag, ls->ready_line, frame_start, wait_unit);
                if (st != 1) { timed_out = true; timeout_site = SITE_LF_COPY; }
            }
            for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
            ls->hs_line[0] = timed_out ? STATUS_TIMEOUT : tag;
            ls->hs_line[2] = 0u;
            ls->hs_line[3] = timed_out ? timeout_site : SITE_NONE;
            fence_memory();
            write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
    } else {
#ifndef VP9ENC_NO_WPP_LF
        if (num_lf_workers == 0u) {
            const uint32_t n1 = min_u32(sb_rows, num_workers);
            if (!timed_out && rank >= (num_workers - n1)) {
                uint32_t lf_rank = (num_workers - 1u) - rank;
                if (!filter_rows_wpp_dram(rec_acc, unfilt_acc, recon_acc, width, height,
                                          best_lf, tag, LF_SYNC_OFFSET, lf_rank, n1, l2tc,
                                          frame_start, wait_unit, ls)) {
                    timed_out = true; timeout_site = SITE_LF_ROW;
                    for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
                    ls->hs_line[0] = STATUS_TIMEOUT;
                    ls->hs_line[3] = SITE_LF_ROW;
                    fence_memory();
                    write_dram_bytes(rec_acc, (total_sbs - 1u) * SB_SLOT_BYTES + LF_SYNC_OFFSET, ls->hs_line, DMA_ALIGN);
                    write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
                    noc_async_write_barrier();
                }
            }
        }
#endif
        if (rank == 0u) {
            if (!timed_out) {
                int st = wait_dram_tag_status(
                    rec_acc, (total_sbs - 1u) * SB_SLOT_BYTES + LF_SYNC_OFFSET, tag,
                    ls->ready_line, frame_start, wait_unit);
                if (st != 1) { timed_out = true; timeout_site = (st == -1) ? SITE_LF_ROW : SITE_LF_CAND; }
            }
            for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
            ls->hs_line[0] = timed_out ? STATUS_TIMEOUT : tag;
            ls->hs_line[2] = best_lf;
            ls->hs_line[3] = timed_out ? timeout_site : SITE_NONE;
            fence_memory();
            write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
    }
}

#elif defined(VP9ENC_ROLE_BOOL)

static void run_bool_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t bool_rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t use_prev_mvs = get_arg_val<uint32_t>(ARG_USE_PREV_MVS);

    const uint32_t sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    const uint32_t sb_rows = (((height + 7u) >> 3) + 7u) >> 3;
    const uint32_t l2tc = vp9v3_log2_tile_cols(sb_cols);
    const uint32_t ntc = 1u << l2tc;
    if (bool_rank >= ntc) return;

    unsigned t_sbx0_u = 0u, t_sbx1_u = sb_cols;
    vp9v3_tile_col_bounds(sb_cols, l2tc, bool_rank, &t_sbx0_u, &t_sbx1_u);
    const uint32_t t_sbx0 = t_sbx0_u, t_sbx1 = t_sbx1_u;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto prev_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_PREV_MI_ARGS)>(),
                                            get_arg_val<uint32_t>(ARG_PREV_MI_ADDR), PAGE_BYTES);

    cb_reserve_back(9, 1);
    auto *ready_line = reinterpret_cast<uint32_t *>(get_write_ptr(9));

    const uint32_t frame_start = wall_units();
    bool timed_out = false;

    for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
        for (uint32_t sbx = t_sbx0; sbx < t_sbx1; ++sbx) {
            uint32_t idx = sby * sb_cols + sbx;
            if (!timed_out && !wait_sb_ready(rec_acc, idx, tag, ready_line, frame_start, wait_unit)) {
                timed_out = true;
            }
            cb_reserve_back(8, 1);
            uint32_t dst = get_write_ptr(8);
            auto *rec = reinterpret_cast<Vp9V3SbRecord *>(dst);
            if (timed_out) {
                rec->ready = STATUS_TIMEOUT;
                rec->pad_hdr[0] = SITE_BOOL_SB;
                fence_memory();
                cb_push_back(8, 1);
                continue;
            }
            uint32_t base_page = idx * SB_SLOT_PAGES;
            for (uint32_t p = 0u; p < 19u; ++p) {
                noc_async_read_page(base_page + p, rec_acc, dst + p * PAGE_BYTES);
            }
            if (use_prev_mvs) {
                read_dram_bytes(prev_mi_acc, idx * MI_SLOT_BYTES,
                                reinterpret_cast<void *>(dst + PREV_MI_CB_OFFSET), sizeof(Vp9V3SbMiMeta));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            fence_memory();
            cb_push_back(8, 1);
        }
    }
}

#endif

}  // namespace

void kernel_main() {
#if defined(VP9ENC_ROLE_WORKER)
    run_worker_reader();
#elif defined(VP9ENC_ROLE_LF)
    run_lf_reader();
#elif defined(VP9ENC_ROLE_BOOL)
    run_bool_reader();
#endif
}
