// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* AV1 Main 8-bit multi-core reader kernel (64/32 skip, 16x16/8x8, 5-mode intra, SFPU, parallel LF, CDEF). */
#include <cstdint>
#include <cstddef>
#include <cstring>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#pragma GCC optimize("Os")

#ifdef AV1ENC_ROLE_WORKER
#define AV1ENC_NO_EC
#else
#define AV1ENC_NO_MC_ME
#define AV1ENC_NO_EC
#endif

// AV1ENC_INCLUDE_TABLES
// AV1ENC_INCLUDE_V3_TABLES
// AV1ENC_INCLUDE_EC
// AV1ENC_INCLUDE_MATH
// AV1ENC_INCLUDE_LOOP
// AV1ENC_INCLUDE_V3_TILE
// AV1ENC_INCLUDE_COMMON

namespace {
using namespace av1enc;

#ifdef AV1ENC_ROLE_WORKER

struct Av1V3Cand16 {
    uint64_t cost;
    Av1V3Mi8 info;
    uint8_t ry[256], ru[64], rv[64];
    int16_t ly[2][2][64], lu[64], lv[64];
};

struct Av1V3Cand8 {
    uint64_t cost;
    Av1V3Mi8 info;
    uint8_t ry[64], ru[16], rv[16];
    int16_t ly[64], lu[16], lv[16];
};

struct alignas(64) WorkerScratch {
    Av1MeHandoff me;
    alignas(64) uint32_t ready_line[16];
    alignas(64) Av1RateControl rc_tmp;
    alignas(64) uint8_t dma_page[PAGE_BYTES];
    Av1V3NbWin nb;
    uint8_t abv_y[64], abv_u[32], abv_v[32];
    uint8_t lft_y[64], lft_u[32], lft_v[32];
    uint8_t al_y, al_u, al_v, pad_b;
    uint32_t cur_sb_seq;
    alignas(64) uint8_t src_y[4096];
    alignas(64) uint8_t src_u[1024];
    alignas(64) uint8_t src_v[1024];
    alignas(64) uint8_t ref_y[104 * 104];
    alignas(64) uint8_t ref_u[56 * 56];
    alignas(64) uint8_t ref_v[56 * 56];
    union {
        alignas(64) uint8_t dma_strip[32][192];
        struct {
            int16_t im_scratch[71 * 64];
            Av1V3Mi8 info64, info32;
            Av1V3Cand16 c16;
            Av1V3Cand8 c8;
            uint8_t sy_b[256], su_b[64], sv_b[64];
            uint8_t py[256], pu[1024], pv[1024];
            uint8_t cry[256], cru[64], crv[64];
            int16_t cly[2][2][64], clu[64], clv[64];
            uint8_t sb8[4][64], pb8[4][64], rb8[4][64];
        } enc;
    } u;
};

/* Reuses CB 9 (64 KiB) after Phase A finishes (zero extra L1 bytes!). */
struct alignas(64) LoopScratch {
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hs_line[16];
    alignas(64) uint8_t buf_a[PAGE_BYTES];
    alignas(64) uint8_t dma_row[64][64];
    alignas(64) uint8_t prev_bot[8][64];
    alignas(64) uint8_t next_top[8][64];
    alignas(64) Av1V3Mi8 mi_tmp[8][8];
    union {
        struct {
            /* Packed 1-byte cell meta: [7:5]=bsize_dec, [4:2]=tx_size, [1]=is_inter, [0]=skip */
            uint8_t row_meta[256];
            alignas(64) uint8_t row_y[8][1920];
            alignas(64) uint8_t row_c[4][960];
        } lfv;
        struct {
            uint8_t col_meta[144][16];
            alignas(64) uint8_t blk_y[80][64];
            alignas(64) uint8_t blk_c[40][64];
        } lfh;
        struct {
            alignas(64) uint8_t sy[68][132];
            alignas(64) uint8_t dy[64][128];
            alignas(64) uint8_t su[36][68];
            alignas(64) uint8_t sv[36][68];
            alignas(64) uint8_t du[32][64];
            alignas(64) uint8_t dv[32][64];
            alignas(64) uint8_t strip_rd[68][256];
            uint8_t skip[2][64];
        } cdef;
    } p;
};

static_assert(sizeof(Av1V3SbRecord) == SB_SLOT_BYTES, "Av1V3SbRecord must be 20480 B");
static_assert(offsetof(WorkerScratch, me) == 0u, "Av1MeHandoff must sit at offset 0 of CB 9");
static_assert(sizeof(WorkerScratch) <= 65536u, "WorkerScratch exceeds CB 9 (64 KiB)");
static_assert(sizeof(LoopScratch) <= 65536u, "LoopScratch exceeds CB 9 (64 KiB)");

static inline void wait_brisc_me_ack(WorkerScratch *ws, uint32_t sb_seq) {
    for (;;) {
        invalidate_l1_cache();
        if (ws->me.ack_seq == sb_seq) break;
        asm volatile("nop");
    }
}

static inline bool wait_brisc_me_blk(WorkerScratch *ws, uint32_t sb_seq, unsigned idx, Av1V3Mv *out_mv) {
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

static inline uint8_t pack_lf_meta(const Av1V3Mi8 &m) {
    uint8_t bs = static_cast<uint8_t>(av1v3_bsize_dec(m.bsize) & 3u);
    return static_cast<uint8_t>((bs << 5) | ((m.tx_size & 7u) << 2) | ((m.is_inter & 1u) << 1) | (m.skip & 1u));
}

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

static __attribute__((noinline, optimize("Os"))) uint32_t sse_u8(const uint8_t *a, const uint8_t *b, uint32_t n) {
    uint32_t s = 0u, i = 0u;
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

static __attribute__((noinline, optimize("Os"))) void load_sfpu_code_and_quant(uint32_t base_q_idx) {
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

    uint32_t dc_q = av1enc_dc_qlookup[base_q_idx];
    uint32_t ac_q = av1enc_ac_qlookup[base_q_idx];
    uint32_t dc_bias = av1enc_quant_bias(dc_q);
    uint32_t ac_bias = av1enc_quant_bias(ac_q);
    uint32_t dc_recip = av1enc_recip24(dc_q);
    uint32_t ac_recip = av1enc_recip24(ac_q);

    int32_t * __restrict qtile = produce_tile(1);
    for (uint32_t v = 0u; v < 8u; ++v) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            bool is_dc = (v == 0u) && ((lane & 14u) == 0u);
            qtile[sfpu_word(v, lane)] = static_cast<int32_t>(is_dc ? dc_q : ac_q);
            qtile[sfpu_word(8u + v, lane)] = static_cast<int32_t>(is_dc ? dc_bias : ac_bias);
            qtile[sfpu_word(16u + v, lane)] = static_cast<int32_t>(is_dc ? dc_recip : ac_recip);
        }
    }
    fence_memory();
    cb_push_back(1, 1);
}

static inline uint32_t est_bits_8x8_nz(uint32_t nz, const int16_t *lvl) {
    return nz ? av1enc_est_bits_8x8(lvl) : 1u;
}

static __attribute__((noinline, optimize("Os"))) void copy_8x8_strided(
    uint8_t * __restrict dst, uint32_t d_str,
    const uint8_t * __restrict src, uint32_t s_str) {
    if (d_str == 8u && s_str == 8u) {
        memcpy(dst, src, 64u);
    } else {
        for (uint32_t r = 0u; r < 8u; ++r) memcpy(dst + r * d_str, src + r * s_str, 8u);
    }
}

/* 1-handshake dual-face fused 2D 8x8 SFPU batch using in-DST transpose_dest (1..8 blocks, 100% bit-exact). */
static __attribute__((noinline, optimize("O2"))) void sfpu_tx8_batch(
    uint32_t nblks,
    const uint8_t *const src_ptrs[8], uint32_t src_str16_mask,
    const uint8_t *const pred_ptrs[8], uint32_t pred_str16_mask,
    uint32_t lambda,
    int16_t *const lvl_ptrs[8],
    uint8_t *const rec_ptrs[8], uint32_t rec_str16_mask,
    uint32_t nz_out[8], uint32_t sse_out[8])
{
    auto koff_of   = [](uint32_t i) -> uint32_t { return ((i >> 1) << 6) | (i & 1u); };
    auto g0_lb_of  = [](uint32_t i) -> uint32_t { return ((i & 1u) << 4) | ((i & 6u) << 1); };
    auto gb_in_of  = [](uint32_t s) -> uint32_t { return ((s & 1u) << 5) | (s & 2u); };
    auto gb_out_of = [](uint32_t s) -> uint32_t { return ((s & 2u) << 4) | ((s & 1u) << 1); };
    uint32_t sse_skip[8];
    uint8_t act_idx[8];
    uint32_t n_act = 0u;
    const uint64_t blk_min_cost = static_cast<uint64_t>(lambda) * 6ULL;
    for (uint32_t b = 0u; b < nblks; ++b) {
        const uint32_t s_str = ((src_str16_mask >> b) & 1u) ? 16u : 8u;
        const uint32_t p_str = ((pred_str16_mask >> b) & 1u) ? 16u : 8u;
        const uint32_t r_str = ((rec_str16_mask >> b) & 1u) ? 16u : 8u;
        const uint8_t * __restrict sp = src_ptrs[b];
        const uint8_t * __restrict pp = pred_ptrs[b];
        uint32_t ss = 0u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            for (uint32_t c = 0u; c < 8u; c += 4u) {
                int32_t d0 = static_cast<int32_t>(sp[c + 0u]) - static_cast<int32_t>(pp[c + 0u]);
                int32_t d1 = static_cast<int32_t>(sp[c + 1u]) - static_cast<int32_t>(pp[c + 1u]);
                int32_t d2 = static_cast<int32_t>(sp[c + 2u]) - static_cast<int32_t>(pp[c + 2u]);
                int32_t d3 = static_cast<int32_t>(sp[c + 3u]) - static_cast<int32_t>(pp[c + 3u]);
                ss += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            }
            sp += s_str; pp += p_str;
        }
        sse_skip[b] = ss;
        if (static_cast<uint64_t>(ss) > blk_min_cost) {
            act_idx[n_act++] = static_cast<uint8_t>(b);
        } else {
            memset(lvl_ptrs[b], 0, 64u * sizeof(int16_t));
            copy_8x8_strided(rec_ptrs[b], r_str, pred_ptrs[b], p_str);
            nz_out[b] = 0u;
            sse_out[b] = ss;
        }
    }
    if (n_act == 0u) return;

    {
        int32_t * __restrict in0 = produce_tile(0);
        for (uint32_t slot = 0u; slot < n_act; ++slot) {
            const uint32_t b = act_idx[slot];
            const uint32_t s_str = ((src_str16_mask >> b) & 1u) ? 16u : 8u;
            const uint32_t p_str = ((pred_str16_mask >> b) & 1u) ? 16u : 8u;
            const uint8_t * __restrict sp = src_ptrs[b];
            const uint8_t * __restrict pp = pred_ptrs[b];
            const uint32_t bo = ((slot & 4u) ? 512u : 0u) + gb_in_of(slot & 3u);
            for (uint32_t r = 0u; r < 8u; ++r) {
                int32_t * __restrict ds = in0 + bo + g0_lb_of(r);
                int32_t * __restrict dp = ds + 256u;
                ds[0]   = sp[0]; ds[1]   = sp[1]; ds[64]  = sp[2]; ds[65]  = sp[3];
                ds[128] = sp[4]; ds[129] = sp[5]; ds[192] = sp[6]; ds[193] = sp[7];
                dp[0]   = pp[0]; dp[1]   = pp[1]; dp[64]  = pp[2]; dp[65]  = pp[3];
                dp[128] = pp[4]; dp[129] = pp[5]; dp[192] = pp[6]; dp[193] = pp[7];
                sp += s_str; pp += p_str;
            }
        }
        fence_memory();
        cb_push_back(0, 1);
        send_cmd(n_act > 4u ? 4u : 0u);
    }

    {
        const int32_t * __restrict out = consume_tile(16);
        for (uint32_t slot = 0u; slot < n_act; ++slot) {
            const uint32_t b = act_idx[slot];
            const uint32_t s_str = ((src_str16_mask >> b) & 1u) ? 16u : 8u;
            const uint32_t p_str = ((pred_str16_mask >> b) & 1u) ? 16u : 8u;
            const uint32_t r_str = ((rec_str16_mask >> b) & 1u) ? 16u : 8u;
            int16_t * __restrict lp = lvl_ptrs[b];
            const uint32_t bo = ((slot & 4u) ? 512u : 0u) + gb_out_of(slot & 3u);
            uint32_t nz = 0u, nb = 0u;
            for (uint32_t r = 0u; r < 8u; ++r) {
                const int32_t * __restrict sr = out + koff_of(r) + bo;
                int16_t * __restrict lr = lp + r * 8u;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    int32_t v = sr[g0_lb_of(c)];
                    lr[c] = static_cast<int16_t>(v);
                    if (v != 0) {
                        ++nz;
                        uint32_t a = static_cast<uint32_t>(v < 0 ? -v : v);
                        nb += 3u + (a < 4u ? a : (4u + av1enc_log2(a)));
                    }
                }
            }
            if (nz == 0u) {
                copy_8x8_strided(rec_ptrs[b], r_str, pred_ptrs[b], p_str);
                nz_out[b] = 0u;
                sse_out[b] = sse_skip[b];
                continue;
            }
            if (static_cast<uint64_t>(sse_skip[b]) <=
                static_cast<uint64_t>(lambda) * static_cast<uint64_t>(nb + 2u)) {
                memset(lp, 0, 64u * sizeof(int16_t));
                copy_8x8_strided(rec_ptrs[b], r_str, pred_ptrs[b], p_str);
                nz_out[b] = 0u;
                sse_out[b] = sse_skip[b];
                continue;
            }
            const uint8_t * __restrict sb = src_ptrs[b];
            uint8_t * __restrict rb = rec_ptrs[b];
            uint32_t sse_coded = 0u;
            for (uint32_t r = 0u; r < 8u; ++r) {
                const int32_t * __restrict rr_in = out + 256u + koff_of(r) + bo;
                uint8_t * __restrict rr = rb + r * r_str;
                const uint8_t * __restrict ss = sb + r * s_str;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    uint8_t rv = static_cast<uint8_t>(rr_in[g0_lb_of(c)]);
                    rr[c] = rv;
                    int32_t d = static_cast<int32_t>(ss[c]) - static_cast<int32_t>(rv);
                    sse_coded += static_cast<uint32_t>(d * d);
                }
            }
            if (static_cast<uint64_t>(sse_skip[b]) <=
                static_cast<uint64_t>(sse_coded) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(nb + 2u)) {
                memset(lp, 0, 64u * sizeof(int16_t));
                copy_8x8_strided(rb, r_str, pred_ptrs[b], p_str);
                nz_out[b] = 0u;
                sse_out[b] = sse_skip[b];
            } else {
                nz_out[b] = nz;
                sse_out[b] = sse_coded;
            }
        }
        cb_pop_front(16, 1);
    }
}

/* RV32 4x4 DCT with precomputed dc_rec/ac_rec (zero division inside 8x8 chroma loop). */
static __attribute__((noinline, optimize("Os"))) uint32_t tx4_rv32_fast(
    const uint8_t src[16], const uint8_t pred[16],
    uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec,
    uint32_t dc_bias, uint32_t ac_bias, uint32_t lambda,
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
    int32_t tmp[16], coeff[16], deq[16], row_out[16];
    for (int r = 0; r < 4; ++r) {
        int32_t in[4], out[4];
        for (int c = 0; c < 4; ++c) {
            int32_t d = static_cast<int32_t>(src[r * 4 + c]) - static_cast<int32_t>(pred[r * 4 + c]);
            in[c] = d << 2;
        }
        av1v3_fdct4_1d(in, out);
        for (int c = 0; c < 4; ++c) tmp[r * 4 + c] = out[c];
    }
    for (int c = 0; c < 4; ++c) {
        int32_t in[4], out[4];
        for (int r = 0; r < 4; ++r) in[r] = tmp[r * 4 + c];
        av1v3_fdct4_1d(in, out);
        for (int r = 0; r < 4; ++r) coeff[r * 4 + c] = out[r];
    }
    const uint32_t dc_thr = dc_q - dc_bias, ac_thr = ac_q - ac_bias;
    uint32_t nz = 0u, nz_bits = 0u;
    for (int i = 0; i < 16; ++i) {
        int32_t c = coeff[i];
        uint32_t mag = static_cast<uint32_t>(c < 0 ? -c : c);
        if (mag < ((i == 0) ? dc_thr : ac_thr)) {
            levels[i] = 0;
            deq[i] = 0;
            continue;
        }
        uint32_t step = (i == 0) ? dc_q : ac_q;
        int32_t qv = av1enc_quant_scalar(c, (i == 0) ? dc_bias : ac_bias, (i == 0) ? dc_rec : ac_rec);
        levels[i] = static_cast<int16_t>(qv);
        if (qv) {
            ++nz;
            uint32_t a = static_cast<uint32_t>(qv < 0 ? -qv : qv);
            nz_bits += 3u + (a < 4u ? a : (4u + av1enc_log2(a)));
            deq[i] = av1enc_dequant_scalar(qv, step);
        } else {
            deq[i] = 0;
        }
    }
    if (!nz || static_cast<uint64_t>(sse_skip) <=
               static_cast<uint64_t>(lambda) * static_cast<uint64_t>(nz_bits + 2u)) {
        if (nz) memset(levels, 0, 16u * sizeof(int16_t));
        memcpy(recon, pred, 16u);
        *sse_out = sse_skip;
        *bits_out = 2u;
        return 0u;
    }
    uint32_t sse_coded = 0u;
    if (nz == 1u && deq[0] != 0) {
        int32_t r0 = av1enc_clip16(av1enc_round12(deq[0] * 2896));
        int32_t res_dc = (av1enc_clip16(av1enc_round12(r0 * 2896)) + 8) >> 4;
        for (int i = 0; i < 16; ++i) {
            uint8_t rv = av1enc_clip8(static_cast<int32_t>(pred[i]) + res_dc);
            recon[i] = rv;
            int32_t d = static_cast<int32_t>(src[i]) - static_cast<int32_t>(rv);
            sse_coded += static_cast<uint32_t>(d * d);
        }
    } else {
        for (int r = 0; r < 4; ++r) {
            int32_t out[4];
            av1v3_idct4_1d(deq + r * 4, out);
            for (int c = 0; c < 4; ++c) row_out[r * 4 + c] = av1enc_clip16(out[c]);
        }
        for (int c = 0; c < 4; ++c) {
            int32_t in[4], out[4];
            for (int r = 0; r < 4; ++r) in[r] = row_out[r * 4 + c];
            av1v3_idct4_1d(in, out);
            for (int r = 0; r < 4; ++r) {
                uint8_t rv = av1enc_clip8(static_cast<int32_t>(pred[r * 4 + c]) + ((out[r] + 8) >> 4));
                recon[r * 4 + c] = rv;
                int32_t d = static_cast<int32_t>(src[r * 4 + c]) - static_cast<int32_t>(rv);
                sse_coded += static_cast<uint32_t>(d * d);
            }
        }
    }
    if (static_cast<uint64_t>(sse_skip) <=
        static_cast<uint64_t>(sse_coded) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(nz_bits + 2u)) {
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
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const uint32_t lx_off = sbx * 64u;
    uint32_t read_x = (lx_off < y_stride) ? lx_off : (y_stride - DMA_ALIGN);
    for (uint32_t y = 0u; y < 64u; ++y) {
        uint32_t py = min_u32(sby * 64u + y, height - 1u);
        read_dram_bytes(src_acc, py * y_stride + read_x, &ws->src_y[y * 64u], DMA_ALIGN);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (lx_off + 64u > width) {
        uint32_t vis = (lx_off < width) ? (width - lx_off) : 0u;
        uint32_t base_col = lx_off - read_x;
        for (uint32_t y = 0u; y < 64u; ++y) {
            uint8_t *row = &ws->src_y[y * 64u];
            uint8_t last = row[base_col + (vis ? vis - 1u : 0u)];
            if (base_col != 0u) for (uint32_t x = 0u; x < vis; ++x) row[x] = row[base_col + x];
            for (uint32_t x = vis; x < 64u; ++x) row[x] = last;
        }
    }

    const uint32_t cx_off = sbx * 32u;
    const uint32_t rx = min_u32((cx_off / DMA_ALIGN) * DMA_ALIGN, uv_stride - DMA_ALIGN);
    const bool c_interior = (cx_off + 32u <= cw);
    const uint32_t c_delta = cx_off - rx;
    for (uint32_t plane = 0u; plane < 2u; ++plane) {
        const uint32_t p_off = plane ? v_off : u_off;
        uint8_t *dst_plane = plane ? ws->src_v : ws->src_u;
        for (uint32_t y = 0u; y < 32u; ++y) {
            uint32_t py = min_u32(sby * 32u + y, ch - 1u);
            read_dram_bytes(src_acc, p_off + py * uv_stride + rx, ws->u.dma_strip[y], DMA_ALIGN);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (c_interior) {
            for (uint32_t y = 0u; y < 32u; ++y) {
                const auto *sw = reinterpret_cast<const uint32_t *>(ws->u.dma_strip[y] + c_delta);
                auto *dw = reinterpret_cast<uint32_t *>(&dst_plane[y * 32u]);
                for (uint32_t w = 0u; w < 8u; ++w) dw[w] = sw[w];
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
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    int lx_lo = static_cast<int>(sbx * 64u) - 19;
    int ly_lo = static_cast<int>(sby * 64u) - 19;
    int min_x = av1enc_clamp_i32(lx_lo, 0, static_cast<int>(width) - 1);
    int max_x = av1enc_clamp_i32(lx_lo + 103, 0, static_cast<int>(width) - 1);
    uint32_t rx0 = (static_cast<uint32_t>(min_x) / DMA_ALIGN) * DMA_ALIGN;
    uint32_t rx1 = min_u32(align_up(static_cast<uint32_t>(max_x) + 1u, DMA_ALIGN), y_stride);
    uint32_t rlen = rx1 - rx0;
    const bool y_interior = (lx_lo >= 0 && lx_lo + 104 <= static_cast<int>(width));

    for (uint32_t base_r = 0u; base_r < 104u; base_r += 32u) {
        uint32_t batch = min_u32(32u, 104u - base_r);
        for (uint32_t i = 0u; i < batch; ++i) {
            uint32_t py = static_cast<uint32_t>(
                av1enc_clamp_i32(ly_lo + static_cast<int>(base_r + i), 0, static_cast<int>(height) - 1));
            read_dram_bytes(ref_acc, py * y_stride + rx0, ws->u.dma_strip[i], rlen);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (y_interior) {
            uint32_t off = static_cast<uint32_t>(lx_lo) - rx0;
            for (uint32_t i = 0u; i < batch; ++i) {
                memcpy(&ws->ref_y[(base_r + i) * 104u], ws->u.dma_strip[i] + off, 104u);
            }
        } else {
            for (uint32_t i = 0u; i < batch; ++i) {
                uint8_t *dst = &ws->ref_y[(base_r + i) * 104u];
                const uint8_t *sr = ws->u.dma_strip[i];
                for (uint32_t c = 0u; c < 104u; ++c) {
                    int px = av1enc_clamp_i32(lx_lo + static_cast<int>(c), 0, static_cast<int>(width) - 1);
                    dst[c] = sr[static_cast<uint32_t>(px) - rx0];
                }
            }
        }
    }

    int cx_lo = static_cast<int>(sbx * 32u) - 11;
    int cy_lo = static_cast<int>(sby * 32u) - 11;
    int cmin_x = av1enc_clamp_i32(cx_lo, 0, static_cast<int>(cw) - 1);
    int cmax_x = av1enc_clamp_i32(cx_lo + 55, 0, static_cast<int>(cw) - 1);
    uint32_t crx0 = (static_cast<uint32_t>(cmin_x) / DMA_ALIGN) * DMA_ALIGN;
    uint32_t crx1 = min_u32(align_up(static_cast<uint32_t>(cmax_x) + 1u, DMA_ALIGN), uv_stride);
    uint32_t crlen = crx1 - crx0;
    const bool c_interior = (cx_lo >= 0 && cx_lo + 56 <= static_cast<int>(cw));

    for (uint32_t pl = 0u; pl < 2u; ++pl) {
        const uint32_t p_off = pl ? v_off : u_off;
        uint8_t *dst_pl = pl ? ws->ref_v : ws->ref_u;
        for (uint32_t base_r = 0u; base_r < 56u; base_r += 32u) {
            uint32_t batch = min_u32(32u, 56u - base_r);
            for (uint32_t i = 0u; i < batch; ++i) {
                uint32_t py = static_cast<uint32_t>(
                    av1enc_clamp_i32(cy_lo + static_cast<int>(base_r + i), 0, static_cast<int>(ch) - 1));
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
                        int px = av1enc_clamp_i32(cx_lo + static_cast<int>(c), 0, static_cast<int>(cw) - 1);
                        dst[c] = sr[static_cast<uint32_t>(px) - crx0];
                    }
                }
            }
        }
    }
}

static __attribute__((noinline, optimize("Os"))) uint32_t sse_rect_u8(const uint8_t *a, int a_str, const uint8_t *b, int b_str, int N) {
    uint32_t s = 0u;
    for (int r = 0; r < N; ++r) {
        const uint8_t *ar = a + r * a_str;
        const uint8_t *br = b + r * b_str;
        for (int c = 0; c < N; c += 4) {
            int32_t d0 = static_cast<int32_t>(ar[c + 0]) - static_cast<int32_t>(br[c + 0]);
            int32_t d1 = static_cast<int32_t>(ar[c + 1]) - static_cast<int32_t>(br[c + 1]);
            int32_t d2 = static_cast<int32_t>(ar[c + 2]) - static_cast<int32_t>(br[c + 2]);
            int32_t d3 = static_cast<int32_t>(ar[c + 3]) - static_cast<int32_t>(br[c + 3]);
            s += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        }
    }
    return s;
}

static __attribute__((noinline, optimize("Os"))) uint64_t eval_big_skip(
    WorkerScratch *ws, int mi_rows, int mi_cols, int tr0, int tc0, int tr1, int tc1,
    int sby, int sbx, int lx0, int ly0, int bsize, uint32_t lambda, int allow_hp,
    Av1V3Mi8 *out_info)
{
    int N = (bsize == AV1V3_B64) ? 64 : 32, cN = N >> 1;
    int clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    const uint8_t *sy0 = ws->src_y + ly0 * 64 + lx0;
    const uint8_t *su0 = ws->src_u + cly0 * 32 + clx0;
    const uint8_t *sv0 = ws->src_v + cly0 * 32 + clx0;
    int r_mi = (sby * 64 + ly0) >> 2, c_mi = (sbx * 64 + lx0) >> 2;
    Av1V3MvStack st;
    av1v3_find_mv_stack(&ws->nb, mi_rows, mi_cols, tr0, tc0, tr1, tc1, r_mi, c_mi, bsize, allow_hp, &st);
    Av1V3Mv cmv[3]; uint8_t cmode[3]; uint32_t cmbits[3]; int nc = 0;
    cmode[nc] = AV1ENC_INTER_GLOBAL; cmv[nc] = {0, 0}; cmbits[nc++] = 2u;
    if (st.n >= 1u && (st.mv[0].x || st.mv[0].y) && ((st.mv[0].x & 7) == 0 && (st.mv[0].y & 7) == 0) &&
        st.mv[0].x >= -96 && st.mv[0].x <= 96 && st.mv[0].y >= -96 && st.mv[0].y <= 96) {
        cmode[nc] = AV1ENC_INTER_NEAREST; cmv[nc] = st.mv[0]; cmbits[nc++] = 2u;
    }
    if (st.n >= 2u && (st.mv[1].x || st.mv[1].y) && ((st.mv[1].x & 7) == 0 && (st.mv[1].y & 7) == 0) &&
        (st.mv[1].x != st.mv[0].x || st.mv[1].y != st.mv[0].y) &&
        st.mv[1].x >= -96 && st.mv[1].x <= 96 && st.mv[1].y >= -96 && st.mv[1].y <= 96) {
        cmode[nc] = AV1ENC_INTER_NEAR; cmv[nc] = st.mv[1]; cmbits[nc++] = 3u;
    }
    uint64_t best_c = ~0ULL;
    for (int i = 0; i < nc; ++i) {
        uint64_t pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(cmbits[i] + 2u);
        if (pen >= best_c) continue;
        int dx = cmv[i].x >> 3, dy = cmv[i].y >> 3;
        uint32_t sse_y = sse_rect_u8(sy0, 64, ws->ref_y + (ly0 + 19 + dy) * 104 + (lx0 + 19 + dx), 104, N);
        if (static_cast<uint64_t>(sse_y) + pen >= best_c) continue;
        uint32_t sse_uv;
        if (((cmv[i].x | cmv[i].y) & 15) == 0) {
            int cdx = cmv[i].x >> 4, cdy = cmv[i].y >> 4;
            sse_uv = sse_rect_u8(su0, 32, ws->ref_u + (cly0 + 11 + cdy) * 56 + (clx0 + 11 + cdx), 56, cN)
                   + sse_rect_u8(sv0, 32, ws->ref_v + (cly0 + 11 + cdy) * 56 + (clx0 + 11 + cdx), 56, cN);
        } else {
            av1v3_mc_win(ws->u.enc.pu, cN, cN, ws->ref_u, 56, 56, clx0 + 11, cly0 + 11, cmv[i].x, cmv[i].y, ws->u.enc.im_scratch);
            av1v3_mc_win(ws->u.enc.pv, cN, cN, ws->ref_v, 56, 56, clx0 + 11, cly0 + 11, cmv[i].x, cmv[i].y, ws->u.enc.im_scratch);
            sse_uv = sse_rect_u8(su0, 32, ws->u.enc.pu, cN, cN)
                   + sse_rect_u8(sv0, 32, ws->u.enc.pv, cN, cN);
        }
        uint64_t c = static_cast<uint64_t>(sse_y + sse_uv) + pen;
        if (c < best_c) {
            best_c = c;
            *out_info = { cmv[i].y, cmv[i].x, av1v3_bsize_enc(static_cast<unsigned>(bsize)), 1u, cmode[i], 0u, 1u,
                          static_cast<uint8_t>(bsize == AV1V3_B64 ? AV1V3_TX64 : AV1V3_TX32) };
        }
    }
    return best_c;
}

static __attribute__((noinline, optimize("Os"))) void eval_b16_v3(
    WorkerScratch *ws, const Av1V3SbRecord *rec,
    int is_inter, int allow_hp, int enable_subpel,
    int mi_rows, int mi_cols, int tr0, int tc0, int tr1, int tc1,
    int sy0, int sx0, int sby, int sbx, int br, int bc,
    uint32_t ac_q, uint32_t lambda, Av1V3Cand16 *best)
{
    int lx0 = bc * 16, ly0 = br * 16, clx0 = bc * 8, cly0 = br * 8;
    uint8_t *sy = ws->u.enc.sy_b, *su = ws->u.enc.su_b, *sv = ws->u.enc.sv_b;
    for (int r = 0; r < 16; ++r) memcpy(sy + r * 16, ws->src_y + (ly0 + r) * 64 + lx0, 16u);
    for (int r = 0; r < 8; ++r) {
        memcpy(su + r * 8, ws->src_u + (cly0 + r) * 32 + clx0, 8u);
        memcpy(sv + r * 8, ws->src_v + (cly0 + r) * 32 + clx0, 8u);
    }
    best->cost = ~0ULL;

    if (is_inter) {
        int r_mi = (sby * 64 + ly0) >> 2, c_mi = (sbx * 64 + lx0) >> 2;
        Av1V3MvStack st;
        av1v3_find_mv_stack(&ws->nb, mi_rows, mi_cols, tr0, tc0, tr1, tc1, r_mi, c_mi, AV1V3_B16, allow_hp, &st);
        Av1V3Mv cmv[4]; uint8_t cmode[4]; uint32_t cmbits[4]; int nc = 0;
        cmode[nc] = AV1ENC_INTER_GLOBAL; cmv[nc] = {0, 0}; cmbits[nc++] = 2u;
        if (st.n >= 1u && (st.mv[0].x || st.mv[0].y) &&
            st.mv[0].x >= -96 && st.mv[0].x <= 96 && st.mv[0].y >= -96 && st.mv[0].y <= 96) {
            cmode[nc] = AV1ENC_INTER_NEAREST; cmv[nc] = st.mv[0]; cmbits[nc++] = 2u;
        }
        if (st.n >= 2u && (st.mv[1].x || st.mv[1].y) &&
            (st.mv[1].x != st.mv[0].x || st.mv[1].y != st.mv[0].y) &&
            st.mv[1].x >= -96 && st.mv[1].x <= 96 && st.mv[1].y >= -96 && st.mv[1].y <= 96) {
            cmode[nc] = AV1ENC_INTER_NEAR; cmv[nc] = st.mv[1]; cmbits[nc++] = 3u;
        }
        uint32_t win_mb = 2u; uint8_t win_mode = AV1ENC_INTER_GLOBAL; Av1V3Mv win_mv = {0, 0};
        uint32_t win_skip_y_sse = ~0u, win_skip_uv_sse = ~0u;
        for (int pass = 0; pass < 2; ++pass) {
            int i0 = pass ? nc : 0, i1 = nc;
            if (pass == 1) {
                if (best->cost <= static_cast<uint64_t>(lambda) * 80ULL) break;
                Av1V3Mv pred = st.n ? st.mv[0] : Av1V3Mv{0, 0};
                unsigned b_idx = static_cast<unsigned>(br * 4 + bc);
                Av1V3Mv me;
                Av1V3Mv pm;
                bool used_pre = false;
                if (wait_brisc_me_blk(ws, ws->cur_sb_seq, b_idx, &pm)) {
                    int dx = int(pm.x) - int(pred.x);
                    int dy = int(pm.y) - int(pred.y);
                    if ((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy) <= 32) {
                        me = pm;
                        used_pre = true;
                    }
                }
                if (!used_pre)
                    me = av1v3_search_mv_win(sy, 16, ws->ref_y, lx0, ly0, pred, ac_q, allow_hp, enable_subpel, ws->u.enc.im_scratch);
                int dup = (me.x == 0 && me.y == 0) ||
                          (st.n >= 1u && me.x == st.mv[0].x && me.y == st.mv[0].y) ||
                          (st.n >= 2u && me.x == st.mv[1].x && me.y == st.mv[1].y);
                if (dup) break;
                cmode[nc] = AV1ENC_INTER_NEW; cmv[nc] = me;
                cmbits[nc] = 3u + av1v3_est_mv_diff_bits(me, pred, allow_hp);
                i0 = nc; i1 = nc + 1; nc++;
            }
            for (int i = i0; i < i1; ++i) {
                uint64_t pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(cmbits[i] + 2u);
                if (pen >= best->cost) continue;
                int int_y = ((cmv[i].x | cmv[i].y) & 7) == 0;
                int bx_y = lx0 + 19 + (cmv[i].x >> 3), by_y = ly0 + 19 + (cmv[i].y >> 3);
                uint32_t sse_y;
                if (int_y && bx_y >= 0 && bx_y + 16 <= 104 && by_y >= 0 && by_y + 16 <= 104) {
                    sse_y = sse_rect_u8(sy, 16, ws->ref_y + by_y * 104 + bx_y, 104, 16);
                } else {
                    int_y = 0;
                    av1v3_mc_win(ws->u.enc.py, 16, 16, ws->ref_y, 104, 104, lx0 + 19, ly0 + 19, cmv[i].x << 1, cmv[i].y << 1, ws->u.enc.im_scratch);
                    sse_y = sse_u8(sy, ws->u.enc.py, 256u);
                }
                if (static_cast<uint64_t>(sse_y) + pen >= best->cost) continue;
                int int_uv = ((cmv[i].x | cmv[i].y) & 15) == 0;
                int bx_c = clx0 + 11 + (cmv[i].x >> 4), by_c = cly0 + 11 + (cmv[i].y >> 4);
                uint32_t sse_uv;
                if (int_uv && bx_c >= 0 && bx_c + 8 <= 56 && by_c >= 0 && by_c + 8 <= 56) {
                    sse_uv = sse_rect_u8(su, 8, ws->ref_u + by_c * 56 + bx_c, 56, 8)
                           + sse_rect_u8(sv, 8, ws->ref_v + by_c * 56 + bx_c, 56, 8);
                } else {
                    int_uv = 0;
                    av1v3_mc_win(ws->u.enc.pu, 8, 8, ws->ref_u, 56, 56, clx0 + 11, cly0 + 11, cmv[i].x, cmv[i].y, ws->u.enc.im_scratch);
                    av1v3_mc_win(ws->u.enc.pv, 8, 8, ws->ref_v, 56, 56, clx0 + 11, cly0 + 11, cmv[i].x, cmv[i].y, ws->u.enc.im_scratch);
                    sse_uv = sse_u8(su, ws->u.enc.pu, 64u) + sse_u8(sv, ws->u.enc.pv, 64u);
                }
                uint32_t sse = sse_y + sse_uv;
                uint64_t c = static_cast<uint64_t>(sse) + pen;
                if (c < best->cost) {
                    best->cost = c; win_mb = cmbits[i]; win_mode = cmode[i]; win_mv = cmv[i];
                    win_skip_y_sse = sse_y; win_skip_uv_sse = sse_uv;
                    best->info = { win_mv.y, win_mv.x, av1v3_bsize_enc(AV1V3_B16), 1u, win_mode, 0u, 1u, AV1V3_TX16 };
                    if (int_y) {
                        for (int r = 0; r < 16; ++r) memcpy(best->ry + r * 16, ws->ref_y + (by_y + r) * 104 + bx_y, 16u);
                    } else {
                        memcpy(best->ry, ws->u.enc.py, 256u);
                    }
                    if (int_uv) {
                        for (int r = 0; r < 8; ++r) {
                            memcpy(best->ru + r * 8, ws->ref_u + (by_c + r) * 56 + bx_c, 8u);
                            memcpy(best->rv + r * 8, ws->ref_v + (by_c + r) * 56 + bx_c, 8u);
                        }
                    } else {
                        memcpy(best->ru, ws->u.enc.pu, 64u); memcpy(best->rv, ws->u.enc.pv, 64u);
                    }
                    memset(best->ly, 0, sizeof(best->ly)); memset(best->lu, 0, sizeof(best->lu)); memset(best->lv, 0, sizeof(best->lv));
                }
            }
        }
        /* Coded residual on winning MV: single dual-face 6-block SFPU batch (4 Y + U + V), zero repack memcpy! */
        if (static_cast<uint64_t>(win_skip_y_sse + win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 16ULL) {
            const uint8_t *sp[8], *pp[8]; int16_t *lp[8]; uint8_t *rp[8];
            uint32_t nzo[8], sseo[8];
            uint32_t nb_blk = 0u, s_mask = 0u;
            uint32_t nz = 0u, bits = win_mb + 4u, sse = 0u;
            int do_y = (static_cast<uint64_t>(win_skip_y_sse) > static_cast<uint64_t>(lambda) * 6ULL);
            int do_uv = (static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 6ULL)
                     && (do_y || static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 16ULL);
            if (do_y) {
                for (int b = 0; b < 4; ++b) {
                    int dy = b >> 1, dx = b & 1;
                    int off = dy * 128 + dx * 8;
                    sp[nb_blk] = sy + off; pp[nb_blk] = best->ry + off;
                    lp[nb_blk] = ws->u.enc.cly[dy][dx]; rp[nb_blk] = ws->u.enc.cry + off;
                    s_mask |= (1u << nb_blk);
                    ++nb_blk;
                }
            } else {
                memset(ws->u.enc.cly, 0, sizeof(ws->u.enc.cly));
                memcpy(ws->u.enc.cry, best->ry, 256u);
                bits += 4u; sse += win_skip_y_sse;
            }
            uint32_t uv_base = nb_blk;
            if (do_uv) {
                sp[nb_blk] = su; pp[nb_blk] = best->ru; lp[nb_blk] = ws->u.enc.clu; rp[nb_blk] = ws->u.enc.cru; ++nb_blk;
                sp[nb_blk] = sv; pp[nb_blk] = best->rv; lp[nb_blk] = ws->u.enc.clv; rp[nb_blk] = ws->u.enc.crv; ++nb_blk;
            } else {
                memset(ws->u.enc.clu, 0, 128u); memset(ws->u.enc.clv, 0, 128u);
                memcpy(ws->u.enc.cru, best->ru, 64u); memcpy(ws->u.enc.crv, best->rv, 64u);
                bits += 2u; sse += win_skip_uv_sse;
            }
            if (nb_blk) {
                sfpu_tx8_batch(nb_blk, sp, s_mask, pp, s_mask, lambda, lp, rp, s_mask, nzo, sseo);
                uint32_t nz_y = 0u;
                if (do_y) {
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        nz_y += nzo[b]; sse += sseo[b];
                        bits += est_bits_8x8_nz(nzo[b], ws->u.enc.cly[b >> 1][b & 1u]);
                    }
                }
                nz = nz_y;
                if (do_uv && (nz_y != 0u || static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 16ULL)) {
                    nz += nzo[uv_base] + nzo[uv_base + 1u];
                    sse += sseo[uv_base] + sseo[uv_base + 1u];
                    bits += est_bits_8x8_nz(nzo[uv_base], ws->u.enc.clu)
                          + est_bits_8x8_nz(nzo[uv_base + 1u], ws->u.enc.clv);
                }
            }
            if (nz) {
                uint64_t c = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
                if (c < best->cost) {
                    best->cost = c;
                    best->info = { win_mv.y, win_mv.x, av1v3_bsize_enc(AV1V3_B16), 1u, win_mode, 0u, 0u, AV1V3_TX8 };
                    memcpy(best->ry, ws->u.enc.cry, 256u); memcpy(best->ru, ws->u.enc.cru, 64u); memcpy(best->rv, ws->u.enc.crv, 64u);
                    memcpy(best->ly, ws->u.enc.cly, sizeof(best->ly)); memcpy(best->lu, ws->u.enc.clu, 128u); memcpy(best->lv, ws->u.enc.clv, 128u);
                }
            }
        }
        if (best->cost <= static_cast<uint64_t>(lambda) * 300ULL) return;
    }

    int has_ab = (sby > sy0 || ly0 > 0), has_lf = (sbx > sx0 || lx0 > 0);
    uint8_t aby[16], lfy[16], abu[8], lfu[8], abv[8], lfv[8], tly = 128u;
    if (has_ab) {
        if (ly0 == 0) { memcpy(aby, ws->abv_y + lx0, 16u); memcpy(abu, ws->abv_u + clx0, 8u); memcpy(abv, ws->abv_v + clx0, 8u); }
        else { memcpy(aby, rec->recon_y + (ly0 - 1) * 64 + lx0, 16u); memcpy(abu, rec->recon_u + (cly0 - 1) * 32 + clx0, 8u); memcpy(abv, rec->recon_v + (cly0 - 1) * 32 + clx0, 8u); }
    }
    if (has_lf) {
        if (lx0 == 0) { memcpy(lfy, ws->lft_y + ly0, 16u); memcpy(lfu, ws->lft_u + cly0, 8u); memcpy(lfv, ws->lft_v + cly0, 8u); }
        else {
            for (int r = 0; r < 16; ++r) lfy[r] = rec->recon_y[(ly0 + r) * 64 + (lx0 - 1)];
            for (int r = 0; r < 8; ++r) { lfu[r] = rec->recon_u[(cly0 + r) * 32 + (clx0 - 1)]; lfv[r] = rec->recon_v[(cly0 + r) * 32 + (clx0 - 1)]; }
        }
    }
    if (has_ab && has_lf) {
        if (ly0 == 0 && lx0 == 0) tly = ws->al_y;
        else if (ly0 == 0) tly = ws->abv_y[lx0 - 1];
        else if (lx0 == 0) tly = ws->lft_y[ly0 - 1];
        else tly = rec->recon_y[(ly0 - 1) * 64 + (lx0 - 1)];
    }

    static const uint8_t modes[5] = {0u, 1u, 2u, AV1V3_SMOOTH, AV1V3_PAETH};
    unsigned best_m = 0u; uint32_t best_ps = ~0u;
    for (int mi = 0; mi < 5; ++mi) {
        av1v3_predict_nxn(ws->u.enc.py, 16, aby, lfy, tly, has_ab, has_lf, modes[mi]);
        uint32_t ps = sse_u8(sy, ws->u.enc.py, 256u);
        if (ps < best_ps) { best_ps = ps; best_m = modes[mi]; }
    }
    if (is_inter && static_cast<uint64_t>(best_ps) > best->cost * 3ULL) return;

    av1v3_predict_nxn(ws->u.enc.pu, 8, abu, lfu, 128u, has_ab, has_lf, 0u);
    av1v3_predict_nxn(ws->u.enc.pv, 8, abv, lfv, 128u, has_ab, has_lf, 0u);
    const uint8_t *sp[8], *pp[8]; int16_t *lp[8]; uint8_t *rp[8]; uint32_t nzo[8], sseo[8];

    /* Wavefront 0: U + V + Y(0,0) in ONE 3-block SFPU batch (zero repack memcpy)! */
    uint32_t nz_y = 0u, bits_y = 0u, sse_y = 0u;
    {
        av1v3_predict_nxn(ws->u.enc.pb8[0], 8, aby, lfy, tly, has_ab, has_lf, best_m);
        sp[0] = su; pp[0] = ws->u.enc.pu; lp[0] = ws->u.enc.clu; rp[0] = ws->u.enc.cru;
        sp[1] = sv; pp[1] = ws->u.enc.pv; lp[1] = ws->u.enc.clv; rp[1] = ws->u.enc.crv;
        sp[2] = sy; pp[2] = ws->u.enc.pb8[0]; lp[2] = ws->u.enc.cly[0][0]; rp[2] = ws->u.enc.cry;
        sfpu_tx8_batch(3u, sp, 4u, pp, 0u, lambda, lp, rp, 4u, nzo, sseo);
        nz_y += nzo[2]; sse_y += sseo[2];
        bits_y += est_bits_8x8_nz(nzo[2], ws->u.enc.cly[0][0]);
    }
    uint32_t nz_uv = nzo[0] + nzo[1];
    uint32_t sse_uv_coded = sseo[0] + sseo[1];
    uint32_t bits_uv = est_bits_8x8_nz(nzo[0], ws->u.enc.clu) + est_bits_8x8_nz(nzo[1], ws->u.enc.clv);

    /* Wavefront 1: Y(0,1) + Y(1,0) in ONE 2-block SFPU batch! */
    {
        uint8_t l8_01[8];
        for (int r = 0; r < 8; ++r) l8_01[r] = ws->u.enc.cry[r * 16 + 7];
        av1v3_predict_nxn(ws->u.enc.pb8[0], 8, aby + 8, l8_01, has_ab ? aby[7] : 128u, has_ab, 1, best_m);
        av1v3_predict_nxn(ws->u.enc.pb8[1], 8, ws->u.enc.cry + 7 * 16, lfy + 8, has_lf ? lfy[7] : 128u, 1, has_lf, best_m);
        sp[0] = sy + 8;   pp[0] = ws->u.enc.pb8[0]; lp[0] = ws->u.enc.cly[0][1]; rp[0] = ws->u.enc.cry + 8;
        sp[1] = sy + 128; pp[1] = ws->u.enc.pb8[1]; lp[1] = ws->u.enc.cly[1][0]; rp[1] = ws->u.enc.cry + 128;
        sfpu_tx8_batch(2u, sp, 3u, pp, 0u, lambda, lp, rp, 3u, nzo, sseo);
        nz_y += nzo[0] + nzo[1]; sse_y += sseo[0] + sseo[1];
        bits_y += est_bits_8x8_nz(nzo[0], ws->u.enc.cly[0][1]) + est_bits_8x8_nz(nzo[1], ws->u.enc.cly[1][0]);
    }
    /* Wavefront 2: Y(1,1) */
    {
        uint8_t l8_11[8];
        for (int r = 0; r < 8; ++r) l8_11[r] = ws->u.enc.cry[(8 + r) * 16 + 7];
        av1v3_predict_nxn(ws->u.enc.pb8[0], 8, ws->u.enc.cry + 7 * 16 + 8, l8_11, ws->u.enc.cry[7 * 16 + 7], 1, 1, best_m);
        sp[0] = sy + 136; pp[0] = ws->u.enc.pb8[0]; lp[0] = ws->u.enc.cly[1][1]; rp[0] = ws->u.enc.cry + 136;
        sfpu_tx8_batch(1u, sp, 1u, pp, 0u, lambda, lp, rp, 1u, nzo, sseo);
        nz_y += nzo[0]; sse_y += sseo[0];
        bits_y += est_bits_8x8_nz(nzo[0], ws->u.enc.cly[1][1]);
    }

    uint32_t mb = (is_inter ? 8u : 4u) + ((best_m == 1u || best_m == 2u) ? 2u : 0u);
    uint32_t is_skip = (nz_y == 0u && nz_uv == 0u);
    uint32_t sse = sse_y + sse_uv_coded;
    uint32_t bits = mb + (is_skip ? 1u : (bits_y + bits_uv + 3u));
    uint64_t cost = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
    if (cost < best->cost) {
        best->cost = cost;
        best->info = { 0, 0, av1v3_bsize_enc(AV1V3_B16), 0u, static_cast<uint8_t>(best_m), 0u, static_cast<uint8_t>(is_skip), AV1V3_TX8 };
        memcpy(best->ry, ws->u.enc.cry, 256u);
        memcpy(best->ru, is_skip ? ws->u.enc.pu : ws->u.enc.cru, 64u);
        memcpy(best->rv, is_skip ? ws->u.enc.pv : ws->u.enc.crv, 64u);
        memcpy(best->ly, ws->u.enc.cly, sizeof(best->ly));
        if (is_skip) { memset(best->lu, 0, 128u); memset(best->lv, 0, 128u); }
        else { memcpy(best->lu, ws->u.enc.clu, 128u); memcpy(best->lv, ws->u.enc.clv, 128u); }
    }
}

static __attribute__((noinline, optimize("Os"))) void eval_b8_v3(
    WorkerScratch *ws, const Av1V3SbRecord *rec,
    int is_inter, int allow_hp, int enable_subpel,
    int mi_rows, int mi_cols, int tr0, int tc0, int tr1, int tc1,
    int sy0, int sx0, int sby, int sbx, int r8, int c8,
    uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec,
    uint32_t dc_bias, uint32_t ac_bias, uint32_t lambda, Av1V3Cand8 *best)
{
    int lx0 = c8 * 8, ly0 = r8 * 8, clx0 = c8 * 4, cly0 = r8 * 4;
    uint8_t sy[64], su[16], sv[16];
    for (int r = 0; r < 8; ++r) memcpy(sy + r * 8, ws->src_y + (ly0 + r) * 64 + lx0, 8u);
    for (int r = 0; r < 4; ++r) {
        memcpy(su + r * 4, ws->src_u + (cly0 + r) * 32 + clx0, 4u);
        memcpy(sv + r * 4, ws->src_v + (cly0 + r) * 32 + clx0, 4u);
    }
    best->cost = ~0ULL;

    if (is_inter) {
        int r_mi = (sby * 64 + ly0) >> 2, c_mi = (sbx * 64 + lx0) >> 2;
        Av1V3MvStack st;
        av1v3_find_mv_stack(&ws->nb, mi_rows, mi_cols, tr0, tc0, tr1, tc1, r_mi, c_mi, AV1V3_B8, allow_hp, &st);
        Av1V3Mv cmv[4]; uint8_t cmode[4]; uint32_t cmbits[4]; int nc = 0;
        cmode[nc] = AV1ENC_INTER_GLOBAL; cmv[nc] = {0, 0}; cmbits[nc++] = 2u;
        if (st.n >= 1u && (st.mv[0].x || st.mv[0].y) &&
            st.mv[0].x >= -96 && st.mv[0].x <= 96 && st.mv[0].y >= -96 && st.mv[0].y <= 96) {
            cmode[nc] = AV1ENC_INTER_NEAREST; cmv[nc] = st.mv[0]; cmbits[nc++] = 2u;
        }
        if (st.n >= 2u && (st.mv[1].x || st.mv[1].y) &&
            (st.mv[1].x != st.mv[0].x || st.mv[1].y != st.mv[0].y) &&
            st.mv[1].x >= -96 && st.mv[1].x <= 96 && st.mv[1].y >= -96 && st.mv[1].y <= 96) {
            cmode[nc] = AV1ENC_INTER_NEAR; cmv[nc] = st.mv[1]; cmbits[nc++] = 3u;
        }
        uint8_t py[64], pu[16], pv[16];
        uint32_t win_mb = 2u; uint8_t win_mode = AV1ENC_INTER_GLOBAL; Av1V3Mv win_mv = {0, 0};
        uint32_t win_skip_y_sse = ~0u, win_skip_uv_sse = ~0u;
        for (int i = 0; i < nc; ++i) {
            uint64_t pen = static_cast<uint64_t>(lambda) * static_cast<uint64_t>(cmbits[i] + 2u);
            if (pen >= best->cost) continue;
            int int_y = ((cmv[i].x | cmv[i].y) & 7) == 0;
            int bx_y = lx0 + 19 + (cmv[i].x >> 3), by_y = ly0 + 19 + (cmv[i].y >> 3);
            uint32_t sse_y;
            if (int_y && bx_y >= 0 && bx_y + 8 <= 104 && by_y >= 0 && by_y + 8 <= 104) {
                sse_y = sse_rect_u8(sy, 8, ws->ref_y + by_y * 104 + bx_y, 104, 8);
            } else {
                int_y = 0;
                av1v3_mc_win(py, 8, 8, ws->ref_y, 104, 104, lx0 + 19, ly0 + 19, cmv[i].x << 1, cmv[i].y << 1, ws->u.enc.im_scratch);
                sse_y = sse_u8(sy, py, 64u);
            }
            if (static_cast<uint64_t>(sse_y) + pen >= best->cost) continue;
            int int_uv = ((cmv[i].x | cmv[i].y) & 15) == 0;
            int bx_c = clx0 + 11 + (cmv[i].x >> 4), by_c = cly0 + 11 + (cmv[i].y >> 4);
            uint32_t sse_uv;
            if (int_uv && bx_c >= 0 && bx_c + 4 <= 56 && by_c >= 0 && by_c + 4 <= 56) {
                sse_uv = sse_rect_u8(su, 4, ws->ref_u + by_c * 56 + bx_c, 56, 4)
                       + sse_rect_u8(sv, 4, ws->ref_v + by_c * 56 + bx_c, 56, 4);
            } else {
                int_uv = 0;
                av1v3_mc_win(pu, 4, 4, ws->ref_u, 56, 56, clx0 + 11, cly0 + 11, cmv[i].x, cmv[i].y, ws->u.enc.im_scratch);
                av1v3_mc_win(pv, 4, 4, ws->ref_v, 56, 56, clx0 + 11, cly0 + 11, cmv[i].x, cmv[i].y, ws->u.enc.im_scratch);
                sse_uv = sse_u8(su, pu, 16u) + sse_u8(sv, pv, 16u);
            }
            uint32_t sse = sse_y + sse_uv;
            uint64_t c = static_cast<uint64_t>(sse) + pen;
            if (c < best->cost) {
                best->cost = c; win_mb = cmbits[i]; win_mode = cmode[i]; win_mv = cmv[i];
                win_skip_y_sse = sse_y; win_skip_uv_sse = sse_uv;
                best->info = { win_mv.y, win_mv.x, av1v3_bsize_enc(AV1V3_B8), 1u, win_mode, 0u, 1u, AV1V3_TX8 };
                if (int_y) {
                    for (int r = 0; r < 8; ++r) memcpy(best->ry + r * 8, ws->ref_y + (by_y + r) * 104 + bx_y, 8u);
                } else {
                    memcpy(best->ry, py, 64u);
                }
                if (int_uv) {
                    for (int r = 0; r < 4; ++r) {
                        memcpy(best->ru + r * 4, ws->ref_u + (by_c + r) * 56 + bx_c, 4u);
                        memcpy(best->rv + r * 4, ws->ref_v + (by_c + r) * 56 + bx_c, 4u);
                    }
                } else {
                    memcpy(best->ru, pu, 16u); memcpy(best->rv, pv, 16u);
                }
                memset(best->ly, 0, sizeof(best->ly)); memset(best->lu, 0, sizeof(best->lu)); memset(best->lv, 0, sizeof(best->lv));
            }
        }
        if (static_cast<uint64_t>(win_skip_y_sse + win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 10ULL) {
            uint8_t cry[64], cru[16], crv[16]; int16_t cly[64], clu[16], clv[16];
            uint32_t nz = 0u, nz_y_c = 0u, sse_y_c = win_skip_y_sse;
            if (static_cast<uint64_t>(win_skip_y_sse) > static_cast<uint64_t>(lambda) * 6ULL) {
                const uint8_t *sp[8] = {sy};
                const uint8_t *pp[8] = {best->ry};
                int16_t *lp[8] = {cly};
                uint8_t *rp[8] = {cry};
                uint32_t nzo[8], sseo[8];
                sfpu_tx8_batch(1u, sp, 0u, pp, 0u, lambda, lp, rp, 0u, nzo, sseo);
                nz_y_c = nzo[0]; nz = nz_y_c; sse_y_c = sseo[0];
            } else {
                memset(cly, 0, sizeof(cly));
                memcpy(cry, best->ry, 64u);
            }
            uint32_t sse_uv_c = win_skip_uv_sse, bits_uv_c = 4u;
            if (static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 6ULL &&
                (nz != 0u || static_cast<uint64_t>(win_skip_uv_sse) > static_cast<uint64_t>(lambda) * 10ULL)) {
                uint32_t su_c, sv_c, bu_c, bv_c;
                nz += tx4_rv32_fast(su, best->ru, dc_q, ac_q, dc_rec, ac_rec, dc_bias, ac_bias, lambda, clu, cru, &su_c, nullptr, &bu_c)
                    + tx4_rv32_fast(sv, best->rv, dc_q, ac_q, dc_rec, ac_rec, dc_bias, ac_bias, lambda, clv, crv, &sv_c, nullptr, &bv_c);
                sse_uv_c = su_c + sv_c;
                bits_uv_c = bu_c + bv_c;
            } else {
                memset(clu, 0, sizeof(clu)); memset(clv, 0, sizeof(clv));
                memcpy(cru, best->ru, 16u); memcpy(crv, best->rv, 16u);
            }
            if (nz) {
                uint32_t bits = win_mb + 3u + est_bits_8x8_nz(nz_y_c, cly) + bits_uv_c;
                uint32_t sse = sse_y_c + sse_uv_c;
                uint64_t c = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
                if (c < best->cost) {
                    best->cost = c;
                    best->info = { win_mv.y, win_mv.x, av1v3_bsize_enc(AV1V3_B8), 1u, win_mode, 0u, 0u, AV1V3_TX8 };
                    memcpy(best->ry, cry, 64u); memcpy(best->ru, cru, 16u); memcpy(best->rv, crv, 16u);
                    memcpy(best->ly, cly, 128u); memcpy(best->lu, clu, 32u); memcpy(best->lv, clv, 32u);
                }
            }
        }
        if (best->cost <= static_cast<uint64_t>(lambda) * 300ULL) return;
    }

    int has_ab = (sby > sy0 || ly0 > 0), has_lf = (sbx > sx0 || lx0 > 0);
    uint8_t aby[8], lfy[8], abu[4], lfu[4], abv[4], lfv[4], tly = 128u;
    if (has_ab) {
        if (ly0 == 0) { memcpy(aby, ws->abv_y + lx0, 8u); memcpy(abu, ws->abv_u + clx0, 4u); memcpy(abv, ws->abv_v + clx0, 4u); }
        else { memcpy(aby, rec->recon_y + (ly0 - 1) * 64 + lx0, 8u); memcpy(abu, rec->recon_u + (cly0 - 1) * 32 + clx0, 4u); memcpy(abv, rec->recon_v + (cly0 - 1) * 32 + clx0, 4u); }
    }
    if (has_lf) {
        if (lx0 == 0) { memcpy(lfy, ws->lft_y + ly0, 8u); memcpy(lfu, ws->lft_u + cly0, 4u); memcpy(lfv, ws->lft_v + cly0, 4u); }
        else {
            for (int r = 0; r < 8; ++r) lfy[r] = rec->recon_y[(ly0 + r) * 64 + (lx0 - 1)];
            for (int r = 0; r < 4; ++r) { lfu[r] = rec->recon_u[(cly0 + r) * 32 + (clx0 - 1)]; lfv[r] = rec->recon_v[(cly0 + r) * 32 + (clx0 - 1)]; }
        }
    }
    if (has_ab && has_lf) {
        if (ly0 == 0 && lx0 == 0) tly = ws->al_y;
        else if (ly0 == 0) tly = ws->abv_y[lx0 - 1];
        else if (lx0 == 0) tly = ws->lft_y[ly0 - 1];
        else tly = rec->recon_y[(ly0 - 1) * 64 + (lx0 - 1)];
    }

    static const uint8_t modes[5] = {0u, 1u, 2u, AV1V3_SMOOTH, AV1V3_PAETH};
    unsigned best_m = 0u; uint32_t best_ps = ~0u;
    uint8_t py[64], best_py[64];
    for (int mi = 0; mi < 5; ++mi) {
        av1v3_predict_nxn(py, 8, aby, lfy, tly, has_ab, has_lf, modes[mi]);
        uint32_t ps = sse_u8(sy, py, 64u);
        if (ps < best_ps) { best_ps = ps; best_m = modes[mi]; memcpy(best_py, py, 64u); }
    }
    if (is_inter && static_cast<uint64_t>(best_ps) > best->cost * 3ULL) return;

    uint8_t pu[16], pv[16], cru[16], crv[16]; int16_t clu[16], clv[16];
    av1v3_predict_nxn(pu, 4, abu, lfu, 128u, has_ab, has_lf, 0u);
    av1v3_predict_nxn(pv, 4, abv, lfv, 128u, has_ab, has_lf, 0u);
    uint32_t su_c, sv_c, su_s, sv_s, bu_c, bv_c;
    uint32_t nz_uv = tx4_rv32_fast(su, pu, dc_q, ac_q, dc_rec, ac_rec, dc_bias, ac_bias, lambda, clu, cru, &su_c, &su_s, &bu_c)
                   + tx4_rv32_fast(sv, pv, dc_q, ac_q, dc_rec, ac_rec, dc_bias, ac_bias, lambda, clv, crv, &sv_c, &sv_s, &bv_c);
    uint32_t sse_uv_coded = su_c + sv_c;
    uint32_t sse_uv_skip  = su_s + sv_s;
    uint32_t bits_uv = bu_c + bv_c;
    uint8_t cry[64]; int16_t cly[64];
    const uint8_t *sp[8] = {sy};
    const uint8_t *pp[8] = {best_py};
    int16_t *lp[8] = {cly};
    uint8_t *rp[8] = {cry};
    uint32_t nzo[8], sseo[8];
    sfpu_tx8_batch(1u, sp, 0u, pp, 0u, lambda, lp, rp, 0u, nzo, sseo);
    uint32_t nz_y = nzo[0];
    uint32_t mb = (is_inter ? 8u : 4u) + ((best_m == 1u || best_m == 2u) ? 2u : 0u);
    uint32_t is_skip = (nz_y == 0u && nz_uv == 0u);
    uint32_t sse = sseo[0] + (is_skip ? sse_uv_skip : sse_uv_coded);
    uint32_t bits = mb + (is_skip ? 1u : (est_bits_8x8_nz(nz_y, cly) + bits_uv + 2u));
    uint64_t cost = static_cast<uint64_t>(sse) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
    if (cost < best->cost) {
        best->cost = cost;
        best->info = { 0, 0, av1v3_bsize_enc(AV1V3_B8), 0u, static_cast<uint8_t>(best_m), 0u, static_cast<uint8_t>(is_skip), AV1V3_TX8 };
        memcpy(best->ry, cry, 64u);
        memcpy(best->ru, is_skip ? pu : cru, 16u);
        memcpy(best->rv, is_skip ? pv : crv, 16u);
        memcpy(best->ly, cly, 128u);
        if (is_skip) { memset(best->lu, 0, 32u); memset(best->lv, 0, 32u); }
        else { memcpy(best->lu, clu, 32u); memcpy(best->lv, clv, 32u); }
    }
}

static __attribute__((noinline, optimize("Os"))) void commit_big_skip(
    WorkerScratch *ws, Av1V3SbRecord *rec, int lx0, int ly0, int bsize, const Av1V3Mi8 *info)
{
    int N = (bsize == AV1V3_B64) ? 64 : 32, cN = N >> 1, d8 = N >> 3;
    int r8_0 = ly0 >> 3, c8_0 = lx0 >> 3, clx0 = lx0 >> 1, cly0 = ly0 >> 1;
    for (int r = 0; r < d8; ++r) for (int c = 0; c < d8; ++c) {
        rec->mi[r8_0 + r][c8_0 + c] = *info;
        ws->nb.cur[r8_0 + r][c8_0 + c] = *info;
        memset(rec->levels_y[r8_0 + r][c8_0 + c], 0, 128u);
    }
    for (int r = 0; r < (d8 >> 1); ++r) for (int c = 0; c < (d8 >> 1); ++c) {
        memset(rec->levels_u[(r8_0 >> 1) + r][(c8_0 >> 1) + c], 0, 128u);
        memset(rec->levels_v[(r8_0 >> 1) + r][(c8_0 >> 1) + c], 0, 128u);
    }
    int dx = info->mv_x >> 3, dy = info->mv_y >> 3;
    for (int r = 0; r < N; ++r)
        memcpy(rec->recon_y + (ly0 + r) * 64 + lx0, ws->ref_y + (ly0 + 19 + dy + r) * 104 + (lx0 + 19 + dx), static_cast<size_t>(N));
    if (((info->mv_x | info->mv_y) & 15) == 0) {
        int cdx = info->mv_x >> 4, cdy = info->mv_y >> 4;
        for (int r = 0; r < cN; ++r) {
            memcpy(rec->recon_u + (cly0 + r) * 32 + clx0, ws->ref_u + (cly0 + 11 + cdy + r) * 56 + (clx0 + 11 + cdx), static_cast<size_t>(cN));
            memcpy(rec->recon_v + (cly0 + r) * 32 + clx0, ws->ref_v + (cly0 + 11 + cdy + r) * 56 + (clx0 + 11 + cdx), static_cast<size_t>(cN));
        }
    } else {
        av1v3_mc_win(ws->u.enc.pu, cN, cN, ws->ref_u, 56, 56, clx0 + 11, cly0 + 11, info->mv_x, info->mv_y, ws->u.enc.im_scratch);
        av1v3_mc_win(ws->u.enc.pv, cN, cN, ws->ref_v, 56, 56, clx0 + 11, cly0 + 11, info->mv_x, info->mv_y, ws->u.enc.im_scratch);
        for (int r = 0; r < cN; ++r) {
            memcpy(rec->recon_u + (cly0 + r) * 32 + clx0, ws->u.enc.pu + r * cN, static_cast<size_t>(cN));
            memcpy(rec->recon_v + (cly0 + r) * 32 + clx0, ws->u.enc.pv + r * cN, static_cast<size_t>(cN));
        }
    }
}

static __attribute__((noinline, optimize("Os"))) void commit_b16(
    Av1V3SbRecord *rec, Av1V3NbWin *nb, int br, int bc, const Av1V3Cand16 *b16)
{
    int lx0 = bc * 16, ly0 = br * 16, clx0 = bc * 8, cly0 = br * 8;
    for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
        rec->mi[br * 2 + dy][bc * 2 + dx] = b16->info;
        nb->cur[br * 2 + dy][bc * 2 + dx] = b16->info;
        memcpy(rec->levels_y[br * 2 + dy][bc * 2 + dx], b16->ly[dy][dx], 128u);
    }
    memcpy(rec->levels_u[br][bc], b16->lu, 128u);
    memcpy(rec->levels_v[br][bc], b16->lv, 128u);
    for (int r = 0; r < 16; ++r) memcpy(rec->recon_y + (ly0 + r) * 64 + lx0, b16->ry + r * 16, 16u);
    for (int r = 0; r < 8; ++r) {
        memcpy(rec->recon_u + (cly0 + r) * 32 + clx0, b16->ru + r * 8, 8u);
        memcpy(rec->recon_v + (cly0 + r) * 32 + clx0, b16->rv + r * 8, 8u);
    }
}

static __attribute__((noinline, optimize("Os"))) void commit_b8(
    Av1V3SbRecord *rec, Av1V3NbWin *nb, int r8, int c8, const Av1V3Cand8 *b8)
{
    rec->mi[r8][c8] = b8->info;
    nb->cur[r8][c8] = b8->info;
    memcpy(rec->levels_y[r8][c8], b8->ly, 128u);
    int sub = ((r8 & 1) * 2) + (c8 & 1);
    memcpy(rec->levels_u[r8 >> 1][c8 >> 1] + sub * 16, b8->lu, 32u);
    memcpy(rec->levels_v[r8 >> 1][c8 >> 1] + sub * 16, b8->lv, 32u);
    int lx0 = c8 * 8, ly0 = r8 * 8, clx0 = c8 * 4, cly0 = r8 * 4;
    for (int r = 0; r < 8; ++r) memcpy(rec->recon_y + (ly0 + r) * 64 + lx0, b8->ry + r * 8, 8u);
    for (int r = 0; r < 4; ++r) {
        memcpy(rec->recon_u + (cly0 + r) * 32 + clx0, b8->ru + r * 4, 4u);
        memcpy(rec->recon_v + (cly0 + r) * 32 + clx0, b8->rv + r * 4, 4u);
    }
}

static __attribute__((noinline, optimize("Os"))) void encode_sb_v3(
    WorkerScratch *ws, int is_inter, int allow_hp, int enable_subpel,
    int mi_rows, int mi_cols, int sy0, int sx0, int tr0, int tc0, int tr1, int tc1,
    int sby, int sbx, uint32_t dc_q, uint32_t ac_q, uint32_t dc_rec, uint32_t ac_rec,
    uint32_t dc_bias, uint32_t ac_bias, uint32_t lambda, Av1V3SbRecord *rec)
{
    memset(rec, 0, sizeof(*rec));
    rec->sby = static_cast<uint32_t>(sby);
    rec->sbx = static_cast<uint32_t>(sbx);
    memset(ws->nb.cur, 0, sizeof(ws->nb.cur));

    int fit64 = is_inter && (sby * 64 + 64 <= tr1 * 4) && (sbx * 64 + 64 <= tc1 * 4);
    uint64_t c64 = ~0ULL;
    if (fit64) {
        c64 = eval_big_skip(ws, mi_rows, mi_cols, tr0, tc0, tr1, tc1, sby, sbx, 0, 0, AV1V3_B64, lambda, allow_hp,
                            &ws->u.enc.info64);
        if (c64 <= static_cast<uint64_t>(lambda) * 200ULL) {
            commit_big_skip(ws, rec, 0, 0, AV1V3_B64, &ws->u.enc.info64);
            goto finish_borders;
        }
    }

    {
        uint64_t sb_split = fit64 ? static_cast<uint64_t>(lambda) * 2ULL : 0ULL;
        for (int qy = 0; qy < 2; ++qy) for (int qx = 0; qx < 2; ++qx) {
            int y32 = sby * 64 + qy * 32, x32 = sbx * 64 + qx * 32;
            if (y32 >= tr1 * 4 || x32 >= tc1 * 4) continue;
            int fit32 = is_inter && (y32 + 32 <= tr1 * 4) && (x32 + 32 <= tc1 * 4);
            uint64_t c32 = ~0ULL;
            if (fit32) {
                c32 = eval_big_skip(ws, mi_rows, mi_cols, tr0, tc0, tr1, tc1, sby, sbx, qx * 32, qy * 32, AV1V3_B32, lambda, allow_hp,
                                    &ws->u.enc.info32);
                if (c32 <= static_cast<uint64_t>(lambda) * 60ULL) {
                    commit_big_skip(ws, rec, qx * 32, qy * 32, AV1V3_B32, &ws->u.enc.info32);
                    sb_split += c32;
                    continue;
                }
            }
            uint64_t q32_split = fit32 ? static_cast<uint64_t>(lambda) * 2ULL : 0ULL;
            bool q32_abort = false;
            for (int hy = 0; hy < 2 && !q32_abort; ++hy) for (int hx = 0; hx < 2; ++hx) {
                int br = qy * 2 + hy, bc = qx * 2 + hx;
                if (sby * 64 + br * 16 >= tr1 * 4 || sbx * 64 + bc * 16 >= tc1 * 4) continue;
                eval_b16_v3(ws, rec, is_inter, allow_hp, enable_subpel,
                            mi_rows, mi_cols, tr0, tc0, tr1, tc1, sy0, sx0, sby, sbx, br, bc, ac_q, lambda, &ws->u.enc.c16);
                int use_b8 = 0; uint64_t c8_tot = ~0ULL;
                if (ws->u.enc.c16.cost > static_cast<uint64_t>(lambda) * static_cast<uint64_t>(AV1V3_PART8_TH)) {
                    c8_tot = static_cast<uint64_t>(lambda) * 4ULL;
                    bool b8_abort = false;
                    for (int dy = 0; dy < 2 && !b8_abort; ++dy) for (int dx = 0; dx < 2; ++dx) {
                        eval_b8_v3(ws, rec, is_inter, allow_hp, enable_subpel,
                                   mi_rows, mi_cols, tr0, tc0, tr1, tc1, sy0, sx0, sby, sbx, br * 2 + dy, bc * 2 + dx,
                                   dc_q, ac_q, dc_rec, ac_rec, dc_bias, ac_bias, lambda, &ws->u.enc.c8);
                        commit_b8(rec, &ws->nb, br * 2 + dy, bc * 2 + dx, &ws->u.enc.c8);
                        c8_tot += ws->u.enc.c8.cost;
                        if (c8_tot >= ws->u.enc.c16.cost) { b8_abort = true; break; }
                    }
                    if (c8_tot < ws->u.enc.c16.cost) use_b8 = 1;
                }
                if (use_b8) { q32_split += c8_tot; }
                else { commit_b16(rec, &ws->nb, br, bc, &ws->u.enc.c16); q32_split += ws->u.enc.c16.cost; }
                if (fit32 && q32_split >= c32) { q32_abort = true; break; }
            }
            if (fit32 && c32 < q32_split) {
                commit_big_skip(ws, rec, qx * 32, qy * 32, AV1V3_B32, &ws->u.enc.info32);
                sb_split += c32;
            } else {
                sb_split += q32_split;
            }
            if (fit64 && sb_split >= c64) {
                commit_big_skip(ws, rec, 0, 0, AV1V3_B64, &ws->u.enc.info64);
                goto finish_borders;
            }
        }
        if (fit64 && c64 < sb_split) {
            commit_big_skip(ws, rec, 0, 0, AV1V3_B64, &ws->u.enc.info64);
        }
    }

finish_borders:
    memcpy(rec->bottom_y, rec->recon_y + 63 * 64, 64u);
    memcpy(rec->bottom_u, rec->recon_u + 31 * 32, 32u);
    memcpy(rec->bottom_v, rec->recon_v + 31 * 32, 32u);
    for (int i = 0; i < 64; ++i) rec->right_y[i] = rec->recon_y[i * 64 + 63];
    for (int i = 0; i < 32; ++i) {
        rec->right_u[i] = rec->recon_u[i * 32 + 31];
        rec->right_v[i] = rec->recon_v[i * 32 + 31];
    }
}

/* ==================== PHASE B: PARALLEL NORMATIVE LF (4/6/8/14) + CDEF ==================== */
template <class RecAcc>
static __attribute__((noinline, optimize("Os"))) bool barrier_workers(const RecAcc &rec_acc, uint32_t total_sbs, uint32_t btag, uint32_t bslot,
                            uint32_t rank, uint32_t num_workers, uint32_t frame_start, uint32_t wait_unit,
                            LoopScratch *ls)
{
    for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
    ls->hs_line[0] = btag;
    fence_memory();
    write_dram_bytes(rec_acc, (total_sbs + 8u + rank) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
    noc_async_write_barrier();
    if (rank == 0u) {
        /* Batch up to 64 worker status reads per barrier into ls->dma_row[64][64]. */
        for (uint32_t base = 1u; base < num_workers; base += 64u) {
            uint32_t n = min_u32(64u, num_workers - base);
            uint64_t pending = (n == 64u) ? ~0ULL : ((1ULL << n) - 1ULL);
            const uint32_t start = wall_units();
            while (pending) {
                for (uint32_t k = 0u; k < n; ++k) {
                    if ((pending >> k) & 1ULL) {
                        read_dram_bytes(rec_acc, (total_sbs + 8u + base + k) * SB_SLOT_BYTES,
                                        ls->dma_row[k], DMA_ALIGN);
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t k = 0u; k < n; ++k) {
                    if ((pending >> k) & 1ULL) {
                        uint32_t v = *reinterpret_cast<const volatile uint32_t *>(ls->dma_row[k]);
                        if (v == btag) {
                            pending &= ~(1ULL << k);
                        } else if (v == STATUS_TIMEOUT) {
                            ls->hs_line[0] = STATUS_TIMEOUT;
                            fence_memory();
                            write_dram_bytes(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
                            noc_async_write_barrier();
                            return false;
                        }
                    }
                }
                if (pending) {
                    uint32_t now = wall_units();
                    if ((now - start) >= wait_unit || (now - frame_start) >= 4u * wait_unit) {
                        ls->hs_line[0] = STATUS_TIMEOUT;
                        fence_memory();
                        write_dram_bytes(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
                        noc_async_write_barrier();
                        return false;
                    }
                    for (uint32_t j = 0u; j < 64u; ++j) asm volatile("nop");
                }
            }
        }
        ls->hs_line[0] = btag;
        fence_memory();
        write_dram_bytes(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
        noc_async_write_barrier();
        return true;
    }
    return wait_dram_tag(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, btag,
                         ls->ready_line, frame_start, wait_unit);
}

template <class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("Os"))) void copy_picture_slice_dram(const SrcAcc &src_acc, const DstAcc &dst_acc,
                                    uint32_t pic_pages, uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    for (uint32_t p = rank; p < pic_pages; p += num_workers) {
        noc_async_read_page(p, src_acc, l1_addr(ls->buf_a));
        noc_async_read_barrier();
        fence_memory();
        noc_async_write_page(p, dst_acc, l1_addr(ls->buf_a));
        noc_async_write_barrier();
    }
}

template <class RecAcc, class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("Os"))) void lf_pass_vertical(
    const RecAcc &rec_acc, const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t width, uint32_t height, uint32_t lf_level,
    uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t mi8_rows = height >> 3;
    const uint32_t mi8_cols = width >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;
    const int limit = static_cast<int>(lf_level);
    const int blimit = 2 * (limit + 2) + limit;
    const int thresh = static_cast<int>(lf_level >> 4);

    /* Parallel over 8px luma rows (4px chroma rows) — each row is 100% independent! */
    for (uint32_t r8 = rank; r8 < mi8_rows; r8 += num_workers) {
        uint32_t sby = r8 >> 3, lr = r8 & 7u;
        uint8_t *mi_pages = reinterpret_cast<uint8_t *>(ls->dma_row);
        for (uint32_t sbx = 0u; sbx < sb_cols; sbx += 4u) {
            uint32_t nb = min_u32(4u, sb_cols - sbx);
            for (uint32_t k = 0u; k < nb; ++k) {
                noc_async_read_page((sby * sb_cols + sbx + k) * SB_SLOT_PAGES, rec_acc,
                                    l1_addr(mi_pages + k * PAGE_BYTES));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t k = 0u; k < nb; ++k) {
                const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(mi_pages + k * PAGE_BYTES);
                for (uint32_t lc = 0u; lc < 8u && (sbx + k) * 8u + lc < mi8_cols; ++lc) {
                    ls->p.lfv.row_meta[(sbx + k) * 8u + lc] = pack_lf_meta(nr->mi[lr][lc]);
                }
            }
        }

        /* Luma 8 rows */
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t y = r8 * 8u + r;
            read_dram_bytes(src_acc, y * y_stride, ls->p.lfv.row_y[r], y_stride);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t x = 8u; x < width; x += 8u) {
            uint32_t c8 = x >> 3;
            uint8_t mp = ls->p.lfv.row_meta[c8 - 1u];
            uint8_t mq = ls->p.lfv.row_meta[c8];
            uint32_t bsz_q = av1v3_mi_dim(mq >> 5) * 4u;
            uint32_t tx_p = av1v3_tx_dim((mp >> 2) & 7u) * 4u;
            uint32_t tx_q = av1v3_tx_dim((mq >> 2) & 7u) * 4u;
            bool is_blk = ((x & (bsz_q - 1u)) == 0u);
            if (!is_blk && (x & (tx_q - 1u)) != 0u) continue;
            if (!is_blk && ((mp & 3u) == 3u) && ((mq & 3u) == 3u)) continue;
            uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
            for (uint32_t r = 0u; r < 8u; ++r) {
                if (min_tx >= 16u) av1enc_lf_filter14_1d(&ls->p.lfv.row_y[r][x], 1, limit, blimit, thresh);
                else               av1enc_lf_filter8_1d(&ls->p.lfv.row_y[r][x], 1, limit, blimit, thresh);
            }
        }
        fence_memory();
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t y = r8 * 8u + r;
            write_dram_bytes(dst_acc, y * y_stride, ls->p.lfv.row_y[r], y_stride);
        }
        noc_async_write_barrier();

        /* Chroma U & V (4 rows each) */
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            uint32_t p_off = pl ? v_off : u_off;
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t y = r8 * 4u + r;
                read_dram_bytes(src_acc, p_off + y * uv_stride, ls->p.lfv.row_c[r], uv_stride);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t x = 4u; x < cw; x += 4u) {
                uint32_t c8 = x >> 2;
                uint32_t bp = ls->p.lfv.row_meta[c8 - 1u] >> 5;
                uint32_t bq = ls->p.lfv.row_meta[c8] >> 5;
                uint32_t tx_p = 4u << bp;
                uint32_t tx_q = 4u << bq;
                if ((x & (tx_q - 1u)) != 0u) continue;
                uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (min_tx <= 4u) av1v3_lf_filter4_1d(&ls->p.lfv.row_c[r][x], 1, limit, blimit, thresh);
                    else              av1enc_lf_filter6_1d(&ls->p.lfv.row_c[r][x], 1, limit, blimit, thresh);
                }
            }
            fence_memory();
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t y = r8 * 4u + r;
                write_dram_bytes(dst_acc, p_off + y * uv_stride, ls->p.lfv.row_c[r], uv_stride);
            }
            noc_async_write_barrier();
        }
    }
}

template <class RecAcc, class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("Os"))) void lf_pass_horizontal(
    const RecAcc &rec_acc, const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t width, uint32_t height, uint32_t lf_level,
    uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t mi8_rows = height >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;
    const int limit = static_cast<int>(lf_level);
    const int blimit = 2 * (limit + 2) + limit;
    const int thresh = static_cast<int>(lf_level >> 4);

    /* Unified parallel tasks: [0..sb_cols) = luma cols, [sb_cols..sb_cols+2*pair_cols) = chroma U & V pair cols! */
    const uint32_t pair_cols = (sb_cols + 1u) >> 1;
    const uint32_t total_tasks = sb_cols + 2u * pair_cols;
    for (uint32_t task = rank; task < total_tasks; task += num_workers) {
        if (task < sb_cols) {
            uint32_t sbx = task;
            uint32_t col_off = sbx * 64u;
            uint32_t vis_w = min_u32(64u, width - col_off);
            uint8_t *mi_pages = reinterpret_cast<uint8_t *>(ls->dma_row);
            for (uint32_t sby = 0u; sby < sb_rows; sby += 4u) {
                uint32_t nb = min_u32(4u, sb_rows - sby);
                for (uint32_t k = 0u; k < nb; ++k) {
                    noc_async_read_page(((sby + k) * sb_cols + sbx) * SB_SLOT_PAGES, rec_acc,
                                        l1_addr(mi_pages + k * PAGE_BYTES));
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t k = 0u; k < nb; ++k) {
                    const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(mi_pages + k * PAGE_BYTES);
                    for (uint32_t lr = 0u; lr < 8u && (sby + k) * 8u + lr < mi8_rows; ++lr)
                        for (uint32_t lc = 0u; lc < 8u; ++lc)
                            ls->p.lfh.col_meta[(sby + k) * 8u + lr][lc] = pack_lf_meta(nr->mi[lr][lc]);
                }
            }

            for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
                uint32_t y0 = sby * 64u;
                uint32_t rows = min_u32(64u, height - y0);
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 8u; ++r) memcpy(ls->p.lfh.blk_y[r], ls->prev_bot[r], 64u);
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    read_dram_bytes(src_acc, (y0 + r) * y_stride + col_off, ls->p.lfh.blk_y[8u + r], DMA_ALIGN);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                uint32_t start_r = (sby == 0u) ? 8u : 0u;
                for (uint32_t r = start_r; r < rows; r += 8u) {
                    uint32_t y = y0 + r;
                    uint32_t r8 = y >> 3;
                    for (uint32_t x = 0u; x < vis_w; x += 8u) {
                        uint32_t lc = x >> 3;
                        uint8_t mp = ls->p.lfh.col_meta[r8 - 1u][lc];
                        uint8_t mq = ls->p.lfh.col_meta[r8][lc];
                        uint32_t bsz_q = av1v3_mi_dim(mq >> 5) * 4u;
                        uint32_t tx_p = av1v3_tx_dim((mp >> 2) & 7u) * 4u;
                        uint32_t tx_q = av1v3_tx_dim((mq >> 2) & 7u) * 4u;
                        bool is_blk = ((y & (bsz_q - 1u)) == 0u);
                        if (!is_blk && (y & (tx_q - 1u)) != 0u) continue;
                        if (!is_blk && ((mp & 3u) == 3u) && ((mq & 3u) == 3u)) continue;
                        uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
                        for (uint32_t c = 0u; c < 8u; ++c) {
                            if (min_tx >= 16u) av1enc_lf_filter14_1d(&ls->p.lfh.blk_y[8u + r][x + c], 64, limit, blimit, thresh);
                            else               av1enc_lf_filter8_1d(&ls->p.lfh.blk_y[8u + r][x + c], 64, limit, blimit, thresh);
                        }
                    }
                }
                fence_memory();
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        write_dram_bytes(dst_acc, (y0 - 8u + r) * y_stride + col_off, ls->p.lfh.blk_y[r], DMA_ALIGN);
                    }
                }
                if (sby + 1u < sb_rows) {
                    for (uint32_t r = 0u; r < rows - 8u; ++r) {
                        write_dram_bytes(dst_acc, (y0 + r) * y_stride + col_off, ls->p.lfh.blk_y[8u + r], DMA_ALIGN);
                    }
                    for (uint32_t r = 0u; r < 8u; ++r) memcpy(ls->prev_bot[r], ls->p.lfh.blk_y[8u + rows - 8u + r], 64u);
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        write_dram_bytes(dst_acc, (y0 + r) * y_stride + col_off, ls->p.lfh.blk_y[8u + r], DMA_ALIGN);
                    }
                }
                noc_async_write_barrier();
            }
        } else {
            uint32_t ct = task - sb_cols;
            uint32_t pl = ct / pair_cols;
            uint32_t pc = ct % pair_cols;
            uint32_t sbx0 = pc * 2u;
            uint32_t col_off = sbx0 * 32u;
            uint32_t vis_w = min_u32(64u, cw - col_off);
            uint8_t *mi_pages = reinterpret_cast<uint8_t *>(ls->dma_row);
            for (uint32_t sby = 0u; sby < sb_rows; sby += 2u) {
                uint32_t nb = min_u32(2u, sb_rows - sby);
                uint32_t nh = (sbx0 + 1u < sb_cols) ? 2u : 1u;
                for (uint32_t k = 0u; k < nb; ++k) {
                    for (uint32_t h = 0u; h < nh; ++h) {
                        noc_async_read_page(((sby + k) * sb_cols + sbx0 + h) * SB_SLOT_PAGES, rec_acc,
                                            l1_addr(mi_pages + (k * 2u + h) * PAGE_BYTES));
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t k = 0u; k < nb; ++k) {
                    for (uint32_t h = 0u; h < nh; ++h) {
                        const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(mi_pages + (k * 2u + h) * PAGE_BYTES);
                        for (uint32_t lr = 0u; lr < 8u && (sby + k) * 8u + lr < mi8_rows; ++lr)
                            for (uint32_t lc = 0u; lc < 8u; ++lc)
                                ls->p.lfh.col_meta[(sby + k) * 8u + lr][h * 8u + lc] = pack_lf_meta(nr->mi[lr][lc]);
                    }
                }
            }
            uint32_t p_off = pl ? v_off : u_off;
            for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
                uint32_t y0 = sby * 32u;
                uint32_t rows = min_u32(32u, ch - y0);
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 4u; ++r) memcpy(ls->p.lfh.blk_c[r], ls->prev_bot[r], 64u);
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    read_dram_bytes(src_acc, p_off + (y0 + r) * uv_stride + col_off, ls->p.lfh.blk_c[4u + r], DMA_ALIGN);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                uint32_t start_r = (sby == 0u) ? 4u : 0u;
                for (uint32_t r = start_r; r < rows; r += 4u) {
                    uint32_t y = y0 + r;
                    uint32_t r8 = y >> 2;
                    for (uint32_t x = 0u; x < vis_w; x += 4u) {
                        uint32_t lc = x >> 2;
                        uint32_t bp = ls->p.lfh.col_meta[r8 - 1u][lc] >> 5;
                        uint32_t bq = ls->p.lfh.col_meta[r8][lc] >> 5;
                        uint32_t tx_p = 4u << bp;
                        uint32_t tx_q = 4u << bq;
                        if ((y & (tx_q - 1u)) != 0u) continue;
                        uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            if (min_tx <= 4u) av1v3_lf_filter4_1d(&ls->p.lfh.blk_c[4u + r][x + c], 64, limit, blimit, thresh);
                            else              av1enc_lf_filter6_1d(&ls->p.lfh.blk_c[4u + r][x + c], 64, limit, blimit, thresh);
                        }
                    }
                }
                fence_memory();
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        write_dram_bytes(dst_acc, p_off + (y0 - 4u + r) * uv_stride + col_off, ls->p.lfh.blk_c[r], DMA_ALIGN);
                    }
                }
                if (sby + 1u < sb_rows) {
                    for (uint32_t r = 0u; r < rows - 4u; ++r) {
                        write_dram_bytes(dst_acc, p_off + (y0 + r) * uv_stride + col_off, ls->p.lfh.blk_c[4u + r], DMA_ALIGN);
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) memcpy(ls->prev_bot[r], ls->p.lfh.blk_c[4u + rows - 4u + r], 64u);
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        write_dram_bytes(dst_acc, p_off + (y0 + r) * uv_stride + col_off, ls->p.lfh.blk_c[4u + r], DMA_ALIGN);
                    }
                }
                noc_async_write_barrier();
            }
        }
    }
}

/* Parallel CDEF across SB-pairs (sby, pair_sbx): reads unfilt_acc (2px halo), writes 64B-aligned directly to recon_acc! */
template <class RecAcc, class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("Os"))) void cdef_pass_parallel(
    const RecAcc &rec_acc, const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t width, uint32_t height, uint32_t yp, uint32_t ys, uint32_t uvp, uint32_t uvs,
    uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t pair_cols = (sb_cols + 1u) >> 1;
    const uint32_t total_pairs = sb_rows * pair_cols;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    for (uint32_t idx = rank; idx < total_pairs; idx += num_workers) {
        uint32_t sby = idx / pair_cols;
        uint32_t pc = idx % pair_cols;
        uint32_t sbx0 = pc * 2u;
        uint32_t n_sb = (sbx0 + 1u < sb_cols) ? 2u : 1u;

        uint32_t x0 = sbx0 * 64u, y0 = sby * 64u;
        uint32_t pw = min_u32(n_sb * 64u, width - x0);
        uint32_t ph = min_u32(64u, height - y0);
        uint32_t cx0 = sbx0 * 32u, cy0 = sby * 32u;
        uint32_t cpw = pw >> 1, cph = ph >> 1;

        /* Batch skip-flag MI reads for both SBs in this pair behind ONE barrier */
        for (uint32_t h = 0u; h < n_sb; ++h) {
            uint32_t sb_off = (sby * sb_cols + sbx0 + h) * SB_SLOT_BYTES;
            void *dst_mi = (h == 0u) ? static_cast<void *>(ls->mi_tmp) : static_cast<void *>(ls->dma_row);
            read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Av1V3SbRecord, mi)),
                            dst_mi, sizeof(ls->mi_tmp));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t h = 0u; h < n_sb; ++h) {
            const auto *mi_src = reinterpret_cast<const Av1V3Mi8 (*)[8]>(
                (h == 0u) ? static_cast<const void *>(ls->mi_tmp) : static_cast<const void *>(ls->dma_row));
            for (uint32_t r = 0u; r < 8u; ++r)
                for (uint32_t c = 0u; c < 8u; ++c)
                    ls->p.cdef.skip[h][r * 8u + c] = mi_src[r][c].skip;
        }

        /* Read luma patch with 2px halo: [y0-2 .. y0+ph+1], [x0-2 .. x0+pw+1] -> sy[ph+4][pw+4] (stride 132) */
        {
            int rx_lo = static_cast<int>(x0) - 2;
            int rx_hi = static_cast<int>(x0 + pw) + 1;
            uint32_t dma_x0 = (static_cast<uint32_t>(rx_lo < 0 ? 0 : rx_lo) / DMA_ALIGN) * DMA_ALIGN;
            uint32_t dma_x1 = min_u32(align_up(static_cast<uint32_t>(rx_hi >= static_cast<int>(width) ? static_cast<int>(width) - 1 : rx_hi) + 1u, DMA_ALIGN), y_stride);
            uint32_t dma_len = dma_x1 - dma_x0;
            for (uint32_t r = 0u; r < ph + 4u; ++r) {
                int py = static_cast<int>(y0) + static_cast<int>(r) - 2;
                if (py >= 0 && py < static_cast<int>(height)) {
                    read_dram_bytes(src_acc, static_cast<uint32_t>(py) * y_stride + dma_x0, ls->p.cdef.strip_rd[r], dma_len);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0u; r < ph + 4u; ++r) {
                int py = static_cast<int>(y0) + static_cast<int>(r) - 2;
                if (py < 0 || py >= static_cast<int>(height)) {
                    memset(ls->p.cdef.sy[r], 0, pw + 4u);
                } else {
                    const uint8_t *sr = ls->p.cdef.strip_rd[r];
                    for (uint32_t c = 0u; c < pw + 4u; ++c) {
                        int px = static_cast<int>(x0) + static_cast<int>(c) - 2;
                        ls->p.cdef.sy[r][c] = (px >= 0 && px < static_cast<int>(width)) ? sr[static_cast<uint32_t>(px) - dma_x0] : 0u;
                    }
                }
            }
            for (uint32_t r = 0u; r < ph; ++r) memcpy(ls->p.cdef.dy[r], &ls->p.cdef.sy[2u + r][2], pw);
        }

        /* Read chroma U & V patches with 2px halo (stride 68) */
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            uint32_t p_off = pl ? v_off : u_off;
            auto &sc = pl ? ls->p.cdef.sv : ls->p.cdef.su;
            auto &dc = pl ? ls->p.cdef.dv : ls->p.cdef.du;
            int rx_lo = static_cast<int>(cx0) - 2;
            int rx_hi = static_cast<int>(cx0 + cpw) + 1;
            uint32_t dma_x0 = (static_cast<uint32_t>(rx_lo < 0 ? 0 : rx_lo) / DMA_ALIGN) * DMA_ALIGN;
            uint32_t dma_x1 = min_u32(align_up(static_cast<uint32_t>(rx_hi >= static_cast<int>(cw) ? static_cast<int>(cw) - 1 : rx_hi) + 1u, DMA_ALIGN), uv_stride);
            uint32_t dma_len = dma_x1 - dma_x0;
            for (uint32_t r = 0u; r < cph + 4u; ++r) {
                int py = static_cast<int>(cy0) + static_cast<int>(r) - 2;
                if (py >= 0 && py < static_cast<int>(ch)) {
                    read_dram_bytes(src_acc, p_off + static_cast<uint32_t>(py) * uv_stride + dma_x0, ls->p.cdef.strip_rd[r], dma_len);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0u; r < cph + 4u; ++r) {
                int py = static_cast<int>(cy0) + static_cast<int>(r) - 2;
                if (py < 0 || py >= static_cast<int>(ch)) {
                    memset(sc[r], 0, cpw + 4u);
                } else {
                    const uint8_t *sr = ls->p.cdef.strip_rd[r];
                    for (uint32_t c = 0u; c < cpw + 4u; ++c) {
                        int px = static_cast<int>(cx0) + static_cast<int>(c) - 2;
                        sc[r][c] = (px >= 0 && px < static_cast<int>(cw)) ? sr[static_cast<uint32_t>(px) - dma_x0] : 0u;
                    }
                }
            }
            for (uint32_t r = 0u; r < cph; ++r) {
                memcpy(dc[r], &sc[2u + r][2], cpw);
                if (cpw < 64u) memset(dc[r] + cpw, 0, 64u - cpw);
            }
        }

        /* Apply normative AV1 CDEF on every non-skip 8x8 block in this SB-pair! */
        for (uint32_t by = 0u; by < ph; by += 8u) {
            uint32_t lr = by >> 3;
            for (uint32_t bx = 0u; bx < pw; bx += 8u) {
                uint32_t h = bx >> 6;
                uint32_t lc = (bx >> 3) & 7u;
                if (ls->p.cdef.skip[h][lr * 8u + lc]) continue;
                av1v3_cdef_filter_8x8(
                    &ls->p.cdef.sy[2u + by][2u + bx], 132, &ls->p.cdef.dy[by][bx], 128,
                    &ls->p.cdef.su[2u + (by >> 1)][2u + (bx >> 1)], 68, &ls->p.cdef.du[by >> 1][bx >> 1], 64,
                    &ls->p.cdef.sv[2u + (by >> 1)][2u + (bx >> 1)], 68, &ls->p.cdef.dv[by >> 1][bx >> 1], 64,
                    static_cast<int>(x0 + bx), static_cast<int>(y0 + by),
                    static_cast<int>(width), static_cast<int>(height),
                    yp, ys, uvp, uvs);
            }
        }

        /* Write 64B-aligned filtered Y, U, V directly to recon_acc */
        fence_memory();
        uint32_t y_wr_len = align_up(pw, DMA_ALIGN);
        for (uint32_t r = 0u; r < ph; ++r) {
            if (pw < y_wr_len) memset(&ls->p.cdef.dy[r][pw], 0, y_wr_len - pw);
            write_dram_bytes(dst_acc, (y0 + r) * y_stride + x0, ls->p.cdef.dy[r], y_wr_len);
        }
        for (uint32_t r = 0u; r < cph; ++r) {
            write_dram_bytes(dst_acc, u_off + (cy0 + r) * uv_stride + cx0, ls->p.cdef.du[r], DMA_ALIGN);
            write_dram_bytes(dst_acc, v_off + (cy0 + r) * uv_stride + cx0, ls->p.cdef.dv[r], DMA_ALIGN);
        }
        noc_async_write_barrier();
    }
}

static __attribute__((noinline, optimize("Os"))) void run_worker_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t is_inter = get_arg_val<uint32_t>(ARG_IS_INTER);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);

    const int allow_hp = (flags & FLAG_ALLOW_HP) ? 1 : 0;
    const int enable_subpel = (flags & FLAG_SUBPEL) ? 1 : 0;
    const int enable_lf = (flags & FLAG_LOOP_FLT) ? 1 : 0;

    const uint32_t mi_cols = 2u * ((width + 7u) >> 3), mi_rows = 2u * ((height + 7u) >> 3);
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2, sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto src_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_SOURCE_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_SOURCE_ADDR), PAGE_BYTES);
    const auto ref_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_REF_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_REF_ADDR), PAGE_BYTES);
    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto recon_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECON_ARGS)>(),
                                          get_arg_val<uint32_t>(ARG_RECON_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RC_ARGS)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

    cb_reserve_back(9, 1);
    auto *ws = reinterpret_cast<WorkerScratch *>(get_write_ptr(9));
    memset(&ws->me, 0, sizeof(ws->me));
    fence_memory();
    cb_push_back(9, 1);

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &ws->rc_tmp, sizeof(Av1RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = ws->rc_tmp.cur_qindex;
    }

    load_sfpu_code_and_quant(base_q);

    const uint32_t dc_q = av1enc_dc_qlookup[base_q];
    const uint32_t ac_q = av1enc_ac_qlookup[base_q];
    const uint32_t dc_rec = av1enc_recip24(dc_q), ac_rec = av1enc_recip24(ac_q);
    const uint32_t dc_bias = av1enc_quant_bias(dc_q), ac_bias = av1enc_quant_bias(ac_q);
    uint32_t lambda = static_cast<uint32_t>((static_cast<uint64_t>(ac_q) * static_cast<uint64_t>(ac_q)) >> AV1V3_LAM_SH);
    if (!lambda) lambda = 1u;

    const uint32_t frame_start = wall_units();
    bool timed_out = false;
    uint32_t timeout_site = SITE_NONE;

    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t t_rows = av1enc_tile_rows(sb_rows);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;
    const uint32_t th_sb = (sb_rows + t_rows - 1u) / t_rows;
    const uint32_t slope = is_inter ? 2u : 1u;
    const uint32_t max_d = (tw_sb - 1u) + slope * (th_sb - 1u);
    uint32_t wf_idx = 0u;

    for (uint32_t d = 0u; d <= max_d; ++d) {
        for (uint32_t tr = 0u; tr < t_rows; ++tr) {
            uint32_t sy0 = tr * th_sb, sy1 = min_u32(sy0 + th_sb, sb_rows);
            uint32_t th = sy1 - sy0;
            for (uint32_t tc = 0u; tc < t_cols; ++tc) {
                uint32_t sx0 = tc * tw_sb, sx1 = min_u32(sx0 + tw_sb, sb_cols);
                uint32_t tw = sx1 - sx0;
                uint32_t ly_lo, ly_hi;
                if (is_inter) {
                    ly_lo = (d >= tw) ? ((d - tw + 2u) >> 1) : 0u;
                    ly_hi = min_u32(d >> 1, th - 1u);
                } else {
                    ly_lo = (d >= tw) ? (d - tw + 1u) : 0u;
                    ly_hi = min_u32(d, th - 1u);
                }
                for (uint32_t ly = ly_lo; ly <= ly_hi; ++ly) {
                    uint32_t lx = d - slope * ly;
                    if (lx >= tw) continue;
                    uint32_t sby = sy0 + ly, sbx = sx0 + lx;
                    uint32_t my_wf = wf_idx++;
                    if ((my_wf % num_workers) != rank) continue;

                    const uint32_t sb_idx = sby * sb_cols + sbx;
                    int tr0 = static_cast<int>(sy0 * 16u);
                    int tr1 = static_cast<int>(min_u32(sy1 * 16u, mi_rows));
                    int tc0 = static_cast<int>(sx0 * 16u);
                    int tc1 = static_cast<int>(min_u32(sx1 * 16u, mi_cols));

                    /* Load source + ref window & launch BRISC parallel pre-ME BEFORE neighbor waits! */
                    const uint32_t sb_seq = (tag << 12) | (sb_idx + 1u);
                    bool me_posted = false;
                    ws->cur_sb_seq = sb_seq;
                    if (!timed_out) {
                        read_sb_source(src_acc, width, height, sbx, sby, ws);
                        if (is_inter) {
                            read_sb_ref_window(ref_acc, width, height, sbx, sby, ws);
                            ws->me.tr1 = tr1; ws->me.tc1 = tc1;
                            ws->me.sby = static_cast<int32_t>(sby);
                            ws->me.sbx = static_cast<int32_t>(sbx);
                            ws->me.ac_q = ac_q; ws->me.lambda = lambda;
                            ws->me.allow_hp = allow_hp; ws->me.enable_subpel = enable_subpel;
                            ws->me.src_y_addr = l1_addr(ws->src_y);
                            ws->me.ref_y_addr = l1_addr(ws->ref_y);
                            fence_memory();
                            ws->me.req_seq = sb_seq;
                            fence_memory();
                            me_posted = true;
                        }
                    }

                    if (!timed_out && sbx > sx0) {
                        if (!wait_sb_ready(rec_acc, sb_idx - 1u, tag, ws->ready_line, frame_start, wait_unit)) {
                            timed_out = true; timeout_site = SITE_WORKER_LEFT;
                        }
                    }
                    if (!timed_out && sby > sy0) {
                        if (!wait_sb_ready(rec_acc, sb_idx - sb_cols, tag, ws->ready_line, frame_start, wait_unit)) {
                            timed_out = true; timeout_site = SITE_WORKER_ABOVE;
                        }
                    }
                    if (!timed_out && is_inter && sby > sy0 && sbx + 1u < sx1) {
                        if (!wait_sb_ready(rec_acc, sb_idx - sb_cols + 1u, tag, ws->ready_line, frame_start, wait_unit)) {
                            timed_out = true; timeout_site = SITE_WORKER_ABOVE_RIGHT;
                        }
                    }

                    if (timed_out && me_posted) {
                        ws->me.cancel_seq = sb_seq;
                        fence_memory();
                        wait_brisc_me_ack(ws, sb_seq);
                        me_posted = false;
                    }

                    cb_reserve_back(8, 1);
                    auto *rec = reinterpret_cast<Av1V3SbRecord *>(get_write_ptr(8));
                    if (timed_out) {
                        rec->ready = STATUS_TIMEOUT;
                        rec->pad_hdr[0] = timeout_site;
                        fence_memory();
                        cb_push_back(8, 1);
                        continue;
                    }

                    /* Populate Av1V3NbWin + intra borders from neighbor Page 0s */
                    memset(&ws->nb, 0, sizeof(ws->nb));
                    ws->nb.sby = static_cast<int>(sby);
                    ws->nb.sbx = static_cast<int>(sbx);
                    ws->nb.has_abv = (sby > sy0);
                    ws->nb.has_lft = (sbx > sx0);
                    ws->nb.has_al  = (sby > sy0 && sbx > sx0);
                    ws->nb.has_ar  = (sby > sy0 && sbx + 1u < sx1);
                    ws->al_y = ws->al_u = ws->al_v = 128u;

                    /* Batch up to 4 neighbor Page 0 reads into ws->u.dma_strip (6144 B). */
                    uint8_t *nb_pages = reinterpret_cast<uint8_t *>(ws->u.dma_strip);
                    const bool want_abv = (sby > sy0);
                    const bool want_lft = (sbx > sx0);
                    const bool want_al  = (sby > sy0 && sbx > sx0);
                    const bool want_ar  = (is_inter && sby > sy0 && sbx + 1u < sx1);
                    if (want_abv)
                        noc_async_read_page((sb_idx - sb_cols) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 0u * PAGE_BYTES));
                    if (want_lft)
                        noc_async_read_page((sb_idx - 1u) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 1u * PAGE_BYTES));
                    if (want_al)
                        noc_async_read_page((sb_idx - sb_cols - 1u) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 2u * PAGE_BYTES));
                    if (want_ar)
                        noc_async_read_page((sb_idx - sb_cols + 1u) * SB_SLOT_PAGES, rec_acc, l1_addr(nb_pages + 3u * PAGE_BYTES));
                    if (want_abv || want_lft || want_al || want_ar) {
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    if (want_abv) {
                        const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(nb_pages + 0u * PAGE_BYTES);
                        memcpy(ws->abv_y, nr->bottom_y, 64u);
                        memcpy(ws->abv_u, nr->bottom_u, 32u);
                        memcpy(ws->abv_v, nr->bottom_v, 32u);
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 8; ++c) ws->nb.abv[r][c] = nr->mi[5 + r][c];
                    }
                    if (want_lft) {
                        const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(nb_pages + 1u * PAGE_BYTES);
                        memcpy(ws->lft_y, nr->right_y, 64u);
                        memcpy(ws->lft_u, nr->right_u, 32u);
                        memcpy(ws->lft_v, nr->right_v, 32u);
                        for (int r = 0; r < 8; ++r)
                            for (int c = 0; c < 3; ++c) ws->nb.lft[r][c] = nr->mi[r][5 + c];
                    }
                    if (want_al) {
                        const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(nb_pages + 2u * PAGE_BYTES);
                        ws->al_y = nr->bottom_y[63]; ws->al_u = nr->bottom_u[31]; ws->al_v = nr->bottom_v[31];
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c) ws->nb.al[r][c] = nr->mi[5 + r][5 + c];
                    }
                    if (want_ar) {
                        const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(nb_pages + 3u * PAGE_BYTES);
                        ws->nb.ar = nr->mi[7][0];
                    }

                    encode_sb_v3(ws, static_cast<int>(is_inter), allow_hp, enable_subpel,
                                 static_cast<int>(mi_rows), static_cast<int>(mi_cols),
                                 static_cast<int>(sy0), static_cast<int>(sx0), tr0, tc0, tr1, tc1,
                                 static_cast<int>(sby), static_cast<int>(sbx),
                                 dc_q, ac_q, dc_rec, ac_rec, dc_bias, ac_bias, lambda, rec);

                    if (me_posted) {
                        ws->me.cancel_seq = sb_seq;
                        fence_memory();
                        wait_brisc_me_ack(ws, sb_seq);
                    }

                    fence_memory();
                    cb_push_back(8, 1);
                }
            }
        }
    }

    send_cmd(0xffffffffu);

    /* Phase B: Wait all SBs -> fix odd cross-tile-col chroma pairs -> Parallel LF + CDEF! */
    auto *ls = reinterpret_cast<LoopScratch *>(ws);
    if (!timed_out) {
        for (uint32_t i = rank; i < total_sbs; i += num_workers) {
            if (!wait_sb_ready(rec_acc, i, tag, ls->ready_line, frame_start, wait_unit)) {
                timed_out = true; timeout_site = SITE_LF_ALL_SBS; break;
            }
        }
    }
    if (!timed_out && !barrier_workers(rec_acc, total_sbs, (tag << 4) | 0u, 0u,
                                       rank, num_workers, frame_start, wait_unit, ls)) {
        timed_out = true; timeout_site = SITE_LF_BARRIER;
    }

    /* Stitch any odd SB sitting at a tile-column boundary (sbx == sx0 && (sbx & 1) == 1) */
    if (!timed_out && t_cols > 1u) {
        for (uint32_t tc = 1u; tc < t_cols; ++tc) {
            uint32_t sx0 = tc * tw_sb;
            if ((sx0 & 1u) == 0u || sx0 >= sb_cols) continue;
            for (uint32_t sby = rank; sby < sb_rows; sby += num_workers) {
                uint32_t sb_idx = sby * sb_cols + sx0;
                uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                uint32_t right_off = sb_idx * SB_SLOT_BYTES;
                uint32_t col_off = (sx0 - 1u) * 32u;
                for (uint32_t pl = 0u; pl < 2u; ++pl) {
                    uint32_t p_off = pl ? v_off : u_off;
                    uint32_t rec_off = pl ? static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_v))
                                          : static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_u));
                    read_dram_bytes(rec_acc, left_off + rec_off, ls->dma_row, 1024u);
                    read_dram_bytes(rec_acc, right_off + rec_off, ls->buf_a, 1024u);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                        uint8_t strip[64];
                        memcpy(strip, reinterpret_cast<const uint8_t *>(ls->dma_row) + y * 32u, 32u);
                        memcpy(strip + 32u, ls->buf_a + y * 32u, 32u);
                        memcpy(ls->prev_bot[0], strip, 64u);
                        fence_memory();
                        write_dram_bytes(unfilt_acc, p_off + (sby * 32u + y) * uv_stride + col_off, ls->prev_bot[0], DMA_ALIGN);
                        noc_async_write_barrier();
                    }
                }
            }
        }
        if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | 1u, 1u,
                             rank, num_workers, frame_start, wait_unit, ls)) {
            timed_out = true; timeout_site = SITE_LF_BARRIER;
        }
    }

    const uint32_t best_lf = enable_lf ? av1enc_lf_det_level(base_q) : 0u;
    uint32_t yp = (base_q * static_cast<uint32_t>(AV1V3_CDEF_NUM)) >> 8;
    if (yp > 15u) yp = 15u;
    uint32_t ys = (yp >= 4u) ? 1u : 0u;
    uint32_t uvp = yp >> 1;
    uint32_t uvs = (uvp >= 4u) ? 1u : 0u;
    const bool cdef_on = (yp | ys | uvp | uvs) != 0u;

    if (!timed_out) {
        if (best_lf > 0u) {
            /* Pass 1: LF Vertical (unfilt -> recon) */
            lf_pass_vertical(rec_acc, unfilt_acc, recon_acc, width, height, best_lf, rank, num_workers, ls);
            if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | 2u, 2u,
                                 rank, num_workers, frame_start, wait_unit, ls)) {
                timed_out = true; timeout_site = SITE_LF_BARRIER;
            }
        }
        if (!timed_out && best_lf > 0u) {
            /* Pass 2: LF Horizontal (recon -> unfilt if CDEF on, else recon in-place) */
            if (cdef_on) {
                lf_pass_horizontal(rec_acc, recon_acc, unfilt_acc, width, height, best_lf, rank, num_workers, ls);
            } else {
                lf_pass_horizontal(rec_acc, recon_acc, recon_acc, width, height, best_lf, rank, num_workers, ls);
            }
            if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | 3u, 3u,
                                 rank, num_workers, frame_start, wait_unit, ls)) {
                timed_out = true; timeout_site = SITE_LF_BARRIER;
            }
        }
        if (!timed_out) {
            if (cdef_on) {
                /* Pass 3: Parallel CDEF (unfilt -> recon) */
                cdef_pass_parallel(rec_acc, unfilt_acc, recon_acc, width, height, yp, ys, uvp, uvs, rank, num_workers, ls);
                if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | 4u, 0u,
                                     rank, num_workers, frame_start, wait_unit, ls)) {
                    timed_out = true; timeout_site = SITE_LF_BARRIER;
                }
            } else if (best_lf == 0u) {
                const uint32_t pic_pages = (y_stride * height + 2u * uv_stride * ch + PAGE_BYTES - 1u) / PAGE_BYTES;
                copy_picture_slice_dram(unfilt_acc, recon_acc, pic_pages, rank, num_workers, ls);
                if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | 4u, 0u,
                                     rank, num_workers, frame_start, wait_unit, ls)) {
                    timed_out = true; timeout_site = SITE_LF_BARRIER;
                }
            }
        }
    }

    if (rank == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
        ls->hs_line[0] = timed_out ? STATUS_TIMEOUT : tag;
        ls->hs_line[1] = 0u;
        ls->hs_line[2] = best_lf;
        ls->hs_line[3] = timed_out ? timeout_site : SITE_NONE;
        fence_memory();
        write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
        noc_async_write_barrier();
    }
}

#endif /* AV1ENC_ROLE_WORKER */

#ifdef AV1ENC_ROLE_EC
static void run_ec_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t num_ec = get_arg_val<uint32_t>(ARG_NUM_EC);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t ec_rank = rank - num_workers;

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t t_rows = av1enc_tile_rows(sb_rows);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;
    const uint32_t th_sb = (sb_rows + t_rows - 1u) / t_rows;
    const uint32_t num_tiles = t_cols * t_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);

    cb_reserve_back(9, 1);
    auto *ready_line = reinterpret_cast<uint32_t *>(get_write_ptr(9));

    const uint32_t frame_start = wall_units();
    bool timed_out = false;

    for (uint32_t tidx = ec_rank; tidx < num_tiles; tidx += num_ec) {
        uint32_t tr = tidx / t_cols;
        uint32_t tc = tidx % t_cols;
        uint32_t sy0 = tr * th_sb, sy1 = min_u32(sy0 + th_sb, sb_rows);
        uint32_t sx0 = tc * tw_sb, sx1 = min_u32(sx0 + tw_sb, sb_cols);
        for (uint32_t sby = sy0; sby < sy1; ++sby) {
            for (uint32_t sbx = sx0; sbx < sx1; ++sbx) {
                uint32_t idx = sby * sb_cols + sbx;
                if (!timed_out && !wait_sb_ready(rec_acc, idx, tag, ready_line, frame_start, wait_unit)) {
                    timed_out = true;
                }
                cb_reserve_back(8, 1);
                uint32_t dst = get_write_ptr(8);
                auto *rec = reinterpret_cast<Av1V3SbRecord *>(dst);
                if (timed_out) {
                    rec->ready = STATUS_TIMEOUT;
                    rec->pad_hdr[0] = SITE_EC_SB;
                    fence_memory();
                    cb_push_back(8, 1);
                    continue;
                }
                uint32_t base_page = idx * SB_SLOT_PAGES;
                for (uint32_t p = 0u; p < SB_DATA_PAGES; ++p) {
                    noc_async_read_page(base_page + p, rec_acc, dst + p * PAGE_BYTES);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                fence_memory();
                cb_push_back(8, 1);
            }
        }
    }
}
#endif /* AV1ENC_ROLE_EC */

}  // namespace

void kernel_main() {
#ifdef AV1ENC_ROLE_WORKER
    run_worker_reader();
#else
    run_ec_reader();
#endif
}
