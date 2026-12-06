#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")

#define AV1ENC_NO_CDF_TABLES
#define AV1ENC_NO_TILE_CODER
// AV1ENC_INCLUDE_TABLES
// AV1ENC_INCLUDE_EC_LOG2
#pragma GCC push_options
#pragma GCC optimize("O2")
// AV1ENC_INCLUDE_MATH
// AV1ENC_INCLUDE_LOOP
// AV1ENC_INCLUDE_TILE
#pragma GCC pop_options
// AV1ENC_INCLUDE_COMMON

namespace {
using namespace av1enc;

static_assert(sizeof(Av1SbRecord) == SB_SLOT_BYTES, "Av1SbRecord must be 20,480 B");
static_assert(sizeof(Av1RateControl) == 64u, "Av1RateControl must be 64 B");

struct CandBuf {
    Av1B16Info info;
    uint8_t rec_y[256];
    uint8_t rec_u[64];
    uint8_t rec_v[64];
    int16_t lvl_y[4][64];
    int16_t lvl_u[64];
    int16_t lvl_v[64];
    uint64_t cost;
};

struct alignas(64) WorkerScratch {
    /* All DRAM DMA targets placed first with explicit 64-byte alignment (Blackhole NOC rule). */
    alignas(64) uint32_t ready_line[16];
    alignas(64) Av1RateControl rc_tmp;
    alignas(64) uint8_t above_raw[320];        /* 128 B borders + 192 B b16[4][4] from above SB */
    alignas(64) uint8_t above_right_line[64];  /* 64 B aligned read at offset 320 for b16[3][0] */
    alignas(64) uint8_t above_left_line[64];   /* 64 B aligned read at offset 320 for b16[3][3] */
    alignas(64) uint8_t left_b16_raw[192];     /* 192 B b16[4][4] from left SB */
    alignas(64) uint8_t left_borders[128];     /* 64B right_y + 32B right_u + 32B right_v */
    alignas(64) uint8_t dma_strip[16][192];    /* 3,072 B batched wide DMA strip */
    alignas(64) uint8_t src_y[64 * 64];        /* 4,096 B */
    alignas(64) uint8_t src_u[32 * 32];        /* 1,024 B */
    alignas(64) uint8_t src_v[32 * 32];        /* 1,024 B */
    uint8_t above_y[64];
    uint8_t above_u[32];
    uint8_t above_v[32];
    uint8_t left_y[64];
    uint8_t left_u[32];
    uint8_t left_v[32];
    Av1SbNbrs nb;
    uint8_t ref_y[104 * 104];      /* 10,816 B: [-19..+84] pre-clamped */
    uint8_t ref_u[56 * 56];        /* 3,136 B: [-11..+44] pre-clamped */
    uint8_t ref_v[56 * 56];        /* 3,136 B: [-11..+44] pre-clamped */
    CandBuf best;
    uint8_t py[256], pu[64], pv[64];
    uint8_t ry[256], ru[64], rv[64];
    int16_t ly[4][64], lu[64], lv[64];
    uint8_t tmp_s8[4][64], tmp_p8[4][64], tmp_r8[4][64];
};

/* Reuses CB 9 memory after Phase A SB encoding finishes (zero extra L1 bytes). */
struct alignas(64) LoopScratch {
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hs_line[16];
    alignas(64) uint8_t b16_raw[192];
    alignas(64) uint8_t line_buf[1920];
    alignas(64) uint8_t buf_a[1024];
    alignas(64) uint8_t buf_b[1024];
    alignas(64) uint8_t strip_tile[80][64];    /* 8 top overlap + 64 body + 8 bottom lookahead */
    uint8_t row_skip[AV1ENC_MAX_B16_COLS];
    uint8_t col_skip[68][4];
};

static_assert(sizeof(WorkerScratch) <= 49152u, "WorkerScratch exceeds CB 9 (48 KiB)");
static_assert(sizeof(LoopScratch) <= 49152u, "LoopScratch exceeds CB 9 (48 KiB)");
static_assert((offsetof(WorkerScratch, above_raw) & 63u) == 0u, "above_raw must be 64B aligned");
static_assert((offsetof(WorkerScratch, left_b16_raw) & 63u) == 0u, "left_b16_raw must be 64B aligned");
static_assert((offsetof(WorkerScratch, left_borders) & 63u) == 0u, "left_borders must be 64B aligned");
static_assert((offsetof(LoopScratch, b16_raw) & 63u) == 0u, "b16_raw must be 64B aligned");
static_assert((offsetof(LoopScratch, line_buf) & 63u) == 0u, "line_buf must be 64B aligned");
static_assert((offsetof(LoopScratch, strip_tile) & 63u) == 0u, "strip_tile must be 64B aligned");

static inline volatile int32_t *produce_tile(uint32_t cb) {
    cb_reserve_back(cb, 1);
    return reinterpret_cast<volatile int32_t *>(get_write_ptr(cb));
}

static inline const volatile int32_t *consume_tile(uint32_t cb) {
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    return reinterpret_cast<const volatile int32_t *>(get_read_ptr(cb));
}

static inline void send_cmd(uint32_t cmd) {
    *produce_tile(4) = static_cast<int32_t>(cmd);
    cb_push_back(4, 1);
}

static inline void zero_b16_info(Av1B16Info *b) {
    b->mv_y = 0; b->mv_x = 0; b->is_inter = 0; b->mode = 0; b->uv_mode = 0; b->skip = 0;
}

static inline void load_sfpu_code_and_quant(uint32_t base_q_idx) {
    constexpr uint32_t code_pages = get_compile_time_arg_val(0);
    const auto code_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(6)>(),
                                         get_arg_val<uint32_t>(ARG_CODE_ADDR), CODE_PAGE_BYTES);
    cb_reserve_back(2, code_pages);
    uint32_t dst = get_write_ptr(2);
    for (uint32_t p = 0u; p < code_pages; ++p) {
        noc_async_read_page(p, code_acc, dst + p * CODE_PAGE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(2, code_pages);

    uint32_t dc_q = av1enc_dc_qlookup[base_q_idx];
    uint32_t ac_q = av1enc_ac_qlookup[base_q_idx];
    uint32_t dc_bias = av1enc_quant_bias(dc_q);
    uint32_t ac_bias = av1enc_quant_bias(ac_q);
    uint32_t dc_recip = av1enc_recip24(dc_q);
    uint32_t ac_recip = av1enc_recip24(ac_q);

    auto *qtile = produce_tile(1);
    for (uint32_t v = 0u; v < 8u; ++v) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            bool is_dc = (v == 0u) && ((lane & 7u) == 0u);
            qtile[sfpu_word(v, lane)] = static_cast<int32_t>(is_dc ? dc_q : ac_q);
            qtile[sfpu_word(8u + v, lane)] = static_cast<int32_t>(is_dc ? dc_bias : ac_bias);
            qtile[sfpu_word(16u + v, lane)] = static_cast<int32_t>(is_dc ? dc_recip : ac_recip);
        }
    }
    cb_push_back(1, 1);
}

template <class Access>
static void read_sb_source(const Access &src_acc, uint32_t width, uint32_t height,
                           uint32_t sbx, uint32_t sby, WorkerScratch *ws) {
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
    for (uint32_t plane = 0u; plane < 2u; ++plane) {
        const uint32_t p_off = plane ? v_off : u_off;
        uint8_t *dst_plane = plane ? ws->src_v : ws->src_u;
        for (uint32_t y0 = 0u; y0 < 32u; y0 += 16u) {
            for (uint32_t dy = 0u; dy < 16u; ++dy) {
                uint32_t py = min_u32(sby * 32u + y0 + dy, ch - 1u);
                read_dram_bytes(src_acc, p_off + py * uv_stride + rx, ws->dma_strip[dy], DMA_ALIGN);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t dy = 0u; dy < 16u; ++dy) {
                const uint8_t *sr = ws->dma_strip[dy];
                uint8_t *dr = &dst_plane[(y0 + dy) * 32u];
                for (uint32_t x = 0u; x < 32u; ++x) {
                    uint32_t px = min_u32(cx_off + x, cw - 1u);
                    dr[x] = sr[px - rx];
                }
            }
        }
    }
}

/* Read clamped 104x104 luma [-19..+84] + 56x56 U/V [-11..+44] reference window (64B wide DMA). */
template <class Access>
static void read_sb_ref_window(const Access &ref_acc, uint32_t width, uint32_t height,
                               uint32_t sbx, uint32_t sby, WorkerScratch *ws) {
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    int32_t gx0 = static_cast<int32_t>(sbx * 64u) - 19;
    int32_t gy0 = static_cast<int32_t>(sby * 64u) - 19;
    uint32_t rx = (gx0 > 0) ? (static_cast<uint32_t>(gx0) & ~63u) : 0u;
    uint32_t gx_hi = static_cast<uint32_t>(av1enc_clamp_i32(gx0 + 103, 0, static_cast<int32_t>(width) - 1));
    uint32_t rlen = align_up(gx_hi - rx + 1u, DMA_ALIGN);
    if (rx + rlen > y_stride) rlen = y_stride - rx;
    if (rlen > 192u) rlen = 192u;

    for (uint32_t r0 = 0u; r0 < 104u; r0 += 16u) {
        uint32_t batch = min_u32(16u, 104u - r0);
        for (uint32_t dr = 0u; dr < batch; ++dr) {
            int32_t gy = av1enc_clamp_i32(gy0 + static_cast<int32_t>(r0 + dr), 0, static_cast<int32_t>(height) - 1);
            read_dram_bytes(ref_acc, static_cast<uint32_t>(gy) * y_stride + rx, ws->dma_strip[dr], rlen);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t dr = 0u; dr < batch; ++dr) {
            const uint8_t *sr = ws->dma_strip[dr];
            uint8_t *dst = &ws->ref_y[(r0 + dr) * 104u];
            for (uint32_t c = 0u; c < 104u; ++c) {
                int32_t gx = av1enc_clamp_i32(gx0 + static_cast<int32_t>(c), 0, static_cast<int32_t>(width) - 1);
                dst[c] = sr[static_cast<uint32_t>(gx) - rx];
            }
        }
    }

    int32_t cgx0 = static_cast<int32_t>(sbx * 32u) - 11;
    int32_t cgy0 = static_cast<int32_t>(sby * 32u) - 11;
    uint32_t crx = (cgx0 > 0) ? (static_cast<uint32_t>(cgx0) & ~63u) : 0u;
    uint32_t cgx_hi = static_cast<uint32_t>(av1enc_clamp_i32(cgx0 + 55, 0, static_cast<int32_t>(cw) - 1));
    uint32_t crlen = align_up(cgx_hi - crx + 1u, DMA_ALIGN);
    if (crx + crlen > uv_stride) crlen = uv_stride - crx;
    if (crlen > 192u) crlen = 192u;

    for (uint32_t plane = 0u; plane < 2u; ++plane) {
        const uint32_t p_off = plane ? v_off : u_off;
        uint8_t *dst_plane = plane ? ws->ref_v : ws->ref_u;
        for (uint32_t r0 = 0u; r0 < 56u; r0 += 14u) {
            for (uint32_t dr = 0u; dr < 14u; ++dr) {
                int32_t gy = av1enc_clamp_i32(cgy0 + static_cast<int32_t>(r0 + dr), 0, static_cast<int32_t>(ch) - 1);
                read_dram_bytes(ref_acc, p_off + static_cast<uint32_t>(gy) * uv_stride + crx, ws->dma_strip[dr], crlen);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t dr = 0u; dr < 14u; ++dr) {
                const uint8_t *sr = ws->dma_strip[dr];
                uint8_t *dst = &dst_plane[(r0 + dr) * 56u];
                for (uint32_t c = 0u; c < 56u; ++c) {
                    int32_t gx = av1enc_clamp_i32(cgx0 + static_cast<int32_t>(c), 0, static_cast<int32_t>(cw) - 1);
                    dst[c] = sr[static_cast<uint32_t>(gx) - crx];
                }
            }
        }
    }
}

/* Run 1..4 independent 8x8 blocks through the 4-pass 1D DCT8/Q/DQ/IDCT8 SFPU pipeline (8 lanes/block). */
__attribute__((optimize("O2")))
static void sfpu_blocks_8x8(uint32_t nblks,
                            const uint8_t *const src_ptrs[4],
                            const uint8_t *const pred_ptrs[4],
                            int16_t *const lvl_ptrs[4],
                            uint8_t *const rec_ptrs[4]) {
    /* Pass 0: FDCT8_ROW */
    {
        auto *in_tile = produce_tile(0);
        for (uint32_t b = 0u; b < nblks; ++b) {
            const uint8_t *sp = src_ptrs[b], *pp = pred_ptrs[b];
            for (uint32_t r = 0u; r < 8u; ++r) {
                uint32_t lane = b * 8u + r;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    in_tile[sfpu_word(c, lane)] = static_cast<int32_t>(sp[r * 8u + c]);
                    in_tile[sfpu_word(8u + c, lane)] = static_cast<int32_t>(pp[r * 8u + c]);
                }
            }
        }
        cb_push_back(0, 1);
        send_cmd(0u);
        const auto *out0 = consume_tile(16);
        /* Pass 1: FDCT8_COL_Q_DQ */
        auto *in1 = produce_tile(0);
        for (uint32_t b = 0u; b < nblks; ++b) {
            for (uint32_t c = 0u; c < 8u; ++c) {
                uint32_t dlane = b * 8u + c;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    in1[sfpu_word(r, dlane)] = out0[sfpu_word(c, b * 8u + r)];
                }
            }
        }
        cb_pop_front(16, 1);
        cb_push_back(0, 1);
        send_cmd(1u);
    }
    /* Read Pass 1 output (levels + dq), feed Pass 2 (IDCT8_ROW) */
    {
        const auto *out1 = consume_tile(16);
        auto *in2 = produce_tile(0);
        for (uint32_t b = 0u; b < nblks; ++b) {
            int16_t *lp = lvl_ptrs[b];
            for (uint32_t r = 0u; r < 8u; ++r) {
                uint32_t dlane = b * 8u + r;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    uint32_t slane = b * 8u + c;
                    lp[r * 8u + c] = static_cast<int16_t>(out1[sfpu_word(r, slane)]);
                    in2[sfpu_word(c, dlane)] = out1[sfpu_word(8u + r, slane)];
                }
            }
        }
        cb_pop_front(16, 1);
        cb_push_back(0, 1);
        send_cmd(2u);
    }
    /* Read Pass 2 output, feed Pass 3 (IDCT8_COL_RECON) with pred */
    {
        const auto *out2 = consume_tile(16);
        auto *in3 = produce_tile(0);
        for (uint32_t b = 0u; b < nblks; ++b) {
            const uint8_t *pp = pred_ptrs[b];
            for (uint32_t c = 0u; c < 8u; ++c) {
                uint32_t dlane = b * 8u + c;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    in3[sfpu_word(r, dlane)] = out2[sfpu_word(c, b * 8u + r)];
                    in3[sfpu_word(8u + r, dlane)] = static_cast<int32_t>(pp[r * 8u + c]);
                }
            }
        }
        cb_pop_front(16, 1);
        cb_push_back(0, 1);
        send_cmd(3u);
    }
    /* Read Pass 3 output (reconstructed pixels) */
    {
        const auto *out3 = consume_tile(16);
        for (uint32_t b = 0u; b < nblks; ++b) {
            uint8_t *rp = rec_ptrs[b];
            for (uint32_t c = 0u; c < 8u; ++c) {
                uint32_t slane = b * 8u + c;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    rp[r * 8u + c] = static_cast<uint8_t>(out3[sfpu_word(r, slane)]);
                }
            }
        }
        cb_pop_front(16, 1);
    }
}

static inline uint32_t sad_8x8(const uint8_t a[64], const uint8_t b[64]) {
    uint32_t s = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        s += static_cast<uint32_t>(d < 0 ? -d : d);
    }
    return s;
}

static inline uint32_t sse_buf(const uint8_t *a, const uint8_t *b, uint32_t n) {
    uint32_t s = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        s += static_cast<uint32_t>(d * d);
    }
    return s;
}

__attribute__((optimize("O2")))
static void eval_inter_skip_only_sfpu(WorkerScratch *ws, const uint8_t sy16[256],
                                      const uint8_t su8[64], const uint8_t sv8[64],
                                      uint32_t ly0, uint32_t lx0, uint32_t lambda,
                                      uint8_t mode, int32_t mv_y_q3, int32_t mv_x_q3,
                                      int32_t pred_mv_y, int32_t pred_mv_x, int allow_hp,
                                      uint8_t *best_mode_bits, uint32_t *best_y_sad) {
    av1enc_mc_luma_16x16_win(ws->ref_y, lx0, ly0, mv_y_q3, mv_x_q3, ws->py);
    uint32_t mode_bits = (mode == AV1ENC_INTER_GLOBAL) ? 2u
                       : (mode == AV1ENC_INTER_NEAREST) ? 3u
                       : (2u + av1enc_est_mv_diff_bits(mv_y_q3 - pred_mv_y, mv_x_q3 - pred_mv_x, allow_hp));
    uint32_t sse_y = 0u, ys = 0u;
    for (uint32_t i = 0u; i < 256u; ++i) {
        int32_t d = static_cast<int32_t>(sy16[i]) - static_cast<int32_t>(ws->py[i]);
        sse_y += static_cast<uint32_t>(d * d);
        ys += static_cast<uint32_t>(d < 0 ? -d : d);
    }
    uint64_t cost_y = static_cast<uint64_t>(sse_y) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(mode_bits + 1u);
    if (cost_y >= ws->best.cost) return;

    av1enc_mc_chroma_8x8_win(ws->ref_u, lx0 >> 1, ly0 >> 1, mv_y_q3, mv_x_q3, ws->pu);
    av1enc_mc_chroma_8x8_win(ws->ref_v, lx0 >> 1, ly0 >> 1, mv_y_q3, mv_x_q3, ws->pv);
    uint64_t cost_s = cost_y + static_cast<uint64_t>(sse_buf(su8, ws->pu, 64u) + sse_buf(sv8, ws->pv, 64u));
    if (cost_s < ws->best.cost) {
        ws->best.cost = cost_s;
        ws->best.info.is_inter = 1u;
        ws->best.info.mode = mode;
        ws->best.info.uv_mode = 0u;
        ws->best.info.skip = 1u;
        ws->best.info.mv_y = static_cast<int16_t>(mv_y_q3);
        ws->best.info.mv_x = static_cast<int16_t>(mv_x_q3);
        for (uint32_t i = 0u; i < 256u; ++i) ws->best.rec_y[i] = ws->py[i];
        for (uint32_t i = 0u; i < 64u; ++i) { ws->best.rec_u[i] = ws->pu[i]; ws->best.rec_v[i] = ws->pv[i]; }
        for (uint32_t b = 0u; b < 4u; ++b) for (uint32_t i = 0u; i < 64u; ++i) ws->best.lvl_y[b][i] = 0;
        for (uint32_t i = 0u; i < 64u; ++i) { ws->best.lvl_u[i] = 0; ws->best.lvl_v[i] = 0; }
        *best_mode_bits = static_cast<uint8_t>(mode_bits);
        *best_y_sad = ys;
    }
}

__attribute__((optimize("O2")))
static void eval_inter_coded_sfpu(WorkerScratch *ws, const uint8_t sy16[256],
                                  const uint8_t su8[64], const uint8_t sv8[64],
                                  uint32_t lambda, uint32_t mode_bits) {
    if (ws->best.cost <= static_cast<uint64_t>(lambda) * static_cast<uint64_t>(mode_bits + 7u)) return;
    for (uint32_t i = 0u; i < 256u; ++i) ws->py[i] = ws->best.rec_y[i];
    for (uint32_t i = 0u; i < 64u; ++i) { ws->pu[i] = ws->best.rec_u[i]; ws->pv[i] = ws->best.rec_v[i]; }

    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        for (uint32_t dx = 0u; dx < 2u; ++dx) {
            uint32_t idx = dy * 2u + dx;
            for (uint32_t r = 0u; r < 8u; ++r) {
                for (uint32_t c = 0u; c < 8u; ++c) {
                    ws->tmp_s8[idx][r * 8u + c] = sy16[(dy * 8u + r) * 16u + dx * 8u + c];
                    ws->tmp_p8[idx][r * 8u + c] = ws->py[(dy * 8u + r) * 16u + dx * 8u + c];
                }
            }
        }
    }
    const uint8_t *y_srcs[4] = { ws->tmp_s8[0], ws->tmp_s8[1], ws->tmp_s8[2], ws->tmp_s8[3] };
    const uint8_t *y_prds[4] = { ws->tmp_p8[0], ws->tmp_p8[1], ws->tmp_p8[2], ws->tmp_p8[3] };
    int16_t *y_lvls[4] = { ws->ly[0], ws->ly[1], ws->ly[2], ws->ly[3] };
    uint8_t *y_recs[4] = { ws->tmp_r8[0], ws->tmp_r8[1], ws->tmp_r8[2], ws->tmp_r8[3] };
    sfpu_blocks_8x8(4u, y_srcs, y_prds, y_lvls, y_recs);

    const uint8_t *uv_srcs[4] = { su8, sv8, nullptr, nullptr };
    const uint8_t *uv_prds[4] = { ws->pu, ws->pv, nullptr, nullptr };
    int16_t *uv_lvls[4] = { ws->lu, ws->lv, nullptr, nullptr };
    uint8_t *uv_recs[4] = { ws->ru, ws->rv, nullptr, nullptr };
    sfpu_blocks_8x8(2u, uv_srcs, uv_prds, uv_lvls, uv_recs);

    uint32_t bits = mode_bits + 6u;
    int any_nz = 0;
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        for (uint32_t dx = 0u; dx < 2u; ++dx) {
            uint32_t idx = dy * 2u + dx;
            for (uint32_t k = 0u; k < 64u; ++k) if (ws->ly[idx][k]) any_nz = 1;
            bits += av1enc_est_bits_8x8(ws->ly[idx]);
            for (uint32_t r = 0u; r < 8u; ++r)
                for (uint32_t c = 0u; c < 8u; ++c)
                    ws->ry[(dy * 8u + r) * 16u + dx * 8u + c] = ws->tmp_r8[idx][r * 8u + c];
        }
    }
    for (uint32_t k = 0u; k < 64u; ++k) if (ws->lu[k] || ws->lv[k]) any_nz = 1;
    bits += av1enc_est_bits_8x8(ws->lu) + av1enc_est_bits_8x8(ws->lv);

    uint32_t sse_c = sse_buf(sy16, ws->ry, 256u) + sse_buf(su8, ws->ru, 64u) + sse_buf(sv8, ws->rv, 64u);
    uint64_t cost_c = static_cast<uint64_t>(sse_c) + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(bits);
    if (any_nz && cost_c < ws->best.cost) {
        ws->best.cost = cost_c;
        ws->best.info.skip = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) ws->best.rec_y[i] = ws->ry[i];
        for (uint32_t i = 0u; i < 64u; ++i) { ws->best.rec_u[i] = ws->ru[i]; ws->best.rec_v[i] = ws->rv[i]; }
        for (uint32_t b = 0u; b < 4u; ++b) for (uint32_t i = 0u; i < 64u; ++i) ws->best.lvl_y[b][i] = ws->ly[b][i];
        for (uint32_t i = 0u; i < 64u; ++i) { ws->best.lvl_u[i] = ws->lu[i]; ws->best.lvl_v[i] = ws->lv[i]; }
    }
}

__attribute__((optimize("O2")))
static void eval_intra_cand_sfpu(WorkerScratch *ws, const Av1SbRecord *rec,
                                 const uint8_t sy16[256], const uint8_t su8[64], const uint8_t sv8[64],
                                 uint32_t sby, uint32_t sbx, uint32_t ly0, uint32_t lx0,
                                 uint32_t lambda, uint32_t is_inter_frame, uint32_t inter_y_sad) {
    if (is_inter_frame && ws->best.cost <= static_cast<uint64_t>(lambda) * 8u) return;
    uint32_t y0 = sby * 64u + ly0, x0 = sbx * 64u + lx0;
    int has_ay = (y0 > 0u), has_ly = (x0 > 0u);
    uint8_t ay16[16], ly16[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        ay16[i] = has_ay ? ((ly0 > 0u) ? rec->recon_y[(ly0 - 1u) * 64u + lx0 + i] : ws->above_y[lx0 + i]) : 127u;
        ly16[i] = has_ly ? ((lx0 > 0u) ? rec->recon_y[(ly0 + i) * 64u + lx0 - 1u] : ws->left_y[ly0 + i]) : 129u;
    }

    uint32_t best_ym = AV1ENC_DC, best_sad = 0xffffffffu;
    for (uint32_t m = 0u; m < 3u; ++m) {
        uint32_t sad = 0u;
        for (uint32_t dy = 0u; dy < 2u; ++dy) {
            for (uint32_t dx = 0u; dx < 2u; ++dx) {
                uint8_t s8[64], p8[64];
                for (uint32_t r = 0u; r < 8u; ++r)
                    for (uint32_t c = 0u; c < 8u; ++c)
                        s8[r * 8u + c] = sy16[(dy * 8u + r) * 16u + dx * 8u + c];
                av1enc_predict_8x8(p8, ay16 + dx * 8u, ly16 + dy * 8u, has_ay, has_ly, m);
                sad += sad_8x8(s8, p8);
            }
        }
        if (sad < best_sad) { best_sad = sad; best_ym = m; }
    }
    if (is_inter_frame && best_sad >= inter_y_sad + (inter_y_sad >> 2)) return;

    uint32_t cly0 = ly0 >> 1, clx0 = lx0 >> 1;
    int hca = (sby * 32u + cly0 > 0u), hcl = (sbx * 32u + clx0 > 0u);
    uint8_t au[8], lu_e[8], av[8], lv_e[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        au[i] = hca ? ((cly0 > 0u) ? rec->recon_u[(cly0 - 1u) * 32u + clx0 + i] : ws->above_u[clx0 + i]) : 127u;
        lu_e[i] = hcl ? ((clx0 > 0u) ? rec->recon_u[(cly0 + i) * 32u + clx0 - 1u] : ws->left_u[cly0 + i]) : 129u;
        av[i] = hca ? ((cly0 > 0u) ? rec->recon_v[(cly0 - 1u) * 32u + clx0 + i] : ws->above_v[clx0 + i]) : 127u;
        lv_e[i] = hcl ? ((clx0 > 0u) ? rec->recon_v[(cly0 + i) * 32u + clx0 - 1u] : ws->left_v[cly0 + i]) : 129u;
    }
    av1enc_predict_8x8(ws->pu, au, lu_e, hca, hcl, AV1ENC_DC);
    av1enc_predict_8x8(ws->pv, av, lv_e, hca, hcl, AV1ENC_DC);

    for (uint32_t dy = 0u; dy < 2u; ++dy)
        for (uint32_t dx = 0u; dx < 2u; ++dx)
            for (uint32_t r = 0u; r < 8u; ++r)
                for (uint32_t c = 0u; c < 8u; ++c)
                    ws->tmp_s8[dy * 2u + dx][r * 8u + c] = sy16[(dy * 8u + r) * 16u + dx * 8u + c];

    av1enc_predict_8x8(ws->tmp_p8[0], ay16, ly16, has_ay, has_ly, best_ym);
    {
        const uint8_t *srcs[4] = { ws->tmp_s8[0], su8, sv8, nullptr };
        const uint8_t *prds[4] = { ws->tmp_p8[0], ws->pu, ws->pv, nullptr };
        int16_t *lvls[4] = { ws->ly[0], ws->lu, ws->lv, nullptr };
        uint8_t *recs[4] = { ws->tmp_r8[0], ws->ru, ws->rv, nullptr };
        sfpu_blocks_8x8(3u, srcs, prds, lvls, recs);
    }
    for (uint32_t r = 0u; r < 8u; ++r)
        for (uint32_t c = 0u; c < 8u; ++c) ws->ry[r * 16u + c] = ws->tmp_r8[0][r * 8u + c];

    uint8_t l01[8], a10[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        l01[i] = ws->tmp_r8[0][i * 8u + 7u];
        a10[i] = ws->tmp_r8[0][7u * 8u + i];
    }
    av1enc_predict_8x8(ws->tmp_p8[1], ay16 + 8u, l01, has_ay, 1, best_ym);
    av1enc_predict_8x8(ws->tmp_p8[2], a10, ly16 + 8u, 1, has_ly, best_ym);
    {
        const uint8_t *srcs[4] = { ws->tmp_s8[1], ws->tmp_s8[2], nullptr, nullptr };
        const uint8_t *prds[4] = { ws->tmp_p8[1], ws->tmp_p8[2], nullptr, nullptr };
        int16_t *lvls[4] = { ws->ly[1], ws->ly[2], nullptr, nullptr };
        uint8_t *recs[4] = { ws->tmp_r8[1], ws->tmp_r8[2], nullptr, nullptr };
        sfpu_blocks_8x8(2u, srcs, prds, lvls, recs);
    }
    for (uint32_t r = 0u; r < 8u; ++r) {
        for (uint32_t c = 0u; c < 8u; ++c) {
            ws->ry[r * 16u + 8u + c] = ws->tmp_r8[1][r * 8u + c];
            ws->ry[(8u + r) * 16u + c] = ws->tmp_r8[2][r * 8u + c];
        }
    }

    uint8_t a11[8], l11[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        a11[i] = ws->tmp_r8[1][7u * 8u + i];
        l11[i] = ws->tmp_r8[2][i * 8u + 7u];
    }
    av1enc_predict_8x8(ws->tmp_p8[3], a11, l11, 1, 1, best_ym);
    {
        const uint8_t *srcs[4] = { ws->tmp_s8[3], nullptr, nullptr, nullptr };
        const uint8_t *prds[4] = { ws->tmp_p8[3], nullptr, nullptr, nullptr };
        int16_t *lvls[4] = { ws->ly[3], nullptr, nullptr, nullptr };
        uint8_t *recs[4] = { ws->tmp_r8[3], nullptr, nullptr, nullptr };
        sfpu_blocks_8x8(1u, srcs, prds, lvls, recs);
    }
    for (uint32_t r = 0u; r < 8u; ++r)
        for (uint32_t c = 0u; c < 8u; ++c) ws->ry[(8u + r) * 16u + 8u + c] = ws->tmp_r8[3][r * 8u + c];

    uint32_t bits = is_inter_frame ? 9u : 4u;
    int any_nz = 0;
    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t k = 0u; k < 64u; ++k) if (ws->ly[b][k]) any_nz = 1;
        bits += av1enc_est_bits_8x8(ws->ly[b]);
    }
    for (uint32_t k = 0u; k < 64u; ++k) if (ws->lu[k] || ws->lv[k]) any_nz = 1;
    bits += av1enc_est_bits_8x8(ws->lu) + av1enc_est_bits_8x8(ws->lv);

    uint32_t sse = sse_buf(sy16, ws->ry, 256u) + sse_buf(su8, ws->ru, 64u) + sse_buf(sv8, ws->rv, 64u);
    uint64_t cost = static_cast<uint64_t>(sse)
                  + static_cast<uint64_t>(lambda) * static_cast<uint64_t>(any_nz ? bits : (is_inter_frame ? 8u : 3u));
    if (cost < ws->best.cost) {
        ws->best.cost = cost;
        ws->best.info.is_inter = 0u;
        ws->best.info.mode = static_cast<uint8_t>(best_ym);
        ws->best.info.uv_mode = AV1ENC_DC;
        ws->best.info.skip = any_nz ? 0u : 1u;
        ws->best.info.mv_y = 0;
        ws->best.info.mv_x = 0;
        for (uint32_t i = 0u; i < 256u; ++i) ws->best.rec_y[i] = ws->ry[i];
        for (uint32_t i = 0u; i < 64u; ++i) { ws->best.rec_u[i] = ws->ru[i]; ws->best.rec_v[i] = ws->rv[i]; }
        for (uint32_t b = 0u; b < 4u; ++b) for (uint32_t i = 0u; i < 64u; ++i) ws->best.lvl_y[b][i] = ws->ly[b][i];
        for (uint32_t i = 0u; i < 64u; ++i) { ws->best.lvl_u[i] = ws->lu[i]; ws->best.lvl_v[i] = ws->lv[i]; }
    }
}

__attribute__((optimize("O2")))
static void encode_sb_sfpu(WorkerScratch *ws, Av1SbRecord *rec,
                           uint32_t sby, uint32_t sbx, uint32_t width, uint32_t height,
                           uint32_t base_q, uint32_t is_inter_frame,
                           int allow_hp, int enable_subpel) {
    const uint32_t b16_cols = width >> 4, b16_rows = height >> 4;
    const uint32_t ac_q = av1enc_ac_qlookup[base_q];
    const uint32_t lambda = av1enc_lambda(ac_q);

    ws->nb.sby = sby; ws->nb.sbx = sbx;
    ws->nb.b16_rows = b16_rows; ws->nb.b16_cols = b16_cols;
    for (uint32_t r = 0u; r < 4u; ++r)
        for (uint32_t c = 0u; c < 4u; ++c) zero_b16_info(&ws->nb.cur[r][c]);

    for (uint32_t q32 = 0u; q32 < 4u; ++q32) {
        for (uint32_t q16 = 0u; q16 < 4u; ++q16) {
            uint32_t br = ((q32 >> 1) << 1) | (q16 >> 1);
            uint32_t bc = ((q32 & 1u) << 1) | (q16 & 1u);
            if (sby * 4u + br >= b16_rows || sbx * 4u + bc >= b16_cols) continue;

            uint32_t ly0 = br * 16u, lx0 = bc * 16u;
            uint32_t cly0 = br * 8u, clx0 = bc * 8u;
            uint8_t sy16[256], su8[64], sv8[64];
            for (uint32_t r = 0u; r < 16u; ++r)
                for (uint32_t c = 0u; c < 16u; ++c)
                    sy16[r * 16u + c] = ws->src_y[(ly0 + r) * 64u + lx0 + c];
            for (uint32_t r = 0u; r < 8u; ++r)
                for (uint32_t c = 0u; c < 8u; ++c) {
                    su8[r * 8u + c] = ws->src_u[(cly0 + r) * 32u + clx0 + c];
                    sv8[r * 8u + c] = ws->src_v[(cly0 + r) * 32u + clx0 + c];
                }

            ws->best.cost = ~0ULL;

            if (is_inter_frame) {
                Av1MvStack st;
                av1enc_find_mv_stack(&ws->nb, br, bc, &st);
                int32_t near_y = st.mv[0].y, near_x = st.mv[0].x;
                int32_t me_y = 0, me_x = 0;
                av1enc_search_mv_win(sy16, ws->ref_y, lx0, ly0, near_y, near_x,
                                     ac_q, allow_hp, enable_subpel, &me_y, &me_x);

                uint8_t win_mbits = 2u;
                uint32_t win_ysad = 0xffffffffu;
                eval_inter_skip_only_sfpu(ws, sy16, su8, sv8, ly0, lx0, lambda,
                                          AV1ENC_INTER_GLOBAL, 0, 0, near_y, near_x, allow_hp,
                                          &win_mbits, &win_ysad);
                if ((near_y != 0 || near_x != 0) &&
                    near_y >= -128 && near_y <= 128 && near_x >= -128 && near_x <= 128) {
                    eval_inter_skip_only_sfpu(ws, sy16, su8, sv8, ly0, lx0, lambda,
                                              AV1ENC_INTER_NEAREST, near_y, near_x, near_y, near_x, allow_hp,
                                              &win_mbits, &win_ysad);
                }
                if ((me_y != 0 || me_x != 0) && (me_y != near_y || me_x != near_x)) {
                    eval_inter_skip_only_sfpu(ws, sy16, su8, sv8, ly0, lx0, lambda,
                                              AV1ENC_INTER_NEW, me_y, me_x, near_y, near_x, allow_hp,
                                              &win_mbits, &win_ysad);
                }
                eval_inter_coded_sfpu(ws, sy16, su8, sv8, lambda, win_mbits);
                eval_intra_cand_sfpu(ws, rec, sy16, su8, sv8, sby, sbx, ly0, lx0, lambda, 1u, win_ysad);
            } else {
                eval_intra_cand_sfpu(ws, rec, sy16, su8, sv8, sby, sbx, ly0, lx0, lambda, 0u, 0xffffffffu);
            }

            rec->b16[br][bc] = ws->best.info;
            ws->nb.cur[br][bc] = ws->best.info;

            for (uint32_t dy = 0u; dy < 2u; ++dy)
                for (uint32_t dx = 0u; dx < 2u; ++dx)
                    for (uint32_t k = 0u; k < 64u; ++k)
                        rec->levels_y[br * 2u + dy][bc * 2u + dx][k] = ws->best.lvl_y[dy * 2u + dx][k];
            for (uint32_t k = 0u; k < 64u; ++k) {
                rec->levels_u[br][bc][k] = ws->best.lvl_u[k];
                rec->levels_v[br][bc][k] = ws->best.lvl_v[k];
            }
            for (uint32_t r = 0u; r < 16u; ++r)
                for (uint32_t c = 0u; c < 16u; ++c)
                    rec->recon_y[(ly0 + r) * 64u + lx0 + c] = ws->best.rec_y[r * 16u + c];
            for (uint32_t r = 0u; r < 8u; ++r)
                for (uint32_t c = 0u; c < 8u; ++c) {
                    rec->recon_u[(cly0 + r) * 32u + clx0 + c] = ws->best.rec_u[r * 8u + c];
                    rec->recon_v[(cly0 + r) * 32u + clx0 + c] = ws->best.rec_v[r * 8u + c];
                }
        }
    }
}

/* ---------------- Phase B: 19-Core Parallel AV1 §7.14 Deblocking + SSE + Copy ---------------- */
template <class RecAcc>
static bool barrier_workers(const RecAcc &rec_acc, uint32_t total_sbs, uint32_t btag, uint32_t bslot,
                            uint32_t rank, uint32_t num_workers, uint32_t frame_start,
                            uint32_t wait_unit, LoopScratch *ls) {
    ls->hs_line[0] = btag;
    write_dram_bytes(rec_acc, (total_sbs + 1u) * SB_SLOT_BYTES + rank * DMA_ALIGN, ls->hs_line, DMA_ALIGN);
    noc_async_write_barrier();
    if (rank == 0u) {
        for (uint32_t r = 0u; r < num_workers; ++r) {
            if (!wait_dram_tag(rec_acc, (total_sbs + 1u) * SB_SLOT_BYTES + r * DMA_ALIGN, btag,
                               ls->ready_line, frame_start, wait_unit)) {
                return false;
            }
        }
        ls->hs_line[0] = btag;
        write_dram_bytes(rec_acc, (total_sbs + 2u) * SB_SLOT_BYTES + bslot * DMA_ALIGN, ls->hs_line, DMA_ALIGN);
        noc_async_write_barrier();
    } else {
        if (!wait_dram_tag(rec_acc, (total_sbs + 2u) * SB_SLOT_BYTES + bslot * DMA_ALIGN, btag,
                           ls->ready_line, frame_start, wait_unit)) {
            return false;
        }
    }
    return true;
}

template <class RecAcc, class UnfiltAcc, class CandAcc>
__attribute__((optimize("O2")))
static bool deblock_av1_parallel(
    const RecAcc &rec_acc, const UnfiltAcc &unfilt_acc, const CandAcc &cand_acc,
    uint32_t width, uint32_t height, uint32_t level, uint32_t tag, uint32_t bbase,
    uint32_t rank, uint32_t num_workers, uint32_t frame_start, uint32_t wait_unit,
    LoopScratch *ls) {
    const uint32_t b16_cols = width >> 4, b16_rows = height >> 4;
    const uint32_t sb_cols = (b16_cols + 3u) >> 2, sb_rows = (b16_rows + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const int limit = static_cast<int>(level);
    const int blimit = 3 * limit + 4;
    const int thresh = limit >> 4;

    /* Pass 1: Vertical edges (19-way parallel across rows of Y, U, V; unfilt -> cand) */
    {
        uint32_t y_lo = (height * rank) / num_workers;
        uint32_t y_hi = (height * (rank + 1u)) / num_workers;
        uint32_t cached_by = ~0u;
        for (uint32_t y = y_lo; y < y_hi; ++y) {
            uint32_t by = y >> 4;
            if (by != cached_by) {
                cached_by = by;
                uint32_t sby = by >> 2, br = by & 3u;
                for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
                    uint32_t sb_off = (sby * sb_cols + sbx) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, sb_off + 192u, ls->b16_raw, 192u);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const auto *b16 = reinterpret_cast<const Av1B16Info *>(ls->b16_raw);
                    for (uint32_t bc = 0u; bc < 4u && sbx * 4u + bc < b16_cols; ++bc) {
                        const auto &bi = b16[br * 4u + bc];
                        ls->row_skip[sbx * 4u + bc] = (bi.is_inter && bi.skip) ? 1u : 0u;
                    }
                }
            }
            read_dram_bytes(unfilt_acc, y * y_stride, ls->line_buf, y_stride);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t x = 8u; x < width; x += 8u) {
                uint32_t bx = x >> 4;
                if ((x & 15u) != 0u) {
                    if (ls->row_skip[bx]) continue;
                    av1enc_lf_filter8_1d(ls->line_buf + x, 1, limit, blimit, thresh);
                } else {
                    if (ls->row_skip[bx - 1u] && ls->row_skip[bx])
                        av1enc_lf_filter14_1d(ls->line_buf + x, 1, limit, blimit, thresh);
                    else
                        av1enc_lf_filter8_1d(ls->line_buf + x, 1, limit, blimit, thresh);
                }
            }
            write_dram_bytes(cand_acc, y * y_stride, ls->line_buf, y_stride);
            noc_async_write_barrier();
        }

        uint32_t cy_lo = (ch * rank) / num_workers;
        uint32_t cy_hi = (ch * (rank + 1u)) / num_workers;
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            uint32_t p_off = pl ? v_off : u_off;
            for (uint32_t y = cy_lo; y < cy_hi; ++y) {
                read_dram_bytes(unfilt_acc, p_off + y * uv_stride, ls->line_buf, uv_stride);
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t x = 8u; x < cw; x += 8u) {
                    av1enc_lf_filter6_1d(ls->line_buf + x, 1, limit, blimit, thresh);
                }
                write_dram_bytes(cand_acc, p_off + y * uv_stride, ls->line_buf, uv_stride);
                noc_async_write_barrier();
            }
        }
    }

    if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | bbase, bbase,
                         rank, num_workers, frame_start, wait_unit, ls)) {
        return false;
    }

    /* Pass 2: Horizontal edges (in-place on cand across disjoint 64B column strips of Y, U, V) */
    const uint32_t ny_s = y_stride / DMA_ALIGN;
    const uint32_t nc_s = uv_stride / DMA_ALIGN;
    const uint32_t total_strips = ny_s + 2u * nc_s;
    for (uint32_t sid = rank; sid < total_strips; sid += num_workers) {
        if (sid < ny_s) {
            uint32_t sbx = sid;
            uint32_t x_base = sbx * DMA_ALIGN;
            uint32_t x_vis = (x_base < width) ? min_u32(DMA_ALIGN, width - x_base) : 0u;
            if (x_vis == 0u) continue;
            for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
                uint32_t sb_off = (sby * sb_cols + sbx) * SB_SLOT_BYTES;
                read_dram_bytes(rec_acc, sb_off + 192u, ls->b16_raw, 192u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const auto *b16 = reinterpret_cast<const Av1B16Info *>(ls->b16_raw);
                for (uint32_t br = 0u; br < 4u && sby * 4u + br < b16_rows; ++br) {
                    for (uint32_t bc = 0u; bc < 4u; ++bc) {
                        const auto &bi = b16[br * 4u + bc];
                        ls->col_skip[sby * 4u + br][bc] = (bi.is_inter && bi.skip) ? 1u : 0u;
                    }
                }
            }
            for (uint32_t y0 = 0u; y0 < height; y0 += 64u) {
                uint32_t rows_vis = min_u32(64u, height - y0);
                uint32_t rows_read = min_u32(72u, height - y0);
                if (y0 > 0u) {
                    for (uint32_t r = 0u; r < 8u; ++r)
                        for (uint32_t c = 0u; c < 64u; ++c)
                            ls->strip_tile[r][c] = ls->strip_tile[64u + r][c];
                }
                for (uint32_t r = 0u; r < rows_read; ++r) {
                    read_dram_bytes(cand_acc, (y0 + r) * y_stride + x_base, ls->strip_tile[8u + r], DMA_ALIGN);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                uint32_t y_start = (y0 == 0u) ? 8u : y0;
                uint32_t y_end = y0 + rows_vis;
                for (uint32_t y = y_start; y < y_end; y += 8u) {
                    uint32_t by = y >> 4;
                    uint32_t tr = 8u + (y - y0);
                    if ((y & 15u) != 0u) {
                        for (uint32_t c = 0u; c < x_vis; ++c) {
                            if (ls->col_skip[by][c >> 4]) continue;
                            av1enc_lf_filter8_1d(&ls->strip_tile[tr][c], 64, limit, blimit, thresh);
                        }
                    } else {
                        for (uint32_t c = 0u; c < x_vis; ++c) {
                            uint32_t bc = c >> 4;
                            if (ls->col_skip[by - 1u][bc] && ls->col_skip[by][bc])
                                av1enc_lf_filter14_1d(&ls->strip_tile[tr][c], 64, limit, blimit, thresh);
                            else
                                av1enc_lf_filter8_1d(&ls->strip_tile[tr][c], 64, limit, blimit, thresh);
                        }
                    }
                }
                if (y0 > 0u) {
                    for (uint32_t r = 2u; r < 8u; ++r) {
                        write_dram_bytes(cand_acc, (y0 - 8u + r) * y_stride + x_base, ls->strip_tile[r], DMA_ALIGN);
                    }
                }
                for (uint32_t r = 0u; r < rows_vis; ++r) {
                    write_dram_bytes(cand_acc, (y0 + r) * y_stride + x_base, ls->strip_tile[8u + r], DMA_ALIGN);
                }
                noc_async_write_barrier();
            }
        } else {
            uint32_t csid = sid - ny_s;
            uint32_t pl = (csid >= nc_s) ? 1u : 0u;
            uint32_t cs = pl ? (csid - nc_s) : csid;
            uint32_t p_off = pl ? v_off : u_off;
            uint32_t x_base = cs * DMA_ALIGN;
            uint32_t x_vis = (x_base < cw) ? min_u32(DMA_ALIGN, cw - x_base) : 0u;
            if (x_vis == 0u) continue;
            for (uint32_t y0 = 0u; y0 < ch; y0 += 64u) {
                uint32_t rows_vis = min_u32(64u, ch - y0);
                uint32_t rows_read = min_u32(72u, ch - y0);
                if (y0 > 0u) {
                    for (uint32_t r = 0u; r < 8u; ++r)
                        for (uint32_t c = 0u; c < 64u; ++c)
                            ls->strip_tile[r][c] = ls->strip_tile[64u + r][c];
                }
                for (uint32_t r = 0u; r < rows_read; ++r) {
                    read_dram_bytes(cand_acc, p_off + (y0 + r) * uv_stride + x_base, ls->strip_tile[8u + r], DMA_ALIGN);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                uint32_t y_start = (y0 == 0u) ? 8u : y0;
                uint32_t y_end = y0 + rows_vis;
                for (uint32_t y = y_start; y < y_end; y += 8u) {
                    uint32_t tr = 8u + (y - y0);
                    for (uint32_t c = 0u; c < x_vis; ++c) {
                        av1enc_lf_filter6_1d(&ls->strip_tile[tr][c], 64, limit, blimit, thresh);
                    }
                }
                if (y0 > 0u) {
                    for (uint32_t r = 5u; r < 8u; ++r) {
                        write_dram_bytes(cand_acc, p_off + (y0 - 8u + r) * uv_stride + x_base, ls->strip_tile[r], DMA_ALIGN);
                    }
                }
                for (uint32_t r = 0u; r < rows_vis; ++r) {
                    write_dram_bytes(cand_acc, p_off + (y0 + r) * uv_stride + x_base, ls->strip_tile[8u + r], DMA_ALIGN);
                }
                noc_async_write_barrier();
            }
        }
    }

    return barrier_workers(rec_acc, total_sbs, (tag << 4) | (bbase + 1u), bbase + 1u,
                           rank, num_workers, frame_start, wait_unit, ls);
}

template <class SrcAcc, class PicAcc>
__attribute__((optimize("O2")))
static uint64_t compute_slice_sse_dram(
    const SrcAcc &src_acc, const PicAcc &pic_acc,
    uint32_t width, uint32_t height,
    uint32_t slice_idx, uint32_t slice_count, LoopScratch *ls) {
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    uint64_t sse = 0ULL;
    const uint32_t planes_w[3] = { width, cw, cw };
    const uint32_t planes_h[3] = { height, ch, ch };
    const uint32_t planes_st[3] = { y_stride, uv_stride, uv_stride };
    const uint32_t planes_off[3] = { 0u, u_off, v_off };

    for (uint32_t p = 0u; p < 3u; ++p) {
        uint32_t pw = planes_w[p], ph = planes_h[p], pst = planes_st[p], poff = planes_off[p];
        uint32_t y_lo = (ph * slice_idx) / slice_count;
        uint32_t y_hi = (ph * (slice_idx + 1u)) / slice_count;
        uint32_t rows_per_chunk = 1024u / pst;
        if (rows_per_chunk == 0u) rows_per_chunk = 1u;
        for (uint32_t y = y_lo; y < y_hi; y += rows_per_chunk) {
            uint32_t nr = min_u32(rows_per_chunk, y_hi - y);
            uint32_t bytes = nr * pst;
            uint32_t off = poff + y * pst;
            read_dram_bytes(src_acc, off, ls->buf_a, bytes);
            read_dram_bytes(pic_acc, off, ls->buf_b, bytes);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0u; r < nr; ++r) {
                const uint8_t *a = ls->buf_a + r * pst;
                const uint8_t *b = ls->buf_b + r * pst;
                uint32_t row_sse = 0u;
                for (uint32_t x = 0u; x < pw; ++x) {
                    int32_t d = static_cast<int32_t>(a[x]) - static_cast<int32_t>(b[x]);
                    row_sse += static_cast<uint32_t>(d * d);
                }
                sse += row_sse;
            }
        }
    }
    return sse;
}

template <class SrcPicAcc, class DstPicAcc>
static void copy_picture_slice_dram(
    const SrcPicAcc &src_pic, const DstPicAcc &dst_pic,
    uint32_t picture_pages, uint32_t rank, uint32_t num_workers, LoopScratch *ls) {
    for (uint32_t p = rank; p < picture_pages; p += num_workers) {
        noc_async_read_page(p, src_pic, l1_addr(ls->buf_a));
        noc_async_read_barrier();
        noc_async_write_page(p, dst_pic, l1_addr(ls->buf_a));
        noc_async_write_barrier();
    }
}

static void run_worker_reader() {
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

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;

    const auto src_acc = TensorAccessor(TensorAccessorArgs<11>(),
                                        get_arg_val<uint32_t>(ARG_SOURCE_ADDR), PAGE_BYTES);
    const auto ref_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),
                                        get_arg_val<uint32_t>(ARG_REF_ADDR), PAGE_BYTES);
    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto recon_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(3)>(),
                                          get_arg_val<uint32_t>(ARG_RECON_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(7)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);
    const auto cand1_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(8)>(),
                                          get_arg_val<uint32_t>(ARG_CAND1_ADDR), PAGE_BYTES);
    const auto cand2_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(9)>(),
                                          get_arg_val<uint32_t>(ARG_CAND2_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(10)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

    cb_reserve_back(9, 1);
    auto *ws = reinterpret_cast<WorkerScratch *>(get_write_ptr(9));

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &ws->rc_tmp, sizeof(Av1RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = ws->rc_tmp.cur_qindex;
    }

    load_sfpu_code_and_quant(base_q);

    const uint32_t frame_start = wall_units();
    bool timed_out = false;
    uint32_t timeout_site = SITE_NONE;

    /* Phase A: 19-worker 2-slope wavefront diagonal d = sbx + 2*sby */
    uint32_t wf_idx = 0u;
    const uint32_t max_d = (sb_cols - 1u) + 2u * (sb_rows - 1u);
    for (uint32_t d = 0u; d <= max_d; ++d) {
        uint32_t y_lo = (d >= sb_cols) ? ((d - sb_cols + 2u) >> 1) : 0u;
        uint32_t y_hi = min_u32(d >> 1, sb_rows - 1u);
        for (uint32_t sby = y_lo; sby <= y_hi; ++sby) {
            uint32_t sbx = d - 2u * sby;
            uint32_t my_wf = wf_idx++;
            if ((my_wf % num_workers) != rank) continue;

            if (!timed_out && sby > 0u) {
                uint32_t abv_idx = (sby - 1u) * sb_cols + sbx;
                if (!wait_sb_ready(rec_acc, abv_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_WORKER_ABOVE;
                }
                if (!timed_out && is_inter && sbx + 1u < sb_cols) {
                    uint32_t ar_idx = (sby - 1u) * sb_cols + (sbx + 1u);
                    if (!wait_sb_ready(rec_acc, ar_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                        timed_out = true; timeout_site = SITE_WORKER_ABOVE_RIGHT;
                    }
                }
            }
            if (!timed_out && sbx > 0u) {
                uint32_t lft_idx = sby * sb_cols + (sbx - 1u);
                if (!wait_sb_ready(rec_acc, lft_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_WORKER_LEFT;
                }
            }

            if (!timed_out) {
                if (sby > 0u) {
                    uint32_t abv_off = ((sby - 1u) * sb_cols + sbx) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, abv_off + 64u, ws->above_raw, 320u);
                    if (is_inter && sbx + 1u < sb_cols) {
                        uint32_t ar_off = ((sby - 1u) * sb_cols + (sbx + 1u)) * SB_SLOT_BYTES;
                        read_dram_bytes(rec_acc, ar_off + 320u, ws->above_right_line, 64u);
                    }
                    if (is_inter && sbx > 0u) {
                        uint32_t al_off = ((sby - 1u) * sb_cols + (sbx - 1u)) * SB_SLOT_BYTES;
                        read_dram_bytes(rec_acc, al_off + 320u, ws->above_left_line, 64u);
                    }
                }
                if (sbx > 0u) {
                    uint32_t lft_off = (sby * sb_cols + (sbx - 1u)) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, lft_off + 192u, ws->left_b16_raw, 192u);
                    read_dram_bytes(rec_acc, lft_off + static_cast<uint32_t>(offsetof(Av1SbRecord, right_y)),
                                    ws->left_borders, 128u);
                }
                if (sby > 0u || sbx > 0u) {
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }

                if (sby > 0u) {
                    for (uint32_t i = 0u; i < 64u; ++i) ws->above_y[i] = ws->above_raw[i];
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        ws->above_u[i] = ws->above_raw[64u + i];
                        ws->above_v[i] = ws->above_raw[96u + i];
                    }
                    const auto *ab_b16 = reinterpret_cast<const Av1B16Info *>(ws->above_raw + 128u);
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        ws->nb.above[0][c] = ab_b16[2u * 4u + c];
                        ws->nb.above[1][c] = ab_b16[3u * 4u + c];
                    }
                    if (is_inter && sbx + 1u < sb_cols)
                        ws->nb.above_right = *reinterpret_cast<const Av1B16Info *>(ws->above_right_line + 16u);
                    else
                        zero_b16_info(&ws->nb.above_right);
                    if (is_inter && sbx > 0u)
                        ws->nb.above_left = *reinterpret_cast<const Av1B16Info *>(ws->above_left_line + 52u);
                    else
                        zero_b16_info(&ws->nb.above_left);
                } else {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        zero_b16_info(&ws->nb.above[0][c]);
                        zero_b16_info(&ws->nb.above[1][c]);
                    }
                    zero_b16_info(&ws->nb.above_right);
                    zero_b16_info(&ws->nb.above_left);
                }
                if (sbx > 0u) {
                    for (uint32_t i = 0u; i < 64u; ++i) ws->left_y[i] = ws->left_borders[i];
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        ws->left_u[i] = ws->left_borders[64u + i];
                        ws->left_v[i] = ws->left_borders[96u + i];
                    }
                    const auto *lt_b16 = reinterpret_cast<const Av1B16Info *>(ws->left_b16_raw);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        ws->nb.left[r][0] = lt_b16[r * 4u + 2u];
                        ws->nb.left[r][1] = lt_b16[r * 4u + 3u];
                    }
                } else {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        zero_b16_info(&ws->nb.left[r][0]);
                        zero_b16_info(&ws->nb.left[r][1]);
                    }
                }
            }

            cb_reserve_back(8, 1);
            auto *rec = reinterpret_cast<Av1SbRecord *>(get_write_ptr(8));
            if (timed_out) {
                rec->ready = STATUS_TIMEOUT;
                rec->reserved[0] = timeout_site;
                cb_push_back(8, 1);
                continue;
            }

            read_sb_source(src_acc, width, height, sbx, sby, ws);
            if (is_inter) {
                read_sb_ref_window(ref_acc, width, height, sbx, sby, ws);
            }
            rec->ready = 0u;
            rec->sby = sby;
            rec->sbx = sbx;
            rec->reserved[0] = 0u;

            encode_sb_sfpu(ws, rec, sby, sbx, width, height, base_q, is_inter, allow_hp, enable_subpel);

            for (uint32_t i = 0u; i < 64u; ++i) {
                rec->bottom_y[i] = rec->recon_y[63u * 64u + i];
                rec->right_y[i] = rec->recon_y[i * 64u + 63u];
            }
            for (uint32_t i = 0u; i < 32u; ++i) {
                rec->bottom_u[i] = rec->recon_u[31u * 32u + i];
                rec->bottom_v[i] = rec->recon_v[31u * 32u + i];
                rec->right_u[i] = rec->recon_u[i * 32u + 31u];
                rec->right_v[i] = rec->recon_v[i * 32u + 31u];
            }
            cb_push_back(8, 1);
        }
    }

    send_cmd(0xffffffffu);

    /* Phase B: 19-Core Parallel AV1 §7.14 Deblocking Filter + 19-Core SSE + Parallel Copy */
    auto *ls = reinterpret_cast<LoopScratch *>(ws);
    if (!timed_out) {
        if (!wait_sb_ready(rec_acc, total_sbs - 1u, tag, ls->ready_line, frame_start, wait_unit)) {
            timed_out = true;
            timeout_site = SITE_LF_ALL_SBS;
        }
    }

    unsigned cands[3] = { 0u, 0u, 0u };
    unsigned ncands = enable_lf ? av1enc_lf_candidates(base_q, cands) : 1u;

    uint32_t best_ci = 0u;
    if (ncands == 1u) {
        if (rank == 0u) {
            for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
            ls->hs_line[0] = timed_out ? STATUS_TIMEOUT : tag;
            ls->hs_line[1] = 0u;
            ls->hs_line[2] = 0u;
            ls->hs_line[3] = timed_out ? timeout_site : SITE_NONE;
            write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
    } else {
        if (!timed_out) {
            if (!deblock_av1_parallel(rec_acc, unfilt_acc, cand1_acc, width, height,
                                      cands[1], tag, 1u, rank, num_workers, frame_start, wait_unit, ls)) {
                timed_out = true; timeout_site = SITE_LF_BARRIER;
            }
        }
        if (!timed_out && ncands == 3u) {
            if (!deblock_av1_parallel(rec_acc, unfilt_acc, cand2_acc, width, height,
                                      cands[2], tag, 3u, rank, num_workers, frame_start, wait_unit, ls)) {
                timed_out = true; timeout_site = SITE_LF_BARRIER;
            }
        }
        if (!timed_out) {
            uint64_t sse0 = compute_slice_sse_dram(src_acc, unfilt_acc, width, height, rank, num_workers, ls);
            uint64_t sse1 = compute_slice_sse_dram(src_acc, cand1_acc, width, height, rank, num_workers, ls);
            uint64_t sse2 = (ncands == 3u)
                          ? compute_slice_sse_dram(src_acc, cand2_acc, width, height, rank, num_workers, ls)
                          : 0ULL;
            for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
            ls->hs_line[0] = tag;
            ls->hs_line[1] = static_cast<uint32_t>(sse0 & 0xffffffffULL);
            ls->hs_line[2] = static_cast<uint32_t>(sse0 >> 32);
            ls->hs_line[3] = static_cast<uint32_t>(sse1 & 0xffffffffULL);
            ls->hs_line[4] = static_cast<uint32_t>(sse1 >> 32);
            ls->hs_line[5] = static_cast<uint32_t>(sse2 & 0xffffffffULL);
            ls->hs_line[6] = static_cast<uint32_t>(sse2 >> 32);
            write_dram_bytes(rec_acc, total_sbs * SB_SLOT_BYTES + rank * DMA_ALIGN, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
        if (rank == 0u) {
            uint64_t tot[3] = { 0ULL, 0ULL, 0ULL };
            if (!timed_out) {
                for (uint32_t r = 0u; r < num_workers; ++r) {
                    if (!wait_dram_tag(rec_acc, total_sbs * SB_SLOT_BYTES + r * DMA_ALIGN, tag,
                                       ls->ready_line, frame_start, wait_unit)) {
                        timed_out = true; timeout_site = SITE_LF_SSE;
                        break;
                    }
                    tot[0] += static_cast<uint64_t>(ls->ready_line[1])
                            | (static_cast<uint64_t>(ls->ready_line[2]) << 32);
                    tot[1] += static_cast<uint64_t>(ls->ready_line[3])
                            | (static_cast<uint64_t>(ls->ready_line[4]) << 32);
                    tot[2] += static_cast<uint64_t>(ls->ready_line[5])
                            | (static_cast<uint64_t>(ls->ready_line[6]) << 32);
                }
            }
            uint64_t best_sse = ~0ULL;
            uint32_t best_lf = 0u;
            for (uint32_t ci = 0u; ci < ncands; ++ci) {
                if (tot[ci] < best_sse) {
                    best_sse = tot[ci];
                    best_ci = ci;
                    best_lf = cands[ci];
                }
            }
            for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
            ls->hs_line[0] = timed_out ? STATUS_TIMEOUT : tag;
            ls->hs_line[1] = best_ci;
            ls->hs_line[2] = best_lf;
            ls->hs_line[3] = timed_out ? timeout_site : SITE_NONE;
            write_dram_bytes(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        } else if (!timed_out) {
            if (!wait_sb_ready(rec_acc, total_sbs + 3u, tag, ls->ready_line, frame_start, wait_unit)) {
                timed_out = true;
            } else {
                best_ci = ls->ready_line[1];
            }
        }
    }

    if (!timed_out) {
        const uint32_t y_stride = align_up(width, DMA_ALIGN);
        const uint32_t cw = width >> 1, ch = height >> 1;
        const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
        const uint32_t pic_bytes = y_stride * height + 2u * uv_stride * ch;
        const uint32_t pic_pages = (pic_bytes + PAGE_BYTES - 1u) / PAGE_BYTES;
        if (best_ci == 0u) {
            copy_picture_slice_dram(unfilt_acc, recon_acc, pic_pages, rank, num_workers, ls);
        } else if (best_ci == 1u) {
            copy_picture_slice_dram(cand1_acc, recon_acc, pic_pages, rank, num_workers, ls);
        } else {
            copy_picture_slice_dram(cand2_acc, recon_acc, pic_pages, rank, num_workers, ls);
        }
    }
}

static void run_ec_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);

    cb_reserve_back(9, 1);
    auto *ready_line = reinterpret_cast<uint32_t *>(get_write_ptr(9));

    const uint32_t frame_start = wall_units();
    bool timed_out = false;

    for (uint32_t idx = 0u; idx < total_sbs; ++idx) {
        if (!timed_out && !wait_sb_ready(rec_acc, idx, tag, ready_line, frame_start, wait_unit)) {
            timed_out = true;
        }
        cb_reserve_back(8, 1);
        uint32_t dst = get_write_ptr(8);
        auto *rec = reinterpret_cast<Av1SbRecord *>(dst);
        if (timed_out) {
            rec->ready = STATUS_TIMEOUT;
            rec->reserved[0] = SITE_EC_SB;
            cb_push_back(8, 1);
            continue;
        }
        uint32_t base_page = idx * SB_SLOT_PAGES;
        for (uint32_t p = 0u; p < SB_DATA_PAGES; ++p) {
            noc_async_read_page(base_page + p, rec_acc, dst + p * PAGE_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(8, 1);
    }
}

}  // namespace

void kernel_main() {
    if (get_arg_val<uint32_t>(ARG_RANK) < get_arg_val<uint32_t>(ARG_NUM_WORKERS)) {
        run_worker_reader();
    } else {
        run_ec_reader();
    }
}
