#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("O2")

#if defined(VP9ENC_ROLE_WORKER)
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
// VP9ENC_INCLUDE_V5_LOOP
// VP9ENC_INCLUDE_V5_TILE
// VP9ENC_INCLUDE_COMMON

namespace {
using namespace vp9enc;

#if defined(VP9ENC_ROLE_WORKER)

struct alignas(64) WorkerScratch {
    uint32_t ready_line[16];
    Vp9V5RateControl rc_tmp;
    Vp9V5AboveData above;
    Vp9V5SbMiMeta above_left_mi;
    Vp9V5LeftData left;
    Vp9V5SbMiMeta prev_mi;
    uint8_t dma_strip[32][192]; /* 6 KiB for batched wide 64B-aligned source/ref DMA */
    Vp9V5SbSource src;
    Vp9V5RefWindow ref_win;
    uint8_t inter_py[256];
    uint8_t inter_pu[64];
    uint8_t inter_pv[64];
    uint8_t win_py[256];
    uint8_t win_pu[64];
    uint8_t win_pv[64];
    uint8_t win_ry[256];
    uint8_t win_ru[64];
    uint8_t win_rv[64];
    int16_t win_ly[256];
    int16_t win_lu[64];
    int16_t win_lv[64];
    uint8_t trial_ry[256];
    uint8_t trial_ru[64];
    uint8_t trial_rv[64];
    int16_t trial_ly[256];
    int16_t trial_lu[64];
    int16_t trial_lv[64];
};

/* Reuses CB 9 memory after Phase A SB encoding finishes (zero extra L1 bytes). */
struct alignas(64) LoopScratch {
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hs_line[16];
    alignas(64) uint8_t mi_ref[64];
    alignas(64) uint8_t mi_skip[64];
    alignas(64) uint8_t skip_inter[64];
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

static_assert(sizeof(Vp9V5SbMiMeta) == 384u, "Vp9V5SbMiMeta must be 384 B");
static_assert(sizeof(Vp9V5AboveData) == 512u, "Vp9V5AboveData must be 512 B");
static_assert(sizeof(Vp9V5LeftData) == 512u, "Vp9V5LeftData must be 512 B");
static_assert(sizeof(Vp9V5RateControl) == 64u, "Vp9V5RateControl must be 64 B");
static_assert(sizeof(Vp9V5SbRecord) <= PREV_MI_CB_OFFSET, "Vp9V5SbRecord overlaps PREV_MI_CB_OFFSET");
static_assert(sizeof(WorkerScratch) <= 49152u, "WorkerScratch exceeds CB 9 (48 KiB)");
static_assert(sizeof(LoopScratch) <= 49152u, "LoopScratch exceeds CB 9 (48 KiB)");
static_assert((offsetof(WorkerScratch, above) & 63u) == 0u, "ws.above must be 64B aligned");
static_assert((offsetof(WorkerScratch, above_left_mi) & 63u) == 0u, "ws.above_left_mi must be 64B aligned");
static_assert((offsetof(WorkerScratch, left) & 63u) == 0u, "ws.left must be 64B aligned");
static_assert((offsetof(WorkerScratch, prev_mi) & 63u) == 0u, "ws.prev_mi must be 64B aligned");
static_assert((offsetof(WorkerScratch, dma_strip) & 63u) == 0u, "ws.dma_strip must be 64B aligned");
static_assert((offsetof(WorkerScratch, src) & 63u) == 0u, "ws.src must be 64B aligned");
static_assert((offsetof(LoopScratch, mi_ref) & 63u) == 0u, "mi_ref must be 64B aligned");
static_assert((offsetof(LoopScratch, prev_y) & 63u) == 0u, "prev_y must be 64B aligned");
static_assert((offsetof(LoopScratch, dma_y) & 63u) == 0u, "dma_y must be 64B aligned");
static_assert((offsetof(LoopScratch, buf_a) & 63u) == 0u, "buf_a must be 64B aligned");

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

static inline void load_sfpu_code_and_quant(uint32_t base_q_idx) {
    constexpr uint32_t code_pages = get_compile_time_arg_val(0);
    const auto code_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(5)>(),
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
    uint32_t dc_bias = dc_q >> 1;
    uint32_t ac_bias = ac_q >> 1;
    uint32_t dc_recip = vp9enc_quant_recip(dc_q);
    uint32_t ac_recip = vp9enc_quant_recip(ac_q);

    auto *qtile = produce_tile(1);
    const uint32_t qvals[6] = { dc_q, ac_q, dc_bias, ac_bias, dc_recip, ac_recip };
    for (uint32_t v = 0u; v < 6u; ++v) {
        int32_t qv = static_cast<int32_t>(qvals[v]);
        int32_t *qp = qtile + 64u * (v >> 1) + (v & 1u);
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            qp[2u * lane] = qv;
        }
    }
    fence_memory();
    cb_push_back(1, 1);
}

template <class Access>
static void read_sb_source(const Access &src_acc, uint32_t width, uint32_t height,
                           uint32_t sbx, uint32_t sby, WorkerScratch *ws) {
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
            read_dram_bytes(src_acc, p_off + py * uv_stride + rx, ws->dma_strip[y], DMA_ALIGN);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (c_interior) {
            for (uint32_t y = 0u; y < 32u; ++y) {
                const auto *sr = reinterpret_cast<const uint32_t *>(ws->dma_strip[y] + c_delta);
                auto *dr = reinterpret_cast<uint32_t *>(&dst_plane[y * 32u]);
                for (uint32_t w = 0u; w < 8u; ++w) dr[w] = sr[w];
            }
        } else {
            for (uint32_t y = 0u; y < 32u; ++y) {
                const uint8_t *sr = ws->dma_strip[y];
                uint8_t *dr = &dst_plane[y * 32u];
                for (uint32_t x = 0u; x < 32u; ++x) {
                    uint32_t px = min_u32(cx_off + x, cw - 1u);
                    dr[x] = sr[px - rx];
                }
            }
        }
    }
}

/* Fast clamped 104x104 luma [-19..+84] + 56x56 U/V [-11..+44] reference window (64B wide DMA). */
template <class Access>
static void read_sb_ref_window(const Access &ref_acc, uint32_t width, uint32_t height,
                               uint32_t sbx, uint32_t sby, WorkerScratch *ws) {
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1;
    const uint32_t ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    int lx_lo = static_cast<int>(sbx * 64u) - 19;
    int ly_lo = static_cast<int>(sby * 64u) - 19;
    int min_x = vp9_v5_clamp_i(lx_lo, 0, static_cast<int>(width) - 1);
    int max_x = vp9_v5_clamp_i(lx_lo + 103, 0, static_cast<int>(width) - 1);
    uint32_t rx0 = (static_cast<uint32_t>(min_x) / DMA_ALIGN) * DMA_ALIGN;
    uint32_t rx1 = align_up(static_cast<uint32_t>(max_x) + 1u, DMA_ALIGN);
    if (rx1 > y_stride) rx1 = y_stride;
    uint32_t rlen = rx1 - rx0;
    const bool y_interior = (lx_lo >= 0 && lx_lo + 104 <= static_cast<int>(width));

    for (uint32_t base_r = 0u; base_r < 104u; base_r += 32u) {
        uint32_t batch = min_u32(32u, 104u - base_r);
        for (uint32_t i = 0u; i < batch; ++i) {
            uint32_t py = static_cast<uint32_t>(
                vp9_v5_clamp_i(ly_lo + static_cast<int>(base_r + i), 0, static_cast<int>(height) - 1));
            read_dram_bytes(ref_acc, py * y_stride + rx0, ws->dma_strip[i], rlen);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (y_interior) {
            uint32_t off = static_cast<uint32_t>(lx_lo) - rx0;
            for (uint32_t i = 0u; i < batch; ++i) {
                const uint8_t *sr = ws->dma_strip[i] + off;
                uint8_t *dr = &ws->ref_win.y[(base_r + i) * 104u];
                for (uint32_t c = 0u; c < 104u; c += 8u) {
                    dr[c + 0u] = sr[c + 0u]; dr[c + 1u] = sr[c + 1u];
                    dr[c + 2u] = sr[c + 2u]; dr[c + 3u] = sr[c + 3u];
                    dr[c + 4u] = sr[c + 4u]; dr[c + 5u] = sr[c + 5u];
                    dr[c + 6u] = sr[c + 6u]; dr[c + 7u] = sr[c + 7u];
                }
            }
        } else {
            uint32_t pad_l = (lx_lo < 0) ? static_cast<uint32_t>(-lx_lo) : 0u;
            uint32_t vis_end = (lx_lo + 104 <= static_cast<int>(width))
                             ? 104u
                             : static_cast<uint32_t>(static_cast<int>(width) - lx_lo);
            uint32_t x_start = static_cast<uint32_t>(min_x) - rx0;
            for (uint32_t i = 0u; i < batch; ++i) {
                const uint8_t *sr = ws->dma_strip[i];
                uint8_t *dr = &ws->ref_win.y[(base_r + i) * 104u];
                uint8_t first = sr[x_start];
                for (uint32_t c = 0u; c < pad_l; ++c) dr[c] = first;
                const uint8_t *sp = sr + x_start;
                for (uint32_t c = pad_l; c < vis_end; ++c) dr[c] = *sp++;
                uint8_t last = dr[vis_end - 1u];
                for (uint32_t c = vis_end; c < 104u; ++c) dr[c] = last;
            }
        }
    }

    int cx_lo = static_cast<int>(sbx * 32u) - 11;
    int cy_lo = static_cast<int>(sby * 32u) - 11;
    int min_cx = vp9_v5_clamp_i(cx_lo, 0, static_cast<int>(cw) - 1);
    int max_cx = vp9_v5_clamp_i(cx_lo + 55, 0, static_cast<int>(cw) - 1);
    uint32_t cx0 = (static_cast<uint32_t>(min_cx) / DMA_ALIGN) * DMA_ALIGN;
    uint32_t cx1 = align_up(static_cast<uint32_t>(max_cx) + 1u, DMA_ALIGN);
    if (cx1 > uv_stride) cx1 = uv_stride;
    uint32_t clen = cx1 - cx0;
    const bool c_interior = (cx_lo >= 0 && cx_lo + 56 <= static_cast<int>(cw));
    uint32_t cpad_l = (cx_lo < 0) ? static_cast<uint32_t>(-cx_lo) : 0u;
    uint32_t cvis_end = (cx_lo + 56 <= static_cast<int>(cw))
                      ? 56u
                      : static_cast<uint32_t>(static_cast<int>(cw) - cx_lo);
    uint32_t cx_start = static_cast<uint32_t>(min_cx) - cx0;

    for (uint32_t plane = 0u; plane < 2u; ++plane) {
        const uint32_t p_off = plane ? v_off : u_off;
        uint8_t *dst_plane = plane ? ws->ref_win.v : ws->ref_win.u;
        for (uint32_t base_r = 0u; base_r < 56u; base_r += 28u) {
            for (uint32_t i = 0u; i < 28u; ++i) {
                uint32_t py = static_cast<uint32_t>(
                    vp9_v5_clamp_i(cy_lo + static_cast<int>(base_r + i), 0, static_cast<int>(ch) - 1));
                read_dram_bytes(ref_acc, p_off + py * uv_stride + cx0, ws->dma_strip[i], clen);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            if (c_interior) {
                uint32_t off = static_cast<uint32_t>(cx_lo) - cx0;
                for (uint32_t i = 0u; i < 28u; ++i) {
                    const uint8_t *sr = ws->dma_strip[i] + off;
                    uint8_t *dr = &dst_plane[(base_r + i) * 56u];
                    for (uint32_t c = 0u; c < 56u; c += 8u) {
                        dr[c + 0u] = sr[c + 0u]; dr[c + 1u] = sr[c + 1u];
                        dr[c + 2u] = sr[c + 2u]; dr[c + 3u] = sr[c + 3u];
                        dr[c + 4u] = sr[c + 4u]; dr[c + 5u] = sr[c + 5u];
                        dr[c + 6u] = sr[c + 6u]; dr[c + 7u] = sr[c + 7u];
                    }
                }
            } else {
                for (uint32_t i = 0u; i < 28u; ++i) {
                    const uint8_t *sr = ws->dma_strip[i];
                    uint8_t *dr = &dst_plane[(base_r + i) * 56u];
                    uint8_t first = sr[cx_start];
                    for (uint32_t c = 0u; c < cpad_l; ++c) dr[c] = first;
                    const uint8_t *sp = sr + cx_start;
                    for (uint32_t c = cpad_l; c < cvis_end; ++c) dr[c] = *sp++;
                    uint8_t last = dr[cvis_end - 1u];
                    for (uint32_t c = cvis_end; c < 56u; ++c) dr[c] = last;
                }
            }
        }
    }
}

/* Direct strided 4x4 lane packing (zero intermediate stack buffer). */
static inline void pack_lane_4x4_strided(
    int32_t *tile, uint32_t lane,
    const uint8_t *sp, uint32_t s_stride,
    const uint8_t *pp, uint32_t p_stride) {
    int32_t *sd = tile + 2u * lane;
    int32_t *pd = sd + 512u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        sd[0] = sp[0]; sd[1] = sp[1];
        pd[0] = pp[0]; pd[1] = pp[1];
        sd[64] = sp[2]; sd[65] = sp[3];
        pd[64] = pp[2]; pd[65] = pp[3];
        sd += 128u; pd += 128u;
        sp += s_stride; pp += p_stride;
    }
}

static inline void unpack_lane_4x4_direct(
    const int32_t *tile, uint32_t lane,
    uint8_t *rp, uint32_t r_stride, int16_t *lvls) {
    const int32_t *rs = tile + 2u * lane;
    const int32_t *ls = rs + 512u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        rp[0] = static_cast<uint8_t>(rs[0]); rp[1] = static_cast<uint8_t>(rs[1]);
        rp[2] = static_cast<uint8_t>(rs[64]); rp[3] = static_cast<uint8_t>(rs[65]);
        lvls[0] = static_cast<int16_t>(ls[0]); lvls[1] = static_cast<int16_t>(ls[1]);
        lvls[2] = static_cast<int16_t>(ls[64]); lvls[3] = static_cast<int16_t>(ls[65]);
        rs += 128u; ls += 128u;
        rp += r_stride; lvls += 4u;
    }
}

static inline uint32_t unpack_lane_4x4_sse(
    const int32_t *tile, uint32_t lane,
    const uint8_t *sp, uint32_t s_stride,
    uint8_t *rp, uint32_t r_stride, int16_t *lvls) {
    const int32_t *rs = tile + 2u * lane;
    const int32_t *ls = rs + 512u;
    uint32_t sse = 0u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        int32_t r0 = rs[0], r1 = rs[1], r2 = rs[64], r3 = rs[65];
        rp[0] = static_cast<uint8_t>(r0); rp[1] = static_cast<uint8_t>(r1);
        rp[2] = static_cast<uint8_t>(r2); rp[3] = static_cast<uint8_t>(r3);
        int32_t d0 = static_cast<int32_t>(sp[0]) - r0;
        int32_t d1 = static_cast<int32_t>(sp[1]) - r1;
        int32_t d2 = static_cast<int32_t>(sp[2]) - r2;
        int32_t d3 = static_cast<int32_t>(sp[3]) - r3;
        sse += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        lvls[0] = static_cast<int16_t>(ls[0]); lvls[1] = static_cast<int16_t>(ls[1]);
        lvls[2] = static_cast<int16_t>(ls[64]); lvls[3] = static_cast<int16_t>(ls[65]);
        rs += 128u; ls += 128u;
        sp += s_stride; rp += r_stride; lvls += 4u;
    }
    return sse;
}

struct BlockDesc {
    uint8_t bx_mi, by_mi, bw_mi, bh_mi;
};

/* Fast KEY-frame 1-mode SAD-selected intra batch (1..4 blocks in diagonal D, direct write to rec). */
static void encode_key_batch_sfpu(
    WorkerScratch *ws,
    const Vp9V5AboveData *above, const Vp9V5LeftData *left,
    uint32_t sb_x, uint32_t sb_y,
    const BlockDesc *blks, uint32_t nblks,
    uint32_t width, uint32_t height,
    Vp9V5SbRecord *rec) {
    const uint32_t mi_cols = (width + 7u) >> 3;
    const uint32_t mi_rows = (height + 7u) >> 3;
    uint32_t ym[4], uvm[4];
    int any_nz[4] = { 0, 0, 0, 0 };

    for (uint32_t bi = 0u; bi < nblks; ++bi) {
        uint32_t lx0 = blks[bi].bx_mi * 8u, ly0 = blks[bi].by_mi * 8u;
        uint32_t lw = blks[bi].bw_mi * 8u, lh = blks[bi].bh_mi * 8u;
        uint32_t cx0 = blks[bi].bx_mi * 4u, cy0 = blks[bi].by_mi * 4u;
        uint32_t cbw = blks[bi].bw_mi * 4u, cbh = blks[bi].bh_mi * 4u;
        uint32_t bs = ~0u, bm = 0u;
        for (uint32_t m = 0u; m < 3u; ++m) {
            uint32_t s = vp9_v5_sad_intra_y_mode(
                ws->src.y, rec->recon_y, above ? above->bottom_y : nullptr, left ? left->right_y : nullptr,
                sb_x, sb_y, lx0, ly0, lw, lh, m);
            if (s < bs) { bs = s; bm = m; }
        }
        ym[bi] = bm;
        bs = ~0u; bm = 0u;
        for (uint32_t m = 0u; m < 3u; ++m) {
            uint32_t s = vp9_v5_sad_intra_uv_mode(
                ws->src.u, ws->src.v, rec->recon_u, rec->recon_v,
                above ? above->bottom_u : nullptr, above ? above->bottom_v : nullptr,
                left ? left->right_u : nullptr, left ? left->right_v : nullptr,
                sb_x, sb_y, cx0, cy0, cbw, cbh, m);
            if (s < bs) { bs = s; bm = m; }
        }
        uvm[bi] = bm;
    }

    /* Luma: batch blocks that share the same chosen mode (1x instead of 3x; direct into rec). */
    for (uint32_t mode = 0u; mode < 3u; ++mode) {
        bool any_m = false;
        for (uint32_t bi = 0u; bi < nblks; ++bi) if (ym[bi] == mode) any_m = true;
        if (!any_m) continue;
        const uint32_t tx_type = vp9enc_mode_tx_type[mode];
        const uint32_t num_waves = (mode == VP9_DC_PRED) ? 7u : 4u;
        for (uint32_t w = 0u; w < num_waves; ++w) {
            uint32_t lane = 0u;
            uint8_t lane_bi[16], lane_bx[16], lane_by[16];
            int32_t *in_tile = nullptr;
            for (uint32_t bi = 0u; bi < nblks; ++bi) {
                if (ym[bi] != mode) continue;
                uint32_t lx0 = blks[bi].bx_mi * 8u, ly0 = blks[bi].by_mi * 8u;
                uint32_t n4w = blks[bi].bw_mi * 2u, n4h = blks[bi].bh_mi * 2u;
                for (uint32_t dy4 = 0u; dy4 < n4h; ++dy4) {
                    for (uint32_t dx4 = 0u; dx4 < n4w; ++dx4) {
                        bool in_wave = (mode == VP9_DC_PRED) ? (dx4 + dy4 == w)
                                     : (mode == VP9_V_PRED)  ? (dy4 == w)
                                                             : (dx4 == w);
                        if (!in_wave) continue;
                        uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                        uint32_t sx = sb_x * 64u + lx0 + dx, sy = sb_y * 64u + ly0 + dy;
                        uint32_t dst_blk = ((ly0 + dy) >> 2) * 16u + ((lx0 + dx) >> 2);
                        if ((sx >> 2) >= mi_cols * 2u || (sy >> 2) >= mi_rows * 2u) {
                            for (uint32_t k = 0u; k < 16u; ++k) rec->levels_y[dst_blk * 16u + k] = 0;
                            continue;
                        }
                        if (!in_tile) in_tile = produce_tile(0);
                        uint8_t top_e[4], left_e[4], pred4[16];
                        int ha = (sy > 0u), hl = (dx > 0u || lx0 > 0u || left != nullptr);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            top_e[k] = ha ? ((ly0 + dy > 0u) ? rec->recon_y[(ly0 + dy - 1u) * 64u + lx0 + dx + k]
                                                             : above->bottom_y[lx0 + dx + k]) : 127u;
                            left_e[k] = hl ? ((lx0 + dx > 0u) ? rec->recon_y[(ly0 + dy + k) * 64u + lx0 + dx - 1u]
                                                              : left->right_y[ly0 + dy + k]) : 129u;
                        }
                        vp9enc_predict_4x4(mode, ha, hl, top_e, left_e, pred4);
                        pack_lane_4x4_strided(in_tile, lane, &ws->src.y[(ly0 + dy) * 64u + lx0 + dx], 64u, pred4, 4u);
                        lane_bi[lane] = static_cast<uint8_t>(bi);
                        lane_bx[lane] = static_cast<uint8_t>(dx4);
                        lane_by[lane] = static_cast<uint8_t>(dy4);
                        ++lane;
                    }
                }
            }
            if (lane > 0u) {
                fence_memory();
                cb_push_back(0, 1);
                send_cmd(tx_type);
                const auto *out_tile = consume_tile(16);
                for (uint32_t l = 0u; l < lane; ++l) {
                    uint32_t bi = lane_bi[l], dx = lane_bx[l] * 4u, dy = lane_by[l] * 4u;
                    uint32_t lx0 = blks[bi].bx_mi * 8u, ly0 = blks[bi].by_mi * 8u;
                    uint32_t dst_blk = ((ly0 + dy) >> 2) * 16u + ((lx0 + dx) >> 2);
                    int16_t *lvls = &rec->levels_y[dst_blk * 16u];
                    unpack_lane_4x4_direct(out_tile, l, &rec->recon_y[(ly0 + dy) * 64u + lx0 + dx], 64u, lvls);
                    for (uint32_t k = 0u; k < 16u; ++k) if (lvls[k]) any_nz[bi] = 1;
                }
                cb_pop_front(16, 1);
            }
        }
    }

    /* Chroma: all 3 modes share VP9_DCT_DCT -> batch all nblks x 2 planes in just 3 waves! */
    for (uint32_t d = 0u; d < 3u; ++d) {
        uint32_t lane = 0u;
        uint8_t lane_bi[32], lane_pl[32], lane_bx[32], lane_by[32];
        int32_t *in_tile = nullptr;
        for (uint32_t bi = 0u; bi < nblks; ++bi) {
            uint32_t cx0 = blks[bi].bx_mi * 4u, cy0 = blks[bi].by_mi * 4u;
            uint32_t cn4w = blks[bi].bw_mi, cn4h = blks[bi].bh_mi;
            uint32_t mode = uvm[bi];
            for (uint32_t pl = 0u; pl < 2u; ++pl) {
                const uint8_t *src_p = pl ? ws->src.v : ws->src.u;
                const uint8_t *abv_p = above ? (pl ? above->bottom_v : above->bottom_u) : nullptr;
                const uint8_t *lft_p = left ? (pl ? left->right_v : left->right_u) : nullptr;
                uint8_t *rec_p = pl ? rec->recon_v : rec->recon_u;
                int16_t *lvl_p = pl ? rec->levels_v : rec->levels_u;
                for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
                    if (d < dy4) continue;
                    uint32_t dx4 = d - dy4;
                    if (dx4 >= cn4w) continue;
                    uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                    uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                    uint32_t dst_blk = ((cy0 + dy) >> 2) * 8u + ((cx0 + dx) >> 2);
                    if ((sx >> 2) >= mi_cols || (sy >> 2) >= mi_rows) {
                        for (uint32_t k = 0u; k < 16u; ++k) lvl_p[dst_blk * 16u + k] = 0;
                        continue;
                    }
                    if (!in_tile) in_tile = produce_tile(0);
                    uint8_t top_e[4], left_e[4], pred4[16];
                    int ha = (sy > 0u), hl = (dx > 0u || cx0 > 0u || left != nullptr);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        top_e[k] = ha ? ((cy0 + dy > 0u) ? rec_p[(cy0 + dy - 1u) * 32u + cx0 + dx + k]
                                                         : abv_p[cx0 + dx + k]) : 127u;
                        left_e[k] = hl ? ((cx0 + dx > 0u) ? rec_p[(cy0 + dy + k) * 32u + cx0 + dx - 1u]
                                                          : lft_p[cy0 + dy + k]) : 129u;
                    }
                    vp9enc_predict_4x4(mode, ha, hl, top_e, left_e, pred4);
                    pack_lane_4x4_strided(in_tile, lane, &src_p[(cy0 + dy) * 32u + cx0 + dx], 32u, pred4, 4u);
                    lane_bi[lane] = static_cast<uint8_t>(bi);
                    lane_pl[lane] = static_cast<uint8_t>(pl);
                    lane_bx[lane] = static_cast<uint8_t>(dx4);
                    lane_by[lane] = static_cast<uint8_t>(dy4);
                    ++lane;
                }
            }
        }
        if (lane > 0u) {
            fence_memory();
            cb_push_back(0, 1);
            send_cmd(VP9_DCT_DCT);
            const auto *out_tile = consume_tile(16);
            for (uint32_t l = 0u; l < lane; ++l) {
                uint32_t bi = lane_bi[l], pl = lane_pl[l];
                uint32_t dx = lane_bx[l] * 4u, dy = lane_by[l] * 4u;
                uint32_t cx0 = blks[bi].bx_mi * 4u, cy0 = blks[bi].by_mi * 4u;
                uint32_t dst_blk = ((cy0 + dy) >> 2) * 8u + ((cx0 + dx) >> 2);
                uint8_t *rec_p = pl ? rec->recon_v : rec->recon_u;
                int16_t *lvls = &(pl ? rec->levels_v : rec->levels_u)[dst_blk * 16u];
                unpack_lane_4x4_direct(out_tile, l, &rec_p[(cy0 + dy) * 32u + cx0 + dx], 32u, lvls);
                for (uint32_t k = 0u; k < 16u; ++k) if (lvls[k]) any_nz[bi] = 1;
            }
            cb_pop_front(16, 1);
        }
    }

    for (uint32_t bi = 0u; bi < nblks; ++bi) {
        uint8_t skip_flag = any_nz[bi] ? 0u : 1u;
        uint32_t gx_mi = sb_x * 8u + blks[bi].bx_mi, gy_mi = sb_y * 8u + blks[bi].by_mi;
        for (uint32_t dy = 0u; dy < blks[bi].bh_mi && gy_mi + dy < mi_rows; ++dy) {
            for (uint32_t dx = 0u; dx < blks[bi].bw_mi && gx_mi + dx < mi_cols; ++dx) {
                uint32_t idx = (blks[bi].by_mi + dy) * 8u + (blks[bi].bx_mi + dx);
                rec->mi.mode[idx] = static_cast<uint8_t>(ym[bi]);
                rec->mi.ref[idx] = VP9_V2_REF_INTRA;
                rec->mi.mv_row[idx] = 0;
                rec->mi.mv_col[idx] = 0;
                rec->uv_mode[idx] = static_cast<uint8_t>(uvm[bi]);
                rec->skip[idx] = skip_flag;
            }
        }
    }
}

/* Fast INTER-frame block encoder: Inter skip-first + 1x SFPU coded + SAD-gated 1-mode Intra fallback. */
static void encode_inter_block_fast_sfpu(
    WorkerScratch *ws,
    const Vp9V5AboveData *above, const Vp9V5LeftData *left,
    const Vp9V5SbMiMeta *above_left_mi, const Vp9V5SbMiMeta *prev_mi,
    uint32_t use_prev_mvs, int allow_hp, int enable_subpel,
    uint32_t sb_x, uint32_t sb_y, const BlockDesc &blk,
    uint32_t width, uint32_t height, uint32_t base_q_idx,
    Vp9V5SbRecord *rec) {
    const uint32_t mi_cols = (width + 7u) >> 3, mi_rows = (height + 7u) >> 3;
    const uint32_t uv_w = (width + 1u) >> 1, uv_h = (height + 1u) >> 1;
    const uint32_t lambda = vp9_v5_lambda_fast(base_q_idx);

    const uint32_t lx0 = blk.bx_mi * 8u, ly0 = blk.by_mi * 8u;
    const uint32_t lw = blk.bw_mi * 8u, lh = blk.bh_mi * 8u;
    const uint32_t cx0 = blk.bx_mi * 4u, cy0 = blk.by_mi * 4u;
    const uint32_t cbw = blk.bw_mi * 4u, cbh = blk.bh_mi * 4u;
    const uint32_t n4w = blk.bw_mi * 2u, n4h = blk.bh_mi * 2u;
    const uint32_t cn4w = blk.bw_mi, cn4h = blk.bh_mi;
    const bool y_inside = (sb_x * 64u + lx0 + lw <= width) && (sb_y * 64u + ly0 + lh <= height);
    const bool uv_inside = (sb_x * 32u + cx0 + cbw <= uv_w) && (sb_y * 32u + cy0 + cbh <= uv_h);

    Vp9V5Mv base_mv[2];
    vp9_v5_find_mv_candidates_sb(
        &rec->mi, above ? &above->mi : nullptr, left ? &left->mi : nullptr,
        above_left_mi, prev_mi, static_cast<int>(use_prev_mvs), allow_hp,
        mi_rows, mi_cols, sb_x, sb_y, blk.bx_mi, blk.by_mi, blk.bw_mi, blk.bh_mi, base_mv);

    int hp = allow_hp && vp9_v5_use_hp(base_mv[0]);
    Vp9V5Mv searched = { 0, 0 };

    struct InterCand { uint8_t mode; Vp9V5Mv mv; uint32_t syn; };
    InterCand cands[4] = {
        { VP9_V2_ZEROMV,    {0, 0},     2u },
        { VP9_V2_NEARESTMV, base_mv[0], 2u },
        { VP9_V2_NEARMV,    base_mv[1], 3u },
        { VP9_V2_NEWMV,     {0, 0},     4u },
    };

    uint32_t best_total = ~0u;
    bool win_inter = false;
    bool win_is_skip = true;
    uint8_t win_mode = 0u, win_uvm = 0u;
    Vp9V5Mv win_mv = { 0, 0 };
    uint32_t win_syn = 2u;
    uint32_t best_inter_ysad = ~0u;

    /* 1a. Early-skip-first MV selection: ZEROMV -> NEARESTMV -> NEARMV -> (optional ME) NEWMV */
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        if (ci == 1u && base_mv[0].row == 0 && base_mv[0].col == 0) continue;
        if (ci == 2u && ((base_mv[1].row == 0 && base_mv[1].col == 0) ||
                         (base_mv[1].row == base_mv[0].row && base_mv[1].col == base_mv[0].col))) continue;
        if (ci == 3u) {
            if (best_total <= lambda * 100u) break;
            searched = vp9_v5_search_mv_win(
                ws->src.y, ws->ref_win.y, lx0, ly0, lw, lh, base_mv[0], base_q_idx, allow_hp, enable_subpel);
            if (searched.row == base_mv[0].row && searched.col == base_mv[0].col) continue;
            if (searched.row == base_mv[1].row && searched.col == base_mv[1].col) continue;
            if (searched.row == 0 && searched.col == 0) continue;
            cands[3].mv = searched;
            cands[3].syn = 4u + vp9_v5_mv_diff_cost(searched, base_mv[0], hp);
        }

        const bool int_mv = ((cands[ci].mv.row & 7) == 0) && ((cands[ci].mv.col & 7) == 0);
        const uint8_t *py_base;
        uint32_t py_stride;
        if (int_mv) {
            int ir = cands[ci].mv.row >> 3, ic = cands[ci].mv.col >> 3;
            py_base = &ws->ref_win.y[static_cast<uint32_t>(static_cast<int>(ly0) + 19 + ir) * 104u
                                   + static_cast<uint32_t>(static_cast<int>(lx0) + 19 + ic)];
            py_stride = 104u;
        } else {
            vp9_v5_mc_luma_win(ws->ref_win.y, lx0, ly0, lw, lh, cands[ci].mv, ws->inter_py);
            py_base = ws->inter_py;
            py_stride = 16u;
        }
        uint32_t sse_y = 0u, ysad = 0u;
        if (y_inside) {
            for (uint32_t r = 0u; r < lh; ++r) {
                const uint8_t *sp = &ws->src.y[(ly0 + r) * 64u + lx0];
                const uint8_t *pp = py_base + r * py_stride;
                for (uint32_t c = 0u; c < lw; c += 4u) {
                    int32_t d0 = static_cast<int32_t>(sp[c + 0u]) - static_cast<int32_t>(pp[c + 0u]);
                    int32_t d1 = static_cast<int32_t>(sp[c + 1u]) - static_cast<int32_t>(pp[c + 1u]);
                    int32_t d2 = static_cast<int32_t>(sp[c + 2u]) - static_cast<int32_t>(pp[c + 2u]);
                    int32_t d3 = static_cast<int32_t>(sp[c + 3u]) - static_cast<int32_t>(pp[c + 3u]);
                    sse_y += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
                    ysad += static_cast<uint32_t>(vp9_v5_abs_i(d0) + vp9_v5_abs_i(d1)
                                                + vp9_v5_abs_i(d2) + vp9_v5_abs_i(d3));
                }
            }
        } else {
            for (uint32_t r = 0u; r < lh; ++r) {
                if (sb_y * 64u + ly0 + r >= height) continue;
                const uint8_t *pp = py_base + r * py_stride;
                for (uint32_t c = 0u; c < lw; ++c) {
                    if (sb_x * 64u + lx0 + c >= width) continue;
                    int32_t d = static_cast<int32_t>(ws->src.y[(ly0 + r) * 64u + lx0 + c])
                              - static_cast<int32_t>(pp[c]);
                    sse_y += static_cast<uint32_t>(d * d);
                    ysad += static_cast<uint32_t>(vp9_v5_abs_i(d));
                }
            }
        }
        uint32_t cost_y = sse_y + lambda * (cands[ci].syn + 1u);
        if (cost_y >= best_total) continue;

        vp9_v5_mc_chroma_win(ws->ref_win.u, cx0, cy0, cbw, cbh, cands[ci].mv, ws->inter_pu);
        vp9_v5_mc_chroma_win(ws->ref_win.v, cx0, cy0, cbw, cbh, cands[ci].mv, ws->inter_pv);
        uint32_t sse_uv = 0u;
        if (uv_inside) {
            for (uint32_t r = 0u; r < cbh; ++r) {
                const uint8_t *su = &ws->src.u[(cy0 + r) * 32u + cx0];
                const uint8_t *sv = &ws->src.v[(cy0 + r) * 32u + cx0];
                const uint8_t *pu = &ws->inter_pu[r * 8u];
                const uint8_t *pv = &ws->inter_pv[r * 8u];
                for (uint32_t c = 0u; c < cbw; c += 4u) {
                    int32_t du0 = static_cast<int32_t>(su[c + 0u]) - static_cast<int32_t>(pu[c + 0u]);
                    int32_t du1 = static_cast<int32_t>(su[c + 1u]) - static_cast<int32_t>(pu[c + 1u]);
                    int32_t du2 = static_cast<int32_t>(su[c + 2u]) - static_cast<int32_t>(pu[c + 2u]);
                    int32_t du3 = static_cast<int32_t>(su[c + 3u]) - static_cast<int32_t>(pu[c + 3u]);
                    int32_t dv0 = static_cast<int32_t>(sv[c + 0u]) - static_cast<int32_t>(pv[c + 0u]);
                    int32_t dv1 = static_cast<int32_t>(sv[c + 1u]) - static_cast<int32_t>(pv[c + 1u]);
                    int32_t dv2 = static_cast<int32_t>(sv[c + 2u]) - static_cast<int32_t>(pv[c + 2u]);
                    int32_t dv3 = static_cast<int32_t>(sv[c + 3u]) - static_cast<int32_t>(pv[c + 3u]);
                    sse_uv += static_cast<uint32_t>(du0 * du0 + du1 * du1 + du2 * du2 + du3 * du3
                                                  + dv0 * dv0 + dv1 * dv1 + dv2 * dv2 + dv3 * dv3);
                }
            }
        } else {
            for (uint32_t r = 0u; r < cbh; ++r) {
                if (sb_y * 32u + cy0 + r >= uv_h) continue;
                for (uint32_t c = 0u; c < cbw; ++c) {
                    if (sb_x * 32u + cx0 + c >= uv_w) continue;
                    int32_t du = static_cast<int32_t>(ws->src.u[(cy0 + r) * 32u + cx0 + c])
                               - static_cast<int32_t>(ws->inter_pu[r * 8u + c]);
                    int32_t dv = static_cast<int32_t>(ws->src.v[(cy0 + r) * 32u + cx0 + c])
                               - static_cast<int32_t>(ws->inter_pv[r * 8u + c]);
                    sse_uv += static_cast<uint32_t>(du * du + dv * dv);
                }
            }
        }
        uint32_t cost_s = cost_y + sse_uv;
        if (cost_s < best_total) {
            best_total = cost_s; win_inter = true; win_is_skip = true;
            win_mode = cands[ci].mode; win_mv = cands[ci].mv;
            win_syn = cands[ci].syn; best_inter_ysad = ysad;
            for (uint32_t r = 0u; r < lh; ++r) {
                const uint8_t *ps = py_base + r * py_stride;
                uint8_t *pd = &ws->win_py[r * 16u];
                for (uint32_t c = 0u; c < lw; ++c) pd[c] = ps[c];
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                ws->win_pu[i] = ws->inter_pu[i]; ws->win_pv[i] = ws->inter_pv[i];
            }
        }
    }

    /* 1b. Coded Inter ONCE on the winning MV (only when skip cost > lambda * 110) */
    if (best_total > lambda * 140u) {
        int32_t *in_tile = produce_tile(0);
        uint32_t lane = 0u;
        uint8_t lane_pl[24], lane_bx[24], lane_by[24];
        for (uint32_t dy4 = 0u; dy4 < n4h; ++dy4) {
            for (uint32_t dx4 = 0u; dx4 < n4w; ++dx4) {
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                pack_lane_4x4_strided(in_tile, lane, &ws->src.y[(ly0 + dy) * 64u + lx0 + dx], 64u,
                                      &ws->win_py[dy * 16u + dx], 16u);
                lane_pl[lane] = 0u;
                lane_bx[lane] = static_cast<uint8_t>(dx4);
                lane_by[lane] = static_cast<uint8_t>(dy4);
                ++lane;
            }
        }
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            const uint8_t *src_p = pl ? ws->src.v : ws->src.u;
            const uint8_t *pred_p = pl ? ws->win_pv : ws->win_pu;
            for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
                for (uint32_t dx4 = 0u; dx4 < cn4w; ++dx4) {
                    uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                    pack_lane_4x4_strided(in_tile, lane, &src_p[(cy0 + dy) * 32u + cx0 + dx], 32u,
                                          &pred_p[dy * 8u + dx], 8u);
                    lane_pl[lane] = static_cast<uint8_t>(pl + 1u);
                    lane_bx[lane] = static_cast<uint8_t>(dx4);
                    lane_by[lane] = static_cast<uint8_t>(dy4);
                    ++lane;
                }
            }
        }
        fence_memory();
        cb_push_back(0, 1);
        send_cmd(VP9_DCT_DCT);
        const auto *out_tile = consume_tile(16);

        uint32_t sse = 0u, bits = win_syn + 1u;
        for (uint32_t l = 0u; l < lane; ++l) {
            uint32_t pl = lane_pl[l], dx4 = lane_bx[l], dy4 = lane_by[l];
            uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
            if (pl == 0u) {
                int16_t *lvls = &ws->trial_ly[(dy4 * 4u + dx4) * 16u];
                const uint8_t *sp = &ws->src.y[(ly0 + dy) * 64u + lx0 + dx];
                uint8_t *rp = &ws->trial_ry[dy * 16u + dx];
                if (y_inside) {
                    sse += unpack_lane_4x4_sse(out_tile, l, sp, 64u, rp, 16u, lvls);
                } else {
                    unpack_lane_4x4_direct(out_tile, l, rp, 16u, lvls);
                    uint32_t sx = sb_x * 64u + lx0 + dx, sy = sb_y * 64u + ly0 + dy;
                    for (uint32_t r = 0u; r < 4u; ++r)
                        for (uint32_t c = 0u; c < 4u; ++c)
                            if (sx + c < width && sy + r < height) {
                                int32_t d = static_cast<int32_t>(sp[r * 64u + c]) - static_cast<int32_t>(rp[r * 16u + c]);
                                sse += static_cast<uint32_t>(d * d);
                            }
                }
                bits += vp9enc_est_bits_4x4(lvls);
            } else {
                int16_t *lvls = (pl == 1u ? ws->trial_lu : ws->trial_lv) + (dy4 * 2u + dx4) * 16u;
                const uint8_t *sp = &(pl == 1u ? ws->src.u : ws->src.v)[(cy0 + dy) * 32u + cx0 + dx];
                uint8_t *rp = &(pl == 1u ? ws->trial_ru : ws->trial_rv)[dy * 8u + dx];
                if (uv_inside) {
                    sse += unpack_lane_4x4_sse(out_tile, l, sp, 32u, rp, 8u, lvls);
                } else {
                    unpack_lane_4x4_direct(out_tile, l, rp, 8u, lvls);
                    uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                    for (uint32_t r = 0u; r < 4u; ++r)
                        for (uint32_t c = 0u; c < 4u; ++c)
                            if (sx + c < uv_w && sy + r < uv_h) {
                                int32_t d = static_cast<int32_t>(sp[r * 32u + c]) - static_cast<int32_t>(rp[r * 8u + c]);
                                sse += static_cast<uint32_t>(d * d);
                            }
                }
                bits += vp9enc_est_bits_4x4(lvls);
            }
        }
        cb_pop_front(16, 1);

        uint32_t cost_c = sse + lambda * bits;
        if (cost_c < best_total) {
            best_total = cost_c; win_is_skip = false;
            for (uint32_t i = 0u; i < 256u; ++i) { ws->win_ry[i] = ws->trial_ry[i]; ws->win_ly[i] = ws->trial_ly[i]; }
            for (uint32_t i = 0u; i < 64u; ++i) {
                ws->win_ru[i] = ws->trial_ru[i]; ws->win_rv[i] = ws->trial_rv[i];
                ws->win_lu[i] = ws->trial_lu[i]; ws->win_lv[i] = ws->trial_lv[i];
            }
        }
    }

    /* 2. SAD-gated 1-mode Intra fallback (skipped for >92% of CIF inter blocks) */
    if (best_total > lambda * 140u) {
        uint32_t bsad = ~0u, chosen_ym = 0u;
        for (uint32_t m = 0u; m < 3u; ++m) {
            uint32_t s = vp9_v5_sad_intra_y_mode(
                ws->src.y, rec->recon_y, above ? above->bottom_y : nullptr, left ? left->right_y : nullptr,
                sb_x, sb_y, lx0, ly0, lw, lh, m);
            if (s < bsad) { bsad = s; chosen_ym = m; }
        }
        if (bsad < best_inter_ysad) {
            uint32_t buvs = ~0u, chosen_uvm = 0u;
            for (uint32_t m = 0u; m < 3u; ++m) {
                uint32_t s = vp9_v5_sad_intra_uv_mode(
                    ws->src.u, ws->src.v, rec->recon_u, rec->recon_v,
                    above ? above->bottom_u : nullptr, above ? above->bottom_v : nullptr,
                    left ? left->right_u : nullptr, left ? left->right_v : nullptr,
                    sb_x, sb_y, cx0, cy0, cbw, cbh, m);
                if (s < buvs) { buvs = s; chosen_uvm = m; }
            }
            uint32_t sse = 0u, bits = (chosen_ym + 1u) + (chosen_uvm + 1u) + 4u;
            const uint32_t tx_type = vp9enc_mode_tx_type[chosen_ym];
            const uint32_t num_waves = (chosen_ym == VP9_DC_PRED) ? 7u : 4u;
            for (uint32_t w = 0u; w < num_waves; ++w) {
                uint32_t lane = 0u;
                uint8_t lane_bx[4], lane_by[4];
                int32_t *in_tile = nullptr;
                for (uint32_t dy4 = 0u; dy4 < n4h; ++dy4) {
                    for (uint32_t dx4 = 0u; dx4 < n4w; ++dx4) {
                        bool in_wave = (chosen_ym == VP9_DC_PRED) ? (dx4 + dy4 == w)
                                     : (chosen_ym == VP9_V_PRED)  ? (dy4 == w)
                                                                  : (dx4 == w);
                        if (!in_wave) continue;
                        uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                        uint32_t sx = sb_x * 64u + lx0 + dx, sy = sb_y * 64u + ly0 + dy;
                        if ((sx >> 2) >= mi_cols * 2u || (sy >> 2) >= mi_rows * 2u) {
                            for (uint32_t k = 0u; k < 16u; ++k) ws->trial_ly[(dy4 * 4u + dx4) * 16u + k] = 0;
                            continue;
                        }
                        if (!in_tile) in_tile = produce_tile(0);
                        uint8_t top_e[4], left_e[4], pred4[16];
                        int ha = (sy > 0u), hl = (dx > 0u || lx0 > 0u || left != nullptr);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            top_e[k] = ha ? (dy ? ws->trial_ry[(dy - 1u) * 16u + dx + k]
                                                : ly0 ? rec->recon_y[(ly0 - 1u) * 64u + lx0 + dx + k]
                                                      : above->bottom_y[lx0 + dx + k]) : 127u;
                            left_e[k] = hl ? (dx ? ws->trial_ry[(dy + k) * 16u + dx - 1u]
                                                 : lx0 ? rec->recon_y[(ly0 + dy + k) * 64u + lx0 - 1u]
                                                       : left->right_y[ly0 + dy + k]) : 129u;
                        }
                        vp9enc_predict_4x4(chosen_ym, ha, hl, top_e, left_e, pred4);
                        pack_lane_4x4_strided(in_tile, lane, &ws->src.y[(ly0 + dy) * 64u + lx0 + dx], 64u, pred4, 4u);
                        lane_bx[lane] = static_cast<uint8_t>(dx4);
                        lane_by[lane] = static_cast<uint8_t>(dy4);
                        ++lane;
                    }
                }
                if (lane > 0u) {
                    fence_memory();
                    cb_push_back(0, 1);
                    send_cmd(tx_type);
                    const auto *out_tile = consume_tile(16);
                    for (uint32_t l = 0u; l < lane; ++l) {
                        uint32_t dx4 = lane_bx[l], dy4 = lane_by[l];
                        uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                        int16_t *lvls = &ws->trial_ly[(dy4 * 4u + dx4) * 16u];
                        const uint8_t *sp = &ws->src.y[(ly0 + dy) * 64u + lx0 + dx];
                        uint8_t *rp = &ws->trial_ry[dy * 16u + dx];
                        if (y_inside) {
                            sse += unpack_lane_4x4_sse(out_tile, l, sp, 64u, rp, 16u, lvls);
                        } else {
                            unpack_lane_4x4_direct(out_tile, l, rp, 16u, lvls);
                            uint32_t sx = sb_x * 64u + lx0 + dx, sy = sb_y * 64u + ly0 + dy;
                            for (uint32_t r = 0u; r < 4u; ++r)
                                for (uint32_t c = 0u; c < 4u; ++c)
                                    if (sx + c < width && sy + r < height) {
                                        int32_t d = static_cast<int32_t>(sp[r * 64u + c]) - static_cast<int32_t>(rp[r * 16u + c]);
                                        sse += static_cast<uint32_t>(d * d);
                                    }
                        }
                        bits += vp9enc_est_bits_4x4(lvls);
                    }
                    cb_pop_front(16, 1);
                }
            }
            for (uint32_t d = 0u; d < 3u; ++d) {
                uint32_t lane = 0u;
                uint8_t lane_pl[8], lane_bx[8], lane_by[8];
                int32_t *in_tile = nullptr;
                for (uint32_t pl = 0u; pl < 2u; ++pl) {
                    const uint8_t *src_p = pl ? ws->src.v : ws->src.u;
                    const uint8_t *abv_p = above ? (pl ? above->bottom_v : above->bottom_u) : nullptr;
                    const uint8_t *lft_p = left ? (pl ? left->right_v : left->right_u) : nullptr;
                    const uint8_t *rec_p = pl ? rec->recon_v : rec->recon_u;
                    uint8_t *tr = pl ? ws->trial_rv : ws->trial_ru;
                    int16_t *tl = pl ? ws->trial_lv : ws->trial_lu;
                    for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
                        if (d < dy4) continue;
                        uint32_t dx4 = d - dy4;
                        if (dx4 >= cn4w) continue;
                        uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                        uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                        if ((sx >> 2) >= mi_cols || (sy >> 2) >= mi_rows) {
                            for (uint32_t k = 0u; k < 16u; ++k) tl[(dy4 * 2u + dx4) * 16u + k] = 0;
                            continue;
                        }
                        if (!in_tile) in_tile = produce_tile(0);
                        uint8_t top_e[4], left_e[4], pred4[16];
                        int ha = (sy > 0u), hl = (dx > 0u || cx0 > 0u || left != nullptr);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            top_e[k] = ha ? (dy ? tr[(dy - 1u) * 8u + dx + k]
                                                : cy0 ? rec_p[(cy0 - 1u) * 32u + cx0 + dx + k]
                                                      : abv_p[cx0 + dx + k]) : 127u;
                            left_e[k] = hl ? (dx ? tr[(dy + k) * 8u + dx - 1u]
                                                 : cx0 ? rec_p[(cy0 + dy + k) * 32u + cx0 - 1u]
                                                       : lft_p[cy0 + dy + k]) : 129u;
                        }
                        vp9enc_predict_4x4(chosen_uvm, ha, hl, top_e, left_e, pred4);
                        pack_lane_4x4_strided(in_tile, lane, &src_p[(cy0 + dy) * 32u + cx0 + dx], 32u, pred4, 4u);
                        lane_pl[lane] = static_cast<uint8_t>(pl);
                        lane_bx[lane] = static_cast<uint8_t>(dx4);
                        lane_by[lane] = static_cast<uint8_t>(dy4);
                        ++lane;
                    }
                }
                if (lane > 0u) {
                    fence_memory();
                    cb_push_back(0, 1);
                    send_cmd(VP9_DCT_DCT);
                    const auto *out_tile = consume_tile(16);
                    for (uint32_t l = 0u; l < lane; ++l) {
                        uint32_t pl = lane_pl[l], dx4 = lane_bx[l], dy4 = lane_by[l];
                        uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                        int16_t *lvls = (pl ? ws->trial_lv : ws->trial_lu) + (dy4 * 2u + dx4) * 16u;
                        const uint8_t *sp = &(pl ? ws->src.v : ws->src.u)[(cy0 + dy) * 32u + cx0 + dx];
                        uint8_t *rp = &(pl ? ws->trial_rv : ws->trial_ru)[dy * 8u + dx];
                        if (uv_inside) {
                            sse += unpack_lane_4x4_sse(out_tile, l, sp, 32u, rp, 8u, lvls);
                        } else {
                            unpack_lane_4x4_direct(out_tile, l, rp, 8u, lvls);
                            uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                            for (uint32_t r = 0u; r < 4u; ++r)
                                for (uint32_t c = 0u; c < 4u; ++c)
                                    if (sx + c < uv_w && sy + r < uv_h) {
                                        int32_t d = static_cast<int32_t>(sp[r * 32u + c]) - static_cast<int32_t>(rp[r * 8u + c]);
                                        sse += static_cast<uint32_t>(d * d);
                                    }
                        }
                        bits += vp9enc_est_bits_4x4(lvls);
                    }
                    cb_pop_front(16, 1);
                }
            }
            uint32_t icost = sse + lambda * bits;
            if (icost < best_total) {
                best_total = icost; win_inter = false; win_is_skip = false;
                win_mode = static_cast<uint8_t>(chosen_ym);
                win_uvm = static_cast<uint8_t>(chosen_uvm);
                for (uint32_t i = 0u; i < 256u; ++i) { ws->win_ry[i] = ws->trial_ry[i]; ws->win_ly[i] = ws->trial_ly[i]; }
                for (uint32_t i = 0u; i < 64u; ++i) {
                    ws->win_ru[i] = ws->trial_ru[i]; ws->win_rv[i] = ws->trial_rv[i];
                    ws->win_lu[i] = ws->trial_lu[i]; ws->win_lv[i] = ws->trial_lv[i];
                }
            }
        }
    }

    int any_nz = 0;
    if (win_is_skip) {
        for (uint32_t r = 0u; r < lh; ++r) {
            uint8_t *dst = &rec->recon_y[(ly0 + r) * 64u + lx0];
            const uint8_t *src = &ws->win_py[r * 16u];
            for (uint32_t c = 0u; c < lw; c += 4u) {
                dst[c + 0u] = src[c + 0u]; dst[c + 1u] = src[c + 1u];
                dst[c + 2u] = src[c + 2u]; dst[c + 3u] = src[c + 3u];
            }
        }
        for (uint32_t r = 0u; r < cbh; ++r) {
            uint8_t *du = &rec->recon_u[(cy0 + r) * 32u + cx0];
            uint8_t *dv = &rec->recon_v[(cy0 + r) * 32u + cx0];
            const uint8_t *su = &ws->win_pu[r * 8u];
            const uint8_t *sv = &ws->win_pv[r * 8u];
            for (uint32_t c = 0u; c < cbw; c += 4u) {
                du[c + 0u] = su[c + 0u]; du[c + 1u] = su[c + 1u];
                du[c + 2u] = su[c + 2u]; du[c + 3u] = su[c + 3u];
                dv[c + 0u] = sv[c + 0u]; dv[c + 1u] = sv[c + 1u];
                dv[c + 2u] = sv[c + 2u]; dv[c + 3u] = sv[c + 3u];
            }
        }
    } else {
        for (uint32_t dy4 = 0u; dy4 < n4h; ++dy4) {
            for (uint32_t dx4 = 0u; dx4 < n4w; ++dx4) {
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                uint32_t sub_idx = dy4 * 4u + dx4;
                uint32_t dst_blk = ((ly0 + dy) >> 2) * 16u + ((lx0 + dx) >> 2);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    int16_t v = ws->win_ly[sub_idx * 16u + k];
                    rec->levels_y[dst_blk * 16u + k] = v;
                    if (v != 0) any_nz = 1;
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint8_t *dst = &rec->recon_y[(ly0 + dy + r) * 64u + lx0 + dx];
                    const uint8_t *src = &ws->win_ry[(dy + r) * 16u + dx];
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                }
            }
        }
        for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
            for (uint32_t dx4 = 0u; dx4 < cn4w; ++dx4) {
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                uint32_t sub_idx = dy4 * 2u + dx4;
                uint32_t dst_blk = ((cy0 + dy) >> 2) * 8u + ((cx0 + dx) >> 2);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    int16_t vu = ws->win_lu[sub_idx * 16u + k];
                    int16_t vv = ws->win_lv[sub_idx * 16u + k];
                    rec->levels_u[dst_blk * 16u + k] = vu;
                    rec->levels_v[dst_blk * 16u + k] = vv;
                    if (vu != 0 || vv != 0) any_nz = 1;
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint8_t *du = &rec->recon_u[(cy0 + dy + r) * 32u + cx0 + dx];
                    uint8_t *dv = &rec->recon_v[(cy0 + dy + r) * 32u + cx0 + dx];
                    const uint8_t *su = &ws->win_ru[(dy + r) * 8u + dx];
                    const uint8_t *sv = &ws->win_rv[(dy + r) * 8u + dx];
                    du[0] = su[0]; du[1] = su[1]; du[2] = su[2]; du[3] = su[3];
                    dv[0] = sv[0]; dv[1] = sv[1]; dv[2] = sv[2]; dv[3] = sv[3];
                }
            }
        }
    }

    uint8_t skip_flag = any_nz ? 0u : 1u;
    uint32_t gx_mi = sb_x * 8u + blk.bx_mi, gy_mi = sb_y * 8u + blk.by_mi;
    for (uint32_t dy = 0u; dy < blk.bh_mi && gy_mi + dy < mi_rows; ++dy) {
        for (uint32_t dx = 0u; dx < blk.bw_mi && gx_mi + dx < mi_cols; ++dx) {
            uint32_t idx = (blk.by_mi + dy) * 8u + (blk.bx_mi + dx);
            rec->mi.mode[idx] = win_mode;
            rec->mi.ref[idx] = win_inter ? VP9_V2_REF_LAST : VP9_V2_REF_INTRA;
            rec->mi.mv_row[idx] = win_inter ? win_mv.row : 0;
            rec->mi.mv_col[idx] = win_inter ? win_mv.col : 0;
            rec->uv_mode[idx] = win_uvm;
            rec->skip[idx] = skip_flag;
        }
    }
}

/* ---------------- Phase B: 1-Pass Deterministic WPP In-Loop Filter (unfilt -> recon) ---------------- */
template <class RecAcc, class UnfiltAcc, class ReconAcc>
static bool filter_rows_wpp_dram(
    const RecAcc &rec_acc, const UnfiltAcc &unfilt_acc, const ReconAcc &recon_acc,
    uint32_t width, uint32_t height, uint32_t level, uint32_t tag,
    uint32_t sync_off, uint32_t slice_idx, uint32_t slice_count, uint32_t l2tc,
    uint32_t frame_start, uint32_t wait_unit, LoopScratch *ls) {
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

            /* Live Phase A -> Phase B sync: wait for this SB (and its chroma pair right neighbor if even). */
            if (!wait_sb_ready(rec_acc, sb_idx, tag, ls->ready_line, frame_start, wait_unit)) {
                return false;
            }
            if (half == 0u && sbx + 1u < sb_cols) {
                if (!wait_sb_ready(rec_acc, sb_idx + 1u, tag, ls->ready_line, frame_start, wait_unit)) {
                    return false;
                }
            }
            if (sby > 0u && half == 0u) {
                uint32_t dep_sbx = min_u32((sbx | 1u) + 1u, sb_cols - 1u);
                uint32_t dep_off = ((sby - 1u) * sb_cols + dep_sbx) * SB_SLOT_BYTES + sync_off;
                if (!wait_dram_tag(rec_acc, dep_off, tag, ls->ready_line, frame_start, wait_unit)) {
                    return false;
                }
            }

            bool cross_tile = false;
            if (half == 0u && l2tc > 0u && sbx + 1u < sb_cols) {
                uint32_t ntc_w = 1u << l2tc;
                for (uint32_t tc_i = 1u; tc_i < ntc_w; ++tc_i) {
                    unsigned tx0 = 0u, tx1 = sb_cols;
                    vp9_v5_tile_col_bounds(sb_cols, l2tc, tc_i, &tx0, &tx1);
                    if (tx0 == sbx + 1u) { cross_tile = true; break; }
                }
            }

            read_dram_bytes(rec_acc, sb_off + 256u, ls->mi_ref, 64u);
            read_dram_bytes(rec_acc, sb_off + 640u, ls->mi_skip, 64u);
            for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                uint32_t py = sby * 64u + y;
                read_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, ls->dma_y[y], DMA_ALIGN);
            }
            if (sby > 0u) {
                for (uint32_t y = 0u; y < 4u; ++y) {
                    uint32_t py = sby * 64u - 4u + y;
                    read_dram_bytes(recon_acc, py * y_stride + sbx * 64u, ls->top_y[y], DMA_ALIGN);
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
                    uint8_t *ul = &ls->tile[0][0];
                    uint8_t *ur = &ls->tile[16][0];
                    uint8_t *vl = &ls->tile[32][0];
                    uint8_t *vr = &ls->tile[48][0];
                    read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, recon_u)), ul, 1024u);
                    read_dram_bytes(rec_acc, r_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, recon_u)), ur, 1024u);
                    read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, recon_v)), vl, 1024u);
                    read_dram_bytes(rec_acc, r_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, recon_v)), vr, 1024u);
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
                const uint8_t *ul = &ls->tile[0][0];
                const uint8_t *ur = &ls->tile[16][0];
                const uint8_t *vl = &ls->tile[32][0];
                const uint8_t *vr = &ls->tile[48][0];
                for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                    const auto *pu0 = reinterpret_cast<const uint32_t *>(ul + y * 32u);
                    const auto *pu1 = reinterpret_cast<const uint32_t *>(ur + y * 32u);
                    const auto *pv0 = reinterpret_cast<const uint32_t *>(vl + y * 32u);
                    const auto *pv1 = reinterpret_cast<const uint32_t *>(vr + y * 32u);
                    auto *du = reinterpret_cast<uint32_t *>(ls->strip_u[y]);
                    auto *dv = reinterpret_cast<uint32_t *>(ls->strip_v[y]);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        du[w] = pu0[w]; du[8u + w] = pu1[w];
                        dv[w] = pv0[w]; dv[8u + w] = pv1[w];
                    }
                }
            }

            for (uint32_t i = 0u; i < 64u; ++i) {
                ls->skip_inter[i] = (ls->mi_ref[i] != VP9_V2_REF_INTRA && ls->mi_skip[i] != 0u) ? 1u : 0u;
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
                    ls->tile[4u + y][0] = ls->prev_y[y][60];
                    ls->tile[4u + y][1] = ls->prev_y[y][61];
                    ls->tile[4u + y][2] = ls->prev_y[y][62];
                    ls->tile[4u + y][3] = ls->prev_y[y][63];
                }
            }

            vp9_v5_loop_filter_sb_plane(&ls->tile[4][4], 68, 0u, sbx, sby, mi_cols, mi_rows, level, ls->skip_inter);

            if (sby > 0u) {
                for (uint32_t y = 1u; y < 4u; ++y) {
                    auto *dst = reinterpret_cast<uint32_t *>(ls->top_y[y]);
                    const auto *src = reinterpret_cast<const uint32_t *>(&ls->tile[y][4]);
                    for (uint32_t w = 0u; w < 16u; ++w) dst[w] = src[w];
                    uint32_t py = sby * 64u - 4u + y;
                    fence_memory();
                    write_dram_bytes(recon_acc, py * y_stride + sbx * 64u, ls->top_y[y], DMA_ALIGN);
                }
            }
            if (sbx > 0u) {
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    ls->prev_y[y][61] = ls->tile[4u + y][1];
                    ls->prev_y[y][62] = ls->tile[4u + y][2];
                    ls->prev_y[y][63] = ls->tile[4u + y][3];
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
                    uint32_t py = sby * 64u + y;
                    write_dram_bytes(recon_acc, py * y_stride + sbx * 64u, ls->prev_y[y], DMA_ALIGN);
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
                    const auto *src = reinterpret_cast<const uint32_t *>(&strip[y][half * 32u]);
                    for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                }
                if (sby > 0u) {
                    for (uint32_t y = 0u; y < 4u; ++y) {
                        auto *dst = reinterpret_cast<uint32_t *>(&ls->tile[y][4]);
                        const auto *src = reinterpret_cast<const uint32_t *>(&top_pair[y][half * 32u]);
                        for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                    }
                }
                if (sbx > 0u) {
                    const auto &prev_c = (half == 1u) ? even_c : odd_c;
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        ls->tile[4u + y][0] = prev_c[y][28];
                        ls->tile[4u + y][1] = prev_c[y][29];
                        ls->tile[4u + y][2] = prev_c[y][30];
                        ls->tile[4u + y][3] = prev_c[y][31];
                    }
                }

                vp9_v5_loop_filter_sb_plane(&ls->tile[4][4], 68, 1u, sbx, sby, mi_cols, mi_rows, level, ls->skip_inter);

                if (sby > 0u) {
                    for (uint32_t y = 1u; y < 4u; ++y) {
                        auto *dst = reinterpret_cast<uint32_t *>(&top_pair[y][half * 32u]);
                        const auto *src = reinterpret_cast<const uint32_t *>(&ls->tile[y][4]);
                        for (uint32_t w = 0u; w < 8u; ++w) dst[w] = src[w];
                    }
                    if (half == 1u || sbx + 1u == sb_cols) {
                        fence_memory();
                        for (uint32_t y = 1u; y < 4u; ++y) {
                            uint32_t py = sby * 32u - 4u + y;
                            write_dram_bytes(recon_acc, p_off + py * uv_stride + pair_col, top_pair[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                }

                if (half == 1u) {
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        even_c[y][29] = ls->tile[4u + y][1];
                        even_c[y][30] = ls->tile[4u + y][2];
                        even_c[y][31] = ls->tile[4u + y][3];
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
                            odd_c[y][29] = ls->tile[4u + y][1];
                            odd_c[y][30] = ls->tile[4u + y][2];
                            odd_c[y][31] = ls->tile[4u + y][3];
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

template <class SrcPicAcc, class DstPicAcc>
static void copy_picture_slice_dram(
    const SrcPicAcc &src_pic, const DstPicAcc &dst_pic,
    uint32_t picture_pages, uint32_t rank, uint32_t num_workers, LoopScratch *ls) {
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
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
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

    const auto src_acc = TensorAccessor(TensorAccessorArgs<11>(),
                                        get_arg_val<uint32_t>(ARG_SOURCE_ADDR), PAGE_BYTES);
    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto recon_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(),
                                          get_arg_val<uint32_t>(ARG_RECON_ADDR), PAGE_BYTES);
    const auto ref_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(6)>(),
                                        get_arg_val<uint32_t>(ARG_REF_ADDR), PAGE_BYTES);
    const auto prev_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(7)>(),
                                            get_arg_val<uint32_t>(ARG_PREV_MI_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(9)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(10)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

    cb_reserve_back(9, 1);
    auto *ws = reinterpret_cast<WorkerScratch *>(get_write_ptr(9));

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &ws->rc_tmp, sizeof(Vp9V5RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = ws->rc_tmp.cur_qindex;
    }

    load_sfpu_code_and_quant(base_q);

    const uint32_t frame_start = wall_units();
    bool timed_out = false;
    uint32_t timeout_site = SITE_NONE;

    const uint32_t l2tc = vp9_v5_log2_tile_cols(sb_cols);
    const uint32_t ntc = 1u << l2tc;
    const uint32_t my_tc = rank % ntc;
    const uint32_t sub_rank = rank / ntc;
    const uint32_t sub_workers = (num_workers - my_tc + ntc - 1u) / ntc;
    unsigned t_sbx0_u = 0u, t_sbx1_u = sb_cols;
    vp9_v5_tile_col_bounds(sb_cols, l2tc, my_tc, &t_sbx0_u, &t_sbx1_u);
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

            const bool has_lft_sb = (sbx > t_sbx0);
            if (!timed_out && sby > 0u) {
                uint32_t abv_idx = (sby - 1u) * sb_cols + sbx;
                if (!wait_sb_ready(rec_acc, abv_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_WORKER_ABOVE;
                }
            }
            if (!timed_out && has_lft_sb) {
                uint32_t lft_idx = sby * sb_cols + (sbx - 1u);
                if (!wait_sb_ready(rec_acc, lft_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_WORKER_LEFT;
                }
            }
            if (!timed_out && (sby > 0u || has_lft_sb)) {
                if (sby > 0u) {
                    uint32_t abv_off = ((sby - 1u) * sb_cols + sbx) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, abv_off + 64u, &ws->above, sizeof(Vp9V5AboveData));
                }
                if (has_lft_sb) {
                    uint32_t lft_off = (sby * sb_cols + (sbx - 1u)) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, lft_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, right_y)),
                                    ws->left.right_y, 128u);
                    read_dram_bytes(rec_acc, lft_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, mi)),
                                    &ws->left.mi, sizeof(Vp9V5SbMiMeta));
                }
                if (sby > 0u && has_lft_sb) {
                    uint32_t al_off = ((sby - 1u) * sb_cols + (sbx - 1u)) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, al_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, mi)),
                                    &ws->above_left_mi, sizeof(Vp9V5SbMiMeta));
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
            }

            cb_reserve_back(8, 1);
            auto *rec = reinterpret_cast<Vp9V5SbRecord *>(get_write_ptr(8));
            if (timed_out) {
                rec->ready = STATUS_TIMEOUT;
                rec->pad_hdr[0] = timeout_site;
                fence_memory();
                cb_push_back(8, 1);
                continue;
            }

            read_sb_source(src_acc, width, height, sbx, sby, ws);
            if (!is_key) {
                read_sb_ref_window(ref_acc, width, height, sbx, sby, ws);
                if (use_prev_mvs) {
                    uint32_t sb_idx = sby * sb_cols + sbx;
                    read_dram_bytes(prev_mi_acc, sb_idx * MI_SLOT_BYTES, &ws->prev_mi, sizeof(Vp9V5SbMiMeta));
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
            }

            rec->ready = 0u;
            rec->pad_hdr[0] = 0u;
            for (uint32_t i = 0u; i < 64u; ++i) {
                rec->mi.mode[i] = 0u; rec->mi.ref[i] = 0u;
                rec->mi.mv_row[i] = 0; rec->mi.mv_col[i] = 0;
            }

            const Vp9V5AboveData *abv_p = sby ? &ws->above : nullptr;
            const Vp9V5LeftData *lft_p = has_lft_sb ? &ws->left : nullptr;
            const Vp9V5SbMiMeta *al_p = (sby && has_lft_sb) ? &ws->above_left_mi : nullptr;
            const Vp9V5SbMiMeta *pm_p = (!is_key && use_prev_mvs) ? &ws->prev_mi : nullptr;

            for (uint32_t D = 0u; D <= 6u; ++D) {
                BlockDesc full_batch[4];
                uint32_t nfull = 0u;
                for (uint32_t by16 = 0u; by16 < 4u; ++by16) {
                    if (D < by16) continue;
                    uint32_t bx16 = D - by16;
                    if (bx16 >= 4u) continue;
                    uint32_t rx = sbx * 8u + bx16 * 2u, ry = sby * 8u + by16 * 2u;
                    if (rx >= mi_cols || ry >= mi_rows) continue;
                    if (ry + 1u < mi_rows && rx + 1u < mi_cols) {
                        full_batch[nfull++] = { static_cast<uint8_t>(bx16 * 2u), static_cast<uint8_t>(by16 * 2u), 2u, 2u };
                    } else {
                        for (uint32_t sy = 0u; sy < 2u; ++sy) {
                            if (ry + sy >= mi_rows) continue;
                            for (uint32_t sx = 0u; sx < 2u; ++sx) {
                                if (rx + sx >= mi_cols) continue;
                                BlockDesc b8 = { static_cast<uint8_t>(bx16 * 2u + sx), static_cast<uint8_t>(by16 * 2u + sy), 1u, 1u };
                                if (is_key) {
                                    encode_key_batch_sfpu(ws, abv_p, lft_p, sbx, sby, &b8, 1u, width, height, rec);
                                } else {
                                    encode_inter_block_fast_sfpu(ws, abv_p, lft_p, al_p, pm_p, use_prev_mvs, allow_hp, enable_subpel,
                                                                 sbx, sby, b8, width, height, base_q, rec);
                                }
                            }
                        }
                    }
                }
                if (nfull > 0u) {
                    if (is_key) {
                        encode_key_batch_sfpu(ws, abv_p, lft_p, sbx, sby, full_batch, nfull, width, height, rec);
                    } else {
                        for (uint32_t bi = 0u; bi < nfull; ++bi) {
                            encode_inter_block_fast_sfpu(ws, abv_p, lft_p, al_p, pm_p, use_prev_mvs, allow_hp, enable_subpel,
                                                         sbx, sby, full_batch[bi], width, height, base_q, rec);
                        }
                    }
                }
            }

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
            fence_memory();
            cb_push_back(8, 1);
        }
    }

    send_cmd(0xffffffffu);

    /* ---- Phase B: Live-Overlapped Deterministic WPP Loop Filter (unfilt -> recon) ---- */
    auto *ls = reinterpret_cast<LoopScratch *>(ws);
    const uint32_t best_lf = enable_lf ? vp9_v5_det_lf_level(base_q) : 0u;

    if (best_lf == 0u) {
        if (!timed_out) {
            for (uint32_t tc = 0u; tc < ntc; ++tc) {
                unsigned x0_c = 0u, x1_c = sb_cols;
                vp9_v5_tile_col_bounds(sb_cols, l2tc, tc, &x0_c, &x1_c);
                uint32_t sink_sb = (sb_rows - 1u) * sb_cols + (x1_c - 1u);
                if (!wait_sb_ready(rec_acc, sink_sb, tag, ls->ready_line, frame_start, wait_unit)) {
                    timed_out = true; timeout_site = SITE_LF_ALL_SBS;
                    break;
                }
            }
        }
        if (!timed_out) {
            const uint32_t y_stride = align_up(width, DMA_ALIGN);
            const uint32_t cw = (width + 1u) >> 1, ch = (height + 1u) >> 1;
            const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
            const uint32_t pic_pages = (y_stride * height + 2u * uv_stride * ch + PAGE_BYTES - 1u) / PAGE_BYTES;
            copy_picture_slice_dram(unfilt_acc, recon_acc, pic_pages, rank, num_workers, ls);
            ls->hs_line[0] = tag;
            fence_memory();
            write_dram_bytes(rec_acc, total_sbs * SB_SLOT_BYTES + rank * DMA_ALIGN, ls->hs_line, DMA_ALIGN);
            noc_async_write_barrier();
        }
        if (rank == 0u) {
            if (!timed_out) {
                for (uint32_t r = 0u; r < num_workers; ++r) {
                    if (!wait_dram_tag(rec_acc, total_sbs * SB_SLOT_BYTES + r * DMA_ALIGN, tag,
                                       ls->ready_line, frame_start, wait_unit)) {
                        timed_out = true; timeout_site = SITE_LF_COPY; break;
                    }
                }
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
        /* Map Phase B WPP rows to reversed ranks (15->row 0, 14->row 1, ...) so early-finishing
         * Phase A workers start deblocking row 0/1 LIVE while Phase A finishes later diagonals! */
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
        if (rank == 0u) {
            if (!timed_out) {
                int st = wait_dram_tag_status(
                    rec_acc, (total_sbs - 1u) * SB_SLOT_BYTES + LF_SYNC_OFFSET, tag,
                    ls->ready_line, frame_start, wait_unit);
                if (st != 1) {
                    timed_out = true;
                    timeout_site = (st == -1) ? SITE_LF_ROW : SITE_LF_CAND;
                }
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
    const uint32_t l2tc = vp9_v5_log2_tile_cols(sb_cols);
    const uint32_t ntc = 1u << l2tc;
    if (bool_rank >= ntc) return;

    unsigned t_sbx0_u = 0u, t_sbx1_u = sb_cols;
    vp9_v5_tile_col_bounds(sb_cols, l2tc, bool_rank, &t_sbx0_u, &t_sbx1_u);
    const uint32_t t_sbx0 = t_sbx0_u, t_sbx1 = t_sbx1_u;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto prev_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(7)>(),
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
            auto *rec = reinterpret_cast<Vp9V5SbRecord *>(dst);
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
                                reinterpret_cast<void *>(dst + PREV_MI_CB_OFFSET), sizeof(Vp9V5SbMiMeta));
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
#elif defined(VP9ENC_ROLE_BOOL)
    run_bool_reader();
#endif
}
