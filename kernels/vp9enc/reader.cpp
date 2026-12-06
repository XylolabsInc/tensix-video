#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")

// VP9ENC_INCLUDE_TABLES
// VP9ENC_INCLUDE_BOOL
// VP9ENC_INCLUDE_MATH
// VP9ENC_INCLUDE_V2_TABLES
// VP9ENC_INCLUDE_V5_TABLES
#pragma GCC push_options
#pragma GCC optimize("O2")
// VP9ENC_INCLUDE_V5_LOOP
// VP9ENC_INCLUDE_V5_TILE
#pragma GCC pop_options
// VP9ENC_INCLUDE_COMMON

namespace {
using namespace vp9enc;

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
    uint8_t best_y_recon[4][256];
    int16_t best_y_levels[4][256];
    uint8_t trial_y_recon[4][256];
    int16_t trial_y_levels[4][256];
    uint8_t trial_u_recon[4][3][64];
    uint8_t trial_v_recon[4][3][64];
    int16_t trial_u_levels[4][3][64];
    int16_t trial_v_levels[4][3][64];
    uint8_t inter_py[256];
    uint8_t inter_pu[64];
    uint8_t inter_pv[64];
    uint8_t inter_ry[256];
    uint8_t inter_ru[64];
    uint8_t inter_rv[64];
    int16_t inter_ly[256];
    int16_t inter_lu[64];
    int16_t inter_lv[64];
    uint8_t win_ry[256];
    uint8_t win_ru[64];
    uint8_t win_rv[64];
    int16_t win_ly[256];
    int16_t win_lu[64];
    int16_t win_lv[64];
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
    alignas(64) uint8_t buf_b[1024];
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
static_assert(PREV_MI_CB_OFFSET + sizeof(Vp9V5SbMiMeta) <= SB_SLOT_BYTES, "prev_mi tail exceeds CB 8");
static_assert((offsetof(Vp9V5SbRecord, right_y) & 63u) == 0u, "rec.right_y must be 64B aligned");
static_assert((offsetof(Vp9V5SbRecord, recon_u) & 63u) == 0u, "rec.recon_u must be 64B aligned");
static_assert((offsetof(Vp9V5SbRecord, recon_v) & 63u) == 0u, "rec.recon_v must be 64B aligned");
static_assert((offsetof(WorkerScratch, above) & 63u) == 0u, "ws.above must be 64B aligned");
static_assert((offsetof(WorkerScratch, above_left_mi) & 63u) == 0u, "ws.above_left_mi must be 64B aligned");
static_assert((offsetof(WorkerScratch, left) & 63u) == 0u, "ws.left must be 64B aligned");
static_assert((offsetof(WorkerScratch, prev_mi) & 63u) == 0u, "ws.prev_mi must be 64B aligned");
static_assert((offsetof(WorkerScratch, dma_strip) & 63u) == 0u, "ws.dma_strip must be 64B aligned");
static_assert((offsetof(WorkerScratch, src) & 63u) == 0u, "ws.src must be 64B aligned");
static_assert(sizeof(WorkerScratch) <= 49152u, "WorkerScratch exceeds CB 9 (48 KiB)");
static_assert(sizeof(LoopScratch) <= 49152u, "LoopScratch exceeds CB 9 (48 KiB)");
static_assert((offsetof(LoopScratch, mi_ref) & 63u) == 0u, "mi_ref must be 64B aligned");
static_assert((offsetof(LoopScratch, mi_skip) & 63u) == 0u, "mi_skip must be 64B aligned");
static_assert((offsetof(LoopScratch, prev_y) & 63u) == 0u, "prev_y must be 64B aligned");
static_assert((offsetof(LoopScratch, dma_y) & 63u) == 0u, "dma_y must be 64B aligned");
static_assert((offsetof(LoopScratch, top_y) & 63u) == 0u, "top_y must be 64B aligned");
static_assert((offsetof(LoopScratch, top_pair_u) & 63u) == 0u, "top_pair_u must be 64B aligned");
static_assert((offsetof(LoopScratch, top_pair_v) & 63u) == 0u, "top_pair_v must be 64B aligned");
static_assert((offsetof(LoopScratch, strip_u) & 63u) == 0u, "strip_u must be 64B aligned");
static_assert((offsetof(LoopScratch, strip_v) & 63u) == 0u, "strip_v must be 64B aligned");
static_assert((offsetof(LoopScratch, buf_a) & 63u) == 0u, "buf_a must be 64B aligned");
static_assert((offsetof(LoopScratch, buf_b) & 63u) == 0u, "buf_b must be 64B aligned");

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
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            qtile[sfpu_word(v, lane)] = static_cast<int32_t>(qvals[v]);
        }
    }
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
    for (uint32_t plane = 0u; plane < 2u; ++plane) {
        const uint32_t p_off = plane ? v_off : u_off;
        uint8_t *dst_plane = plane ? ws->src.v : ws->src.u;
        for (uint32_t y = 0u; y < 32u; ++y) {
            uint32_t py = min_u32(sby * 32u + y, ch - 1u);
            read_dram_bytes(src_acc, p_off + py * uv_stride + rx, ws->dma_strip[y], DMA_ALIGN);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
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

/* Read clamped 104x104 luma [-19..+84] + 56x56 U/V [-11..+44] reference window (64B wide DMA). */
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

    for (uint32_t base_r = 0u; base_r < 104u; base_r += 32u) {
        uint32_t batch = min_u32(32u, 104u - base_r);
        for (uint32_t i = 0u; i < batch; ++i) {
            uint32_t py = static_cast<uint32_t>(
                vp9_v5_clamp_i(ly_lo + static_cast<int>(base_r + i), 0, static_cast<int>(height) - 1));
            read_dram_bytes(ref_acc, py * y_stride + rx0, ws->dma_strip[i], rlen);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0u; i < batch; ++i) {
            const uint8_t *sr = ws->dma_strip[i];
            uint8_t *dr = &ws->ref_win.y[(base_r + i) * 104u];
            for (uint32_t c = 0u; c < 104u; ++c) {
                uint32_t px = static_cast<uint32_t>(
                    vp9_v5_clamp_i(lx_lo + static_cast<int>(c), 0, static_cast<int>(width) - 1));
                dr[c] = sr[px - rx0];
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
            for (uint32_t i = 0u; i < 28u; ++i) {
                const uint8_t *sr = ws->dma_strip[i];
                uint8_t *dr = &dst_plane[(base_r + i) * 56u];
                for (uint32_t c = 0u; c < 56u; ++c) {
                    uint32_t px = static_cast<uint32_t>(
                        vp9_v5_clamp_i(cx_lo + static_cast<int>(c), 0, static_cast<int>(cw) - 1));
                    dr[c] = sr[px - cx0];
                }
            }
        }
    }
}

static inline void pack_lane_4x4(volatile int32_t *tile, uint32_t lane,
                                 const uint8_t src4[16], const uint8_t pred4[16]) {
    volatile int32_t *s_dst = tile + 2u * lane;
    volatile int32_t *p_dst = s_dst + 512u;
    for (uint32_t p = 0u; p < 8u; ++p) {
        s_dst[0] = static_cast<int32_t>(src4[2u * p]);
        s_dst[1] = static_cast<int32_t>(src4[2u * p + 1u]);
        p_dst[0] = static_cast<int32_t>(pred4[2u * p]);
        p_dst[1] = static_cast<int32_t>(pred4[2u * p + 1u]);
        s_dst += 64u;
        p_dst += 64u;
    }
}

static inline void unpack_lane_4x4(const volatile int32_t *tile, uint32_t lane,
                                   uint8_t rec4[16], int16_t lvls[16]) {
    const volatile int32_t *r_src = tile + 2u * lane;
    const volatile int32_t *l_src = r_src + 512u;
    for (uint32_t p = 0u; p < 8u; ++p) {
        rec4[2u * p] = static_cast<uint8_t>(r_src[0]);
        rec4[2u * p + 1u] = static_cast<uint8_t>(r_src[1]);
        lvls[2u * p] = static_cast<int16_t>(l_src[0]);
        lvls[2u * p + 1u] = static_cast<int16_t>(l_src[1]);
        r_src += 64u;
        l_src += 64u;
    }
}

struct BlockDesc {
    uint8_t bx_mi, by_mi, bw_mi, bh_mi;
};

__attribute__((optimize("O2")))
static void encode_intra_batch_sfpu(
    WorkerScratch *ws,
    const Vp9V5AboveData *above,
    const Vp9V5LeftData *left,
    uint32_t sb_x, uint32_t sb_y,
    const BlockDesc *blks, uint32_t nblks,
    uint32_t width, uint32_t height,
    uint32_t base_q_idx, uint32_t is_key,
    Vp9V5SbRecord *rec,
    uint32_t intra_total_cost[4]) {
    const uint32_t mi_cols = (width + 7u) >> 3;
    const uint32_t mi_rows = (height + 7u) >> 3;
    const uint32_t lambda = vp9enc_lambda(base_q_idx);

    uint32_t best_y_mode[4] = { 0u, 0u, 0u, 0u };
    uint32_t best_y_cost[4] = { ~0u, ~0u, ~0u, ~0u };

    for (uint32_t mode = 0u; mode < 3u; ++mode) {
        uint32_t sse[4] = { 0u, 0u, 0u, 0u };
        uint32_t bits[4];
        for (uint32_t bi = 0u; bi < nblks; ++bi) bits[bi] = mode + 1u;
        const uint32_t tx_type = vp9enc_mode_tx_type[mode];
        const uint32_t num_waves = (mode == VP9_DC_PRED) ? 7u : 4u;

        for (uint32_t w = 0u; w < num_waves; ++w) {
            uint32_t lane = 0u;
            uint8_t lane_bi[16], lane_bx[16], lane_by[16];
            volatile int32_t *in_tile = nullptr;

            for (uint32_t bi = 0u; bi < nblks; ++bi) {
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
                        uint32_t sub_idx = dy4 * 4u + dx4;
                        if ((sx >> 2) >= mi_cols * 2u || (sy >> 2) >= mi_rows * 2u) {
                            for (uint32_t k = 0u; k < 16u; ++k) ws->trial_y_levels[bi][sub_idx * 16u + k] = 0;
                            continue;
                        }
                        if (!in_tile) in_tile = produce_tile(0);

                        uint8_t top_e[4], left_e[4], src4[16], pred4[16];
                        int have_above = (sy > 0u), have_left = (sx > 0u);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (have_above) {
                                if (dy > 0u) top_e[k] = ws->trial_y_recon[bi][(dy - 1u) * 16u + dx + k];
                                else if (ly0 > 0u) top_e[k] = rec->recon_y[(ly0 - 1u) * 64u + lx0 + dx + k];
                                else top_e[k] = above->bottom_y[lx0 + dx + k];
                            } else top_e[k] = 127u;
                            if (have_left) {
                                if (dx > 0u) left_e[k] = ws->trial_y_recon[bi][(dy + k) * 16u + dx - 1u];
                                else if (lx0 > 0u) left_e[k] = rec->recon_y[(ly0 + dy + k) * 64u + lx0 - 1u];
                                else left_e[k] = left->right_y[ly0 + dy + k];
                            } else left_e[k] = 129u;
                        }
                        const uint8_t *sp = &ws->src.y[(ly0 + dy) * 64u + lx0 + dx];
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            src4[r * 4u + 0u] = sp[0]; src4[r * 4u + 1u] = sp[1];
                            src4[r * 4u + 2u] = sp[2]; src4[r * 4u + 3u] = sp[3];
                            sp += 64u;
                        }
                        vp9enc_predict_4x4(mode, have_above, have_left, top_e, left_e, pred4);
                        pack_lane_4x4(in_tile, lane, src4, pred4);
                        lane_bi[lane] = static_cast<uint8_t>(bi);
                        lane_bx[lane] = static_cast<uint8_t>(dx4);
                        lane_by[lane] = static_cast<uint8_t>(dy4);
                        ++lane;
                    }
                }
            }

            if (lane > 0u) {
                cb_push_back(0, 1);
                send_cmd(tx_type);
                const auto *out_tile = consume_tile(16);
                for (uint32_t l = 0u; l < lane; ++l) {
                    uint32_t bi = lane_bi[l], dx4 = lane_bx[l], dy4 = lane_by[l];
                    uint32_t lx0 = blks[bi].bx_mi * 8u, ly0 = blks[bi].by_mi * 8u;
                    uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                    uint32_t sx = sb_x * 64u + lx0 + dx, sy = sb_y * 64u + ly0 + dy;
                    uint32_t sub_idx = dy4 * 4u + dx4;
                    uint8_t rec4[16];
                    int16_t *lvls = &ws->trial_y_levels[bi][sub_idx * 16u];
                    unpack_lane_4x4(out_tile, l, rec4, lvls);
                    uint32_t b_sse = 0u;
                    const uint8_t *sp = &ws->src.y[(ly0 + dy) * 64u + lx0 + dx];
                    uint8_t *rp = &ws->trial_y_recon[bi][dy * 16u + dx];
                    if (sx + 4u <= width && sy + 4u <= height) {
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                uint8_t rv = rec4[r * 4u + c];
                                rp[c] = rv;
                                int32_t diff = static_cast<int32_t>(sp[c]) - static_cast<int32_t>(rv);
                                b_sse += static_cast<uint32_t>(diff * diff);
                            }
                            sp += 64u; rp += 16u;
                        }
                    } else {
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                uint8_t rv = rec4[r * 4u + c];
                                rp[c] = rv;
                                if (sx + c < width && sy + r < height) {
                                    int32_t diff = static_cast<int32_t>(sp[c]) - static_cast<int32_t>(rv);
                                    b_sse += static_cast<uint32_t>(diff * diff);
                                }
                            }
                            sp += 64u; rp += 16u;
                        }
                    }
                    sse[bi] += b_sse;
                    bits[bi] += vp9enc_est_bits_4x4(lvls);
                }
                cb_pop_front(16, 1);
            }
        }

        for (uint32_t bi = 0u; bi < nblks; ++bi) {
            uint32_t cost = sse[bi] + lambda * bits[bi];
            if (cost < best_y_cost[bi]) {
                best_y_cost[bi] = cost; best_y_mode[bi] = mode;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    ws->best_y_recon[bi][i] = ws->trial_y_recon[bi][i];
                    ws->best_y_levels[bi][i] = ws->trial_y_levels[bi][i];
                }
            }
        }
    }

    int any_nz[4] = { 0, 0, 0, 0 };
    for (uint32_t bi = 0u; bi < nblks; ++bi) {
        uint32_t lx0 = blks[bi].bx_mi * 8u, ly0 = blks[bi].by_mi * 8u;
        uint32_t n4w = blks[bi].bw_mi * 2u, n4h = blks[bi].bh_mi * 2u;
        for (uint32_t dy4 = 0u; dy4 < n4h; ++dy4) {
            for (uint32_t dx4 = 0u; dx4 < n4w; ++dx4) {
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                uint32_t sub_idx = dy4 * 4u + dx4;
                uint32_t dst_blk = ((ly0 + dy) >> 2) * 16u + ((lx0 + dx) >> 2);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    int16_t v = ws->best_y_levels[bi][sub_idx * 16u + k];
                    rec->levels_y[dst_blk * 16u + k] = v;
                    if (v != 0) any_nz[bi] = 1;
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        rec->recon_y[(ly0 + dy + r) * 64u + lx0 + dx + c] =
                            ws->best_y_recon[bi][(dy + r) * 16u + dx + c];
                    }
                }
            }
        }
    }

    const uint32_t uv_w = (width + 1u) >> 1, uv_h = (height + 1u) >> 1;
    uint32_t uv_sse[4][3], uv_bits[4][3];
    for (uint32_t bi = 0u; bi < nblks; ++bi) {
        for (uint32_t m = 0u; m < 3u; ++m) { uv_sse[bi][m] = 0u; uv_bits[bi][m] = m + 1u; }
    }

    for (uint32_t d = 0u; d < 3u; ++d) {
        uint32_t lane = 0u;
        uint8_t lane_bi[32], lane_mode[32], lane_plane[32], lane_bx[32], lane_by[32];
        volatile int32_t *in_tile = nullptr;

        auto flush_chroma = [&]() {
            if (lane == 0u) return;
            cb_push_back(0, 1);
            send_cmd(VP9_DCT_DCT);
            const auto *out_tile = consume_tile(16);
            for (uint32_t l = 0u; l < lane; ++l) {
                uint32_t bi = lane_bi[l], mode = lane_mode[l], plane = lane_plane[l];
                uint32_t dx4 = lane_bx[l], dy4 = lane_by[l];
                uint32_t cx0 = blks[bi].bx_mi * 4u, cy0 = blks[bi].by_mi * 4u;
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                uint32_t sub_idx = dy4 * 2u + dx4;
                const uint8_t *src_p = plane ? ws->src.v : ws->src.u;
                uint8_t *tr = plane ? ws->trial_v_recon[bi][mode] : ws->trial_u_recon[bi][mode];
                int16_t *lvls = (plane ? ws->trial_v_levels[bi][mode] : ws->trial_u_levels[bi][mode]) + sub_idx * 16u;
                uint8_t rec4[16];
                unpack_lane_4x4(out_tile, l, rec4, lvls);
                uint32_t b_sse = 0u;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        uint8_t rv = rec4[r * 4u + c];
                        tr[(dy + r) * 8u + dx + c] = rv;
                        if (sx + c < uv_w && sy + r < uv_h) {
                            int32_t diff = static_cast<int32_t>(src_p[(cy0 + dy + r) * 32u + cx0 + dx + c])
                                         - static_cast<int32_t>(rv);
                            b_sse += static_cast<uint32_t>(diff * diff);
                        }
                    }
                }
                uv_sse[bi][mode] += b_sse;
                uv_bits[bi][mode] += vp9enc_est_bits_4x4(lvls);
            }
            cb_pop_front(16, 1);
            lane = 0u; in_tile = nullptr;
        };

        for (uint32_t bi = 0u; bi < nblks; ++bi) {
            uint32_t cx0 = blks[bi].bx_mi * 4u, cy0 = blks[bi].by_mi * 4u;
            uint32_t cn4w = blks[bi].bw_mi, cn4h = blks[bi].bh_mi;
            for (uint32_t mode = 0u; mode < 3u; ++mode) {
                for (uint32_t plane = 0u; plane < 2u; ++plane) {
                    const uint8_t *src_p = plane ? ws->src.v : ws->src.u;
                    const uint8_t *abv_p = above ? (plane ? above->bottom_v : above->bottom_u) : nullptr;
                    const uint8_t *lft_p = left ? (plane ? left->right_v : left->right_u) : nullptr;
                    const uint8_t *rec_p = plane ? rec->recon_v : rec->recon_u;
                    uint8_t *tr = plane ? ws->trial_v_recon[bi][mode] : ws->trial_u_recon[bi][mode];
                    int16_t *tl = plane ? ws->trial_v_levels[bi][mode] : ws->trial_u_levels[bi][mode];
                    for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
                        if (d < dy4) continue;
                        uint32_t dx4 = d - dy4;
                        if (dx4 >= cn4w) continue;
                        uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                        uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                        uint32_t sub_idx = dy4 * 2u + dx4;
                        if ((sx >> 2) >= mi_cols || (sy >> 2) >= mi_rows) {
                            for (uint32_t k = 0u; k < 16u; ++k) tl[sub_idx * 16u + k] = 0;
                            continue;
                        }
                        if (lane == 32u) flush_chroma();
                        if (!in_tile) in_tile = produce_tile(0);
                        uint8_t top_e[4], left_e[4], src4[16], pred4[16];
                        int have_above = (sy > 0u), have_left = (sx > 0u);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (have_above) {
                                if (dy > 0u) top_e[k] = tr[(dy - 1u) * 8u + dx + k];
                                else if (cy0 > 0u) top_e[k] = rec_p[(cy0 - 1u) * 32u + cx0 + dx + k];
                                else top_e[k] = abv_p[cx0 + dx + k];
                            } else top_e[k] = 127u;
                            if (have_left) {
                                if (dx > 0u) left_e[k] = tr[(dy + k) * 8u + dx - 1u];
                                else if (cx0 > 0u) left_e[k] = rec_p[(cy0 + dy + k) * 32u + cx0 - 1u];
                                else left_e[k] = lft_p[cy0 + dy + k];
                            } else left_e[k] = 129u;
                        }
                        for (uint32_t r = 0u; r < 4u; ++r)
                            for (uint32_t c = 0u; c < 4u; ++c)
                                src4[r * 4u + c] = src_p[(cy0 + dy + r) * 32u + cx0 + dx + c];
                        vp9enc_predict_4x4(mode, have_above, have_left, top_e, left_e, pred4);
                        pack_lane_4x4(in_tile, lane, src4, pred4);
                        lane_bi[lane] = static_cast<uint8_t>(bi);
                        lane_mode[lane] = static_cast<uint8_t>(mode);
                        lane_plane[lane] = static_cast<uint8_t>(plane);
                        lane_bx[lane] = static_cast<uint8_t>(dx4);
                        lane_by[lane] = static_cast<uint8_t>(dy4);
                        ++lane;
                    }
                }
            }
        }
        flush_chroma();
    }

    for (uint32_t bi = 0u; bi < nblks; ++bi) {
        uint32_t best_uv_mode = 0u, best_uv_cost = ~0u;
        for (uint32_t m = 0u; m < 3u; ++m) {
            uint32_t cost = uv_sse[bi][m] + lambda * uv_bits[bi][m];
            if (cost < best_uv_cost) { best_uv_cost = cost; best_uv_mode = m; }
        }
        intra_total_cost[bi] = best_y_cost[bi] + best_uv_cost + (is_key ? 0u : 4u * lambda);

        uint32_t cx0 = blks[bi].bx_mi * 4u, cy0 = blks[bi].by_mi * 4u;
        uint32_t cn4w = blks[bi].bw_mi, cn4h = blks[bi].bh_mi;
        for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
            for (uint32_t dx4 = 0u; dx4 < cn4w; ++dx4) {
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                uint32_t sub_idx = dy4 * 2u + dx4;
                uint32_t dst_blk = ((cy0 + dy) >> 2) * 8u + ((cx0 + dx) >> 2);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    int16_t vu = ws->trial_u_levels[bi][best_uv_mode][sub_idx * 16u + k];
                    int16_t vv = ws->trial_v_levels[bi][best_uv_mode][sub_idx * 16u + k];
                    rec->levels_u[dst_blk * 16u + k] = vu;
                    rec->levels_v[dst_blk * 16u + k] = vv;
                    if (vu != 0 || vv != 0) any_nz[bi] = 1;
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        rec->recon_u[(cy0 + dy + r) * 32u + cx0 + dx + c] =
                            ws->trial_u_recon[bi][best_uv_mode][(dy + r) * 8u + dx + c];
                        rec->recon_v[(cy0 + dy + r) * 32u + cx0 + dx + c] =
                            ws->trial_v_recon[bi][best_uv_mode][(dy + r) * 8u + dx + c];
                    }
                }
            }
        }
        uint8_t skip_flag = any_nz[bi] ? 0u : 1u;
        uint32_t gx_mi = sb_x * 8u + blks[bi].bx_mi, gy_mi = sb_y * 8u + blks[bi].by_mi;
        for (uint32_t dy = 0u; dy < blks[bi].bh_mi && gy_mi + dy < mi_rows; ++dy) {
            for (uint32_t dx = 0u; dx < blks[bi].bw_mi && gx_mi + dx < mi_cols; ++dx) {
                uint32_t idx = (blks[bi].by_mi + dy) * 8u + (blks[bi].bx_mi + dx);
                rec->mi.mode[idx] = static_cast<uint8_t>(best_y_mode[bi]);
                rec->mi.ref[idx] = VP9_V2_REF_INTRA;
                rec->mi.mv_row[idx] = 0;
                rec->mi.mv_col[idx] = 0;
                rec->uv_mode[idx] = static_cast<uint8_t>(best_uv_mode);
                rec->skip[idx] = skip_flag;
            }
        }
    }
}

__attribute__((optimize("O2")))
static void eval_inter_block_sfpu(
    WorkerScratch *ws,
    const Vp9V5AboveData *above,
    const Vp9V5LeftData *left,
    const Vp9V5SbMiMeta *above_left_mi,
    const Vp9V5SbMiMeta *prev_mi,
    uint32_t use_prev_mvs, int allow_hp, int enable_subpel,
    uint32_t sb_x, uint32_t sb_y, const BlockDesc &blk,
    uint32_t width, uint32_t height, uint32_t base_q_idx,
    uint32_t best_total_cost, Vp9V5SbRecord *rec) {
    const uint32_t mi_cols = (width + 7u) >> 3, mi_rows = (height + 7u) >> 3;
    const uint32_t uv_w = (width + 1u) >> 1, uv_h = (height + 1u) >> 1;
    const uint32_t lambda = vp9enc_lambda(base_q_idx);

    const uint32_t lx0 = blk.bx_mi * 8u, ly0 = blk.by_mi * 8u;
    const uint32_t lw = blk.bw_mi * 8u, lh = blk.bh_mi * 8u;
    const uint32_t cx0 = blk.bx_mi * 4u, cy0 = blk.by_mi * 4u;
    const uint32_t cbw = blk.bw_mi * 4u, cbh = blk.bh_mi * 4u;
    const uint32_t n4w = blk.bw_mi * 2u, n4h = blk.bh_mi * 2u;
    const uint32_t cn4w = blk.bw_mi, cn4h = blk.bh_mi;

    Vp9V5Mv base_mv[2];
    vp9_v5_find_mv_candidates_sb(
        &rec->mi, above ? &above->mi : nullptr, left ? &left->mi : nullptr,
        above_left_mi, prev_mi, static_cast<int>(use_prev_mvs), allow_hp,
        mi_rows, mi_cols, sb_x, sb_y, blk.bx_mi, blk.by_mi, blk.bw_mi, blk.bh_mi, base_mv);

    int hp = allow_hp && vp9_v5_use_hp(base_mv[0]);
    Vp9V5Mv searched = vp9_v5_search_mv_win(
        ws->src.y, ws->ref_win.y, lx0, ly0, lw, lh, base_mv[0], base_q_idx, allow_hp, enable_subpel);

    struct InterCand { uint8_t mode; Vp9V5Mv mv; uint32_t syn_bits; };
    InterCand cands[3] = {
        { VP9_V2_ZEROMV,    {0, 0},     2u },
        { VP9_V2_NEARESTMV, base_mv[0], 2u },
        { VP9_V2_NEWMV,     searched,   4u + vp9_v5_mv_diff_cost(searched, base_mv[0], hp) },
    };

    bool win_inter = false;
    uint8_t win_mode = 0u;
    Vp9V5Mv win_mv = { 0, 0 };

    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci == 1u && base_mv[0].row == 0 && base_mv[0].col == 0) continue;
        if (ci == 2u && searched.row == base_mv[0].row && searched.col == base_mv[0].col) continue;

        Vp9V5Mv mv = cands[ci].mv;
        vp9_v5_mc_luma_win(ws->ref_win.y, lx0, ly0, lw, lh, mv, ws->inter_py);
        vp9_v5_mc_chroma_win(ws->ref_win.u, cx0, cy0, cbw, cbh, mv, ws->inter_pu);
        vp9_v5_mc_chroma_win(ws->ref_win.v, cx0, cy0, cbw, cbh, mv, ws->inter_pv);

        volatile int32_t *in_tile = produce_tile(0);
        uint32_t lane = 0u;
        uint8_t lane_pl[24], lane_bx[24], lane_by[24];

        for (uint32_t dy4 = 0u; dy4 < n4h; ++dy4) {
            for (uint32_t dx4 = 0u; dx4 < n4w; ++dx4) {
                uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                uint8_t src4[16], pred4[16];
                const uint8_t *sp = &ws->src.y[(ly0 + dy) * 64u + lx0 + dx];
                const uint8_t *pp = &ws->inter_py[dy * 16u + dx];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    src4[r * 4u + 0u] = sp[0]; src4[r * 4u + 1u] = sp[1];
                    src4[r * 4u + 2u] = sp[2]; src4[r * 4u + 3u] = sp[3];
                    pred4[r * 4u + 0u] = pp[0]; pred4[r * 4u + 1u] = pp[1];
                    pred4[r * 4u + 2u] = pp[2]; pred4[r * 4u + 3u] = pp[3];
                    sp += 64u; pp += 16u;
                }
                pack_lane_4x4(in_tile, lane, src4, pred4);
                lane_pl[lane] = 0u;
                lane_bx[lane] = static_cast<uint8_t>(dx4);
                lane_by[lane] = static_cast<uint8_t>(dy4);
                ++lane;
            }
        }
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            const uint8_t *src_p = pl ? ws->src.v : ws->src.u;
            const uint8_t *pred_p = pl ? ws->inter_pv : ws->inter_pu;
            for (uint32_t dy4 = 0u; dy4 < cn4h; ++dy4) {
                for (uint32_t dx4 = 0u; dx4 < cn4w; ++dx4) {
                    uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
                    uint8_t src4[16], pred4[16];
                    const uint8_t *sp = &src_p[(cy0 + dy) * 32u + cx0 + dx];
                    const uint8_t *pp = &pred_p[dy * 8u + dx];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        src4[r * 4u + 0u] = sp[0]; src4[r * 4u + 1u] = sp[1];
                        src4[r * 4u + 2u] = sp[2]; src4[r * 4u + 3u] = sp[3];
                        pred4[r * 4u + 0u] = pp[0]; pred4[r * 4u + 1u] = pp[1];
                        pred4[r * 4u + 2u] = pp[2]; pred4[r * 4u + 3u] = pp[3];
                        sp += 32u; pp += 8u;
                    }
                    pack_lane_4x4(in_tile, lane, src4, pred4);
                    lane_pl[lane] = static_cast<uint8_t>(pl + 1u);
                    lane_bx[lane] = static_cast<uint8_t>(dx4);
                    lane_by[lane] = static_cast<uint8_t>(dy4);
                    ++lane;
                }
            }
        }

        cb_push_back(0, 1);
        send_cmd(VP9_DCT_DCT);
        const auto *out_tile = consume_tile(16);

        uint32_t sse = 0u;
        uint32_t bits = cands[ci].syn_bits;

        for (uint32_t l = 0u; l < lane; ++l) {
            uint32_t pl = lane_pl[l], dx4 = lane_bx[l], dy4 = lane_by[l];
            uint32_t dx = dx4 * 4u, dy = dy4 * 4u;
            uint8_t rec4[16];
            if (pl == 0u) {
                uint32_t sub_idx = dy4 * 4u + dx4;
                int16_t *lvls = &ws->inter_ly[sub_idx * 16u];
                unpack_lane_4x4(out_tile, l, rec4, lvls);
                uint32_t sx = sb_x * 64u + lx0 + dx, sy = sb_y * 64u + ly0 + dy;
                const uint8_t *sp = &ws->src.y[(ly0 + dy) * 64u + lx0 + dx];
                uint8_t *rp = &ws->inter_ry[dy * 16u + dx];
                if (sx + 4u <= width && sy + 4u <= height) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint8_t rv = rec4[r * 4u + c];
                            rp[c] = rv;
                            int32_t diff = static_cast<int32_t>(sp[c]) - static_cast<int32_t>(rv);
                            sse += static_cast<uint32_t>(diff * diff);
                        }
                        sp += 64u; rp += 16u;
                    }
                } else {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint8_t rv = rec4[r * 4u + c];
                            rp[c] = rv;
                            if (sx + c < width && sy + r < height) {
                                int32_t diff = static_cast<int32_t>(sp[c]) - static_cast<int32_t>(rv);
                                sse += static_cast<uint32_t>(diff * diff);
                            }
                        }
                        sp += 64u; rp += 16u;
                    }
                }
                bits += vp9enc_est_bits_4x4(lvls);
            } else {
                uint32_t sub_idx = dy4 * 2u + dx4;
                int16_t *lvls = (pl == 1u ? ws->inter_lu : ws->inter_lv) + sub_idx * 16u;
                unpack_lane_4x4(out_tile, l, rec4, lvls);
                uint32_t sx = sb_x * 32u + cx0 + dx, sy = sb_y * 32u + cy0 + dy;
                const uint8_t *sp = &(pl == 1u ? ws->src.u : ws->src.v)[(cy0 + dy) * 32u + cx0 + dx];
                uint8_t *rp = &(pl == 1u ? ws->inter_ru : ws->inter_rv)[dy * 8u + dx];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        uint8_t rv = rec4[r * 4u + c];
                        rp[c] = rv;
                        if (sx + c < uv_w && sy + r < uv_h) {
                            int32_t diff = static_cast<int32_t>(sp[c]) - static_cast<int32_t>(rv);
                            sse += static_cast<uint32_t>(diff * diff);
                        }
                    }
                    sp += 32u; rp += 8u;
                }
                bits += vp9enc_est_bits_4x4(lvls);
            }
        }
        cb_pop_front(16, 1);

        uint32_t cost = sse + lambda * bits;
        if (cost < best_total_cost) {
            best_total_cost = cost; win_inter = true; win_mode = cands[ci].mode; win_mv = mv;
            for (uint32_t i = 0u; i < 256u; ++i) { ws->win_ry[i] = ws->inter_ry[i]; ws->win_ly[i] = ws->inter_ly[i]; }
            for (uint32_t i = 0u; i < 64u; ++i) {
                ws->win_ru[i] = ws->inter_ru[i]; ws->win_rv[i] = ws->inter_rv[i];
                ws->win_lu[i] = ws->inter_lu[i]; ws->win_lv[i] = ws->inter_lv[i];
            }
        }
    }

    if (!win_inter) return;

    int any_nz = 0;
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
            for (uint32_t r = 0u; r < 4u; ++r)
                for (uint32_t c = 0u; c < 4u; ++c)
                    rec->recon_y[(ly0 + dy + r) * 64u + lx0 + dx + c] = ws->win_ry[(dy + r) * 16u + dx + c];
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
            for (uint32_t r = 0u; r < 4u; ++r)
                for (uint32_t c = 0u; c < 4u; ++c) {
                    rec->recon_u[(cy0 + dy + r) * 32u + cx0 + dx + c] = ws->win_ru[(dy + r) * 8u + dx + c];
                    rec->recon_v[(cy0 + dy + r) * 32u + cx0 + dx + c] = ws->win_rv[(dy + r) * 8u + dx + c];
                }
        }
    }

    uint8_t skip_flag = any_nz ? 0u : 1u;
    uint32_t gx_mi = sb_x * 8u + blk.bx_mi, gy_mi = sb_y * 8u + blk.by_mi;
    for (uint32_t dy = 0u; dy < blk.bh_mi && gy_mi + dy < mi_rows; ++dy) {
        for (uint32_t dx = 0u; dx < blk.bw_mi && gx_mi + dx < mi_cols; ++dx) {
            uint32_t idx = (blk.by_mi + dy) * 8u + (blk.bx_mi + dx);
            rec->mi.mode[idx] = win_mode;
            rec->mi.ref[idx] = VP9_V2_REF_LAST;
            rec->mi.mv_row[idx] = win_mv.row;
            rec->mi.mv_col[idx] = win_mv.col;
            rec->skip[idx] = skip_flag;
        }
    }
}

/* ---------------- Phase B: V4 Parallel WPP Loop Filter + 19-Core 64-bit SSE ---------------- */
template <class SrcAcc, class PicAcc>
__attribute__((optimize("O2")))
static uint64_t compute_slice_sse_dram(
    const SrcAcc &src_acc, const PicAcc &pic_acc,
    uint32_t width, uint32_t height,
    uint32_t slice_idx, uint32_t slice_count, LoopScratch *ls) {
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1, ch = (height + 1u) >> 1;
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
                uint32_t x = 0u;
                for (; x + 4u <= pw; x += 4u) {
                    int32_t d0 = static_cast<int32_t>(a[x + 0u]) - static_cast<int32_t>(b[x + 0u]);
                    int32_t d1 = static_cast<int32_t>(a[x + 1u]) - static_cast<int32_t>(b[x + 1u]);
                    int32_t d2 = static_cast<int32_t>(a[x + 2u]) - static_cast<int32_t>(b[x + 2u]);
                    int32_t d3 = static_cast<int32_t>(a[x + 3u]) - static_cast<int32_t>(b[x + 3u]);
                    row_sse += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
                }
                for (; x < pw; ++x) {
                    int32_t d = static_cast<int32_t>(a[x]) - static_cast<int32_t>(b[x]);
                    row_sse += static_cast<uint32_t>(d * d);
                }
                sse += row_sse;
            }
        }
    }
    return sse;
}

/* Filter assigned SB rows of unfilt -> cand using 2-SB WPP wavefront across parallel workers.
 * All Y/U/V planes of SB (sbx, sby) are filtered per SB after waiting on (dep_sbx, sby-1).
 */
template <class RecAcc, class UnfiltAcc, class CandAcc>
__attribute__((optimize("O2")))
static bool filter_rows_wpp_dram(
    const RecAcc &rec_acc, const UnfiltAcc &unfilt_acc, const CandAcc &cand_acc,
    uint32_t width, uint32_t height, uint32_t level, uint32_t tag,
    uint32_t sync_off, uint32_t slice_idx, uint32_t slice_count,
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

            if (sby > 0u && half == 0u) {
                uint32_t dep_sbx = min_u32((sbx | 1u) + 1u, sb_cols - 1u);
                uint32_t dep_off = ((sby - 1u) * sb_cols + dep_sbx) * SB_SLOT_BYTES + sync_off;
                if (!wait_dram_tag(rec_acc, dep_off, tag, ls->ready_line, frame_start, wait_unit)) {
                    return false;
                }
            }

            /* ---- Read SB metadata + Luma Y ---- */
            read_dram_bytes(rec_acc, sb_off + 256u, ls->mi_ref, 64u);
            read_dram_bytes(rec_acc, sb_off + 640u, ls->mi_skip, 64u);
            for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                uint32_t py = sby * 64u + y;
                read_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, ls->dma_y[y], DMA_ALIGN);
            }
            if (sby > 0u) {
                for (uint32_t y = 0u; y < 4u; ++y) {
                    uint32_t py = sby * 64u - 4u + y;
                    read_dram_bytes(cand_acc, py * y_stride + sbx * 64u, ls->top_y[y], DMA_ALIGN);
                }
            }
            if (half == 0u) {
                for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                    uint32_t py = sby * 32u + y;
                    read_dram_bytes(unfilt_acc, u_off + py * uv_stride + pair_col, ls->strip_u[y], DMA_ALIGN);
                    read_dram_bytes(unfilt_acc, v_off + py * uv_stride + pair_col, ls->strip_v[y], DMA_ALIGN);
                }
                if (sby > 0u) {
                    for (uint32_t y = 0u; y < 4u; ++y) {
                        uint32_t py = sby * 32u - 4u + y;
                        read_dram_bytes(cand_acc, u_off + py * uv_stride + pair_col, ls->top_pair_u[y], DMA_ALIGN);
                        read_dram_bytes(cand_acc, v_off + py * uv_stride + pair_col, ls->top_pair_v[y], DMA_ALIGN);
                    }
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            for (uint32_t i = 0u; i < 64u; ++i) {
                ls->skip_inter[i] = (ls->mi_ref[i] != VP9_V2_REF_INTRA && ls->mi_skip[i] != 0u) ? 1u : 0u;
            }

            /* ---- Plane 0: Luma Y ---- */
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
                    write_dram_bytes(cand_acc, py * y_stride + sbx * 64u, ls->top_y[y], DMA_ALIGN);
                }
            }
            if (sbx > 0u) {
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    ls->prev_y[y][61] = ls->tile[4u + y][1];
                    ls->prev_y[y][62] = ls->tile[4u + y][2];
                    ls->prev_y[y][63] = ls->tile[4u + y][3];
                    uint32_t py = sby * 64u + y;
                    write_dram_bytes(cand_acc, py * y_stride + (sbx - 1u) * 64u, ls->prev_y[y], DMA_ALIGN);
                }
            }
            noc_async_write_barrier();

            for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                auto *dst = reinterpret_cast<uint32_t *>(ls->prev_y[y]);
                const auto *src = reinterpret_cast<const uint32_t *>(&ls->tile[4u + y][4]);
                for (uint32_t w = 0u; w < 16u; ++w) dst[w] = src[w];
            }
            if (sbx + 1u == sb_cols) {
                for (uint32_t y = 0u; y < y_rows_vis; ++y) {
                    uint32_t py = sby * 64u + y;
                    write_dram_bytes(cand_acc, py * y_stride + sbx * 64u, ls->prev_y[y], DMA_ALIGN);
                }
                noc_async_write_barrier();
            }

            /* ---- Planes 1 & 2: Chroma U & V ---- */
            for (uint32_t pl = 0u; pl < 2u; ++pl) {
                const uint32_t p_off = pl ? v_off : u_off;
                auto &strip = pl ? ls->strip_v : ls->strip_u;
                auto &top_pair = pl ? ls->top_pair_v : ls->top_pair_u;
                auto &even_c = pl ? ls->even_v : ls->even_u;
                auto &odd_c = pl ? ls->odd_v : ls->odd_u;

                for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                    for (uint32_t x = 0u; x < 32u; ++x) ls->tile[4u + y][4u + x] = strip[y][half * 32u + x];
                }
                if (sby > 0u) {
                    for (uint32_t y = 0u; y < 4u; ++y) {
                        for (uint32_t x = 0u; x < 32u; ++x) ls->tile[y][4u + x] = top_pair[y][half * 32u + x];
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
                        for (uint32_t x = 0u; x < 32u; ++x) top_pair[y][half * 32u + x] = ls->tile[y][4u + x];
                    }
                    if (half == 1u || sbx + 1u == sb_cols) {
                        for (uint32_t y = 1u; y < 4u; ++y) {
                            uint32_t py = sby * 32u - 4u + y;
                            write_dram_bytes(cand_acc, p_off + py * uv_stride + pair_col, top_pair[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                }

                if (half == 1u) {
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        even_c[y][29] = ls->tile[4u + y][1];
                        even_c[y][30] = ls->tile[4u + y][2];
                        even_c[y][31] = ls->tile[4u + y][3];
                        for (uint32_t x = 0u; x < 32u; ++x) odd_c[y][x] = ls->tile[4u + y][4u + x];
                    }
                    if (sbx + 1u == sb_cols) {
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            for (uint32_t x = 0u; x < 32u; ++x) { ls->dma_y[y][x] = even_c[y][x]; ls->dma_y[y][32u + x] = odd_c[y][x]; }
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(cand_acc, p_off + py * uv_stride + pair_col, ls->dma_y[y], DMA_ALIGN);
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
                            for (uint32_t x = 0u; x < 32u; ++x) {
                                ls->dma_y[y][x] = even_c[y][x];
                                ls->dma_y[y][32u + x] = odd_c[y][x];
                            }
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(cand_acc, p_off + py * uv_stride + prev_pair_col, ls->dma_y[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                    for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                        for (uint32_t x = 0u; x < 32u; ++x) even_c[y][x] = ls->tile[4u + y][4u + x];
                    }
                    if (sbx + 1u == sb_cols) {
                        for (uint32_t y = 0u; y < c_rows_vis; ++y) {
                            for (uint32_t x = 0u; x < 32u; ++x) { ls->dma_y[y][x] = even_c[y][x]; ls->dma_y[y][32u + x] = 0u; }
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(cand_acc, p_off + py * uv_stride + pair_col, ls->dma_y[y], DMA_ALIGN);
                        }
                        noc_async_write_barrier();
                    }
                }
            }

            /* Signal SB (sbx, sby) LF completion in page 19 of records[sb_idx]. */
            ls->hs_line[0] = tag;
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

    const auto src_acc = TensorAccessor(TensorAccessorArgs<13>(),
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
    const auto cand1_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(10)>(),
                                          get_arg_val<uint32_t>(ARG_CAND1_ADDR), PAGE_BYTES);
    const auto cand2_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(11)>(),
                                          get_arg_val<uint32_t>(ARG_CAND2_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(12)>(),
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

    uint32_t wf_idx = 0u;
    const uint32_t num_diags = sb_cols + sb_rows - 1u;
    for (uint32_t d = 0u; d < num_diags; ++d) {
        uint32_t y_lo = (d >= sb_cols) ? (d - sb_cols + 1u) : 0u;
        uint32_t y_hi = (d < sb_rows) ? d : (sb_rows - 1u);
        for (uint32_t sby = y_lo; sby <= y_hi; ++sby) {
            uint32_t sbx = d - sby;
            uint32_t my_wf = wf_idx++;
            if ((my_wf % num_workers) != rank) continue;

            if (!timed_out && sby > 0u) {
                uint32_t abv_idx = (sby - 1u) * sb_cols + sbx;
                if (!wait_sb_ready(rec_acc, abv_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true;
                    timeout_site = SITE_WORKER_ABOVE;
                }
            }
            if (!timed_out && sbx > 0u) {
                uint32_t lft_idx = sby * sb_cols + (sbx - 1u);
                if (!wait_sb_ready(rec_acc, lft_idx, tag, ws->ready_line, frame_start, wait_unit)) {
                    timed_out = true;
                    timeout_site = SITE_WORKER_LEFT;
                }
            }
            if (!timed_out && (sby > 0u || sbx > 0u)) {
                if (sby > 0u) {
                    uint32_t abv_off = ((sby - 1u) * sb_cols + sbx) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, abv_off + 64u, &ws->above, sizeof(Vp9V5AboveData));
                }
                if (sbx > 0u) {
                    uint32_t lft_off = (sby * sb_cols + (sbx - 1u)) * SB_SLOT_BYTES;
                    read_dram_bytes(rec_acc, lft_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, right_y)),
                                    ws->left.right_y, 128u);
                    read_dram_bytes(rec_acc, lft_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, mi)),
                                    &ws->left.mi, sizeof(Vp9V5SbMiMeta));
                }
                if (sby > 0u && sbx > 0u) {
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
            const Vp9V5LeftData *lft_p = sbx ? &ws->left : nullptr;
            const Vp9V5SbMiMeta *al_p = (sby && sbx) ? &ws->above_left_mi : nullptr;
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
                                uint32_t intra_cost[4];
                                encode_intra_batch_sfpu(ws, abv_p, lft_p, sbx, sby, &b8, 1u,
                                                        width, height, base_q, is_key, rec, intra_cost);
                                if (!is_key) {
                                    eval_inter_block_sfpu(ws, abv_p, lft_p, al_p, pm_p, use_prev_mvs, allow_hp, enable_subpel,
                                                          sbx, sby, b8, width, height, base_q, intra_cost[0], rec);
                                }
                            }
                        }
                    }
                }
                if (nfull > 0u) {
                    uint32_t intra_cost[4];
                    encode_intra_batch_sfpu(ws, abv_p, lft_p, sbx, sby, full_batch, nfull,
                                            width, height, base_q, is_key, rec, intra_cost);
                    if (!is_key) {
                        for (uint32_t bi = 0u; bi < nfull; ++bi) {
                            eval_inter_block_sfpu(ws, abv_p, lft_p, al_p, pm_p, use_prev_mvs, allow_hp, enable_subpel,
                                                  sbx, sby, full_batch[bi], width, height, base_q, intra_cost[bi], rec);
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
            cb_push_back(8, 1);
        }
    }

    send_cmd(0xffffffffu);

    /* ---- Phase B: 19-Core Parallel WPP In-Loop Filter + 19-Core SSE + Parallel Copy ---- */
    auto *ls = reinterpret_cast<LoopScratch *>(ws);
    if (!timed_out) {
        /* Bottom-right corner SB (sb_cols-1, sb_rows-1) is a DAG sink for every SB in Phase A. */
        if (!wait_sb_ready(rec_acc, total_sbs - 1u, tag, ls->ready_line, frame_start, wait_unit)) {
            timed_out = true;
            timeout_site = SITE_LF_ALL_SBS;
        }
    }

    unsigned cands[3] = { 0u, 0u, 0u };
    unsigned ncands = enable_lf ? vp9_v5_candidate_levels(base_q, cands) : 1u;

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
        const uint32_t max_c1 = (ncands == 3u) ? 9u : (num_workers - 1u);
        const uint32_t n1 = min_u32(sb_rows, max_c1);
        const uint32_t n2 = (ncands == 3u) ? min_u32(sb_rows, 9u) : 0u;
        const uint32_t n0 = num_workers - n1 - n2; /* Always >= 1 (19 - 9 - 9 = 1) */

        uint64_t sse0 = 0ULL, sse1 = 0ULL, sse2 = 0ULL;
        if (!timed_out) {
            if (rank < n1) {
                if (!filter_rows_wpp_dram(rec_acc, unfilt_acc, cand1_acc, width, height,
                                          cands[1], tag, LF_SYNC_OFFSET, rank, n1,
                                          frame_start, wait_unit, ls)) {
                    timed_out = true;
                    timeout_site = SITE_LF_ROW;
                }
            } else if (rank < n1 + n2) {
                if (!filter_rows_wpp_dram(rec_acc, unfilt_acc, cand2_acc, width, height,
                                          cands[2], tag, LF_SYNC_OFFSET + 64u, rank - n1, n2,
                                          frame_start, wait_unit, ls)) {
                    timed_out = true;
                    timeout_site = SITE_LF_ROW;
                }
            } else {
                sse0 = compute_slice_sse_dram(src_acc, unfilt_acc, width, height,
                                              rank - n1 - n2, n0, ls);
            }
        }

        if (!timed_out) {
            const uint32_t sink_off = (total_sbs - 1u) * SB_SLOT_BYTES;
            if (!wait_dram_tag(rec_acc, sink_off + LF_SYNC_OFFSET, tag, ls->ready_line, frame_start, wait_unit)) {
                timed_out = true;
                timeout_site = SITE_LF_CAND;
            }
            if (!timed_out && ncands == 3u) {
                if (!wait_dram_tag(rec_acc, sink_off + LF_SYNC_OFFSET + 64u, tag, ls->ready_line, frame_start, wait_unit)) {
                    timed_out = true;
                    timeout_site = SITE_LF_CAND;
                }
            }
        }

        if (!timed_out) {
            sse1 = compute_slice_sse_dram(src_acc, cand1_acc, width, height, rank, num_workers, ls);
            if (ncands == 3u) {
                sse2 = compute_slice_sse_dram(src_acc, cand2_acc, width, height, rank, num_workers, ls);
            }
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
                        timed_out = true;
                        timeout_site = SITE_LF_SSE;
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
        const uint32_t cw = (width + 1u) >> 1, ch = (height + 1u) >> 1;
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

static void run_bool_reader() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t use_prev_mvs = get_arg_val<uint32_t>(ARG_USE_PREV_MVS);

    const uint32_t sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    const uint32_t sb_rows = (((height + 7u) >> 3) + 7u) >> 3;
    const uint32_t total_sbs = sb_cols * sb_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto prev_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(7)>(),
                                            get_arg_val<uint32_t>(ARG_PREV_MI_ADDR), PAGE_BYTES);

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
        auto *rec = reinterpret_cast<Vp9V5SbRecord *>(dst);
        if (timed_out) {
            rec->ready = STATUS_TIMEOUT;
            rec->pad_hdr[0] = SITE_BOOL_SB;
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
        cb_push_back(8, 1);
    }
}

}  // namespace

void kernel_main() {
    if (get_arg_val<uint32_t>(ARG_RANK) < get_arg_val<uint32_t>(ARG_NUM_WORKERS)) {
        run_worker_reader();
    } else {
        run_bool_reader();
    }
}
