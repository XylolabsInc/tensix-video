// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* AV1 Main 8-bit multi-core writer kernel (parallel entropy coding and persistent CDFs). */
#include <cstdint>
#include <cstddef>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

#ifdef AV1ENC_ROLE_EC
#define AV1ENC_NO_MC_ME
#else
#pragma GCC optimize("Os")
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
struct alignas(64) WorkerWriterScratch {
    alignas(64) uint8_t prev_u[1024];
    alignas(64) uint8_t prev_v[1024];
    alignas(64) uint8_t strip_u[32][64];
    alignas(64) uint8_t strip_v[32][64];
    alignas(64) uint8_t sy[256];
};
static_assert(sizeof(WorkerWriterScratch) <= 32768u, "WorkerWriterScratch exceeds CB 10 (32 KiB)");

static __attribute__((noinline, optimize("Os"))) void run_brisc_pre_me(
    Av1MeHandoff *me, uint32_t sb_seq, WorkerWriterScratch *ws)
{
    if (me->cancel_seq == sb_seq) {
        me->ack_seq = sb_seq;
        fence_memory();
        return;
    }
    const auto *src_y = reinterpret_cast<const uint8_t *>(me->src_y_addr);
    const auto *ref_y = reinterpret_cast<const uint8_t *>(me->ref_y_addr);
    const int tr1 = me->tr1, tc1 = me->tc1, sby = me->sby, sbx = me->sbx;
    const uint32_t ac_q = me->ac_q, lambda = me->lambda;
    const int allow_hp = me->allow_hp, enable_subpel = me->enable_subpel;

    if (sby * 64 + 64 <= tr1 * 4 && sbx * 64 + 64 <= tc1 * 4 &&
        av1_sse_zero_rect(src_y, ref_y, 0, 0, 64) <= lambda * 200u) {
        for (unsigned i = 0u; i < 16u; ++i) me->blk_valid[i] = 0u;
        fence_memory();
        for (unsigned i = 0u; i < 16u; ++i) me->blk_tok[i] = sb_seq;
        fence_memory();
        me->ack_seq = sb_seq;
        fence_memory();
        return;
    }

    uint32_t valid_mask = 0u;
    for (int qy = 0; qy < 2; ++qy) {
        for (int qx = 0; qx < 2; ++qx) {
            int y32 = sby * 64 + qy * 32, x32 = sbx * 64 + qx * 32;
            bool skip32 = (y32 >= tr1 * 4 || x32 >= tc1 * 4) ||
                          (y32 + 32 <= tr1 * 4 && x32 + 32 <= tc1 * 4 &&
                           av1_sse_zero_rect(src_y, ref_y, qx * 32, qy * 32, 32) <= lambda * 60u);
            for (int hy = 0; hy < 2; ++hy) {
                for (int hx = 0; hx < 2; ++hx) {
                    int br = qy * 2 + hy, bc = qx * 2 + hx;
                    unsigned idx = static_cast<unsigned>(br * 4 + bc);
                    invalidate_l1_cache();
                    if (me->cancel_seq == sb_seq) {
                        fence_memory();
                        me->ack_seq = sb_seq;
                        fence_memory();
                        return;
                    }
                    if (skip32 || sby * 64 + br * 16 >= tr1 * 4 || sbx * 64 + bc * 16 >= tc1 * 4) {
                        me->blk_valid[idx] = 0u;
                        fence_memory();
                        me->blk_tok[idx] = sb_seq;
                        continue;
                    }
                    int lx0 = bc * 16, ly0 = br * 16;
                    if (av1_sse_zero_rect(src_y, ref_y, lx0, ly0, 16) <= lambda * 75u) {
                        me->blk_valid[idx] = 0u;
                        fence_memory();
                        me->blk_tok[idx] = sb_seq;
                        continue;
                    }
                    for (int r = 0; r < 16; ++r) memcpy(ws->sy + r * 16, src_y + (ly0 + r) * 64 + lx0, 16u);
                    Av1V3Mv seed = {0, 0};
                    if (bc > 0 && ((valid_mask >> (idx - 1u)) & 1u)) seed = me->mv[idx - 1u];
                    else if (br > 0 && ((valid_mask >> (idx - 4u)) & 1u)) seed = me->mv[idx - 4u];
                    me->mv[idx] = av1v3_search_mv_win(ws->sy, 16, ref_y, lx0, ly0, seed, ac_q,
                                                      allow_hp, enable_subpel, nullptr);
                    me->blk_valid[idx] = 1u;
                    valid_mask |= (1u << idx);
                    fence_memory();
                    me->blk_tok[idx] = sb_seq;
                }
            }
        }
    }
    fence_memory();
    me->ack_seq = sb_seq;
    fence_memory();
}

static void run_worker_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t is_inter = get_arg_val<uint32_t>(ARG_IS_INTER);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);

    cb_reserve_back(10, 1);
    auto *ws = reinterpret_cast<WorkerWriterScratch *>(get_write_ptr(10));
    cb_wait_front(9, 1);
    invalidate_l1_cache();
    auto *me = reinterpret_cast<Av1MeHandoff *>(get_read_ptr(9));
    cb_pop_front(9, 1);

    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t t_rows = av1enc_tile_rows(sb_rows);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;
    const uint32_t th_sb = (sb_rows + t_rows - 1u) / t_rows;
    const uint32_t slope = is_inter ? 2u : 1u;
    const uint32_t max_d = (tw_sb - 1u) + slope * (th_sb - 1u);
    uint32_t wf_idx = 0u;

    for (uint32_t d = 0u; d <= max_d; ++d) {
        for (uint32_t tr = 0u; tr < t_rows; ++tr) {
            uint32_t sy0 = tr * th_sb;
            uint32_t sy1 = min_u32(sy0 + th_sb, sb_rows);
            uint32_t th = sy1 - sy0;
            for (uint32_t tc = 0u; tc < t_cols; ++tc) {
                uint32_t sx0 = tc * tw_sb;
                uint32_t sx1 = min_u32(sx0 + tw_sb, sb_cols);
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
                    uint32_t sby = sy0 + ly;
                    uint32_t sbx = sx0 + lx;
                    uint32_t my_wf = wf_idx++;
                    if ((my_wf % num_workers) != rank) continue;

                    const uint32_t sb_idx = sby * sb_cols + sbx;
                    if (is_inter) {
                        const uint32_t sb_seq = (tag << 12) | (sb_idx + 1u);
                        bool got_req = false;
                        for (;;) {
                            invalidate_l1_cache();
                            if (me->req_seq == sb_seq) { got_req = true; break; }
                            if (cb_pages_available_at_front(8, 1)) break;
                            asm volatile("nop");
                        }
                        if (got_req) {
                            invalidate_l1_cache();
                            run_brisc_pre_me(me, sb_seq, ws);
                        }
                    }

                    cb_wait_front(8, 1);
                    invalidate_l1_cache();
                    uint32_t src_addr = get_read_ptr(8);
                    auto *rec = reinterpret_cast<Av1V3SbRecord *>(src_addr);

                    if (rec->ready == STATUS_TIMEOUT) {
                        cb_pop_front(8, 1);
                        continue;
                    }

                    const uint32_t base_page = sb_idx * SB_SLOT_PAGES;
                    rec->ready = 0u;
                    fence_memory();
                    for (uint32_t p = 0u; p < SB_DATA_PAGES; ++p) {
                        noc_async_write_page(base_page + p, rec_acc, src_addr + p * PAGE_BYTES);
                    }

                    for (uint32_t y = 0u; y < 64u && sby * 64u + y < height; ++y) {
                        uint32_t py = sby * 64u + y;
                        write_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, &rec->recon_y[y * 64u], DMA_ALIGN);
                    }

                    uint32_t half = sbx & 1u;
                    if (half == 1u && sbx > sx0) {
                        uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                        read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_u)),
                                        ws->prev_u, sizeof(ws->prev_u));
                        read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_v)),
                                        ws->prev_v, sizeof(ws->prev_v));
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        uint32_t col_off = (sbx & ~1u) * 32u;
                        for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                            const auto *pu0 = reinterpret_cast<const uint32_t *>(&ws->prev_u[y * 32u]);
                            const auto *pu1 = reinterpret_cast<const uint32_t *>(&rec->recon_u[y * 32u]);
                            const auto *pv0 = reinterpret_cast<const uint32_t *>(&ws->prev_v[y * 32u]);
                            const auto *pv1 = reinterpret_cast<const uint32_t *>(&rec->recon_v[y * 32u]);
                            auto *du = reinterpret_cast<uint32_t *>(ws->strip_u[y]);
                            auto *dv = reinterpret_cast<uint32_t *>(ws->strip_v[y]);
                            for (uint32_t w = 0u; w < 8u; ++w) {
                                du[w] = pu0[w]; du[8u + w] = pu1[w];
                                dv[w] = pv0[w]; dv[8u + w] = pv1[w];
                            }
                            fence_memory();
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                            write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                        }
                    } else if (half == 0u && sbx + 1u == sb_cols) {
                        uint32_t col_off = sbx * 32u;
                        for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                            const auto *pu0 = reinterpret_cast<const uint32_t *>(&rec->recon_u[y * 32u]);
                            const auto *pv0 = reinterpret_cast<const uint32_t *>(&rec->recon_v[y * 32u]);
                            auto *du = reinterpret_cast<uint32_t *>(ws->strip_u[y]);
                            auto *dv = reinterpret_cast<uint32_t *>(ws->strip_v[y]);
                            for (uint32_t w = 0u; w < 8u; ++w) {
                                du[w] = pu0[w]; du[8u + w] = 0u;
                                dv[w] = pv0[w]; dv[8u + w] = 0u;
                            }
                            fence_memory();
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                            write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                        }
                    }
                    noc_async_write_barrier();

                    rec->ready = tag;
                    fence_memory();
                    write_dram_bytes(rec_acc, sb_idx * SB_SLOT_BYTES, rec, DMA_ALIGN);
                    noc_async_write_barrier();

                    cb_pop_front(8, 1);
                }
            }
        }
    }
}
#endif /* AV1ENC_ROLE_WORKER */

#ifdef AV1ENC_ROLE_EC
struct alignas(64) EcWriterScratch {
    Av1V3TileCtx tctx;
    alignas(64) Av1V3CdfState cstate;
    alignas(64) Av1V3Cdf saved_cdf;
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hdr_line[16];
    alignas(64) Av1RateControl rc;
    alignas(64) uint8_t out_page[PAGE_BYTES];
    alignas(64) uint8_t read_chunk[PAGE_BYTES];
    alignas(64) uint32_t completion[PAGE_BYTES / sizeof(uint32_t)];
    alignas(64) uint8_t fhdr[64];
    alignas(64) uint8_t prefix[64];
};
static_assert(sizeof(EcWriterScratch) <= 32768u, "EcWriterScratch exceeds CB 10 (32 KiB)");
static_assert(sizeof(Av1V3CdfState) == CDF_PAGES * PAGE_BYTES, "Av1V3CdfState must equal 6 pages");

template <class Access>
struct DramByteSink {
    const Access *acc;
    uint8_t *page;
    uint32_t cap;
    uint32_t bytes;
    bool overflow;
};

template <class Access>
static inline void dram_sink_put(DramByteSink<Access> *s, uint8_t b) {
    if (s->bytes >= s->cap) { s->overflow = true; return; }
    uint32_t off = s->bytes % PAGE_BYTES;
    s->page[off] = b;
    s->bytes++;
    if (off + 1u == PAGE_BYTES) {
        fence_memory();
        noc_async_write_page((s->bytes - 1u) / PAGE_BYTES, *s->acc, l1_addr(s->page));
        noc_async_write_barrier();
    }
}

static void run_ec_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t is_inter = get_arg_val<uint32_t>(ARG_IS_INTER);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t num_ec = get_arg_val<uint32_t>(ARG_NUM_EC);
    const uint32_t output_pages = get_arg_val<uint32_t>(ARG_OUTPUT_PAGES);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);
    const uint32_t fps_num = get_arg_val<uint32_t>(ARG_FPS_NUM);
    const uint32_t fps_den = get_arg_val<uint32_t>(ARG_FPS_DEN);
    const uint32_t frame_tag = get_arg_val<uint32_t>(ARG_FRAME_TAG);
    const uint32_t allow_hp = (flags & FLAG_ALLOW_HP) ? 1u : 0u;
    const uint32_t ec_rank = rank - num_workers;

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t t_rows = av1enc_tile_rows(sb_rows);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;
    const uint32_t th_sb = (sb_rows + t_rows - 1u) / t_rows;
    const uint32_t num_tiles = t_cols * t_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto out_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_OUTPUT_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_OUTPUT_ADDR), PAGE_BYTES);
    const auto done_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_COMPLETION_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_COMPLETION_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RC_ARGS)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);
    const auto tile_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_TILE_STAGE_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_TILE_STAGE_ADDR), PAGE_BYTES);
    const auto cdf_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_CDF_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_CDF_ADDR), PAGE_BYTES);

    const uint32_t frame_start = wall_units();

    cb_reserve_back(10, 1);
    auto *bs = reinterpret_cast<EcWriterScratch *>(get_write_ptr(10));
    cb_reserve_back(11, 1);
    auto *tile_buf = reinterpret_cast<uint8_t *>(get_write_ptr(11));

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Av1RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = bs->rc.cur_qindex;
    } else {
        av1enc_rc_init(&bs->rc, base_q);
    }

    /* Load previous frame's persisted CDFs (read-only during tile loop; EC0 updates after all tiles finish). */
    const Av1V3Cdf *init_cdf = nullptr;
    if (is_inter) {
        for (uint32_t p = 0u; p < CDF_PAGES; ++p) {
            noc_async_read_page(p, cdf_acc, l1_addr(&bs->cstate) + p * PAGE_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (bs->cstate.valid) init_cdf = &bs->cstate.cdf;
    }

    for (uint32_t tidx = ec_rank; tidx < num_tiles; tidx += num_ec) {
        uint32_t tr = tidx / t_cols;
        uint32_t tc = tidx % t_cols;
        uint32_t sy0 = tr * th_sb, sy1 = min_u32(sy0 + th_sb, sb_rows);
        uint32_t sx0 = tc * tw_sb, sx1 = min_u32(sx0 + tw_sb, sb_cols);

        av1v3_tile_init(&bs->tctx, tile_buf, EC_BODY_BYTES, width, height, base_q,
                        static_cast<int>(is_inter), static_cast<int>(allow_hp),
                        static_cast<int>(sy0), static_cast<int>(sy1),
                        static_cast<int>(sx0), static_cast<int>(sx1), init_cdf);

        uint32_t t_status = STATUS_OK;
        uint32_t t_site = SITE_NONE;
        for (uint32_t sby = sy0; sby < sy1; ++sby) {
            for (uint32_t sbx = sx0; sbx < sx1; ++sbx) {
                cb_wait_front(8, 1);
                invalidate_l1_cache();
                const auto *rec = reinterpret_cast<const Av1V3SbRecord *>(get_read_ptr(8));
                if (rec->ready == STATUS_TIMEOUT) {
                    if (t_status == STATUS_OK) { t_status = STATUS_TIMEOUT; t_site = rec->pad_hdr[0]; }
                } else if (t_status == STATUS_OK) {
                    av1v3_tile_write_sb(&bs->tctx, rec, static_cast<int>(sby), static_cast<int>(sbx));
                }
                cb_pop_front(8, 1);
            }
        }

        uint32_t tile_bytes = 0u;
        if (t_status == STATUS_OK) {
            tile_bytes = av1_ec_finish(&bs->tctx.enc);
            if (bs->tctx.enc.overflow || tile_bytes > (TILE_STAGE_BYTES - DMA_ALIGN)) {
                t_status = STATUS_NEED_CAPACITY;
            }
        }

        /* Context update tile (tid == 0) saves its post-tile CDFs in CB 10 (zero stack!). */
        if (tidx == 0u && t_status == STATUS_OK) {
            bs->saved_cdf = bs->tctx.cdf;
        }

        uint32_t slot_off = tidx * TILE_STAGE_BYTES;
        if (t_status == STATUS_OK && tile_bytes > 0u) {
            uint32_t wr_len = align_up(tile_bytes, DMA_ALIGN);
            fence_memory();
            write_dram_bytes(tile_acc, slot_off + DMA_ALIGN, tile_buf, wr_len);
            noc_async_write_barrier();
        }
        for (uint32_t i = 0u; i < 16u; ++i) bs->hdr_line[i] = 0u;
        bs->hdr_line[0] = (t_status == STATUS_OK) ? tag : STATUS_TIMEOUT;
        bs->hdr_line[1] = t_status;
        bs->hdr_line[2] = tile_bytes;
        bs->hdr_line[3] = t_site;
        fence_memory();
        write_dram_bytes(tile_acc, slot_off, bs->hdr_line, DMA_ALIGN);
        noc_async_write_barrier();
    }

    if (ec_rank != 0u) return;

    uint32_t status = STATUS_OK;
    uint32_t timeout_site = SITE_NONE;
    uint32_t tile_sizes[16];
    uint32_t tg_len = (num_tiles > 1u) ? 1u : 0u;

    for (uint32_t tidx = 0u; tidx < num_tiles; ++tidx) {
        WaitStatus ws_t = wait_dram_tag_status(tile_acc, tidx * TILE_STAGE_BYTES, tag,
                                               bs->ready_line, frame_start, wait_unit);
        if (ws_t != WAIT_OK) {
            if (status == STATUS_OK) {
                status = (ws_t == WAIT_PEER_TIMEOUT && bs->ready_line[1] != STATUS_OK)
                       ? bs->ready_line[1] : STATUS_TIMEOUT;
                timeout_site = (ws_t == WAIT_PEER_TIMEOUT && bs->ready_line[3] != SITE_NONE)
                             ? bs->ready_line[3] : SITE_EC_TILE;
            }
            tile_sizes[tidx] = 0u;
            continue;
        }
        if (bs->ready_line[1] != STATUS_OK) {
            if (status == STATUS_OK) { status = bs->ready_line[1]; timeout_site = bs->ready_line[3]; }
            tile_sizes[tidx] = 0u;
            continue;
        }
        tile_sizes[tidx] = bs->ready_line[2];
        tg_len += tile_sizes[tidx] + ((tidx + 1u < num_tiles) ? 4u : 0u);
    }

    /* All peer EC cores have finished reading previous cdf_state; safe to persist tid=0's CDFs now! */
    if (status == STATUS_OK) {
        memset(&bs->cstate, 0, sizeof(bs->cstate));
        bs->cstate.valid = 1u;
        bs->cstate.cdf = bs->saved_cdf;
        fence_memory();
        for (uint32_t p = 0u; p < CDF_PAGES; ++p) {
            noc_async_write_page(p, cdf_acc, l1_addr(&bs->cstate) + p * PAGE_BYTES);
        }
        noc_async_write_barrier();
    }

    uint32_t total_bytes = 0u;
    uint32_t hdr_len = 0u;
    uint32_t best_lf = 0u;
    if (status == STATUS_OK) {
        WaitStatus ws_lf = wait_dram_tag_status(rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES,
                                                tag, bs->ready_line, frame_start, wait_unit);
        if (ws_lf != WAIT_OK) {
            status = STATUS_TIMEOUT;
            timeout_site = (ws_lf == WAIT_PEER_TIMEOUT && bs->ready_line[3] != SITE_NONE)
                         ? bs->ready_line[3] : SITE_LF_CHOICE;
        } else {
            best_lf = bs->ready_line[2];
            hdr_len = av1enc_write_frame_header(bs->fhdr, sizeof(bs->fhdr), width, height,
                                                base_q, is_inter, best_lf, allow_hp);
            uint32_t body_len = hdr_len + tg_len;
            uint32_t plen = 0u;
            plen += av1enc_write_td_obu(bs->prefix + plen);
            if (!is_inter) plen += av1enc_write_seq_obu(bs->prefix + plen, width, height);
            bs->prefix[plen++] = 0x32u; /* OBU_FRAME=6, has_size=1 */
            plen += av1_leb128_write(bs->prefix + plen, body_len);

            DramByteSink<decltype(out_acc)> sink{ &out_acc, bs->out_page, output_pages * PAGE_BYTES, 0u, false };
            for (uint32_t i = 0u; i < plen; ++i) dram_sink_put(&sink, bs->prefix[i]);
            for (uint32_t i = 0u; i < hdr_len; ++i) dram_sink_put(&sink, bs->fhdr[i]);
            if (num_tiles > 1u) dram_sink_put(&sink, 0x00u);

            for (uint32_t tidx = 0u; tidx < num_tiles && !sink.overflow; ++tidx) {
                uint32_t tb = tile_sizes[tidx];
                if (tidx + 1u < num_tiles) {
                    uint32_t tm1 = tb - 1u;
                    dram_sink_put(&sink, static_cast<uint8_t>(tm1 & 0xffu));
                    dram_sink_put(&sink, static_cast<uint8_t>((tm1 >> 8) & 0xffu));
                    dram_sink_put(&sink, static_cast<uint8_t>((tm1 >> 16) & 0xffu));
                    dram_sink_put(&sink, static_cast<uint8_t>((tm1 >> 24) & 0xffu));
                }
                uint32_t src_off = tidx * TILE_STAGE_BYTES + DMA_ALIGN;
                uint32_t rem = tb;
                while (rem > 0u && !sink.overflow) {
                    uint32_t chunk = min_u32(rem, PAGE_BYTES);
                    uint32_t rd_len = align_up(chunk, DMA_ALIGN);
                    read_dram_bytes(tile_acc, src_off, bs->read_chunk, rd_len);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    for (uint32_t i = 0u; i < chunk; ++i) dram_sink_put(&sink, bs->read_chunk[i]);
                    src_off += chunk;
                    rem -= chunk;
                }
            }

            if (sink.overflow) {
                status = STATUS_NEED_CAPACITY;
            } else {
                uint32_t rem = sink.bytes % PAGE_BYTES;
                if (rem != 0u) {
                    for (uint32_t i = rem; i < PAGE_BYTES; ++i) bs->out_page[i] = 0u;
                    fence_memory();
                    noc_async_write_page(sink.bytes / PAGE_BYTES, out_acc, l1_addr(bs->out_page));
                    noc_async_write_barrier();
                }
                total_bytes = sink.bytes;
                if (target_bps != 0ULL) {
                    av1enc_rc_commit(&bs->rc, frame_tag, total_bytes, target_bps, fps_num, fps_den);
                    fence_memory();
                    write_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Av1RateControl));
                    noc_async_write_barrier();
                }
            }
        }
    }

    for (uint32_t i = 0u; i < PAGE_BYTES / sizeof(uint32_t); ++i) bs->completion[i] = 0u;
    bs->completion[0] = status;
    bs->completion[1] = total_bytes;
    bs->completion[2] = hdr_len;
    bs->completion[3] = timeout_site;
    bs->completion[4] = tag;
    bs->completion[5] = base_q;
    bs->completion[6] = best_lf;
    bs->completion[7] = static_cast<uint32_t>(bs->rc.debt & 0xffffffffULL);
    bs->completion[8] = static_cast<uint32_t>(static_cast<uint64_t>(bs->rc.debt) >> 32);
    bs->completion[9] = static_cast<uint32_t>(bs->rc.rem & 0xffffffffULL);
    bs->completion[10] = static_cast<uint32_t>(static_cast<uint64_t>(bs->rc.rem) >> 32);
    bs->completion[11] = wall_units() - frame_start;
    fence_memory();
    noc_async_write_page(0u, done_acc, l1_addr(bs->completion));
    noc_async_write_barrier();
}
#endif /* AV1ENC_ROLE_EC */

}  // namespace

void kernel_main() {
#ifdef AV1ENC_ROLE_WORKER
    run_worker_writer();
#else
    run_ec_writer();
#endif
}
