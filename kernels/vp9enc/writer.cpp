// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("O2")
#define VP9ENC_BRISC_WRITER

#if defined(VP9ENC_ROLE_WORKER)
#define VP9ENC_NO_TILE_WRITER
#elif defined(VP9ENC_ROLE_BOOL)
#define VP9ENC_NO_MC_ME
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

#if defined(VP9ENC_ROLE_WORKER)

struct alignas(64) WorkerWriterScratch {
    alignas(64) uint8_t strip_u[32][64];
    alignas(64) uint8_t strip_v[32][64];
    alignas(64) uint8_t prev_u[32 * 32];
    alignas(64) uint8_t prev_v[32 * 32];
};

static_assert(sizeof(WorkerWriterScratch) <= 16384u, "WorkerWriterScratch exceeds CB 10");

static __attribute__((noinline)) void run_brisc_pre_me(
    Vp9MeHandoff *me, uint32_t sb_seq)
{
    if (me->cancel_seq == sb_seq) {
        me->ack_seq = sb_seq;
        fence_memory();
        return;
    }
    const auto *src_y = reinterpret_cast<const uint8_t *>(me->src_y_addr);
    const auto *ref_y = reinterpret_cast<const uint8_t *>(me->ref_y_addr);
    const uint32_t mi_rows = me->mi_rows, mi_cols = me->mi_cols;
    const uint32_t sbx = me->sbx, sby = me->sby;
    const uint32_t ac_q = me->ac_q, lambda = me->lambda;
    const int allow_hp = me->allow_hp, enable_subpel = me->enable_subpel;

    if (sby * 8u + 8u <= mi_rows && sbx * 8u + 8u <= mi_cols &&
        vp9_sse_zero_rect(src_y, ref_y, 0u, 0u, 64u) <= lambda * 200u) {
        for (unsigned i = 0u; i < 16u; ++i) me->blk_valid[i] = 0u;
        fence_memory();
        for (unsigned i = 0u; i < 16u; ++i) me->blk_tok[i] = sb_seq;
        fence_memory();
        me->ack_seq = sb_seq;
        fence_memory();
        return;
    }

    uint32_t valid_mask = 0u;
    for (unsigned qy = 0u; qy < 2u; ++qy) {
        for (unsigned qx = 0u; qx < 2u; ++qx) {
            bool skip32 = (sby * 8u + qy * 4u + 4u <= mi_rows && sbx * 8u + qx * 4u + 4u <= mi_cols &&
                           vp9_sse_zero_rect(src_y, ref_y, qx * 32u, qy * 32u, 32u) <= lambda * 60u);
            for (unsigned hy = 0u; hy < 2u; ++hy) {
                for (unsigned hx = 0u; hx < 2u; ++hx) {
                    unsigned br = qy * 2u + hy, bc = qx * 2u + hx;
                    unsigned idx = br * 4u + bc;
                    invalidate_l1_cache();
                    if (me->cancel_seq == sb_seq) {
                        fence_memory();
                        me->ack_seq = sb_seq;
                        fence_memory();
                        return;
                    }
                    if (skip32 || sby * 8u + br * 2u + 1u >= mi_rows || sbx * 8u + bc * 2u + 1u >= mi_cols ||
                        vp9_sse_zero_rect(src_y, ref_y, bc * 16u, br * 16u, 16u) <= lambda * 75u) {
                        me->blk_valid[idx] = 0u;
                        fence_memory();
                        me->blk_tok[idx] = sb_seq;
                        continue;
                    }
                    Vp9V3Mv seed = {0, 0};
                    if (bc > 0u && ((valid_mask >> (idx - 1u)) & 1u)) seed = me->mv[idx - 1u];
                    else if (br > 0u && ((valid_mask >> (idx - 4u)) & 1u)) seed = me->mv[idx - 4u];
                    me->mv[idx] = vp9v3_search_mv_win(src_y, ref_y, bc * 16u, br * 16u,
                                                      16u, 16u, seed, ac_q, allow_hp, enable_subpel);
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
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS) & 0xffffu;
    if (rank >= num_workers) return;
    const uint32_t is_key = get_arg_val<uint32_t>(ARG_IS_KEY);

    const uint32_t sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    const uint32_t sb_rows = (((height + 7u) >> 3) + 7u) >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1;
    const uint32_t ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto cur_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_CUR_MI_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_CUR_MI_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);

    cb_reserve_back(10, 1);
    auto *ws = reinterpret_cast<WorkerWriterScratch *>(get_write_ptr(10));
    cb_wait_front(9, 1);
    invalidate_l1_cache();
    auto *me = reinterpret_cast<Vp9MeHandoff *>(get_read_ptr(9));
    cb_pop_front(9, 1);

    const uint32_t l2tc = vp9v3_log2_tile_cols(sb_cols);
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
            if (!is_key) {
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
                    run_brisc_pre_me(me, sb_seq);
                }
            }

            cb_wait_front(8, 1);
            invalidate_l1_cache();
            uint32_t src_addr = get_read_ptr(8);
            auto *rec = reinterpret_cast<Vp9V3SbRecord *>(src_addr);

            if (rec->ready == STATUS_TIMEOUT) {
                cb_pop_front(8, 1);
                continue;
            }

            const uint32_t base_page = sb_idx * SB_SLOT_PAGES;
            rec->ready = 0u;
            fence_memory();
            for (uint32_t p = 0u; p < 19u; ++p) {
                noc_async_write_page(base_page + p, rec_acc, src_addr + p * PAGE_BYTES);
            }
            write_dram_bytes(cur_mi_acc, sb_idx * MI_SLOT_BYTES, &rec->mi, sizeof(Vp9V3SbMiMeta));

            uint32_t y_vis = min_u32(64u, height - sby * 64u);
            for (uint32_t y = 0u; y < y_vis; ++y) {
                uint32_t py = sby * 64u + y;
                write_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, &rec->recon_y[y * 64u], DMA_ALIGN);
            }

            uint32_t half = sbx & 1u;
            uint32_t c_vis = min_u32(32u, ch - sby * 32u);
            if (half == 1u && sbx > t_sbx0) {
                uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, recon_u)),
                                ws->prev_u, sizeof(ws->prev_u));
                read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Vp9V3SbRecord, recon_v)),
                                ws->prev_v, sizeof(ws->prev_v));
                noc_async_read_barrier();
                invalidate_l1_cache();
                uint32_t col_off = (sbx - 1u) * 32u;
                for (uint32_t y = 0u; y < c_vis; ++y) {
                    auto *du = reinterpret_cast<uint32_t *>(ws->strip_u[y]);
                    auto *dv = reinterpret_cast<uint32_t *>(ws->strip_v[y]);
                    const auto *pu = reinterpret_cast<const uint32_t *>(&ws->prev_u[y * 32u]);
                    const auto *ru = reinterpret_cast<const uint32_t *>(&rec->recon_u[y * 32u]);
                    const auto *pv = reinterpret_cast<const uint32_t *>(&ws->prev_v[y * 32u]);
                    const auto *rv = reinterpret_cast<const uint32_t *>(&rec->recon_v[y * 32u]);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        du[w] = pu[w]; du[8u + w] = ru[w];
                        dv[w] = pv[w]; dv[8u + w] = rv[w];
                    }
                    uint32_t py = sby * 32u + y;
                    fence_memory();
                    write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                    write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                }
            } else if (sbx + 1u == sb_cols) {
                uint32_t col_off = sbx * 32u;
                for (uint32_t y = 0u; y < c_vis; ++y) {
                    auto *du = reinterpret_cast<uint32_t *>(ws->strip_u[y]);
                    auto *dv = reinterpret_cast<uint32_t *>(ws->strip_v[y]);
                    const auto *ru = reinterpret_cast<const uint32_t *>(&rec->recon_u[y * 32u]);
                    const auto *rv = reinterpret_cast<const uint32_t *>(&rec->recon_v[y * 32u]);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        du[w] = ru[w]; du[8u + w] = 0u;
                        dv[w] = rv[w]; dv[8u + w] = 0u;
                    }
                    uint32_t py = sby * 32u + y;
                    fence_memory();
                    write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                    write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                }
            }
            noc_async_write_barrier();

            /* Publish ready tag after full records + cur_mi + unfilt barrier . */
            rec->ready = tag;
            fence_memory();
            write_dram_bytes(rec_acc, sb_idx * SB_SLOT_BYTES, rec, DMA_ALIGN);
            noc_async_write_barrier();

            cb_pop_front(8, 1);
        }
    }
}

#elif defined(VP9ENC_ROLE_BOOL)

struct alignas(64) BoolWriterScratch {
    Vp9V3TileCtx tctx;
    alignas(64) Vp9V3AdaptCtx ac;
    alignas(64) Vp9V3ProbsState pstate;
    alignas(64) uint32_t merged[sizeof(Vp9V3Probs)][2];
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hs_line[16];
    alignas(64) Vp9V3RateControl rc;
    alignas(64) uint8_t out_page[PAGE_BYTES];
    alignas(64) uint8_t stage_page[PAGE_BYTES];
    alignas(64) uint32_t completion[PAGE_BYTES / sizeof(uint32_t)];
    alignas(64) uint8_t comp_hdr[128];
    alignas(64) uint8_t uncomp_hdr[64];
};
static_assert(sizeof(BoolWriterScratch) <= 49152u, "BoolWriterScratch exceeds CB 10 (48 KiB)");
static_assert(sizeof(Vp9V3ProbsState) == PROBS_PAGES * PAGE_BYTES, "Vp9V3ProbsState page size");
static_assert(sizeof(Vp9V3Counts) <= COUNTS_STAGE_PAGES * PAGE_BYTES, "Vp9V3Counts page size");

template <class OutAcc>
struct DramByteSink {
    const OutAcc *acc;
    uint8_t *page;
    uint32_t cap;
    uint32_t bytes;
    bool overflow;
};

template <class OutAcc>
static inline void dram_sink_put_buf(DramByteSink<OutAcc> *s, const uint8_t *src, uint32_t n) {
    uint32_t pos = 0u;
    while (pos < n) {
        if (s->bytes >= s->cap) {
            s->overflow = true;
            return;
        }
        uint32_t off = s->bytes & (PAGE_BYTES - 1u);
        uint32_t chunk = PAGE_BYTES - off;
        if (chunk > n - pos) chunk = n - pos;
        if (chunk > s->cap - s->bytes) chunk = s->cap - s->bytes;
        for (uint32_t i = 0u; i < chunk; ++i) s->page[off + i] = src[pos + i];
        s->bytes += chunk;
        pos += chunk;
        if ((s->bytes & (PAGE_BYTES - 1u)) == 0u) {
            fence_memory();
            noc_async_write_page((s->bytes - 1u) >> 10, *s->acc, l1_addr(s->page));
            noc_async_write_barrier();
        }
    }
}

static void run_bool_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t bool_rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t output_pages = get_arg_val<uint32_t>(ARG_OUTPUT_PAGES);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t is_key = get_arg_val<uint32_t>(ARG_IS_KEY);
    const uint32_t use_prev_mvs = get_arg_val<uint32_t>(ARG_USE_PREV_MVS);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);
    const uint32_t fps_num = get_arg_val<uint32_t>(ARG_FPS_NUM);
    const uint32_t fps_den = get_arg_val<uint32_t>(ARG_FPS_DEN);
    const uint32_t frame_tag = get_arg_val<uint32_t>(ARG_FRAME_TAG);

    const int allow_hp = (flags & FLAG_ALLOW_HP) ? 1 : 0;
    const int enable_lf = (flags & FLAG_LOOP_FLT) ? 1 : 0;

    const uint32_t sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    const uint32_t sb_rows = (((height + 7u) >> 3) + 7u) >> 3;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t l2tc = vp9v3_log2_tile_cols(sb_cols);
    const uint32_t ntc = 1u << l2tc;
    if (bool_rank >= ntc) return;

    unsigned t_sbx0_u = 0u, t_sbx1_u = sb_cols;
    vp9v3_tile_col_bounds(sb_cols, l2tc, bool_rank, &t_sbx0_u, &t_sbx1_u);
    const uint32_t t_sbx0 = t_sbx0_u, t_sbx1 = t_sbx1_u;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto out_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_OUTPUT_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_OUTPUT_ADDR), PAGE_BYTES);
    const auto done_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_COMPLETION_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_COMPLETION_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RC_ARGS)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);
    const auto stage_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_TILE_STAGE_ARGS)>(),
                                          get_arg_val<uint32_t>(ARG_TILE_STAGE_ADDR), PAGE_BYTES);
    const auto probs_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_PROBS_ARGS)>(),
                                          get_arg_val<uint32_t>(ARG_PROBS_ADDR), PAGE_BYTES);

    const uint32_t frame_start = wall_units();

    cb_reserve_back(10, 1);
    auto *bs = reinterpret_cast<BoolWriterScratch *>(get_write_ptr(10));
    cb_reserve_back(11, 1);
    auto *tile_buf = reinterpret_cast<uint8_t *>(get_write_ptr(11));

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Vp9V3RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = bs->rc.cur_qindex;
    } else {
        vp9v3_rc_init(&bs->rc, base_q);
    }

    /* Load persistent frame probabilities from DRAM (or defaults on keyframe / first frame). */
    for (uint32_t p = 0u; p < PROBS_PAGES; ++p) {
        noc_async_read_page(p, probs_acc, l1_addr(&bs->pstate) + p * PAGE_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (is_key || !bs->pstate.valid) {
        bs->ac.probs = vp9enc_v3_defaults;
    } else {
        bs->ac.probs = bs->pstate.probs;
    }
    memset(&bs->ac.counts, 0, sizeof(bs->ac.counts));

    const uint32_t best_lf = enable_lf ? ((base_q >> 2) > 63u ? 63u : (base_q >> 2)) : 0u;

    vp9v3_tile_ctx_init_col(&bs->tctx, width, height, t_sbx0, t_sbx1,
                            static_cast<int>(is_key), static_cast<int>(use_prev_mvs), allow_hp);
    Vp9BoolEnc be;
    vp9_be_init_buf(&be, tile_buf, TILE_BUF_BYTES);

    uint32_t status = STATUS_OK;
    uint32_t timeout_site = SITE_NONE;

    for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
        for (uint32_t sbx = t_sbx0; sbx < t_sbx1; ++sbx) {
            cb_wait_front(8, 1);
            invalidate_l1_cache();
            uint32_t rec_base = get_read_ptr(8);
            const auto *rec = reinterpret_cast<const Vp9V3SbRecord *>(rec_base);
            if (rec->ready == STATUS_TIMEOUT) {
                if (status == STATUS_OK) { status = STATUS_TIMEOUT; timeout_site = rec->pad_hdr[0]; }
            } else if (status == STATUS_OK) {
                if (use_prev_mvs) {
                    bs->tctx.prev_sb_mi = *reinterpret_cast<const Vp9V3SbMiMeta *>(rec_base + PREV_MI_CB_OFFSET);
                }
                vp9v3_tile_write_sb(&be, &bs->ac, &bs->tctx, rec, sbx, sby);
            }
            cb_pop_front(8, 1);
        }
    }

    if (status == STATUS_OK) {
        vp9_be_finish(&be, 1);
        if (be.overflow) status = STATUS_NEED_CAPACITY;
    }

    if (bool_rank > 0u) {
        if (status == STATUS_OK) {
            uint32_t n_pages = (be.bytes + PAGE_BYTES - 1u) >> 10;
            uint32_t base_pg = bool_rank * TILE_STAGE_SLOT_PAGES;
            fence_memory();
            for (uint32_t p = 0u; p < n_pages; ++p) {
                noc_async_write_page(base_pg + p, stage_acc, l1_addr(tile_buf + p * PAGE_BYTES));
            }
            uint32_t cnt_base_pg = base_pg + (TILE_BUF_BYTES >> 10);
            for (uint32_t p = 0u; p < COUNTS_STAGE_PAGES; ++p) {
                noc_async_write_page(cnt_base_pg + p, stage_acc, l1_addr(&bs->ac.counts) + p * PAGE_BYTES);
            }
            noc_async_write_barrier();
        }
        for (uint32_t i = 0u; i < 16u; ++i) bs->hs_line[i] = 0u;
        bs->hs_line[0] = (status == STATUS_OK) ? tag : STATUS_TIMEOUT;
        bs->hs_line[1] = be.bytes;
        bs->hs_line[2] = status;
        bs->hs_line[3] = timeout_site;
        fence_memory();
        write_dram_bytes(rec_acc, (total_sbs + 4u + bool_rank) * SB_SLOT_BYTES, bs->hs_line, DMA_ALIGN);
        noc_async_write_barrier();
        return;
    }

    /* Bool core 0: initialize merged counts from tile 0. */
    for (uint32_t i = 0u; i < sizeof(Vp9V3Probs); ++i) {
        bs->merged[i][0] = bs->ac.counts.counts[i][0];
        bs->merged[i][1] = bs->ac.counts.counts[i][1];
    }

    unsigned comp_len = vp9v3_write_compressed_header(bs->comp_hdr, static_cast<int>(is_key), allow_hp);
    unsigned uncomp_len = vp9v3_write_uncompressed_header(
        bs->uncomp_hdr, width, height, base_q, static_cast<int>(is_key), best_lf, l2tc, allow_hp, comp_len);

    DramByteSink<decltype(out_acc)> sink{ &out_acc, bs->out_page, output_pages * PAGE_BYTES, 0u, false };
    if (status == STATUS_OK) {
        dram_sink_put_buf(&sink, bs->uncomp_hdr, uncomp_len);
        dram_sink_put_buf(&sink, bs->comp_hdr, comp_len);
        if (ntc == 1u) {
            dram_sink_put_buf(&sink, tile_buf, be.bytes);
        } else {
            uint8_t sz4[4] = {
                static_cast<uint8_t>((be.bytes >> 24) & 0xffu),
                static_cast<uint8_t>((be.bytes >> 16) & 0xffu),
                static_cast<uint8_t>((be.bytes >> 8) & 0xffu),
                static_cast<uint8_t>(be.bytes & 0xffu),
            };
            dram_sink_put_buf(&sink, sz4, 4u);
            dram_sink_put_buf(&sink, tile_buf, be.bytes);

            for (uint32_t tc = 1u; tc < ntc && status == STATUS_OK; ++tc) {
                int tst = wait_dram_tag_status(
                    rec_acc, (total_sbs + 4u + tc) * SB_SLOT_BYTES, tag, bs->ready_line, frame_start, wait_unit);
                if (tst != 1) {
                    status = (tst == -1 && bs->ready_line[2] == STATUS_NEED_CAPACITY) ? STATUS_NEED_CAPACITY : STATUS_TIMEOUT;
                    timeout_site = (tst == -1 && bs->ready_line[3] != 0u) ? bs->ready_line[3] : SITE_BOOL_TILE;
                    break;
                }
                uint32_t t_bytes = bs->ready_line[1];
                if (tc + 1u < ntc) {
                    uint8_t tsz[4] = {
                        static_cast<uint8_t>((t_bytes >> 24) & 0xffu),
                        static_cast<uint8_t>((t_bytes >> 16) & 0xffu),
                        static_cast<uint8_t>((t_bytes >> 8) & 0xffu),
                        static_cast<uint8_t>(t_bytes & 0xffu),
                    };
                    dram_sink_put_buf(&sink, tsz, 4u);
                }
                uint32_t base_pg = tc * TILE_STAGE_SLOT_PAGES;
                uint32_t rem_b = t_bytes;
                uint32_t pg = 0u;
                while (rem_b > 0u) {
                    noc_async_read_page(base_pg + pg, stage_acc, l1_addr(bs->stage_page));
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    uint32_t take = rem_b < PAGE_BYTES ? rem_b : PAGE_BYTES;
                    dram_sink_put_buf(&sink, bs->stage_page, take);
                    rem_b -= take;
                    pg++;
                }
                /* Read peer tile counts and merge into bs->merged! */
                uint32_t cnt_base_pg = base_pg + (TILE_BUF_BYTES >> 10);
                for (uint32_t p = 0u; p < COUNTS_STAGE_PAGES; ++p) {
                    noc_async_read_page(cnt_base_pg + p, stage_acc, l1_addr(&bs->ac.counts) + p * PAGE_BYTES);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t i = 0u; i < sizeof(Vp9V3Probs); ++i) {
                    bs->merged[i][0] += bs->ac.counts.counts[i][0];
                    bs->merged[i][1] += bs->ac.counts.counts[i][1];
                }
            }
        }
        if (status == STATUS_OK && sink.overflow) {
            status = STATUS_NEED_CAPACITY;
        }
        if (status == STATUS_OK) {
            uint32_t rem = sink.bytes & (PAGE_BYTES - 1u);
            if (rem != 0u) {
                for (uint32_t i = rem; i < PAGE_BYTES; ++i) bs->out_page[i] = 0u;
                fence_memory();
                noc_async_write_page(sink.bytes >> 10, out_acc, l1_addr(bs->out_page));
                noc_async_write_barrier();
            }
            /* Backward probability adaptation & persist to DRAM for next frame (in-place in CB 10, zero stack!). */
            bs->pstate.probs = bs->ac.probs;
            vp9v3_adapt_probs(&bs->pstate.probs, bs->merged, static_cast<int>(is_key), static_cast<int>(bs->pstate.prev_key));
            bs->pstate.prev_key = is_key;
            bs->pstate.valid = 1u;
            fence_memory();
            for (uint32_t p = 0u; p < PROBS_PAGES; ++p) {
                noc_async_write_page(p, probs_acc, l1_addr(&bs->pstate) + p * PAGE_BYTES);
            }
            noc_async_write_barrier();

            int lf_st = wait_dram_tag_status(
                rec_acc, (total_sbs + 3u) * SB_SLOT_BYTES, tag, bs->ready_line, frame_start, wait_unit);
            if (lf_st != 1) {
                status = STATUS_TIMEOUT;
                timeout_site = (lf_st == -1 && bs->ready_line[3] != 0u) ? bs->ready_line[3] : SITE_LF_CHOICE;
            } else if (target_bps != 0ULL) {
                vp9v3_rc_commit(&bs->rc, frame_tag, sink.bytes, target_bps, fps_num, fps_den);
                fence_memory();
                write_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Vp9V3RateControl));
                noc_async_write_barrier();
            }
        }
    }

    for (uint32_t i = 0u; i < PAGE_BYTES / sizeof(uint32_t); ++i) bs->completion[i] = 0u;
    bs->completion[0] = status;
    bs->completion[1] = sink.bytes;
    bs->completion[2] = comp_len;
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

#endif

}  // namespace

void kernel_main() {
#if defined(VP9ENC_ROLE_WORKER)
    run_worker_writer();
#elif defined(VP9ENC_ROLE_BOOL)
    run_bool_writer();
#endif
}
