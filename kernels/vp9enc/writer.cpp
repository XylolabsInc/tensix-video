#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")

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

struct alignas(64) WorkerWriterScratch {
    alignas(64) uint8_t strip_u[32][64];
    alignas(64) uint8_t strip_v[32][64];
    alignas(64) uint8_t prev_u[32 * 32];
    alignas(64) uint8_t prev_v[32 * 32];
};

struct alignas(64) BoolWriterScratch {
    Vp9V5TileCtx tctx;
    alignas(64) uint8_t page0_hdr[64];
    alignas(64) uint32_t ready_line[16];
    alignas(64) Vp9V5RateControl rc;
    alignas(64) uint8_t out_page[PAGE_BYTES];
    alignas(64) uint32_t completion[PAGE_BYTES / sizeof(uint32_t)];
};

static_assert(sizeof(WorkerWriterScratch) <= 16384u, "WorkerWriterScratch exceeds CB 10");
static_assert(sizeof(BoolWriterScratch) <= 16384u, "BoolWriterScratch exceeds CB 10");

static void run_worker_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);

    const uint32_t sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    const uint32_t sb_rows = (((height + 7u) >> 3) + 7u) >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = (width + 1u) >> 1;
    const uint32_t ch = (height + 1u) >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto cur_mi_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(8)>(),
                                           get_arg_val<uint32_t>(ARG_CUR_MI_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(9)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);

    cb_reserve_back(10, 1);
    auto *ws = reinterpret_cast<WorkerWriterScratch *>(get_write_ptr(10));

    uint32_t wf_idx = 0u;
    const uint32_t num_diags = sb_cols + sb_rows - 1u;
    for (uint32_t d = 0u; d < num_diags; ++d) {
        uint32_t y_lo = (d >= sb_cols) ? (d - sb_cols + 1u) : 0u;
        uint32_t y_hi = (d < sb_rows) ? d : (sb_rows - 1u);
        for (uint32_t sby = y_lo; sby <= y_hi; ++sby) {
            uint32_t sbx = d - sby;
            uint32_t my_wf = wf_idx++;
            if ((my_wf % num_workers) != rank) continue;

            cb_wait_front(8, 1);
            invalidate_l1_cache();
            uint32_t src_addr = get_read_ptr(8);
            auto *rec = reinterpret_cast<Vp9V5SbRecord *>(src_addr);

            if (rec->ready == STATUS_TIMEOUT) {
                cb_pop_front(8, 1);
                continue;
            }

            const uint32_t sb_idx = sby * sb_cols + sbx;
            const uint32_t base_page = sb_idx * SB_SLOT_PAGES;
            rec->ready = 0u;
            for (uint32_t p = 0u; p < 19u; ++p) {
                noc_async_write_page(base_page + p, rec_acc, src_addr + p * PAGE_BYTES);
            }
            write_dram_bytes(cur_mi_acc, sb_idx * MI_SLOT_BYTES, &rec->mi, sizeof(Vp9V5SbMiMeta));

            /* Write unfiltered Y into unfilt DRAM BEFORE publishing ready tag. */
            for (uint32_t y = 0u; y < 64u && sby * 64u + y < height; ++y) {
                uint32_t py = sby * 64u + y;
                write_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, &rec->recon_y[y * 64u], DMA_ALIGN);
            }

            /* Paired 64B-aligned chroma write: odd sbx (or odd final even sbx) owns the 64B pair. */
            uint32_t half = sbx & 1u;
            if (half == 1u) {
                uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, recon_u)),
                                ws->prev_u, sizeof(ws->prev_u));
                read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Vp9V5SbRecord, recon_v)),
                                ws->prev_v, sizeof(ws->prev_v));
                noc_async_read_barrier();
                invalidate_l1_cache();
                uint32_t col_off = (sbx & ~1u) * 32u;
                for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                    for (uint32_t x = 0u; x < 32u; ++x) {
                        ws->strip_u[y][x] = ws->prev_u[y * 32u + x];
                        ws->strip_u[y][32u + x] = rec->recon_u[y * 32u + x];
                        ws->strip_v[y][x] = ws->prev_v[y * 32u + x];
                        ws->strip_v[y][32u + x] = rec->recon_v[y * 32u + x];
                    }
                    uint32_t py = sby * 32u + y;
                    write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                    write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                }
            } else if (sbx + 1u == sb_cols) {
                uint32_t col_off = sbx * 32u;
                for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                    for (uint32_t x = 0u; x < 32u; ++x) {
                        ws->strip_u[y][x] = rec->recon_u[y * 32u + x];
                        ws->strip_u[y][32u + x] = 0u;
                        ws->strip_v[y][x] = rec->recon_v[y * 32u + x];
                        ws->strip_v[y][32u + x] = 0u;
                    }
                    uint32_t py = sby * 32u + y;
                    write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                    write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                }
            }
            noc_async_write_barrier();

            /* Publish ready tag after records + cur_mi + unfilt write barrier. */
            rec->ready = tag;
            write_dram_bytes(rec_acc, sb_idx * SB_SLOT_BYTES, rec, DMA_ALIGN);
            noc_async_write_barrier();

            cb_pop_front(8, 1);
        }
    }
}

template <class Access>
struct DramByteSink {
    const Access *acc;
    uint8_t *page;
    uint8_t *page0_hdr;
    uint32_t capacity;
    uint32_t bytes;
    bool overflow;
};

template <class Access>
static void dram_sink_put(void *ctx, uint8_t b) {
    auto *s = reinterpret_cast<DramByteSink<Access> *>(ctx);
    uint32_t idx = s->bytes++;
    if (idx < 64u) s->page0_hdr[idx] = b;
    if (idx < s->capacity) {
        uint32_t off = idx % PAGE_BYTES;
        s->page[off] = b;
        if (off + 1u == PAGE_BYTES) {
            noc_async_write_page(idx / PAGE_BYTES, *s->acc, l1_addr(s->page));
            noc_async_write_barrier();
        }
    } else {
        s->overflow = true;
    }
}

static void run_bool_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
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
    const uint32_t sb_cols = (((width + 7u) >> 3) + 7u) >> 3;
    const uint32_t sb_rows = (((height + 7u) >> 3) + 7u) >> 3;
    const uint32_t total_sbs = sb_cols * sb_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto out_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(3)>(),
                                        get_arg_val<uint32_t>(ARG_OUTPUT_ADDR), PAGE_BYTES);
    const auto done_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                         get_arg_val<uint32_t>(ARG_COMPLETION_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(12)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

    cb_reserve_back(10, 1);
    auto *bs = reinterpret_cast<BoolWriterScratch *>(get_write_ptr(10));

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Vp9V5RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = bs->rc.cur_qindex;
    } else {
        vp9_v5_rc_init(&bs->rc, base_q);
    }

    uint8_t comp_hdr[64], uncomp_hdr[32];
    unsigned comp_len = is_key ? vp9_write_v1_compressed_header(comp_hdr)
                               : vp9_write_v5_inter_compressed_header(comp_hdr, allow_hp);
    unsigned uncomp_len = vp9_write_v5_uncompressed_header(
        uncomp_hdr, width, height, base_q, 0u, static_cast<int>(is_key), allow_hp, comp_len);

    for (uint32_t i = 0u; i < 64u; ++i) bs->page0_hdr[i] = 0u;
    DramByteSink<decltype(out_acc)> sink{ &out_acc, bs->out_page, bs->page0_hdr, output_pages * PAGE_BYTES, 0u, false };
    for (unsigned i = 0u; i < uncomp_len; ++i) dram_sink_put<decltype(out_acc)>(&sink, uncomp_hdr[i]);
    for (unsigned i = 0u; i < comp_len; ++i) dram_sink_put<decltype(out_acc)>(&sink, comp_hdr[i]);

    vp9_v5_tile_ctx_init(&bs->tctx, width, height, static_cast<int>(is_key), static_cast<int>(use_prev_mvs), allow_hp);
    Vp9BoolEnc be;
    vp9_be_init(&be, dram_sink_put<decltype(out_acc)>, &sink);

    const uint32_t frame_start = wall_units();
    uint32_t status = STATUS_OK;
    uint32_t timeout_site = SITE_NONE;

    for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
        for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
            cb_wait_front(8, 1);
            invalidate_l1_cache();
            uint32_t rec_base = get_read_ptr(8);
            const auto *rec = reinterpret_cast<const Vp9V5SbRecord *>(rec_base);
            if (rec->ready == STATUS_TIMEOUT) {
                if (status == STATUS_OK) { status = STATUS_TIMEOUT; timeout_site = rec->pad_hdr[0]; }
            } else if (status == STATUS_OK) {
                if (use_prev_mvs) {
                    bs->tctx.prev_sb_mi = *reinterpret_cast<const Vp9V5SbMiMeta *>(rec_base + PREV_MI_CB_OFFSET);
                }
                vp9_v5_tile_write_sb(&be, &bs->tctx, rec, sbx, sby);
            }
            cb_pop_front(8, 1);
        }
    }

    uint32_t best_lf = 0u;
    if (status == STATUS_OK) {
        vp9_be_finish(&be, 1);
        if (sink.overflow) {
            status = STATUS_NEED_CAPACITY;
        } else {
            /* Wait for V4 worker 0 to publish winning loop_filter_level in records[total_sbs + 3]. */
            if (!wait_sb_ready(rec_acc, total_sbs + 3u, tag, bs->ready_line, frame_start, wait_unit)) {
                status = STATUS_TIMEOUT;
                timeout_site = SITE_LF_CHOICE;
            } else {
                best_lf = bs->ready_line[2];
                unsigned ulen2 = vp9_write_v5_uncompressed_header(
                    uncomp_hdr, width, height, base_q, best_lf, static_cast<int>(is_key), allow_hp, comp_len);
                uint32_t rem = sink.bytes % PAGE_BYTES;
                if (sink.bytes < PAGE_BYTES) {
                    for (unsigned i = 0u; i < ulen2; ++i) bs->out_page[i] = uncomp_hdr[i];
                    for (uint32_t i = sink.bytes; i < PAGE_BYTES; ++i) bs->out_page[i] = 0u;
                    noc_async_write_page(0u, out_acc, l1_addr(bs->out_page));
                    noc_async_write_barrier();
                } else {
                    if (rem != 0u) {
                        for (uint32_t i = rem; i < PAGE_BYTES; ++i) bs->out_page[i] = 0u;
                        noc_async_write_page(sink.bytes / PAGE_BYTES, out_acc, l1_addr(bs->out_page));
                        noc_async_write_barrier();
                    }
                    for (unsigned i = 0u; i < ulen2; ++i) bs->page0_hdr[i] = uncomp_hdr[i];
                    write_dram_bytes(out_acc, 0u, bs->page0_hdr, DMA_ALIGN);
                    noc_async_write_barrier();
                }
                /* V5 on-device 64-bit integer rate-control update (idempotent per frame_tag). */
                if (target_bps != 0ULL) {
                    vp9_v5_rc_commit(&bs->rc, frame_tag, sink.bytes, target_bps, fps_num, fps_den);
                    write_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Vp9V5RateControl));
                    noc_async_write_barrier();
                }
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
    noc_async_write_page(0u, done_acc, l1_addr(bs->completion));
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    if (get_arg_val<uint32_t>(ARG_RANK) < get_arg_val<uint32_t>(ARG_NUM_WORKERS)) {
        run_worker_writer();
    } else {
        run_bool_writer();
    }
}
