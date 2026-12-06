#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")
#define AV1ENC_NO_MC_ME
#define AV1ENC_NO_LF_FILTERS

// AV1ENC_INCLUDE_TABLES
// AV1ENC_INCLUDE_EC
// AV1ENC_INCLUDE_MATH
// AV1ENC_INCLUDE_LOOP
// AV1ENC_INCLUDE_TILE
// AV1ENC_INCLUDE_COMMON

namespace {
using namespace av1enc;

struct alignas(64) WorkerWriterScratch {
    alignas(64) uint8_t strip_u[32][64];
    alignas(64) uint8_t strip_v[32][64];
    alignas(64) uint8_t prev_u[32 * 32];
    alignas(64) uint8_t prev_v[32 * 32];
};

struct alignas(64) EcWriterScratch {
    Av1TileCtx tctx;
    alignas(64) uint32_t ready_line[16];
    alignas(64) Av1RateControl rc;
    alignas(64) uint8_t out_page[PAGE_BYTES];
    alignas(64) uint32_t completion[PAGE_BYTES / sizeof(uint32_t)];
};

static_assert(sizeof(WorkerWriterScratch) <= 16384u, "WorkerWriterScratch exceeds CB 10");
static_assert(sizeof(EcWriterScratch) <= 16384u, "EcWriterScratch exceeds CB 10");
static_assert((offsetof(Av1SbRecord, recon_u) & 63u) == 0u, "recon_u must be 64B aligned");
static_assert((offsetof(Av1SbRecord, recon_v) & 63u) == 0u, "recon_v must be 64B aligned");
static_assert((offsetof(Av1SbRecord, right_y) & 63u) == 0u, "right_y must be 64B aligned");

static void run_worker_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(7)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);

    cb_reserve_back(10, 1);
    auto *ws = reinterpret_cast<WorkerWriterScratch *>(get_write_ptr(10));

    /* 2-slope wavefront diagonal d = sbx + 2*sby matching reader.cpp identically. */
    uint32_t wf_idx = 0u;
    const uint32_t max_d = (sb_cols - 1u) + 2u * (sb_rows - 1u);
    for (uint32_t d = 0u; d <= max_d; ++d) {
        uint32_t y_lo = (d >= sb_cols) ? ((d - sb_cols + 2u) >> 1) : 0u;
        uint32_t y_hi = min_u32(d >> 1, sb_rows - 1u);
        for (uint32_t sby = y_lo; sby <= y_hi; ++sby) {
            uint32_t sbx = d - 2u * sby;
            uint32_t my_wf = wf_idx++;
            if ((my_wf % num_workers) != rank) continue;

            cb_wait_front(8, 1);
            invalidate_l1_cache();
            uint32_t src_addr = get_read_ptr(8);
            auto *rec = reinterpret_cast<Av1SbRecord *>(src_addr);

            if (rec->ready == STATUS_TIMEOUT) {
                cb_pop_front(8, 1);
                continue;
            }

            const uint32_t sb_idx = sby * sb_cols + sbx;
            const uint32_t base_page = sb_idx * SB_SLOT_PAGES;
            rec->ready = 0u;
            for (uint32_t p = 0u; p < SB_DATA_PAGES; ++p) {
                noc_async_write_page(base_page + p, rec_acc, src_addr + p * PAGE_BYTES);
            }

            /* Write unfiltered Y into unfilt DRAM BEFORE publishing ready tag. */
            for (uint32_t y = 0u; y < 64u && sby * 64u + y < height; ++y) {
                uint32_t py = sby * 64u + y;
                write_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, &rec->recon_y[y * 64u], DMA_ALIGN);
            }

            /* Paired 64B-aligned chroma write: odd sbx (or odd final even sbx) owns the 64B pair. */
            uint32_t half = sbx & 1u;
            if (half == 1u) {
                uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Av1SbRecord, recon_u)),
                                ws->prev_u, sizeof(ws->prev_u));
                read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Av1SbRecord, recon_v)),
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

            /* Publish ready tag after records + unfilt full write barrier. */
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
    uint32_t capacity;
    uint32_t bytes;
    bool overflow;
};

template <class Access>
static inline void dram_sink_put(DramByteSink<Access> *s, uint8_t b) {
    uint32_t idx = s->bytes++;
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

static void run_ec_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t is_inter = get_arg_val<uint32_t>(ARG_IS_INTER);
    const uint32_t output_pages = get_arg_val<uint32_t>(ARG_OUTPUT_PAGES);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);
    const uint32_t fps_num = get_arg_val<uint32_t>(ARG_FPS_NUM);
    const uint32_t fps_den = get_arg_val<uint32_t>(ARG_FPS_DEN);
    const uint32_t frame_tag = get_arg_val<uint32_t>(ARG_FRAME_TAG);

    const uint32_t allow_hp = (flags & FLAG_ALLOW_HP) ? 1u : 0u;
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto out_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                        get_arg_val<uint32_t>(ARG_OUTPUT_ADDR), PAGE_BYTES);
    const auto done_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(5)>(),
                                         get_arg_val<uint32_t>(ARG_COMPLETION_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(10)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);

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

    av1enc_tile_init(&bs->tctx, width, height, base_q, is_inter, allow_hp);
    Av1RangeEnc ec;
    av1_ec_init(&ec, tile_buf, EC_BODY_BYTES, 1u);

    uint32_t status = STATUS_OK;
    uint32_t timeout_site = SITE_NONE;

    for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
        for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
            cb_wait_front(8, 1);
            invalidate_l1_cache();
            const auto *rec = reinterpret_cast<const Av1SbRecord *>(get_read_ptr(8));
            if (rec->ready == STATUS_TIMEOUT) {
                if (status == STATUS_OK) {
                    status = STATUS_TIMEOUT;
                    timeout_site = rec->reserved[0];
                }
            } else if (status == STATUS_OK) {
                av1enc_encode_sb(&bs->tctx, &ec, rec);
            }
            cb_pop_front(8, 1);
        }
    }

    uint32_t total_bytes = 0u;
    uint32_t hdr_len = 0u;
    uint32_t best_lf = 0u;
    if (status == STATUS_OK) {
        uint32_t tile_len = av1_ec_finish(&ec);
        if (ec.overflow) {
            status = STATUS_NEED_CAPACITY;
        } else {
            /* Wait for Phase B worker 0 to publish winning loop_filter_level in records[total_sbs + 3]. */
            if (!wait_sb_ready(rec_acc, total_sbs + 3u, tag, bs->ready_line, frame_start, wait_unit)) {
                status = STATUS_TIMEOUT;
                timeout_site = SITE_LF_CHOICE;
            } else {
                best_lf = bs->ready_line[2];
                uint8_t fhdr[64];
                hdr_len = av1enc_write_frame_header(fhdr, sizeof(fhdr), width, height,
                                                    base_q, is_inter, best_lf, allow_hp);
                uint32_t body_len = hdr_len + tile_len;
                uint8_t prefix[48];
                uint32_t plen = 0u;
                plen += av1enc_write_td_obu(prefix + plen);
                if (!is_inter) plen += av1enc_write_seq_obu(prefix + plen, width, height);
                prefix[plen++] = 0x32u; /* OBU_FRAME=6, has_size=1 */
                plen += av1_leb128_write(prefix + plen, body_len);

                DramByteSink<decltype(out_acc)> sink{ &out_acc, bs->out_page, output_pages * PAGE_BYTES, 0u, false };
                for (uint32_t i = 0u; i < plen; ++i) dram_sink_put(&sink, prefix[i]);
                for (uint32_t i = 0u; i < hdr_len; ++i) dram_sink_put(&sink, fhdr[i]);
                for (uint32_t i = 0u; i < tile_len; ++i) dram_sink_put(&sink, tile_buf[i]);

                if (sink.overflow) {
                    status = STATUS_NEED_CAPACITY;
                } else {
                    uint32_t rem = sink.bytes % PAGE_BYTES;
                    if (rem != 0u) {
                        for (uint32_t i = rem; i < PAGE_BYTES; ++i) bs->out_page[i] = 0u;
                        noc_async_write_page(sink.bytes / PAGE_BYTES, out_acc, l1_addr(bs->out_page));
                        noc_async_write_barrier();
                    }
                    total_bytes = sink.bytes;
                    if (target_bps != 0ULL) {
                        av1enc_rc_commit(&bs->rc, frame_tag, total_bytes, target_bps, fps_num, fps_den);
                        write_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Av1RateControl));
                        noc_async_write_barrier();
                    }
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
    noc_async_write_page(0u, done_acc, l1_addr(bs->completion));
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    if (get_arg_val<uint32_t>(ARG_RANK) < get_arg_val<uint32_t>(ARG_NUM_WORKERS)) {
        run_worker_writer();
    } else {
        run_ec_writer();
    }
}
