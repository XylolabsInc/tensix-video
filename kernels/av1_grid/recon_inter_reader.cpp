// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
// AV1_TYPES_SOURCE
// AV1_MAILBOX_SOURCE
// AV1_DEVICE_WAIT

using namespace av1_inter_mailbox;

namespace {
constexpr uint32_t page_words = page_bytes / 4;
constexpr uint32_t meta_arg = get_compile_time_arg_val(0);
constexpr uint32_t refs_arg = get_compile_time_arg_val(1);
constexpr uint32_t parse_arg = get_compile_time_arg_val(2);
constexpr uint32_t sb_dir_arg = get_compile_time_arg_val(3);
constexpr uint32_t wave_arg = get_compile_time_arg_val(4);
constexpr uint32_t done_arg = get_compile_time_arg_val(5);
constexpr uint32_t result_arg = get_compile_time_arg_val(6);

constexpr uint32_t scratch_pages = (sizeof(Av1IntraState) + stack_bytes + page_bytes - 1) / page_bytes;
constexpr uint32_t control_pages = (sizeof(Mailbox) + page_bytes - 1) / page_bytes;
constexpr uint32_t stack_pattern = 0x846feedb;

template <typename Accessor>
struct EventReader {
    const Accessor& acc;
    uint32_t buf_addr, max_pages, budget;
    uint32_t cached_page, cur_page, word_idx;

    Av1Status seek(uint32_t word_pos) {
        const uint32_t page = word_pos / page_words;
        const uint32_t off = word_pos % page_words;
        if (page != cached_page) {
            if (page >= max_pages) return AV1_TRUNCATED;
            noc_async_read_page(page, acc, buf_addr);
            if (!av1_wait::reads_done(budget)) return AV1_TIMEOUT;
            cached_page = page;
        }
        cur_page = page;
        word_idx = off;
        return AV1_OK;
    }

    Av1Status read_words(uint32_t* dst, uint32_t count) {
        const auto* src = reinterpret_cast<const uint32_t*>(buf_addr);
        while (count) {
            if (word_idx == page_words) {
                ++cur_page;
                if (cur_page >= max_pages) return AV1_TRUNCATED;
                noc_async_read_page(cur_page, acc, buf_addr);
                if (!av1_wait::reads_done(budget)) return AV1_TIMEOUT;
                cached_page = cur_page;
                word_idx = 0;
            }
            const uint32_t avail = page_words - word_idx;
            const uint32_t chunk = count < avail ? count : avail;
            for (uint32_t i = 0; i < chunk; ++i) dst[i] = src[word_idx + i];
            word_idx += chunk;
            dst += chunk;
            count -= chunk;
        }
        return AV1_OK;
    }
};

static inline void copy_bytes(uint8_t* dst, const uint8_t* src, uint32_t n) {
    av1_copy(dst, src, n);
}
}

void kernel_main() {
    const auto events_dram = TensorAccessor(TensorAccessorArgs<7>(), get_arg_val<uint32_t>(0), page_bytes);
    const auto meta_dram = TensorAccessor(TensorAccessorArgs<meta_arg>(), get_arg_val<uint32_t>(1), page_bytes);
    const auto refs_dram = TensorAccessor(TensorAccessorArgs<refs_arg>(), get_arg_val<uint32_t>(2), page_bytes);
    const auto parse_hdr = TensorAccessor(TensorAccessorArgs<parse_arg>(), get_arg_val<uint32_t>(3), page_bytes);
    const auto sb_dir_dram = TensorAccessor(TensorAccessorArgs<sb_dir_arg>(), get_arg_val<uint32_t>(4), page_bytes);
    const auto wave_dram = TensorAccessor(TensorAccessorArgs<wave_arg>(), get_arg_val<uint32_t>(5), page_bytes);
    const auto done_dram = TensorAccessor(TensorAccessorArgs<done_arg>(), get_arg_val<uint32_t>(6), page_bytes);
    const auto result = TensorAccessor(TensorAccessorArgs<result_arg>(), get_arg_val<uint32_t>(7), page_bytes);

    const uint32_t work_pages = get_arg_val<uint32_t>(8);
    const uint32_t slot_pages = get_arg_val<uint32_t>(9);
    const uint32_t mailbox_pages = get_arg_val<uint32_t>(10);
    const uint32_t event_max_pages = get_arg_val<uint32_t>(11);
    const uint32_t frame_index = get_arg_val<uint32_t>(12);
    const uint32_t budget = get_arg_val<uint32_t>(13);
    const uint32_t ref_slots = get_arg_val<uint32_t>(14);
    const uint32_t rank = get_arg_val<uint32_t>(15);
    const uint32_t n_workers = get_arg_val<uint32_t>(16);

    const uint32_t wave_tag = AV1_WAVE_TAG_BASE + frame_index + 1;

    av1_wait::control_address() = 0;
    const bool control_reserved = mailbox_pages >= control_pages &&
                                  av1_wait::reserve(control_cb, mailbox_pages, budget);
    const auto abort_startup = [&](Av1Status status) {
        if (control_reserved) av1_wait::publish_control(control_cb, mailbox_pages, av1_wait::aborted);
        if (rank == 0) av1_wait::report_status(result, signature, status, budget);
    };
    if (!slot_pages || !ref_slots || ref_slots > 8 || work_pages < scratch_pages ||
        mailbox_pages < control_pages || !n_workers || rank >= n_workers)
        return abort_startup(AV1_CAPACITY);
    if (!control_reserved || !av1_wait::reserve(ev_cb, 1, budget) ||
        !av1_wait::reserve(dir_cb, 2, budget) ||
        !av1_wait::reserve(sync_cb, 1, budget) ||
        !av1_wait::reserve(picture_cb, slot_pages, budget) ||
        !av1_wait::reserve(scratch_cb, work_pages, budget) ||
        !av1_wait::reserve(refs_cb, ref_slots * slot_pages, budget) ||
        !av1_wait::reserve(ref_meta_cb, 1, budget)) return abort_startup(AV1_TIMEOUT);

    const uint32_t ev_buf = get_write_ptr(ev_cb);
    const uint32_t dir_buf = get_write_ptr(dir_cb);
    const uint32_t sync_buf = get_write_ptr(sync_cb);
    const uint32_t control = get_write_ptr(control_cb);
    const uint32_t picture = get_write_ptr(picture_cb);
    const uint32_t scratch = get_write_ptr(scratch_cb);
    const uint32_t refs_l1 = get_write_ptr(refs_cb);
    const uint32_t meta_l1 = get_write_ptr(ref_meta_cb);

    noc_async_read_page(0, parse_hdr, ev_buf);
    noc_async_read_page(0, sb_dir_dram, dir_buf);
    noc_async_read_page(1, sb_dir_dram, dir_buf + page_bytes);
    if (frame_index > 0) noc_async_read_page(0, meta_dram, meta_l1);
    if (!av1_wait::reads_done(budget)) return abort_startup(AV1_TIMEOUT);

    const auto* ph = reinterpret_cast<const uint32_t*>(ev_buf);
    if (ph[0] != signature || ph[1] != AV1_OK || ph[2] != 1) return abort_startup(AV1_INVALID);
    const uint32_t existing = ph[5];
    const uint32_t existing_index = ph[6];
    const uint32_t refresh = ph[7];
    const uint32_t show = ph[8];
    const uint32_t frame_type = ph[9];
    const uint32_t monochrome = ph[15];
    const uint32_t ref_used_mask = ph[22];

    const auto* dir0 = reinterpret_cast<const Av1SbDirPage0*>(dir_buf);
    const auto* dir1 = reinterpret_cast<const Av1SbDirEntry*>(dir_buf + page_bytes);
    if (!existing && (dir0->magic != signature || dir0->total_sbs > AV1_MAX_SBS || !dir0->num_tiles))
        return abort_startup(AV1_INVALID);
    if (!existing) {
        /* Every tile header carries the full frame dimensions. */
        const auto& tile = dir0->tiles[0];
        const uint32_t stride = (tile.mi_cols * 4u + 63u) & ~63u;
        const uint32_t rows = (tile.mi_rows * 4u + 63u) & ~63u;
        const uint32_t luma = stride * rows;
        const uint32_t bytes = monochrome ? luma : luma + luma / 2;
        if ((bytes + page_bytes - 1) / page_bytes > slot_pages) return abort_startup(AV1_CAPACITY);
    }

    auto* meta = reinterpret_cast<RefSlotMeta*>(meta_l1);
    if (frame_index == 0) {
        auto* mw = reinterpret_cast<uint32_t*>(meta_l1);
        for (uint32_t i = 0; i < page_words; ++i) mw[i] = 0;
    }

    auto* box = reinterpret_cast<Mailbox*>(control);
    {
        auto* bw = reinterpret_cast<uint32_t*>(control);
        for (uint32_t i = 0; i < offsetof(Mailbox, records) / 4; ++i) bw[i] = 0;
    }
    box->state = scratch;
    box->stack_top = scratch + work_pages * page_bytes;
    box->picture = picture;
    box->budget = budget;

    auto* mstack = reinterpret_cast<volatile uint32_t*>(box->stack_top - stack_bytes);
    for (uint32_t i = 0; i < stack_bytes / 4; ++i) mstack[i] = stack_pattern;

    /* Zero L1 picture and modes once before TRISC_MATH starts so borders are never wiped. */
    {
        auto* pw = reinterpret_cast<uint32_t*>(picture);
        for (uint32_t i = 0; i < slot_pages * page_words; ++i) pw[i] = 0;
        auto* st = reinterpret_cast<Av1IntraState*>(scratch);
        auto* mw = reinterpret_cast<uint32_t*>(st->modes);
        for (uint32_t i = 0; i < sizeof(st->modes) / 4; ++i) mw[i] = 0;
    }

    uint32_t existing_buf_addr = picture;
    if (frame_index > 0) {
        uint32_t next_buf = 0;
        for (uint32_t slot = 0; slot < 8; ++slot) {
            if (!meta[slot].valid) continue;
            if (!(ref_used_mask & (1u << slot)) && !(existing && slot == existing_index)) continue;
            if (next_buf >= ref_slots) return abort_startup(AV1_CAPACITY);
            const uint32_t used = (meta[slot].bytes + page_bytes - 1) / page_bytes;
            if (used > slot_pages) return abort_startup(AV1_CAPACITY);
            const uint32_t dst_addr = refs_l1 + next_buf * slot_pages * page_bytes;
            ++next_buf;
            for (uint32_t p = 0; p < used; ++p)
                noc_async_read_page(slot * slot_pages + p, refs_dram, dst_addr + p * page_bytes);
            const uint32_t luma = meta[slot].stride * meta[slot].rows;
            const auto* base = reinterpret_cast<const uint8_t*>(dst_addr);
            box->refs[slot].plane[0] = base;
            box->refs[slot].plane[1] = base + luma;
            box->refs[slot].plane[2] = base + luma + luma / 4;
            box->refs[slot].width = meta[slot].width;
            box->refs[slot].height = meta[slot].height;
            box->refs[slot].stride = meta[slot].stride;
            box->refs[slot].valid = 1;
            if (existing && slot == existing_index) existing_buf_addr = dst_addr;
        }
        if (next_buf && !av1_wait::reads_done(budget)) return abort_startup(AV1_TIMEOUT);
    }

    av1_wait::publish_control(control_cb, mailbox_pages, control);

    const auto push_slot = [&](Record*& out_rec, uint32_t& out_next) -> uint32_t {
        const uint32_t next = box->ready + 1;
        if (next > queue_size && !av1_wait::until(av1_wait::cycles64(), budget, [&] {
                return box->completed >= next - queue_size || box->consumer_status;
            })) return AV1_TIMEOUT;
        if (box->consumer_status) return box->consumer_status;
        out_rec = &box->records[(next - 1) % queue_size];
        out_next = next;
        return AV1_OK;
    };

    const auto wait_math_idle = [&]() -> uint32_t {
        if (av1_wait::until(av1_wait::cycles64(), budget, [&] {
                return box->completed == box->ready || box->consumer_status;
            })) return box->consumer_status;
        return AV1_TIMEOUT;
    };

    const uint64_t start_cycles = av1_wait::cycles64();
    uint32_t status = AV1_OK;
    auto* state = reinterpret_cast<Av1IntraState*>(scratch);

    if (!existing) {
        const uint32_t sb_rows = dir0->sb_rows;
        const uint32_t sb_cols = dir0->sb_cols;
        const uint32_t sb_mi = dir0->sb_mi;
        const uint32_t sb_px = sb_mi * 4;
        uint32_t cur_tile = UINT32_MAX;
        EventReader<decltype(events_dram)> reader = {
            events_dram, ev_buf, event_max_pages, budget, UINT32_MAX, 0, page_words
        };

        for (uint32_t sb_r = rank; sb_r < sb_rows && status == AV1_OK; sb_r += n_workers) {
            for (uint32_t sb_c = 0; sb_c < sb_cols && status == AV1_OK; ++sb_c) {
                const uint32_t idx = sb_r * sb_cols + sb_c;
                const auto& sbe = dir1[idx];
                const uint32_t tile_id = sbe.tile_idx & 0xffffu;
                const bool needs_above = (sbe.tile_idx & AV1_SB_FLAG_NEEDS_ABOVE) != 0;
                if (tile_id >= dir0->num_tiles) { status = AV1_INVALID; break; }
                const auto& tile = dir0->tiles[tile_id];

                if (cur_tile != tile_id) {
                    Record* rec = nullptr;
                    uint32_t next = 0;
                    status = push_slot(rec, next);
                    if (status != AV1_OK) break;
                    rec->event = AV1_RECON_TILE;
                    rec->has_payload = false;
                    rec->header.tile = tile;
                    av1_wait::publish(box->ready, next);
                    status = wait_math_idle();
                    if (status != AV1_OK) break;
                    cur_tile = tile_id;
                }

                const uint32_t tile_sb_r0 = tile.row_start / sb_mi;
                const uint32_t tile_sb_r1 = (tile.row_end + sb_mi - 1) / sb_mi;
                const uint32_t tile_sb_c0 = tile.col_start / sb_mi;
                const uint32_t tile_sb_c1 = (tile.col_end + sb_mi - 1) / sb_mi;
                const uint32_t stride = state->stride;
                const uint32_t rows = state->height;

                /* Wavefront import: only wait if this SB has intra/interintra needing above pixels. */
                if (n_workers > 1 && needs_above && sb_r > tile_sb_r0) {
                    const uint32_t first = sb_c > tile_sb_c0 ? sb_c - 1 : sb_c;
                    const uint32_t last = sb_c + 1 < tile_sb_c1 ? sb_c + 1 : sb_c;
                    for (uint32_t col = first; col <= last && status == AV1_OK; ++col) {
                        const uint32_t peer = (sb_r - 1) * sb_cols + col;
                        const uint64_t t0 = av1_wait::cycles64();
                        auto* ws = reinterpret_cast<const volatile Av1WaveSync*>(sync_buf);
                        bool ok = false;
                        do {
                            noc_async_read_page(peer, wave_dram, sync_buf);
                            if (!av1_wait::reads_done(budget)) { status = AV1_TIMEOUT; break; }
                            if (ws->tag == wave_tag) { ok = true; break; }
                            for (volatile uint32_t d = 0; d < 16; ++d) {}
                        } while (av1_wait::cycles64() - t0 < budget);
                        if (!ok) { if (status == AV1_OK) status = AV1_TIMEOUT; break; }

                        const auto* wsc = reinterpret_cast<const Av1WaveSync*>(sync_buf);
                        const uint32_t x0 = col * sb_px;
                        const uint32_t y_above = sb_r * sb_px - 1;
                        const uint32_t copy_w = (x0 + sb_px <= stride) ? sb_px : (stride - x0);
                        copy_bytes(state->frame[0] + y_above * stride + x0, wsc->y, copy_w);
                        if (!monochrome) {
                            const uint32_t cstride = stride / 2;
                            const uint32_t cx0 = x0 / 2, cy_above = sb_r * (sb_px / 2) - 1;
                            copy_bytes(state->frame[1] + cy_above * cstride + cx0, wsc->u, copy_w / 2);
                            copy_bytes(state->frame[2] + cy_above * cstride + cx0, wsc->v, copy_w / 2);
                        }
                        if (col == sb_c) {
                            const uint32_t mi_cols = tile.mi_cols;
                            const uint32_t mc0 = sb_c * sb_mi;
                            const uint32_t mc_w = (mc0 + sb_mi <= mi_cols) ? sb_mi : (mi_cols - mc0);
                            const uint32_t mr0 = sb_r * sb_mi - 2;
                            for (uint32_t p = 0; p < 2; ++p) {
                                copy_bytes(&state->modes[p][(mr0 + 0) * mi_cols + mc0], wsc->modes[p][0], mc_w);
                                copy_bytes(&state->modes[p][(mr0 + 1) * mi_cols + mc0], wsc->modes[p][1], mc_w);
                            }
                        }
                    }
                    if (status != AV1_OK) break;
                }

                /* Stream this SB's syntax + residual events to TRISC_MATH. */
                if (sbe.word_count) {
                    status = reader.seek(sbe.start_word);
                    uint32_t rem = sbe.word_count;
                    while (rem && status == AV1_OK) {
                        uint32_t hdr[3] = {0, 0, 0};
                        status = reader.read_words(hdr, 3);
                        if (status != AV1_OK) break;
                        const uint32_t event = hdr[0], hw = hdr[1], pw = hdr[2];
                        if (hw > sizeof(Header) / 4 || pw > 1024 || 3 + hw + pw > rem) {
                            status = AV1_INVALID;
                            break;
                        }
                        Record* rec = nullptr;
                        uint32_t next = 0;
                        status = push_slot(rec, next);
                        if (status != AV1_OK) break;
                        rec->event = static_cast<Av1ReconEvent>(event);
                        rec->has_payload = pw != 0;
                        if (hw) {
                            status = reader.read_words(reinterpret_cast<uint32_t*>(&rec->header), hw);
                            if (status != AV1_OK) break;
                        }
                        if (pw) {
                            status = reader.read_words(reinterpret_cast<uint32_t*>(rec->payload), pw);
                            if (status != AV1_OK) break;
                        }
                        av1_wait::publish(box->ready, next);
                        rem -= (3 + hw + pw);
                    }
                }
                if (status != AV1_OK) break;

                /* Only stall & export wave_sync if a child SB in the next row needs above borders. */
                if (n_workers > 1 && sb_r + 1 < tile_sb_r1) {
                    const uint32_t below_idx = (sb_r + 1) * sb_cols + sb_c;
                    bool below_needs = (dir1[below_idx].tile_idx & AV1_SB_FLAG_NEEDS_ABOVE) != 0;
                    if (!below_needs && sb_c > tile_sb_c0) {
                        below_needs = (dir1[below_idx - 1].tile_idx & AV1_SB_FLAG_NEEDS_ABOVE) != 0;
                    }
                    if (!below_needs && sb_c + 1 < tile_sb_c1) {
                        below_needs = (dir1[below_idx + 1].tile_idx & AV1_SB_FLAG_NEEDS_ABOVE) != 0;
                    }
                    if (below_needs) {
                        status = wait_math_idle();
                        if (status != AV1_OK) break;
                        auto* ws = reinterpret_cast<Av1WaveSync*>(sync_buf);
                        ws->tag = wave_tag;
                        ws->pad = 0;
                        const uint32_t x0 = sb_c * sb_px;
                        const uint32_t y_bot = (sb_r + 1) * sb_px - 1;
                        if (y_bot < rows) {
                            const uint32_t copy_w = (x0 + sb_px <= stride) ? sb_px : (stride - x0);
                            copy_bytes(ws->y, state->frame[0] + y_bot * stride + x0, copy_w);
                            if (!monochrome) {
                                const uint32_t cstride = stride / 2;
                                const uint32_t cx0 = x0 / 2, cy_bot = (sb_r + 1) * (sb_px / 2) - 1;
                                copy_bytes(ws->u, state->frame[1] + cy_bot * cstride + cx0, copy_w / 2);
                                copy_bytes(ws->v, state->frame[2] + cy_bot * cstride + cx0, copy_w / 2);
                            }
                            const uint32_t mi_cols = tile.mi_cols;
                            const uint32_t mc0 = sb_c * sb_mi;
                            const uint32_t mc_w = (mc0 + sb_mi <= mi_cols) ? sb_mi : (mi_cols - mc0);
                            const uint32_t mr0 = (sb_r + 1) * sb_mi - 2;
                            for (uint32_t p = 0; p < 2; ++p) {
                                copy_bytes(ws->modes[p][0], &state->modes[p][(mr0 + 0) * mi_cols + mc0], mc_w);
                                copy_bytes(ws->modes[p][1], &state->modes[p][(mr0 + 1) * mi_cols + mc0], mc_w);
                            }
                        }
                        av1_wait::fence();
                        noc_async_write_page(idx, wave_dram, sync_buf);
                        if (!av1_wait::writes_done(budget)) { status = AV1_TIMEOUT; break; }
                    }
                }
            }
            /* Wait for TRISC_MATH to finish the SB row before flushing to recon_dev. */
            if (n_workers > 1 && status == AV1_OK) {
                status = wait_math_idle();
            }
            /* Flush finished SB row to recon_dev (64B-aligned disjoint row range). */
            if (n_workers > 1 && status == AV1_OK) {
                const uint32_t stride = state->stride;
                const uint32_t rows = state->height;
                const uint32_t y0 = sb_r * sb_px;
                const uint32_t h_rows = (y0 + sb_px <= rows) ? sb_px : (rows - y0);
                av1_wait::write_dram_bytes(result, 1, y0 * stride, picture + y0 * stride, h_rows * stride);
                if (!monochrome) {
                    const uint32_t luma = stride * rows;
                    const uint32_t cstride = stride / 2;
                    const uint32_t cy0 = y0 / 2, ch = h_rows / 2;
                    av1_wait::write_dram_bytes(result, 1, luma + cy0 * cstride,
                                               picture + luma + cy0 * cstride, ch * cstride);
                    av1_wait::write_dram_bytes(result, 1, luma + luma / 4 + cy0 * cstride,
                                               picture + luma + luma / 4 + cy0 * cstride, ch * cstride);
                }
                if (!av1_wait::writes_done(budget)) status = AV1_TIMEOUT;
            }
        }
    }

    if (status == AV1_OK) {
        Record* rec = nullptr;
        uint32_t next = 0;
        status = push_slot(rec, next);
        if (status == AV1_OK) {
            rec->event = AV1_RECON_END;
            rec->has_payload = false;
            av1_wait::publish(box->ready, next);
            status = wait_math_idle();
        }
    }
    uint32_t recon_cycles = static_cast<uint32_t>(av1_wait::cycles64() - start_cycles);
    if (status != AV1_OK) av1_wait::publish(box->producer_status, status);

    uint32_t untouched = 0;
    while (untouched < stack_bytes / 4 && mstack[untouched] == stack_pattern) ++untouched;
    if (status == AV1_OK && !untouched) status = AV1_CAPACITY;
    const uint32_t stack_used = stack_bytes - 4 * untouched;

    uint32_t width = box->width, height = box->height, stride = box->stride, rows = box->rows;
    uint32_t picture_bytes = box->picture_bytes;
    uint32_t blocks = box->counts.blocks, transforms = box->counts.transforms;
    uint32_t ic[10] = {
        box->inter_counts.inter_blocks, box->inter_counts.compound_blocks,
        box->inter_counts.obmc_blocks, box->inter_counts.local_warp_blocks,
        box->inter_counts.global_warp_blocks, box->inter_counts.wedge_blocks,
        box->inter_counts.diffwtd_blocks, box->inter_counts.distwtd_blocks,
        box->inter_counts.interintra_blocks, box->inter_counts.scaled_blocks,
    };

    if (n_workers > 1 && rank > 0) {
        auto* wd = reinterpret_cast<Av1WorkerDone*>(sync_buf);
        wd->tag = wave_tag;
        wd->status = status;
        wd->recon_cycles = recon_cycles;
        wd->stack_used = stack_used;
        wd->width = width; wd->height = height; wd->stride = stride; wd->rows = rows;
        wd->picture_bytes = picture_bytes; wd->monochrome = monochrome;
        wd->counts_blocks = blocks; wd->counts_transforms = transforms;
        for (uint32_t i = 0; i < 10; ++i) wd->inter_counts[i] = ic[i];
        av1_wait::fence();
        noc_async_write_page(rank, done_dram, sync_buf);
        av1_wait::writes_done(budget);
        return;
    }

    uint32_t max_cycles = recon_cycles;
    uint32_t max_stack = stack_used;
    if (n_workers > 1) {
        for (uint32_t k = 1; k < n_workers; ++k) {
            const uint64_t t0 = av1_wait::cycles64();
            auto* wd = reinterpret_cast<const volatile Av1WorkerDone*>(sync_buf);
            bool ok = false;
            do {
                noc_async_read_page(k, done_dram, sync_buf);
                if (!av1_wait::reads_done(budget)) { status = AV1_TIMEOUT; break; }
                if (wd->tag == wave_tag) { ok = true; break; }
                for (volatile uint32_t d = 0; d < 64; ++d) {}
            } while (av1_wait::cycles64() - t0 < budget);
            if (!ok) { if (status == AV1_OK) status = AV1_TIMEOUT; break; }
            const auto* wdc = reinterpret_cast<const Av1WorkerDone*>(sync_buf);
            if (status == AV1_OK && wdc->status != AV1_OK) status = wdc->status;
            if (wdc->recon_cycles > max_cycles) max_cycles = wdc->recon_cycles;
            if (wdc->stack_used > max_stack) max_stack = wdc->stack_used;
            blocks += wdc->counts_blocks;
            transforms += wdc->counts_transforms;
            for (uint32_t i = 0; i < 10; ++i) ic[i] += wdc->inter_counts[i];
        }
    }

    if (status != AV1_OK) {
        av1_wait::report_status(result, signature, status, budget);
        return;
    }

    uint32_t pic_src_addr = picture;
    if (existing) {
        if (existing_index >= 8 || !meta[existing_index].valid) status = AV1_INVALID;
        else {
            width = meta[existing_index].width;
            height = meta[existing_index].height;
            stride = meta[existing_index].stride;
            rows = meta[existing_index].rows;
            picture_bytes = meta[existing_index].bytes;
            pic_src_addr = existing_buf_addr;
            const uint32_t used = (picture_bytes + page_bytes - 1) / page_bytes;
            if (used > slot_pages) status = AV1_CAPACITY;
            else if (refresh) {
                for (uint32_t i = 0; i < 8; ++i) {
                    if (!(refresh & (1u << i)) || i == existing_index) continue;
                    meta[i] = meta[existing_index];
                    for (uint32_t p = 0; p < used; ++p)
                        noc_async_write_page(i * slot_pages + p, refs_dram, pic_src_addr + p * page_bytes);
                }
                av1_wait::fence();
                noc_async_write_page(0, meta_dram, meta_l1);
            }
        }
    }

    auto* out = reinterpret_cast<uint32_t*>(control);
    for (uint32_t i = 0; i < page_words; ++i) out[i] = 0;
    out[0] = signature;
    out[1] = status;
    out[2] = 1;
    out[3] = width;
    out[4] = height;
    out[5] = stride;
    out[6] = rows;
    out[7] = monochrome;
    out[8] = frame_type;
    out[9] = max_cycles;
    out[10] = (1 + 2 + 1 + mailbox_pages + slot_pages + work_pages + ref_slots * slot_pages + 2) * page_bytes;
    out[11] = max_stack;
    out[12] = n_workers;
    out[14] = blocks;
    out[15] = transforms;
    for (uint32_t i = 0; i < 10; ++i) out[18 + i] = ic[i];
    out[34] = refresh;
    out[35] = show;
    out[36] = existing;

    if (status == AV1_OK) {
        const uint32_t used = (picture_bytes + page_bytes - 1) / page_bytes;
        if (used > slot_pages) {
            av1_wait::report_status(result, signature, AV1_CAPACITY, budget);
            return;
        }
        if (n_workers == 1 || existing) {
            for (uint32_t i = 0; i < used; ++i)
                noc_async_write_page(1 + i, result, pic_src_addr + i * page_bytes);
        }
        if (frame_index == 0 && !existing) {
            av1_wait::fence();
            noc_async_write_page(0, meta_dram, meta_l1);
        }
        if (!av1_wait::writes_done(budget)) {
            av1_wait::report_status(result, signature, AV1_TIMEOUT, budget);
            return;
        }
    }
    av1_wait::fence();
    noc_async_write_page(0, result, control);
    if (!av1_wait::writes_done(budget)) av1_wait::report_status(result, signature, AV1_TIMEOUT, budget);
}
