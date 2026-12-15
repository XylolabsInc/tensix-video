// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("O2")
// H264_WORKER_SOURCE

static __attribute__((noinline)) bool worker_read_mb_row(WorkerWork& w, unsigned slot, unsigned my, H264Mb* dst) {
    return worker_dram_read(get_arg_val<uint32_t>(W_Motion), slot * w.motion_pages + my * w.row_motion_pages,
                            w.row_motion_pages, reinterpret_cast<uint32_t>(dst));
}

static __attribute__((noinline)) bool worker_write_pixel_row(WorkerWork& w, unsigned slot, unsigned my) {
    unsigned h = w.picture.height;
    uint32_t pix = get_arg_val<uint32_t>(W_Pixels);
    for (unsigned p = 0; p < 3u; ++p) {
        unsigned n = p ? 8u : 16u;
        unsigned stride = n * w.picture.width;
        unsigned rp = p ? w.c_row_pages : w.y_row_pages;
        unsigned base = slot * w.pixel_pages;
        if (p == 1u) base += h * w.y_row_pages;
        else if (p == 2u) base += h * (w.y_row_pages + w.c_row_pages);
        if (!worker_dram_write(pix, base + my * rp, rp,
                               reinterpret_cast<uint32_t>(w.plane[p] + 4u * stride))) return false;
    }
    return true;
}

static inline void copy_u32(void* dst, const void* src, unsigned words) {
    auto* d = static_cast<uint32_t*>(dst);
    const auto* s = static_cast<const uint32_t*>(src);
    while (words >= 4u) {
        d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        d += 4; s += 4; words -= 4u;
    }
    while (words--) *d++ = *s++;
}

static inline void copy_recon_border_col(WorkerWork& w, const ReconBorder* borders, unsigned col) {
    const auto& b = borders[col];
    unsigned w_mbs = w.picture.width;
    copy_u32(w.plane[0] + 3u * (16u * w_mbs) + 16u * col, b.y, 4u);
    copy_u32(w.plane[1] + 3u * (8u * w_mbs) + 8u * col, b.u, 2u);
    copy_u32(w.plane[2] + 3u * (8u * w_mbs) + 8u * col, b.v, 2u);
}

static inline void pack_recon_border(WorkerWork& w, unsigned mx) {
    unsigned w_mbs = w.picture.width;
    copy_u32(w.recon_tx.y, w.plane[0] + 19u * (16u * w_mbs) + 16u * mx, 4u);
    copy_u32(w.recon_tx.u, w.plane[1] + 11u * (8u * w_mbs) + 8u * mx, 2u);
    copy_u32(w.recon_tx.v, w.plane[2] + 11u * (8u * w_mbs) + 8u * mx, 2u);
}

static inline void unpack_deblock_border(WorkerWork& w, const DeblockBorder& b,
                                         unsigned mx, unsigned my) {
    unsigned w_mbs = w.picture.width;
    unsigned y_str = 16u * w_mbs, c_str = 8u * w_mbs;
    for (unsigned r = 0; r < 4u; ++r) {
        copy_u32(w.plane[0] + r * y_str + 16u * mx, b.y + r * 16u, 4u);
        copy_u32(w.plane[1] + r * c_str + 8u * mx, b.u + r * 8u, 2u);
        copy_u32(w.plane[2] + r * c_str + 8u * mx, b.v + r * 8u, 2u);
    }
    w.filter_rows[(my - 1u) & 1u][mx] = b.filter;
}

static inline void pack_deblock_border(WorkerWork& w, unsigned mx, unsigned my) {
    unsigned w_mbs = w.picture.width;
    unsigned y_str = 16u * w_mbs, c_str = 8u * w_mbs;
    for (unsigned r = 0; r < 4u; ++r) {
        copy_u32(w.deblock_tx.y + r * 16u, w.plane[0] + (16u + r) * y_str + 16u * mx, 4u);
        copy_u32(w.deblock_tx.u + r * 8u, w.plane[1] + (8u + r) * c_str + 8u * mx, 2u);
        copy_u32(w.deblock_tx.v + r * 8u, w.plane[2] + (8u + r) * c_str + 8u * mx, 2u);
    }
    w.deblock_tx.filter = w.filter_rows[my & 1u][mx];
}

static inline void pack_bot3(WorkerWork& w) {
    unsigned w_mbs = w.picture.width;
    unsigned y_words = 12u * w_mbs;
    unsigned c_words = 6u * w_mbs;
    uint32_t* dst = reinterpret_cast<uint32_t*>(w.bot3_tx);
    copy_u32(dst, w.plane[0] + 16u * w_mbs, y_words);
    dst += y_words;
    copy_u32(dst, w.plane[1] + 8u * w_mbs, c_words);
    dst += c_words;
    copy_u32(dst, w.plane[2] + 8u * w_mbs, c_words);
}

static inline void unpack_bot3(WorkerWork& w, const uint8_t* src_b) {
    unsigned w_mbs = w.picture.width;
    unsigned y_words = 12u * w_mbs;
    unsigned c_words = 6u * w_mbs;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(src_b);
    copy_u32(w.plane[0] + 17u * (16u * w_mbs), src, y_words);
    src += y_words;
    copy_u32(w.plane[1] + 9u * (8u * w_mbs), src, c_words);
    src += c_words;
    copy_u32(w.plane[2] + 9u * (8u * w_mbs), src, c_words);
}

static __attribute__((noinline)) void recon_mb(WorkerWork& w, unsigned addr, unsigned mx, unsigned my) {
    const uint32_t start = wall_ticks();
    auto& stats = *w.result;
    const auto& mb = w.mb_job.mb;
    w.address = addr;
    w.mx = mx;
    w.my = my;

    if (mb.kind == H264_PCM) {
        ++stats.pcm;
        for (unsigned p = 0; p < 3u; ++p) {
            const unsigned n = p ? 8u : 16u;
            const unsigned stride = n * w.picture.width;
            const auto* raw = w.mb_job.data.pcm + plane_offset(p);
            uint8_t* dst = w.plane[p] + 4u * stride + n * mx;
            for (unsigned y = 0; y < n; ++y)
                copy_u32(dst + y * stride, raw + y * n, n >> 2);
        }
        stats.intra_ticks += wall_ticks() - start;
        return;
    }

    bool bypass = w.slice.bypass && !mb.qp;
    stats.bypass += bypass;
    bool has_res = w.mb_job.res_mode == 1u;
    if (has_res) {
        residual(w, mb, w.mb_job.data.level, bypass);
    }

    if (!is_intra(mb)) {
        ++stats.inter;
        interpolate_inter(w, mb, has_res);
        stats.inter_ticks += wall_ticks() - start;
        return;
    }

    stats.i4 += mb.kind == H264_I4;
    stats.i8 += mb.kind == H264_I8;
    stats.i16 += mb.kind == H264_I16;
    MbAvail av = compute_mb_avail(w);
    predict_luma(w, av, mb, bypass, has_res);
    unsigned chroma = unsigned(mb.chroma_mode);
    stats.modes_chroma |= 1u << chroma;
    unsigned mode = chroma == 0 ? 2u : chroma == 2u ? 0u : chroma;
    const Block uv[] = {{1, 0, 0, 8, 0, mode}, {2, 0, 0, 8, 0, mode}};
    predict(w, av, uv, 2u, bypass, has_res);
    stats.intra_ticks += wall_ticks() - start;
}

extern "C" __attribute__((used, noinline)) uint32_t worker_run(WorkerWork* work) {
    auto& w = *work;
    auto& stats = *w.result;
    const uint32_t ep = w.epoch;
    uint32_t sync_base = reinterpret_cast<uint32_t>(w.sync);

    uint32_t go_val = 0;
    {
        const uint32_t start = wall_ticks();
        const uint32_t start_u = wall_units();
        for (;;) {
            invalidate_l1_cache();
            go_val = w.sync->go;
            if ((go_val >> 16) == ep) {
                stats.wait_ticks += wall_ticks() - start;
                break;
            }
            if (w.sync->abort == ep || uint32_t(wall_units() - start_u) >= WAIT_TIMEOUT_UNITS) {
                stats.wait_ticks += wall_ticks() - start;
                stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                return stats.status != 0;
            }
        }
    }
    if ((go_val & 0xffffu) == 0) {
        return 0;
    }

    const uint32_t work_start = wall_ticks();
    if (!worker_dram_read(get_arg_val<uint32_t>(W_Slices), MAX_SLICES * SLICE_PAGES, 1,
                          reinterpret_cast<uint32_t>(&w.pic_hdr))) {
        stats.status = H264_TIMEOUT;
        return 1;
    }

    w.picture.width = uint16_t(w.pic_hdr.width_mbs);
    w.picture.height = uint16_t(w.pic_hdr.height_mbs);
    w.picture.capacity = w.pic_hdr.capacity;
    w.picture.poc = w.pic_hdr.poc;
    w.dst_slot = w.pic_hdr.dst_slot;
    w.y_row_pages = w.pic_hdr.y_row_pages;
    w.c_row_pages = w.pic_hdr.c_row_pages;
    w.row_motion_pages = w.pic_hdr.row_motion_pages;
    w.pixel_pages = w.pic_hdr.pixel_pages;
    w.motion_pages = w.pic_hdr.motion_pages;
    w.active_workers = w.pic_hdr.active_workers;
    w.cur_slice_idx = ~0u;

    const unsigned width = w.picture.width;
    const unsigned height = w.picture.height;
    const unsigned nw = w.active_workers;
    const unsigned prev_wid = (w.wid + nw - 1u) % nw;
    const unsigned next_wid = (w.wid + 1u) % nw;
    w.next_comm_noc = peer_noc_addr(next_wid, w.comm_addr, w.grid_x);
    w.next_sync_noc = peer_noc_addr(next_wid, sync_base, w.grid_x);
    w.prev_comm_noc = peer_noc_addr(prev_wid, w.comm_addr, w.grid_x);
    w.prev_sync_noc = peer_noc_addr(prev_wid, sync_base, w.grid_x);

    for (unsigned my = w.wid; my < height; my += nw) {
        const unsigned slot = my / nw;
        const unsigned prev_slot = my > 0 ? (my - 1u) / nw : 0u;
        const unsigned next_slot = (my + 1u) / nw;

        if (!wait_epoch_col(&w.sync->row_parsed[slot], ep, 1u, &w.sync->abort, stats.wait_ticks)) {
            stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
            break;
        }
        if (my > 0 && !worker_read_mb_row(w, w.dst_slot, my - 1u, w.mb_rows[(my - 1u) & 1u]))
            goto dma_timeout;

        const auto* top_recon_ptr = reinterpret_cast<const ReconBorder*>(
            w.comm_addr + w.top_recon_off + slot * w.top_recon_slot_bytes);
        const auto* top_deb_ptr = reinterpret_cast<const DeblockBorder*>(
            w.comm_addr + w.top_deblock_off + slot * w.top_deblock_slot_bytes);
        const uint64_t next_recon_base = w.next_comm_noc + w.top_recon_off + next_slot * w.top_recon_slot_bytes;
        const uint64_t next_deb_base = w.next_comm_noc + w.top_deblock_off + next_slot * w.top_deblock_slot_bytes;
        const uint64_t next_recon_flag = w.next_sync_noc + uint32_t(offsetof(SyncPage, row_recon)) + 4u * next_slot;
        const uint64_t next_deb_flag = w.next_sync_noc + uint32_t(offsetof(SyncPage, row_deblock)) + 4u * next_slot;

        auto deblock_col = [&](unsigned col) -> bool {
            if (my > 0) {
                if (!wait_epoch_col(&w.sync->row_deblock[slot], ep, col + 1u, &w.sync->abort, stats.wait_ticks)) {
                    stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                    return false;
                }
                invalidate_l1_cache();
                unpack_deblock_border(w, top_deb_ptr[col], col, my);
            }
            if (w.filter_rows[my & 1u][col].mode != 1) {
                const uint32_t dstart = wall_ticks();
                filter_direction(w, col, my, true);
                filter_direction(w, col, my, false);
                stats.deblock_ticks += wall_ticks() - dstart;
            }
            if (my + 1u < height && col > 0) {
                unsigned done_col = col - 1u;
                pack_deblock_border(w, done_col, my);
                if (!peer_write_and_notify_noc(next_deb_base + done_col * sizeof(DeblockBorder),
                                               reinterpret_cast<uint32_t>(&w.deblock_tx), sizeof(DeblockBorder),
                                               next_deb_flag, (ep << 16) | (done_col + 1u))) {
                    stats.status = H264_TIMEOUT;
                    return false;
                }
            }
            return true;
        };

        unsigned recon_copied = 0u;
        // Fused Diagonal Wavefront: Recon(my, mx) followed immediately by Deblock(my, mx-1)
        for (unsigned mx = 0; mx < width; ++mx) {
            if (mx > 0) {
                if (!wait_epoch_col(&w.sync->row_parsed[slot], ep, mx + 1u, &w.sync->abort, stats.wait_ticks)) {
                    stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                    goto done;
                }
            }

            unsigned addr = my * width + mx;
            unsigned job_dst = reinterpret_cast<uint32_t>(&w.mb_job);
            const uint32_t jobs = get_arg_val<uint32_t>(W_Jobs);
            if (!worker_dram_read(jobs, addr * JOB_PAGES, 1u, job_dst)) goto dma_timeout;
            if (w.mb_job.pages_used > 1u &&
                !worker_dram_read(jobs, addr * JOB_PAGES + 1u, 1u, job_dst + PAGE)) goto dma_timeout;

            w.mb_rows[my & 1u][mx] = w.mb_job.mb;
            w.filter_rows[my & 1u][mx] = w.mb_job.filter;

            if (w.mb_job.slice_idx != w.cur_slice_idx) {
                unsigned sbase = w.mb_job.slice_idx * SLICE_PAGES;
                unsigned sdst = reinterpret_cast<uint32_t>(&w.slice);
                if (!worker_dram_read(get_arg_val<uint32_t>(W_Slices), sbase, SLICE_PAGES, sdst)) goto dma_timeout;
                w.cur_slice_idx = w.mb_job.slice_idx;
            }

            // Lazy top-border wait: only Intra (non-PCM) MBs read row my-1 unfiltered pixels.
            if (my > 0 && w.mb_job.mb.kind < H264_PCM) {
                unsigned need_col = mx + 2u <= width ? mx + 2u : width;
                if (recon_copied < need_col) {
                    if (!wait_epoch_col(&w.sync->row_recon[slot], ep, need_col, &w.sync->abort, stats.wait_ticks)) {
                        stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                        goto done;
                    }
                    invalidate_l1_cache();
                    unsigned start_col = mx > 0 ? mx - 1u : 0u;
                    if (recon_copied > start_col) start_col = recon_copied;
                    for (unsigned c = start_col; c < need_col; ++c)
                        copy_recon_border_col(w, top_recon_ptr, c);
                    recon_copied = need_col;
                }
            }

            recon_mb(w, addr, mx, my);
            if (stats.status) goto done;

            if (my + 1u < height) {
                pack_recon_border(w, mx);
                if (!peer_write_and_notify_noc(next_recon_base + mx * sizeof(ReconBorder),
                                               reinterpret_cast<uint32_t>(&w.recon_tx), sizeof(ReconBorder),
                                               next_recon_flag, (ep << 16) | (mx + 1u))) goto dma_timeout;
            }

            if (mx > 0) {
                if (!deblock_col(mx - 1u)) goto done;
            }
        }
        if (!deblock_col(width - 1u)) goto done;
        if (my + 1u < height) {
            unsigned last_col = width - 1u;
            pack_deblock_border(w, last_col, my);
            if (!peer_write_and_notify_noc(next_deb_base + last_col * sizeof(DeblockBorder),
                                           reinterpret_cast<uint32_t>(&w.deblock_tx), sizeof(DeblockBorder),
                                           next_deb_flag, (ep << 16) | width)) goto dma_timeout;
        }

        // Phase 3: Push finalized bottom 3 rows back to row my-1, await bot3 for row my, write DRAM
        if (my > 0) {
            pack_bot3(w);
            uint64_t prev_flag = w.prev_sync_noc + uint32_t(offsetof(SyncPage, row_bot_done)) + 4u * prev_slot;
            if (!peer_write_and_notify_noc(w.prev_comm_noc + w.bot3_off,
                                           reinterpret_cast<uint32_t>(w.bot3_tx),
                                           w.bot3_bytes, prev_flag, ep)) goto dma_timeout;
        }
        if (my + 1u < height) {
            if (!wait_eq(&w.sync->row_bot_done[slot], ep, &w.sync->abort, ep, stats.wait_ticks)) {
                stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                goto done;
            }
            invalidate_l1_cache();
            unpack_bot3(w, reinterpret_cast<const uint8_t*>(w.comm_addr + w.bot3_off));
        }

        if (!worker_write_pixel_row(w, w.dst_slot, my)) goto dma_timeout;
        ++stats.rows_done;
    }

done:
    if (!stats.status && !drain_writes()) goto dma_timeout;
    stats.total_ticks = wall_ticks() - work_start;
    return 1;

dma_timeout:
    stats.status = H264_TIMEOUT;
    stats.total_ticks = wall_ticks() - work_start;
    return 1;
}

__attribute__((naked, noinline, noipa)) static uint32_t on_stack(WorkerWork*, uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a1\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, worker_run\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

void kernel_main() {
    constexpr unsigned cp = get_compile_time_arg_val(0);
    unsigned rank = get_arg_val<uint32_t>(W_Rank);

    auto code = TensorAccessor(TensorAccessorArgs<2>(), get_arg_val<uint32_t>(W_Program), TILE_BYTES);
    cb_reserve_back(6, cp);
    unsigned image = get_write_ptr(6);
    for (unsigned i = 0; i < cp; ++i) noc_async_read_page(i, code, image + TILE_BYTES * i);
    const bool image_ready = drain_reads();
    // On timeout compute receives only the stop command.
    mem_fence();
    cb_push_back(6, cp);

    cb_reserve_back(5, get_arg_val<uint32_t>(W_ArenaPages));
    unsigned base = get_write_ptr(5);
    unsigned stack = base;
    unsigned work_base = stack + STACK_BYTES;
    unsigned output = work_base + PAGE * pages(sizeof(WorkerWork));

    auto* w = reinterpret_cast<WorkerWork*>(work_base);
    auto* stats = reinterpret_cast<WorkerStats*>(output);
    w->sync = reinterpret_cast<SyncPage*>(get_arg_val<uint32_t>(W_Sync));
    w->comm_addr = get_arg_val<uint32_t>(W_Comm);
    w->rank = rank;
    w->wid = rank;
    w->max_width = get_arg_val<uint32_t>(W_MaxWidth);
    w->pixel_pages = get_arg_val<uint32_t>(W_PixelPages);
    w->motion_pages = get_arg_val<uint32_t>(W_MotionPages);
    w->epoch = get_arg_val<uint32_t>(W_Epoch);
    w->top_recon_off = get_arg_val<uint32_t>(W_TopReconOff);
    w->top_deblock_off = get_arg_val<uint32_t>(W_TopDeblockOff);
    w->bot3_off = get_arg_val<uint32_t>(W_Bot3Off);
    w->top_recon_slot_bytes = get_arg_val<uint32_t>(W_TopReconSlotBytes);
    w->top_deblock_slot_bytes = get_arg_val<uint32_t>(W_TopDeblockSlotBytes);
    w->bot3_bytes = get_arg_val<uint32_t>(W_Bot3Bytes);
    w->grid_x = get_arg_val<uint32_t>(W_GridX);
    w->num_workers = get_arg_val<uint32_t>(W_NumWorkers);
    w->parser_rank = get_arg_val<uint32_t>(W_ParserRank);

    unsigned row_mp = pages(w->max_width * sizeof(H264Mb));
    unsigned filt_p = pages(w->max_width * sizeof(FilterMb));
    unsigned y_rp = pages(256u * w->max_width);
    unsigned c_rp = pages(64u * w->max_width);
    unsigned y_plane_p = pages(4u * 16u * w->max_width) + y_rp;
    unsigned c_plane_p = pages(4u * 8u * w->max_width) + c_rp;
    unsigned bot3_p = pages(w->bot3_bytes);

    unsigned mb0 = output + PAGE;
    unsigned mb1 = mb0 + PAGE * row_mp;
    unsigned flt0 = mb1 + PAGE * row_mp;
    unsigned flt1 = flt0 + PAGE * filt_p;
    unsigned plane0 = flt1 + PAGE * filt_p;
    unsigned plane1 = plane0 + PAGE * y_plane_p;
    unsigned plane2 = plane1 + PAGE * c_plane_p;
    unsigned bot3_tx = plane2 + PAGE * c_plane_p;
    unsigned cache = bot3_tx + PAGE * bot3_p;

    w->mb_rows[0] = reinterpret_cast<H264Mb*>(mb0);
    w->mb_rows[1] = reinterpret_cast<H264Mb*>(mb1);
    w->filter_rows[0] = reinterpret_cast<FilterMb*>(flt0);
    w->filter_rows[1] = reinterpret_cast<FilterMb*>(flt1);
    w->plane[0] = reinterpret_cast<uint8_t*>(plane0);
    w->plane[1] = reinterpret_cast<uint8_t*>(plane1);
    w->plane[2] = reinterpret_cast<uint8_t*>(plane2);
    w->bot3_tx = reinterpret_cast<uint8_t*>(bot3_tx);
    w->cache = reinterpret_cast<uint8_t*>(cache);
    for (auto& tag : w->cache_page) tag = ~0u;

    auto* hdr = reinterpret_cast<volatile uint32_t*>(stats);
    for (unsigned i = 0; i < PAGE / 4u; ++i) hdr[i] = 0;
    auto* watermark = reinterpret_cast<volatile uint32_t*>(stack);
    for (unsigned i = 0; i < STACK_BYTES / 4u; ++i) watermark[i] = 0xfec0a75b;
    w->result = stats;

    if (!w->grid_x || !w->num_workers || w->num_workers > MAX_WORKERS_CAP || w->wid >= w->num_workers) {
        stats->status = H264_SPACE;
        Tiles::signal(0xffffffff);
        return;
    }

    invalidate_l1_cache();
    uint32_t was_active = 0;
    if (image_ready) was_active = on_stack(w, work_base);
    else stats->status = H264_TIMEOUT;
    Tiles::signal(0xffffffff);

    unsigned free_words = 0;
    while (free_words < STACK_BYTES / 4u && watermark[free_words] == 0xfec0a75b) ++free_words;
    stats->stack_used = STACK_BYTES - 4u * free_words;

    const uint32_t sync_base = reinterpret_cast<uint32_t>(w->sync);
    if (stats->status == H264_TIMEOUT &&
        !broadcast_abort(sync_base, w->epoch, w->rank, w->num_workers + 1u, w->grid_x)) return;
    if (!was_active) return;
    if (!worker_dram_write(get_arg_val<uint32_t>(W_Metadata), 1u + w->wid, 1u, output)) return;
    if (!notify_word(w->parser_rank, sync_base + uint32_t(offsetof(SyncPage, worker_done)) + 4u * w->wid,
                     w->epoch, w->grid_x)) return;
}
