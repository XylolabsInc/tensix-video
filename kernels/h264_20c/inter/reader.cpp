#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("O2")
// H264_WORKER_SOURCE

static __attribute__((noinline)) void worker_read_mb_row(WorkerWork& w, unsigned slot, unsigned my, H264Mb* dst) {
    worker_dram_read(get_arg_val<uint32_t>(W_Motion), slot * w.motion_pages + my * w.row_motion_pages,
                     w.row_motion_pages, reinterpret_cast<uint32_t>(dst));
}

static __attribute__((noinline)) void worker_write_pixel_row(WorkerWork& w, unsigned slot, unsigned my) {
    unsigned h = w.picture.height;
    uint32_t pix = get_arg_val<uint32_t>(W_Pixels);
    for (unsigned p = 0; p < 3; ++p) {
        unsigned n = p ? 8 : 16;
        unsigned stride = n * w.picture.width;
        unsigned rp = p ? w.c_row_pages : w.y_row_pages;
        unsigned base = slot * w.pixel_pages;
        if (p == 1) base += h * w.y_row_pages;
        else if (p == 2) base += h * (w.y_row_pages + w.c_row_pages);
        worker_dram_write(pix, base + my * rp, rp, reinterpret_cast<uint32_t>(w.plane[p] + 4 * stride));
    }
}

static inline void copy_recon_border_col(WorkerWork& w, const ReconBorder* borders, unsigned col) {
    const auto& b = borders[col];
    unsigned w_mbs = w.picture.width;
    uint8_t* y_row = w.plane[0] + 3 * (16 * w_mbs) + 16 * col;
    uint8_t* u_row = w.plane[1] + 3 * (8 * w_mbs) + 8 * col;
    uint8_t* v_row = w.plane[2] + 3 * (8 * w_mbs) + 8 * col;
    for (unsigned i = 0; i < 16; ++i) y_row[i] = b.y[i];
    for (unsigned i = 0; i < 8; ++i) u_row[i] = b.u[i];
    for (unsigned i = 0; i < 8; ++i) v_row[i] = b.v[i];
}

static inline void pack_recon_border(WorkerWork& w, unsigned mx) {
    unsigned w_mbs = w.picture.width;
    const uint8_t* y_bot = w.plane[0] + (4 + 15) * (16 * w_mbs) + 16 * mx;
    const uint8_t* u_bot = w.plane[1] + (4 + 7) * (8 * w_mbs) + 8 * mx;
    const uint8_t* v_bot = w.plane[2] + (4 + 7) * (8 * w_mbs) + 8 * mx;
    for (unsigned i = 0; i < 16; ++i) w.recon_tx.y[i] = y_bot[i];
    for (unsigned i = 0; i < 8; ++i) w.recon_tx.u[i] = u_bot[i];
    for (unsigned i = 0; i < 8; ++i) w.recon_tx.v[i] = v_bot[i];
}

static inline void unpack_deblock_border(WorkerWork& w, const DeblockBorder& b,
                                         unsigned mx, unsigned my) {
    unsigned w_mbs = w.picture.width;
    unsigned y_str = 16 * w_mbs, c_str = 8 * w_mbs;
    for (unsigned r = 0; r < 4; ++r) {
        uint8_t* yd = w.plane[0] + r * y_str + 16 * mx;
        uint8_t* ud = w.plane[1] + r * c_str + 8 * mx;
        uint8_t* vd = w.plane[2] + r * c_str + 8 * mx;
        for (unsigned i = 0; i < 16; ++i) yd[i] = b.y[r * 16 + i];
        for (unsigned i = 0; i < 8; ++i) ud[i] = b.u[r * 8 + i];
        for (unsigned i = 0; i < 8; ++i) vd[i] = b.v[r * 8 + i];
    }
    w.filter_rows[(my - 1) & 1][mx] = b.filter;
}

static inline void pack_deblock_border(WorkerWork& w, unsigned mx, unsigned my) {
    unsigned w_mbs = w.picture.width;
    unsigned y_str = 16 * w_mbs, c_str = 8 * w_mbs;
    for (unsigned r = 0; r < 4; ++r) {
        const uint8_t* ys = w.plane[0] + (4 + 12 + r) * y_str + 16 * mx;
        const uint8_t* us = w.plane[1] + (4 + 4 + r) * c_str + 8 * mx;
        const uint8_t* vs = w.plane[2] + (4 + 4 + r) * c_str + 8 * mx;
        for (unsigned i = 0; i < 16; ++i) w.deblock_tx.y[r * 16 + i] = ys[i];
        for (unsigned i = 0; i < 8; ++i) w.deblock_tx.u[r * 8 + i] = us[i];
        for (unsigned i = 0; i < 8; ++i) w.deblock_tx.v[r * 8 + i] = vs[i];
    }
    w.deblock_tx.filter = w.filter_rows[my & 1][mx];
}

static inline void pack_bot3(WorkerWork& w) {
    unsigned w_mbs = w.picture.width;
    unsigned y_bytes = 3 * 16 * w_mbs;
    unsigned c_bytes = 3 * 8 * w_mbs;
    const uint8_t* ys = w.plane[0] + 16 * w_mbs;
    const uint8_t* us = w.plane[1] + 8 * w_mbs;
    const uint8_t* vs = w.plane[2] + 8 * w_mbs;
    uint8_t* dst = w.bot3_tx;
    for (unsigned i = 0; i < y_bytes; ++i) dst[i] = ys[i];
    dst += y_bytes;
    for (unsigned i = 0; i < c_bytes; ++i) dst[i] = us[i];
    dst += c_bytes;
    for (unsigned i = 0; i < c_bytes; ++i) dst[i] = vs[i];
}

static inline void unpack_bot3(WorkerWork& w, const uint8_t* src) {
    unsigned w_mbs = w.picture.width;
    unsigned y_bytes = 3 * 16 * w_mbs;
    unsigned c_bytes = 3 * 8 * w_mbs;
    uint8_t* yd = w.plane[0] + (4 + 13) * (16 * w_mbs);
    uint8_t* ud = w.plane[1] + (4 + 5) * (8 * w_mbs);
    uint8_t* vd = w.plane[2] + (4 + 5) * (8 * w_mbs);
    for (unsigned i = 0; i < y_bytes; ++i) yd[i] = src[i];
    src += y_bytes;
    for (unsigned i = 0; i < c_bytes; ++i) ud[i] = src[i];
    src += c_bytes;
    for (unsigned i = 0; i < c_bytes; ++i) vd[i] = src[i];
}

static __attribute__((noinline)) void recon_mb(WorkerWork& w, unsigned addr) {
    const uint32_t start = wall_ticks();
    auto& stats = *w.result;
    const auto& mb = w.mb_job.mb;
    w.address = addr;

    if (mb.kind == H264_PCM) {
        ++stats.pcm;
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned n = p ? 8 : 16;
            const auto* raw = w.mb_job.data.pcm + plane_offset(p);
            PlaneView view(w, Block{p, 0, 0, n, 0, 0});
            for (unsigned y = 0; y < n; ++y)
                for (unsigned x = 0; x < n; ++x)
                    view.mb[y * view.stride + x] = raw[y * n + x];
        }
        stats.intra_ticks += wall_ticks() - start;
        return;
    }

    bool bypass = w.slice.bypass && !mb.qp;
    stats.bypass += bypass;
    if (w.mb_job.res_mode == 1u) {
        residual(w, mb, w.mb_job.data.level, bypass);
    } else {
        for (auto& sample : w.residue) sample = 0;
    }

    if (!is_intra(mb)) {
        ++stats.inter;
        interpolate_inter(w, mb);
        stats.inter_ticks += wall_ticks() - start;
        return;
    }

    stats.i4 += mb.kind == H264_I4;
    stats.i8 += mb.kind == H264_I8;
    stats.i16 += mb.kind == H264_I16;
    predict_luma(w, mb, bypass);
    unsigned chroma = unsigned(mb.chroma_mode);
    stats.modes_chroma |= 1u << chroma;
    unsigned mode = chroma == 0 ? 2 : chroma == 2 ? 0 : chroma;
    const Block uv[] = {{1, 0, 0, 8, 0, mode}, {2, 0, 0, 8, 0, mode}};
    predict(w, uv, 2, bypass);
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
        for (;;) {
            invalidate_l1_cache();
            go_val = w.sync->go;
            if ((go_val >> 16) == ep) {
                stats.wait_ticks += wall_ticks() - start;
                break;
            }
            if (w.sync->abort == ep || (wall_ticks() - start) >= WAIT_TIMEOUT_TICKS) {
                stats.wait_ticks += wall_ticks() - start;
                stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                return 0;
            }
        }
    }
    if ((go_val & 0xffffu) == 0) {
        return 0;
    }

    const uint32_t work_start = wall_ticks();
    worker_dram_read(get_arg_val<uint32_t>(W_Slices), MAX_SLICES * SLICE_PAGES, 1,
                     reinterpret_cast<uint32_t>(&w.pic_hdr));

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
    const unsigned prev_wid = (w.wid + nw - 1) % nw;
    const unsigned next_wid = (w.wid + 1) % nw;

    for (unsigned my = w.wid; my < height; my += nw) {
        const unsigned slot = my / nw;
        const unsigned prev_slot = my > 0 ? (my - 1) / nw : 0;
        const unsigned next_slot = (my + 1) / nw;

        if (!wait_epoch_col(&w.sync->row_parsed[slot], ep, 1, &w.sync->abort, stats.wait_ticks)) {
            stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
            if (stats.status) broadcast_abort(sync_base, ep, w.rank);
            break;
        }
        if (my > 0) {
            worker_read_mb_row(w, w.dst_slot, my - 1, w.mb_rows[(my - 1) & 1]);
        }

        const auto* top_recon_ptr = reinterpret_cast<const ReconBorder*>(
            w.comm_addr + w.top_recon_off + slot * w.top_recon_slot_bytes);
        const auto* top_deb_ptr = reinterpret_cast<const DeblockBorder*>(
            w.comm_addr + w.top_deblock_off + slot * w.top_deblock_slot_bytes);

        auto deblock_col = [&](unsigned col) -> bool {
            if (my > 0) {
                if (!wait_epoch_col(&w.sync->row_deblock[slot], ep, col + 1, &w.sync->abort, stats.wait_ticks)) {
                    stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                    if (stats.status) broadcast_abort(sync_base, ep, w.rank);
                    return false;
                }
                invalidate_l1_cache();
                unpack_deblock_border(w, top_deb_ptr[col], col, my);
            }
            if (w.filter_rows[my & 1][col].mode != 1) {
                const uint32_t dstart = wall_ticks();
                unsigned mb_idx = my * width + col;
                filter_direction(w, mb_idx, true);
                filter_direction(w, mb_idx, false);
                stats.deblock_ticks += wall_ticks() - dstart;
            }
            if (my + 1 < height && col > 0) {
                unsigned done_col = col - 1;
                pack_deblock_border(w, done_col, my);
                uint32_t dst_l1 = w.comm_addr + w.top_deblock_off + next_slot * w.top_deblock_slot_bytes
                                + done_col * sizeof(DeblockBorder);
                uint32_t flag_l1 = sync_base + uint32_t(offsetof(SyncPage, row_deblock)) + 4u * next_slot;
                peer_write_and_notify(next_wid, reinterpret_cast<uint32_t>(&w.deblock_tx),
                                      dst_l1, sizeof(DeblockBorder), flag_l1, (ep << 16) | (done_col + 1));
            }
            return true;
        };

        // Fused Diagonal Wavefront: Recon(my, mx) followed immediately by Deblock(my, mx-1)
        for (unsigned mx = 0; mx < width; ++mx) {
            if (mx > 0) {
                if (!wait_epoch_col(&w.sync->row_parsed[slot], ep, mx + 1, &w.sync->abort, stats.wait_ticks)) {
                    stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                    if (stats.status) broadcast_abort(sync_base, ep, w.rank);
                    goto done;
                }
            }

            unsigned addr = my * width + mx;
            unsigned job_dst = reinterpret_cast<uint32_t>(&w.mb_job);
            worker_dram_read(get_arg_val<uint32_t>(W_Jobs), addr * JOB_PAGES, 1, job_dst);
            if (w.mb_job.pages_used > 1u)
                worker_dram_read(get_arg_val<uint32_t>(W_Jobs), addr * JOB_PAGES + 1, 1, job_dst + PAGE);

            w.mb_rows[my & 1][mx] = w.mb_job.mb;
            w.filter_rows[my & 1][mx] = w.mb_job.filter;

            if (w.mb_job.slice_idx != w.cur_slice_idx) {
                unsigned sbase = w.mb_job.slice_idx * SLICE_PAGES;
                unsigned sdst = reinterpret_cast<uint32_t>(&w.slice);
                worker_dram_read(get_arg_val<uint32_t>(W_Slices), sbase, SLICE_PAGES, sdst);
                w.cur_slice_idx = w.mb_job.slice_idx;
            }

            if (my > 0) {
                unsigned need_col = mx + 2 <= width ? mx + 2 : width;
                if (!wait_epoch_col(&w.sync->row_recon[slot], ep, need_col, &w.sync->abort, stats.wait_ticks)) {
                    stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                    if (stats.status) broadcast_abort(sync_base, ep, w.rank);
                    goto done;
                }
                invalidate_l1_cache();
                if (mx == 0) {
                    copy_recon_border_col(w, top_recon_ptr, 0);
                    if (width > 1) copy_recon_border_col(w, top_recon_ptr, 1);
                } else if (mx + 1 < width) {
                    copy_recon_border_col(w, top_recon_ptr, mx + 1);
                }
            }

            recon_mb(w, addr);

            if (my + 1 < height) {
                pack_recon_border(w, mx);
                uint32_t dst_l1 = w.comm_addr + w.top_recon_off + next_slot * w.top_recon_slot_bytes
                                + mx * sizeof(ReconBorder);
                uint32_t flag_l1 = sync_base + uint32_t(offsetof(SyncPage, row_recon)) + 4u * next_slot;
                peer_write_and_notify(next_wid, reinterpret_cast<uint32_t>(&w.recon_tx),
                                      dst_l1, sizeof(ReconBorder), flag_l1, (ep << 16) | (mx + 1));
            }

            if (mx > 0) {
                if (!deblock_col(mx - 1)) goto done;
            }
        }
        if (!deblock_col(width - 1)) goto done;
        if (my + 1 < height) {
            unsigned last_col = width - 1;
            pack_deblock_border(w, last_col, my);
            uint32_t dst_l1 = w.comm_addr + w.top_deblock_off + next_slot * w.top_deblock_slot_bytes
                            + last_col * sizeof(DeblockBorder);
            uint32_t flag_l1 = sync_base + uint32_t(offsetof(SyncPage, row_deblock)) + 4u * next_slot;
            peer_write_and_notify(next_wid, reinterpret_cast<uint32_t>(&w.deblock_tx),
                                  dst_l1, sizeof(DeblockBorder), flag_l1, (ep << 16) | width);
        }

        // Phase 3: Push finalized bottom 3 rows back to row my-1, await bot3 for row my, write DRAM
        if (my > 0) {
            pack_bot3(w);
            uint32_t flag_l1 = sync_base + uint32_t(offsetof(SyncPage, row_bot_done)) + 4u * prev_slot;
            peer_write_and_notify(prev_wid, reinterpret_cast<uint32_t>(w.bot3_tx),
                                  w.comm_addr + w.bot3_off, w.bot3_bytes, flag_l1, ep);
        }
        if (my + 1 < height) {
            if (!wait_eq(&w.sync->row_bot_done[slot], ep, &w.sync->abort, ep, stats.wait_ticks)) {
                stats.status = w.sync->abort == ep ? 0u : H264_TIMEOUT;
                if (stats.status) broadcast_abort(sync_base, ep, w.rank);
                goto done;
            }
            invalidate_l1_cache();
            unpack_bot3(w, reinterpret_cast<const uint8_t*>(w.comm_addr + w.bot3_off));
        }

        worker_write_pixel_row(w, w.dst_slot, my);
        ++stats.rows_done;
    }

done:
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
    noc_async_read_barrier();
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

    unsigned row_mp = pages(w->max_width * sizeof(H264Mb));
    unsigned filt_p = pages(w->max_width * sizeof(FilterMb));
    unsigned y_rp = pages(256 * w->max_width);
    unsigned c_rp = pages(64 * w->max_width);
    unsigned y_plane_p = pages(4 * 16 * w->max_width) + y_rp;
    unsigned c_plane_p = pages(4 * 8 * w->max_width) + c_rp;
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
    for (unsigned i = 0; i < PAGE / 4; ++i) hdr[i] = 0;
    auto* watermark = reinterpret_cast<volatile uint32_t*>(stack);
    for (unsigned i = 0; i < STACK_BYTES / 4; ++i) watermark[i] = 0xfec0a75b;
    w->result = stats;

    invalidate_l1_cache();
    uint32_t was_active = on_stack(w, work_base);
    Tiles::signal(0xffffffff);

    unsigned free_words = 0;
    while (free_words < STACK_BYTES / 4 && watermark[free_words] == 0xfec0a75b) ++free_words;
    stats->stack_used = STACK_BYTES - 4 * free_words;

    if (was_active) {
        worker_dram_write(get_arg_val<uint32_t>(W_Metadata), 1 + w->wid, 1, output);
        uint32_t sync_base = reinterpret_cast<uint32_t>(w->sync);
        notify_word(PARSER_RANK, sync_base + uint32_t(offsetof(SyncPage, worker_done)) + 4u * w->wid, w->epoch);
    }
}
