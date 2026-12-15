// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
// HEVC_WORKER_SOURCE

static bool reconstruct_ctu(Work& w, unsigned rs, unsigned y, unsigned x,
                            unsigned prev_rows_above, unsigned cols) {
    w.rs = rs;
    read_ctu_record(w, rs);
    residual(w);
    inter(w);
    if (w.record.has_intra) {
        if (y > 0 && w.record.needs_above) {
            unsigned need = prev_rows_above + (x + 2 < cols ? x + 2 : cols);
            int ready = wait_or_abort(RowProgress, need, WAVE_WAIT_TICKS);
            if (ready < 0) return false;
            if (ready == 0) {
                w.result->status = HEVC_TIMEOUT;
                return false;
            }
        }
        predict(w);
    }
    write_pages<Scratch>(w.scratch_address, RAW + ctu_page(w, rs), w.ctu_bytes / PAGE, w.current);
    copy_pixels(w.loop[0].pixels, w.current, w.ctu_bytes);
    w.intra_key[0] = rs;
    finish_writes(w);
    ++w.result->ctus_done;
    return true;
}

extern "C" __attribute__((used, noinline)) void reconstruct_picture(Work* work, unsigned rank) {
    auto& w = *work;
    auto& r = *w.result;
    const unsigned workers = WORKERS, index = rank - 1;
    const bool streamed = (r.flags & StreamedFlag) != 0;
    w.slot = r.slot;
    w.current = w.reconstructed.pixels;
    w.ctu_bytes = pages(r.ctb * r.ctb * 3 / 2) * PAGE;
    w.meta_ctu_pages = pages(offsetof(FilterMeta, cell) + (r.ctb / 4) * (r.ctb / 4) * sizeof(FilterCell));
    for (unsigned i = 0; i < 4; ++i) w.ref_key[i] = w.intra_key[i] = UINT32_MAX;
    unsigned my_ctus = 0;
    for (unsigned y = index; y < r.rows; y += workers) {
        unsigned prev_rows_above = y ? ((y - 1) / workers) * r.cols : 0;
        for (unsigned x = 0; x < r.cols; ++x) {
            if (streamed) {
                int ready = wait_or_abort(CtuReady, my_ctus + 1, WAVE_WAIT_TICKS);
                if (ready < 0) return;
                if (ready == 0) {
                    r.status = HEVC_TIMEOUT;
                    return;
                }
            }
            if (!reconstruct_ctu(w, y * r.cols + x, y, x, prev_rows_above, r.cols)) return;
            ++my_ctus;
            if (y + 1 < r.rows) notify(1 + ((y + 1) % workers), RowProgress);
        }
    }
    if (!wait_signal(ParseDone, 1, PICTURE_WAIT_TICKS)) {
        r.status = HEVC_TIMEOUT;
        return;
    }
    if (*semaphore(ParseDone) >= 2) return;
    read_pages<Scratch>(w.scratch_address, final_result_page(w), 1, w.loop[0].pixels);
    if (!drain_reads(w.result)) return;
    const auto& final_r = *reinterpret_cast<const Result*>(w.loop[0].pixels);
    if (final_r.status || !final_r.pictures) return;
    r.filters = final_r.filters;
    unsigned phase = 1;
    if (!rendezvous(rank, phase++)) {
        r.status = HEVC_TIMEOUT;
        return;
    }
    unsigned count = r.cols * r.rows;
    unsigned rs_begin = (index * count) / workers;
    unsigned rs_end = ((index + 1) * count) / workers;
    if (r.filters & 1) {
        for (unsigned dir = 0; dir < 2; ++dir) {
            for (unsigned rs = rs_begin; rs < rs_end; ++rs) deblock_ctu(w, rs, dir);
            if (!rendezvous(rank, phase++)) {
                r.status = HEVC_TIMEOUT;
                return;
            }
        }
    }
    for (unsigned rs = rs_begin; rs < rs_end; ++rs) {
        finish_ctu(w, rs);
        ++r.ctus_done;
    }
}

__attribute__((naked, noinline, noipa)) static void on_stack(Work*, unsigned, uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a2\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, reconstruct_picture\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

void kernel_main() {
    constexpr unsigned code_pages = get_compile_time_arg_val(0);
    auto code = accessor<Program>(get_arg_val<uint32_t>(1));
    cb_reserve_back(6, code_pages);
    unsigned image = get_write_ptr(6);
    for (unsigned i = 0; i < code_pages; ++i) noc_async_read_page(i, code, image + TILE_BYTES * i);
    bool code_ok = drain_reads();
    asm volatile("fence" ::: "memory");
    cb_push_back(6, code_pages);

    cb_reserve_back(5, get_arg_val<uint32_t>(32));
    unsigned stack = aligned_arena(), work_base = stack + STACK_BYTES;
    unsigned header = work_base + pages(sizeof(Work)) * PAGE;
    auto* w = reinterpret_cast<Work*>(work_base);
    w->result = reinterpret_cast<Result*>(header);
    configure_storage(*w);
    unsigned rank = get_arg_val<uint32_t>(33), page = grid_base(*w);
    clear_page(header);
    const int ready = code_ok ? wait_or_abort(PictureReady, 1, PICTURE_WAIT_TICKS) : 0;
    if (ready == 0) {
        w->result->status = HEVC_TIMEOUT;
    } else if (ready > 0) {
        uint64_t w_start = get_timestamp();
        read_pages<Scratch>(w->scratch_address, page, 1, w->result);
        if (drain_reads(w->result) && w->result->pictures && !w->result->status) {
            read_pages<Scratch>(w->scratch_address, page + 1, pages(sizeof(ReconConfig)), &w->config);
            if (drain_reads(w->result)) {
                prepare_stack(stack);
                on_stack(w, rank, work_base);
                w->result->stack_used = stack_peak(stack);
                w->result->worker_ticks = get_timestamp() - w_start;
            }
        }
    }
    write_pages<Scratch>(w->scratch_address, page + pages(sizeof(ReconConfig)) + rank, 1, w->result);
    const bool sent = drain_writes(w->result);
    Tiles::signal(0xffffffff);
    if (!sent) return;
    notify(0, PictureDone);
    finish_atomics(*w);
}
