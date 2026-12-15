// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "cabac.hpp"
#include "rate_control.hpp"

namespace {
using namespace h264enc;

struct Raster {
    bool aborted = false;
    void begin() { aborted = false; }
    const Record *next() {
        cb_wait_front(record_cb, 1);
        invalidate_l1_cache();
        const auto *slot = reinterpret_cast<const Slot *>(aligned_slot(get_read_ptr(record_cb)));
        if (slot->ready == ready_abort) {
            aborted = true;
            cb_pop_front(record_cb, 1);
            return nullptr;
        }
        return &slot->record;
    }
    void release() { cb_pop_front(record_cb, 1); }
};

template<class Access>
struct PagedOutput {
    const Access &out;
    unsigned base_page, capacity, bytes = 0;
    bool keep_first;
    alignas(dma_alignment) uint8_t first[page_size]{};
    alignas(dma_alignment) uint8_t page[page_size]{};

    void put(uint8_t byte) {
        const unsigned index = bytes++;
        if (keep_first && index < page_size) {
            first[index] = byte;
        } else if (index < capacity) {
            page[index % page_size] = byte;
            if (bytes % page_size == 0) flush(base_page + index / page_size, page);
        }
    }

    void flush(unsigned page_idx, const uint8_t *data) {
        asm volatile("fence" ::: "memory");
        noc_async_write_page(page_idx, out, local(data));
        noc_async_write_barrier();
    }

    void finish_slice_nonroot() {
        if (bytes > 0 && bytes <= capacity && (bytes % page_size) != 0) {
            for (unsigned i = bytes % page_size; i < page_size; ++i)
                page[i] = 0;
            flush(base_page + bytes / page_size, page);
        }
    }

    void finish_root(unsigned level, bool patch_sps) {
        if (bytes > page_size && (bytes % page_size) != 0) {
            for (unsigned i = bytes % page_size; i < page_size; ++i)
                page[i] = 0;
            flush(base_page + bytes / page_size, page);
        }
        if (patch_sps)
            first[sps_level_offset] = uint8_t(level);
        flush(base_page, first);
    }
};

struct alignas(dma_alignment) SliceDone {
    uint32_t ready;
    uint32_t status;
    uint32_t bytes;
    uint32_t pad[dma_alignment / sizeof(uint32_t) - 3];
};
}  // namespace

extern "C" void h264enc_thread() {
    Picture p = picture_args();
    const auto out = dram(stream_buffer), done = dram(completion_buffer), rc_acc = dram(rc_buffer);
    const uint32_t start_wall = wall_units(), budget = arg(wait_unit);

    alignas(dma_alignment) RateControlState rc{};
    read_bytes(rc_acc, 0, &rc, dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = rc.next_qp;

    const unsigned sid = arg(slice_id);
    const unsigned ns = arg(num_slices) ? arg(num_slices) : 1u;
    if (ns > max_slices || sid >= ns) {
        if (sid == 0) {
            alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{
                unsupported_level, 0, 0, rc.next_qp, rc.last_qp, 0, 0
            };
            asm volatile("fence" ::: "memory");
            noc_async_write_page(0, done, local(completion));
            noc_async_write_barrier();
        }
        return;
    }

    unsigned y0 = 0, y1 = p.rows();
    slice_row_bounds(p.rows(), sid, ns, y0, y1);

    const unsigned total_pages = arg(output_pages);
    const unsigned slice_pages = total_pages / ns;
    const unsigned slice_cap = slice_pages * page_size;
    const unsigned total_cap = total_pages * page_size;

    Raster records;
    PagedOutput<decltype(out)> output{out, sid * slice_pages, slice_cap, 0, sid == 0};
    const bool ok = write_slice_cabac(output, records, p, placeholder_level, y0, y1, sid == 0);

    if (sid > 0) {
        Status st = (!ok || records.aborted) ? wait_timeout
                  : (output.bytes > slice_cap ? need_capacity : complete);
        if (st == complete)
            output.finish_slice_nonroot();
        SliceDone sd{};
        sd.status = st;
        sd.bytes = output.bytes;
        *reinterpret_cast<volatile uint32_t *>(&sd.ready) = p.tag;
        write_bytes(done, (1u + sid) * dma_alignment, &sd, dma_alignment);
        noc_async_write_barrier();
        return;
    }

    // Root entropy core (sid == 0): gather non-root slice statuses, compact in-place, patch SPS, commit RC.
    Status status = (!ok || records.aborted) ? wait_timeout
                  : (output.bytes > slice_cap ? need_capacity : complete);
    unsigned slice_bytes[max_slices]{};
    slice_bytes[0] = output.bytes;
    unsigned max_slice = output.bytes;
    unsigned total_bytes = output.bytes;

    for (unsigned s = 1; s < ns; ++s) {
        SliceDone sd{};
        const auto *ready_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(&sd.ready);
        bool got = false;
        for (;;) {
            read_bytes(done, (1u + s) * dma_alignment, &sd, dma_alignment);
            noc_async_read_barrier();
            invalidate_l1_cache();
            if (*ready_ptr == p.tag) { got = true; break; }
            if (wall_units() - start_wall >= budget) break;
        }
        if (!got || sd.status == wait_timeout) {
            status = wait_timeout;
        } else {
            slice_bytes[s] = sd.bytes;
            total_bytes += sd.bytes;
            if (sd.bytes > max_slice) max_slice = sd.bytes;
            if (sd.status == need_capacity && status == complete)
                status = need_capacity;
        }
    }

    unsigned level = 0;
    unsigned report_bytes = total_bytes;
    if (status == need_capacity) {
        // Ensure retry allocates enough per-slice capacity for the largest slice.
        const unsigned need_total = max_slice * ns;
        report_bytes = need_total > total_bytes ? need_total : total_bytes;
    } else if (status == complete) {
        level = select_level(p, total_bytes);
        if (!level) {
            status = unsupported_level;
        } else if (total_bytes > total_cap) {
            status = need_capacity;
        } else {
            // In-place compaction of slices 1..ns-1 behind slice 0 (write ptr <= read ptr).
            output.capacity = total_cap;
            alignas(dma_alignment) uint8_t copy_buf[page_size];
            for (unsigned s = 1; s < ns; ++s) {
                unsigned rem = slice_bytes[s];
                unsigned src_pg = s * slice_pages;
                while (rem > 0) {
                    noc_async_read_page(src_pg, out, local(copy_buf));
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const unsigned chunk = rem < page_size ? rem : page_size;
                    for (unsigned i = 0; i < chunk; ++i)
                        output.put(copy_buf[i]);
                    rem -= chunk;
                    ++src_pg;
                }
            }
            output.finish_root(level, !p.is_p);
            rc_commit(rc, total_bytes, p.fps_num, p.fps_den);
            write_bytes(rc_acc, 0, &rc, dma_alignment);
            noc_async_write_barrier();
        }
    }

    const uint64_t debt_bits = uint64_t(rc.debt);
    // Writing full page 0 clears SliceDone slots 1..15 before any retry with the same tag.
    alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{
        status, report_bytes, level, rc.next_qp, rc.last_qp,
        uint32_t(debt_bits & 0xffffffffu), uint32_t(debt_bits >> 32)
    };
    asm volatile("fence" ::: "memory");
    noc_async_write_page(0, done, local(completion));
    noc_async_write_barrier();
}

void kernel_main() { h264enc_entry(h264enc::writer_stack); }
