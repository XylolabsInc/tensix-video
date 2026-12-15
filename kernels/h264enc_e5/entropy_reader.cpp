// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "pixels.hpp"

void kernel_main() {
    using namespace h264enc;
    const Picture p = picture_args();
    const auto slots = dram(record_buffer);
    const auto dmeta = dram(dmeta_buffer);
    const uint32_t start_wall = wall_units(), budget = arg(wait_unit);
    unsigned y0 = 0, y1 = p.rows();
    slice_row_bounds(p.rows(), arg(slice_id), arg(num_slices), y0, y1);
    const unsigned cols = p.cols();
    const unsigned dm_stride = p.dmeta_row_stride();

    cb_reserve_back(scratch_cb, 1);
    auto *meta_row = reinterpret_cast<DeblockMeta *>(aligned_slot(get_write_ptr(scratch_cb)));

    bool aborted = false;
    for (unsigned y = y0; y < y1 && !aborted; ++y) {
        for (unsigned x = 0; x < cols; ++x) {
            const unsigned i = y * cols + x;
            const unsigned base = i * (slot_size / page_size);
            cb_reserve_back(record_cb, 1);
            const uint32_t addr = aligned_slot(get_write_ptr(record_cb));
            if (!wait_record(slots, i, p.tag, reinterpret_cast<void *>(addr), start_wall, budget)) {
                *reinterpret_cast<volatile uint32_t *>(&reinterpret_cast<Slot *>(addr)->ready) = ready_abort;
                asm volatile("fence" ::: "memory");
                cb_push_back(record_cb, 1);
                aborted = true;
                break;
            }
            noc_async_read_page(base, slots, addr);
            noc_async_read_page(base + 1, slots, addr + page_size);
            noc_async_read_barrier();
            invalidate_l1_cache();

            const auto *slot = reinterpret_cast<const Slot *>(addr);
            meta_row[x] = make_deblock_meta(slot->record);
            cb_push_back(record_cb, 1);
        }
        if (!aborted) {
            const unsigned row_off = y * dm_stride;
            for (unsigned off = 0; off < dm_stride; off += dma_alignment)
                write_bytes(dmeta, row_off + off, reinterpret_cast<const uint8_t *>(meta_row) + off, dma_alignment);
            noc_async_write_barrier();
        }
    }
}
