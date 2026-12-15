// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "hevc_annexb.hpp"

void kernel_main() {
    using namespace hevcenc;
    const Picture p = picture_args();
    if (!select_hevc_level(p))
        return;
    const auto slots = dram(record_buffer);
    const auto dmeta = dram(dmeta_buffer);
    const uint32_t start_wall = wall_units(), budget = arg(wait_unit);
    const unsigned cols = p.cols();
    const unsigned row0 = arg(slice_row0), row1 = arg(slice_row1);
    const unsigned row_stride = p.dmeta_row_stride();
    constexpr unsigned per_chunk = dma_alignment / sizeof(DeblockMeta);
    cb_reserve_back(scratch_cb, 1);
    auto *meta_chunk = reinterpret_cast<DeblockMeta *>(aligned_slot(get_write_ptr(scratch_cb)));

    bool aborted = false;
    for (unsigned y = row0; y < row1 && !aborted; ++y) {
        const unsigned row_off = y * row_stride;
        for (unsigned x = 0; x < cols; ++x) {
            const unsigned idx = y * cols + x;
            const unsigned base = idx * (slot_size / page_size);
            cb_reserve_back(record_cb, 1);
            const uint32_t addr = aligned_slot(get_write_ptr(record_cb));
            if (!wait_record(slots, idx, p.tag, reinterpret_cast<void *>(addr), start_wall, budget)) {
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
            meta_chunk[x % per_chunk] = make_deblock_meta(slot->record);
            if ((x + 1) % per_chunk == 0 || x + 1 == cols) {
                asm volatile("fence" ::: "memory");
                write_bytes(dmeta, row_off + (x / per_chunk) * dma_alignment, meta_chunk, dma_alignment);
                noc_async_write_barrier();
            }
            cb_push_back(record_cb, 1);
        }
    }
}
