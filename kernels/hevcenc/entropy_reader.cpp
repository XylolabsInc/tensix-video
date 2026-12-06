// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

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
    const unsigned count = p.cols() * p.rows();
    constexpr unsigned per_chunk = dma_alignment / sizeof(DeblockMeta);
    cb_reserve_back(scratch_cb, 1);
    auto *meta_chunk = reinterpret_cast<DeblockMeta *>(aligned_slot(get_write_ptr(scratch_cb)));

    for (unsigned i = 0; i < count; ++i) {
        const unsigned base = i * (slot_size / page_size);
        cb_reserve_back(record_cb, 1);
        const uint32_t addr = aligned_slot(get_write_ptr(record_cb));
        if (!wait_record(slots, i, p.tag, reinterpret_cast<void *>(addr), start_wall, budget)) {
            *reinterpret_cast<volatile uint32_t *>(&reinterpret_cast<Slot *>(addr)->ready) = ready_abort;
            asm volatile("fence" ::: "memory");
            cb_push_back(record_cb, 1);
            break;
        }
        noc_async_read_page(base, slots, addr);
        noc_async_read_page(base + 1, slots, addr + page_size);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const auto *slot = reinterpret_cast<const Slot *>(addr);
        meta_chunk[i % per_chunk] = make_deblock_meta(slot->record);
        if ((i + 1) % per_chunk == 0 || i + 1 == count) {
            write_bytes(dmeta, (i / per_chunk) * dma_alignment, meta_chunk, dma_alignment);
            noc_async_write_barrier();
        }
        cb_push_back(record_cb, 1);
    }
}
