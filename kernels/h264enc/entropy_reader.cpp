// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"

void kernel_main() {
    using namespace h264enc;
    const Picture p = picture_args();
    const auto slots = dram(record_buffer);
    const unsigned count = p.cols() * p.rows();
    for (unsigned i = 0; i < count; ++i) {
        const unsigned base = i * (slot_size / page_size);
        cb_reserve_back(record_cb, 1);
        const uint32_t addr = aligned_slot(get_write_ptr(record_cb));
        wait_record(slots, i, p.tag, reinterpret_cast<void *>(addr));
        noc_async_read_page(base, slots, addr);
        noc_async_read_page(base + 1, slots, addr + page_size);
        noc_async_read_barrier();
        cb_push_back(record_cb, 1);
    }
}
