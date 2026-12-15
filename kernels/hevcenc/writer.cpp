// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"

namespace {
using namespace hevcenc;

constexpr unsigned group = dma_alignment / 8;

struct alignas(dma_alignment) VisibleRows {
    uint8_t data[32][group * 16];

    void append(const Picture &p, const CtuRecord &m, unsigned group_index) {
        for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
            const unsigned span = p.span(plane), off = pixel_offset(plane);
            for (unsigned iy = 0; iy < span; ++iy, ++line)
                for (unsigned ix = 0; ix < span; ++ix)
                    data[line][group_index * span + ix] = m.pixels[off + iy * span + ix];
        }
    }

    template<class Access>
    void flush(const Access &dst, const Picture &p, unsigned x, unsigned y) {
        asm volatile("fence" ::: "memory");
        for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
            const unsigned span = p.span(plane), stride = p.ctu_stride(plane), start = x * span;
            for (unsigned iy = 0; iy < span; ++iy, ++line) {
                const unsigned sy = y * span + iy;
                for (unsigned col = 0; col < group * span && start + col < stride; col += dma_alignment)
                    write_bytes(dst, p.ctu_offset(plane) + sy * stride + start + col, data[line] + col, dma_alignment);
            }
        }
        noc_async_write_barrier();
    }
};
}  // namespace

extern "C" void hevcenc_thread() {
    const Picture p = picture_args();
    const auto slots = dram(record_buffer), recon = dram(recon_buffer);
    VisibleRows visible{};
    bool aborted = false;
    const unsigned row0 = arg(slice_row0), row1 = arg(slice_row1);
    for (unsigned y = row0 + arg(worker_id); y < row1 && !aborted; y += arg(worker_count)) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            cb_wait_front(record_cb, 1);
            invalidate_l1_cache();
            auto *slot = reinterpret_cast<Slot *>(aligned_slot(get_read_ptr(record_cb)));
            if (slot->ready == ready_abort) {
                cb_pop_front(record_cb, 1);
                aborted = true;
                break;
            }
            const unsigned base = (y * p.cols() + x) * (slot_size / page_size);
            const uint32_t addr = local(slot);
            asm volatile("fence" ::: "memory");
            noc_async_write_page(base, slots, addr);
            noc_async_write_page(base + 1, slots, addr + page_size);
            noc_async_write_barrier();
            *reinterpret_cast<volatile uint32_t *>(&slot->ready) = p.tag;
            asm volatile("fence" ::: "memory");
            write_bytes(slots, base * page_size, slot, dma_alignment);
            noc_async_write_barrier();

            const unsigned index = x % group;
            visible.append(p, slot->record, index);
            if (index + 1 == group || x + 1 == p.cols())
                visible.flush(recon, p, x - index, y);
            cb_pop_front(record_cb, 1);
        }
    }
}

void kernel_main() { hevcenc_entry<hevcenc::writer_stack_cb>(hevcenc::writer_stack); }
