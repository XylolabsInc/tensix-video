// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "noc.hpp"

namespace {
using namespace h264enc;

constexpr unsigned group = dma_alignment / 8;

struct alignas(dma_alignment) VisibleRows {
    uint8_t data[32][group * 16];

    void append(const Picture &p, const Record &m, unsigned group_index) {
        for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
            const unsigned span = p.span(plane), off = pixel_offset(plane);
            for (unsigned iy = 0; iy < span; ++iy, ++line)
                for (unsigned ix = 0; ix < span; ++ix)
                    data[line][group_index * span + ix] = m.pixels[off + iy * span + ix];
        }
    }

    template<class Access>
    void flush(const Access &dst, const Picture &p, unsigned x, unsigned y) {
        for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
            const unsigned span = p.span(plane), stride = p.mb_stride(plane), start = x * span;
            for (unsigned iy = 0; iy < span; ++iy, ++line) {
                const unsigned sy = y * span + iy;
                for (unsigned col = 0; col < group * span && start + col < stride; col += dma_alignment)
                    write_bytes(dst, p.mb_offset(plane) + sy * stride + start + col, data[line] + col, dma_alignment);
            }
        }
        noc_async_write_barrier();
    }
};
}  // namespace

extern "C" void h264enc_thread() {
    const Picture p = picture_args();
    const auto slots = dram(record_buffer), recon = dram(recon_buffer);
    VisibleRows visible{};
    bool aborted = false;
    unsigned y0 = 0, y1 = p.rows();
    slice_row_bounds(p.rows(), arg(slice_id), arg(num_slices), y0, y1);
    for (unsigned y = y0 + arg(worker); y < y1 && !aborted; y += arg(workers)) {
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

void kernel_main() { h264enc_entry(h264enc::writer_stack); }
