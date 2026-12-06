// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "noc.hpp"
#include "tile_math.hpp"

namespace {
using namespace h264enc;

template<class Access>
void read_source(const Access &src, const Picture &p, unsigned x, unsigned y, Pixels &pixels) {
    alignas(dma_alignment) uint8_t rows[32][dma_alignment];
    for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
        const unsigned span = p.span(plane), sx = x * span;
        for (unsigned i = 0; i < span; ++i, ++line) {
            const unsigned sy = minimum(y * span + i, p.visible_height(plane) - 1);
            const unsigned offset = sx / dma_alignment * dma_alignment;
            read_bytes(src, p.offset(plane) + sy * p.stride(plane) + offset, rows[line], dma_alignment);
        }
    }
    noc_async_read_barrier();
    for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
        const unsigned span = p.span(plane), sx = x * span, off = pixel_offset(plane);
        for (unsigned i = 0; i < span; ++i, ++line) {
            for (unsigned j = 0; j < span; ++j) {
                const unsigned px = minimum(sx + j, p.visible_width(plane) - 1);
                pixels.source[off + i * span + j] = rows[line][px % dma_alignment];
            }
        }
    }
}
}  // namespace

extern "C" void h264enc_thread() {
    const Picture p = picture_args();
    const auto source = dram(source_buffer), slots = dram(record_buffer);
    alignas(dma_alignment) Edges above;
    alignas(dma_alignment) uint32_t ready[dma_alignment / sizeof(uint32_t)];
    Edges left;
    Pixels pixels;
    TileMath math;
    for (unsigned y = arg(worker); y < p.rows(); y += arg(workers)) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            if (y) {
                const unsigned previous = (y - 1) * p.cols();
                // Committing above-right also covers above and above-left on the same row.
                const unsigned dependency = previous + x + (x + 1 < p.cols());
                wait_record(slots, dependency, p.tag, ready);
                read_bytes(slots, (previous + x) * slot_size + dma_alignment, &above, sizeof(above));
                noc_async_read_barrier();
            }
            read_source(source, p, x, y, pixels);
            cb_reserve_back(record_cb, 1);
            auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
            slot.ready = 0;
            analyze(pixels, slot.record, y ? &above : nullptr, x ? &left : nullptr, int(p.qp), math);
            left = slot.record.edge;
            cb_push_back(record_cb, 1);
        }
    }
    math.finish();
}

void kernel_main() { h264enc_entry(reader_stack); }
