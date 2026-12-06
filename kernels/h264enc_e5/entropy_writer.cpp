// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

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
    unsigned capacity, bytes = 0;
    alignas(dma_alignment) uint8_t first[page_size]{};
    alignas(dma_alignment) uint8_t page[page_size]{};

    void put(uint8_t byte) {
        const unsigned index = bytes++;
        if (index < page_size) {
            first[index] = byte;
        } else if (index < capacity) {
            page[index % page_size] = byte;
            if (bytes % page_size == 0) flush(index / page_size, page);
        }
    }

    void flush(unsigned index, const uint8_t *data) {
        noc_async_write_page(index, out, local(data));
        noc_async_write_barrier();
    }

    void finish(unsigned level, bool patch_sps) {
        if (bytes > page_size && bytes % page_size) {
            for (unsigned i = bytes % page_size; i < page_size; ++i)
                page[i] = 0;
            flush(bytes / page_size, page);
        }
        if (patch_sps)
            first[sps_level_offset] = uint8_t(level);
        flush(0, first);
    }
};
}  // namespace

extern "C" void h264enc_thread() {
    Picture p = picture_args();
    const auto out = dram(stream_buffer), done = dram(completion_buffer), rc_acc = dram(rc_buffer);

    alignas(dma_alignment) RateControlState rc{};
    read_bytes(rc_acc, 0, &rc, dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = rc.next_qp;

    Raster records;
    const unsigned capacity = arg(output_pages) * page_size;
    PagedOutput<decltype(out)> output{out, capacity};
    const bool ok = write_access_unit_cabac(output, records, p, placeholder_level);
    unsigned level = 0;
    Status status = wait_timeout;
    if (ok && !records.aborted) {
        level = select_level(p, output.bytes);
        status = !level ? unsupported_level : output.bytes > capacity ? need_capacity : complete;
        if (status == complete) {
            output.finish(level, !p.is_p);
            rc_commit(rc, output.bytes, p.fps_num, p.fps_den);
            write_bytes(rc_acc, 0, &rc, dma_alignment);
            noc_async_write_barrier();
        }
    }
    const uint64_t debt_bits = uint64_t(rc.debt);
    alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{
        status, output.bytes, level, rc.next_qp, rc.last_qp,
        uint32_t(debt_bits & 0xffffffffu), uint32_t(debt_bits >> 32)
    };
    noc_async_write_page(0, done, local(completion));
    noc_async_write_barrier();
}

void kernel_main() { h264enc_entry(h264enc::writer_stack); }
