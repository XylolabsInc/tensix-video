// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "noc.hpp"
#include "hevc_cabac.hpp"
#include "hevc_rate_control.hpp"

namespace {
using namespace hevcenc;

struct Raster {
    bool aborted = false;
    void begin() { aborted = false; }
    const CtuRecord *next() {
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
    alignas(dma_alignment) uint8_t page[page_size]{};

    void put(uint8_t byte) {
        const unsigned index = bytes++;
        if (index < capacity) {
            page[index % page_size] = byte;
            if (bytes % page_size == 0) flush(index / page_size, page);
        }
    }

    void flush(unsigned index, const uint8_t *data) {
        noc_async_write_page(index, out, local(data));
        noc_async_write_barrier();
    }

    void finish() {
        if (bytes % page_size != 0 && bytes <= capacity) {
            for (unsigned i = bytes % page_size; i < page_size; ++i)
                page[i] = 0;
            flush(bytes / page_size, page);
        }
    }
};
}  // namespace

extern "C" void hevcenc_thread() {
    Picture p = picture_args();
    const auto out = dram(stream_buffer), done = dram(completion_buffer), rc_buf = dram(rc_buffer);
    alignas(dma_alignment) RateControlState rc{};
    read_bytes(rc_buf, 0, &rc, sizeof(rc));
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = rc.next_qp;

    const unsigned level = select_hevc_level(p);
    Raster records;
    const unsigned capacity = arg(output_pages) * page_size;
    PagedOutput<decltype(out)> output{out, capacity};

    Status status = wait_timeout;
    if (!level) {
        status = unsupported_level;
    } else if (write_hevc_access_unit(output, records, p, level) && !records.aborted) {
        status = output.bytes > capacity ? need_capacity : complete;
        if (status == complete) {
            output.finish();
            rc_commit(rc, output.bytes, p.fps_num, p.fps_den);
            write_bytes(rc_buf, 0, &rc, sizeof(rc));
            noc_async_write_barrier();
        }
    }

    const uint64_t debt_bits = uint64_t(rc.debt);
    alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{
        status,
        output.bytes,
        level,
        rc.next_qp,
        rc.last_qp,
        uint32_t(debt_bits & 0xffffffffu),
        uint32_t(debt_bits >> 32),
        0u,
    };
    noc_async_write_page(0, done, local(completion));
    noc_async_write_barrier();
}

void kernel_main() { hevcenc_entry<hevcenc::writer_stack_cb>(hevcenc::writer_stack); }
