// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "entropy.hpp"

namespace {
using namespace h264enc;

struct Raster {
    void begin() {}
    const Record &next() {
        cb_wait_front(record_cb, 1);
        return reinterpret_cast<const Slot *>(aligned_slot(get_read_ptr(record_cb)))->record;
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

    void finish(unsigned level, bool patch_level) {
        if (bytes > page_size && bytes % page_size) {
            for (unsigned i = bytes % page_size; i < page_size; ++i)
                page[i] = 0;
            flush(bytes / page_size, page);
        }
        if (patch_level)
            first[sps_level_offset] = uint8_t(level);
        flush(0, first);
    }
};
}  // namespace

extern "C" void h264enc_thread() {
    const Picture p = picture_args();
    const auto out = dram(stream_buffer), done = dram(completion_buffer);
    Raster records;
    const unsigned capacity = arg(output_pages) * page_size;
    PagedOutput<decltype(out)> output{out, capacity};
    write_access_unit(output, records, p, placeholder_level);
    const unsigned level = select_level(p, output.bytes);
    const Status status = !level ? unsupported_level : output.bytes > capacity ? need_capacity : complete;
    if (status == complete)
        output.finish(level, p.is_idr());
    alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{status, output.bytes, level};
    noc_async_write_page(0, done, local(completion));
    noc_async_write_barrier();
}

void kernel_main() { h264enc_entry(writer_stack); }
