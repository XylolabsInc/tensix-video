// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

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
    unsigned base_page, capacity, bytes = 0;
    alignas(dma_alignment) uint8_t page[page_size]{};

    __attribute__((noinline)) void put(uint8_t byte) {
        const unsigned index = bytes++;
        if (index < capacity) {
            page[index % page_size] = byte;
            if (bytes % page_size == 0) flush(base_page + index / page_size, page);
        }
    }

    __attribute__((noinline)) void flush(unsigned page_idx, const uint8_t *data) {
        asm volatile("fence" ::: "memory");
        noc_async_write_page(page_idx, out, local(data));
        noc_async_write_barrier();
    }

    void finish() {
        if (bytes % page_size != 0 && bytes <= capacity) {
            for (unsigned i = bytes % page_size; i < page_size; ++i)
                page[i] = 0;
            flush(base_page + bytes / page_size, page);
        }
    }
};

// On-device compaction of non-root slice s into contiguous stream starting at dst_off.
template<class Access>
void compact_slice(const Access &out, unsigned src_base_page, unsigned slice_bytes,
                   unsigned &dst_off, uint8_t *rd_buf, uint8_t *wr_buf, unsigned &wr_fill) {
    unsigned rem = slice_bytes;
    unsigned spg = src_base_page;
    while (rem > 0) {
        const unsigned take = rem < page_size ? rem : page_size;
        noc_async_read_page(spg++, out, local(rd_buf));
        noc_async_read_barrier();
        invalidate_l1_cache();
        unsigned pos = 0;
        while (pos < take) {
            const unsigned space = page_size - wr_fill;
            const unsigned chunk = (take - pos) < space ? (take - pos) : space;
            for (unsigned i = 0; i < chunk; ++i) wr_buf[wr_fill + i] = rd_buf[pos + i];
            wr_fill += chunk;
            pos += chunk;
            if (wr_fill == page_size) {
                asm volatile("fence" ::: "memory");
                noc_async_write_page(dst_off / page_size, out, local(wr_buf));
                noc_async_write_barrier();
                dst_off += page_size;
                wr_fill = 0;
            }
        }
        rem -= take;
    }
}
}  // namespace

extern "C" void hevcenc_thread() {
    Picture p = picture_args();
    const auto out = dram(stream_buffer), done = dram(completion_buffer), rc_buf = dram(rc_buffer);
    alignas(dma_alignment) RateControlState rc{};
    read_bytes(rc_buf, 0, &rc, sizeof(rc));
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = rc.next_qp;

    const unsigned sid = arg(slice_id);
    const unsigned scnt = arg(slice_count);
    if (scnt == 0 || scnt > max_slices || sid >= scnt) {
        if (sid == 0) {
            alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{
                unsupported_level, 0, 0, rc.next_qp, rc.last_qp, 0, 0, 0
            };
            asm volatile("fence" ::: "memory");
            noc_async_write_page(0, done, local(completion));
            noc_async_write_barrier();
        }
        return;
    }

    const unsigned row0 = arg(slice_row0);
    const unsigned row1 = arg(slice_row1);
    const unsigned cap_pages = arg(slice_cap_pages);
    const unsigned base_page = sid * cap_pages;
    const unsigned slice_cap = cap_pages * page_size;

    const unsigned level = select_hevc_level(p);
    Raster records;
    PagedOutput<decltype(out)> output{out, base_page, slice_cap};

    Status status = wait_timeout;
    if (!level) {
        status = unsupported_level;
    } else if (write_hevc_slice(output, records, p, level, row0, row1, sid == 0) && !records.aborted) {
        status = output.bytes > slice_cap ? need_capacity : complete;
        if (status == complete) {
            if (scnt == 1 || sid > 0)
                output.finish();
        }
    }

    if (sid > 0) {
        alignas(dma_alignment) SliceDone sd{};
        sd.status = status;
        sd.bytes = output.bytes;
        *reinterpret_cast<volatile uint32_t *>(&sd.tag) = p.tag;
        asm volatile("fence" ::: "memory");
        write_bytes(done, sid * dma_alignment, &sd, dma_alignment);
        noc_async_write_barrier();
        return;
    }

    // Root entropy core (sid == 0): gather non-root slices & compact on-device if scnt > 1.
    unsigned total_bytes = output.bytes;
    unsigned max_slice_bytes = output.bytes;
    if (scnt > 1) {
        const uint32_t start_wall = wall_units(), budget = arg(wait_unit);
        alignas(dma_alignment) SliceDone peer{};
        unsigned peer_bytes[max_slices]{};
        for (unsigned s = 1; s < scnt; ++s) {
            if (!wait_slice_done(done, s, p.tag, &peer, start_wall, budget)) {
                status = wait_timeout;
                break;
            }
            peer_bytes[s] = peer.bytes;
            if (peer.bytes > max_slice_bytes) max_slice_bytes = peer.bytes;
            if (peer.status != complete) {
                if (status == complete || peer.status == wait_timeout || peer.status == unsupported_level)
                    status = Status(peer.status);
            }
            total_bytes += peer.bytes;
        }
        if (status == complete) {
            // Keep slice 0's partial tail page in output.page, then append slices 1..scnt-1 contiguously.
            alignas(dma_alignment) uint8_t rd_buf[page_size];
            unsigned dst_off = (output.bytes / page_size) * page_size;
            unsigned wr_fill = output.bytes % page_size;
            for (unsigned s = 1; s < scnt; ++s) {
                compact_slice(out, s * cap_pages, peer_bytes[s], dst_off, rd_buf, output.page, wr_fill);
            }
            if (wr_fill > 0) {
                for (unsigned i = wr_fill; i < page_size; ++i) output.page[i] = 0;
                asm volatile("fence" ::: "memory");
                noc_async_write_page(dst_off / page_size, out, local(output.page));
                noc_async_write_barrier();
            }
        }
    }

    if (status == complete) {
        rc_commit(rc, total_bytes, p.fps_num, p.fps_den);
        asm volatile("fence" ::: "memory");
        write_bytes(rc_buf, 0, &rc, sizeof(rc));
        noc_async_write_barrier();
    }

    const uint64_t debt_bits = uint64_t(rc.debt);
    // Writing full page 0 also zeroes SliceDone slots 1..scnt-1 before any retry pass with the same tag.
    alignas(dma_alignment) uint32_t completion[page_size / sizeof(uint32_t)]{
        status,
        status == need_capacity ? (max_slice_bytes * scnt) : total_bytes,
        level,
        rc.next_qp,
        rc.last_qp,
        uint32_t(debt_bits & 0xffffffffu),
        uint32_t(debt_bits >> 32),
        max_slice_bytes,
    };
    asm volatile("fence" ::: "memory");
    noc_async_write_page(0, done, local(completion));
    noc_async_write_barrier();
}

void kernel_main() { hevcenc_entry<hevcenc::writer_stack_cb>(hevcenc::writer_stack); }
