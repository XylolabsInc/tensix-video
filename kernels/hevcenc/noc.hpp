// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "hevc_encoder.hpp"
#include "tile_layout.hpp"

namespace hevcenc {

enum Arg : unsigned {
    stream_buffer = 0,     // source I420 (worker), Annex B output (entropy), unfiltered (deblock)
    record_buffer = 1,     // CTU publication slots
    recon_buffer = 2,      // unfiltered recon (worker) or filtered recon (deblock)
    completion_buffer = 3, // completion status + bytes + level
    code_buffer = 4,       // SFPU instruction image
    ref_buffer = 5,        // previous filtered reference frame
    dmeta_buffer = 6,      // per-CTU DeblockMeta (8 B per CTU)
    pic_width = 7,
    pic_height = 8,
    pic_qp = 9,
    pic_tag = 10,
    pic_is_p = 11,
    pic_poc = 12,
    worker_id = 13,
    worker_count = 14,
    output_pages = 15,
    wait_unit = 16,
    rc_buffer = 17,        // 64 B RateControlState in DRAM
    pic_fps_num = 18,
    pic_fps_den = 19,
    pic_init_qp = 20,
    db_pass = 21,          // 0=vertical 8x8 edges (Pass 2A), 1=horizontal 8x8 edges (Pass 2B), 2=fused L1-to-L1 V+H
    slice_id = 22,         // 0..slice_count-1
    slice_count = 23,      // 1 (rows <= 24) or 5 (rows >= 25)
    slice_row0 = 24,       // inclusive first CTU row in this slice
    slice_row1 = 25,       // exclusive last CTU row in this slice
    slice_cap_pages = 26,  // per-slice page capacity in stream_buffer
    db_prev_noc_x = 27,    // fused deblock: core (cy-1) physical NoC X
    db_prev_noc_y = 28,    // fused deblock: core (cy-1) physical NoC Y
    db_next_noc_x = 29,    // fused deblock: core (cy+1) physical NoC X
    db_next_noc_y = 30,    // fused deblock: core (cy+1) physical NoC Y
};

constexpr unsigned record_cb = 8;
constexpr unsigned reader_stack_cb = 9;
constexpr unsigned writer_stack_cb = 10;
constexpr unsigned scratch_cb = 11;

inline uint32_t arg(Arg i) { return get_arg_val<uint32_t>(unsigned(i)); }
inline uint32_t local(const void *p) { return uint32_t(reinterpret_cast<uintptr_t>(p)); }
inline uint32_t aligned_slot(uint32_t address) {
    return (address + dma_alignment - 1) & ~(dma_alignment - 1);
}

inline Picture picture_args() {
    return {arg(pic_width), arg(pic_height), arg(pic_qp), arg(pic_tag),
            arg(pic_is_p), arg(pic_poc), arg(pic_fps_num), arg(pic_fps_den), arg(pic_init_qp)};
}

inline auto dram(Arg buffer) {
    return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), arg(buffer), page_size);
}

inline auto dram_code() {
    return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(), arg(code_buffer), tile_bytes);
}

template<class Access>
void read_bytes(const Access &src, unsigned offset, void *dst, unsigned bytes) {
    noc_async_read(src.get_noc_addr(offset / page_size, offset % page_size), local(dst), bytes);
}

template<class Access>
void write_bytes(const Access &dst, unsigned offset, const void *src, unsigned bytes) {
    noc_async_write(local(src), dst.get_noc_addr(offset / page_size, offset % page_size), bytes);
}

template<class Access>
inline void read_range(const Access &src, unsigned offset, void *dst, unsigned bytes) {
    auto *p = reinterpret_cast<uint8_t *>(dst);
    while (bytes > 0) {
        const unsigned off = offset & (page_size - 1u);
        const unsigned chunk = (page_size - off) < bytes ? (page_size - off) : bytes;
        noc_async_read(src.get_noc_addr(offset >> 10, off), local(p), chunk);
        offset += chunk;
        p += chunk;
        bytes -= chunk;
    }
}

template<class Access>
inline void write_range(const Access &dst, unsigned offset, const void *src, unsigned bytes) {
    const auto *p = reinterpret_cast<const uint8_t *>(src);
    asm volatile("fence" ::: "memory");
    while (bytes > 0) {
        const unsigned off = offset & (page_size - 1u);
        const unsigned chunk = (page_size - off) < bytes ? (page_size - off) : bytes;
        noc_async_write(local(p), dst.get_noc_addr(offset >> 10, off), chunk);
        offset += chunk;
        p += chunk;
        bytes -= chunk;
    }
}

// Coherent 64-bit wrap-safe wall-clock read scaled to units of 256 ticks.
inline uint32_t wall_units() {
    const auto *high = reinterpret_cast<const volatile uint32_t *>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    const auto *low = reinterpret_cast<const volatile uint32_t *>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t hi, lo;
    do {
        asm volatile("" ::: "memory");
        hi = *high;
        lo = *low;
    } while (*high != hi);
    return (hi << 24) | (lo >> 8);
}

template<class Access>
__attribute__((noinline, optimize("Os")))
bool wait_record_bytes(const Access &slots, unsigned index, uint32_t tag, void *scratch,
                       unsigned bytes, uint32_t start_wall, uint32_t budget) {
    auto *word = reinterpret_cast<volatile uint32_t *>(scratch);
    const unsigned base = index * slot_size;
    read_bytes(slots, base, scratch, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (*word == tag)
        return true;
    uint32_t it = 0u, spins = 16u;
    for (;;) {
        if (budget && ((++it & 63u) == 0u) && uint32_t(wall_units() - start_wall) > budget)
            return false;
        for (uint32_t k = 0; k < spins; ++k) asm volatile("nop");
        if (spins < 512u) spins <<= 1;
        read_bytes(slots, base, scratch, dma_alignment);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*word == tag) {
            if (bytes > dma_alignment) {
                read_bytes(slots, base + dma_alignment,
                           reinterpret_cast<uint8_t *>(scratch) + dma_alignment,
                           bytes - dma_alignment);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            return true;
        }
    }
}

template<class Access>
bool wait_record(const Access &slots, unsigned index, uint32_t tag, void *scratch,
                 uint32_t start_wall, uint32_t budget) {
    return wait_record_bytes(slots, index, tag, scratch, dma_alignment, start_wall, budget);
}

template<class Access>
bool wait_slice_done(const Access &done, unsigned sid, uint32_t tag, SliceDone *scratch,
                     uint32_t start_wall, uint32_t budget) {
    auto *word = reinterpret_cast<volatile uint32_t *>(&scratch->tag);
    for (;;) {
        read_bytes(done, sid * dma_alignment, scratch, dma_alignment);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*word == tag)
            return true;
        if (budget && uint32_t(wall_units() - start_wall) > budget)
            return false;
    }
}

}  // namespace hevcenc

extern "C" __attribute__((used, noinline)) void hevcenc_thread();

__attribute__((naked, noinline, noipa)) static void hevcenc_on_stack(uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a0\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, hevcenc_thread\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

template<unsigned CB>
static inline void hevcenc_entry(unsigned stack_bytes) {
    cb_reserve_back(CB, 1);
    const uint32_t top = (get_write_ptr(CB) + stack_bytes) & ~15u;
    hevcenc_on_stack(top);
}
