// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "api/dataflow/dataflow_api.h"
#include "encoder.hpp"

namespace h264enc {

enum Argument : unsigned {
    source_buffer, record_buffer, recon_buffer, stream_buffer, completion_buffer,
    code_buffer, ref_buffer, dmeta_buffer, rc_buffer,
    width, height, fps_num, fps_den, quantizer, picture_tag,
    is_p, frame_num, idr_pic_id, deblock_flag, cabac_flag, init_qp_arg,
    worker, workers, output_pages, wait_unit, slice_id, num_slices
};

inline unsigned arg(Argument index) { return get_arg_val<uint32_t>(index); }

inline void slice_row_bounds(unsigned rows, unsigned sid, unsigned ns, unsigned &y0, unsigned &y1) {
    if (ns < 1) ns = 1;
    if (ns > rows) ns = rows;
    y0 = (sid * rows) / ns;
    y1 = ((sid + 1) * rows) / ns;
}

inline Picture picture_args() {
    return {
        arg(width), arg(height), arg(fps_num), arg(fps_den), arg(quantizer), arg(picture_tag),
        arg(is_p), arg(frame_num), arg(idr_pic_id), arg(deblock_flag),
        arg(cabac_flag), arg(init_qp_arg),
    };
}

// Compile-time layout: [code_pages, page_args_offset, tile_args_offset, ...TensorAccessorArgs]
inline auto dram(Argument index) {
    return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), arg(index), page_size);
}

inline auto dram_code() {
    return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(), arg(code_buffer), tile_bytes);
}

inline uint32_t local(const void *pointer) { return reinterpret_cast<uintptr_t>(pointer); }
inline uint32_t aligned_slot(uint32_t addr) { return align_up(addr, dma_alignment); }

// Coherent 64-bit wall-clock read scaled to units of 256 ticks.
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
inline void read_bytes(const Access &a, unsigned offset, void *dst, unsigned count) {
    noc_async_read(a.get_noc_addr(offset / page_size, offset % page_size), local(dst), count);
}

template<class Access>
inline void write_bytes(const Access &a, unsigned offset, const void *src, unsigned count) {
    asm volatile("fence" ::: "memory");
    noc_async_write(local(src), a.get_noc_addr(offset / page_size, offset % page_size), count);
}

template<class Access>
inline void read_range(const Access &a, unsigned offset, void *dst, unsigned count) {
    auto *p = reinterpret_cast<uint8_t *>(dst);
    while (count > 0) {
        const unsigned off = offset & (page_size - 1u);
        const unsigned chunk = (page_size - off) < count ? (page_size - off) : count;
        noc_async_read(a.get_noc_addr(offset >> 10, off), local(p), chunk);
        offset += chunk;
        p += chunk;
        count -= chunk;
    }
}

template<class Access>
inline void write_range(const Access &a, unsigned offset, const void *src, unsigned count) {
    const auto *p = reinterpret_cast<const uint8_t *>(src);
    asm volatile("fence" ::: "memory");
    while (count > 0) {
        const unsigned off = offset & (page_size - 1u);
        const unsigned chunk = (page_size - off) < count ? (page_size - off) : count;
        noc_async_write(local(p), a.get_noc_addr(offset >> 10, off), chunk);
        offset += chunk;
        p += chunk;
        count -= chunk;
    }
}

template<class Access>
inline bool wait_record_bytes(const Access &a, unsigned index, unsigned tag, void *scratch,
                              unsigned bytes, uint32_t start_wall, uint32_t budget_units) {
    const auto *ready = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(scratch);
    const unsigned base = index * slot_size;
    read_bytes(a, base, scratch, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (*ready == tag)
        return true;
    uint32_t it = 0u, spins = 16u;
    for (;;) {
        if (((++it & 63u) == 0u) && wall_units() - start_wall >= budget_units)
            return false;
        for (uint32_t k = 0; k < spins; ++k) asm volatile("nop");
        if (spins < 512u) spins <<= 1;
        read_bytes(a, base, scratch, dma_alignment);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*ready == tag) {
            if (bytes > dma_alignment) {
                read_bytes(a, base + dma_alignment,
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
inline bool wait_record(const Access &a, unsigned index, unsigned tag, void *scratch,
                        uint32_t start_wall, uint32_t budget_units) {
    return wait_record_bytes(a, index, tag, scratch, dma_alignment, start_wall, budget_units);
}

inline constexpr unsigned record_cb = 8;
inline constexpr unsigned reader_stack = 9;
inline constexpr unsigned writer_stack = 10;
inline constexpr unsigned scratch_cb = 11;
inline constexpr unsigned stack_bytes = 12288;

}  // namespace h264enc

extern "C" __attribute__((used, noinline)) void h264enc_thread();

__attribute__((naked, noinline, noipa)) static void h264enc_on_stack(uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a0\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, h264enc_thread\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

inline void h264enc_entry(unsigned stack_cb) {
    cb_reserve_back(stack_cb, 1);
    const uint32_t stack_top = get_write_ptr(stack_cb) + h264enc::stack_bytes;
    h264enc_on_stack(stack_top);
}
