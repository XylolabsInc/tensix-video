// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "api/dataflow/dataflow_api.h"
#include "encoder.hpp"

namespace h264enc {

enum Argument : unsigned {
    source_buffer, ref_buffer, record_buffer, recon_buffer, stream_buffer, completion_buffer,
    width, height, fps_num, fps_den, quantizer, gop_length, picture_tag,
    worker, workers, output_pages, output_recon
};

inline unsigned arg(Argument index) { return get_arg_val<uint32_t>(index); }

inline Picture picture_args() {
    return {arg(width), arg(height), arg(fps_num), arg(fps_den),
            arg(quantizer), arg(gop_length), arg(picture_tag)};
}

inline auto dram(Argument index) {
    return TensorAccessor(TensorAccessorArgs<0>(), arg(index), page_size);
}

inline uint32_t local(const void *pointer) { return reinterpret_cast<uintptr_t>(pointer); }
inline uint32_t aligned_slot(uint32_t addr) { return align_up(addr, dma_alignment); }

template<class Access>
inline void read_bytes(const Access &a, unsigned offset, void *dst, unsigned count) {
    noc_async_read(a.get_noc_addr(offset / page_size, offset % page_size), local(dst), count);
}

template<class Access>
inline void write_bytes(const Access &a, unsigned offset, const void *src, unsigned count) {
    noc_async_write(local(src), a.get_noc_addr(offset / page_size, offset % page_size), count);
}

template<class Access>
inline void wait_record(const Access &a, unsigned index, unsigned tag, void *scratch) {
    const auto *ready = reinterpret_cast<const volatile uint32_t *>(scratch);
    do {
        read_bytes(a, index * slot_size, scratch, dma_alignment);
        noc_async_read_barrier();
    } while (*ready != tag);
}

inline constexpr unsigned record_cb = 8;
inline constexpr unsigned reader_stack = 9;
inline constexpr unsigned writer_stack = 10;
inline constexpr unsigned ref_cb = 11;
inline constexpr unsigned deblock_cb = 12;
inline constexpr unsigned stack_bytes = 8192;

}  // namespace h264enc

extern "C" __attribute__((used, noinline)) void h264enc_thread();

inline void h264enc_entry(unsigned stack_cb) {
    // The reserved page is private scratch. Its producer pointer stays at the base.
    cb_reserve_back(stack_cb, 1);
    const uintptr_t stack = get_write_ptr(stack_cb) + h264enc::stack_bytes;
    asm volatile("mv s1, sp\n\tmv sp, %0\n\tcall h264enc_thread\n\tmv sp, s1"
                 : : "r"(stack) : "s1", "ra", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
                                  "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "memory");
}
