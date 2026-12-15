// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static inline void mem_fence() {
#if defined(__riscv)
    asm volatile("fence" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static inline uint32_t wall_ticks() {
    asm volatile("" ::: "memory");
    return *reinterpret_cast<volatile const uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}

static inline uint32_t wall_units() {
#if defined(__riscv)
    const auto* high = reinterpret_cast<volatile const uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    const auto* low = reinterpret_cast<volatile const uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t hi, lo;
    do {
        asm volatile("" ::: "memory");
        hi = *high;
        lo = *low;
    } while (*high != hi);
    return (hi << 24) | (lo >> 8);
#else
    return wall_ticks() >> 8;
#endif
}

[[nodiscard]] static inline bool drain_reads() {
#if defined(__riscv)
    if (ncrisc_noc_reads_flushed(noc_index)) {
        invalidate_l1_cache();
        return true;
    }
    const uint32_t start_u = wall_units();
    while (!ncrisc_noc_reads_flushed(noc_index)) {
        if (uint32_t(wall_units() - start_u) >= WAIT_TIMEOUT_UNITS) {
            invalidate_l1_cache();
            return false;
        }
    }
    invalidate_l1_cache();
    return true;
#else
    noc_async_read_barrier();
    invalidate_l1_cache();
    return true;
#endif
}

[[nodiscard]] static inline bool drain_writes() {
#if defined(__riscv)
    if (ncrisc_noc_nonposted_writes_flushed(noc_index)) return true;
    const uint32_t start_u = wall_units();
    while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
        if (uint32_t(wall_units() - start_u) >= WAIT_TIMEOUT_UNITS) return false;
    }
    return true;
#else
    noc_async_write_barrier();
    return true;
#endif
}

static __attribute__((noinline)) uint64_t peer_noc_addr(unsigned rank, uint32_t l1_addr, unsigned grid_x) {
    auto c = get_virtual_coord_from_worker_logical_coord(rank % grid_x, rank / grid_x);
    return get_noc_addr(c.x, c.y, l1_addr);
}

static __attribute__((noinline)) bool notify_word(unsigned peer_rank, uint32_t l1_addr, uint32_t value,
                                                  unsigned grid_x) {
    mem_fence();
    noc_inline_dw_write(peer_noc_addr(peer_rank, l1_addr, grid_x), value);
    return drain_writes();
}

static inline void notify_word_posted(uint64_t dst_noc_addr, uint32_t value) {
    mem_fence();
    noc_inline_dw_write(dst_noc_addr, value);
}

static __attribute__((noinline)) bool peer_write_and_notify_noc(uint64_t dst_noc, uint32_t src_l1,
                                                                uint32_t bytes, uint64_t flag_noc,
                                                                uint32_t flag_val) {
    mem_fence();
    noc_async_write(src_l1, dst_noc, bytes);
    if (!drain_writes()) return false;
    noc_inline_dw_write(flag_noc, flag_val);
    return true;
}

static __attribute__((noinline)) bool broadcast_abort(uint32_t sync_base, uint32_t ep, unsigned self_rank,
                                                      unsigned grid_cores, unsigned grid_x) {
    mem_fence();
    uint32_t off = sync_base + uint32_t(offsetof(SyncPage, abort));
    for (unsigned r = 0; r < grid_cores; ++r) {
        if (r != self_rank) noc_inline_dw_write(peer_noc_addr(r, off, grid_x), ep);
    }
    return drain_writes();
}

static __attribute__((noinline)) bool wait_eq(volatile uint32_t* flag, uint32_t expected,
                                              volatile uint32_t* abort_flag, uint32_t ep,
                                              uint32_t& wait_ticks) {
    invalidate_l1_cache();
    if (*flag == expected) return true;
    const uint32_t start = wall_ticks();
    const uint32_t start_u = wall_units();
    for (;;) {
        invalidate_l1_cache();
        if (*flag == expected) {
            wait_ticks += wall_ticks() - start;
            return true;
        }
        if (abort_flag && *abort_flag == ep) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
        if (uint32_t(wall_units() - start_u) >= WAIT_TIMEOUT_UNITS) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
    }
}

static __attribute__((noinline)) bool wait_epoch_col(volatile uint32_t* flag, uint32_t ep, uint32_t need,
                                                     volatile uint32_t* abort_flag, uint32_t& wait_ticks) {
    invalidate_l1_cache();
    uint32_t v = *flag;
    if ((v >> 16) == ep && (v & 0xffffu) >= need) return true;
    const uint32_t start = wall_ticks();
    const uint32_t start_u = wall_units();
    for (;;) {
        invalidate_l1_cache();
        v = *flag;
        if ((v >> 16) == ep && (v & 0xffffu) >= need) {
            wait_ticks += wall_ticks() - start;
            return true;
        }
        if (abort_flag && *abort_flag == ep) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
        if (uint32_t(wall_units() - start_u) >= WAIT_TIMEOUT_UNITS) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
    }
}
