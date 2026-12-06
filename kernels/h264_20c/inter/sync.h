#pragma once

static inline uint32_t wall_ticks() {
    asm volatile("" ::: "memory");
    return *reinterpret_cast<volatile const uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}

static __attribute__((noinline)) uint64_t peer_noc_addr(unsigned rank, uint32_t l1_addr) {
    auto c = get_virtual_coord_from_worker_logical_coord(rank % GRID_X, rank / GRID_X);
    return get_noc_addr(c.x, c.y, l1_addr);
}

static __attribute__((noinline)) void notify_word(unsigned peer_rank, uint32_t l1_addr, uint32_t value) {
    noc_inline_dw_write(peer_noc_addr(peer_rank, l1_addr), value);
    noc_async_write_barrier();
}

static __attribute__((noinline)) void peer_write_and_notify(unsigned peer_rank, uint32_t src_l1,
                                                            uint32_t dst_l1, uint32_t bytes,
                                                            uint32_t flag_l1, uint32_t flag_val) {
    noc_async_write(src_l1, peer_noc_addr(peer_rank, dst_l1), bytes);
    noc_async_write_barrier();
    noc_inline_dw_write(peer_noc_addr(peer_rank, flag_l1), flag_val);
    noc_async_write_barrier();
}

static __attribute__((noinline)) void broadcast_abort(uint32_t sync_base, uint32_t ep, unsigned self_rank) {
    uint32_t off = sync_base + uint32_t(offsetof(SyncPage, abort));
    for (unsigned r = 0; r < GRID_CORES; ++r) {
        if (r != self_rank) noc_inline_dw_write(peer_noc_addr(r, off), ep);
    }
    noc_async_write_barrier();
}

static __attribute__((noinline)) bool wait_eq(volatile uint32_t* flag, uint32_t expected,
                                              volatile uint32_t* abort_flag, uint32_t ep,
                                              uint32_t& wait_ticks) {
    const uint32_t start = wall_ticks();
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
        if ((wall_ticks() - start) >= WAIT_TIMEOUT_TICKS) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
    }
}

static __attribute__((noinline)) bool wait_epoch_col(volatile uint32_t* flag, uint32_t ep, uint32_t need,
                                                     volatile uint32_t* abort_flag, uint32_t& wait_ticks) {
    const uint32_t start = wall_ticks();
    for (;;) {
        invalidate_l1_cache();
        uint32_t v = *flag;
        if ((v >> 16) == ep && (v & 0xffffu) >= need) {
            wait_ticks += wall_ticks() - start;
            return true;
        }
        if (abort_flag && *abort_flag == ep) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
        if ((wall_ticks() - start) >= WAIT_TIMEOUT_TICKS) {
            wait_ticks += wall_ticks() - start;
            return false;
        }
    }
}
