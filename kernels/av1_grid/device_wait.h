// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

namespace av1_wait {
constexpr uint32_t aborted = UINT32_MAX;

static inline uint64_t cycles64() {
    uint32_t lo = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t hi = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
static inline uint32_t cycles() { return reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); }
static inline void fence() { asm volatile("fence rw, rw" ::: "memory"); }

static inline void publish(volatile uint32_t& word, uint32_t value) {
    fence();
    word = value;
}

template <typename Ready>
static inline bool until(uint64_t start, uint64_t budget, Ready ready) {
    do {
        invalidate_l1_cache();
        fence();
        if (ready()) {
            fence();
            return true;
        }
    } while (cycles64() - start < budget);
    return false;
}

static inline bool front_ready(uint32_t cb, uint32_t pages) {
    const uint16_t received = *get_cb_tiles_received_ptr(cb);
    const uint16_t acked = *get_cb_tiles_acked_ptr(cb);
    return static_cast<uint16_t>(received - acked) >= pages;
}

static inline volatile uint32_t& control_address() {
#ifdef COMPILE_FOR_TRISC
    /* Blackhole TRISCs do not export sem_l1_base. Use the active dispatch's L1 semaphore zero. */
    const auto* mailboxes = reinterpret_cast<const volatile mailboxes_t*>(MEM_MAILBOX_BASE);
    const auto& config = mailboxes->launch[mailboxes->launch_msg_rd_ptr].kernel_config;
    constexpr auto core = ProgrammableCoreType::TENSIX;
    return *reinterpret_cast<volatile uint32_t*>(config.kernel_config_base[core] + config.sem_offset[core]);
#else
    return *reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
#endif
}

#ifndef COMPILE_FOR_TRISC
constexpr uint32_t status_cb = 31;
constexpr uint32_t status_page_words = 1024;

static inline void publish_control(uint32_t cb, uint32_t pages, uint32_t address) {
    publish(control_address(), address);
    fence();
    cb_push_back(cb, pages);
}

/* The producer owns the write pointer. Only the consumer can free more pages. */
static inline bool reserve(uint32_t cb, uint32_t pages, uint32_t budget) {
    return until(cycles64(), budget, [&] { return cb_pages_reservable_at_back(cb, pages); });
}

static inline bool reads_done(uint32_t budget) {
    const bool ok = until(cycles64(), budget, [] {
        if constexpr (noc_mode == DM_DYNAMIC_NOC) return ncrisc_dynamic_noc_reads_flushed(noc_index);
        else return ncrisc_noc_reads_flushed(noc_index);
    });
    if (ok) invalidate_l1_cache();
    return ok;
}

static inline bool writes_done(uint32_t budget) {
    return until(cycles64(), budget, [] {
        if constexpr (noc_mode == DM_DYNAMIC_NOC) return ncrisc_dynamic_noc_nonposted_writes_flushed(noc_index);
        else return ncrisc_noc_nonposted_writes_flushed(noc_index);
    });
}

template <typename Accessor>
static inline void write_dram_bytes(const Accessor& acc, uint32_t base_page, uint32_t byte_off,
                                    uint32_t l1_addr, uint32_t nbytes) {
    constexpr uint32_t page_sz = 4096;
    fence();
    while (nbytes) {
        const uint32_t page = base_page + (byte_off / page_sz);
        const uint32_t off = byte_off % page_sz;
        const uint32_t space = page_sz - off;
        const uint32_t chunk = nbytes < space ? nbytes : space;
        noc_async_write(l1_addr, acc.get_noc_addr(page, off), chunk);
        byte_off += chunk;
        l1_addr += chunk;
        nbytes -= chunk;
    }
}

template <typename Accessor>
static __attribute__((noinline)) void report_status(const Accessor& result, uint32_t signature,
                                                    uint32_t status, uint32_t budget) {
    /* The reader owns this fixed scratch page even if another CB is full. */
    const uint32_t address = get_write_ptr(status_cb);
    auto* head = reinterpret_cast<volatile uint32_t*>(address);
    head[0] = signature;
    head[1] = status;
    for (uint32_t i = 2; i < status_page_words; ++i) head[i] = 0;
    fence();
    noc_async_write_page(0, result, address);
    writes_done(budget);
}
#endif
}
