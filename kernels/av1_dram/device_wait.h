// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

namespace av1_wait {
constexpr uint32_t aborted = UINT32_MAX;

static inline uint64_t cycles64() {
    uint32_t hi, lo;
    do {
        hi = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H);
        lo = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    } while (reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H) != hi);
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
static inline void publish_control(uint32_t cb, uint32_t pages, uint32_t value) {
    publish(control_address(), value);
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

static inline void stage_for_noc(volatile uint32_t& last, uint32_t value) {
    fence();
    last = value;
    const uint32_t staged = last;
    asm volatile("addi zero, %0, 0" :: "r"(staged) : "memory");
}

// The tag is in the first NoC word. The caller owns the source until both acks.
static inline bool publish_record(uint64_t destination, uint32_t source, uint32_t bytes,
                                  volatile uint32_t& tag, uint32_t ready, uint32_t budget) {
    if (bytes < NOC_WORD_BYTES || reinterpret_cast<uint32_t>(&tag) - source >= NOC_WORD_BYTES)
        return false;
    stage_for_noc(tag, 0);
    noc_async_write(source, destination, bytes);
    if (!writes_done(budget)) return false;
    stage_for_noc(tag, ready);
    noc_async_write_one_packet(source, destination, NOC_WORD_BYTES);
    return writes_done(budget);
}

#endif
}
