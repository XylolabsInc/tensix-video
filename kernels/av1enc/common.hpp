// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Shared Tensix kernel definitions for AV1 Main 8-bit multi-core encoder. */
#pragma once

#include <stdint.h>

namespace av1enc {

constexpr uint32_t PAGE_BYTES = 1024u;
constexpr uint32_t CODE_PAGE_BYTES = 4096u;
constexpr uint32_t DMA_ALIGN = 64u;
constexpr uint32_t SB_SLOT_BYTES = 20480u;    /* 20 * 1024 B */
constexpr uint32_t SB_SLOT_PAGES = SB_SLOT_BYTES / PAGE_BYTES;
constexpr uint32_t SB_DATA_PAGES = 19u;       /* Av1V3SbRecord payload <= 19,456 B */
constexpr uint32_t CDF_PAGES = 6u;            /* Av1V3CdfState = 6 * 1024 B = 6,144 B */
constexpr uint32_t EC_BODY_BYTES = 131072u;   /* 128 KiB CB 11 on each EC core */
constexpr uint32_t TILE_STAGE_BYTES = 131072u;/* 128 KiB DRAM staging slot per tile */

constexpr uint32_t STATUS_OK = 0u;
constexpr uint32_t STATUS_NEED_CAPACITY = 1u;
constexpr uint32_t STATUS_TIMEOUT = 0x54494D45u; /* 'TIME' */

constexpr uint32_t FLAG_ALLOW_HP = 1u << 0;
constexpr uint32_t FLAG_SUBPEL   = 1u << 1;
constexpr uint32_t FLAG_LOOP_FLT = 1u << 2;

/* Compile-time arg slots: ct = [code_pages, *offsets(0..10), *flat_dram_args] */
enum CtIndex : uint32_t {
    CT_CODE_PAGES = 0,
    CT_SOURCE_ARGS = 1,
    CT_REF_ARGS = 2,
    CT_RECORDS_ARGS = 3,
    CT_RECON_ARGS = 4,
    CT_OUTPUT_ARGS = 5,
    CT_COMPLETION_ARGS = 6,
    CT_CODE_ARGS = 7,
    CT_UNFILT_ARGS = 8,
    CT_RC_ARGS = 9,
    CT_TILE_STAGE_ARGS = 10,
    CT_CDF_ARGS = 11,
};

enum ArgIndex : uint32_t {
    ARG_SOURCE_ADDR = 0,
    ARG_REF_ADDR = 1,
    ARG_RECORDS_ADDR = 2,
    ARG_RECON_ADDR = 3,
    ARG_OUTPUT_ADDR = 4,
    ARG_COMPLETION_ADDR = 5,
    ARG_CODE_ADDR = 6,
    ARG_UNFILT_ADDR = 7,
    ARG_RC_ADDR = 8,
    ARG_TILE_STAGE_ADDR = 9,
    ARG_CDF_ADDR = 10,
    ARG_WIDTH = 11,
    ARG_HEIGHT = 12,
    ARG_BASE_Q = 13,
    ARG_TAG = 14,
    ARG_IS_INTER = 15,
    ARG_RANK = 16,
    ARG_NUM_WORKERS = 17,
    ARG_OUTPUT_PAGES = 18,
    ARG_WAIT_UNIT = 19,
    ARG_FLAGS = 20,
    ARG_TARGET_BPS_LO = 21,
    ARG_TARGET_BPS_HI = 22,
    ARG_FPS_NUM = 23,
    ARG_FPS_DEN = 24,
    ARG_FRAME_TAG = 25,
    ARG_NUM_EC = 26,
};

enum TimeoutSite : uint32_t {
    SITE_NONE = 0,
    SITE_WORKER_ABOVE = 1,
    SITE_WORKER_ABOVE_RIGHT = 2,
    SITE_EC_SB = 3,
    SITE_WORKER_LEFT = 4,
    SITE_LF_ALL_SBS = 5,
    SITE_LF_BARRIER = 6,
    SITE_LF_CHOICE = 7,
    SITE_EC_TILE = 8,
};

enum WaitStatus : uint32_t {
    WAIT_OK = 0,
    WAIT_LOCAL_TIMEOUT = 1,
    WAIT_PEER_TIMEOUT = 2,
};

/* Disjoint cache-line NCRISC->BRISC per-SB parallel pre-ME handoff at offset 0 of CB 9. */
struct alignas(64) Av1MeHandoff {
    alignas(64) volatile uint32_t req_seq;
    int32_t tr1, tc1, sby, sbx;
    uint32_t ac_q, lambda;
    int32_t allow_hp, enable_subpel;
    uint32_t src_y_addr, ref_y_addr;
    alignas(64) volatile uint32_t cancel_seq;
    alignas(64) volatile uint32_t ack_seq;
    alignas(64) volatile uint32_t blk_tok[16];
    alignas(64) uint8_t blk_valid[16];
    alignas(64) Av1V3Mv mv[16];
};

static inline uint32_t av1_sse_zero_rect(const uint8_t *src, const uint8_t *ref,
                                         int lx0, int ly0, int N) {
    uint32_t s = 0u;
    for (int r = 0; r < N; ++r) {
        const uint8_t *sr = src + (ly0 + r) * 64 + lx0;
        const uint8_t *rr = ref + (ly0 + 19 + r) * 104 + (lx0 + 19);
        for (int c = 0; c < N; c += 4) {
            int32_t d0 = static_cast<int32_t>(sr[c + 0]) - static_cast<int32_t>(rr[c + 0]);
            int32_t d1 = static_cast<int32_t>(sr[c + 1]) - static_cast<int32_t>(rr[c + 1]);
            int32_t d2 = static_cast<int32_t>(sr[c + 2]) - static_cast<int32_t>(rr[c + 2]);
            int32_t d3 = static_cast<int32_t>(sr[c + 3]) - static_cast<int32_t>(rr[c + 3]);
            s += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        }
    }
    return s;
}

/* SFPU tile word index matching 4-face 16x16 tile layout. */
static inline unsigned sfpu_word(unsigned vec, unsigned lane) {
    return 64u * (vec >> 1) + (vec & 1u) + 2u * lane;
}

static inline uint32_t l1_addr(const volatile void *p) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p));
}

static inline uint32_t align_up(uint32_t x, uint32_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

static inline uint32_t min_u32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

/* Memory: Hardware memory fence after local L1 writes before any cross-core notify/DMA. */
static inline void fence_memory() {
    asm volatile("fence" ::: "memory");
}

/* Timer: 64-bit latched wrap-safe wall clock in 256-cycle units. */
static inline uint32_t wall_units() {
    const auto *high = reinterpret_cast<const volatile uint32_t *>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    const auto *low = reinterpret_cast<const volatile uint32_t *>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t hi, lo;
    do {
        hi = *high;
        asm volatile("" ::: "memory");
        lo = *low;
    } while (*high != hi);
    return (hi << 24) | (lo >> 8);
}

template <class Access>
static inline void read_dram_bytes(const Access &acc, uint32_t byte_offset, void *dst, uint32_t count) {
    uint32_t dst_addr = l1_addr(dst);
    while (count > 0u) {
        uint32_t page = byte_offset / PAGE_BYTES;
        uint32_t off = byte_offset % PAGE_BYTES;
        uint32_t chunk = min_u32(count, PAGE_BYTES - off);
        noc_async_read(acc.get_noc_addr(page, off), dst_addr, chunk);
        byte_offset += chunk;
        dst_addr += chunk;
        count -= chunk;
    }
}

template <class Access>
static inline void write_dram_bytes(const Access &acc, uint32_t byte_offset, const void *src, uint32_t count) {
    uint32_t src_addr = l1_addr(src);
    while (count > 0u) {
        uint32_t page = byte_offset / PAGE_BYTES;
        uint32_t off = byte_offset % PAGE_BYTES;
        uint32_t chunk = min_u32(count, PAGE_BYTES - off);
        noc_async_write(src_addr, acc.get_noc_addr(page, off), chunk);
        byte_offset += chunk;
        src_addr += chunk;
        count -= chunk;
    }
}

template <class Access>
static inline WaitStatus wait_dram_tag_status(const Access &records, uint32_t byte_offset, uint32_t expected_tag,
                                              uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    const uint32_t start = wall_units();
    const auto *ready_ptr = reinterpret_cast<const volatile uint32_t *>(scratch64);
    uint32_t spins = 128u;
    for (;;) {
        read_dram_bytes(records, byte_offset, scratch64, DMA_ALIGN);
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t v = *ready_ptr;
        if (v == expected_tag) return WAIT_OK;
        if (v == STATUS_TIMEOUT) return WAIT_PEER_TIMEOUT;
        uint32_t now = wall_units();
        if ((now - start) >= wait_unit || (now - frame_start) >= 4u * wait_unit) {
            return WAIT_LOCAL_TIMEOUT;
        }
        for (uint32_t k = 0u; k < spins; ++k) asm volatile("nop");
        if (spins < 4096u) spins <<= 1;
    }
}

template <class Access>
static inline bool wait_dram_tag(const Access &records, uint32_t byte_offset, uint32_t expected_tag,
                                 uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    return wait_dram_tag_status(records, byte_offset, expected_tag, scratch64, frame_start, wait_unit) == WAIT_OK;
}

template <class Access>
static inline bool wait_sb_ready(const Access &records, uint32_t sb_idx, uint32_t expected_tag,
                                 uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    return wait_dram_tag(records, sb_idx * SB_SLOT_BYTES, expected_tag, scratch64, frame_start, wait_unit);
}

}  // namespace av1enc
