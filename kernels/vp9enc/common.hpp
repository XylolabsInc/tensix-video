// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Shared Tensix kernel definitions for VP9 Profile 0 multi-core encoder. */
#pragma once

#include <stdint.h>

namespace vp9enc {

constexpr uint32_t PAGE_BYTES = 1024u;
constexpr uint32_t CODE_PAGE_BYTES = 4096u;
constexpr uint32_t DMA_ALIGN = 64u;
constexpr uint32_t SB_SLOT_BYTES = 20480u;      /* 20 * 1024 B */
constexpr uint32_t SB_SLOT_PAGES = SB_SLOT_BYTES / PAGE_BYTES;
constexpr uint32_t MI_SLOT_BYTES = 512u;        /* 384 B Vp9V3SbMiMeta padded to 512 B */
constexpr uint32_t PREV_MI_CB_OFFSET = 19456u;  /* 19 * 1024 B inside 20 KiB CB 8 slot */
constexpr uint32_t LF_SYNC_OFFSET = 19456u;     /* Page 19 of DRAM SB record slot: +0 LF ready */
constexpr uint32_t UNFILT_SYNC_OFFSET = 19520u; /* Page 19 + 64: unfiltered plane pixels flushed */
constexpr uint32_t TILE_BUF_BYTES = 131072u;    /* 128 KiB direct L1/DRAM tile buffer per bool core */
constexpr uint32_t COUNTS_STAGE_BYTES = 16384u; /* 16 KiB counts slot per bool core (>= 8256 B Vp9V3Counts) */
constexpr uint32_t TILE_STAGE_SLOT_BYTES = TILE_BUF_BYTES + COUNTS_STAGE_BYTES; /* 144 KiB = 144 pages */
constexpr uint32_t TILE_STAGE_SLOT_PAGES = TILE_STAGE_SLOT_BYTES / PAGE_BYTES;
constexpr uint32_t COUNTS_STAGE_PAGES = 9u;     /* ceil(8256 / 1024) = 9 pages */
constexpr uint32_t PROBS_PAGES = 3u;            /* 3072 B Vp9V3ProbsState */

constexpr uint32_t STATUS_OK = 0u;
constexpr uint32_t STATUS_NEED_CAPACITY = 1u;
constexpr uint32_t STATUS_TIMEOUT = 0x54494D45u; /* 'TIME' */

constexpr uint32_t FLAG_ALLOW_HP = 1u << 0;
constexpr uint32_t FLAG_SUBPEL   = 1u << 1;
constexpr uint32_t FLAG_LOOP_FLT = 1u << 2;

enum ArgIndex : uint32_t {
    ARG_SOURCE_ADDR = 0,
    ARG_RECORDS_ADDR = 1,
    ARG_RECON_ADDR = 2,
    ARG_OUTPUT_ADDR = 3,
    ARG_COMPLETION_ADDR = 4,
    ARG_CODE_ADDR = 5,
    ARG_REF_ADDR = 6,
    ARG_PREV_MI_ADDR = 7,
    ARG_CUR_MI_ADDR = 8,
    ARG_UNFILT_ADDR = 9,
    ARG_RC_ADDR = 10,
    ARG_WIDTH = 11,
    ARG_HEIGHT = 12,
    ARG_BASE_Q = 13,
    ARG_TAG = 14,
    ARG_RANK = 15,
    ARG_NUM_WORKERS = 16,
    ARG_OUTPUT_PAGES = 17,
    ARG_WAIT_UNIT = 18,
    ARG_IS_KEY = 19,
    ARG_USE_PREV_MVS = 20,
    ARG_FLAGS = 21,
    ARG_TARGET_BPS_LO = 22,
    ARG_TARGET_BPS_HI = 23,
    ARG_FPS_NUM = 24,
    ARG_FPS_DEN = 25,
    ARG_FRAME_TAG = 26,
    ARG_TILE_STAGE_ADDR = 27,
    ARG_PROBS_ADDR = 28,
};

enum CtIndex : uint32_t {
    CT_CODE_PAGES = 0,
    CT_SOURCE_ARGS = 1,
    CT_RECORDS_ARGS = 2,
    CT_RECON_ARGS = 3,
    CT_OUTPUT_ARGS = 4,
    CT_COMPLETION_ARGS = 5,
    CT_CODE_ARGS = 6,
    CT_REF_ARGS = 7,
    CT_PREV_MI_ARGS = 8,
    CT_CUR_MI_ARGS = 9,
    CT_UNFILT_ARGS = 10,
    CT_RC_ARGS = 11,
    CT_TILE_STAGE_ARGS = 12,
    CT_PROBS_ARGS = 13,
};

enum TimeoutSite : uint32_t {
    SITE_NONE = 0,
    SITE_WORKER_ABOVE = 1,
    SITE_BOOL_SB = 2,
    SITE_LF_ALL_SBS = 3,
    SITE_LF_CAND = 4,
    SITE_LF_CHOICE = 5,
    SITE_WORKER_LEFT = 6,
    SITE_LF_ROW = 7,
    SITE_LF_COPY = 8,
    SITE_BOOL_TILE = 9,
};

/* Disjoint cache-line NCRISC->BRISC per-SB parallel pre-ME handoff at offset 0 of CB 9. */
struct alignas(64) Vp9MeHandoff {
    alignas(64) volatile uint32_t req_seq;
    uint32_t mi_rows, mi_cols, sbx, sby;
    uint32_t ac_q, lambda;
    int32_t allow_hp, enable_subpel;
    uint32_t src_y_addr, ref_y_addr;
    alignas(64) volatile uint32_t cancel_seq;
    alignas(64) volatile uint32_t ack_seq;
    alignas(64) volatile uint32_t blk_tok[16];
    alignas(64) uint8_t blk_valid[16];
    alignas(64) Vp9V3Mv mv[16];
};

static inline uint32_t vp9_sse_zero_rect(const uint8_t *src, const uint8_t *ref,
                                         unsigned lx0, unsigned ly0, unsigned N) {
    uint32_t s = 0u;
    for (unsigned r = 0u; r < N; ++r) {
        const uint8_t *sr = src + (ly0 + r) * 64u + lx0;
        const uint8_t *rr = ref + (ly0 + 19u + r) * 104u + (lx0 + 19u);
        for (unsigned c = 0u; c < N; c += 4u) {
            int32_t d0 = static_cast<int32_t>(sr[c + 0u]) - static_cast<int32_t>(rr[c + 0u]);
            int32_t d1 = static_cast<int32_t>(sr[c + 1u]) - static_cast<int32_t>(rr[c + 1u]);
            int32_t d2 = static_cast<int32_t>(sr[c + 2u]) - static_cast<int32_t>(rr[c + 2u]);
            int32_t d3 = static_cast<int32_t>(sr[c + 3u]) - static_cast<int32_t>(rr[c + 3u]);
            s += static_cast<uint32_t>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
        }
    }
    return s;
}

static inline void fence_memory() {
    asm volatile("fence" ::: "memory");
}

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

/* Latched 64-bit wrap-safe wall clock in 256-cycle ticks. */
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
static inline int wait_dram_tag_status(const Access &records, uint32_t byte_offset, uint32_t expected_tag,
                                       uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    const uint32_t start = wall_units();
    const auto *ready_ptr = reinterpret_cast<const volatile uint32_t *>(scratch64);
    uint32_t spins = 128u;
    for (;;) {
        read_dram_bytes(records, byte_offset, scratch64, DMA_ALIGN);
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t v = *ready_ptr;
        if (v == expected_tag) {
            return 1;
        }
        if (v == STATUS_TIMEOUT) {
            return -1;
        }
        uint32_t now = wall_units();
        if ((now - start) >= wait_unit || (now - frame_start) >= 4u * wait_unit) {
            return 0;
        }
        for (uint32_t k = 0u; k < spins; ++k) {
            asm volatile("nop");
        }
        if (spins < 4096u) spins <<= 1;
    }
}

template <class Access>
static inline bool wait_dram_tag(const Access &records, uint32_t byte_offset, uint32_t expected_tag,
                                 uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    return wait_dram_tag_status(records, byte_offset, expected_tag, scratch64, frame_start, wait_unit) == 1;
}

template <class Access>
static inline bool wait_sb_ready(const Access &records, uint32_t slot_idx, uint32_t expected_tag,
                                 uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    return wait_dram_tag(records, slot_idx * SB_SLOT_BYTES, expected_tag, scratch64, frame_start, wait_unit);
}

template <class Access>
static inline bool wait_unfilt_ready(const Access &records, uint32_t slot_idx, uint32_t expected_tag,
                                     uint32_t *scratch64, uint32_t frame_start, uint32_t wait_unit) {
    return wait_dram_tag(records, slot_idx * SB_SLOT_BYTES + UNFILT_SYNC_OFFSET, expected_tag, scratch64, frame_start, wait_unit);
}

}  // namespace vp9enc
