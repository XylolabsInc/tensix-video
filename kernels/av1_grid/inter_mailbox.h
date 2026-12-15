// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

namespace av1_inter_mailbox {
constexpr uint32_t page_bytes = 4096;
constexpr uint32_t stack_bytes = 16384;
constexpr uint32_t signature = 0x34564150;
constexpr uint32_t ev_cb = 0, dir_cb = 1, sync_cb = 2;
constexpr uint32_t control_cb = 3, picture_cb = 4, scratch_cb = 5;
constexpr uint32_t refs_cb = 7, ref_meta_cb = 8;

struct RefSlotMeta {
    uint32_t width, height, stride, rows, valid, bytes, pad0, pad1;
};

#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_MATH)
union Header {
    Av1ReconTile tile;
    Av1ReconBlock block;
    Av1ReconPalette palette;
    Av1ReconInter inter;
    Av1ReconTx transform;
};

struct Record {
    Header header;
    Av1ReconEvent event;
    bool has_payload;
    alignas(16) uint32_t payload[1024];
};

constexpr uint32_t queue_size = 2;

struct Mailbox {
    volatile uint32_t ready, completed, producer_status, consumer_status;
    uint32_t state, stack_top, picture, budget;
    uint32_t picture_bytes, width, height, stride, rows, monochrome;
    Av1RefPic refs[8];
    Av1IntraCounts counts;
    Av1InterCounts inter_counts;
    Record records[queue_size];
};
#endif
}
