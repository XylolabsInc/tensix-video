// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include <stddef.h>
#include <stdint.h>

namespace h264enc {

constexpr unsigned page_size = 1024;
constexpr unsigned tile_bytes = 4096;
constexpr unsigned slot_size = 2048;
constexpr unsigned dma_alignment = 64;
constexpr unsigned max_width = 1920;
constexpr unsigned max_height = 1088;
constexpr unsigned max_cols = max_width / 16;
constexpr unsigned max_rows = max_height / 16;
constexpr unsigned max_mbs = max_cols * max_rows;
constexpr unsigned max_slices = 15;
constexpr uint32_t ready_abort = 0xdeadbeefu;

constexpr unsigned align_up(unsigned n, unsigned alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

struct Picture {
    unsigned width, height, fps_num, fps_den, qp, tag;
    unsigned is_p = 0;         // 0 = IDR I slice, 1 = non-IDR reference P slice
    unsigned frame_num = 0;    // 0 on IDR, increments mod 16 on reference P
    unsigned idr_pic_id = 0;   // alternates 0/1 on consecutive IDRs
    unsigned deblock = 1;      // 1 = enable deblocking (disable_deblocking_filter_idc=0)
    unsigned cabac = 1;        // 0 = Baseline+CAVLC, 1 = Main+CABAC
    unsigned init_qp = 26;     // PPS pic_init_qp_minus26 = init_qp - 26; slice_qp_delta = qp - init_qp

    unsigned cols() const { return align_up(width, 16) / 16; }
    unsigned rows() const { return align_up(height, 16) / 16; }
    unsigned span(unsigned plane) const { return plane ? 8 : 16; }
    unsigned visible_width(unsigned plane) const { return plane ? width / 2 : width; }
    unsigned visible_height(unsigned plane) const { return plane ? height / 2 : height; }
    unsigned stride(unsigned plane) const { return align_up(visible_width(plane), dma_alignment); }
    unsigned plane_bytes(unsigned plane) const { return stride(plane) * visible_height(plane); }
    unsigned offset(unsigned plane) const {
        return plane ? plane_bytes(0) + (plane == 2 ? plane_bytes(1) : 0) : 0;
    }
    unsigned bytes() const { return plane_bytes(0) + 2 * plane_bytes(1); }
    unsigned mb_width(unsigned plane) const { return cols() * span(plane); }
    unsigned mb_height(unsigned plane) const { return rows() * span(plane); }
    unsigned mb_stride(unsigned plane) const { return align_up(mb_width(plane), dma_alignment); }
    unsigned mb_plane_bytes(unsigned plane) const { return mb_stride(plane) * mb_height(plane); }
    unsigned mb_offset(unsigned plane) const {
        return plane ? mb_plane_bytes(0) + (plane == 2 ? mb_plane_bytes(1) : 0) : 0;
    }
    unsigned mb_bytes() const { return mb_plane_bytes(0) + 2 * mb_plane_bytes(1); }
    unsigned dmeta_row_stride() const { return align_up(cols() * 16u, dma_alignment); }

    bool valid() const {
        return width && height && !(width & 1) && !(height & 1) &&
               width <= max_width && height <= max_height &&
               fps_num && fps_num <= 0x7fffffffu && fps_den && qp <= 51 && init_qp <= 51 && tag;
    }
};

constexpr unsigned pixel_offset(unsigned plane) {
    return plane ? 256 + 64 * (plane - 1) : 0;
}

constexpr unsigned edge_offset(unsigned plane) {
    return plane ? 16 + 8 * (plane - 1) : 0;
}

constexpr unsigned block_offset(unsigned plane) {
    return plane ? 16 + 4 * (plane - 1) : 0;
}

enum MbKind : uint8_t { mb_i16 = 0, mb_p16 = 1, mb_pskip = 2, mb_p16x8 = 3, mb_p8x16 = 4 };

struct Edges {
    uint8_t bottom[32], right[32];
};

struct MotionInfo {
    int16_t mv_x[4];      // quarter-luma MVs for 8x8 quadrants (0=TL, 1=TR, 2=BL, 3=BR)
    int16_t mv_y[4];
    uint8_t is_inter;     // 1 for inter, 0 for intra
    uint8_t pad[3];
};

struct Record {
    Edges edge;           // offset 0 in Record (64 in Slot)
    MotionInfo motion;    // offset 64 in Record (128 in Slot, 64-byte aligned)
    uint8_t motion_pad[dma_alignment - sizeof(MotionInfo)];
    int16_t ac[24][16];   // I16: AC at 1..15; P16 luma: all 16 at 0..15, chroma AC at 1..15
    int16_t dc[3][16];    // I16: luma DC (16) + chroma DC (4 each); P16: chroma DC (4 each)
    uint8_t nz[24];       // nonzero counts for CAVLC nC, CABAC cbf, and deblocking bS
    uint8_t pixels[384];  // unfiltered reconstruction (Y 256, U 64, V 64)
    int16_t mvd_x, mvd_y;   // partition 0 quarter-luma MVD
    int16_t mvd2_x, mvd2_y; // partition 1 quarter-luma MVD (16x8 / 8x16)
    uint8_t mb_kind;      // MbKind: mb_i16, mb_p16, mb_pskip
    uint8_t luma_mode;    // Intra_16x16 luma mode (0=V, 1=H, 2=DC)
    uint8_t chroma_mode;  // Intra chroma mode (0=DC, 1=H, 2=V)
    uint8_t luma_cbp;     // I16: 0 or 1 (luma_ac); P16: 4-bit quadrant mask 0..15
    uint8_t chroma_cbp;   // 0, 1, or 2
};

// The publication word occupies its own aligned NoC transfer.
struct alignas(dma_alignment) Slot {
    uint32_t ready;
    uint32_t reserved[dma_alignment / sizeof(uint32_t) - 1];
    Record record;
};
static_assert(sizeof(Slot) <= slot_size);
static_assert(offsetof(Slot, record) == dma_alignment);
static_assert(offsetof(Record, motion) == dma_alignment);

// Compact per-MB metadata for in-loop deblocking.
struct DeblockMeta {
    int16_t mv_x[2];
    int16_t mv_y[2];
    uint8_t is_intra;
    uint8_t part_mode;    // 0 = 16x16/skip/intra, 1 = 16x8, 2 = 8x16
    uint8_t nz_mask_lo;
    uint8_t nz_mask_hi;
    uint8_t pad[4];
};
static_assert(sizeof(DeblockMeta) == 16);

// Persistent frame-level rate controller state stored on device (DRAM/L1).
struct RateControlState {
    int64_t debt;         // cumulative actual_bits - T, clamped to [-8*T, 8*T]
    uint64_t remainder;   // divmod(remainder + target_bps * fps_den, fps_num)
    uint32_t next_qp;     // QP for upcoming frame (1..51, starts at 26 in RC mode)
    uint32_t target_bps;  // 0 = constant QP mode, >0 = target bit/s
    uint32_t last_bytes;  // committed Annex B bytes of last access unit
    uint32_t last_qp;     // QP used for last access unit
    uint32_t pad[8];      // pad to exact dma_alignment (64 B) for safe DMA read/write
};
static_assert(sizeof(RateControlState) == dma_alignment);

struct Completion {
    uint32_t status, bytes, level, next_qp;
};
enum Status : uint32_t { complete = 0, need_capacity = 1, unsupported_level = 2, wait_timeout = 3 };

}  // namespace h264enc
