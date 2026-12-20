// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include <cstddef>
#include <cstdint>

namespace hevcenc {

constexpr unsigned dma_alignment = 64;
constexpr unsigned page_size = 1024;
constexpr unsigned tile_bytes = 4096;
constexpr unsigned slot_size = 2048;
constexpr unsigned max_width = 1920;
constexpr unsigned max_cols = max_width / 16;
constexpr unsigned max_rows = 68;
constexpr unsigned ready_abort = 0xffffffffu;

constexpr unsigned reader_stack = 16384;
constexpr unsigned writer_stack = 16384;

constexpr uint8_t mode_planar = 0;
constexpr uint8_t mode_dc = 1;
constexpr uint8_t mode_horiz = 10;
constexpr uint8_t mode_vert = 26;
constexpr uint8_t mode_dm = 36;

enum CuKind : uint8_t {
    cu_intra = 0,
    cu_pskip = 1,
    cu_pmerge = 2,
    cu_pamvp = 3,
};

struct Picture {
    unsigned width, height, qp, tag;
    unsigned is_p, poc;
    unsigned fps_num, fps_den, init_qp;

    constexpr unsigned cols() const { return (width + 15) / 16; }
    constexpr unsigned rows() const { return (height + 15) / 16; }
    constexpr unsigned pic_width() const { return cols() * 16; }
    constexpr unsigned pic_height() const { return rows() * 16; }
    constexpr unsigned span(unsigned plane) const { return plane ? 8u : 16u; }
    constexpr unsigned visible_width(unsigned plane) const { return plane ? width / 2 : width; }
    constexpr unsigned visible_height(unsigned plane) const { return plane ? height / 2 : height; }
    constexpr unsigned stride(unsigned plane) const {
        const unsigned w = visible_width(plane);
        return (w + dma_alignment - 1) / dma_alignment * dma_alignment;
    }
    constexpr unsigned offset(unsigned plane) const {
        if (plane == 0) return 0;
        const unsigned y_bytes = stride(0) * visible_height(0);
        if (plane == 1) return y_bytes;
        return y_bytes + stride(1) * visible_height(1);
    }
    constexpr unsigned ctu_width(unsigned plane) const { return cols() * span(plane); }
    constexpr unsigned ctu_height(unsigned plane) const { return rows() * span(plane); }
    constexpr unsigned ctu_stride(unsigned plane) const {
        const unsigned w = ctu_width(plane);
        return (w + dma_alignment - 1) / dma_alignment * dma_alignment;
    }
    constexpr unsigned ctu_offset(unsigned plane) const {
        if (plane == 0) return 0;
        const unsigned y_bytes = ctu_stride(0) * ctu_height(0);
        if (plane == 1) return y_bytes;
        return y_bytes + ctu_stride(1) * ctu_height(1);
    }
    constexpr unsigned dmeta_row_stride() const {
        const unsigned raw = cols() * 16u;
        return (raw + dma_alignment - 1u) / dma_alignment * dma_alignment;
    }
};

constexpr unsigned max_slices = 15;
inline unsigned slice_count_for_rows(unsigned rows) {
    return rows >= 25u ? 5u : 1u;
}
inline unsigned slice_row_start(unsigned rows, unsigned sid, unsigned scnt) {
    return (rows * sid) / scnt;
}
inline unsigned slice_row_end(unsigned rows, unsigned sid, unsigned scnt) {
    return (rows * (sid + 1u)) / scnt;
}

struct alignas(dma_alignment) SliceDone {
    uint32_t tag;
    uint32_t status;
    uint32_t bytes;
    uint32_t pad[13];
};
static_assert(sizeof(SliceDone) == dma_alignment);

constexpr unsigned pixel_offset(unsigned plane) {
    return plane == 0 ? 0u : (plane == 1 ? 256u : 320u);
}

inline int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
inline uint8_t clip_u8(int v) {
    return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
}
inline int16_t clip_s16(int v) {
    return int16_t(v < -32768 ? -32768 : (v > 32767 ? 32767 : v));
}
inline int minimum(int a, int b) { return a < b ? a : b; }
inline int maximum(int a, int b) { return a > b ? a : b; }
inline int iabs(int v) { const int m = v >> 31; return (v ^ m) - m; }

struct alignas(dma_alignment) Edges {
    uint8_t y[16];
    uint8_t u[8];
    uint8_t v[8];
    uint8_t pad[32];
};
static_assert(sizeof(Edges) == dma_alignment);

struct alignas(dma_alignment) MotionInfo {
    int16_t mv_x[4];      // quarter-luma MVs for 8x8 quadrants (0=TL, 1=TR, 2=BL, 3=BR)
    int16_t mv_y[4];
    uint8_t is_inter;
    uint8_t is_skip;
    uint8_t pad[46];
};
static_assert(sizeof(MotionInfo) == dma_alignment);

struct alignas(dma_alignment) CtuRecord {
    Edges edge;              // offset 0 (64 B)
    MotionInfo motion;       // offset 64 (64 B)
    int16_t y_coeff[256];    // four 8x8 quads (512 B)
    int16_t u_coeff[64];     // four 4x4 Cb (128 B)
    int16_t v_coeff[64];     // four 4x4 Cr (128 B)
    uint8_t pixels[384];     // unfiltered reconstruction (384 B)
    int16_t mvd_x, mvd_y;    // PU0 quarter-luma MVD
    int16_t mvd2_x, mvd2_y;  // PU1 quarter-luma MVD (PART_2NxN / PART_Nx2N)
    uint8_t cu_kind;         // CuKind
    uint8_t part_mode;       // 0=2Nx2N, 1=2NxN, 2=Nx2N
    uint8_t merge_flag2;     // bit0=PU0 merge, bit1=PU1 merge (for 2NxN/Nx2N)
    uint8_t merge_idx;       // PU0 merge_idx (0..4)
    uint8_t merge_idx2;      // PU1 merge_idx (0..4)
    uint8_t mvp_flag;        // PU0 mvp_flag (0..1)
    uint8_t mvp_flag2;       // PU1 mvp_flag (0..1)
    uint8_t root_cbf;        // 0 or 1
    uint8_t split_cu;        // 0 or 1 (intra)
    uint8_t luma_mode[4];
    uint8_t chroma_mode[4];
    uint8_t split_tu[4];
    uint8_t cbf_y[16];
    uint8_t cbf_u[4];
    uint8_t cbf_v[4];
    uint8_t pad[1];
};

struct alignas(dma_alignment) Slot {
    uint32_t ready;
    uint32_t reserved[dma_alignment / sizeof(uint32_t) - 1];
    CtuRecord record;
};
static_assert(sizeof(Slot) <= slot_size);
static_assert(offsetof(Slot, record) == dma_alignment);
static_assert(offsetof(CtuRecord, edge) == 0);
static_assert(offsetof(CtuRecord, motion) == dma_alignment);

struct DeblockMeta {
    int16_t mv_x[2];
    int16_t mv_y[2];
    uint8_t is_intra;
    uint8_t part_mode;    // 0=2Nx2N, 1=2NxN, 2=Nx2N
    uint8_t cbf_y_quad;
    uint8_t pad[5];
};
static_assert(sizeof(DeblockMeta) == 16);

inline DeblockMeta make_deblock_meta(const CtuRecord &r) {
    DeblockMeta m{};
    const uint8_t pm = (r.cu_kind == cu_intra || r.cu_kind == cu_pskip) ? 0u : r.part_mode;
    const unsigned q1 = (pm == 1u) ? 2u : ((pm == 2u) ? 1u : 0u);
    m.mv_x[0] = r.motion.mv_x[0]; m.mv_x[1] = r.motion.mv_x[q1];
    m.mv_y[0] = r.motion.mv_y[0]; m.mv_y[1] = r.motion.mv_y[q1];
    m.is_intra = (r.cu_kind == cu_intra) ? 1u : 0u;
    m.part_mode = pm;
    uint8_t mask = 0;
    for (unsigned q = 0; q < 4; ++q) {
        if (r.cbf_y[q * 4] | r.cbf_y[q * 4 + 1] | r.cbf_y[q * 4 + 2] | r.cbf_y[q * 4 + 3])
            mask |= uint8_t(1u << q);
    }
    m.cbf_y_quad = mask;
    return m;
}

// Persistent device-side 64-bit integer rate controller state (exact 64 B for safe DMA).
struct alignas(dma_alignment) RateControlState {
    int64_t debt;         // cumulative actual_bits - T, clamped to [-8*T, 8*T]
    uint64_t remainder;   // divmod(remainder + target_bps * fps_den, fps_num)
    uint32_t next_qp;     // QP for upcoming frame (1..51, starts at 26 in RC mode)
    uint32_t target_bps;  // 0 = constant QP mode, >0 = target bit/s
    uint32_t last_bytes;  // committed Annex B bytes of last access unit
    uint32_t last_qp;     // QP used for last access unit
    uint32_t pad[8];
};
static_assert(sizeof(RateControlState) == dma_alignment);

struct Completion {
    uint32_t status, bytes, level, next_qp, used_qp, debt_lo, debt_hi;
};
enum Status : uint32_t {
    complete = 0,
    need_capacity = 1,
    unsupported_level = 2,
    wait_timeout = 3
};

}  // namespace hevcenc
