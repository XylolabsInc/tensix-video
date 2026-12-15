// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include <stddef.h>
#include <stdint.h>

namespace h264enc {

constexpr unsigned page_size = 1024;
constexpr unsigned slot_size = 2048;
constexpr unsigned dma_alignment = 64;
constexpr unsigned max_width = 1280;
constexpr unsigned max_height = 720;
constexpr unsigned max_cols = max_width / 16;

constexpr unsigned align_up(unsigned n, unsigned alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

inline constexpr uint8_t zigzag[16]{0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};

inline unsigned ue_bits(unsigned value) {
    const unsigned code = value + 1;
    const unsigned width = 32 - unsigned(__builtin_clz(code));
    return 2 * width - 1;
}

inline unsigned se_bits(int value) {
    return ue_bits(value > 0 ? unsigned(2 * value - 1) : unsigned(-2 * value));
}

struct Picture {
    unsigned width, height, fps_num, fps_den, qp, gop, tag;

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

    unsigned coded_width(unsigned plane) const { return span(plane) * cols(); }
    unsigned coded_height(unsigned plane) const { return span(plane) * rows(); }
    unsigned coded_stride(unsigned plane) const { return align_up(coded_width(plane), dma_alignment); }
    unsigned coded_plane_bytes(unsigned plane) const { return coded_stride(plane) * coded_height(plane); }
    unsigned coded_offset(unsigned plane) const {
        return plane ? coded_plane_bytes(0) + (plane == 2 ? coded_plane_bytes(1) : 0) : 0;
    }
    unsigned coded_bytes() const { return coded_plane_bytes(0) + 2 * coded_plane_bytes(1); }

    unsigned gop_position() const { return (tag - 1) % gop; }
    bool is_idr() const { return gop_position() == 0; }
    unsigned idr_id() const { return ((tag - 1) / gop) & 1u; }
    unsigned frame_num() const { return gop_position() & 15u; }

    bool valid() const {
        return width && height && !(width & 1) && !(height & 1) &&
               width <= max_width && height <= max_height &&
               fps_num && fps_num <= 0x7fffffffu && fps_den && qp <= 51 && gop && tag;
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

enum MbKind : uint8_t { mb_intra, mb_inter, mb_skip };

struct Edges {
    uint8_t bottom[32], right[32];
};

struct Motion {
    int16_t mv_x, mv_y;
    int8_t ref;
    uint8_t kind;
};
static_assert(sizeof(Motion) == 6);

struct alignas(dma_alignment) Neighbor {
    Edges edge;
    Motion motion;
    uint8_t nz[24];
    uint8_t reserved[2 * dma_alignment - sizeof(Edges) - sizeof(Motion) - 24];
};
static_assert(sizeof(Neighbor) == 2 * dma_alignment);

struct Record {
    Neighbor info;
    int16_t ac[24][16];
    int16_t dc[3][16];
    uint8_t pixels[384];
    int16_t mvd_x, mvd_y;
    uint8_t luma_mode, chroma_mode, luma_cbp, chroma_cbp;
};

// The publication word occupies its own aligned NoC transfer.
struct alignas(dma_alignment) Slot {
    uint32_t ready;
    uint32_t reserved[dma_alignment / sizeof(uint32_t) - 1];
    Record record;
};
static_assert(sizeof(Slot) <= slot_size);
static_assert(offsetof(Slot, record) == dma_alignment);

struct Completion {
    uint32_t status, bytes, level;
};
enum Status : uint32_t { complete, need_capacity, unsupported_level };

}  // namespace h264enc
