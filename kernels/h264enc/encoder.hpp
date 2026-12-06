// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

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

struct Picture {
    unsigned width, height, fps_num, fps_den, qp, tag;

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

    bool valid() const {
        return width && height && !(width & 1) && !(height & 1) &&
               width <= max_width && height <= max_height &&
               fps_num && fps_num <= 0x7fffffffu && fps_den && qp <= 51 && tag;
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

struct Edges {
    uint8_t bottom[32], right[32];
};

struct Record {
    Edges edge;
    int16_t ac[24][16];
    int16_t dc[3][16];
    uint8_t nz[24];
    uint8_t pixels[384];
    uint8_t luma_mode, chroma_mode, luma_ac, chroma_cbp;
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
