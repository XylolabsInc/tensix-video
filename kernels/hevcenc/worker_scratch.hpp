// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_encoder.hpp"
#include "hevc_pixels.hpp"

namespace hevcenc {

constexpr unsigned ref_pad = dma_alignment;
constexpr unsigned strip_y_max_stride = max_width + 2 * ref_pad;      // 2048 B @ 1080p
constexpr unsigned strip_uv_max_stride = max_width / 2 + 2 * ref_pad; // 1088 B @ 1080p

struct alignas(dma_alignment) WorkerScratch {
    CtuPixels pixels;
    CtuNeighbors nb;
    alignas(dma_alignment) uint8_t src_y[16 * max_width];
    alignas(dma_alignment) uint8_t src_u[8 * (max_width / 2)];
    alignas(dma_alignment) uint8_t src_v[8 * (max_width / 2)];
    alignas(dma_alignment) uint8_t ref_y[56 * strip_y_max_stride];
    alignas(dma_alignment) uint8_t ref_u[28 * strip_uv_max_stride];
    alignas(dma_alignment) uint8_t ref_v[28 * strip_uv_max_stride];
    alignas(dma_alignment) Edges above_buf;
    alignas(dma_alignment) Edges above_right_buf;
    alignas(dma_alignment) MotionInfo above_mv_buf;
    alignas(dma_alignment) MotionInfo above_right_mv_buf;
    alignas(dma_alignment) uint32_t ready[dma_alignment / sizeof(uint32_t)];
    alignas(dma_alignment) RateControlState rc;
    // Dual-core NCRISC/BRISC lookahead ME handoff (disjoint cache-line ownership).
    alignas(dma_alignment) volatile uint32_t me_row_seq;
    uint32_t me_ry_stride;
    uint32_t me_src_stride;
    int32_t me_qp;
    alignas(dma_alignment) volatile uint32_t me_row_ack;
    alignas(dma_alignment) MeHint me_hint[max_cols];
};
static_assert(sizeof(WorkerScratch) <= 245760);

}  // namespace hevcenc
