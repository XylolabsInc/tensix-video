// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "encoder.hpp"
#include "pixels.hpp"

namespace h264enc {

constexpr unsigned ref_pad = dma_alignment;
constexpr unsigned strip_y_max_stride = max_width + 2 * ref_pad;
constexpr unsigned strip_uv_max_stride = max_width / 2 + 2 * ref_pad;

struct alignas(dma_alignment) WorkerScratch {
    Pixels pixels;
    alignas(dma_alignment) uint8_t src_y[16 * max_width];
    alignas(dma_alignment) uint8_t src_u[8 * (max_width / 2)];
    alignas(dma_alignment) uint8_t src_v[8 * (max_width / 2)];
    alignas(dma_alignment) uint8_t ref_y[ref_luma_span * strip_y_max_stride];
    alignas(dma_alignment) uint8_t ref_u[ref_chroma_span * strip_uv_max_stride];
    alignas(dma_alignment) uint8_t ref_v[ref_chroma_span * strip_uv_max_stride];
    alignas(dma_alignment) uint8_t above_buf[2 * dma_alignment];
    alignas(dma_alignment) uint8_t dep_buf[3 * dma_alignment];
    alignas(dma_alignment) RateControlState rc;
    // Dual-core NCRISC/BRISC lookahead ME handoff (disjoint cache-line ownership).
    alignas(dma_alignment) volatile uint32_t me_row_seq;
    uint32_t me_ry_stride;
    uint32_t me_src_stride;
    int32_t me_qp;
    alignas(dma_alignment) volatile uint32_t me_row_ack;
    alignas(dma_alignment) MeHint me_hint[max_cols];
    alignas(dma_alignment) HalfPelCache brisc_hcache;
};
static_assert(sizeof(WorkerScratch) <= 229376);

}  // namespace h264enc
