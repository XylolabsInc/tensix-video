// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

namespace h264enc {

// Directory order matches program.py::program_image().
enum Operation : unsigned {
    op_sad8 = 0,
    op_sad4 = 1,
    op_forward = 2,
    op_quant_ac_base = 3,   // 3..11: shift 15..23, positions 1..15
    op_scale_ac = 12,       // positions 1..15
    op_inverse = 13,
    op_sse12 = 14,          // 384 samples Y+U+V squared error
    op_quant_all_base = 15, // 15..23: shift 15..23, positions 0..15
    op_scale_all = 24,      // positions 0..15
    op_deblock = 25,        // 25..28: edge 0..3 normal, 29: edge 0 strong
};

inline constexpr unsigned control_cb = 4;
inline constexpr unsigned code_cb = 6;
inline constexpr unsigned result_cb = 16;
inline constexpr uint32_t cmd_finish = 0xffffffffu;

// Four 16x16 faces carry the 32-lane SFPU vectors.
constexpr unsigned lane_offset(unsigned v, unsigned lane) {
    return 256 * (v / 8) + 64 * ((v % 8) / 2) + (v % 2) +
           16 * (lane / 8) + 2 * (lane % 8);
}

}  // namespace h264enc
