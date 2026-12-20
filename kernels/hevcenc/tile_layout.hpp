// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include <cstdint>

namespace hevcenc {

// Directory order matches program.py::program_image().
enum Operation : unsigned {
    op_fwd_dct8_h = 0,
    op_fwd_dct8_v = 1,
    op_inv_dct8_v = 2,
    op_inv_dct8_h = 3,
    op_fwd_dct4 = 4,
    op_inv_dct4 = 5,
    op_qdq_4x4 = 6,
    op_fused_dct4_qdq = 7,
    op_fwd_dct8_2d = 8,
    op_inv_dct8_2d = 9,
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

}  // namespace hevcenc
