// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

namespace h264enc {

// Directory order matches program.py::program_image().
enum Operation : unsigned {
    op_forward = 0,
    op_inverse = 1,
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
