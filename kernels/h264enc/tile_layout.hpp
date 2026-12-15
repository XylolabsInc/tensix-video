// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

namespace h264enc {

enum Operation : unsigned {
    tile_sad, tile_forward, tile_quantize, tile_scale, tile_inverse, tile_deblock, tile_end
};
inline constexpr unsigned control_cb = 4;
inline constexpr unsigned result_cb = 16;

constexpr unsigned inputs(Operation op) { return op == tile_quantize ? 4 : 2; }

// Adjacent SFPU vectors occupy the even and odd words of a destination row.
constexpr unsigned lane_offset(unsigned position, unsigned lane) {
    return 64 * (position / 2) + 2 * lane + (position & 1);
}

}  // namespace h264enc
