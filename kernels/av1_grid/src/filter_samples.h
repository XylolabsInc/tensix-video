// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_FILTER_SAMPLES_H
#define AV1_FILTER_SAMPLES_H

#include "bits.h"
#include "loop_filter.h"

static inline unsigned filter_abs(int value) {
    return (unsigned)(value < 0 ? -value : value);
}

static inline int filter_round(int value, unsigned shift) {
    return (value + (1 << (shift - 1))) >> shift;
}

static inline unsigned filter_plane_offset(Av1PictureLayout layout, unsigned plane) {
    unsigned luma = layout.stride * layout.rows;
    return plane ? luma + (plane - 1) * (luma / 4) : 0;
}

static inline void filter_copy(uint8_t *destination, const uint8_t *source, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) destination[i] = source[i];
}

static inline unsigned filter_picture_bytes(Av1PictureLayout layout, unsigned monochrome) {
    unsigned luma = layout.stride * layout.rows;
    return luma + (monochrome ? 0 : luma / 2);
}

#endif
