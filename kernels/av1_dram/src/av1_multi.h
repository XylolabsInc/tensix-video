// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_MULTI_H
#define AV1_MULTI_H
#include "intra_records.h"

struct TileSpan { unsigned offset, bytes; };
struct Superblock { unsigned first, end, tile; };
struct PictureSlot { unsigned width, height, stride, rows, physical; };

struct FrameState {
    Av1Parser live, picture;
    Av1FrameResult result;
    PictureSlot slots[8];
    unsigned tiles, superblocks, bytes, selected, coded_spatial;
    unsigned stride, rows, skipped;
};
static_assert(sizeof(FrameState) <= 8 * store::page);
inline FrameState& frame_state() { return *reinterpret_cast<FrameState*>(get_write_ptr(1)); }
#endif

