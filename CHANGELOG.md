<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Changelog

## Unreleased

- Fixed: the AV1 encoder of v0.2.0 could write wrong pictures. When keeping a 32x32 block of an inter frame whole cost exactly as much as splitting it, part of the block was never written; decoders rejected the frame or showed wrong pixels. The VP9 encoder had the same condition. Both now write the whole block at equal cost, and a 640x352 clip of 24 frames that failed is part of the tests.
- The H.264, HEVC and VP9 tables in `kernels/h264_grid/parser/cabac_init.inc`, `kernels/hevc_grid/parser/cabac_tables.inc`, `kernels/vp9_streamed/vp9/tables.c`, `kernels/vp9enc/vp9enc_tables.h` and `kernels/vp9enc/vp9enc_v5_tables.h` are now written from the texts of the standards and licensed under Apache-2.0. The releases v0.1.0 and v0.2.0 contain them as tables derived from FFmpeg, under LGPL-2.1-or-later (`COPYING.LGPLv2.1` in those releases). The values have not changed.
