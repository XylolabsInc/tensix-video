<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Changelog

## 0.2.1 (2026-12-29)

- Fixed: the AV1 encoder of v0.2.0 could write wrong pictures. When keeping a 32x32 block of an inter frame whole cost exactly as much as splitting it, part of the block was never written; decoders rejected the frame or showed wrong pixels. The VP9 encoder had the same condition. Both now write the whole block at equal cost, and a 640x352 clip of 24 frames that failed is part of the tests.
- The H.264, HEVC and VP9 tables in `kernels/h264_grid/parser/cabac_init.inc`, `kernels/hevc_grid/parser/cabac_tables.inc`, `kernels/vp9_streamed/vp9/tables.c`, `kernels/vp9enc/vp9enc_tables.h` and `kernels/vp9enc/vp9enc_v5_tables.h` are now written from the texts of the standards and licensed under Apache-2.0. The releases v0.1.0 and v0.2.0 contain them as tables derived from FFmpeg, under LGPL-2.1-or-later (`COPYING.LGPLv2.1` in those releases). The values have not changed.
- `pyproject.toml` names the license as `Apache-2.0 AND BSD-3-Clause`: the VP9 tables from libvpx keep their BSD notice, which is in `NOTICE`.
- The H.264 Main, HEVC, VP9 and AV1 encoders reuse the costs from their motion search instead of computing them again. On the 640x352 clip H.264, HEVC and VP9 write the same bytes as v0.2.0. AV1 does so for the first 15 of 24 frames; from there on the repair takes the whole block where the costs are equal.
- Two H.264 tests used the single-core classes, which don't take their arguments. They now use `H264MainEncoder` and `H264MultiCoreDecoder`.
- The stream tests print how many frames they compared.
- The agent quickstart moved from the README to `docs/agent-quickstart.md`.
