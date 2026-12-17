<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Bitstream trace parsers

Freestanding C99 bitstream parsers with caller-owned storage and integer-only arithmetic. Each consumes coded units and emits syntax values through a synchronous callback; pixel reconstruction, weighting, scaling matrices, and display order remain the caller's job.

VP9 and H.264 standalone trace parsers live under `parsers/vp9/` and `parsers/h264/`. HEVC and AV1 parsers live alongside their multi-core Tensix kernels under `kernels/hevc_grid/parser/` and `kernels/av1_grid/src/`.

## Entry points

| Parser | Location | Initialize | Parse | Input unit |
| --- | --- | --- | --- | --- |
| VP9 | `parsers/vp9/` | `vp9_init` | `vp9_parse` | One coded frame or superframe |
| H.264 | `parsers/h264/` | `h264_init` | `h264_parse` | Whole Annex B NAL units with start codes |
| HEVC | `kernels/hevc_grid/parser/` | `hevc_parameter_set`, `hevc_slice_header`, `hevc_job_start` | `hevc_annex_b`, `hevc_entries_init`, `hevc_job_ctu` | Annex B NAL units and slice substreams |
| AV1 | `kernels/av1_grid/src/` | `av1_parser_init` | `av1_parse`, `av1_parse_annex_b` | Low-overhead OBU temporal units or Annex B |

## State and limits

- Allocate `Vp9State` or `H264State` with its natural C alignment, one state per elementary stream. Call `h264_finish` at end of input to confirm the final picture received all slices. Zero return means success; reinitialize state before a new sequence or after an error.
- VP9 defaults to `8192 x 4608` coded pixels (override `VP9_MAX_WIDTH`, `VP9_MAX_HEIGHT`).
- H.264 defaults to `36,864` macroblocks with up to 16 reference pictures (override `H264_MAX_MBS`). Covers Baseline, Main, and High 8-bit 4:2:0 frame-only sequences with primary I/P/B slices in raster order (excludes field coding, MBAFF, FMO, ASO, data partitioning, and SP/SI slices). Build library and callers with matching macro overrides.

Callback record layouts (`F`, `B`, `P`, `C`), field codes, HEVC/AV1 API details, and specification links live in [docs/parsers.md](../docs/parsers.md).

## Conformance

Compared value-for-value across whole streams in coded order (every block record and quantized coefficient):

| Parser | Reference | Streams | Result |
| --- | --- | ---: | --- |
| VP9 profile 0 | libvpx 1.17.0 | 32 libvpx test vectors | all equal |
| H.264 Baseline, Main, High (progressive) | FFmpeg 9.1 | 67 JVT conformance streams | all equal |
