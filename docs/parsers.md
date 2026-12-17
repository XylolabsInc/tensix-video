<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Bitstream parser callback and API reference

Detailed callback record layouts, syntax codes, and parser APIs for the freestanding C99 VP9, H.264, HEVC, and AV1 parsers in `tensix-video`. For a summary and conformance table, see [parsers/README.md](../parsers/README.md).

## Callback encoding (`parsers/vp9/` and `parsers/h264/`)

Both standalone trace callbacks receive `(opaque, type, fields, count)`. `type` is one ASCII character and every field is a signed 32-bit integer in host representation. The pointer stays valid until the callback returns; returning a nonzero value stops parsing. A null callback parses and maintains state without emitting records. The hosted drivers print the record type followed by space-separated decimal integers, one record per line.

Picture numbers, coordinates, and indices start at zero and follow coded order. A block's records are contiguous: frames begin with `F`, coefficients `C` precede their base block `B`, and prediction records `P` follow. Omitted coefficient positions are zero.

## VP9 profile 0

Block origins use 8 x 8 luma units. A prediction block smaller than 8 x 8 emits one `B` at its containing 8 x 8 location and four `P` records in 4 x 4 raster order. A coded block covering a frame edge keeps its nominal size. A show-existing frame emits one `F` record.

| Type | Fields in order |
| --- | --- |
| `F` | frame, coded width, coded height, render width, render height, show flag, key flag, intra flag, show-existing slot, base Q index, Y DC delta, UV DC delta, UV AC delta, tile columns, tile rows, LAST slot, GOLDEN slot, ALTREF slot |
| `B` | frame, block row, block column, block size code, segment ID, skip flag after residual parsing, luma transform log2 size, inter flag, luma mode, chroma mode, interpolation filter, reference 0, reference 1, segment Q index, MV 0 row, MV 0 column, MV 1 row, MV 1 column |
| `P` | frame, block row, block column, subblock index, luma mode, MV 0 row, MV 0 column, MV 1 row, MV 1 column |
| `C` | frame, block row, block column, plane, transform row in plane pixels, transform column in plane pixels, transform log2 size, raster coefficient index, quantized level |

- Block size codes `0..12`: `4x4`, `4x8`, `8x4`, `8x8`, `8x16`, `16x8`, `16x16`, `16x32`, `32x16`, `32x32`, `32x64`, `64x32`, `64x64`.
- Modes `0..9`: `DC`, `V`, `H`, `D45`, `D135`, `D117`, `D153`, `D207`, `D63`, `TM`. Modes `10..13`: `NEAREST`, `NEAR`, `ZERO`, `NEW`.
- Filter codes `0..3`: regular, smooth, sharp, bilinear.
- References `-1, 0, 1, 2, 3`: absent, intra, `LAST`, `GOLDEN`, `ALTREF`. Map inter references to decoder slots through `F`.
- Motion vector units are eighth luma pixels. Use `P` for subblock prediction because a sub-8x8 `B` holds the mode and MVs of its bottom-right subblock. Inactive motion, intra filter, and inter chroma mode entries are `0`.
- `show-existing slot` is `-1` for coded pictures. A show-existing `F` record sets base Q and inter reference slots to `-1`, with delta and tile fields set to `0`.

Specification: [VP9 Bitstream and Decoding Process Specification v0.7](https://www.webmproject.org/vp9/#draft-vp9-bitstream-and-decoding-process-specification).

## H.264

Block origins are macroblock row and column numbers. Each macroblock emits 16 `P` records at its 4 x 4 luma positions in raster order. Nonnegative reference indices address the slice's reference list; motion vectors are in quarter luma pixels.

| Type | Fields in order |
| --- | --- |
| `F` | picture, coded width, coded height, cropped width, cropped height, profile IDC, frame number, picture order count, IDR flag, reference flag |
| `B` | picture, MB row, MB column, slice type, MB type, skip flag, luma transform log2 size, luma QP, coded block pattern, chroma intra mode |
| `P` | picture, MB row, MB column, raster 4x4 index, luma intra mode, list 0 reference index, list 0 MV horizontal, list 0 MV vertical, list 1 reference index, list 1 MV horizontal, list 1 MV vertical |
| `C` | picture, MB row, MB column, plane, transform row within MB plane, transform column within MB plane, transform kind, raster coefficient index, quantized level |

- Slice types `0, 1, 2`: `P`, `B`, `I`. Macroblock type `-1` marks skip. Inactive modes and references are `-1`; inactive MVs are `0`.
- `I_PCM` records set transform size and QP to `0`, coded block pattern to `47`, and emit no residual `C` records.
- Planes `0, 1, 2`: `Y`, `Cb`, `Cr`. Transform coordinates are in plane pixels relative to the macroblock.
- Transform kinds: `2` = 4x4, `3` = 8x8, `0` at `(0, 0)` = separate luma intra-16x16 DC (4x4 raster) or chroma 2x2 DC (2x2 raster). 4x4 AC-only blocks keep index `0` for DC.

Specification: [ITU-T H.264 (06/2026)](https://www.itu.int/rec/T-REC-H.264-202606-I/en).

## HEVC Main 8-bit (`kernels/hevc_grid/parser/`)

`kernels/hevc_grid/parser/hevc.h` provides a freestanding C99 HEVC Main 8-bit 4:2:0 parser with caller-owned storage (`HevcParams`, `HevcSlice`, `HevcPoc`, `HevcDpb`, `HevcEntries`, `HevcJob`, `HevcSync`):

- `hevc_annex_b` and `hevc_rbsp_paged`: scan Annex B NAL units and strip emulation-prevention bytes through a caller-supplied paged `HevcSource`.
- `hevc_parameter_set`: parses VPS, SPS, and PPS into `HevcParams`.
- `hevc_slice_header`, `hevc_poc`, `hevc_lists`: parse slice segment headers, derive POC, and build L0/L1 reference lists against `HevcDpb`.
- `hevc_entries_init`, `hevc_entry_next`, `hevc_wpp_source`: enumerate tile and wavefront substream entry points.
- `hevc_job_start`, `hevc_job_ctu`, `hevc_job_save`: decode CABAC CTU syntax (CU/PU/TU trees, MVs, quantized residual levels) via `HevcSink` callbacks.

Specification: [ITU-T H.265 / ISO/IEC 23008-2](https://www.itu.int/rec/T-REC-H.265).

## AV1 Main 8-bit (`kernels/av1_grid/src/`)

`kernels/av1_grid/src/av1.h` provides a freestanding C99 AV1 Main 8-bit 4:2:0 OBU and tile syntax parser with caller-owned `Av1Parser` state:

- `av1_parser_init`: resets sequence, frame, and 8-slot reference tracking state.
- `av1_parse` / `av1_parse_annex_b`: consume low-overhead OBU temporal units or LEB128-framed Annex B units.
- Sequence and frame headers populate `Av1Sequence` and `Av1Frame`; each tile payload dispatches to `Av1TileFn`, and frame completion calls `finish_frame` before committing reference-slot updates.
- `av1_entropy_init`, `av1_literal`, `av1_entropy_finish`: expose the multi-symbol arithmetic decoder used by `tile.c`, `modes.c`, and `coefficients.c`.

Specification: [AV1 Bitstream & Decoding Process Specification v1.0.0 with Errata 1](https://aomediacodec.github.io/av1-spec/).
