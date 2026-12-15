<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->
# Bitstream trace parsers

Each parser consumes complete coded units and emits syntax values through a synchronous callback. All four parsers use freestanding C99, caller-owned storage, and integer arithmetic. Reconstructing pixels, applying prediction weights and scaling matrices, and presenting pictures are responsibilities of the caller.

The standalone trace parsers for VP9 and H.264 live under `parsers/vp9/` and `parsers/h264/`. The freestanding C99 HEVC and AV1 parsers live alongside their multi-core Tensix decoder kernels under `kernels/hevc_grid/parser/` and `kernels/av1_grid/src/`.

## Entry points

| Parser | Location | Initialize | Parse | Input unit |
| --- | --- | --- | --- | --- |
| VP9 | `parsers/vp9/` | `vp9_init` | `vp9_parse` | One coded frame or superframe |
| H.264 | `parsers/h264/` | `h264_init` | `h264_parse` | One or more whole Annex B NAL units, including start codes |
| HEVC | `kernels/hevc_grid/parser/` | `hevc_parameter_set`, `hevc_slice_header`, `hevc_job_start` | `hevc_annex_b`, `hevc_entries_init`, `hevc_job_ctu` | Annex B NAL units and slice substreams |
| AV1 | `kernels/av1_grid/src/` | `av1_parser_init` | `av1_parse`, `av1_parse_annex_b` | Low-overhead OBU temporal units or Annex B units |

Allocate a `Vp9State` or `H264State` with the alignment required by its C type. Use one state per elementary stream. Call `h264_finish` at end of input to check that the final picture has all its slices. Zero return indicates success. The codec headers define codes for invalid input, unsupported syntax, configured limits, missing references, and callback termination. Initialize a fresh state before starting another sequence or recovering from a frame or slice error. Records delivered before a return error can describe an incomplete frame.

The default VP9 limits are 8192 × 4608 coded pixels. Override `VP9_MAX_WIDTH` and `VP9_MAX_HEIGHT` at build time for a different allocation. H.264 defaults to 36,864 macroblocks per picture with up to 16 reference pictures and one current picture. Override `H264_MAX_MBS` to change its capacity. Build the library and callers with the same definitions. The H.264 scope is Baseline, Main, and High 8-bit 4:2:0, with frame-only sequences and primary I, P, and B slices in raster order. The parser excludes field coding, MBAFF, FMO, ASO, slice data partitioning, and SP/SI slices. Redundant slices have their headers consumed and their macroblock data omitted.

## Callback encoding

Both standalone trace callbacks (`parsers/vp9/` and `parsers/h264/`) receive `(opaque, type, fields, count)`. The type is one ASCII character and every field is a signed 32-bit integer in host representation. The pointer is valid until the callback returns. Returning a nonzero value stops parsing. A null callback parses and maintains state without emitting records. The hosted drivers print the record type followed by its fields as space-separated decimal integers, one record per line.

Picture numbers start at zero and follow coded order. Coordinates and indices start at zero. A block's records are contiguous. Frames begin with `F`. Coefficients `C` are emitted before the corresponding base block `B`, followed by prediction records `P`. A position with no emitted coefficient has value zero.

### VP9 profile 0

Block origins are in 8 × 8 luma units. A prediction block smaller than 8 × 8 uses a `B` at its containing 8 × 8 location and four `P` records in 4 × 4 raster order. A coded block covering a frame edge retains its nominal size. A show-existing frame emits one `F` record.

| Type | Fields in order |
| --- | --- |
| `F` | frame, coded width, coded height, render width, render height, show flag, key flag, intra flag, show-existing slot, base Q index, Y DC delta, UV DC delta, UV AC delta, tile columns, tile rows, LAST slot, GOLDEN slot, ALTREF slot |
| `B` | frame, block row, block column, block size code, segment ID, skip flag after residual parsing, luma transform log2 size, inter flag, luma mode, chroma mode, interpolation filter, reference 0, reference 1, segment Q index, MV 0 row, MV 0 column, MV 1 row, MV 1 column |
| `P` | frame, block row, block column, subblock index, luma mode, MV 0 row, MV 0 column, MV 1 row, MV 1 column |
| `C` | frame, block row, block column, plane, transform row in plane pixels, transform column in plane pixels, transform log2 size, raster coefficient index, quantized level |

Block size codes 0 through 12 denote 4×4, 4×8, 8×4, 8×8, 8×16, 16×8, 16×16, 16×32, 32×16, 32×32, 32×64, 64×32, and 64×64. Modes 0 through 9 are DC, V, H, D45, D135, D117, D153, D207, D63, and TM. Modes 10 through 13 are NEAREST, NEAR, ZERO, and NEW. Filter codes 0 through 3 are regular, smooth, sharp, and bilinear. References −1, 0, 1, 2, and 3 denote absent, intra, LAST, GOLDEN, and ALTREF. Map inter references to decoder slots through the frame record. The motion vector units are eighth luma pixels. Use `P` for subblock prediction, since a sub-8×8 `B` carries the mode and motion vectors of its bottom-right subblock. Inactive motion entries, intra filter entries, and inter chroma mode entries are zero. The show-existing slot is −1 for coded pictures. A show-existing record has base Q and inter reference slots set to −1, with delta and tile fields set to zero.

Normative source. [VP9 Bitstream and Decoding Process Specification v0.7](https://www.webmproject.org/vp9/#draft-vp9-bitstream-and-decoding-process-specification)

### H.264

Block origins are macroblock row and column numbers. The primary slice's type and macroblock type identify the prediction syntax. Each macroblock emits sixteen `P` records at its 4 × 4 luma positions in raster order. A nonnegative reference index addresses the indicated list in that slice. Motion vectors are in quarter luma pixels.

| Type | Fields in order |
| --- | --- |
| `F` | picture, coded width, coded height, cropped width, cropped height, profile IDC, frame number, picture order count, IDR flag, reference flag |
| `B` | picture, MB row, MB column, slice type, MB type, skip flag, luma transform log2 size, luma QP, coded block pattern, chroma intra mode |
| `P` | picture, MB row, MB column, raster 4×4 index, luma intra mode, list 0 reference index, list 0 MV horizontal, list 0 MV vertical, list 1 reference index, list 1 MV horizontal, list 1 MV vertical |
| `C` | picture, MB row, MB column, plane, transform row within MB plane, transform column within MB plane, transform kind, raster coefficient index, quantized level |

Slice types 0, 1, and 2 mean P, B, and I. The macroblock type is the syntax value, with −1 indicating skip. An inactive mode or reference is −1 and its inactive motion vector is zero. I_PCM records have transform size and QP zero, coded block pattern 47, and no residual coefficient records. Coefficient planes 0, 1, and 2 mean Y, Cb, and Cr. Transform coordinates are in plane pixels relative to the macroblock. Transform kind 2 means 4×4 and 3 means 8×8. Kind 0 at origin (0, 0) identifies a separate luma intra-16×16 DC transform or chroma 2×2 DC transform. Their coefficient indices are raster positions in a 4×4 or 2×2 array, respectively. Four-by-four AC-only blocks retain coefficient position zero for DC.

Normative source. [ITU-T H.264 (06/2026)](https://www.itu.int/rec/T-REC-H.264-202606-I/en)

### HEVC Main 8-bit (`kernels/hevc_grid/parser/`)

`kernels/hevc_grid/parser/hevc.h` provides a freestanding C99 HEVC Main 8-bit 4:2:0 parser with caller-owned storage (`HevcParams`, `HevcSlice`, `HevcPoc`, `HevcDpb`, `HevcEntries`, `HevcJob`, and `HevcSync`).

- `hevc_annex_b` and `hevc_rbsp_paged` scan Annex B NAL units and remove emulation-prevention bytes through a caller-supplied paged `HevcSource`.
- `hevc_parameter_set` parses VPS, SPS, and PPS structures into `HevcParams`.
- `hevc_slice_header`, `hevc_poc`, and `hevc_lists` parse slice segment headers, derive picture order count, and construct L0/L1 reference lists against `HevcDpb`.
- `hevc_entries_init`, `hevc_entry_next`, and `hevc_wpp_source` enumerate tile and wavefront substream entry points.
- `hevc_job_start`, `hevc_job_ctu`, and `hevc_job_save` decode CABAC CTU syntax (CU/PU/TU trees, motion vectors, and quantized residual levels) and deliver syntax records through `HevcSink` callbacks.

Normative source. [ITU-T H.265 / ISO/IEC 23008-2](https://www.itu.int/rec/T-REC-H.265)

### AV1 Main 8-bit (`kernels/av1_grid/src/`)

`kernels/av1_grid/src/av1.h` provides a freestanding C99 AV1 Main 8-bit 4:2:0 OBU and tile syntax parser with caller-owned `Av1Parser` state.

- `av1_parser_init` resets sequence, frame, and 8-slot reference tracking state.
- `av1_parse` consumes low-overhead OBU temporal units; `av1_parse_annex_b` consumes LEB128-framed Annex B units.
- Sequence and frame headers populate `Av1Sequence` and `Av1Frame`, while each tile payload is dispatched to the caller's `Av1TileFn` callback and frame completion invokes `finish_frame` before reference-slot updates are committed.
- `av1_entropy_init`, `av1_literal`, and `av1_entropy_finish` expose the multi-symbol arithmetic entropy decoder used by `tile.c`, `modes.c`, and `coefficients.c`.

Normative source. [AV1 Bitstream & Decoding Process Specification v1.0.0 with Errata 1](https://aomediacodec.github.io/av1-spec/)

## Validation

The parsers' output was compared by value with reference decoders, over whole streams in coded order: every block record and every quantized coefficient.

| Parser | Reference | Streams | Result |
| --- | --- | ---: | --- |
| VP9 profile 0 | libvpx 1.17.0 | 32 libvpx test vectors | all equal |
| H.264 Baseline, Main, High (progressive) | FFmpeg 9.1 | 67 JVT conformance streams | all equal |
