<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->
# Origins

## Classes

- **ours** identifies files written for this repository.
- **ours, tables from the specification** identifies files written for this repository with constant tables transcribed from the codec specification in the Source column.
- **copied** identifies files from the Xylolabs repository `tensix-bfp-gptq` reproduced byte for byte under the same Apache-2.0 license.

Except for the copied lockup files, no file follows or is adapted from a file of another project.

## Files

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---:|---:|---|
| `ORIGINS.md` | ours |  | 337 | 1 | file classes and line counts |
| `README.md` | ours |  | 56 | 3 | documentation |
| `.gitignore` | ours |  | 1 | 1 |  |
| `.gitmodules` | ours |  | 3 | 1 | submodule pointer to the FFmpeg fork |
| `COPYING.LGPLv2.1` | copied from FFmpeg | FFmpeg COPYING.LGPLv2.1 (license text) | 393 | 0 |  |
| `LICENSE` | copied | Apache License, Version 2.0 | 163 | 163 | repository license text |
| `NOTICE` | ours |  | 30 | 0 | third-party license notices |
| `assets/xylolabs-lockup-dark.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup-dark.svg) | 1 | 0 | Dark-mode lockup |
| `assets/xylolabs-lockup.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup.svg) | 1 | 0 | Light-mode lockup |
| `kernels/__init__.py` | ours |  | 2 | 1 | reconstruction and encoding kernel package |
| `kernels/av1_dram/__init__.py` | ours |  | 1 | 1 | AV1 DRAM-backed decoder kernel package |
| `kernels/av1_dram/build.py` | ours |  | 22 | 2 | AV1 DRAM-backed kernel source bundler |
| `kernels/av1_dram/device_wait.h` | ours |  | 46 | 1 | AV1 DRAM-backed device synchronization wait helpers |
| `kernels/av1_dram/entry.cpp` | ours |  | 30 | 1 | AV1 DRAM-backed kernel entry points |
| `kernels/av1_dram/header_reader.cpp` | ours |  | 18 | 1 | AV1 DRAM-backed OBU and frame header reader kernel |
| `kernels/av1_dram/inter_loop_reader.cpp` | ours |  | 33 | 2 | AV1 DRAM-backed loop filter stage reader kernel |
| `kernels/av1_dram/parse_inter_reader.cpp` | ours |  | 48 | 1 | AV1 DRAM-backed parser stage reader kernel |
| `kernels/av1_dram/recon_inter_reader.cpp` | ours |  | 52 | 2 | AV1 DRAM-backed reconstruction worker reader kernel |
| `kernels/av1_dram/src/av1.h` | ours |  | 51 | 1 | AV1 core types, enums, and frame structures (DRAM-backed variant) |
| `kernels/av1_dram/src/av1_multi.h` | ours |  | 8 | 1 | AV1 multi-core worker dispatch layout (DRAM-backed variant) |
| `kernels/av1_dram/src/bits.h` | ours |  | 40 | 2 | AV1 bit reader helpers (DRAM-backed variant) |
| `kernels/av1_dram/src/cdef.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.15.2 and 7.15.3 | 125 | 1 | AV1 CDEF direction search and filter with divisor and offset tables (DRAM-backed variant) |
| `kernels/av1_dram/src/coefficients.c` | ours |  | 194 | 1 | AV1 transform block coefficient decoder (DRAM-backed variant) |
| `kernels/av1_dram/src/deblock.c` | ours |  | 118 | 1 | AV1 in-loop deblocking filter (DRAM-backed variant) |
| `kernels/av1_dram/src/entropy.c` | ours |  | 65 | 1 | AV1 multisymbol arithmetic decoder (DRAM-backed variant) |
| `kernels/av1_dram/src/filter_samples.h` | ours |  | 13 | 1 | AV1 loop filter sample access helpers (DRAM-backed variant) |
| `kernels/av1_dram/src/grain.c` | ours |  | 87 | 1 | AV1 film grain synthesis (DRAM-backed variant) |
| `kernels/av1_dram/src/grain_gaussian.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.18.3.3 | 89 | 1 | AV1 film grain Gaussian sequence lookup table (DRAM-backed variant) |
| `kernels/av1_dram/src/header.c` | ours |  | 337 | 4 | AV1 OBU, sequence, and frame header parser (DRAM-backed variant) |
| `kernels/av1_dram/src/inter.c` | ours |  | 517 | 4 | AV1 inter syntax and motion vector prediction (DRAM-backed variant) |
| `kernels/av1_dram/src/inter_pred.c` | ours |  | 504 | 1 | AV1 inter motion compensation and blending (DRAM-backed variant) |
| `kernels/av1_dram/src/inter_pred.h` | ours |  | 2 | 1 | AV1 inter prediction declarations (DRAM-backed variant) |
| `kernels/av1_dram/src/inter_tables.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.11.3.4, 7.11.3.5, 7.11.3.11, and 7.11.3.13 | 123 | 1 | AV1 subpixel and warped filter taps, OBMC, wedge, and interintra masks (DRAM-backed variant) |
| `kernels/av1_dram/src/inter_warp.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.11.3.7 | 96 | 1 | AV1 warped motion divisor lookup table and shear helpers (DRAM-backed variant) |
| `kernels/av1_dram/src/intra.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.11.2 and 9.3 | 307 | 2 | AV1 intra prediction with angle, smooth weight, and filter tap tables (DRAM-backed variant) |
| `kernels/av1_dram/src/intra.h` | ours |  | 20 | 1 | AV1 intra prediction declarations (DRAM-backed variant) |
| `kernels/av1_dram/src/intra_records.h` | ours |  | 21 | 1 | AV1 block reconstruction record format (DRAM-backed variant) |
| `kernels/av1_dram/src/itx.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.13.2 | 227 | 1 | AV1 inverse transforms with quarter-wave cosine table (DRAM-backed variant) |
| `kernels/av1_dram/src/itx.h` | ours |  | 13 | 1 | AV1 inverse transform declarations (DRAM-backed variant) |
| `kernels/av1_dram/src/loop_filter.h` | ours |  | 38 | 1 | AV1 loop filter metadata and declarations (DRAM-backed variant) |
| `kernels/av1_dram/src/modes.c` | ours |  | 95 | 2 | AV1 partition and block mode syntax parser (DRAM-backed variant) |
| `kernels/av1_dram/src/palette.c` | ours |  | 98 | 1 | AV1 palette mode parsing and prediction (DRAM-backed variant) |
| `kernels/av1_dram/src/parser.c` | ours |  | 108 | 2 | AV1 frame and OBU top-level parser (DRAM-backed variant) |
| `kernels/av1_dram/src/restoration.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.17.4 | 139 | 1 | AV1 Wiener and self-guided loop restoration with SGR parameter table (DRAM-backed variant) |
| `kernels/av1_dram/src/tables.h` | ours |  | 95 | 1 | AV1 ROM table structure declarations (DRAM-backed variant) |
| `kernels/av1_dram/src/tile.c` | ours |  | 345 | 6 | AV1 tile decoding and superblock traversal (DRAM-backed variant) |
| `kernels/av1_dram/src/tile.h` | ours |  | 45 | 1 | AV1 tile decoder interface (DRAM-backed variant) |
| `kernels/av1_dram/src/tile_internal.h` | ours |  | 50 | 1 | AV1 internal tile state and helpers (DRAM-backed variant) |
| `kernels/av1_dram/storage.h` | ours |  | 83 | 1 | AV1 DRAM-backed reference plane and tile storage helpers |
| `kernels/av1_grid/__init__.py` | ours |  | 1 | 1 | AV1 decoder kernel package |
| `kernels/av1_grid/av1-rom.bin` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 9.3 and 10 | 0 | 0 | Prepacked binary ROM of AV1 default CDFs, scans, and lookup tables |
| `kernels/av1_grid/build.py` | ours |  | 51 | 2 | AV1 kernel source bundler |
| `kernels/av1_grid/device_wait.h` | ours |  | 53 | 1 | Device synchronization wait helpers |
| `kernels/av1_grid/inter_compute.cpp` | ours |  | 46 | 3 | AV1 inter reconstruction compute kernel |
| `kernels/av1_grid/inter_loop_reader.cpp` | ours |  | 236 | 3 | AV1 loop filter stage reader kernel |
| `kernels/av1_grid/inter_mailbox.h` | ours |  | 14 | 1 | AV1 parser-to-worker mailbox definitions |
| `kernels/av1_grid/loop_compute.cpp` | ours |  | 35 | 3 | AV1 loop filter stage compute kernel |
| `kernels/av1_grid/loop_job.h` | ours |  | 13 | 1 | AV1 loop filter job descriptor |
| `kernels/av1_grid/parse_inter_reader.cpp` | ours |  | 181 | 3 | AV1 parser stage reader kernel |
| `kernels/av1_grid/recon_inter_reader.cpp` | ours |  | 325 | 3 | AV1 reconstruction worker reader kernel |
| `kernels/av1_grid/src/av1.h` | ours |  | 50 | 1 | AV1 core types, enums, and frame structures |
| `kernels/av1_grid/src/av1_multi.h` | ours |  | 12 | 1 | AV1 multi-core worker dispatch layout |
| `kernels/av1_grid/src/bits.h` | ours |  | 40 | 2 | AV1 bit reader helpers |
| `kernels/av1_grid/src/cdef.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.15.2 and 7.15.3 | 124 | 1 | AV1 CDEF direction search and filter with divisor and offset tables |
| `kernels/av1_grid/src/coefficients.c` | ours |  | 194 | 1 | AV1 transform block coefficient decoder |
| `kernels/av1_grid/src/deblock.c` | ours |  | 115 | 1 | AV1 in-loop deblocking filter |
| `kernels/av1_grid/src/entropy.c` | ours |  | 66 | 1 | AV1 multisymbol arithmetic decoder |
| `kernels/av1_grid/src/filter_samples.h` | ours |  | 13 | 1 | AV1 loop filter sample access helpers |
| `kernels/av1_grid/src/grain.c` | ours |  | 87 | 1 | AV1 film grain synthesis |
| `kernels/av1_grid/src/grain_gaussian.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.18.3.3 | 89 | 1 | AV1 film grain Gaussian sequence lookup table |
| `kernels/av1_grid/src/header.c` | ours |  | 337 | 4 | AV1 OBU, sequence, and frame header parser |
| `kernels/av1_grid/src/inter.c` | ours |  | 514 | 4 | AV1 inter syntax and motion vector prediction |
| `kernels/av1_grid/src/inter_pred.c` | ours |  | 481 | 1 | AV1 inter motion compensation and blending |
| `kernels/av1_grid/src/inter_pred.h` | ours |  | 2 | 1 | AV1 inter prediction declarations |
| `kernels/av1_grid/src/inter_tables.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.11.3.4, 7.11.3.5, 7.11.3.11, and 7.11.3.13 | 123 | 1 | AV1 subpixel and warped filter taps, OBMC, wedge, and interintra masks |
| `kernels/av1_grid/src/inter_warp.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.11.3.7 | 96 | 1 | AV1 warped motion divisor lookup table and shear helpers |
| `kernels/av1_grid/src/intra.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.11.2 and 9.3 | 308 | 2 | AV1 intra prediction with angle, smooth weight, and filter tap tables |
| `kernels/av1_grid/src/intra.h` | ours |  | 21 | 1 | AV1 intra prediction declarations |
| `kernels/av1_grid/src/intra_records.h` | ours |  | 21 | 1 | AV1 block reconstruction record format |
| `kernels/av1_grid/src/itx.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.13.2 | 227 | 1 | AV1 inverse transforms with quarter-wave cosine table |
| `kernels/av1_grid/src/itx.h` | ours |  | 13 | 1 | AV1 inverse transform declarations |
| `kernels/av1_grid/src/loop_filter.h` | ours |  | 32 | 1 | AV1 loop filter metadata and declarations |
| `kernels/av1_grid/src/modes.c` | ours |  | 95 | 2 | AV1 partition and block mode syntax parser |
| `kernels/av1_grid/src/palette.c` | ours |  | 98 | 1 | AV1 palette mode parsing and prediction |
| `kernels/av1_grid/src/parser.c` | ours |  | 108 | 2 | AV1 frame and OBU top-level parser |
| `kernels/av1_grid/src/restoration.c` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, section 7.17.4 | 140 | 1 | AV1 Wiener and self-guided loop restoration with SGR parameter table |
| `kernels/av1_grid/src/tables.h` | ours |  | 95 | 1 | AV1 ROM table structure declarations |
| `kernels/av1_grid/src/tile.c` | ours |  | 344 | 6 | AV1 tile decoding and superblock traversal |
| `kernels/av1_grid/src/tile.h` | ours |  | 41 | 1 | AV1 tile decoder interface |
| `kernels/av1_grid/src/tile_internal.h` | ours |  | 50 | 1 | AV1 internal tile state and helpers |
| `kernels/av1enc/__init__.py` | ours |  | 1 | 1 | AV1 encoder kernel package |
| `kernels/av1enc/av1enc_ec.h` | ours |  | 183 | 1 | AV1 encoder range coder and OBU serializer |
| `kernels/av1enc/av1enc_loop.h` | ours |  | 107 | 1 | AV1 encoder in-loop deblocking filter |
| `kernels/av1enc/av1enc_math.h` | ours |  | 375 | 2 | AV1 encoder prediction, motion search, transforms, and quantization |
| `kernels/av1enc/av1enc_tables.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 7.11.3.4, 7.12, 9.3, and 10 | 118 | 1 | AV1 encoder quantization, scan, subpixel filter, and default CDF tables |
| `kernels/av1enc/av1enc_v3_tables.h` | ours, tables from the specification | AOMedia AV1 Bitstream Specification v1.0.0, sections 9.3 and 10 | 119 | 1 | AV1 encoder scan, transform type, partition, mode, and coefficient default CDF tables |
| `kernels/av1enc/av1enc_v3_tile.h` | ours |  | 736 | 5 | AV1 encoder superblock, partition, mode decision, loop filter, CDEF, and tile encoding |
| `kernels/av1enc/common.hpp` | ours |  | 62 | 3 | AV1 encoder shared constants and buffer layout |
| `kernels/av1enc/compute.cpp` | ours |  | 22 | 9 | AV1 encoder SFPU compute kernel |
| `kernels/av1enc/reader.cpp` | ours |  | 1099 | 5 | AV1 encoder reader and worker coordination kernel |
| `kernels/av1enc/sfpu_image.py` | ours |  | 116 | 2 | AV1 encoder SFPU microprogram image builder |
| `kernels/av1enc/writer.cpp` | ours |  | 237 | 3 | AV1 encoder bitstream and reconstruction writer kernel |
| `kernels/codec_state.h` | ours |  | 44 | 3 | Shared codec kernel state helpers |
| `kernels/common/compute.cpp` | ours |  | 31 | 10 | tile unpack, integer vector operations, and tile pack |
| `kernels/common/lanes.hpp` | ours |  | 21 | 1 | tile lanes and prediction operands |
| `kernels/common/picture.hpp` | ours |  | 39 | 1 | plane storage, sample coordinates, and integer arithmetic |
| `kernels/common/transport.hpp` | ours |  | 59 | 2 | coded input, reference storage, and output transfers |
| `kernels/common/wait_clock.h` | ours |  | 15 | 2 | shared device wait clock and timeout helper |
| `kernels/h264/__init__.py` | ours |  | 2 | 1 | H.264 kernel package |
| `kernels/h264/constants.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), sections 7.4.2.1.1 and 8.7.2, Tables 7-3, 7-4, 8-16, and 8-17 | 35 | 1 | default scaling lists and deblocking thresholds |
| `kernels/h264/contexts.hpp` | ours |  | 38 | 1 | picture marking, reference lists, and slice state |
| `kernels/h264/filter.hpp` | ours |  | 38 | 1 | macroblock edge strengths and deblocking |
| `kernels/h264/intra.hpp` | ours |  | 97 | 1 | intra prediction and neighboring samples |
| `kernels/h264/programs.py` | ours |  | 57 | 1 | integer vector programs for transforms, prediction, and filtering |
| `kernels/h264/reader.cpp` | ours |  | 4 | 1 | H.264 kernel entry point |
| `kernels/h264/reconstruct.hpp` | ours |  | 264 | 1 | macroblock reconstruction and picture order |
| `kernels/h264/scaling.hpp` | ours, tables from the specification | ITU-T H.264 (06/2026), sections 7.4.2.1.1, 7.4.2.2, 8.5.8, and 8.5.9, Table 8-15 | 24 | 1 | chroma QP and transform normalization factors |
| `kernels/h264_grid/__init__.py` | ours |  | 1 | 1 | H.264 grid decoder kernel package |
| `kernels/h264_grid/build.py` | ours |  | 35 | 4 | H.264 freestanding parser compiler and layout probe |
| `kernels/h264_grid/inter/__init__.py` | ours |  | 1 | 1 | H.264 inter-grid kernel subpackage |
| `kernels/h264_grid/inter/compute.cpp` | ours |  | 27 | 8 | H.264 grid decoder SFPU compute kernel |
| `kernels/h264_grid/inter/deblock.h` | ours, tables from the specification | ITU-T H.264, Tables 8-16 and 8-17 | 146 | 1 | H.264 deblocking boundary strength and threshold tables |
| `kernels/h264_grid/inter/device.h` | ours |  | 119 | 1 | H.264 grid decoder device structures and runtime arguments |
| `kernels/h264_grid/inter/dpb.h` | ours |  | 150 | 1 | H.264 decoded picture buffer management |
| `kernels/h264_grid/inter/inter.h` | ours |  | 437 | 1 | H.264 inter motion compensation and weighted prediction |
| `kernels/h264_grid/inter/layout.cpp` | ours |  | 1 | 1 | H.264 device struct size probe |
| `kernels/h264_grid/inter/prediction.h` | ours |  | 187 | 3 | H.264 intra prediction and neighbor loading |
| `kernels/h264_grid/inter/program.py` | ours |  | 91 | 1 | H.264 SFPU microprograms for transforms, prediction, and filtering |
| `kernels/h264_grid/inter/reader.cpp` | ours |  | 268 | 2 | H.264 worker core reconstruction and deblocking kernel |
| `kernels/h264_grid/inter/residual.h` | ours, tables from the specification | ITU-T H.264, sections 8.5.6, 8.5.7, 8.5.8, and 8.5.9, Table 8-15 | 150 | 2 | H.264 scan, chroma QP, and inverse transform scaling tables |
| `kernels/h264_grid/inter/sfpu.py` | ours |  | 27 | 1 | H.264 SFPU instruction assembler |
| `kernels/h264_grid/inter/sync.h` | ours |  | 60 | 6 | H.264 inter-core NoC synchronization helpers |
| `kernels/h264_grid/inter/tiles.h` | ours |  | 21 | 1 | H.264 tile staging and SFPU dispatch helpers |
| `kernels/h264_grid/inter/writer.cpp` | ours |  | 300 | 2 | H.264 parser core stream decode and worker dispatch kernel |
| `kernels/h264_grid/parser.c` | ours |  | 2 | 1 | H.264 freestanding parser translation unit |
| `kernels/h264_grid/parser/bitstream.c` | ours |  | 103 | 1 | H.264 NAL, RBSP, and Exp-Golomb bit reader |
| `kernels/h264_grid/parser/cabac_init.inc` | derived from FFmpeg (LGPL-2.1-or-later) | FFmpeg libavcodec/h264_cabac.c | 236 | 0 | H.264 CABAC context initialization tables |
| `kernels/h264_grid/parser/cabac_range.inc` | ours, tables from the specification | ITU-T H.264, Tables 9-43 through 9-45 | 33 | 1 | H.264 CABAC LPS range, state transition, and 8x8 significance tables |
| `kernels/h264_grid/parser/cavlc_tables.inc` | ours, tables from the specification | ITU-T H.264, Tables 9-5 and 9-7 through 9-10 | 96 | 1 | H.264 CAVLC binary prefix trees |
| `kernels/h264_grid/parser/dpb.c` | ours |  | 125 | 1 | H.264 reference picture list and MMCO management |
| `kernels/h264_grid/parser/entropy.c` | derived from FFmpeg | FFmpeg libavcodec/cabac.c | 177 | 1 | H.264 CAVLC and CABAC decoder with CABAC range and state tables |
| `kernels/h264_grid/parser/h264.h` | ours |  | 72 | 1 | H.264 parser public header |
| `kernels/h264_grid/parser/headers.c` | ours, tables from the specification | ITU-T H.264, Tables 7-3 and 7-4 | 158 | 1 | H.264 SPS and PPS parser with default scaling lists |
| `kernels/h264_grid/parser/internal.h` | ours |  | 31 | 1 | H.264 parser internal declarations |
| `kernels/h264_grid/parser/motion.c` | ours |  | 193 | 1 | H.264 motion vector prediction and direct mode derivation |
| `kernels/h264_grid/parser/slice.c` | ours, tables from the specification | ITU-T H.264, Table 9-4(a) | 202 | 1 | H.264 slice macroblock parser with coded block pattern table |
| `kernels/h264enc/__init__.py` | ours |  | 2 | 1 | H.264 encoder kernel package |
| `kernels/h264enc/annexb.hpp` | ours, tables from the specification | ITU-T H.264 (06/2026), Annex A, Table A-1 | 74 | 1 | Annex B bit writer, parameter sets, I/P slice headers, and level limits |
| `kernels/h264enc/compute.cpp` | ours |  | 122 | 18 | tile SAD, transforms, quantization, scaling, clipping, and deblocking |
| `kernels/h264enc/deblock.hpp` | ours |  | 72 | 1 | in-loop deblocking boundary strength and host edge filter |
| `kernels/h264enc/encoder.hpp` | ours |  | 60 | 1 | picture geometry, GOP state, macroblock records, and slot layout |
| `kernels/h264enc/entropy.hpp` | ours |  | 74 | 1 | CAVLC intra/inter/skip coding and access unit serialization |
| `kernels/h264enc/entropy_reader.cpp` | ours |  | 11 | 2 | entropy core record reader kernel |
| `kernels/h264enc/entropy_writer.cpp` | ours |  | 28 | 1 | entropy core bitstream writer kernel |
| `kernels/h264enc/noc.hpp` | ours |  | 33 | 2 | encoder runtime arguments, NoC helpers, and stack entry |
| `kernels/h264enc/pixels.hpp` | ours, tables from the specification | ITU-T H.264 (06/2026), sections 8.5.8 and 8.5.9, Table 8-15 | 331 | 1 | intra/inter prediction, integer motion search, transforms, quantization, and mode decision |
| `kernels/h264enc/reader.cpp` | ours |  | 133 | 3 | worker core source/reference reader, macroblock analysis, and deblocking pass |
| `kernels/h264enc/tile_layout.hpp` | ours |  | 8 | 1 | compute operation codes and tile lane offsets |
| `kernels/h264enc/tile_math.hpp` | ours |  | 113 | 2 | worker core tile math and deblocking dispatch |
| `kernels/h264enc/writer.cpp` | ours |  | 33 | 1 | worker core record and coded reconstruction writer kernel |
| `kernels/h264enc_e5/__init__.py` | ours |  | 1 | 1 | H.264 multi-core encoder kernel package |
| `kernels/h264enc_e5/annexb.hpp` | ours, tables from the specification | ITU-T H.264, Annex A, Table A-1 | 85 | 1 | H.264 Annex B writer, parameter sets, slice headers, and level limits |
| `kernels/h264enc_e5/cabac.hpp` | ours |  | 235 | 1 | H.264 encoder CABAC arithmetic coder |
| `kernels/h264enc_e5/cabac_tables.inc` | ours, tables from the specification | ITU-T H.264, Tables 9-12 through 9-24 and 9-43 through 9-45 | 488 | 1 | H.264 encoder CABAC initialization, LPS range, and transition tables |
| `kernels/h264enc_e5/cavlc_tables.inc` | ours, tables from the specification | ITU-T H.264, Tables 9-4(a), 9-5, and 9-7 through 9-10 | 37 | 1 | H.264 encoder CAVLC coded block pattern and codeword tables |
| `kernels/h264enc_e5/compute.cpp` | ours |  | 27 | 8 | H.264 encoder SFPU compute kernel |
| `kernels/h264enc_e5/deblock.hpp` | ours, tables from the specification | ITU-T H.264, Tables 8-16 and 8-17 | 124 | 1 | H.264 encoder in-loop deblocking thresholds and filter |
| `kernels/h264enc_e5/deblock_reader.cpp` | ours |  | 159 | 1 | H.264 encoder deblocking pass reader kernel |
| `kernels/h264enc_e5/encoder.hpp` | ours |  | 86 | 1 | H.264 encoder picture geometry, GOP state, and macroblock records |
| `kernels/h264enc_e5/entropy.hpp` | ours |  | 82 | 1 | H.264 encoder CAVLC/CABAC macroblock serialization |
| `kernels/h264enc_e5/entropy_reader.cpp` | ours |  | 27 | 2 | H.264 encoder entropy core record reader kernel |
| `kernels/h264enc_e5/entropy_writer.cpp` | ours |  | 93 | 4 | H.264 encoder entropy core bitstream writer kernel |
| `kernels/h264enc_e5/noc.hpp` | ours |  | 46 | 4 | H.264 encoder runtime arguments and NoC helpers |
| `kernels/h264enc_e5/pixels.hpp` | ours, tables from the specification | ITU-T H.264, sections 8.5.8 and 8.5.9, Table 8-15 | 1088 | 1 | H.264 encoder prediction, motion search, transforms, and quantization tables |
| `kernels/h264enc_e5/program.py` | ours |  | 59 | 1 | H.264 encoder SFPU microprograms |
| `kernels/h264enc_e5/rate_control.hpp` | ours |  | 17 | 1 | H.264 encoder rate control logic |
| `kernels/h264enc_e5/reader.cpp` | ours |  | 141 | 5 | H.264 encoder worker analysis and deblocking kernel |
| `kernels/h264enc_e5/sfpu.py` | ours |  | 27 | 1 | H.264 encoder SFPU instruction assembler |
| `kernels/h264enc_e5/tile_layout.hpp` | ours |  | 16 | 1 | H.264 encoder compute operation codes and tile offsets |
| `kernels/h264enc_e5/tile_math.hpp` | ours |  | 140 | 4 | H.264 encoder tile math and deblocking dispatch |
| `kernels/h264enc_e5/writer.cpp` | ours |  | 36 | 1 | H.264 encoder worker record and reconstruction writer kernel |
| `kernels/hevc_grid/__init__.py` | ours |  | 1 | 1 | HEVC grid decoder kernel package |
| `kernels/hevc_grid/build.py` | ours |  | 38 | 5 | HEVC freestanding parser compiler and source assembler |
| `kernels/hevc_grid/codec_state.h` | ours |  | 44 | 3 | HEVC compute kernel state helpers |
| `kernels/hevc_grid/compute.cpp` | ours |  | 20 | 9 | HEVC grid decoder SFPU compute kernel |
| `kernels/hevc_grid/device.h` | ours |  | 76 | 1 | HEVC grid decoder device structures and constants |
| `kernels/hevc_grid/dpb.h` | ours |  | 53 | 1 | HEVC decoded picture buffer management |
| `kernels/hevc_grid/grid.h` | ours |  | 57 | 2 | HEVC inter-core grid synchronization and CTU transfer helpers |
| `kernels/hevc_grid/inter.h` | ours, tables from the specification | ITU-T H.265, section 8.5.3.3.3, Tables 8-11 and 8-12 | 158 | 1 | HEVC luma and chroma interpolation filter taps and inter prediction |
| `kernels/hevc_grid/intra_plan.h` | ours |  | 56 | 1 | HEVC intra prediction block scheduling |
| `kernels/hevc_grid/layout.cpp` | ours |  | 1 | 1 | HEVC device struct size probe |
| `kernels/hevc_grid/loop_filter.h` | ours, tables from the specification | ITU-T H.265, Table 8-16 | 283 | 1 | HEVC deblocking beta and tC tables and SAO filtering |
| `kernels/hevc_grid/loop_program.py` | ours |  | 31 | 1 | HEVC loop filter SFPU microprograms |
| `kernels/hevc_grid/parser.c` | ours |  | 4 | 1 | HEVC freestanding parser translation unit |
| `kernels/hevc_grid/parser/bitstream.c` | ours |  | 84 | 1 | HEVC NAL, RBSP, and Exp-Golomb bit reader |
| `kernels/hevc_grid/parser/cabac.c` | ours, tables from the specification | ITU-T H.265, Table 9-53 | 70 | 1 | HEVC CABAC decoder with LPS state transition table |
| `kernels/hevc_grid/parser/cabac_tables.inc` | derived from FFmpeg (LGPL-2.1-or-later) | FFmpeg libavcodec/hevc/cabac.c | 57 | 0 | HEVC CABAC context initialization and LPS range tables |
| `kernels/hevc_grid/parser/hevc.h` | ours |  | 93 | 1 | HEVC parser public header |
| `kernels/hevc_grid/parser/internal.h` | ours |  | 49 | 1 | HEVC parser internal declarations |
| `kernels/hevc_grid/parser/motion.c` | ours |  | 151 | 2 | HEVC merge, AMVP, and temporal motion vector prediction |
| `kernels/hevc_grid/parser/params.c` | ours, tables from the specification | ITU-T H.265, Tables 7-5 and 7-6 | 177 | 2 | HEVC VPS, SPS, and PPS parser with default 8x8 scaling lists |
| `kernels/hevc_grid/parser/residual.c` | ours, tables from the specification | ITU-T H.265, Table 9-50 | 104 | 3 | HEVC residual parser with 4x4 significance context table |
| `kernels/hevc_grid/parser/slice_data.c` | ours |  | 275 | 1 | HEVC CTU and coding tree syntax parser |
| `kernels/hevc_grid/parser/slice_header.c` | ours |  | 146 | 2 | HEVC slice segment header and reference list parser |
| `kernels/hevc_grid/prediction.h` | ours, tables from the specification | ITU-T H.265, Tables 8-4 and 8-5 | 201 | 1 | HEVC intra prediction with angular and inverse-angle tables |
| `kernels/hevc_grid/program.py` | ours, tables from the specification | ITU-T H.265, section 8.6.4, equations 8-319 and 8-321 | 91 | 1 | HEVC SFPU microprograms with DCT and DST transform tables |
| `kernels/hevc_grid/reader.cpp` | ours |  | 208 | 2 | HEVC parser core kernel |
| `kernels/hevc_grid/reconstruct.cpp` | ours |  | 62 | 3 | HEVC worker core reconstruction and loop filter kernel |
| `kernels/hevc_grid/residual.h` | ours |  | 115 | 1 | HEVC dequantization and inverse transform staging |
| `kernels/hevc_grid/sfpu.py` | ours |  | 27 | 1 | HEVC SFPU instruction assembler |
| `kernels/hevc_grid/storage.h` | ours |  | 61 | 4 | HEVC DRAM and L1 transfer helpers |
| `kernels/hevc_grid/tiles.h` | ours |  | 28 | 4 | HEVC tile staging and SFPU dispatch helpers |
| `kernels/hevcenc/__init__.py` | ours |  | 1 | 1 | HEVC encoder kernel package |
| `kernels/hevcenc/compute.cpp` | ours |  | 22 | 9 | HEVC encoder SFPU compute kernel |
| `kernels/hevcenc/deblock_reader.cpp` | ours |  | 128 | 2 | HEVC encoder deblocking pass reader kernel |
| `kernels/hevcenc/entropy_reader.cpp` | ours |  | 28 | 3 | HEVC encoder entropy core record reader kernel |
| `kernels/hevcenc/entropy_writer.cpp` | ours |  | 83 | 8 | HEVC encoder entropy core bitstream writer kernel |
| `kernels/hevcenc/hevc_annexb.hpp` | ours, tables from the specification | ITU-T H.265, Annex A, Table A.8 | 104 | 1 | HEVC Annex B writer, parameter sets, slice headers, and level limits |
| `kernels/hevcenc/hevc_cabac.hpp` | ours |  | 312 | 3 | HEVC encoder CABAC arithmetic coder |
| `kernels/hevcenc/hevc_cabac_tables.inc` | ours, tables from the specification | ITU-T H.265, Tables 9-4 through 9-31, 9-52, and 9-53 | 55 | 1 | HEVC encoder CABAC initialization, LPS range, and transition tables |
| `kernels/hevcenc/hevc_deblock.hpp` | ours, tables from the specification | ITU-T H.265, Table 8-16 | 118 | 1 | HEVC encoder deblocking beta and tC tables and filter |
| `kernels/hevcenc/hevc_encoder.hpp` | ours |  | 109 | 1 | HEVC encoder picture geometry, GOP state, and CTU records |
| `kernels/hevcenc/hevc_math.hpp` | ours, tables from the specification | ITU-T H.265, sections 8.6.1 and 8.6.4, Table 8-10 | 235 | 2 | HEVC encoder chroma QP, scaling, and 4x4/8x8 DCT/DST matrices |
| `kernels/hevcenc/hevc_pixels.hpp` | ours, tables from the specification | ITU-T H.265, Tables 8-11 and 8-12 | 1162 | 9 | HEVC encoder intra and inter prediction with luma and chroma filter taps |
| `kernels/hevcenc/hevc_rate_control.hpp` | ours |  | 17 | 1 | HEVC encoder rate control logic |
| `kernels/hevcenc/noc.hpp` | ours |  | 56 | 3 | HEVC encoder runtime arguments and NoC helpers |
| `kernels/hevcenc/program.py` | ours |  | 51 | 1 | HEVC encoder SFPU microprograms |
| `kernels/hevcenc/reader.cpp` | ours |  | 156 | 6 | HEVC encoder worker analysis and deblocking kernel |
| `kernels/hevcenc/sfpu.py` | ours |  | 25 | 1 | HEVC encoder SFPU instruction assembler |
| `kernels/hevcenc/tile_layout.hpp` | ours |  | 10 | 1 | HEVC encoder compute operation codes and tile offsets |
| `kernels/hevcenc/tile_math.hpp` | ours |  | 131 | 4 | HEVC encoder tile math and deblocking dispatch |
| `kernels/hevcenc/writer.cpp` | ours |  | 38 | 4 | HEVC encoder worker record and reconstruction writer kernel |
| `kernels/sfpu_schedule.py` | ours |  | 48 | 1 | Shared SFPU instruction scheduling utilities |
| `kernels/vp9/__init__.py` | ours |  | 2 | 1 | VP9 kernel package |
| `kernels/vp9/constants.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 8.5.2.4 and 8.6.1 | 79 | 1 | interpolation filters and 8-bit DC and AC quantizer steps |
| `kernels/vp9/programs.py` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, section 8.7.1.1 | 55 | 1 | cos64 table and inverse transform programs |
| `kernels/vp9/reader.cpp` | ours |  | 4 | 1 | VP9 kernel entry point |
| `kernels/vp9/reconstruct.hpp` | ours |  | 224 | 1 | block reconstruction, filtering, and reference refresh |
| `kernels/vp9/schedule.hpp` | ours |  | 35 | 1 | superblock prediction and transform records |
| `kernels/vp9_streamed/__init__.py` | ours |  | 1 | 1 | VP9 streamed decoder kernel package |
| `kernels/vp9_streamed/coefficients.h` | ours |  | 66 | 1 | VP9 transform block coefficient staging |
| `kernels/vp9_streamed/compute.cpp` | ours |  | 59 | 11 | VP9 streamed decoder SFPU compute kernel |
| `kernels/vp9_streamed/entropy.cpp` | ours |  | 237 | 5 | VP9 parser core entropy decode and worker dispatch |
| `kernels/vp9_streamed/frame.h` | ours |  | 50 | 1 | VP9 streamed decoder frame structures and worker state |
| `kernels/vp9_streamed/grid.h` | ours |  | 87 | 9 | VP9 inter-core grid synchronization helpers |
| `kernels/vp9_streamed/loop_filter.cpp` | ours |  | 79 | 3 | VP9 in-loop deblocking filter |
| `kernels/vp9_streamed/loop_program.py` | ours |  | 23 | 1 | VP9 loop filter SFPU microprograms |
| `kernels/vp9_streamed/mc_program.py` | ours, tables from the specification | VP9 Bitstream Specification v0.7, section 8.5.2.4 | 79 | 2 | VP9 SFPU interpolation programs with 8-tap subpixel filter tables |
| `kernels/vp9_streamed/motion.cpp` | ours |  | 226 | 1 | VP9 motion compensation dispatch |
| `kernels/vp9_streamed/parser.c` | ours |  | 57 | 1 | VP9 freestanding parser translation unit |
| `kernels/vp9_streamed/program.py` | ours |  | 38 | 1 | VP9 SFPU microprogram assembler |
| `kernels/vp9_streamed/quant_tables.h` | ours, tables derived from libvpx (BSD notice in NOTICE) | libvpx vp9/common/vp9_quant_common.c; FFmpeg libavcodec/vp9data.c | 48 | 1 | VP9 8-bit DC and AC quantizer step tables |
| `kernels/vp9_streamed/reader.cpp` | ours |  | 195 | 3 | VP9 streamed decoder top-level reader kernel |
| `kernels/vp9_streamed/rom.bin` | ours, tables from the specification | VP9 Bitstream Specification v0.7, sections 6.3.5, 8.6.1, and 10 | 0 | 0 | Prepacked binary ROM built from VP9 probability, scan, and quantizer tables |
| `kernels/vp9_streamed/rom_image.c` | ours |  | 24 | 1 | Host tool to serialize VP9 tables into rom.bin |
| `kernels/vp9_streamed/sfpu.py` | ours |  | 56 | 1 | VP9 SFPU instruction assembler |
| `kernels/vp9_streamed/storage.cpp` | ours |  | 104 | 5 | VP9 DRAM and L1 frame transfer helpers |
| `kernels/vp9_streamed/transforms.py` | ours, tables from the specification | VP9 Bitstream Specification v0.7, section 8.7.1.1 | 70 | 2 | VP9 SFPU inverse transform programs with cosine table |
| `kernels/vp9_streamed/vp9/bool.c` | ours |  | 66 | 1 | VP9 boolean arithmetic decoder |
| `kernels/vp9_streamed/vp9/internal.h` | ours |  | 14 | 1 | VP9 parser internal declarations |
| `kernels/vp9_streamed/vp9/tables.c` | derived from FFmpeg (LGPL-2.1-or-later) | FFmpeg libavcodec/vp9data.c; libvpx vp9/common/vp9_entropy.c | 423 | 0 | VP9 default probabilities, scan orders, and entropy tables |
| `kernels/vp9_streamed/vp9/tile.c` | ours |  | 501 | 4 | VP9 tile and superblock syntax decoder |
| `kernels/vp9_streamed/vp9/vp9.c` | ours |  | 295 | 5 | VP9 frame header and probability update parser |
| `kernels/vp9_streamed/vp9/vp9.h` | ours |  | 91 | 1 | VP9 parser public header |
| `kernels/vp9_streamed/wave.cpp` | ours |  | 248 | 4 | VP9 wavefront worker reconstruction and loop filter |
| `kernels/vp9enc/__init__.py` | ours |  | 1 | 1 | VP9 encoder kernel package |
| `kernels/vp9enc/common.hpp` | ours |  | 62 | 3 | VP9 encoder shared constants and buffer layout |
| `kernels/vp9enc/compute.cpp` | ours |  | 21 | 8 | VP9 encoder SFPU compute kernel |
| `kernels/vp9enc/reader.cpp` | ours |  | 1064 | 3 | VP9 encoder reader and worker coordination kernel |
| `kernels/vp9enc/sfpu_image.py` | ours |  | 183 | 2 | VP9 encoder SFPU microprogram image builder |
| `kernels/vp9enc/vp9enc_bool.h` | ours |  | 177 | 1 | VP9 encoder boolean coder and frame header writer |
| `kernels/vp9enc/vp9enc_math.h` | ours |  | 97 | 4 | VP9 encoder prediction, motion search, transforms, and quantization |
| `kernels/vp9enc/vp9enc_tables.h` | derived from FFmpeg (LGPL-2.1-or-later) | FFmpeg libavcodec/vp9data.c; libvpx vp9/common/vp9_entropy.c | 177 | 0 | VP9 encoder quantization, scan, and intra probability tables |
| `kernels/vp9enc/vp9enc_v2_tables.h` | ours, tables derived from libvpx (BSD notice in NOTICE) | libvpx vp9/common/vp9_entropymode.c; FFmpeg libavcodec/vp9data.c | 45 | 1 | VP9 encoder inter mode and motion vector probability tables |
| `kernels/vp9enc/vp9enc_v3_math.h` | ours |  | 91 | 1 | VP9 encoder 8x8 and 16x16 DCT and ADST transforms and TM prediction |
| `kernels/vp9enc/vp9enc_v3_tables.h` | ours, tables derived from libvpx (BSD notice in NOTICE) | VP9 Bitstream Specification; libvpx vp9/common/vp9_entropy.c, vp9_entropymode.c, vp9_entropymv.c | 160 | 1 | VP9 encoder 8x8 scans, intra mode probabilities, and default probability tables |
| `kernels/vp9enc/vp9enc_v3_tile.h` | ours |  | 700 | 5 | VP9 encoder superblock, motion search, loop filter, and tile encoding |
| `kernels/vp9enc/vp9enc_v5_tables.h` | derived from FFmpeg (LGPL-2.1-or-later) | FFmpeg libavcodec/vp9dsp.c; libvpx vp9/common/vp9_filter.c | 26 | 0 | VP9 subpixel filter taps and high-precision motion vector probability tables |
| `kernels/vp9enc/writer.cpp` | ours |  | 257 | 2 | VP9 encoder bitstream and reconstruction writer kernel |
| `libtensixvideo/Makefile` | ours |  | 27 | 1 | C library build |
| `libtensixvideo/README.md` | ours |  | 6 | 1 | documentation |
| `libtensixvideo/include/tensix_video.h` | ours |  | 146 | 1 | C API header |
| `libtensixvideo/src/tensix_video.c` | ours |  | 392 | 1 | C API implementation |
| `libtensixvideo/tensixvideo.pc.in` | ours |  | 5 | 1 | pkg-config template |
| `libtensixvideo/tests/mock_plugin.py` | ours |  | 18 | 3 | test worker |
| `libtensixvideo/tests/test_api.c` | ours |  | 135 | 1 | C API test |
| `libtensixvideo/worker/tensix_video_worker.py` | ours |  | 549 | 12 | Python worker behind the C API |
| `parsers/README.md` | ours |  | 47 | 2 | entry points, record format, validation |
| `parsers/h264/cabac_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-12 to 9-24 and 9-43 to 9-45 | 488 | 1 | CABAC context initialization, range and state tables, transcribed |
| `parsers/h264/cavlc_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-4, 9-5 and 9-7 to 9-10 | 37 | 1 | coded block pattern and CAVLC code tables, transcribed |
| `parsers/h264/h264.c` | ours |  | 700 | 6 | H.264 parser |
| `parsers/h264/h264.h` | ours |  | 29 | 1 | H.264 parser interface |
| `parsers/vp9/tables.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 10.1 to 10.5 | 422 | 1 | default probabilities, scan orders and constant tables, transcribed |
| `parsers/vp9/vp9.c` | ours |  | 596 | 1 | VP9 parser |
| `parsers/vp9/vp9.h` | ours |  | 28 | 1 | VP9 parser interface |
| `pyproject.toml` | ours |  | 22 | 2 | package metadata, kernel sources, and test configuration |
| `scripts/fetch_streams.py` | ours |  | 91 | 4 | conformance stream and reference retrieval |
| `scripts/streams.py` | ours |  | 1630 | 1 | stream sets and reference digests |
| `tensix_video/__init__.py` | ours |  | 21 | 4 | Python decoder and encoder exports |
| `tensix_video/__main__.py` | ours |  | 263 | 5 | decode and encode command line |
| `tensix_video/av1_decoder.py` | ours |  | 229 | 13 | AV1 multi-core decoder host wrapper |
| `tensix_video/av1_dram_decoder.py` | ours |  | 119 | 7 | AV1 DRAM-backed 8-reference decoder host orchestration |
| `tensix_video/av1_encoder.py` | ours |  | 223 | 20 | AV1 multi-core encoder host wrapper |
| `tensix_video/containers.py` | ours |  | 166 | 1 | IVF, WebM, VP9 superframes, and Annex B access units |
| `tensix_video/decoder.py` | ours |  | 120 | 2 | buffer allocation, kernel dispatch, and display output |
| `tensix_video/encoder.py` | ours |  | 130 | 5 | encoder buffer allocation, reference swap, kernel dispatch, and Annex B output |
| `tensix_video/h264_decoder_grid.py` | ours |  | 222 | 6 | H.264 multi-core decoder host wrapper |
| `tensix_video/h264_encoder_e5.py` | ours |  | 258 | 6 | H.264 multi-core encoder host wrapper |
| `tensix_video/hevc_decoder.py` | ours |  | 233 | 14 | HEVC multi-core decoder host wrapper |
| `tensix_video/hevc_encoder.py` | ours |  | 245 | 6 | HEVC multi-core encoder host wrapper |
| `tensix_video/lane_math.py` | ours |  | 24 | 1 | integer prediction and filter expressions |
| `tensix_video/sfpu.py` | ours |  | 85 | 3 | vector instruction assembly |
| `tensix_video/vp9_decoder_streamed.py` | ours |  | 183 | 13 | VP9 streamed multi-core decoder host wrapper |
| `tensix_video/vp9_encoder.py` | ours |  | 237 | 20 | VP9 multi-core encoder host wrapper |
| `tensix_video/y4m.py` | ours |  | 23 | 2 | progressive 8-bit 4:2:0 YUV4MPEG2 reader |
| `tests/conftest.py` | ours |  | 24 | 3 | simulator fixture and conformance suite selection |
| `tests/fixtures.cpp` | ours |  | 97 | 1 | host checks for intra/inter prediction, search, deblocking, and Annex B escaping |
| `tests/inspect_stream.cpp` | ours |  | 55 | 2 | Baseline I and P syntax inspection using the repository H.264 parser |
| `tests/native_model.cpp` | ours |  | 147 | 3 | host reference encoder driver for I and P GOPs |
| `tests/proof.py` | ours |  | 137 | 3 | Foreman CIF host, x264 comparison, and simulator checks |
| `tests/repository_decoder.cpp` | ours |  | 46 | 3 | host harness for the repository H.264 decoder |
| `tests/repository_decoder_inputs.py` | ours |  | 23 | 1 | lane code and access unit preparation for the host decoder |
| `tests/test_cli_and_containers.py` | ours |  | 162 | 12 | pure-Python unit tests for container framing, CLI arguments, and wheel packaging |
| `tests/test_conformance.py` | ours |  | 110 | 1 | display dimensions and I420 frame comparisons |
| `tests/test_e1.py` | ours |  | 38 | 3 | H.264 encoder host and simulator tests |
| `tests/test_e2.py` | ours |  | 126 | 3 | H.264 Baseline P picture host and simulator tests |
| `tests/test_hevc_decoder_grid.py` | ours |  | 28 | 3 | HEVC multi-core decoder end-to-end tests |
| `tests/test_staged_codecs.py` | ours |  | 61 | 6 | H.264 and HEVC multi-core codec tests |
| `tests/test_vp9_av1_codecs.py` | ours |  | 75 | 7 | VP9 and AV1 multi-core codec tests |

On 2026-12-05, "Lines compared" counted lines of 30 or more characters after trimming and collapsing whitespace, and "Lines in tt-metal" counted how many of those lines appeared as a whitespace-normalized line anywhere in the text files of `tenstorrent/tt-metal` at tag `v0.81.1`, skipping `.git`, symbolic links, and binary files and including duplicates in both counts.
