# Origins

## Classes

- **ours** identifies files written for this repository.
- **ours, tables from the specification** identifies files written for this repository with constant tables transcribed from the codec specification in the Source column.
- **copied** identifies files from the Xylolabs repository `tensix-bfp-gptq` reproduced byte for byte under the same Apache-2.0 license.

Except for the copied lockup files, no file follows or is adapted from a file of another project.

## Files

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---:|---:|---|
| `ORIGINS.md` | ours |  | 82 | 0 | file classes and line counts |
| `README.md` | ours |  | 48 | 2 | documentation |
| `.gitmodules` | ours |  | 2 | 0 | submodule pointer to the FFmpeg fork |
| `assets/xylolabs-lockup-dark.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup-dark.svg) | 1 | 0 | Dark-mode lockup |
| `assets/xylolabs-lockup.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup.svg) | 1 | 0 | Light-mode lockup |
| `kernels/__init__.py` | ours |  | 2 | 1 | reconstruction and encoding kernel package |
| `kernels/common/compute.cpp` | ours |  | 31 | 10 | tile unpack, integer vector operations, and tile pack |
| `kernels/common/lanes.hpp` | ours |  | 21 | 1 | tile lanes and prediction operands |
| `kernels/common/picture.hpp` | ours |  | 39 | 1 | plane storage, sample coordinates, and integer arithmetic |
| `kernels/common/transport.hpp` | ours |  | 59 | 2 | coded input, reference storage, and output transfers |
| `kernels/h264/__init__.py` | ours |  | 2 | 1 | H.264 kernel package |
| `kernels/h264/constants.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), sections 7.4.2.1.1 and 8.7.2, Tables 7-3, 7-4, 8-16, and 8-17 | 35 | 1 | default scaling lists and deblocking thresholds |
| `kernels/h264/contexts.hpp` | ours |  | 38 | 1 | picture marking, reference lists, and slice state |
| `kernels/h264/filter.hpp` | ours |  | 38 | 1 | macroblock edge strengths and deblocking |
| `kernels/h264/intra.hpp` | ours |  | 97 | 1 | intra prediction and neighboring samples |
| `kernels/h264/programs.py` | ours |  | 57 | 1 | integer vector programs for transforms, prediction, and filtering |
| `kernels/h264/reader.cpp` | ours |  | 4 | 1 | H.264 kernel entry point |
| `kernels/h264/reconstruct.hpp` | ours |  | 264 | 1 | macroblock reconstruction and picture order |
| `kernels/h264/scaling.hpp` | ours, tables from the specification | ITU-T H.264 (06/2026), sections 7.4.2.1.1, 7.4.2.2, 8.5.8, and 8.5.9, Table 8-15 | 24 | 1 | chroma QP and transform normalization factors |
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
| `kernels/vp9/__init__.py` | ours |  | 2 | 1 | VP9 kernel package |
| `kernels/vp9/constants.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 8.5.2.4 and 8.6.1 | 79 | 1 | interpolation filters and 8-bit DC and AC quantizer steps |
| `kernels/vp9/programs.py` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, section 8.7.1.1 | 55 | 1 | cos64 table and inverse transform programs |
| `kernels/vp9/reader.cpp` | ours |  | 4 | 1 | VP9 kernel entry point |
| `kernels/vp9/reconstruct.hpp` | ours |  | 224 | 1 | block reconstruction, filtering, and reference refresh |
| `kernels/vp9/schedule.hpp` | ours |  | 35 | 1 | superblock prediction and transform records |
| `libtensixvideo/Makefile` | ours |  | 27 | 1 | C library build |
| `libtensixvideo/README.md` | ours |  | 4 | 0 | documentation |
| `libtensixvideo/include/tensix_video.h` | ours |  | 146 | 1 | C API header |
| `libtensixvideo/src/tensix_video.c` | ours |  | 392 | 1 | C API implementation |
| `libtensixvideo/tensixvideo.pc.in` | ours |  | 4 | 0 | pkg-config template |
| `libtensixvideo/tests/mock_plugin.py` | ours |  | 18 | 3 | test worker |
| `libtensixvideo/tests/test_api.c` | ours |  | 135 | 1 | C API test |
| `libtensixvideo/worker/tensix_video_worker.py` | ours |  | 426 | 11 | Python worker behind the C API |
| `parsers/README.md` | ours |  | 26 | 0 | entry points, record format, validation |
| `parsers/h264/cabac_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-12 to 9-24 and 9-43 to 9-45 | 488 | 1 | CABAC context initialization, range and state tables, transcribed |
| `parsers/h264/cavlc_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-4, 9-5 and 9-7 to 9-10 | 37 | 1 | coded block pattern and CAVLC code tables, transcribed |
| `parsers/h264/h264.c` | ours |  | 700 | 6 | H.264 parser |
| `parsers/h264/h264.h` | ours |  | 29 | 1 | H.264 parser interface |
| `parsers/vp9/tables.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 10.1 to 10.5 | 422 | 1 | default probabilities, scan orders and constant tables, transcribed |
| `parsers/vp9/vp9.c` | ours |  | 596 | 1 | VP9 parser |
| `parsers/vp9/vp9.h` | ours |  | 28 | 1 | VP9 parser interface |
| `pyproject.toml` | ours |  | 13 | 2 | package metadata, kernel sources, and test configuration |
| `scripts/fetch_streams.py` | ours |  | 51 | 4 | conformance stream and reference retrieval |
| `scripts/streams.py` | ours |  | 92 | 1 | stream sets and reference digests |
| `tensix_video/__init__.py` | ours |  | 3 | 1 | Python decoder and encoder exports |
| `tensix_video/__main__.py` | ours |  | 60 | 3 | decode and encode command line |
| `tensix_video/containers.py` | ours |  | 74 | 1 | IVF, WebM, VP9 superframes, and Annex B access units |
| `tensix_video/decoder.py` | ours |  | 117 | 2 | buffer allocation, kernel dispatch, and display output |
| `tensix_video/encoder.py` | ours |  | 130 | 5 | encoder buffer allocation, reference swap, kernel dispatch, and Annex B output |
| `tensix_video/lane_math.py` | ours |  | 24 | 1 | integer prediction and filter expressions |
| `tensix_video/sfpu.py` | ours |  | 85 | 3 | vector instruction assembly |
| `tensix_video/y4m.py` | ours |  | 23 | 2 | progressive 8-bit 4:2:0 YUV4MPEG2 reader |
| `tests/conftest.py` | ours |  | 22 | 3 | simulator fixture and conformance suite selection |
| `tests/fixtures.cpp` | ours |  | 97 | 1 | host checks for intra/inter prediction, search, deblocking, and Annex B escaping |
| `tests/inspect_stream.cpp` | ours |  | 55 | 2 | Baseline I and P syntax inspection using the repository H.264 parser |
| `tests/native_model.cpp` | ours |  | 147 | 3 | host reference encoder driver for I and P GOPs |
| `tests/proof.py` | ours |  | 137 | 3 | Foreman CIF host, x264 comparison, and simulator checks |
| `tests/repository_decoder.cpp` | ours |  | 46 | 3 | host harness for the repository H.264 decoder |
| `tests/repository_decoder_inputs.py` | ours |  | 23 | 1 | lane code and access unit preparation for the host decoder |
| `tests/test_conformance.py` | ours |  | 36 | 1 | display dimensions and I420 frame comparisons |
| `tests/test_e1.py` | ours |  | 38 | 3 | H.264 encoder host and simulator tests |
| `tests/test_e2.py` | ours |  | 126 | 3 | H.264 Baseline P picture host and simulator tests |

On 2026-12-05, "Lines compared" counted lines of 30 or more characters after trimming and collapsing whitespace, and "Lines in tt-metal" counted how many of those lines appeared as a whitespace-normalized line anywhere in the text files of `tenstorrent/tt-metal` at tag `v0.81.1`, skipping `.git`, symbolic links, and binary files and including duplicates in both counts.
