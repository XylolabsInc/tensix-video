# Origins

## Classes

- **ours** identifies files written for this repository.
- **ours, tables from the specification** identifies files written for this repository with constant tables transcribed from the codec specification in the Source column.
- **copied** identifies files from the Xylolabs repository `tensix-bfp-gptq` reproduced byte for byte under the same Apache-2.0 license.

Except for the copied lockup files, no file follows or is adapted from a file of another project.

## Files

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---:|---:|---|
| `ORIGINS.md` | ours |  | 49 | 0 | file classes and line counts |
| `README.md` | ours |  | 63 | 3 | documentation |
| `assets/xylolabs-lockup-dark.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup-dark.svg) | 1 | 0 | Dark-mode lockup |
| `assets/xylolabs-lockup.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup.svg) | 1 | 0 | Light-mode lockup |
| `kernels/__init__.py` | ours |  | 2 | 1 | reconstruction kernel package |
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
| `kernels/vp9/__init__.py` | ours |  | 2 | 1 | VP9 kernel package |
| `kernels/vp9/constants.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 8.5.2.4 and 8.6.1 | 79 | 1 | interpolation filters and 8-bit DC and AC quantizer steps |
| `kernels/vp9/programs.py` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, section 8.7.1.1 | 55 | 1 | cos64 table and inverse transform programs |
| `kernels/vp9/reader.cpp` | ours |  | 4 | 1 | VP9 kernel entry point |
| `kernels/vp9/reconstruct.hpp` | ours |  | 224 | 1 | block reconstruction, filtering, and reference refresh |
| `kernels/vp9/schedule.hpp` | ours |  | 35 | 1 | superblock prediction and transform records |
| `parsers/README.md` | ours |  | 26 | 0 | entry points, record format, validation |
| `parsers/h264/cabac_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-12 to 9-24 and 9-43 to 9-45 | 488 | 1 | CABAC context initialization, range and state tables, transcribed |
| `parsers/h264/cavlc_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-4, 9-5 and 9-7 to 9-10 | 37 | 1 | coded block pattern and CAVLC code tables, transcribed |
| `parsers/h264/h264.c` | ours |  | 700 | 6 | H.264 parser |
| `parsers/h264/h264.h` | ours |  | 29 | 1 | H.264 parser interface |
| `parsers/vp9/tables.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 10.1 to 10.5 | 422 | 1 | default probabilities, scan orders and constant tables, transcribed |
| `parsers/vp9/vp9.c` | ours |  | 596 | 1 | VP9 parser |
| `parsers/vp9/vp9.h` | ours |  | 28 | 1 | VP9 parser interface |
| `pyproject.toml` | ours |  | 12 | 2 | package metadata, kernel sources, and test configuration |
| `scripts/fetch_streams.py` | ours |  | 51 | 4 | conformance stream and reference retrieval |
| `scripts/streams.py` | ours |  | 92 | 1 | stream sets and reference digests |
| `tensix_video/__init__.py` | ours |  | 3 | 1 | Python decoder exports |
| `tensix_video/__main__.py` | ours |  | 31 | 3 | I420 and frame digest command line |
| `tensix_video/containers.py` | ours |  | 74 | 1 | IVF, WebM, VP9 superframes, and Annex B access units |
| `tensix_video/decoder.py` | ours |  | 117 | 2 | buffer allocation, kernel dispatch, and display output |
| `tensix_video/lane_math.py` | ours |  | 24 | 1 | integer prediction and filter expressions |
| `tensix_video/sfpu.py` | ours |  | 85 | 3 | vector instruction assembly |
| `tests/conftest.py` | ours |  | 22 | 3 | simulator fixture and conformance suite selection |
| `tests/test_conformance.py` | ours |  | 36 | 1 | display dimensions and I420 frame comparisons |

On 2026-12-05, "Lines compared" counted lines of 30 or more characters after trimming and collapsing whitespace, and "Lines in tt-metal" counted how many of those lines appeared as a whitespace-normalized line anywhere in the text files of `tenstorrent/tt-metal` at tag `v0.81.1`, skipping `.git`, symbolic links, and binary files and including duplicates in both counts.
