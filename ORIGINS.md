# Origins

## Classes

- **ours**: written for this repository.
- **ours, tables from the specification**: written for this repository; its constant tables are transcribed from the
  named codec specification, which the "Source" column cites.
- **copied** identifies files from the Xylolabs repository `tensix-bfp-gptq` reproduced byte for byte
  under the same Apache-2.0 license.

The parsers were written from the VP9 Bitstream and Decoding Process Specification v0.7 and ITU-T H.264.
Their output was compared with the reference decoders libvpx and FFmpeg.

## Files

One row per tracked file, except `LICENSE` (the text of the Apache License, Version 2.0), `NOTICE` and this file.
"Lines compared" counts the lines of 30 or more characters (whitespace-normalized), duplicates included.

| File | Class | Source | Lines compared | Notes |
|---|---|---|---|---|
| `README.md` | ours |  | 19 | documentation |
| `assets/xylolabs-lockup-dark.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup-dark.svg) | 1 | Dark-mode lockup |
| `assets/xylolabs-lockup.svg` | copied | [Xylolabs tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq/blob/main/assets/xylolabs-lockup.svg) | 1 | Light-mode lockup |
| `parsers/README.md` | ours |  | 26 | entry points, record format, validation |
| `parsers/h264/cabac_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-12 to 9-24 and 9-43 to 9-45 | 485 | CABAC context initialization, range and state tables, transcribed |
| `parsers/h264/cavlc_tables.inc` | ours, tables from the specification | ITU-T H.264 (06/2026), Tables 9-4, 9-5 and 9-7 to 9-10 | 37 | coded block pattern and CAVLC code tables, transcribed |
| `parsers/h264/h264.c` | ours |  | 642 | H.264 parser |
| `parsers/h264/h264.h` | ours |  | 25 | H.264 parser interface |
| `parsers/vp9/tables.inc` | ours, tables from the specification | VP9 Bitstream and Decoding Process Specification v0.7, sections 10.1 to 10.5 | 419 | default probabilities, scan orders and constant tables, transcribed |
| `parsers/vp9/vp9.c` | ours |  | 573 | VP9 parser |
| `parsers/vp9/vp9.h` | ours |  | 28 | VP9 parser interface |
