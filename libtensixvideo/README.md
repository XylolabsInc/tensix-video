<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->
# libtensixvideo (v0.2.0)

C11 host bridge (`libtensixvideo.so.0.2.0`) connecting FFmpeg 9.1 `libavcodec` and standalone C/C++ tools to Tensix Neo video decoders and encoders (`vp9`, `h264`, `hevc`, `av1`).

- Zero host codec math: host handles option validation, NV12/I420 plane repack, global header exchange, and binary IPC framing (`TXV2`).
- Supports `YUV420P` and `NV12`, `CQP`/`CRF`/`CBR`/`VBR` rate control options, presets/tunes/profiles/levels, global headers (`avcC`/`hvcC`/`av1C`), forced keyframes, metadata propagation, and `flush()`.

## Build and Test

```sh
make
make test
make PREFIX=/usr/local install
```
