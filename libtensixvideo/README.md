<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->
# libtensixvideo (v0.2.0)

C11 host bridge (`libtensixvideo.so.0.2.0`) connecting FFmpeg 9.1 `libavcodec` and standalone C/C++ tools to Tensix Neo video decoders and encoders (`vp9`, `h264`, `hevc`, `av1`).

- Zero host codec math: host handles option validation, NV12/I420 plane repack, global header exchange, and binary IPC framing (`TXV2`).
- Supports `YUV420P` and `NV12`, `CQP`/`CRF`/`CBR`/`VBR` rate control options, presets/tunes/profiles/levels, global headers (`avcC`/`hvcC`/`av1C`), forced keyframes, metadata propagation, and `flush()`.

## Build and Test

```sh
make PREFIX="$HOME/.local" install
TENSIX_VIDEO_PYTHONPATH="$PWD/tests" make PREFIX="$HOME/.local" test
# libtensixvideo C11 API v0.2.0 comprehensive test suite PASSED
```

`make test` runs the C API against the mock backend in `tests/mock_plugin.py`, which the worker imports through `TENSIX_VIDEO_PYTHONPATH`. The library records `$PREFIX/share/tensixvideo/tensix_video_worker.py` as its worker path when it is compiled, and `make install` does not recompile it, so pass the same `PREFIX` to every `make` call or run `make clean` after changing it.
