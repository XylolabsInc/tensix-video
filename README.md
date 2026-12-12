<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 Xylolabs -->
<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" height="40">
</picture>

# tensix-video

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![ttnn](https://img.shields.io/badge/ttnn-0.81.1-5B2C83)](https://github.com/tenstorrent/tt-metal/releases/tag/v0.81.1)
[![ttsim](https://img.shields.io/badge/ttsim-1.12.1-5B2C83)](https://github.com/tenstorrent/ttsim)

</div>

Video decoders and encoders running on Tenstorrent Tensix cores via TT-Metalium and TT-NN. All bitstream parsing, prediction, transforms, quantization, and loop filters run on-device; the host handles container I/O and buffer transfers only. Per-file provenance is listed in [ORIGINS.md](ORIGINS.md).

## Status

| Codec | Dir | Repo status | Works on hardware |
| --- | --- | --- | --- |
| VP9 | Dec | Included (Profile 0, streamed up to 4096x2304 and 20400x120) | Yes |
| H.264 | Dec | Included (Baseline/Main/High 8-bit 4:2:0, up to 1080p) | Yes |
| HEVC | Dec | Included (Main 8-bit 4:2:0) | Yes |
| AV1 | Dec | Included (Main 8-bit 4:2:0, L1 and DRAM-backed) | Yes |
| H.264 | Enc | Included (Baseline CAVLC and Main CABAC, qpel, rate control) | Yes |
| VP9 | Enc | Included (Profile 0, rate control) | Yes |
| HEVC | Enc | Included (Main 8-bit, rate control) | Yes |
| AV1 | Enc | Included (Main 8-bit, rate control) | Yes |

FFmpeg 9.1 integration is included via `libtensixvideo` and the `third_party/ffmpeg` submodule (`XylolabsInc/ffmpeg`).

## Quick Start

Install on x86-64 Linux (Python 3.10 or 3.12) with the SFPI toolchain unpacked under `ttnn/runtime/`:

```sh
python -m pip install '.[test]'
```

For `ttsim`, set `TT_METAL_SIMULATOR_HOME` (`libttsim.so` + matching `soc_descriptor.yaml`):

```sh
export TT_METAL_SIMULATOR="$TT_METAL_SIMULATOR_HOME/libttsim.so"
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_DISABLE_SFPLOADMACRO=1
```

## Usage

```sh
# Fetch reference streams (default, --stage, or --full) and run conformance tests
python scripts/fetch_streams.py --dir "$TENSIX_VIDEO_STREAMS"
python -m pytest -s --streams-dir "$TENSIX_VIDEO_STREAMS"

# Decode (VP9 WebM/IVF, H.264 Annex B, HEVC Annex B, AV1 IVF/WebM/OBU; --codec auto)
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
python -m tensix_video decode input.264 --md5 --out frames.i420
python -m tensix_video decode input.265 --md5 --out frames.i420
python -m tensix_video decode input.ivf --md5 --out frames.i420

# Encode (8-bit 4:2:0 Y4M -> H.264/HEVC Annex B or VP9/AV1 IVF)
python -m tensix_video encode input.y4m --codec h264 --profile main --target-bps 1000000 --gop 32 --out out.264
python -m tensix_video encode input.y4m --codec vp9  --qp 96 --gop 32 --out out.ivf
python -m tensix_video encode input.y4m --codec hevc --qp 26 --gop 32 --out out.265
python -m tensix_video encode input.y4m --codec av1  --qp 96 --gop 32 --out out.ivf
```

Python entry points: `VP9Decoder`, `VP9DecoderStreamed`, `H264Decoder`, `H264MultiCoreDecoder`, `HEVCDecoder`, `AV1Decoder`, `AV1DramDecoder`, `H264Encoder`, `H264MainEncoder`, `VP9Encoder`, `HEVCEncoder`, and `AV1Encoder` from `tensix_video`. Parser details live in [parsers/README.md](parsers/README.md).

## FFmpeg 9.1 (`libtensixvideo`)

Build `libtensixvideo` and the `third_party/ffmpeg` submodule (`--enable-libtensixvideo`):

```sh
git submodule update --init --depth 1 third_party/ffmpeg
make -C libtensixvideo PREFIX=/usr/local install
cd third_party/ffmpeg
PKG_CONFIG_PATH=/usr/local/lib/pkgconfig ./configure --enable-libtensixvideo
make -j"$(nproc)" && make install
ffmpeg -hide_banner -codecs | grep libtensix
```

```sh
# Decode (VP9, H.264, HEVC, AV1)
ffmpeg -c:v libtensix_vp9  -i in.webm -f null -
ffmpeg -c:v libtensix_h264 -i in.mp4  -f null -
ffmpeg -c:v libtensix_hevc -i in.mkv  -f null -
ffmpeg -c:v libtensix_av1  -i in.ivf  -f null -

# Encode (MP4 / WebM / MKV / MPEG-TS / IVF / Annex B)
ffmpeg -i input.y4m -c:v libtensix_h264 -b:v 1M out.mp4
ffmpeg -i input.y4m -c:v libtensix_vp9  -b:v 1M out.webm
ffmpeg -i input.y4m -c:v libtensix_hevc -qp 26  out.mp4
ffmpeg -i input.y4m -c:v libtensix_av1  -qp 96  out.mkv
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (`third_party/ffmpeg` follows upstream FFmpeg LGPL/GPL licensing).
