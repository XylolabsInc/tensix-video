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

Video decoders and encoders running on Tenstorrent Tensix cores via TT-Metalium and TT-NN. All bitstream parsing, prediction, transforms, quantization, and loop filters run on-device; the host handles container I/O and buffer transfers only.

## Performance - Tensix Neo

| Codec | Dir | Repo status | Hardware status | FPS | ms/f | W | J/f | Host CPU % |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| VP9 | Dec | Included | Pass | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| H.264 | Dec | Included | Pass | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| HEVC | Dec | Pending merge | Pass | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| AV1 | Dec | Pending merge | Pending run | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| H.264 | Enc | Included (E1-E2) | Pending run | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| VP9 | Enc | Pending merge | Pending run | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| HEVC | Enc | Pending merge | Pending run | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |
| AV1 | Enc | Pending merge | Pending run | pending timed run | pending timed run | pending timed run | pending timed run | pending timed run |

Throughput, board power, energy per frame, and host CPU % are filled only from timed hardware runs on Tensix Neo. FFmpeg 9.1 integration is included via `libtensixvideo` and the `third_party/ffmpeg` submodule (`XylolabsInc/ffmpeg`).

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
# Fetch reference streams and run tests
python scripts/fetch_streams.py --dir "$TENSIX_VIDEO_STREAMS"
python -m pytest -s --streams-dir "$TENSIX_VIDEO_STREAMS"

# Decode (VP9 WebM/IVF, H.264 Annex B)
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420

# Encode (8-bit 4:2:0 Y4M -> H.264 Annex B)
python -m tensix_video encode input.y4m --qp 26 --gop 32 --out output.264
```

Python entry points: `VP9Decoder`, `H264Decoder`, and `H264Encoder` from `tensix_video`. Parser interface details live in [parsers/README.md](parsers/README.md).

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
ffmpeg -i input.y4m -c:v libtensix_h264 -b:v 678k out.mp4
ffmpeg -i input.y4m -c:v libtensix_vp9  -b:v 598k out.webm
ffmpeg -i input.y4m -c:v libtensix_hevc -qp 26    out.mp4
ffmpeg -i input.y4m -c:v libtensix_av1  -qp 96    out.mkv
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (`third_party/ffmpeg` follows upstream FFmpeg LGPL/GPL licensing).
