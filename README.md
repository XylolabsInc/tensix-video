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

## Performance - Tensix Neo (20-core, 650 MHz)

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

Throughput, board power, energy per frame, and host CPU % are filled only from timed hardware runs on Tensix Neo (20-core, 650 MHz). FFmpeg integration (`libtensixvideo` + `third_party/ffmpeg` submodule) merges once all codecs clear hardware verification.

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

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
