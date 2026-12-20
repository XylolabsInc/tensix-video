<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-video</h1>

<p align="center"><b>Video decoders and encoders running on Tenstorrent Tensix cores</b></p>

<p align="center">
  <a href="parsers/README.md">Parsers</a> ·
  <a href="libtensixvideo/README.md">libtensixvideo (FFmpeg 9.1)</a>
</p>

Runs VP9, H.264, HEVC, and AV1 decode and encode on Tenstorrent Tensix cores via TT-Metalium and TT-NN (`ttnn` 0.83.0 on Blackhole p300c / `ttsim` 1.12.1). Bitstream parsing, prediction, transforms, quantization, and loop filters run on device; the host handles container I/O and buffer transfers only.

## Codec status

All eight decoders and encoders pass bit-exact checks on Tenstorrent Blackhole p300c (`11x10` Tensix grid, TT-NN 0.83.0).

| Codec | Decode | Encode | Hardware |
|---|---|---|---|
| VP9 | Profile 0 (streamed up to 4096x2304 and 20400x120) | Profile 0, rate control | Yes |
| H.264 | Baseline/Main/High 8-bit 4:2:0, up to 1080p | Baseline CAVLC, Main CABAC, qpel, rate control | Yes |
| HEVC | Main 8-bit 4:2:0 | Main 8-bit, rate control | Yes |
| AV1 | Main 8-bit 4:2:0, L1 and DRAM-backed | Main 8-bit, rate control | Yes |

## Install and quick start

Linux x86_64, Python 3.10 or 3.12, with SFPI unpacked under `ttnn/runtime/`:

```sh
python -m pip install '.[test]'

# Optional ttsim setup (requires libttsim.so + matching soc_descriptor.yaml in TT_METAL_SIMULATOR_HOME)
export TT_METAL_SIMULATOR="$TT_METAL_SIMULATOR_HOME/libttsim.so" \
       TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1

# Conformance streams and tests
python scripts/fetch_streams.py --dir "$TENSIX_VIDEO_STREAMS"
python -m pytest -s --streams-dir "$TENSIX_VIDEO_STREAMS"

# Decode (VP9 WebM/IVF, H.264/HEVC Annex B, AV1 IVF/WebM/OBU; --codec auto)
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
python -m tensix_video decode input.264 --md5 --out frames.i420   # also .265, .ivf

# Encode (8-bit 4:2:0 Y4M -> H.264/HEVC Annex B or VP9/AV1 IVF)
python -m tensix_video encode input.y4m --codec h264 --profile main --target-bps 1000000 --gop 32 --out out.264
python -m tensix_video encode input.y4m --codec vp9  --qp 96 --gop 32 --out out.ivf
python -m tensix_video encode input.y4m --codec hevc --qp 26 --gop 32 --out out.265
python -m tensix_video encode input.y4m --codec av1  --qp 96 --gop 32 --out out.ivf
```

Python classes in `tensix_video`: `VP9Decoder`, `VP9DecoderStreamed`, `H264Decoder`, `H264MultiCoreDecoder`, `HEVCDecoder`, `AV1Decoder`, `AV1DramDecoder`, `H264Encoder`, `H264MainEncoder`, `VP9Encoder`, `HEVCEncoder`, and `AV1Encoder`.

## FFmpeg 9.1 (`libtensixvideo`)

Build `libtensixvideo` and the `third_party/ffmpeg` submodule (`XylolabsInc/ffmpeg`):

```sh
git submodule update --init --depth 1 third_party/ffmpeg
make -C libtensixvideo PREFIX=/usr/local install
(cd third_party/ffmpeg && PKG_CONFIG_PATH=/usr/local/lib/pkgconfig ./configure --enable-libtensixvideo && make -j"$(nproc)" && make install)
ffmpeg -hide_banner -codecs | grep libtensix

# Decode / encode examples (codecs: libtensix_vp9, libtensix_h264, libtensix_hevc, libtensix_av1)
ffmpeg -c:v libtensix_h264 -i in.mp4 -f null -
ffmpeg -i input.y4m -c:v libtensix_h264 -b:v 1M out.mp4
ffmpeg -i input.y4m -c:v libtensix_hevc -qp 26 out.mp4
ffmpeg -i input.y4m -c:v libtensix_av1  -qp 96 out.mkv
```

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. `third_party/ffmpeg` follows upstream FFmpeg LGPL/GPL licensing.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
