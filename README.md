<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-video</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-C-007ec6" alt="Language C">
  <a href="https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="#quickstart-for-humans"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Decode and encode VP9, H.264, HEVC, and AV1 on Tenstorrent Tensix. After [installing the package and fetching the test streams](#quickstart-for-humans), decode the VP9 sample.

```sh
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
```

All [eight codec implementations](#codec-status) passed bit-exact checks on Blackhole p300c using TT-NN 0.83.0.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## Quickstart for humans

These steps are for Ubuntu on x86-64. They install the package with [uv](https://docs.astral.sh/uv/), build the C library `libtensixvideo` and test the library against a stand-in for the codecs, so you need no chip:

```sh
sudo apt install -y build-essential curl ffmpeg git
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/tensix-video.git
cd tensix-video
uv venv --python 3.12 .venv
./scripts/install.sh --with-lib --prefix "$HOME/.local"
source .venv/bin/activate
TENSIX_VIDEO_PYTHONPATH="$PWD/libtensixvideo/tests" make -s -C libtensixvideo test
```

```text
libtensixvideo C11 API v0.2.0 comprehensive test suite PASSED
```

To decode a real clip you need a Blackhole chip, Tenstorrent's driver and firmware ([tt-installer](https://github.com/tenstorrent/tt-installer)) and Tenstorrent's kernel compiler (SFPI), which the `ttnn` package leaves out:

```sh
sudo apt install -y libatomic1 libmpc3 xz-utils
TTNN=.venv/lib/python3.12/site-packages/ttnn
ver=$(sed -n "s/^sfpi_version='\(.*\)'$/\1/p" $TTNN/tt_metal/sfpi-version)
sha=$(sed -n "s/^sfpi_x86_64_debian_txz_hash='\(.*\)'$/\1/p" $TTNN/tt_metal/sfpi-version)
curl -fsSLo sfpi.txz "https://github.com/tenstorrent/sfpi/releases/download/$ver/sfpi_${ver}_x86_64_debian.txz"
echo "$sha  sfpi.txz" | sha256sum -c   # sfpi.txz: OK
tar -xJf sfpi.txz -C $TTNN/runtime

python scripts/fetch_streams.py --dir "$PWD/streams"
export TENSIX_VIDEO_STREAMS="$PWD/streams"
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
```

[Decode and encode](#decode-and-encode) covers the other formats, and [docs/parsers.md](docs/parsers.md) describes the bitstream parsers.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-video for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
9 passed
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

## Codec status

All eight decoders and encoders pass bit-exact checks on Tenstorrent Blackhole p300c (`11x10` Tensix grid, TT-NN 0.83.0).

| Codec | Decode | Encode | Hardware |
|---|---|---|---|
| VP9 | Profile 0 (streamed up to 4096x2304 and 20400x120) | Profile 0, rate control | Yes |
| H.264 | Baseline/Main/High 8-bit 4:2:0, up to 1080p | Baseline CAVLC, Main CABAC, qpel, rate control | Yes |
| HEVC | Main 8-bit 4:2:0 | Main 8-bit, rate control | Yes |
| AV1 | Main 8-bit 4:2:0, L1 and DRAM-backed | Main 8-bit, rate control | Yes |

## Decode and encode

Containers: VP9 WebM/IVF, H.264/HEVC Annex B, AV1 IVF/WebM/OBU (`--codec auto`). Encoders take 8-bit 4:2:0 Y4M and write H.264/HEVC Annex B or VP9/AV1 IVF.

```sh
python -m tensix_video decode input.264 --md5 --out frames.i420   # also .265, .ivf
python -m tensix_video encode input.y4m --codec h264 --profile main --target-bps 1000000 --gop 32 --out out.264
python -m tensix_video encode input.y4m --codec vp9  --qp 96 --gop 32 --out out.ivf
python -m tensix_video encode input.y4m --codec hevc --qp 26 --gop 32 --out out.265
python -m tensix_video encode input.y4m --codec av1  --qp 96 --gop 32 --out out.ivf
```

Python classes in `tensix_video`: `VP9Decoder`, `VP9DecoderStreamed`, `H264Decoder`, `H264MultiCoreDecoder`, `HEVCDecoder`, `AV1Decoder`, `AV1DramDecoder`, `H264Encoder`, `H264MainEncoder`, `VP9Encoder`, `HEVCEncoder`, and `AV1Encoder`.

## FFmpeg 9.1 (`libtensixvideo`)

Build the `third_party/ffmpeg` submodule ([XylolabsInc/ffmpeg](https://github.com/XylolabsInc/ffmpeg), branch `n9.1-tensix`) against the `libtensixvideo` that `install.sh --with-lib` put in `$HOME/.local`. FFmpeg lists libtensixvideo as a version 3 library, so `configure` needs `--enable-version3`.

```sh
git submodule update --init --depth 1 third_party/ffmpeg
(cd third_party/ffmpeg && PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig" ./configure --prefix="$HOME/.local" --enable-version3 --enable-libtensixvideo && make -j"$(nproc)" && make install)
export PATH="$HOME/.local/bin:$PATH" LD_LIBRARY_PATH="$HOME/.local/lib" TENSIX_VIDEO_PYTHON="$PWD/.venv/bin/python"
ffmpeg -hide_banner -decoders | grep libtensix
# V....D libtensix_av1        Tensix Neo AV1 decoder (libtensixvideo) (codec av1)
# V....D libtensix_h264       Tensix Neo H.264 decoder (libtensixvideo) (codec h264)
# V....D libtensix_hevc       Tensix Neo HEVC decoder (libtensixvideo) (codec hevc)
# V....D libtensix_vp9        Tensix Neo VP9 decoder (libtensixvideo) (codec vp9)
TENSIX_VIDEO_PYTHONPATH="$PWD/libtensixvideo/tests" TENSIX_VIDEO_PLUGINS="encode:h264=mock_plugin:MockEncoder" \
ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=size=64x64:rate=1 -frames:v 2 -c:v libtensix_h264 -f md5 -
# MD5=802e69f61f1ade43605c4d927e8328b8 (mock backend, no device)
```

The codecs start `tensix_video_worker.py` with `TENSIX_VIDEO_PYTHON` (default `python3`), which must import `tensix_video`. Decode and encode need the device (codecs: `libtensix_vp9`, `libtensix_h264`, `libtensix_hevc`, `libtensix_av1`):

```sh
ffmpeg -c:v libtensix_h264 -i in.mp4 -f null -
ffmpeg -i input.y4m -c:v libtensix_h264 -b:v 1M out.mp4
ffmpeg -i input.y4m -c:v libtensix_hevc -qp 26 out.mp4
ffmpeg -i input.y4m -c:v libtensix_av1  -qp 96 out.mkv
```

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. `third_party/ffmpeg` follows upstream FFmpeg LGPL/GPL licensing.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
