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
  <a href="#quickstart-for-agents"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Decode and encode VP9, H.264, HEVC, and AV1 on Tenstorrent Tensix. After [installing the package and fetching the test streams](#quickstart-for-agents), decode the VP9 sample.

```sh
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
```

All [eight codec implementations](#codec-status) passed bit-exact checks on Blackhole p300c using TT-NN 0.83.0.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-video for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names: build the C library and run the tests that need no chip. Note: create the environment with Python 3.12.
4. Run the smoke test. It should end with:
   9 passed
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Decode one of the VP9 test streams on ttsim and check its MD5."
- "Build the FFmpeg fork with the Tensix codecs."

The smoke test uses a mock backend. Real decoding and encoding need a Blackhole chip or ttsim, and the agent asks before it opens a chip. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Codec status

All eight decoders and encoders pass bit-exact checks on Tenstorrent Blackhole p300c (`11x10` Tensix grid, TT-NN 0.83.0).

| Codec | Decode | Encode | Hardware |
|---|---|---|---|
| VP9 | Profile 0 (streamed up to 4096x2304 and 20400x120) | Profile 0, rate control | Yes |
| H.264 | Baseline/Main/High 8-bit 4:2:0, up to 1080p | Baseline CAVLC, Main CABAC, qpel, rate control | Yes |
| HEVC | Main 8-bit 4:2:0 | Main 8-bit, rate control | Yes |
| AV1 | Main 8-bit 4:2:0, L1 and DRAM-backed | Main 8-bit, rate control | Yes |

## Quickstart (for agents)

Prerequisites:

```sh
uname -sm                                # Linux x86_64
python3.12 --version                     # Python 3.12.x: ttnn 0.81.1 has cp310 and cp312 wheels, the host tests need tomllib (3.11+)
uv --version                             # optional; install.sh falls back to python3 -m venv
cc --version | head -1                   # any C11 compiler, for libtensixvideo
ffmpeg -version | head -1                # any FFmpeg; fetch_streams.py derives reference frame MD5s with it
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'
lspci -d 1e52:b140                       # needs the device: one line per Blackhole chip
cat /sys/module/tenstorrent/version      # needs the device: tenstorrent driver version (2.12.0 on the test host)
```

Install v0.2.0. There is no lockfile: `pyproject.toml` pins `ttnn==0.81.1` and leaves `pytest` open. The codec status above was measured with TT-NN 0.83.0.

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/tensix-video.git && cd tensix-video
uv venv --python 3.12 .venv              # install.sh reuses .venv; its own uv venv picks the newest Python
./scripts/install.sh --with-lib --prefix "$HOME/.local" --fetch-streams "$PWD/streams"
source .venv/bin/activate
export TENSIX_VIDEO_STREAMS="$PWD/streams"
```

`install.sh --with-lib` compiles and installs `libtensixvideo` with the same `--prefix`. The library records `$PREFIX/share/tensixvideo/tensix_video_worker.py` when it is compiled and `make install` does not recompile it, so a manual build passes the same `PREFIX` to `make` and `make install`, or runs `make -C libtensixvideo clean` in between.

Smoke test, no device (the C API test talks to `libtensixvideo/tests/mock_plugin.py` through the worker):

```sh
TENSIX_VIDEO_PYTHONPATH="$PWD/libtensixvideo/tests" make -s -C libtensixvideo test
# libtensixvideo C11 API v0.2.0 comprehensive test suite PASSED
python -m pytest -q tests/test_cli_and_containers.py | tail -1 | cut -d' ' -f1,2
# 9 passed
```

Needs the device or ttsim. Kernels build with SFPI, which the wheel names in `ttnn/tt_metal/sfpi-version` but does not ship; unpack it under `ttnn/runtime/`:

```sh
TTNN=.venv/lib/python3.12/site-packages/ttnn
ver=$(sed -n "s/^sfpi_version='\(.*\)'$/\1/p" $TTNN/tt_metal/sfpi-version)
sha=$(sed -n "s/^sfpi_x86_64_debian_txz_hash='\(.*\)'$/\1/p" $TTNN/tt_metal/sfpi-version)
curl -fsSLo sfpi.txz "https://github.com/tenstorrent/sfpi/releases/download/$ver/sfpi_${ver}_x86_64_debian.txz"
echo "$sha  sfpi.txz" | sha256sum -c     # sfpi.txz: OK
tar -xJf sfpi.txz -C $TTNN/runtime

# ttsim (libttsim.so and a matching soc_descriptor.yaml in TT_METAL_SIMULATOR_HOME)
export TT_METAL_SIMULATOR="$TT_METAL_SIMULATOR_HOME/libttsim.so" \
       TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1
python -m pytest -s --streams-dir "$TENSIX_VIDEO_STREAMS"
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
```

Check `tt-smi` for other holders first: one process per chip. Kernel or parser edits must keep bit-exact MD5 parity on all eight codec implementations.

Common failures:

- ``You require CPython 3.14 (`cp314`), but we only found wheels for `ttnn` `` → `rm -rf .venv && uv venv --python 3.12 .venv`, then rerun `install.sh`.
- `No module named 'mock_plugin'`, then ``Assertion `ret == TENSIX_OK' failed``, in `make test` → set `TENSIX_VIDEO_PYTHONPATH="$PWD/libtensixvideo/tests"`.
- `TT_METAL_SIMULATOR must select a public ttsim library` → the pytest device fixture requires the ttsim exports above.
- `can't open file '.../worker/tensix_video_worker.py'`, then `Tensix Neo worker closed connection unexpectedly` → the library was compiled for another `PREFIX`; `make -C libtensixvideo clean`, then reinstall.
- `libtensixvideo is version3 and --enable-version3 is not specified.` → add `--enable-version3` to the FFmpeg `configure` line.
- `error while loading shared libraries: libtensixvideo.so.0` → `export LD_LIBRARY_PATH="$HOME/.local/lib"`.

Outputs: `.venv/` (editable `tensix-video`, `ttnn==0.81.1`, `pytest`); `$HOME/.local/lib/libtensixvideo.so.0.2.0`, `lib/pkgconfig/tensixvideo.pc`, `include/tensix_video.h` and `share/tensixvideo/tensix_video_worker.py`; `streams/` (coded inputs and `<name>.frames` references, one `index width height md5` line per frame); `--md5` prints one MD5 per decoded frame and `--out` writes raw I420.

### Slow start (for humans)

tensix-video runs VP9, H.264, HEVC and AV1 decoders and encoders as Tensix kernels driven from Python through TT-NN. `libtensixvideo` is a small C library that lets FFmpeg call those codecs through a Python worker process.

1. Clone the repo and create a Python 3.12 virtual environment; `ttnn` has no wheels for newer Pythons.
2. `scripts/install.sh` installs the package with `ttnn` and `pytest`, builds and installs `libtensixvideo` with `--with-lib`, and downloads the conformance streams with `--fetch-streams`.
3. `make -C libtensixvideo test` checks the C API against a mock backend, so it runs without a chip.
4. Decoding and the conformance suite need a Blackhole chip or ttsim, plus SFPI under `ttnn/runtime/`.

The [repository map](AGENTS.md) lists the source directories, and [docs/parsers.md](docs/parsers.md) documents the bitstream parsers.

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
