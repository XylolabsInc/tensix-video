<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up tensix-video with a coding agent

```sh
claude "Set up https://github.com/XylolabsInc/tensix-video by following its docs/agent-quickstart.md"
```

Start it in an empty folder. Codex and other coding agents take the same text.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Build the C library and run the tests that need no chip. Create the environment with Python 3.12. The install writes the library to `~/.local` and test streams to `streams/`. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  9 passed
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Decode one of the VP9 test streams on ttsim and check its MD5."
- "Build the FFmpeg fork with the Tensix codecs."

The smoke test uses a mock backend. Real decoding and encoding need a Blackhole chip or ttsim.

## Steps

Prerequisites:

```sh
uname -sm                                # Linux x86_64
python3.12 --version                     # Python 3.12.x: ttnn 0.81.1 has cp310 and cp312 wheels, the host tests need tomllib (3.11+)
uv --version                             # any uv; it makes the Python 3.12 environment
cc --version | head -1                   # any C11 compiler, for libtensixvideo
ffmpeg -version | head -1                # any FFmpeg; fetch_streams.py derives reference frame MD5s with it
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'
lspci -d 1e52:b140                       # needs the device: one line per Blackhole chip
cat /sys/module/tenstorrent/version      # needs the device: tenstorrent driver version (2.12.0 on the test host)
```

Install v0.2.0. There is no lockfile: `pyproject.toml` pins `ttnn==0.81.1` and leaves `pytest` open. The [codec status](../README.md#codec-status) in the README was measured with TT-NN 0.83.0.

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

# ttsim: get the library and the matching soc_descriptor.yaml from https://github.com/tenstorrent/ttsim and
# set TT_METAL_SIMULATOR_HOME to their folder
export TT_METAL_SIMULATOR="$TT_METAL_SIMULATOR_HOME/libttsim.so" \
       TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1
python -m pytest -s --streams-dir "$TENSIX_VIDEO_STREAMS"
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
```

Check `tt-smi` for other holders first: one process per chip. Kernel or parser edits must keep bit-exact MD5 parity on all eight codec implementations.

Common failures:

- `ImportError: libatomic.so.1` from `import ttnn`, or `libmpc.so.3: cannot open shared object file` when a kernel compiles → `sudo apt install libatomic1 libmpc3` (Debian and Ubuntu).
- ``You require CPython 3.14 (`cp314`), but we only found wheels for `ttnn` `` → `rm -rf .venv && uv venv --python 3.12 .venv`, then rerun `install.sh`.
- `No module named 'mock_plugin'`, then ``Assertion `ret == TENSIX_OK' failed``, in `make test` → set `TENSIX_VIDEO_PYTHONPATH="$PWD/libtensixvideo/tests"`.
- `TT_METAL_SIMULATOR must select a public ttsim library` → the pytest device fixture requires the ttsim exports above.
- `can't open file '.../worker/tensix_video_worker.py'`, then `Tensix Neo worker closed connection unexpectedly` → the library was compiled for another `PREFIX`; `make -C libtensixvideo clean`, then reinstall.
- `libtensixvideo is version3 and --enable-version3 is not specified.` → add `--enable-version3` to the FFmpeg `configure` line.
- `error while loading shared libraries: libtensixvideo.so.0` → `export LD_LIBRARY_PATH="$HOME/.local/lib"`.

Outputs: `.venv/` (editable `tensix-video`, `ttnn==0.81.1`, `pytest`); `$HOME/.local/lib/libtensixvideo.so.0.2.0`, `lib/pkgconfig/tensixvideo.pc`, `include/tensix_video.h` and `share/tensixvideo/tensix_video_worker.py`; `streams/` (coded inputs and `<name>.frames` references, one `index width height md5` line per frame); `--md5` prints one MD5 per decoded frame and `--out` writes raw I420.
