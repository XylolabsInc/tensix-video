<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `tensix-video`.

## Repository map

- `tensix_video/`: Python CLI (`python -m tensix_video decode|encode`) and codec driver classes (`VP9*`, `H264*`, `HEVC*`, `AV1*`).
- `kernels/`: Tensix RISC-V / SFPU C/C++ device kernels for VP9, H.264, HEVC, and AV1 decode and encode.
- `parsers/`: C/C++ bitstream parsers (`parsers/vp9/`, `parsers/h264/`).
- `libtensixvideo/`: C shared library (`libtensixvideo.so`), `tensixvideo.pc`, worker bridge, and `tests/test_api.c`.
- `third_party/ffmpeg/`: FFmpeg 9.1 submodule (`XylolabsInc/ffmpeg`, branch `n9.1-tensix`) integrating `libtensix_*` codecs.
- `scripts/`: `install.sh`, `fetch_streams.py`, and `streams.py` (conformance test stream manifests).
- `tests/`: pytest conformance suites across all eight decoders and encoders.

## Standard commands

```sh
uv venv --python 3.12 .venv     # ttnn 0.81.1 has cp310 and cp312 wheels only; install.sh reuses this venv
./scripts/install.sh
source .venv/bin/activate
python scripts/fetch_streams.py --dir /tmp/tensix-video-streams
python -m pytest -s --streams-dir /tmp/tensix-video-streams   # the device fixture requires TT_METAL_SIMULATOR (ttsim)
TENSIX_VIDEO_PYTHONPATH="$PWD/libtensixvideo/tests" make -C libtensixvideo test
```

## Operational rules

- Verify bit-exact MD5 conformance against the reference streams on every decoder or encoder kernel change.
- Run one process per Tenstorrent chip; inspect active holders (`tt-smi`) before running hardware tests.
- Keep `third_party/ffmpeg` submodule commits synced immediately after pushing `XylolabsInc/ffmpeg`.
- Preserve license boundaries: repository code is Apache-2.0 (`LICENSE`), except for the five LGPL-2.1-or-later table files listed in `NOTICE` and the VP9 tables from libvpx (BSD-3-Clause, `NOTICE`), while `third_party/ffmpeg` carries upstream FFmpeg LGPL/GPL licensing (`COPYING.LGPLv2.1`).
- Keep commits GPG-signed (`git commit -S`) and retain the Tenstorrent trademark notice in `README.md`.
