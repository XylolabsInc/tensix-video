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

VP9 profile 0 and progressive H.264 Baseline, Main, and High decoders and an H.264 Baseline encoder with intra and P pictures run on simulated Tenstorrent Tensix cores through the public TT-Metalium and TT-NN APIs. Both decoders take 8-bit 4:2:0 video and return I420 frames in display order. The host separates coded pictures and manages buffers. The decoder kernels parse the bitstream, predict samples, apply inverse transforms and in-loop filters, and manage reference pictures. The H.264 encoder takes progressive 8-bit 4:2:0 I420 frames and emits Baseline Annex B IDR and P access units using integer-pel motion search, P_Skip, and in-loop deblocking. See the [parser interfaces and trace format](parsers/README.md).

## Status

| Codec | Component | State in this repository | Bit-exact results | Next |
| --- | --- | --- | --- | --- |
| VP9 profile 0 | Parser | Included | 32 libvpx test vectors against libvpx 1.17.0 | Maintenance |
| VP9 profile 0 | Reconstruction kernels | Included | Blackhole `ttsim`: 132/132 displayed frames across 15 streams (13 complete); Wormhole `ttsim`: 10/10 displayed frames on 1 complete stream; against libvpx frame lists | Remaining frames of the 15 VP9 reference streams on Blackhole and Wormhole `ttsim` |
| VP9 profile 0 | Encoder | Planned | Pending | VP9 encoder after H.264 |
| H.264 progressive Baseline, Main, High | Parser | Included | 67 JVT conformance streams against FFmpeg 9.1 | Maintenance |
| H.264 progressive Baseline, Main, High | Reconstruction kernels | Included | Blackhole `ttsim`: 5/5 displayed frames across 2 streams (1 complete); Wormhole `ttsim`: 1/1 displayed frame on 1 stream; against JVT archive reference pictures | Remaining frames of the 8 H.264 reference streams on Blackhole and Wormhole `ttsim` |
| H.264 progressive Baseline, Main, High | Encoder | Included (Baseline, stages E1 and E2: intra and P pictures with integer-pel motion search) | Four Foreman CIF frames at QP 26 as one IDR and three P pictures (GOP 4): the stream decodes bit-identically with FFmpeg and with this repository's decoder, and the simulator stream is byte-identical to the host reference model | Quarter-pel refinement (E3), then CABAC and Main (E4) |

The parser comparisons cover every block record and quantized coefficient in coded order; see [validation](parsers/README.md#validation). Across both codecs, Blackhole `ttsim` matched 137 of 137 displayed frames across 17 streams (14 complete) and Wormhole `ttsim` matched 11 of 11 displayed frames across 2 streams (1 complete); see [simulator conformance](#simulator-conformance).

## Run on ttsim

Install the package and its test dependencies on x86-64 Linux with CPython 3.10 or 3.12.

```sh
python -m pip install '.[test]'
```

The TT-NN 0.81.1 wheel records the SFPI 7.89.0 toolchain release and archive hashes in `ttnn/tt_metal/sfpi-version`. Unpack the Linux toolchain into the installed wheel's `ttnn/runtime/` directory so it contains `sfpi/compiler/bin/riscv-tt-elf-g++`.

Use the single-chip library from the `tenstorrent/ttsim` v1.12.1 release and its matching SoC descriptor from `tt_metal/soc_descriptors` in tt-metal v0.81.1. Set `TT_METAL_SIMULATOR_HOME` to the directory containing the library as `libttsim.so` and the descriptor as `soc_descriptor.yaml`. Pair `libttsim_bh.so` with `blackhole_140_arch.yaml`, or `libttsim_wh.so` with `wormhole_b0_80_arch.yaml`.

```sh
export TT_METAL_SIMULATOR="$TT_METAL_SIMULATOR_HOME/libttsim.so"
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_DISABLE_SFPLOADMACRO=1
```

## Streams and tests

Set `TENSIX_VIDEO_STREAMS` to a directory for the coded streams and their reference frame lists. Run the fetcher and tests from the checkout. The default suite decodes two complete VP9 streams (8×8 and 8×10) and the first IDR picture of H.264 stream `ba1-d`.

```sh
python scripts/fetch_streams.py --dir "$TENSIX_VIDEO_STREAMS"
python -m pytest -s --streams-dir "$TENSIX_VIDEO_STREAMS"
```

Add `--full` to both commands for all 23 streams, or pass `--stream NAME` to each to select one. The fetcher verifies SHA-256 digests of the coded inputs and reference data. The tests compare each displayed frame's dimensions and I420 MD5 with the libvpx frame list or the JVT archive's reference pictures. After fetching the full set, use `python -m pytest -s --stage h264-high-idr` for the first High-profile IDR or `--stage h264-pb-small` for the first three pictures of `caba3-b`. Host tests for the H.264 encoder run with `pytest`; set `TENSIX_VIDEO_DEVICE_TEST=1` to include its simulator test.

## Decode a stream

The command line accepts VP9 in WebM or IVF and H.264 in Annex B. Use `--md5` for one digest per displayed frame and `--out` for the concatenated Y, Cb, and Cr planes. Either option also works on its own.

```sh
python -m tensix_video decode "$TENSIX_VIDEO_STREAMS/vp90-2-02-size-08x08.webm" --md5 --out frames.i420
```

In Python, use one decoder per stream. `decode` takes coded units, yields displayed frames, and drains pending pictures at end of input. For incremental input, use `submit` for each unit and `drain` at end of stream.

```python
import os
from pathlib import Path

from tensix_video import VP9Decoder
from tensix_video.containers import stream_units

stream = Path(os.environ["TENSIX_VIDEO_STREAMS"]) / "vp90-2-02-size-08x08.webm"
_, units = stream_units(stream.read_bytes())
with VP9Decoder(max_width=8, max_height=8) as decoder:
    for frame in decoder.decode(units):
        print(frame.width, frame.height, len(frame.i420))
```

`H264Decoder` accepts Annex B access units with the same output interface. The H.264 kernel accepts `max_mbs` from 1 to 1,200 macroblocks per coded picture and defaults to 396. VP9 accepts `max_width` and `max_height` up to 352×288 pixels. Both classes accept `max_input` in bytes.

## Encoding

The command line reads progressive 8-bit 4:2:0 YUV4MPEG2 (`.y4m`) input and writes an H.264 Baseline Annex B stream. Pass `--gop N` to set the GOP length (default 32; 1 gives intra-only), `--frames N` to limit the frame count, and `--recon PATH` to write the visible I420 reconstruction.

```sh
python -m tensix_video encode input.y4m --qp 26 --gop 32 --out output.264
```

In Python, `H264Encoder` accepts even dimensions up to 1280×720, integer QP values from 0 through 51, and `gop` for the GOP length (default 32; 1 gives intra-only). Each call to `encode` takes one packed I420 frame and returns an `EncodedFrame` with `annex_b`, `level_idc`, and optional `reconstruction` when `reconstruction=True`.

```python
from pathlib import Path

from tensix_video import H264Encoder
from tensix_video.y4m import frames, read_header

with Path("input.y4m").open("rb") as src:
    fmt = read_header(src)
    with H264Encoder(fmt.width, fmt.height, qp=26, fps=(fmt.fps_num, fmt.fps_den), gop=32) as encoder:
        with Path("output.264").open("wb") as dst:
            for i420 in frames(src, fmt):
                dst.write(encoder.encode(i420).annex_b)
```

## Simulator conformance

Blackhole ttsim matched 137 of 137 displayed frames across 17 streams (14 complete). Wormhole ttsim matched 11 of 11 displayed frames across 2 streams (1 complete).

For Wormhole `vp90-2-02-size-08x08` and Blackhole `vp90-2-02-size-66x66`, the CLI digest list and the per-frame MD5 of the written I420 file both matched the reference.

The 23 reference streams contain 290 displayed frames. Each result gives matching frames / frames compared. Each display index counts once per simulator target. A zero denominator means no frame was compared.

| Stream | Reference frames | Blackhole equal / compared | Wormhole equal / compared |
| --- | ---: | ---: | ---: |
| `vp90-2-02-size-08x08` | 10 | 10/10 | 10/10 |
| `vp90-2-02-size-08x10` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-10x08` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-16x16` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-18x18` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-32x32` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-34x34` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-34x64` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-34x66` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-64x64` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-64x66` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-66x66` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-130x132` | 10 | 10/10 | 0/0 |
| `vp90-2-02-size-351x287` | 10 | 1/1 | 0/0 |
| `vp90-2-02-size-352x287` | 10 | 1/1 | 0/0 |
| `ba1-d` | 17 | 1/1 | 1/1 |
| `basqp1-c` | 4 | 4/4 | 0/0 |
| `ba2-d` | 17 | 0/0 | 0/0 |
| `caba3-b` | 33 | 0/0 | 0/0 |
| `canl3-b` | 17 | 0/0 | 0/0 |
| `caba2-b` | 17 | 0/0 | 0/0 |
| `hcafr1-c` | 10 | 0/0 | 0/0 |
| `cabastbr3-b` | 25 | 0/0 | 0/0 |

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
