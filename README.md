<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" height="40">
</picture>

# tensix-video

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![ttnn](https://img.shields.io/badge/ttnn-0.81.1-5B2C83)](https://github.com/tenstorrent/tt-metal/releases/tag/v0.81.1)

</div>

tensix-video targets VP9 and H.264 decoding on Tenstorrent Tensix through the public TT-Metalium and TT-NN APIs.
The freestanding C99 bitstream parsers cover VP9 profile 0 and progressive 8-bit 4:2:0 H.264 Baseline, Main, and High.

## Status

| Codec | Component | State in this repository | Bit-exact results | Next |
| --- | --- | --- | --- | --- |
| VP9 profile 0 | Parser | Included | 32 libvpx test vectors against libvpx 1.17.0 | Reconstruction kernels on `ttsim` |
| VP9 profile 0 | Reconstruction kernels | Planned | Pending | VP9 encoder after H.264 |
| H.264 progressive Baseline, Main, High | Parser | Included | 67 JVT conformance streams against FFmpeg 9.1 | Reconstruction kernels on `ttsim` |
| H.264 progressive Baseline, Main, High | Reconstruction kernels | Planned | Pending | H.264 encoder first |

The parser comparisons cover every block record and quantized coefficient in coded order. See [validation](parsers/README.md#validation).

## Build

```sh
cc -std=c99 -O2 -Wall -Wextra -c parsers/vp9/vp9.c -o vp9.o
cc -std=c99 -O2 -Wall -Wextra -c parsers/h264/h264.c -o h264.o
```

## Usage

Pass one coded frame or superframe to the [VP9 parser](parsers/vp9). Feed whole Annex B NAL units to the
[H.264 parser](parsers/h264), which handles CAVLC and CABAC. Call `h264_finish` at end of input to check the final picture.
The [parser guide](parsers/README.md) covers initialization, caller-owned state, and callback records.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
