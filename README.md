# tensix-video

Video decoders for Tenstorrent Tensix: VP9 profile 0 and H.264 (Baseline, Main, High; progressive, 8-bit 4:2:0).

## Contents

| Path | What |
| --- | --- |
| [`parsers/vp9`](parsers/vp9) | VP9 bitstream parser in freestanding C99 |
| [`parsers/h264`](parsers/h264) | H.264 bitstream parser in freestanding C99: Annex B, CAVLC and CABAC |
| [`parsers/README.md`](parsers/README.md) | Entry points, the record format, validation |

The parsers use no libc, no heap and no floating point, and keep all state in a caller-owned structure. The reconstruction kernels for TT-Metalium are added next.

## Build

```sh
cc -std=c99 -O2 -Wall -Wextra -c parsers/vp9/vp9.c -o vp9.o
cc -std=c99 -O2 -Wall -Wextra -c parsers/h264/h264.c -o h264.o
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
