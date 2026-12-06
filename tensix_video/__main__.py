# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

import argparse
import hashlib
import os
import sys
from contextlib import ExitStack
from itertools import chain, islice
from pathlib import Path

from . import H264Decoder, H264Encoder, VP9Decoder
from .containers import stream_units
from .y4m import frames, read_header


def _decode(parser, args, *, redirect_runtime_output):
    if not (args.md5 or args.out):
        parser.error("decode requires --md5 or --out")
    if args.out and args.out.resolve() == args.file.resolve():
        parser.error("input and output must have different paths")
    data = args.file.read_bytes()
    codec, units = stream_units(data)
    maximum = max((len(unit) for unit in units), default=0)
    if not maximum:
        parser.error("input contains no coded units")
    _, units = stream_units(data)
    options = {"max_width": args.max_width, "max_height": args.max_height} if codec == "vp9" else {
        "max_mbs": args.max_mbs
    }
    with ExitStack() as stack:
        hashes = sys.stdout
        if redirect_runtime_output:
            # Native simulator diagnostics continue through process shutdown.
            sys.stdout.flush()
            hashes = stack.enter_context(os.fdopen(os.dup(1), "w", encoding="ascii"))
            os.dup2(2, 1)
        decoder = stack.enter_context((VP9Decoder if codec == "vp9" else H264Decoder)(max_input=maximum, **options))
        output = stack.enter_context(args.out.open("wb")) if args.out else None
        for frame in decoder.decode(units):
            if args.md5:
                print(hashlib.md5(frame.i420).hexdigest(), file=hashes, flush=True)
            if output:
                output.write(frame.i420)


def _encode(parser, args):
    paths = [path.resolve() for path in (args.input, args.out, args.recon) if path is not None]
    if len(paths) != len(set(paths)):
        parser.error("input, output, and reconstruction must have distinct paths")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.gop < 1:
        parser.error("--gop must be positive")
    with ExitStack() as stack:
        src = stack.enter_context(args.input.open("rb"))
        try:
            fmt = read_header(src)
            raw_frames = islice(frames(src, fmt), args.frames)
            first = next(raw_frames, None)
            if first is None:
                parser.error("input contains no frames")
            encoder = stack.enter_context(H264Encoder(fmt.width, fmt.height, qp=args.qp,
                                                      gop=args.gop,
                                                      fps=(fmt.fps_num, fmt.fps_den),
                                                      reconstruction=args.recon is not None))
            dst = stack.enter_context(args.out.open("wb"))
            recon = stack.enter_context(args.recon.open("wb")) if args.recon else None
            for i420 in chain([first], raw_frames):
                encoded = encoder.encode(i420)
                dst.write(encoded.annex_b)
                dst.flush()
                if recon:
                    recon.write(encoded.reconstruction)
        except ValueError as exc:
            parser.error(str(exc))


def main(argv=None, *, redirect_runtime_output=False):
    parser = argparse.ArgumentParser(prog="python -m tensix_video")
    subs = parser.add_subparsers(dest="command", required=True)
    decode = subs.add_parser("decode")
    decode.add_argument("file", type=Path)
    decode.add_argument("--md5", action="store_true")
    decode.add_argument("--out", type=Path)
    decode.add_argument("--max-mbs", type=int, default=396, metavar="N",
                        help="H.264 coded macroblock capacity (1 through 1200)")
    decode.add_argument("--max-width", type=int, default=352, help="VP9 coded width capacity")
    decode.add_argument("--max-height", type=int, default=288, help="VP9 coded height capacity")
    encode = subs.add_parser("encode")
    encode.add_argument("input", type=Path)
    encode.add_argument("--qp", type=int, required=True)
    encode.add_argument("--gop", type=int, default=32, help="closed GOP length")
    encode.add_argument("--out", type=Path, required=True)
    encode.add_argument("--frames", type=int)
    encode.add_argument("--recon", type=Path, help="write visible I420 reconstruction")
    args = parser.parse_args(argv)
    if args.command == "decode":
        _decode(parser, args, redirect_runtime_output=redirect_runtime_output)
    else:
        _encode(parser, args)


if __name__ == "__main__":
    main(redirect_runtime_output=True)
