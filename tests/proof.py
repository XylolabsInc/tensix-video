# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Run the three Foreman CIF checks in separate invocations."""

import argparse
from hashlib import file_digest, md5
from itertools import islice
import json
from math import log10
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tensix_video.y4m import frames, read_header

COUNT = 4
QP = 26
SOURCE_URL = "https://media.xiph.org/video/derf/y4m/foreman_cif.y4m"
SOURCE_SHA = "b0e3c35eff9fe1da91521a02eb9f0e3ef4bc5aec341ecef1567cd87f1711267b"


def run(args, **kwargs):
    args = list(map(str, args))
    print(shlex.join(args), flush=True)
    return subprocess.run(args, check=True, timeout=kwargs.pop("timeout", 60), **kwargs)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def hashes(path, size, count):
    data = path.read_bytes()
    require(len(data) == count * size, f"{path} contains {len(data)} bytes, expected {count * size}")
    return [md5(data[i:i + size]).hexdigest() for i in range(0, len(data), size)]


def records_equal(first, second):
    def tally(file):
        with file.open() as f:
            return sorted(f)

    a, b = tally(first), tally(second)
    if a != b:
        for index, (left, right) in enumerate(zip(a, b)):
            if left != right:
                raise RuntimeError(f"syntax record {index}: model {left.rstrip()} vs parser {right.rstrip()}")
        raise RuntimeError(f"syntax record count: model {len(a)} vs parser {len(b)}")
    print(f"Repository parser matched {len(a)} macroblock, motion, and coefficient records")


def compile_native(work, decoder):
    parser = decoder / "parsers" / "h264"
    run(["cc", "-std=c99", "-O2", "-DH264_MAX_MBS=396", "-c", parser / "h264.c",
         "-o", work / "parser.o"])
    run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         "-DH264_MAX_MBS=396", "-I", parser, ROOT / "tests/inspect_stream.cpp",
         work / "parser.o", "-o", work / "inspect"])
    run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", ROOT / "kernels/h264enc", ROOT / "tests/native_model.cpp", "-o", work / "model"])


def ffmpeg(stream, output, muxer):
    run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
         "-threads", "1", "-c:v", "h264", "-f", "h264", "-i", stream, "-map", "0:v:0",
         "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-f", muxer, "-y", output])


def decode_repository(args, stream, size, count):
    w = args.work
    reconstruction = w / "decoder.i420"
    digests = w / "decoder.md5"
    if args.run_decoder:
        with digests.open("w") as decoded:
            run([args.run_decoder, stream, reconstruction], stdout=decoded, timeout=args.decoder_timeout)
        claimed = digests.read_text().splitlines()
        require(hashes(reconstruction, size, count) == claimed, "repository decoder output does not match its digests")
        return claimed
    code = w / "decoder_lanes.hpp"
    units = w / "decoder.units"
    exe = w / "repository_decoder"
    run([sys.executable, ROOT / "tests/repository_decoder_inputs.py", args.decoder, stream, code, units])
    run(["c++", "-std=c++20", "-O2", "-fpermissive", "-DH264_MAX_MBS=396",
         "-DTENSIX_VIDEO_RECONSTRUCT=1", "-I", args.decoder / "kernels", "-I", w,
         ROOT / "tests/repository_decoder.cpp", "-o", exe])
    run([exe, units, reconstruction])
    result = hashes(reconstruction, size, count)
    digests.write_text("\n".join(result) + "\n")
    return result


def host(args):
    w = args.work
    count = args.frames
    gop = args.gop
    require(count >= 1, "--frames must be positive")
    require(gop >= 1, "--gop must be positive")
    compile_native(w, args.decoder)
    with args.source.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
        require(checksum == SOURCE_SHA, f"unexpected source SHA-256 {checksum}")
        source.seek(0)
        format = read_header(source)
        clip = list(islice(frames(source, format), count))
    require((format.width, format.height, len(clip)) == (352, 288, count),
            f"expected {count} CIF frames")
    metadata = vars(format) | {"url": SOURCE_URL, "sha256": checksum, "first": 0,
                               "count": count, "qp": QP, "gop": gop}
    (w / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    raw = w / "source.i420"
    raw.write_bytes(b"".join(clip))
    stream = w / "model.264"
    recon = w / "model.i420"
    model_records = w / "model.records"
    run([w / "model", "--gop", gop, format.width, format.height, format.fps_num, format.fps_den, QP,
         count, raw, stream, recon, model_records])
    run([w / "inspect", stream, w / "parsed.records", QP])
    records_equal(model_records, w / "parsed.records")
    expected = hashes(recon, format.frame_bytes, count)
    ffmpeg(stream, w / "ffmpeg.framemd5", "framemd5")
    native = [line.split(",")[-1].strip() for line in (w / "ffmpeg.framemd5").read_text().splitlines()
              if line and not line.startswith("#")]
    print("Frame  Encoder reconstruction             FFmpeg", flush=True)
    for i, (actual, decoded) in enumerate(zip(expected, native)):
        print(f"{i:<6} {actual}  {decoded}", flush=True)
    require(native == expected, f"FFmpeg digest mismatch: {native} vs {expected}")
    repo = decode_repository(args, stream, format.frame_bytes, count)
    require(repo == expected, f"repository decoder digest mismatch: {repo} vs {expected}")
    print("Frame  Encoder reconstruction             FFmpeg                            Repository decoder")
    for i, (actual, decoded, independent) in enumerate(zip(expected, native, repo)):
        print(f"{i:<6} {actual}  {decoded}  {independent}")
    if gop == 1:
        print(f"PASS: {count} Baseline IDRs and three matching reconstruction paths")
    else:
        idrs = (count + gop - 1) // gop
        ps = count - idrs
        print(f"PASS: {idrs} Baseline IDR and {ps} P pictures (GOP {gop}) and three matching reconstruction paths")


def quality(raw, recon, width, height, count):
    y = width * height
    lengths = (y, y // 4, y // 4)
    require(len(raw) == len(recon) == count * sum(lengths), "invalid decoded picture count")
    errors = [0, 0, 0]
    offset = 0
    for _ in range(count):
        for p, length in enumerate(lengths):
            end = offset + length
            errors[p] += sum((a - b) ** 2 for a, b in zip(raw[offset:end], recon[offset:end]))
            offset = end
    return [10 * log10(255**2 * count * n / error) if error else float("inf")
            for n, error in zip(lengths, errors)]


def compare(args):
    w = args.work
    m = json.loads((w / "source.json").read_text())
    width, height, a, b = (m[k] for k in ("width", "height", "fps_num", "fps_den"))
    count = m["count"]
    gop = m.get("gop", 1)
    fps = f"{a}/{b}"
    run(["x264", "--version"])
    run(["x264", "--preset", "medium", "--demuxer", "raw", "--input-csp", "i420",
         "--input-depth", "8", "--output-depth", "8", "--input-res", f"{width}x{height}",
         "--fps", fps, "--frames", count, "--threads", "1", "--ref", "1", "--bframes", "0",
         "--no-scenecut", "--no-psy", "--aq-mode", "0", "--no-mbtree", "--rc-lookahead", "0",
         "--trellis", "0", "--ipratio", "1", "--pbratio", "1", "--chroma-qp-offset", "0",
         "--qpmin", "1", "--qpmax", "51", "--partitions", "none", "--no-8x8dct",
         "--weightp", "0", "--no-weightb", "--no-chroma-me", "--me", "dia", "--merange", "16",
         "--mvrange", "16", "--muxer", "raw", "--profile", "baseline", "--qp", QP,
         "--keyint", gop, "--min-keyint", gop, "--no-cabac", "--deblock", "0:0", "--subme", "0",
         "--quiet", "-o", w / "x264.264", w / "source.i420"])
    run([w / "inspect", w / "x264.264", w / "x264.records", QP])
    ffmpeg(w / "x264.264", w / "x264.i420", "rawvideo")
    raw = (w / "source.i420").read_bytes()
    print("Encoder          Bytes       bit/s     Y dB     U dB     V dB")
    metrics = {}
    for name in ("model", "x264"):
        psnr = quality(raw, (w / f"{name}.i420").read_bytes(), width, height, count)
        size = (w / f"{name}.264").stat().st_size
        bitrate = 8 * size * a / (count * b)
        metrics[name] = {"bytes": size, "bitrate": bitrate, "psnr": psnr}
        print(f"{name:<16} {size:5} {bitrate:11.2f}  " + "  ".join(f"{value:7.3f}" for value in psnr))
    (w / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def device(args):
    w = args.work
    run([args.run_encoder, args.source, w / "device.264", w / "device.i420"], timeout=args.encoder_timeout)
    expected, actual = (w / "model.264").read_bytes(), (w / "device.264").read_bytes()
    require(actual == expected, f"device stream differs from native stream ({len(actual)} and {len(expected)} bytes)")
    expected, actual = (w / "model.i420").read_bytes(), (w / "device.i420").read_bytes()
    require(actual == expected, "device reconstruction differs from native reconstruction")
    with (w / "device.264").open("rb") as output:
        print(f"PASS: byte-identical output, {output.name} SHA-256 {file_digest(output, 'sha256').hexdigest()}")
    print("PASS: byte-identical reconstruction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    commands = parser.add_subparsers(dest="stage", required=True)
    first = commands.add_parser("host")
    first.add_argument("--source", type=Path, required=True)
    first.add_argument("--decoder", type=Path, default=ROOT)
    first.add_argument("--run-decoder", type=Path)
    first.add_argument("--decoder-timeout", type=float, default=240)
    first.add_argument("--gop", type=int, default=1,
                       help="closed GOP length (1 for intra-only, e.g. 4 or 32 for I and P)")
    first.add_argument("--frames", type=int, default=COUNT, help="number of frames to encode")
    commands.add_parser("compare")
    third = commands.add_parser("device")
    third.add_argument("--source", type=Path, required=True)
    third.add_argument("--run-encoder", type=Path, required=True)
    third.add_argument("--encoder-timeout", type=float, default=240)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    {"host": host, "compare": compare, "device": device}[args.stage](args)


if __name__ == "__main__":
    main()
