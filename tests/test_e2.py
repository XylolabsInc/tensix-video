# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tensix_video import H264Encoder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def native_tools(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2_native")
    cxx = os.environ.get("CXX", "c++")
    cc = os.environ.get("CC", "cc")
    parser_dir = ROOT / "parsers" / "h264"

    model = tmp / "model"
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", ROOT / "kernels/h264enc", ROOT / "tests/native_model.cpp",
                    "-o", model], check=True, timeout=30)

    parser_obj = tmp / "parser.o"
    subprocess.run([cc, "-std=c99", "-O2", "-DH264_MAX_MBS=396",
                    "-c", parser_dir / "h264.c", "-o", parser_obj], check=True, timeout=30)

    inspect = tmp / "inspect"
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DH264_MAX_MBS=396", "-I", parser_dir,
                    ROOT / "tests/inspect_stream.cpp", parser_obj,
                    "-o", inspect], check=True, timeout=30)

    lanes = tmp / "decoder_lanes.hpp"
    dummy_units = tmp / "dummy.units"
    dummy_stream = tmp / "dummy.264"
    dummy_stream.write_bytes(b"\x00\x00\x00\x01\x67\x42\xc0\x0a\x80")
    subprocess.run([sys.executable, ROOT / "tests/repository_decoder_inputs.py",
                    ROOT, dummy_stream, lanes, dummy_units], check=True, timeout=30)

    decoder = tmp / "repository_decoder"
    subprocess.run([cxx, "-std=c++20", "-O2", "-fpermissive", "-DH264_MAX_MBS=396",
                    "-DTENSIX_VIDEO_RECONSTRUCT=1", "-I", ROOT / "kernels", "-I", tmp,
                    ROOT / "tests/repository_decoder.cpp", "-o", decoder], check=True, timeout=60)

    return model, inspect, decoder


def _make_frame(width, height, fn_y, fn_u, fn_v):
    y = bytes(fn_y(x, r) & 255 for r in range(height) for x in range(width))
    u = bytes(fn_u(x, r) & 255 for r in range(height // 2) for x in range(width // 2))
    v = bytes(fn_v(x, r) & 255 for r in range(height // 2) for x in range(width // 2))
    return y + u + v


def _verify_sequence(native_tools, tmp_path, width, height, raw_frames, *, qp=26, gop=4):
    model, inspect, decoder = native_tools
    source = tmp_path / "source.i420"
    stream = tmp_path / "stream.264"
    recon = tmp_path / "recon.i420"
    model_rec = tmp_path / "model.records"
    parsed_rec = tmp_path / "parsed.records"
    units = tmp_path / "stream.units"
    lanes = tmp_path / "lanes.hpp"
    repo_recon = tmp_path / "repo.i420"

    source.write_bytes(b"".join(raw_frames))
    subprocess.run([model, "--gop", str(gop), str(width), str(height), "30", "1",
                    str(qp), str(len(raw_frames)), source, stream, recon, model_rec],
                   check=True, timeout=30)
    inspected = subprocess.run([inspect, stream, parsed_rec, str(qp)],
                               check=True, capture_output=True, text=True, timeout=30)
    assert sorted(model_rec.read_text().splitlines()) == sorted(parsed_rec.read_text().splitlines())

    subprocess.run([sys.executable, ROOT / "tests/repository_decoder_inputs.py",
                    ROOT, stream, lanes, units], check=True, timeout=30)
    subprocess.run([decoder, units, repo_recon], check=True, timeout=30)
    expected = recon.read_bytes()
    assert repo_recon.read_bytes() == expected

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        ff_recon = tmp_path / "ffmpeg.i420"
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
                        "-threads", "1", "-c:v", "h264", "-f", "h264", "-i", stream,
                        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-f", "rawvideo",
                        "-y", ff_recon], check=True, timeout=30)
        assert ff_recon.read_bytes() == expected

    return inspected.stdout, stream.read_bytes(), expected


def test_e2_repeated_frames_skip(native_tools, tmp_path):
    width, height = 64, 48
    frame = _make_frame(width, height,
                        lambda x, y: (x * 5 + y * 3) % 180 + 32 if y < 16 else 128,
                        lambda x, y: 112 + (x + y) % 32 if y < 8 else 128,
                        lambda x, y: 140 - (x + y) % 32 if y < 8 else 128)
    summary, _, _ = _verify_sequence(native_tools, tmp_path, width, height, [frame, frame, frame],
                                     qp=26, gop=4)
    assert "IDR 1  P 2" in summary
    skip_count = int(summary.split("P_Skip ")[1].split()[0])
    assert skip_count > 0
    # Final macroblock of both P frames must be skipped (exercises trailing mb_skip_run).
    parsed = (tmp_path / "parsed.records").read_text()
    assert "B 1 2 3 0 2 26 -1 -1 0\n" in parsed
    assert "B 2 2 3 0 2 26 -1 -1 0\n" in parsed


def test_e2_translated_block_mv_and_residual(native_tools, tmp_path):
    width, height = 64, 48

    def cone(x, y):
        return max(16, 220 - 3 * abs(x - 32) - 4 * abs(y - 24))

    f0 = _make_frame(width, height,
                     lambda x, y: cone(x, y),
                     lambda x, y: 64 + 3 * x + 2 * y,
                     lambda x, y: 192 - 2 * x - 3 * y)
    # Odd displacement (+5, -3) exercises bilinear chroma and nonzero MVD plus residual.
    f1 = _make_frame(width, height,
                     lambda x, y: min(255, cone(x + 5, y - 3) + (24 if x % 16 < 4 and y % 16 < 4 else 0)),
                     lambda x, y: max(16, min(240, 64 + 3 * (x + 2) + 2 * (y - 1))),
                     lambda x, y: max(16, min(240, 192 - 2 * (x + 2) - 3 * (y - 1))))
    f2 = _make_frame(width, height,
                     lambda x, y: cone(x + 8, y - 1),
                     lambda x, y: max(16, min(240, 64 + 3 * (x + 4) + 2 * y)),
                     lambda x, y: max(16, min(240, 192 - 2 * (x + 4) - 3 * y)))
    summary, _, _ = _verify_sequence(native_tools, tmp_path, width, height, [f0, f1, f2],
                                     qp=26, gop=4)
    assert "IDR 1  P 2" in summary
    nonzero_mv = int(summary.split("nonzero_mv ")[1].split()[0])
    assert nonzero_mv > 0


def test_e2_intra_in_p_deblocking_and_closed_gop(native_tools, tmp_path):
    width, height = 64, 48
    # Frame 0 has a step boundary across MB edges modified by strong deblocking at QP 32.
    f0 = _make_frame(width, height,
                     lambda x, y: 100 if (x // 16 + y // 16) % 2 == 0 else 108,
                     lambda x, y: 120 if x < 16 else 136,
                     lambda x, y: 136 if y < 12 else 120)
    # Frame 1 keeps part of frame 0 (sampling deblocked edges) and replaces part with high-contrast stripes.
    f1 = _make_frame(width, height,
                     lambda x, y: (100 if (x // 16 + y // 16) % 2 == 0 else 108)
                     if x < 32 else (240 if y < 24 else 16),
                     lambda x, y: (120 if x < 16 else 136) if x < 16 else 220,
                     lambda x, y: (136 if y < 12 else 120) if x < 16 else 36)
    f2 = _make_frame(width, height,
                     lambda x, y: (20 + (x * 3 + y * 2)) & 255,
                     lambda x, y: 128,
                     lambda x, y: 128)
    f3 = f2
    summary, _, _ = _verify_sequence(native_tools, tmp_path, width, height, [f0, f1, f2, f3],
                                     qp=32, gop=2)
    assert "IDR 2  P 2" in summary
    intra16 = int(summary.split("Intra16 ")[1].split()[0])
    # Two 64x48 IDRs have 24 Intra16 MBs; additional Intra16 MBs come from P slices.
    assert intra16 > 24


def test_e2_gop_validation():
    with pytest.raises(ValueError, match="GOP"):
        H264Encoder(32, 16, qp=26, gop=0)


@pytest.mark.skipif(os.environ.get("TENSIX_VIDEO_DEVICE_TEST") != "1", reason="requires a device")
def test_e2_device_p_pictures_and_capacity_retry(native_tools, device, tmp_path):
    width, height, qp, gop = 64, 48, 26, 4
    f0 = _make_frame(width, height,
                     lambda x, y: 40 + ((x * 7 + y * 11) % 120),
                     lambda x, y: 100 + (x * 3 + y) % 48,
                     lambda x, y: 150 - (x + y * 3) % 48)
    f1 = _make_frame(width, height,
                     lambda x, y: 40 + (((x + 5) % 64) * 7 + ((y - 3) % 48) * 11) % 120,
                     lambda x, y: 100 + ((x + 2) * 3 + y) % 48,
                     lambda x, y: 150 - ((x + 2) + y * 3) % 48)
    f2 = f1
    _, expected_stream, expected_recon = _verify_sequence(
        native_tools, tmp_path, width, height, [f0, f1, f2], qp=qp, gop=gop
    )
    stream_parts = []
    recon_parts = []
    with H264Encoder(width, height, qp=qp, gop=gop, device=device,
                     reconstruction=True, output_capacity=1) as encoder:
        for raw in (f0, f1, f2):
            frame = encoder.encode(raw)
            stream_parts.append(frame.annex_b)
            recon_parts.append(frame.reconstruction)
    assert b"".join(stream_parts) == expected_stream
    assert b"".join(recon_parts) == expected_recon
