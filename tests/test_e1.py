# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from io import BytesIO
import os
from pathlib import Path
import random
import shutil
import subprocess

import pytest

from tensix_video import H264Encoder
from tensix_video.y4m import frames, read_header

ROOT = Path(__file__).resolve().parents[1]


def compile_test(tmp, filename):
    command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-Wall", "-Wextra",
               "-Werror", "-I", ROOT / "kernels/h264enc", ROOT / "tests" / filename]
    exe = tmp / Path(filename).stem
    subprocess.run([*command, "-o", exe], check=True, timeout=30)
    return exe


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return compile_test(tmp_path_factory.mktemp("native"), "native_model.cpp")


def test_prediction_levels_and_escape(tmp_path):
    subprocess.run([compile_test(tmp_path, "fixtures.cpp")], check=True, timeout=20)


def test_y4m_progressive_frame_tags_and_truncation():
    raw = bytes(range(24))
    stream = BytesIO(b"YUV4MPEG2 W4 H4 F30000:1001 Ip C420jpeg\nFRAME Xtag=true\n" + raw + b"FRAME\n")
    fmt = read_header(stream)
    assert (fmt.width, fmt.height, fmt.fps_num, fmt.fps_den) == (4, 4, 30000, 1001)
    samples = frames(stream, fmt)
    assert next(samples) == raw
    with pytest.raises(ValueError, match="truncated"):
        next(samples)


@pytest.mark.parametrize("qp", [0, 51])
def test_visible_crop_and_extreme_qp(model, tmp_path, qp):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is unavailable")
    width, height = 34, 18
    source, coded, recon, decoded = [tmp_path / n for n in ("input", "coded", "recon", "decoded")]
    source.write_bytes(random.Random(11).randbytes(width * height * 3))
    subprocess.run([model, str(width), str(height), "25", "1", str(qp), "2", source, coded, recon],
                   check=True, timeout=20)
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
                    "-threads", "1", "-c:v", "h264", "-f", "h264", "-i", coded,
                    "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-f", "rawvideo", decoded],
                   check=True, timeout=20)
    assert decoded.read_bytes() == recon.read_bytes()


@pytest.mark.skipif(os.environ.get("TENSIX_VIDEO_DEVICE_TEST") != "1", reason="requires a device")
def test_device_cropped_picture_and_capacity_retry(model, device, tmp_path):
    width, height, qp = 130, 66, 0
    raw = random.Random(44).randbytes(width * height * 3 // 2)
    source, coded, recon = [tmp_path / n for n in ("input", "coded", "recon")]
    source.write_bytes(raw)
    subprocess.run([model, str(width), str(height), "30", "1", str(qp), "1", source, coded, recon],
                   check=True, timeout=20)
    assert coded.stat().st_size > 1024
    with H264Encoder(width, height, qp=qp, device=device, reconstruction=True, output_capacity=1) as encoder:
        frame = encoder.encode(raw)
    assert frame.annex_b == coded.read_bytes()
    assert frame.reconstruction == recon.read_bytes()
