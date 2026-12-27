# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Bit-exact end-to-end pytest verification of staged public tensix_video codecs."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import ttnn

from tensix_video import H264MainEncoder, H264MultiCoreDecoder, HEVCEncoder


def _make_i420_sequence(width: int, height: int, count: int = 2) -> list[bytes]:
    """Generate deterministic textured 8-bit I420 frames with gentle motion."""
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = np.mgrid[0 : height // 2, 0 : width // 2]
    frames: list[bytes] = []
    for t in range(count):
        dx = 3 * t
        dy = 2 * t
        x = xx + dx
        y = yy + dy
        luma = (
            128
            + 42 * np.sin((x + 0.5 * y) * 0.08)
            + 28 * np.cos((y - 0.35 * x) * 0.11)
            + ((x // 16 + y // 16) % 2) * 18
        )
        u = 128 + 24 * np.sin((cx + dx // 2) * 0.12)
        v = 128 + 24 * np.cos((cy + dy // 2) * 0.12)
        y_u8 = np.clip(np.rint(luma), 16, 235).astype(np.uint8)
        u_u8 = np.clip(np.rint(u), 16, 240).astype(np.uint8)
        v_u8 = np.clip(np.rint(v), 16, 240).astype(np.uint8)
        frames.append(y_u8.tobytes() + u_u8.tobytes() + v_u8.tobytes())
    return frames


def _ffmpeg_decode(stream: bytes, codec: str, width: int, height: int, n_frames: int) -> list[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not found on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / f"stream.{codec}"
        in_path.write_bytes(stream)
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
            "-f",
            codec,
            "-c:v",
            codec,
            "-i",
            str(in_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True)
    frame_bytes = width * height * 3 // 2
    assert len(proc.stdout) == frame_bytes * n_frames
    return [proc.stdout[i * frame_bytes : (i + 1) * frame_bytes] for i in range(n_frames)]


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


@pytest.fixture(scope="module")
def h264_e5_encoded(device):
    width, height = 128, 96
    frames = _make_i420_sequence(width, height, count=2)
    with H264MainEncoder(
        width,
        height,
        target_bps=256000,
        gop=32,
        fps=(30, 1),
        device=device,
        reconstruction=True,
    ) as enc:
        out = [enc.encode(f) for f in frames]
        pass1_cores = enc.active_pass1_cores
        pass2_cores = enc.active_pass2_cores
    return width, height, out, pass1_cores, pass2_cores


def test_h264_encoder_e5_fast_bit_exact(h264_e5_encoded):
    width, height, out, pass1_cores, pass2_cores = h264_e5_encoded
    assert pass1_cores >= 2
    assert pass2_cores >= 1
    assert out[0].is_p is False
    assert out[1].is_p is True
    assert len(out[0].annex_b) > 0 and len(out[1].annex_b) > 0

    ref = _ffmpeg_decode(out[0].annex_b + out[1].annex_b, "h264", width, height, 2)
    for idx, (enc_f, ref_f) in enumerate(zip(out, ref)):
        assert enc_f.reconstruction is not None
        assert hashlib.md5(enc_f.reconstruction).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"H.264 E5 frame {idx} reconstruction mismatch vs FFmpeg"
        )


def test_h264_decoder_grid_bit_exact(device, h264_e5_encoded):
    width, height, out, _, _ = h264_e5_encoded
    ref = _ffmpeg_decode(out[0].annex_b + out[1].annex_b, "h264", width, height, 2)
    units = [f.annex_b for f in out]
    with H264MultiCoreDecoder(device=device, max_mbs=(width // 16) * (height // 16), width_mbs=width // 16, max_input=65536) as dec:
        decoded = list(dec.decode(units))
    assert len(decoded) == 2
    for idx, (dec_f, ref_f) in enumerate(zip(decoded, ref)):
        assert (dec_f.width, dec_f.height) == (width, height)
        assert hashlib.md5(dec_f.i420).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"H.264 multi-core decoder frame {idx} mismatch vs FFmpeg"
        )


def test_hevc_encoder_h5_fast_bit_exact(device):
    width, height = 128, 96
    frames = _make_i420_sequence(width, height, count=2)
    with HEVCEncoder(
        width,
        height,
        target_bps=256000,
        fps_num=30,
        fps_den=1,
        gop=32,
        device=device,
        reconstruction=True,
    ) as enc:
        out = [enc.encode(f) for f in frames]
        assert enc.pass1_cores >= 2
        assert enc.pass2_cores >= 1

    assert out[0].is_p is False
    assert out[1].is_p is True
    assert len(out[0].annex_b) > 0 and len(out[1].annex_b) > 0

    ref = _ffmpeg_decode(out[0].annex_b + out[1].annex_b, "hevc", width, height, 2)
    for idx, (enc_f, ref_f) in enumerate(zip(out, ref)):
        assert enc_f.reconstruction is not None
        assert hashlib.md5(enc_f.reconstruction).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"HEVC H5 frame {idx} reconstruction mismatch vs FFmpeg"
        )
