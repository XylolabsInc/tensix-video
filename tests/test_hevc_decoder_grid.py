# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Bit-exact end-to-end pytest verification of the multi-core HEVC Main 8-bit decoder."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest
import ttnn

from tensix_video import HEVCDecoder


def _encode_and_reference(width: int, height: int, n_frames: int) -> tuple[bytes, list[bytes]]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not found on PATH")
    with tempfile.TemporaryDirectory(prefix="hevc_test_") as tmp:
        bitstream = Path(tmp) / "clip.265"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=size={width}x{height}:rate=30:duration=0.2,scroll=h=0.05:v=0.0",
                "-frames:v",
                str(n_frames),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx265",
                "-profile:v",
                "main",
                "-preset",
                "medium",
                "-x265-params",
                "qp=28:bframes=1:b-adapt=0:b-pyramid=0:ref=2:sao=1:deblock=0,0:"
                "temporal-mvp=1:wpp=0:repeat-headers=1:annexb=1:aud=0:log-level=error",
                str(bitstream),
            ],
            check=True,
        )
        raw = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(bitstream),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-",
            ],
            check=True,
            capture_output=True,
        ).stdout
        stream = bitstream.read_bytes()
    frame_bytes = width * height * 3 // 2
    assert len(raw) == frame_bytes * n_frames
    refs = [raw[i * frame_bytes : (i + 1) * frame_bytes] for i in range(n_frames)]
    return stream, refs


def test_hevc_decoder_bit_exact_ipb() -> None:
    width, height, n_frames = 128, 96, 3
    stream, expected = _encode_and_reference(width, height, n_frames)

    device = ttnn.open_device(device_id=0)
    try:
        with HEVCDecoder(device) as decoder:
            decoded = decoder.decode_stream(stream)
    finally:
        ttnn.close_device(device)

    assert len(decoded) == n_frames
    for idx, (got, ref) in enumerate(zip(decoded, expected)):
        assert (got.width, got.height) == (width, height)
        got_md5 = hashlib.md5(got.i420).hexdigest()
        ref_md5 = hashlib.md5(ref).hexdigest()
        assert got_md5 == ref_md5, f"frame {idx} MD5 mismatch: got={got_md5} ref={ref_md5}"
        assert got.i420 == ref
