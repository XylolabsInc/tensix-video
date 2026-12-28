# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""End-to-end bit-exact pytest suite for staged VP9 and AV1 multi-core codecs on public ttnn."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import ttnn

from tensix_video import AV1Decoder, AV1Encoder, VP9DecoderStreamed, VP9Encoder
from tensix_video.av1_encoder import ivf_frame as av1_ivf_frame
from tensix_video.av1_encoder import ivf_header as av1_ivf_header
from tensix_video.vp9_encoder import ivf_frame as vp9_ivf_frame
from tensix_video.vp9_encoder import ivf_header as vp9_ivf_header


def _make_i420_sequence(width: int, height: int, count: int) -> list[bytes]:
    cw, ch = width // 2, height // 2
    frames = []
    for f in range(count):
        y = bytearray(width * height)
        for r in range(height):
            for c in range(width):
                y[r * width + c] = (16 + ((c * 3 + r * 2 + f * 11) % 210)) & 0xFF
        u = bytearray(cw * ch)
        v = bytearray(cw * ch)
        for r in range(ch):
            for c in range(cw):
                u[r * cw + c] = (80 + ((c * 2 + f * 7) % 96)) & 0xFF
                v[r * cw + c] = (96 + ((r * 2 + f * 5) % 96)) & 0xFF
        frames.append(bytes(y) + bytes(u) + bytes(v))
    return frames


def _ffmpeg_decode_ivf(ivf_bytes: bytes, codec: str, width: int, height: int, n_frames: int) -> list[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not found on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / f"stream_{codec}.ivf"
        in_path.write_bytes(ivf_bytes)
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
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
def vp9_encoded(device):
    width, height = 128, 96
    frames = _make_i420_sequence(width, height, count=2)
    with VP9Encoder(width, height, device=device, base_q_idx=96, gop=32, reconstruction=True) as enc:
        out = [enc.encode(f) for f in frames]
        n_workers = enc.num_workers
    ivf = vp9_ivf_header(width, height, 30, 1, len(out)) + b"".join(
        vp9_ivf_frame(f.payload, idx) for idx, f in enumerate(out)
    )
    return width, height, out, ivf, n_workers


@pytest.fixture(scope="module")
def av1_encoded(device):
    width, height = 128, 96
    frames = _make_i420_sequence(width, height, count=2)
    with AV1Encoder(width, height, device=device, base_q_idx=96, gop=32, reconstruction=True) as enc:
        out = [enc.encode(f) for f in frames]
        n_workers = enc.num_workers
    ivf = av1_ivf_header(width, height, 30, 1, len(out)) + b"".join(
        av1_ivf_frame(f.payload, idx) for idx, f in enumerate(out)
    )
    return width, height, out, ivf, n_workers


def test_vp9_encoder_v5_bit_exact(vp9_encoded):
    width, height, out, ivf, n_workers = vp9_encoded
    assert n_workers >= 3
    assert out[0].is_key is True
    assert out[1].is_key is False
    ref = _ffmpeg_decode_ivf(ivf, "vp9", width, height, 2)
    for idx, (enc_f, ref_f) in enumerate(zip(out, ref)):
        assert enc_f.reconstruction is not None
        assert hashlib.md5(enc_f.reconstruction).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"VP9 V5 frame {idx} reconstruction mismatch vs FFmpeg"
        )


def test_vp9_decoder_streamed_bit_exact(device, vp9_encoded):
    width, height, out, ivf, _ = vp9_encoded
    ref = _ffmpeg_decode_ivf(ivf, "vp9", width, height, 2)
    largest = max(len(f.payload) for f in out)
    with VP9DecoderStreamed(device, width, height, largest_frame=max(largest, 4096)) as dec:
        assert dec.workers >= 2
        decoded = [dec.decode_frame(f.payload) for f in out]
    for idx, (dec_f, ref_f) in enumerate(zip(decoded, ref)):
        assert dec_f.shown is True
        assert hashlib.md5(dec_f.i420).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"VP9 streamed decoder frame {idx} mismatch vs FFmpeg"
        )


def test_av1_encoder_a5_bit_exact(av1_encoded):
    width, height, out, ivf, n_workers = av1_encoded
    assert n_workers >= 2
    assert out[0].is_inter is False
    assert out[1].is_inter is True
    ref = _ffmpeg_decode_ivf(ivf, "av1", width, height, 2)
    for idx, (enc_f, ref_f) in enumerate(zip(out, ref)):
        assert enc_f.reconstruction is not None
        assert hashlib.md5(enc_f.reconstruction).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"AV1 A5 frame {idx} reconstruction mismatch vs FFmpeg"
        )


def test_av1_decoder_multi_core_bit_exact(device, av1_encoded):
    width, height, out, ivf, _ = av1_encoded
    ref = _ffmpeg_decode_ivf(ivf, "av1", width, height, 2)
    decoded = []
    with AV1Decoder(device, width, height) as dec:
        for idx, enc_f in enumerate(out, start=1):
            decoded.extend(dec.decode_packet(enc_f.payload, identity=idx))
    shown = [d for d in decoded if d.show]
    assert len(shown) == 2
    assert max(d.recon_workers for d in shown) >= 2
    assert max(d.loop_workers for d in shown) >= 12
    for idx, (dec_f, ref_f) in enumerate(zip(shown, ref)):
        assert hashlib.md5(dec_f.i420).hexdigest() == hashlib.md5(ref_f).hexdigest(), (
            f"AV1 multi-core decoder frame {idx} mismatch vs FFmpeg"
        )


@pytest.mark.parametrize("codec", ["av1", "vp9"])
def test_encoder_long_clip_bit_exact(device, codec):
    """The last frame of this clip has a 32x32 block whose skip and split costs are equal in AV1."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not found on PATH")
    width, height, count = 640, 352, 24
    source = f"testsrc2=size={width}x{height}:rate=30"
    cmd = [ffmpeg, "-v", "error", "-f", "lavfi", "-i", source, "-frames:v", str(count), "-pix_fmt", "yuv420p"]
    raw = subprocess.run([*cmd, "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    size = width * height * 3 // 2
    encoder, header, frame = (
        (AV1Encoder, av1_ivf_header, av1_ivf_frame) if codec == "av1" else (VP9Encoder, vp9_ivf_header, vp9_ivf_frame)
    )
    with encoder(width, height, device=device, base_q_idx=96, gop=32, reconstruction=True) as enc:
        out = [enc.encode(raw[i * size : (i + 1) * size]) for i in range(count)]
    ivf = header(width, height, 30, 1, count) + b"".join(frame(f.payload, i) for i, f in enumerate(out))
    for i, (got, ref) in enumerate(zip(out, _ffmpeg_decode_ivf(ivf, codec, width, height, count))):
        assert got.reconstruction == ref, f"{codec} frame {i} differs from FFmpeg"
