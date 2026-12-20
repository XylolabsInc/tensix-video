# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Bit-exact tests for hardware-concurrent MultiStreamEncoder across all four codecs."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest
import ttnn

from tensix_video import (
    AV1Encoder,
    H264MainEncoder,
    HEVCEncoder,
    MultiStreamEncoder,
    VP9Encoder,
    partition_grid,
)
from tensix_video.av1_encoder import ivf_frame as av1_ivf_frame, ivf_header as av1_ivf_header
from tensix_video.vp9_encoder import ivf_frame as vp9_ivf_frame, ivf_header as vp9_ivf_header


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


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _ffmpeg_decode(bs: bytes, ext: str, width: int, height: int, n_frames: int) -> list[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not found on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"stream{ext}"
        p.write_bytes(bs)
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-xerror", "-err_detect", "explode",
             "-i", str(p), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
            check=True,
            capture_output=True,
        )
    fsize = width * height * 3 // 2
    assert len(proc.stdout) == fsize * n_frames
    return [proc.stdout[i * fsize : (i + 1) * fsize] for i in range(n_frames)]


def _pack_stream(codec: str, outs: list, width: int, height: int) -> tuple[bytes, str]:
    if codec == "h264":
        return b"".join(o.annex_b for o in outs), ".h264"
    if codec == "hevc":
        return b"".join(o.annex_b for o in outs), ".h265"
    if codec == "vp9":
        buf = vp9_ivf_header(width, height, 30, 1, len(outs)) + b"".join(
            vp9_ivf_frame(o.payload, idx) for idx, o in enumerate(outs)
        )
        return buf, ".ivf"
    if codec == "av1":
        buf = av1_ivf_header(width, height, 30, 1, len(outs)) + b"".join(
            av1_ivf_frame(o.payload, idx) for idx, o in enumerate(outs)
        )
        return buf, ".ivf"
    raise ValueError(codec)


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def test_partition_grid_disjoint_and_complete(device):
    grid = device.compute_with_storage_grid_size()
    total = int(grid.x) * int(grid.y)
    for n in (1, 2, 4):
        if n * 2 > total:
            continue
        parts = partition_grid(device, n)
        assert len(parts) == n
        flat = [c for p in parts for c in p]
        assert len(flat) == total
        assert len(set(flat)) == total


@pytest.mark.parametrize("codec", ["h264", "hevc", "vp9", "av1"])
def test_multi_stream_matches_single_stream_bit_exact(device, codec: str):
    w, h = 128, 96
    frames = _make_i420_sequence(w, h, count=3)
    kw = {"qp": 26, "gop": 32} if codec in ("h264", "hevc") else {"base_q_idx": 96, "gop": 32}
    cls_map = {"h264": H264MainEncoder, "hevc": HEVCEncoder, "vp9": VP9Encoder, "av1": AV1Encoder}

    with MultiStreamEncoder.create(codec, w, h, 2, device=device, reconstruction=True, **kw) as ms:
        s0_outs, s1_outs = [], []
        for t in range(2):
            o0, o1 = ms.encode_batch([frames[t], frames[t + 1]])
            s0_outs.append(o0)
            s1_outs.append(o1)

    bs0, ext = _pack_stream(codec, s0_outs, w, h)
    bs1, _ = _pack_stream(codec, s1_outs, w, h)

    parts = partition_grid(device, 2)
    with cls_map[codec](w, h, device=device, core_coords=parts[0], reconstruction=True, **kw) as ref0:
        ref0_outs = [ref0.encode(frames[t]) for t in range(2)]
    ref0_bs, _ = _pack_stream(codec, ref0_outs, w, h)
    assert bs0 == ref0_bs, f"{codec} fused stream 0 differed from single-stream encoder"

    for idx, (bs, outs) in enumerate(((bs0, s0_outs), (bs1, s1_outs))):
        dec = _ffmpeg_decode(bs, ext, w, h, len(outs))
        for f_i, (enc_f, dec_f) in enumerate(zip(outs, dec)):
            assert _md5(enc_f.reconstruction) == _md5(dec_f), (
                f"{codec} stream {idx} frame {f_i} reconstruction mismatch vs FFmpeg"
            )


def test_heterogeneous_vp9_plus_av1_single_op(device):
    w, h = 128, 96
    frames = _make_i420_sequence(w, h, count=3)
    parts = partition_grid(device, 2)
    e_vp9 = VP9Encoder(w, h, device=device, base_q_idx=96, gop=32, reconstruction=True, core_coords=parts[0])
    e_av1 = AV1Encoder(w, h, device=device, base_q_idx=96, gop=32, reconstruction=True, core_coords=parts[1])
    with MultiStreamEncoder([e_vp9, e_av1], owns_encoders=True) as ms:
        v_outs, a_outs = [], []
        for t in range(2):
            ov, oa = ms.encode_batch([frames[t], frames[t + 1]])
            v_outs.append(ov)
            a_outs.append(oa)

    vbs, _ = _pack_stream("vp9", v_outs, w, h)
    abs_, _ = _pack_stream("av1", a_outs, w, h)
    vdec = _ffmpeg_decode(vbs, ".ivf", w, h, 2)
    adec = _ffmpeg_decode(abs_, ".ivf", w, h, 2)
    for t in range(2):
        assert _md5(v_outs[t].reconstruction) == _md5(vdec[t])
        assert _md5(a_outs[t].reconstruction) == _md5(adec[t])
