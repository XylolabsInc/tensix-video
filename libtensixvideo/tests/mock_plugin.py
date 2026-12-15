# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Lightweight deterministic mock backend for C unit testing libtensixvideo IPC."""

from __future__ import annotations

from dataclasses import dataclass
import struct


@dataclass
class MockFrame:
    width: int
    height: int
    i420: bytes
    poc: int = 0
    identity: int = 0
    keyframe: bool = False
    pict_type: int = 2
    color_range: int = 1
    color_primaries: int = 1
    color_trc: int = 1
    colorspace: int = 1
    sar_num: int = 1
    sar_den: int = 1


@dataclass
class MockEncoded:
    data: bytes
    keyframe: bool
    pict_type: int
    qp: int
    level_idc: int = 31


class MockEncoder:
    REQUIRES_DEVICE = False

    def __init__(self, width: int, height: int, *, codec: str = "h264", qp: int = 26, gop_size: int = 30, **kwargs):
        self.width = width
        self.height = height
        self.codec = codec
        self.qp = qp
        self.gop = max(1, gop_size) if gop_size > 0 else 30
        self.idx = 0
        self.kwargs = dict(kwargs)

    def encode(self, i420: bytes, *, force_keyframe: bool = False, meta: dict | None = None) -> MockEncoded:
        is_key = (self.idx == 0) or ((self.idx % self.gop) == 0) or bool(force_keyframe)
        # Frame header: magic "MKF0" + width + height + key + idx + raw I420 payload
        payload = struct.pack("<4sIIII", b"MKF0", self.width, self.height, 1 if is_key else 0, self.idx) + i420
        self.idx += 1
        return MockEncoded(
            data=payload,
            keyframe=is_key,
            pict_type=1 if is_key else 2,
            qp=self.qp,
            level_idc=31,
        )

    def reset(self) -> None:
        self.idx = 0

    def close(self) -> None:
        pass


class MockDecoder:
    REQUIRES_DEVICE = False

    def __init__(self, *, codec: str = "h264", extradata: bytes = b"", **kwargs):
        self.codec = codec
        self.extradata = extradata
        self.seq = 0
        self.kwargs = dict(kwargs)

    def submit(self, unit: bytes) -> list[MockFrame]:
        pos = unit.find(b"MKF0")
        if pos < 0 or len(unit) - pos < 20:
            raise ValueError("invalid mock packet")
        _magic, w, h, is_key, idx = struct.unpack_from("<4sIIII", unit, pos)
        i420_len = w * h * 3 // 2
        i420 = unit[pos + 20 : pos + 20 + i420_len]
        if len(i420) != i420_len:
            raise ValueError("truncated mock frame")
        self.seq += 1
        return [
            MockFrame(
                width=w,
                height=h,
                i420=i420,
                poc=idx * 2,
                identity=self.seq,
                keyframe=bool(is_key),
                pict_type=1 if is_key else 2,
            )
        ]

    def drain(self) -> list[MockFrame]:
        return []

    def flush(self) -> None:
        self.seq = 0

    def close(self) -> None:
        pass
