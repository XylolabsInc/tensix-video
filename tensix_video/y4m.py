# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from dataclasses import dataclass


@dataclass(frozen=True)
class Format:
    width: int
    height: int
    fps_num: int
    fps_den: int

    @property
    def frame_bytes(self):
        return self.width * self.height * 3 // 2


def read_header(stream):
    line = stream.readline(4097)
    fields = line.split()
    if not line.endswith(b"\n") or not fields or fields[0] != b"YUV4MPEG2":
        raise ValueError("expected a YUV4MPEG2 header")
    tags = {word[:1]: word[1:] for word in fields[1:]}
    if tags.get(b"C", b"420") not in (b"420", b"420jpeg", b"420mpeg2", b"420paldv"):
        raise ValueError("expected 8-bit 4:2:0 input")
    if tags.get(b"I", b"p") != b"p":
        raise ValueError("expected progressive input")
    try:
        width, height = int(tags[b"W"]), int(tags[b"H"])
        fps_num, fps_den = map(int, tags[b"F"].split(b":"))
    except (KeyError, ValueError) as exc:
        raise ValueError("missing or invalid Y4M dimensions or cadence") from exc
    if width <= 0 or height <= 0 or width % 2 or height % 2 or fps_num <= 0 or fps_den <= 0:
        raise ValueError("invalid I420 dimensions or cadence")
    return Format(width, height, fps_num, fps_den)


def frames(stream, format):
    while marker := stream.readline(4097):
        if not marker.endswith(b"\n") or marker.split(None, 1)[0:1] != [b"FRAME"]:
            raise ValueError("invalid Y4M frame marker")
        raw = stream.read(format.frame_bytes)
        if len(raw) != format.frame_bytes:
            raise ValueError("truncated Y4M frame")
        yield raw
