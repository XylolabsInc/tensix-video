# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

"""Container framing. Coded payloads, including hidden pictures, go to the device."""

import re
import struct


def split_superframe(packet):
    if not packet:
        raise ValueError("empty VP9 packet")
    marker = packet[-1]
    if marker >> 5 != 6:
        yield packet
        return
    count, width = (marker & 7) + 1, ((marker >> 3) & 3) + 1
    index = len(packet) - 2 - count * width
    if index < 0 or packet[index] != marker:
        # Annex B. An unmatched marker is an ordinary final payload byte.
        yield packet
        return
    at = 0
    for pos in range(index + 1, len(packet) - 1, width):
        size = int.from_bytes(packet[pos:pos + width], "little")
        if not size or at + size > index:
            raise ValueError("invalid VP9 superframe constituent")
        yield packet[at:at + size]
        at += size
    if at != index:
        raise ValueError("VP9 superframe sizes do not cover the packet")


def ivf_packets(data):
    if len(data) < 32:
        raise ValueError("truncated IVF header")
    magic, version, offset, fourcc = struct.unpack_from("<4sHH4s", data)
    if (magic, version, fourcc) != (b"DKIF", 0, b"VP90") or not 32 <= offset <= len(data):
        raise ValueError("expected a VP9 IVF stream")
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("truncated IVF packet header")
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 12
        if not size or offset + size > len(data):
            raise ValueError("invalid IVF packet size")
        yield data[offset:offset + size]
        offset += size


def _vint(data, at, end, *, identifier=False):
    if at >= end or not data[at]:
        raise ValueError("invalid WebM variable-length integer")
    size = 9 - data[at].bit_length()
    if at + size > end or (identifier and size > 4):
        raise ValueError("truncated WebM element")
    value = int.from_bytes(data[at:at + size], "big")
    if not identifier:
        value ^= 1 << (7 * size)
    return value, at + size


def _elements(data, start, end):
    while start < end:
        kind, at = _vint(data, start, end, identifier=True)
        size, body = _vint(data, at, end)
        unknown = size == (1 << (7 * (body - at))) - 1
        if unknown and kind not in (0x18538067, 0x1F43B675):
            raise ValueError("unknown WebM element length")
        stop = end if unknown else body + size
        if stop > end:
            raise ValueError("WebM child exceeds parent")
        yield kind, body, stop
        start = stop


def _block_packets(data, start, stop, track):
    number, at = _vint(data, start, stop)
    if number != track:
        return
    if at + 3 > stop:
        raise ValueError("truncated WebM block")
    lace = (data[at + 2] >> 1) & 3
    at += 3
    if not lace:
        yield data[at:stop]
        return
    if at >= stop:
        raise ValueError("truncated WebM lace")
    count = data[at] + 1
    at += 1
    sizes = []
    if lace == 1:
        for _ in range(count - 1):
            size = 0
            while True:
                if at >= stop:
                    raise ValueError("truncated Xiph lace")
                part = data[at]
                at += 1
                size += part
                if part < 255:
                    break
            sizes.append(size)
    elif lace == 2:
        if (stop - at) % count:
            raise ValueError("unequal fixed lace")
        sizes = [(stop - at) // count] * (count - 1)
    else:
        for i in range(count - 1):
            value, after = _vint(data, at, stop)
            if i:
                value += sizes[-1] - ((1 << (7 * (after - at) - 1)) - 1)
            sizes.append(value)
            at = after
    sizes.append(stop - at - sum(sizes))
    for size in sizes:
        if size <= 0 or at + size > stop:
            raise ValueError("invalid WebM lace sizes")
        yield data[at:at + size]
        at += size


def webm_packets(data):
    track = None
    children = [_elements(data, 0, len(data))]
    while children:
        item = next(children[-1], None)
        if item is None:
            children.pop()
            continue
        kind, start, stop = item
        if kind in (0x18538067, 0x1654AE6B, 0x1F43B675, 0xA0):
            children.append(_elements(data, start, stop))
        elif kind == 0xAE:
            fields = {k: data[a:b] for k, a, b in _elements(data, start, stop)}
            if fields.get(0x86) == b"V_VP9" and track is None:
                track = int.from_bytes(fields[0xD7], "big")
        elif kind in (0xA1, 0xA3):
            yield from _block_packets(data, start, stop, track)
    if track is None:
        raise ValueError("WebM has no VP9 video track")


_PREFIX = re.compile(rb"\x00{2,}\x01")


def annex_b_units(data):
    """Group consecutive slices in the supported raster-ordered Annex B subset."""
    starts = iter(_PREFIX.finditer(data))
    nal = next(starts, None)
    if not nal or any(data[:nal.start()]):
        raise ValueError("missing Annex B start code")
    begin, have_vcl = 0, False
    while nal:
        following = next(starts, None)
        end = following.start() if following else len(data)
        head = nal.end()
        if head >= end or data[head] & 128:
            raise ValueError("invalid Annex B NAL header")
        kind = data[head] & 31
        vcl = kind in (1, 5)
        if vcl and head + 1 >= end:
            raise ValueError("missing slice header")
        # ue(v) for first_mb_in_slice is exactly one bit when its value is zero.
        if have_vcl and (kind in (6, 7, 8, 9, 14, 15, 16, 17, 18)
                         or (vcl and data[head + 1] & 128)):
            yield data[begin:nal.start()]
            begin, have_vcl = nal.start(), False
        have_vcl |= vcl
        nal = following
    if begin < len(data):
        yield data[begin:]


def stream_units(data):
    if data.startswith(b"DKIF"):
        packets = ivf_packets(data)
    elif data.startswith(b"\x1a\x45\xdf\xa3"):
        packets = webm_packets(data)
    else:
        return "h264", annex_b_units(data)
    return "vp9", (frame for packet in packets for frame in split_superframe(packet))
