# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Container framing for VP9, H.264, HEVC, and AV1 bitstreams."""

import re
import struct

_IVF_FOURCC_TO_CODEC = {
    b"VP90": "vp9",
    b"AV01": "av1",
}

_WEBM_CODEC_ID_TO_CODEC = {
    b"V_VP9": "vp9",
    b"V_AV1": "av1",
}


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


def write_ivf_header(fourcc, width, height, fps_num=30, fps_den=1, frames=0):
    """Build a 32-byte IVF stream header for VP9 ('VP90') or AV1 ('AV01')."""
    if isinstance(fourcc, str):
        fourcc = fourcc.encode("ascii")
    if len(fourcc) != 4:
        raise ValueError("IVF FourCC must be 4 ASCII bytes")
    if not (1 <= width <= 0xFFFF and 1 <= height <= 0xFFFF):
        raise ValueError("IVF dimensions must be in 1..65535")
    if fps_num <= 0 or fps_den <= 0:
        raise ValueError("IVF frame rate numerator and denominator must be positive")
    return struct.pack(
        "<4sHH4sHHIII4x",
        b"DKIF",
        0,
        32,
        fourcc,
        width,
        height,
        fps_num,
        fps_den,
        frames,
    )


def write_ivf_frame(payload, pts=0):
    """Build an IVF frame packet (12-byte header followed by coded payload)."""
    return struct.pack("<IQ", len(payload), pts) + payload


def _iter_ivf_packets(data, offset):
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("truncated IVF packet header")
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 12
        if not size or offset + size > len(data):
            raise ValueError("invalid IVF packet size")
        yield data[offset:offset + size]
        offset += size


def ivf_codec_packets(data):
    """Parse an IVF stream carrying VP90 or AV01 and return (codec, packet_iter)."""
    if len(data) < 32:
        raise ValueError("truncated IVF header")
    magic, version, offset, fourcc = struct.unpack_from("<4sHH4s", data)
    codec = _IVF_FOURCC_TO_CODEC.get(fourcc)
    if (magic, version) != (b"DKIF", 0) or codec is None or not 32 <= offset <= len(data):
        raise ValueError("expected a VP9 or AV1 IVF stream")
    return codec, _iter_ivf_packets(data, offset)


def ivf_packets(data):
    """Yield coded frame payloads from a VP9 or AV1 IVF stream."""
    _, packets = ivf_codec_packets(data)
    yield from packets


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


def _scan_ebml_video_track(data, allowed_codec_ids):
    track = None
    codec = None
    children = [_elements(data, 0, len(data))]
    while children:
        item = next(children[-1], None)
        if item is None:
            children.pop()
            continue
        kind, start, stop = item
        if kind in (0x18538067, 0x1654AE6B):
            children.append(_elements(data, start, stop))
        elif kind == 0xAE:
            fields = {k: data[a:b] for k, a, b in _elements(data, start, stop)}
            codec_id = fields.get(0x86)
            if codec_id in allowed_codec_ids and 0xD7 in fields and track is None:
                track = int.from_bytes(fields[0xD7], "big")
                codec = allowed_codec_ids[codec_id]
                break
    return codec, track


def _iter_ebml_packets(data, track):
    children = [_elements(data, 0, len(data))]
    while children:
        item = next(children[-1], None)
        if item is None:
            children.pop()
            continue
        kind, start, stop = item
        if kind in (0x18538067, 0x1F43B675, 0xA0):
            children.append(_elements(data, start, stop))
        elif kind in (0xA1, 0xA3):
            yield from _block_packets(data, start, stop, track)


def webm_codec_packets(data, *, allowed_codecs=None):
    """Parse a WebM/Matroska stream with a V_VP9 or V_AV1 track."""
    allowed = _WEBM_CODEC_ID_TO_CODEC
    if allowed_codecs is not None:
        allowed = {k: v for k, v in _WEBM_CODEC_ID_TO_CODEC.items() if v in allowed_codecs}
    codec, track = _scan_ebml_video_track(data, allowed)
    if track is None or codec is None:
        raise ValueError("WebM/Matroska has no supported VP9 or AV1 video track")
    return codec, _iter_ebml_packets(data, track)


def webm_packets(data):
    """Yield coded packets from a WebM/Matroska V_VP9 or V_AV1 track."""
    _, packets = webm_codec_packets(data)
    yield from packets


_PREFIX = re.compile(rb"\x00{2,}\x01")


def annex_b_units(data):
    """Group consecutive H.264 slices in raster-ordered Annex B access units."""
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


def hevc_annex_b_units(data):
    """Group HEVC Annex B NAL units into picture access units."""
    starts = iter(_PREFIX.finditer(data))
    nal = next(starts, None)
    if not nal or any(data[:nal.start()]):
        raise ValueError("missing HEVC Annex B start code")
    begin, have_vcl = 0, False
    while nal:
        following = next(starts, None)
        end = following.start() if following else len(data)
        head = nal.end()
        if head + 2 > end or (data[head] & 0x80):
            raise ValueError("invalid HEVC Annex B NAL header")
        nal_type = (data[head] >> 1) & 0x3F
        vcl = nal_type <= 21
        if vcl and head + 2 >= end:
            raise ValueError("missing HEVC slice segment header")
        first_slice = vcl and bool(data[head + 2] & 0x80)
        au_prefix = nal_type in (32, 33, 34, 35, 39) or (41 <= nal_type <= 44) or (48 <= nal_type <= 55)
        if have_vcl and (au_prefix or first_slice):
            yield data[begin:nal.start()]
            begin, have_vcl = nal.start(), False
        have_vcl |= vcl
        nal = following
    if begin < len(data):
        yield data[begin:]


def _read_leb128(data, pos):
    value = 0
    for i in range(8):
        if pos + i >= len(data):
            raise ValueError("truncated AV1 OBU LEB128 size")
        byte = data[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not (byte & 0x80):
            return value, pos + i + 1
    raise ValueError("invalid AV1 OBU LEB128 size")


def av1_obu_units(data):
    """Split a low-overhead AV1 OBU bitstream into temporal units."""
    if not data:
        raise ValueError("empty AV1 OBU stream")
    pos = 0
    end = len(data)
    begin = 0
    have_frame = False
    seen_td = False
    while pos < end:
        obu_start = pos
        hdr = data[pos]
        pos += 1
        if hdr & 0x80:
            raise ValueError("invalid AV1 OBU forbidden bit")
        obu_type = (hdr >> 3) & 0x0F
        has_ext = bool(hdr & 0x04)
        has_size = bool(hdr & 0x02)
        if has_ext:
            if pos >= end:
                raise ValueError("truncated AV1 OBU extension header")
            pos += 1
        if not has_size:
            raise ValueError("AV1 raw OBU framing requires obu_has_size_field=1")
        obu_size, pos = _read_leb128(data, pos)
        if pos + obu_size > end:
            raise ValueError("truncated AV1 OBU payload")
        pos += obu_size

        is_td = obu_type == 2
        is_seq = obu_type == 1
        is_frame = obu_type in (3, 6)

        if is_td:
            seen_td = True
            if obu_start > begin:
                yield data[begin:obu_start]
                begin = obu_start
                have_frame = False
        elif have_frame and (is_seq or (is_frame and not seen_td)):
            yield data[begin:obu_start]
            begin = obu_start
            have_frame = False

        have_frame |= is_frame

    if begin < end:
        yield data[begin:end]


def _looks_like_hevc_annex_b(data):
    """Return True if leading Annex B NAL units match HEVC VPS/SPS/PPS headers."""
    for idx, match in enumerate(_PREFIX.finditer(data)):
        if idx >= 4:
            break
        head = match.end()
        if head + 2 > len(data):
            return False
        b0, b1 = data[head], data[head + 1]
        if b0 & 0x80:
            return False
        nal_type = (b0 >> 1) & 0x3F
        layer_id = ((b0 & 0x01) << 5) | (b1 >> 3)
        tid_plus1 = b1 & 0x07
        if nal_type in (32, 33, 34) and layer_id == 0 and tid_plus1 >= 1:
            return True
        if (b0 & 0x1F) in (5, 7, 8):
            return False
    return False


def _looks_like_av1_obu(data):
    if len(data) < 2:
        return False
    hdr = data[0]
    if hdr & 0x80:
        return False
    obu_type = (hdr >> 3) & 0x0F
    has_size = bool(hdr & 0x02)
    return has_size and obu_type in (1, 2)


def stream_units(data, codec=None):
    """Auto-detect or parse coded picture units for vp9, h264, hevc, or av1."""
    req = None if codec in (None, "", "auto") else str(codec).lower()
    if req not in (None, "vp9", "h264", "hevc", "av1"):
        raise ValueError(f"unsupported codec {codec!r}")

    if req is None:
        if data.startswith(b"DKIF"):
            detected, packets = ivf_codec_packets(data)
            if detected == "vp9":
                return "vp9", (frame for packet in packets for frame in split_superframe(packet))
            return "av1", packets
        if data.startswith(b"\x1a\x45\xdf\xa3"):
            detected, packets = webm_codec_packets(data)
            if detected == "vp9":
                return "vp9", (frame for packet in packets for frame in split_superframe(packet))
            return "av1", packets
        if _PREFIX.match(data):
            if _looks_like_hevc_annex_b(data):
                return "hevc", hevc_annex_b_units(data)
            return "h264", annex_b_units(data)
        if _looks_like_av1_obu(data):
            return "av1", av1_obu_units(data)
        return "h264", annex_b_units(data)

    if req == "vp9":
        if data.startswith(b"DKIF"):
            detected, packets = ivf_codec_packets(data)
            if detected != "vp9":
                raise ValueError(f"expected a VP9 IVF stream, got {detected}")
        elif data.startswith(b"\x1a\x45\xdf\xa3"):
            _, packets = webm_codec_packets(data, allowed_codecs={"vp9"})
        else:
            raise ValueError("VP9 input must be an IVF or WebM/Matroska stream")
        return "vp9", (frame for packet in packets for frame in split_superframe(packet))

    if req == "av1":
        if data.startswith(b"DKIF"):
            detected, packets = ivf_codec_packets(data)
            if detected != "av1":
                raise ValueError(f"expected an AV1 IVF stream, got {detected}")
            return "av1", packets
        if data.startswith(b"\x1a\x45\xdf\xa3"):
            _, packets = webm_codec_packets(data, allowed_codecs={"av1"})
            return "av1", packets
        return "av1", av1_obu_units(data)

    if req == "hevc":
        return "hevc", hevc_annex_b_units(data)

    return "h264", annex_b_units(data)
