# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

from hashlib import md5, sha256
from itertools import zip_longest
import struct

from scripts.streams import (
    AV1,
    AV1_EXT,
    FRAME_LIST_SHA256,
    H264,
    HEVC,
    STAGES,
    VP9,
    VP9_EXT,
)
from tensix_video import (
    AV1Decoder,
    H264Decoder,
    H264MultiCoreDecoder,
    HEVCDecoder,
    VP9Decoder,
    VP9DecoderStreamed,
)
from tensix_video.containers import _block_packets, _elements, stream_units
from tensix_video.hevc_decoder import split_access_units, stream_geometry

_VP9_L1_LARGE = frozenset(STAGES["vp9-l1-large"])
_H264_LARGE = frozenset(STAGES["h264-large"])
_H264_JVT_EXTRA = frozenset(STAGES["h264-jvt-extra"])


def _mkv_packets(data: bytes, codec_id: bytes) -> list[bytes]:
    track = None
    packets: list[bytes] = []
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
            if fields.get(0x86) == codec_id and track is None:
                track = int.from_bytes(fields[0xD7], "big")
        elif kind in (0xA1, 0xA3) and track is not None:
            packets.extend(_block_packets(data, start, stop, track))
    if track is None:
        raise ValueError(f"Matroska input has no {codec_id.decode('ascii', errors='replace')} track")
    return packets


def _decode_vp9(stream, coded, device, width, height, expected, *, first_only=False, max_frames=None):
    _, units = stream_units(coded)
    units = list(units)
    if first_only:
        units, expected = units[:1], expected[:1]
    elif max_frames is not None:
        expected = expected[:max_frames]
    max_input = max(map(len, units))
    use_streamed = width > 352 or height > 288 or max_input > 32768 or stream in _VP9_L1_LARGE
    if use_streamed:
        def _iter():
            shown = 0
            with VP9DecoderStreamed(device, width, height, largest_frame=max_input) as decoder:
                for unit in units:
                    frame = decoder.decode_frame(unit)
                    if frame.shown:
                        yield frame
                        shown += 1
                        if max_frames is not None and shown >= max_frames:
                            break
        return _iter(), expected

    def _iter_single():
        shown = 0
        with VP9Decoder(device=device, max_input=max_input, max_width=width, max_height=height) as decoder:
            for frame in decoder.decode(units):
                yield frame
                shown += 1
                if max_frames is not None and shown >= max_frames:
                    break
    return _iter_single(), expected


def _decode_h264(stream, coded, device, width, height, expected, *, stage, first_only, h264_max_mbs, max_frames):
    _, units = stream_units(coded)
    units = list(units)
    if first_only:
        units, expected = units[:1], expected[:1]
    elif stage in ("h264-pb", "h264-pb-small"):
        prefix = {"ba2-d": 2, "caba3-b": 3, "hcafr1-c": 4}[stream]
        units, expected = units[:prefix], expected[:prefix]
    elif max_frames is not None:
        expected = expected[:max_frames]
    max_input = max(map(len, units))
    width_mbs = (width + 15) // 16
    mbs = width_mbs * ((height + 15) // 16) if h264_max_mbs is None else h264_max_mbs
    use_grid = mbs > 1200 or stream in _H264_LARGE or stream in _H264_JVT_EXTRA or max_input > 32768
    if use_grid:
        def _iter_grid():
            shown = 0
            with H264MultiCoreDecoder(
                device=device,
                max_mbs=mbs,
                max_input=max_input,
                width_mbs=width_mbs if h264_max_mbs is None else None,
            ) as decoder:
                for frame in decoder.decode(units):
                    yield frame
                    shown += 1
                    if max_frames is not None and shown >= max_frames:
                        return
        return _iter_grid(), expected

    def _iter_single():
        shown = 0
        with H264Decoder(device=device, max_input=max_input, max_mbs=mbs) as decoder:
            for frame in decoder.decode(units):
                yield frame
                shown += 1
                if max_frames is not None and shown >= max_frames:
                    return
    return _iter_single(), expected


def _decode_hevc(coded, device, expected, *, max_frames=None):
    units = split_access_units(coded)
    geom = stream_geometry(coded)
    max_au = max(map(len, units))
    if max_frames is not None:
        expected = expected[:max_frames]

    def _iter():
        shown = 0
        with HEVCDecoder(device=device, geometry=geom, max_au_bytes=max_au) as decoder:
            for unit in units:
                for frame in decoder.decode(unit):
                    yield frame
                    shown += 1
                    if max_frames is not None and shown >= max_frames:
                        return
            for frame in decoder.flush():
                yield frame
                shown += 1
                if max_frames is not None and shown >= max_frames:
                    return
    return _iter(), expected


def _av1_ivf_packets(data: bytes) -> list[bytes]:
    if len(data) < 32:
        raise ValueError("truncated IVF header")
    magic, version, offset, fourcc = struct.unpack_from("<4sHH4s", data)
    if (magic, version, fourcc) != (b"DKIF", 0, b"AV01") or not 32 <= offset <= len(data):
        raise ValueError("expected an AV1 IVF stream")
    packets: list[bytes] = []
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("truncated IVF frame header")
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 12
        if not size or offset + size > len(data):
            raise ValueError("invalid IVF frame size")
        packets.append(data[offset:offset + size])
        offset += size
    return packets


def _decode_av1(coded, device, width, height, expected, *, max_frames=None):
    if coded.startswith(b"DKIF"):
        packets = _av1_ivf_packets(coded)
    elif coded.startswith(b"\x1a\x45\xdf\xa3"):
        packets = _mkv_packets(coded, b"V_AV1")
    else:
        raise ValueError("unsupported AV1 container format")
    if max_frames is not None:
        expected = expected[:max_frames]

    def _iter():
        shown = 0
        with AV1Decoder(device, width, height) as decoder:
            for idx, pkt in enumerate(packets, 1):
                for frame in decoder.decode_packet(pkt, identity=idx):
                    if frame.show:
                        yield frame
                        shown += 1
                        if max_frames is not None and shown >= max_frames:
                            return
    return _iter(), expected


def test_displayed_frames(stream, device, request):
    folder = request.config.getoption("--streams-dir")
    assert folder is not None, "supply --streams-dir or TENSIX_VIDEO_STREAMS"

    if stream in VP9:
        ext, expected_sha = VP9_EXT.get(stream, ".webm"), VP9[stream][0]
    elif stream in H264:
        ext, expected_sha = ".264", H264[stream][5]
    elif stream in HEVC:
        ext, expected_sha = ".265", HEVC[stream][5]
    elif stream in AV1:
        ext, expected_sha = AV1_EXT.get(stream, ".ivf"), AV1[stream][0]
    else:
        raise AssertionError(f"unknown stream: {stream}")

    coded = (folder / (stream + ext)).read_bytes()
    assert sha256(coded).hexdigest() == expected_sha
    reference = (folder / (stream + ".frames")).read_bytes()
    assert sha256(reference).hexdigest() == FRAME_LIST_SHA256[stream]
    expected = [line.split() for line in reference.decode("ascii").splitlines()]
    assert expected

    stage = request.config.getoption("--stage")
    max_frames = request.config.getoption("--max-frames")
    first_only = (
        stage in ("vp9-keys", "h264-idr", "h264-high-idr")
        or bool(request.node.get_closest_marker("first_idr"))
    )
    width = max(int(f[1]) for f in expected)
    height = max(int(f[2]) for f in expected)

    if stream in VP9:
        frames_iter, expected = _decode_vp9(
            stream, coded, device, width, height, expected, first_only=first_only, max_frames=max_frames
        )
    elif stream in H264:
        frames_iter, expected = _decode_h264(
            stream,
            coded,
            device,
            width,
            height,
            expected,
            stage=stage,
            first_only=first_only,
            h264_max_mbs=request.config.getoption("--h264-max-mbs"),
            max_frames=max_frames,
        )
    elif stream in HEVC:
        frames_iter, expected = _decode_hevc(coded, device, expected, max_frames=max_frames)
    else:
        frames_iter, expected = _decode_av1(coded, device, width, height, expected, max_frames=max_frames)

    checked = equal = 0
    mismatches = []
    try:
        for i, (frame, ref) in enumerate(zip_longest(frames_iter, expected), 1):
            actual = None if frame is None else [
                str(i), str(frame.width), str(frame.height), md5(frame.i420).hexdigest()
            ]
            if actual is not None and ref is not None:
                checked += 1
                print(
                    f"{stream} frame {i} {frame.width}x{frame.height} "
                    f"md5 {actual[3]} reference {ref[3]}",
                    flush=True,
                )
            if actual == ref:
                equal += 1
            else:
                mismatches.append((i, actual, ref))
    finally:
        if hasattr(device, "clear_program_cache"):
            device.clear_program_cache()
        print(f"{stream} {equal}/{checked} displayed frames matched, {len(expected)} expected")
    assert not mismatches, mismatches[:5]
