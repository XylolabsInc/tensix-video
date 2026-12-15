# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Pure-Python tests for container framing, CLI header parsing, and packaging."""

from __future__ import annotations

import fnmatch
import struct
import tomllib
from pathlib import Path

import pytest

from tensix_video.__main__ import (
    _av1_sequence_dimensions,
    _av1_stream_dimensions,
    _h264_sps_mbs,
    _vp9_keyframe_dimensions,
    main,
)
from tensix_video.containers import (
    annex_b_units,
    av1_obu_units,
    hevc_annex_b_units,
    ivf_codec_packets,
    ivf_packets,
    split_superframe,
    stream_units,
    webm_codec_packets,
    webm_packets,
    write_ivf_frame,
    write_ivf_header,
)

ROOT = Path(__file__).resolve().parents[1]


def _ebml_vint_size(n: int) -> bytes:
    if n < 0x7F:
        return bytes([0x80 | n])
    if n < 0x3FFF:
        return struct.pack(">H", 0x4000 | n)
    return struct.pack(">I", 0x20000000 | n)


def _ebml_elem(elem_id: bytes, body: bytes) -> bytes:
    return elem_id + _ebml_vint_size(len(body)) + body


def _make_minimal_webm(codec_id: bytes, payloads: list[bytes]) -> bytes:
    ebml_hdr = _ebml_elem(b"\x1a\x45\xdf\xa3", _ebml_elem(b"\x42\x82", b"matroska"))
    track_entry = _ebml_elem(
        b"\xae",
        _ebml_elem(b"\xd7", b"\x01") + _ebml_elem(b"\x86", codec_id),
    )
    tracks = _ebml_elem(b"\x16\x54\xae\x6b", track_entry)
    blocks = b"".join(
        _ebml_elem(b"\xa3", b"\x81\x00\x00\x80" + payload) for payload in payloads
    )
    cluster = _ebml_elem(b"\x1f\x43\xb6\x75", blocks)
    segment = _ebml_elem(b"\x18\x53\x80\x67", tracks + cluster)
    return ebml_hdr + segment


def _leb128(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _make_obu(obu_type: int, payload: bytes) -> bytes:
    header = ((obu_type & 0x0F) << 3) | 0x02  # obu_has_size_field = 1
    return bytes([header]) + _leb128(len(payload)) + payload


def _pack_bits(items: list[tuple[int, int]]) -> bytes:
    bits: list[int] = []
    for val, width in items:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)
    while len(bits) % 8:
        bits.append(0)
    out = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for b in bits[i : i + 8]:
            byte = (byte << 1) | b
        out.append(byte)
    return bytes(out)


def _ue_bits(val: int) -> list[tuple[int, int]]:
    code = val + 1
    width = code.bit_length() - 1
    return [(0, width), (code, width + 1)]


def test_ivf_roundtrip_vp9_and_av1():
    for fourcc, codec in ((b"VP90", "vp9"), (b"AV01", "av1")):
        hdr = write_ivf_header(fourcc, 128, 96, 30, 1, 2)
        assert len(hdr) == 32
        stream = hdr + write_ivf_frame(b"\xaa\xbb\xcc", 0) + write_ivf_frame(b"\x11\x22", 1)
        detected, packets = ivf_codec_packets(stream)
        assert detected == codec
        assert list(packets) == [b"\xaa\xbb\xcc", b"\x11\x22"]
        assert list(ivf_packets(stream)) == [b"\xaa\xbb\xcc", b"\x11\x22"]
        auto_codec, auto_units = stream_units(stream)
        assert auto_codec == codec
        assert list(auto_units) == [b"\xaa\xbb\xcc", b"\x11\x22"]

    with pytest.raises(ValueError):
        ivf_codec_packets(write_ivf_header(b"VP80", 64, 64))
    with pytest.raises(ValueError):
        stream_units(write_ivf_header(b"VP90", 64, 64) + write_ivf_frame(b"\x01", 0), codec="av1")


def test_vp9_superframe_splitting():
    f0, f1 = b"\x82\x00\x01", b"\x86\x02\x03\x04"
    marker = 0xC0 | (0 << 3) | 1  # 2 frames, 1-byte sizes
    superframe = f0 + f1 + bytes([marker, len(f0), len(f1), marker])
    assert list(split_superframe(superframe)) == [f0, f1]
    # Unmatched trailing byte in 0xC0..0xDF is treated as a regular single frame.
    plain = b"\x82\x01\x02\x03\xc1"
    assert list(split_superframe(plain)) == [plain]


def test_webm_vp9_and_av1_detection():
    vp9_webm = _make_minimal_webm(b"V_VP9", [b"\x82\x49\x83\x42", b"\x86\x01"])
    codec, pkts = webm_codec_packets(vp9_webm)
    assert codec == "vp9"
    assert list(pkts) == [b"\x82\x49\x83\x42", b"\x86\x01"]
    assert list(webm_packets(vp9_webm)) == [b"\x82\x49\x83\x42", b"\x86\x01"]
    c2, u2 = stream_units(vp9_webm)
    assert c2 == "vp9"
    assert list(u2) == [b"\x82\x49\x83\x42", b"\x86\x01"]

    av1_mkv = _make_minimal_webm(b"V_AV1", [_make_obu(1, b"\x00\x00"), _make_obu(6, b"\x10")])
    c3, u3 = stream_units(av1_mkv)
    assert c3 == "av1"
    assert len(list(u3)) == 2

    bad_mkv = _make_minimal_webm(b"V_MPEG4/ISO/AVC", [b"\x00\x00\x01\x65"])
    with pytest.raises(ValueError):
        webm_codec_packets(bad_mkv)


def test_h264_and_hevc_annex_b_framing_and_autodetect():
    # H.264: SPS + PPS + IDR (first_mb=0 -> bit 7 = 1) + second slice (first_mb>0 -> bit 7 = 0), then P slice.
    h264 = (
        b"\x00\x00\x00\x01\x67\x42\xc0\x0a"
        b"\x00\x00\x00\x01\x68\xce\x38\x80"
        b"\x00\x00\x00\x01\x65\x88\x84"
        b"\x00\x00\x01\x65\x40\x11"
        b"\x00\x00\x00\x01\x41\x9a\x22"
    )
    codec, units = stream_units(h264)
    assert codec == "h264"
    h264_aus = list(units)
    assert len(h264_aus) == 2
    assert b"\x67\x42" in h264_aus[0] and b"\x65\x40" in h264_aus[0]
    assert h264_aus[1].startswith(b"\x00\x00\x00\x01\x41")
    assert list(annex_b_units(h264)) == h264_aus

    # HEVC: VPS (32 -> 0x40 0x01) + SPS (33 -> 0x42 0x01) + PPS (34 -> 0x44 0x01)
    #       + IDR_W_RADL (19 -> 0x26 0x01) slice0 (first_slice=1 -> 0x80) + slice1 (first_slice=0 -> 0x00)
    #       + TRAIL_R (1 -> 0x02 0x01) slice0 (first_slice=1 -> 0x80)
    hevc = (
        b"\x00\x00\x00\x01\x40\x01\x0c\x01"
        b"\x00\x00\x00\x01\x42\x01\x01\x01"
        b"\x00\x00\x00\x01\x44\x01\xc1\x72"
        b"\x00\x00\x00\x01\x26\x01\xaf\x00"
        b"\x00\x00\x01\x26\x01\x10\x80"
        b"\x00\x00\x00\x01\x02\x01\xd0\x00"
    )
    codec, units = stream_units(hevc)
    assert codec == "hevc"
    hevc_aus = list(units)
    assert len(hevc_aus) == 2
    assert b"\x40\x01" in hevc_aus[0] and b"\x26\x01\x10" in hevc_aus[0]
    assert hevc_aus[1] == b"\x00\x00\x00\x01\x02\x01\xd0\x00"
    assert list(hevc_annex_b_units(hevc)) == hevc_aus


def test_av1_raw_obu_framing_and_autodetect():
    tu0 = _make_obu(2, b"") + _make_obu(1, b"\x00\x00\x00\x00") + _make_obu(6, b"\x11\x22\x33")
    tu1 = _make_obu(2, b"") + _make_obu(6, b"\x44\x55")
    raw = tu0 + tu1
    codec, units = stream_units(raw)
    assert codec == "av1"
    assert list(units) == [tu0, tu1]
    assert list(av1_obu_units(raw)) == [tu0, tu1]

    # Without temporal delimiters, consecutive frame OBUs split cleanly.
    no_td_0 = _make_obu(1, b"\x00\x00") + _make_obu(6, b"\xaa")
    no_td_1 = _make_obu(6, b"\xbb")
    assert list(av1_obu_units(no_td_0 + no_td_1)) == [no_td_0, no_td_1]

    with pytest.raises(ValueError):
        list(av1_obu_units(b"\x80\x00"))  # forbidden bit set


def test_header_dimension_parsers():
    # VP9 Profile 0 keyframe 1280x720
    vp9_kf = _pack_bits([
        (2, 2),          # frame_marker
        (0, 1), (0, 1),  # profile 0
        (0, 1),          # show_existing_frame
        (0, 1),          # KEY_FRAME
        (1, 1), (0, 1),  # show_frame, error_resilient
        (0x49, 8), (0x83, 8), (0x42, 8),
        (1, 3),          # color_space BT.601
        (0, 1),          # color_range
        (1279, 16),      # width - 1
        (719, 16),       # height - 1
    ])
    assert _vp9_keyframe_dimensions(vp9_kf) == (1280, 720)
    assert _vp9_keyframe_dimensions(b"\x86\x00\x00\x00\x00\x00\x00\x00\x00\x00") is None

    # H.264 High profile (100) SPS for 1920x1088 (120x68 MBs)
    sps_rbsp = _pack_bits([
        (100, 8), (0, 8), (40, 8),
        *_ue_bits(0),     # sps_id
        *_ue_bits(1),     # chroma_format_idc = 4:2:0
        *_ue_bits(0),     # bit_depth_luma_minus8
        *_ue_bits(0),     # bit_depth_chroma_minus8
        (0, 1),           # qpprime_y_zero_transform_bypass
        (0, 1),           # seq_scaling_matrix_present
        *_ue_bits(0),     # log2_max_frame_num_minus4
        *_ue_bits(0),     # pic_order_cnt_type
        *_ue_bits(0),     # log2_max_pic_order_cnt_lsb_minus4
        *_ue_bits(2),     # max_num_ref_frames
        (0, 1),           # gaps_in_frame_num
        *_ue_bits(119),   # pic_width_in_mbs_minus1 (120)
        *_ue_bits(67),    # pic_height_in_map_units_minus1 (68)
        (1, 1),           # frame_mbs_only_flag
    ])
    assert _h264_sps_mbs([b"\x00\x00\x00\x01\x67" + sps_rbsp]) == (120, 68)

    # AV1 Sequence Header OBU with reduced_still_picture_header=1 for 640x360
    seq_payload = _pack_bits([
        (0, 3),     # seq_profile
        (1, 1),     # still_picture
        (1, 1),     # reduced_still_picture_header
        (4, 5),     # seq_level_idx[0]
        (9, 4),     # frame_width_bits_minus_1 -> 10 bits
        (8, 4),     # frame_height_bits_minus_1 -> 9 bits
        (639, 10),  # max_frame_width_minus_1
        (359, 9),   # max_frame_height_minus_1
    ])
    assert _av1_sequence_dimensions([_make_obu(1, seq_payload)]) == (640, 360)


def test_cli_argument_validation(tmp_path):
    dummy = tmp_path / "clip.y4m"
    dummy.write_bytes(b"YUV4MPEG2 W16 H16 F30:1\n")
    out = tmp_path / "out.bin"

    with pytest.raises(SystemExit):
        main(["decode", str(dummy)])  # missing --md5 or --out
    with pytest.raises(SystemExit):
        main(["encode", str(dummy), "--codec", "vp9", "--profile", "main", "--out", str(out)])
    with pytest.raises(SystemExit):
        main(["encode", str(dummy), "--codec", "h264", "--profile", "baseline", "--target-bps", "100000", "--out", str(out)])
    with pytest.raises(SystemExit):
        main(["encode", str(dummy), "--codec", "h264", "--qp", "52", "--out", str(out)])
    with pytest.raises(SystemExit):
        main(["encode", str(dummy), "--codec", "av1", "--qp", "256", "--out", str(out)])


def test_pyproject_metadata_and_package_data_complete():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    desc = meta["project"]["description"]
    for token in ("VP9", "H.264", "HEVC", "AV1"):
        assert token in desc, f"pyproject.toml description missing {token}"

    packages = set(meta["tool"]["setuptools"]["packages"])
    pkg_data = meta["tool"]["setuptools"]["package-data"]
    exts = {".py", ".c", ".cpp", ".h", ".hpp", ".inc", ".bin"}

    missing = []
    for top in ("tensix_video", "kernels", "parsers"):
        for path in sorted((ROOT / top).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix not in exts:
                continue
            rel = path.relative_to(ROOT)
            if path.suffix == ".py":
                pkg = ".".join(rel.parent.parts)
                if pkg not in packages:
                    missing.append(rel.as_posix())
            else:
                matched = False
                for pkg, patterns in pkg_data.items():
                    pkg_path = Path(*pkg.split("."))
                    try:
                        sub = rel.relative_to(pkg_path).as_posix()
                    except ValueError:
                        continue
                    if any(fnmatch.fnmatch(sub, pat) for pat in patterns):
                        matched = True
                        break
                if not matched:
                    missing.append(rel.as_posix())
    assert missing == [], f"Files not covered by pyproject.toml: {missing}"
def test_av1_resize_up_dimension_priority():
    # IVF header reports initial 352x288 while Sequence Header OBU declares max 1280x720.
    seq_payload = _pack_bits([
        (0, 3),      # seq_profile
        (0, 1),      # still_picture
        (1, 1),      # reduced_still_picture_header
        (8, 5),      # seq_level_idx[0]
        (10, 4),     # frame_width_bits_minus_1 -> 11 bits
        (9, 4),      # frame_height_bits_minus_1 -> 10 bits
        (1279, 11),  # max_frame_width_minus_1
        (719, 10),   # max_frame_height_minus_1
    ])
    pkt = _make_obu(1, seq_payload) + _make_obu(6, b"\x00")
    ivf = write_ivf_header(b"AV01", 352, 288, 30, 1, 1) + write_ivf_frame(pkt, 0)
    assert _av1_stream_dimensions(ivf, [pkt]) == (1280, 720)
