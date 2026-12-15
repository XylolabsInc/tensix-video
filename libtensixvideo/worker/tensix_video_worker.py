#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Tensix Neo NPU runtime bridge worker for libtensixvideo (ABI v0.2.0).

Communicates with libtensixvideo.so over dedicated binary file descriptors
(default fd 3 for requests, fd 4 for responses) while redirecting stdout to
stderr so runtime logs never interfere with FFmpeg stdout muxers.

Supports hot-plugging codec backends via the built-in tensix_video package or
the TENSIX_VIDEO_PLUGINS environment variable:
    TENSIX_VIDEO_PLUGINS="decode:hevc=pkg.mod:HEVCDecoder,encode:vp9=pkg.mod:VP9Encoder"
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import importlib
import inspect
import json
import os
import struct
import sys
from typing import Any

TXV_MAGIC = 0x54585632
OP_DEC_OPEN = 1
OP_DEC_SEND = 2
OP_DEC_RECV = 3
OP_DEC_FLUSH = 4
OP_ENC_OPEN = 11
OP_ENC_SEND = 12
OP_ENC_RECV = 13
OP_ENC_FLUSH = 14
OP_CLOSE = 99

TENSIX_OK = 0
TENSIX_EAGAIN = -1
TENSIX_EOF = -2
TENSIX_EINVAL = -3
TENSIX_ENOMEM = -4
TENSIX_ENOSYS = -5
TENSIX_EBACKEND = -6
TENSIX_EIO = -7
TENSIX_ECODEC = -8

TENSIX_PKT_FLAG_KEY = 1 << 0
TENSIX_PKT_FLAG_CORRUPT = 1 << 1
TENSIX_FRAME_FLAG_KEY = 1 << 0
TENSIX_FRAME_FLAG_FORCE_KEY = 1 << 1
TXV_PKT_FLAG_EOF = 1 << 31
TENSIX_NOPTS_VALUE = -(1 << 63)

TENSIX_PICT_TYPE_NONE = 0
TENSIX_PICT_TYPE_I = 1
TENSIX_PICT_TYPE_P = 2
TENSIX_PICT_TYPE_B = 3


def _extend_sys_path() -> None:
    extra = os.environ.get("TENSIX_VIDEO_PYTHONPATH", "")
    if extra:
        for entry in reversed(extra.split(os.pathsep)):
            if entry and entry not in sys.path:
                sys.path.insert(0, entry)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.path.isfile(os.path.join(repo_root, "tensix_video", "__init__.py")):
        if repo_root not in sys.path:
            sys.path.append(repo_root)


def _read_exact(fd: int, length: int) -> bytes:
    buf = bytearray()
    while len(buf) < length:
        chunk = os.read(fd, length - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on IPC pipe")
        buf.extend(chunk)
    return bytes(buf)


def _write_all(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("short write on IPC pipe")
        sent += n


def _send_resp(fd: int, status: int, payload: bytes = b"") -> None:
    hdr = struct.pack("<IiQ", TXV_MAGIC, status, len(payload))
    _write_all(fd, hdr)
    if payload:
        _write_all(fd, payload)


def _load_class(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"invalid plugin spec {spec!r}; expected module:ClassName")
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def _parse_plugin_overrides() -> dict[tuple[str, str], str]:
    overrides: dict[tuple[str, str], str] = {}
    raw = os.environ.get("TENSIX_VIDEO_PLUGINS", "").strip()
    if not raw:
        return overrides
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item or ":" not in item.split("=", 1)[0]:
            continue
        key, target = item.split("=", 1)
        direction, codec = key.strip().split(":", 1)
        overrides[(direction.strip().lower(), codec.strip().lower())] = target.strip()
    return overrides


DEFAULT_BACKENDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("decode", "vp9"): ("tensix_video:VP9DecoderStreamed", "tensix_video:VP9Decoder"),
    ("decode", "h264"): ("tensix_video:H264MultiCoreDecoder", "tensix_video:H264Decoder"),
    ("decode", "hevc"): ("tensix_video:HEVCDecoder",),
    ("decode", "av1"): ("tensix_video:AV1Decoder",),
    ("encode", "h264"): ("tensix_video:H264MainEncoder", "tensix_video:H264Encoder"),
    ("encode", "vp9"): ("tensix_video:VP9Encoder",),
    ("encode", "hevc"): ("tensix_video:HEVCEncoder",),
    ("encode", "av1"): ("tensix_video:AV1Encoder",),
}


def resolve_backend_candidates(
    direction: str, codec: str, backend_hint: str | None
) -> tuple[list[tuple[str, Any]], bool]:
    overrides = _parse_plugin_overrides()
    key = (direction.lower(), codec.lower())
    explicit = False
    specs: list[str] = []

    if backend_hint and ":" in backend_hint:
        specs.append(backend_hint)
        explicit = True
    elif key in overrides:
        specs.append(overrides[key])
        explicit = True
    else:
        specs.extend(DEFAULT_BACKENDS.get(key, ()))

    loaded: list[tuple[str, Any]] = []
    last_err: Exception | None = None
    for spec in specs:
        try:
            loaded.append((spec, _load_class(spec)))
        except (ImportError, AttributeError) as exc:
            last_err = exc
            continue
    if not loaded:
        raise NotImplementedError(
            f"no Tensix Neo {direction} backend installed for codec '{codec}'"
            + (f" ({last_err})" if last_err else "")
        )
    return loaded, explicit


def resolve_backend(direction: str, codec: str, backend_hint: str | None) -> Any:
    loaded, _ = resolve_backend_candidates(direction, codec, backend_hint)
    return loaded[0][1]


def _is_annex_b(buf: bytes) -> bool:
    return buf.startswith(b"\x00\x00\x01") or buf.startswith(b"\x00\x00\x00\x01")


def _read_leb128(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    for i in range(8):
        if pos + i >= len(buf):
            raise ValueError("truncated LEB128")
        b = buf[pos + i]
        val |= (b & 0x7F) << (7 * i)
        if not (b & 0x80):
            return val, pos + i + 1
    raise ValueError("invalid LEB128")


def _extract_av1_seq_obu(extradata: bytes) -> bytes:
    """Extract Sequence Header OBU from raw OBU or ISO BMFF av1C extradata."""
    if not extradata:
        return b""
    # ISO BMFF av1C starts with marker=1, version=1 -> 0x81, followed by 3 config bytes.
    if extradata[0] == 0x81 and len(extradata) > 4:
        return extradata[4:]
    # Raw OBU: type = (byte0 >> 3) & 0x0f; OBU_SEQUENCE_HEADER == 1.
    if ((extradata[0] >> 3) & 0x0F) == 1:
        return extradata
    return b""


def _av1_packet_has_seq_obu(packet: bytes) -> bool:
    """Return True if an AV1 OBU packet already contains an OBU_SEQUENCE_HEADER."""
    pos = 0
    n = len(packet)
    while pos < n:
        hdr = packet[pos]
        pos += 1
        obu_type = (hdr >> 3) & 0x0F
        if obu_type == 1:
            return True
        if (hdr >> 2) & 1:
            pos += 1
        if (hdr >> 1) & 1:
            try:
                sz, pos = _read_leb128(packet, pos)
            except ValueError:
                return False
            pos += sz
        else:
            break
    return False


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def read_bits(self, n: int) -> int:
        if self._pos + n > len(self._data) * 8:
            raise ValueError("truncated bitstream header")
        val = 0
        for _ in range(n):
            byte = self._data[self._pos >> 3]
            bit = (byte >> (7 - (self._pos & 7))) & 1
            val = (val << 1) | bit
            self._pos += 1
        return val


def _parse_av1_seq_dims(buf: bytes) -> tuple[int, int] | None:
    """Parse max_frame_width/height from an AV1 Sequence Header OBU or av1C box."""
    if not buf:
        return None
    data = buf[4:] if (buf[0] == 0x81 and len(buf) > 4) else buf
    pos = 0
    n = len(data)
    while pos < n:
        hdr = data[pos]
        pos += 1
        obu_type = (hdr >> 3) & 0x0F
        if (hdr >> 2) & 1:
            pos += 1
        if (hdr >> 1) & 1:
            try:
                sz, pos = _read_leb128(data, pos)
            except ValueError:
                return None
            payload = data[pos : pos + sz]
            pos += sz
        else:
            payload = data[pos:]
            pos = n
        if obu_type != 1 or not payload:
            continue
        try:
            br = _BitReader(payload)
            _seq_profile = br.read_bits(3)
            _still_picture = br.read_bits(1)
            reduced = br.read_bits(1)
            if reduced:
                br.read_bits(5)
            else:
                timing = br.read_bits(1)
                dec_model = 0
                buf_delay_bits = 0
                if timing:
                    br.read_bits(64)
                    if br.read_bits(1):
                        lz = 0
                        while br.read_bits(1) == 0:
                            lz += 1
                        if lz > 0:
                            br.read_bits(lz)
                    dec_model = br.read_bits(1)
                    if dec_model:
                        buf_delay_bits = br.read_bits(5) + 1
                        br.read_bits(32 + 5 + 5)
                disp_delay = br.read_bits(1)
                op_cnt = br.read_bits(5) + 1
                for _ in range(op_cnt):
                    br.read_bits(12)
                    lvl = br.read_bits(5)
                    if lvl > 7:
                        br.read_bits(1)
                    if dec_model and br.read_bits(1):
                        br.read_bits(2 * buf_delay_bits + 1)
                    if disp_delay and br.read_bits(1):
                        br.read_bits(4)
            w_bits = br.read_bits(4) + 1
            h_bits = br.read_bits(4) + 1
            max_w = br.read_bits(w_bits) + 1
            max_h = br.read_bits(h_bits) + 1
            if 1 <= max_w <= 8192 and 1 <= max_h <= 8192:
                return max_w, max_h
        except ValueError:
            return None
    return None


def _parse_vp9_keyframe_dims(packet: bytes) -> tuple[int, int] | None:
    """Read frame width/height from a VP9 Profile 0 keyframe uncompressed header."""
    if len(packet) < 10:
        return None
    try:
        br = _BitReader(packet)
        if br.read_bits(2) != 2:
            return None
        p_lo = br.read_bits(1)
        p_hi = br.read_bits(1)
        profile = (p_hi << 1) | p_lo
        if profile == 3:
            br.read_bits(1)
        if br.read_bits(1):  # show_existing_frame
            return None
        frame_type = br.read_bits(1)
        if frame_type != 0:
            return None
        br.read_bits(2)  # show_frame, error_resilient_mode
        if br.read_bits(24) != 0x498342:
            return None
        if profile >= 2:
            br.read_bits(1)
        color_space = br.read_bits(3)
        if color_space != 7:
            br.read_bits(1)
            if profile in (1, 3):
                br.read_bits(3)
        elif profile in (1, 3):
            br.read_bits(1)
        w = br.read_bits(16) + 1
        h = br.read_bits(16) + 1
        if 1 <= w <= 8192 and 1 <= h <= 8192:
            return w, h
    except ValueError:
        return None
    return None


@dataclass
class _NormalizedFrame:
    width: int
    height: int
    i420: bytes
    poc: int = 0
    identity: int = 0
    keyframe: bool | None = None
    pict_type: int | None = None


class _VP9StreamedAdapter:
    """Adapter presenting VP9DecoderStreamed via the worker submit/drain/close API."""

    def __init__(
        self,
        cls: Any,
        device: Any,
        *,
        max_width: int = 0,
        max_height: int = 0,
        max_input: int = 0,
    ) -> None:
        self._cls = cls
        self._device = device
        self._largest_frame = max(131072, int(max_input))
        self._dec: Any = None
        self._seq = 0
        if max_width > 0 and max_height > 0:
            self._dec = cls(device, int(max_width), int(max_height), largest_frame=self._largest_frame)

    def submit(self, unit: bytes) -> list[_NormalizedFrame]:
        from tensix_video.containers import split_superframe

        out: list[_NormalizedFrame] = []
        for subframe in split_superframe(unit):
            if self._dec is None:
                dims = _parse_vp9_keyframe_dims(subframe)
                if dims is None:
                    raise ValueError("VP9 streamed decoder requires dimensions or an initial keyframe")
                w, h = dims
                self._dec = self._cls(
                    self._device, w, h, largest_frame=max(self._largest_frame, len(subframe))
                )
            fr = self._dec.decode_frame(subframe)
            self._seq += 1
            if fr.shown and fr.i420:
                is_key = int(fr.frame_type) == 0
                out.append(
                    _NormalizedFrame(
                        width=int(fr.width),
                        height=int(fr.height),
                        i420=bytes(fr.i420),
                        poc=self._seq,
                        identity=self._seq,
                        keyframe=is_key,
                        pict_type=TENSIX_PICT_TYPE_I if is_key else TENSIX_PICT_TYPE_P,
                    )
                )
        return out

    def drain(self) -> list[_NormalizedFrame]:
        return []

    def close(self) -> None:
        if self._dec is not None:
            try:
                self._dec.close()
            finally:
                self._dec = None


class _HEVCDecoderAdapter:
    """Adapter presenting HEVCDecoder (decode/flush) via submit/drain/close."""

    def __init__(
        self,
        cls: Any,
        device: Any,
        *,
        extradata: bytes = b"",
        max_input: int = 0,
    ) -> None:
        self._max_au_bytes = max(131072, int(max_input))
        geom = None
        if extradata and _is_annex_b(extradata):
            try:
                from tensix_video.hevc_decoder import stream_geometry
                geom = stream_geometry(extradata)
            except ValueError:
                geom = None
        self._dec = cls(device=device, geometry=geom, max_au_bytes=self._max_au_bytes)

    def submit(self, unit: bytes) -> list[Any]:
        if getattr(self._dec, "_geometry", None) is None and unit:
            from tensix_video.hevc_decoder import stream_geometry
            self._dec._configure(stream_geometry(unit), max(self._max_au_bytes, len(unit)))
        return self._dec.decode(unit)

    def drain(self) -> list[Any]:
        return self._dec.flush()

    def close(self) -> None:
        if self._dec is not None:
            try:
                self._dec.close()
            finally:
                self._dec = None


class _AV1DecoderAdapter:
    """Adapter presenting AV1Decoder (decode_packet) via submit/drain/close."""

    def __init__(
        self,
        cls: Any,
        device: Any,
        *,
        max_width: int = 0,
        max_height: int = 0,
        extradata: bytes = b"",
    ) -> None:
        self._cls = cls
        self._device = device
        self._dec: Any = None
        self._seq = 0
        w, h = int(max_width), int(max_height)
        if (w <= 0 or h <= 0) and extradata:
            dims = _parse_av1_seq_dims(extradata)
            if dims is not None:
                w, h = dims
        if w > 0 and h > 0:
            self._dec = cls(device, w, h)

    def submit(self, unit: bytes) -> list[_NormalizedFrame]:
        if self._dec is None:
            dims = _parse_av1_seq_dims(unit)
            if dims is None:
                raise ValueError("AV1 decoder requires dimensions or an initial Sequence Header OBU")
            self._dec = self._cls(self._device, dims[0], dims[1])
        self._seq += 1
        frames = self._dec.decode_packet(unit, identity=self._seq)
        out: list[_NormalizedFrame] = []
        for fr in frames:
            if getattr(fr, "show", 1) and fr.i420:
                is_key = int(getattr(fr, "frame_type", 1)) == 0
                out.append(
                    _NormalizedFrame(
                        width=int(fr.width),
                        height=int(fr.height),
                        i420=bytes(fr.i420),
                        poc=int(getattr(fr, "poc", 0)),
                        identity=int(getattr(fr, "identity", self._seq)),
                        keyframe=is_key,
                        pict_type=TENSIX_PICT_TYPE_I if is_key else TENSIX_PICT_TYPE_P,
                    )
                )
        return out

    def drain(self) -> list[_NormalizedFrame]:
        return []

    def close(self) -> None:
        if self._dec is not None:
            try:
                self._dec.close()
            finally:
                self._dec = None


# ---------------------------------------------------------------------------
# Container and bitstream parameter-set header builders (no pixel math).
# Used at enc_open() when AV_CODEC_FLAG_GLOBAL_HEADER is requested and the
# codec backend does not expose a dedicated get_extradata() method.
# ---------------------------------------------------------------------------

class _BitWriter:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._bits = 0

    def put_bits(self, val: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            self._cur = (self._cur << 1) | ((val >> i) & 1)
            self._bits += 1
            if self._bits == 8:
                self._buf.append(self._cur)
                self._cur = 0
                self._bits = 0

    def put_bit(self, val: int) -> None:
        self.put_bits(1 if val else 0, 1)

    def put_ue(self, val: int) -> None:
        v = val + 1
        blen = v.bit_length()
        if blen > 1:
            self.put_bits(0, blen - 1)
        self.put_bits(v, blen)

    def put_se(self, val: int) -> None:
        self.put_ue(2 * val - 1 if val > 0 else -2 * val)

    def finish_rbsp(self) -> bytes:
        self.put_bit(1)
        if self._bits:
            self.put_bits(0, 8 - self._bits)
        return bytes(self._buf)


def _rbsp_to_ebsp(rbsp: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(0x03)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def _parse_level_idc(level_str: str, default_idc: int, scale: int = 10) -> int:
    s = (level_str or "").strip().lower()
    if not s or s == "auto":
        return default_idc
    try:
        if "." in s:
            major, minor = s.split(".", 1)
            val = int(major) * scale + int(minor) * (scale // 10)
            return max(10, min(255, val))
        v = int(s)
        return max(10, min(255, v))
    except ValueError:
        return default_idc


def _choose_h264_level(cols: int, rows: int, fps_num: int, fps_den: int) -> int:
    mbs = cols * rows
    mbps = (mbs * fps_num + max(1, fps_den) - 1) // max(1, fps_den)
    # Standard Annex A table (max_mbs, max_mbps, level_idc)
    table = (
        (99, 1485, 10),
        (396, 3000, 11),
        (396, 6000, 12),
        (396, 11880, 13),
        (396, 11880, 20),
        (792, 19800, 21),
        (1620, 20250, 22),
        (1620, 40500, 30),
        (3600, 108000, 31),
        (5120, 216000, 32),
        (8192, 245760, 40),
        (8192, 245760, 41),
        (8704, 522240, 42),
        (22080, 589824, 50),
        (36864, 983040, 51),
    )
    for max_mbs, max_mbps, idc in table:
        if mbs <= max_mbs and mbps <= max_mbps:
            return idc
    return 51


def _build_h264_extradata(
    width: int,
    height: int,
    fps_num: int,
    fps_den: int,
    qp: int,
    profile: str,
    level: str,
    cabac: bool = True,
) -> bytes:
    cols = (width + 15) // 16
    rows = (height + 15) // 16
    prof_l = (profile or "").strip().lower()
    if prof_l in ("baseline", "constrained_baseline"):
        profile_idc = 66
        constraints = 0xC0
        use_cabac = False
    elif prof_l == "high":
        profile_idc = 100
        constraints = 0x00
        use_cabac = True
    else:
        use_cabac = cabac
        profile_idc = 77 if use_cabac else 66
        constraints = 0x40 if use_cabac else 0xC0

    level_idc = _parse_level_idc(level, _choose_h264_level(cols, rows, fps_num, fps_den), 10)
    crop_right = (16 * cols - width) // 2
    crop_bottom = (16 * rows - height) // 2

    # SPS (NAL 0x67)
    w = _BitWriter()
    w.put_bits(profile_idc, 8)
    w.put_bits(constraints, 8)
    w.put_bits(level_idc, 8)
    w.put_ue(0)  # seq_parameter_set_id
    if profile_idc == 100:
        w.put_ue(1)  # chroma_format_idc = 1 (4:2:0)
        w.put_ue(0)  # bit_depth_luma_minus8
        w.put_ue(0)  # bit_depth_chroma_minus8
        w.put_bit(0)  # qpprime_y_zero_transform_bypass_flag
        w.put_bit(0)  # seq_scaling_matrix_present_flag
    w.put_ue(0)  # log2_max_frame_num_minus4
    w.put_ue(2)  # pic_order_cnt_type
    w.put_ue(1)  # max_num_ref_frames
    w.put_bit(0)  # gaps_in_frame_num_value_allowed_flag
    w.put_ue(cols - 1)
    w.put_ue(rows - 1)
    w.put_bits(3, 2)  # frame_mbs_only_flag=1, direct_8x8_inference_flag=1
    has_crop = 1 if (crop_right or crop_bottom) else 0
    w.put_bit(has_crop)
    if has_crop:
        w.put_ue(0)
        w.put_ue(crop_right)
        w.put_ue(0)
        w.put_ue(crop_bottom)
    w.put_bit(1)  # vui_parameters_present_flag
    w.put_bits(1, 5)  # timing_info_present_flag=1 (all preceding VUI flags 0)
    w.put_bits(max(1, fps_den), 32)
    w.put_bits(max(1, 2 * fps_num), 32)
    w.put_bit(1)  # fixed_frame_rate_flag
    w.put_bits(0, 4)  # no HRD / pic_struct / bitstream_restriction
    sps = b"\x00\x00\x00\x01\x67" + _rbsp_to_ebsp(w.finish_rbsp())

    # PPS (NAL 0x68)
    p = _BitWriter()
    p.put_ue(0)  # pic_parameter_set_id
    p.put_ue(0)  # seq_parameter_set_id
    p.put_bits(2 if use_cabac else 0, 2)  # entropy_coding_mode_flag, bottom_field=0
    p.put_ue(0)  # num_slice_groups_minus1
    p.put_ue(0)  # num_ref_idx_l0_default_active_minus1
    p.put_ue(0)  # num_ref_idx_l1_default_active_minus1
    p.put_bits(0, 3)  # no weighted prediction
    p.put_se(max(0, min(51, qp)) - 26)  # pic_init_qp_minus26
    p.put_se(0)  # pic_init_qs_minus26
    p.put_se(0)  # chroma_qp_index_offset
    p.put_bits(4, 3)  # deblocking_filter_control_present_flag=1
    pps = b"\x00\x00\x00\x01\x68" + _rbsp_to_ebsp(p.finish_rbsp())

    return sps + pps


def _hevc_write_ptl(w: _BitWriter, level_idc: int) -> None:
    w.put_bits(0, 2)
    w.put_bit(0)
    w.put_bits(1, 5)  # Main profile
    w.put_bits(0x40000000, 32)
    w.put_bit(1)
    w.put_bit(0)
    w.put_bit(1)
    w.put_bit(1)
    w.put_bits(0, 22)
    w.put_bits(0, 22)
    w.put_bits(level_idc & 0xFF, 8)


def _build_hevc_extradata(width: int, height: int, qp: int, level: str) -> bytes:
    pic_w = ((width + 15) // 16) * 16
    pic_h = ((height + 15) // 16) * 16
    luma_samples = pic_w * pic_h
    default_lvl = 63 if luma_samples <= 122880 else (93 if luma_samples <= 983040 else 120)
    level_idc = _parse_level_idc(level, default_lvl, 30)

    # VPS (NAL type 32 -> header 0x40 0x01)
    v = _BitWriter()
    v.put_bits(0, 4)
    v.put_bit(1)
    v.put_bit(1)
    v.put_bits(0, 6)
    v.put_bits(0, 3)
    v.put_bit(1)
    v.put_bits(0xFFFF, 16)
    _hevc_write_ptl(v, level_idc)
    v.put_bit(0)
    v.put_ue(1)
    v.put_ue(0)
    v.put_ue(0)
    v.put_bits(0, 6)
    v.put_ue(0)
    v.put_bit(0)
    v.put_bit(0)
    vps = b"\x00\x00\x00\x01\x40\x01" + _rbsp_to_ebsp(v.finish_rbsp())

    # SPS (NAL type 33 -> header 0x42 0x01)
    s = _BitWriter()
    s.put_bits(0, 4)
    s.put_bits(0, 3)
    s.put_bit(1)
    _hevc_write_ptl(s, level_idc)
    s.put_ue(0)
    s.put_ue(1)  # chroma_format_idc = 1 (4:2:0)
    s.put_ue(pic_w)
    s.put_ue(pic_h)
    crop = (width != pic_w) or (height != pic_h)
    s.put_bit(1 if crop else 0)
    if crop:
        s.put_ue(0)
        s.put_ue((pic_w - width) // 2)
        s.put_ue(0)
        s.put_ue((pic_h - height) // 2)
    s.put_ue(0)  # bit_depth_luma_minus8
    s.put_ue(0)  # bit_depth_chroma_minus8
    s.put_ue(4)  # log2_max_pic_order_cnt_lsb_minus4
    s.put_bit(0)
    s.put_ue(1)
    s.put_ue(0)
    s.put_ue(0)
    s.put_ue(0)  # log2_min_luma_coding_block_size_minus3
    s.put_ue(1)  # log2_diff_max_min_luma_coding_block_size
    s.put_ue(0)  # log2_min_luma_transform_block_size_minus2
    s.put_ue(1)  # log2_diff_max_min_luma_transform_block_size
    s.put_ue(1)  # max_transform_hierarchy_depth_inter
    s.put_ue(1)  # max_transform_hierarchy_depth_intra
    s.put_bit(0)
    s.put_bit(0)
    s.put_bit(0)
    s.put_bit(0)
    s.put_ue(1)  # num_short_term_ref_pic_sets
    s.put_ue(1)  # num_negative_pics
    s.put_ue(0)  # num_positive_pics
    s.put_ue(0)  # delta_poc_s0_minus1[0]
    s.put_bit(1)  # used_by_curr_pic_s0_flag[0]
    s.put_bit(0)
    s.put_bit(0)
    s.put_bit(0)
    s.put_bit(0)
    s.put_bit(0)
    sps = b"\x00\x00\x00\x01\x42\x01" + _rbsp_to_ebsp(s.finish_rbsp())

    # PPS (NAL type 34 -> header 0x44 0x01)
    p = _BitWriter()
    p.put_ue(0)
    p.put_ue(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bits(0, 3)
    p.put_bit(0)
    p.put_bit(0)
    p.put_ue(0)
    p.put_ue(0)
    p.put_se(max(0, min(51, qp)) - 26)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_se(0)
    p.put_se(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_bit(1)  # deblocking_filter_control_present_flag
    p.put_bit(0)
    p.put_bit(0)
    p.put_se(0)
    p.put_se(0)
    p.put_bit(0)
    p.put_bit(0)
    p.put_ue(0)
    p.put_bit(0)
    p.put_bit(0)
    pps = b"\x00\x00\x00\x01\x44\x01" + _rbsp_to_ebsp(p.finish_rbsp())

    return vps + sps + pps


def _leb128_encode(val: int) -> bytes:
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _build_av1_extradata(width: int, height: int) -> bytes:
    w = _BitWriter()
    w.put_bits(0, 3)  # seq_profile = 0 (Main)
    w.put_bit(0)  # still_picture = 0
    w.put_bit(0)  # reduced_still_picture_header = 0
    w.put_bit(0)  # timing_info_present_flag = 0
    w.put_bit(0)  # initial_display_delay_present_flag = 0
    w.put_bits(0, 5)  # operating_points_cnt_minus_1 = 0
    w.put_bits(0, 12)  # operating_point_idc[0] = 0
    w.put_bits(31, 5)  # seq_level_idx[0] = 31
    w.put_bit(0)  # seq_tier[0] = 0
    w.put_bits(11, 4)  # frame_width_bits_minus_1 = 11 (12 bits)
    w.put_bits(11, 4)  # frame_height_bits_minus_1 = 11 (12 bits)
    w.put_bits(width - 1, 12)
    w.put_bits(height - 1, 12)
    w.put_bit(0)  # frame_id_numbers_present_flag = 0
    w.put_bit(0)  # use_128x128_superblock = 0
    w.put_bit(0)  # enable_filter_intra = 0
    w.put_bit(0)  # enable_intra_edge_filter = 0
    w.put_bit(0)  # enable_interintra_compound = 0
    w.put_bit(0)  # enable_masked_compound = 0
    w.put_bit(0)  # enable_warped_motion = 0
    w.put_bit(0)  # enable_dual_filter = 0
    w.put_bit(0)  # enable_order_hint = 0
    w.put_bit(0)  # seq_choose_screen_content_tools = 0
    w.put_bit(0)  # seq_force_screen_content_tools = 0
    w.put_bit(0)  # enable_superres = 0
    w.put_bit(0)  # enable_cdef = 0
    w.put_bit(0)  # enable_restoration = 0
    w.put_bit(0)  # high_bitdepth = 0 (8-bit)
    w.put_bit(0)  # mono_chrome = 0 (4:2:0)
    w.put_bit(0)  # color_description_present_flag = 0
    w.put_bit(0)  # color_range = 0
    w.put_bits(0, 2)  # chroma_sample_position = 0
    w.put_bit(0)  # separate_uv_delta_q = 0
    w.put_bit(0)  # film_grain_params_present = 0
    body = w.finish_rbsp()
    return b"\x0a" + _leb128_encode(len(body)) + body


def _resolve_effective_qp(codec: str, opts: dict[str, Any]) -> int:
    """Resolve effective quantizer from qp / crf / rc_mode / qmin / qmax."""
    qp = int(opts.get("qp", -1))
    crf = int(opts.get("crf", -1))
    qmin = int(opts.get("qmin", -1))
    qmax = int(opts.get("qmax", -1))
    rc_mode = str(opts.get("rc_mode", "auto")).lower()

    is_avc_hevc = codec in ("h264", "hevc")
    max_q = 51 if is_avc_hevc else 255

    if qp >= 0:
        eff = qp
    elif crf >= 0:
        eff = crf if is_avc_hevc else min(255, crf * 4)
    elif rc_mode == "crf":
        if codec == "h264":
            eff = 23
        elif codec == "hevc":
            eff = 28
        else:
            eff = 32 * 4
    else:
        eff = 26 if is_avc_hevc else 96

    if qmin >= 0:
        eff = max(eff, qmin)
    if qmax >= 0:
        eff = min(eff, qmax)
    return max(0, min(max_q, eff))


def _filter_kwargs(callable_obj: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pass only keyword arguments accepted by callable_obj (or all if **kwargs)."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return candidate_kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return candidate_kwargs
    return {k: v for k, v in candidate_kwargs.items() if k in params}


class WorkerSession:
    def __init__(self) -> None:
        self.device: Any = None
        self.decoder: Any = None
        self.encoder: Any = None
        self.enc_force_key_kwarg: str | None = None
        self.enc_accepts_meta: bool = False
        self.codec: str = ""
        self.open_opts: dict[str, Any] = {}
        self.extradata: bytes = b""
        self.enc_extradata: bytes = b""
        self.extradata_sent: bool = False
        self.out_queue: deque[Any] = deque()
        self.eof: bool = False
        self.submit_seq: int = 0
        self.pkt_meta_by_id: dict[int, tuple[int, int, int, int]] = {}
        self.eff_qp: int = 26
        self.recon_md5_path: str = os.environ.get("TENSIX_VIDEO_RECON_MD5_OUT", "").strip()
        self.recon_i420_path: str = os.environ.get("TENSIX_VIDEO_RECON_OUT", "").strip()
        self.recon_frame_idx: int = 0
        self.recon_md5_fp: Any = None
        self.recon_i420_fp: Any = None

    def close(self) -> None:
        if self.decoder is not None:
            try:
                self.decoder.close()
            finally:
                self.decoder = None
        if self.encoder is not None:
            try:
                self.encoder.close()
            finally:
                self.encoder = None
        if self.device is not None:
            try:
                import ttnn
                ttnn.close_device(self.device)
            finally:
                self.device = None
        if self.recon_md5_fp is not None:
            self.recon_md5_fp.close()
            self.recon_md5_fp = None
        if self.recon_i420_fp is not None:
            self.recon_i420_fp.close()
            self.recon_i420_fp = None
        self.out_queue.clear()
        self.pkt_meta_by_id.clear()
        self.eof = False
        self.submit_seq = 0
        self.extradata_sent = False
        self.enc_extradata = b""
        self.enc_force_key_kwarg = None
        self.enc_accepts_meta = False

    def _open_device(self, device_id: int, *, use_legacy_l1: bool = False) -> Any:
        if use_legacy_l1:
            from tensix_video import open_decoder_device
            dev = open_decoder_device(device_id=device_id)
        else:
            import ttnn
            dev = ttnn.open_device(device_id=device_id)
        if hasattr(dev, "enable_program_cache"):
            dev.enable_program_cache()
        return dev

    def _instantiate_decoder(self, spec: str, cls: Any) -> Any:
        opts = self.open_opts
        codec = opts["codec"]
        device_id = int(opts.get("device_id", 0))
        max_w = int(opts.get("max_width", 0))
        max_h = int(opts.get("max_height", 0))
        max_in = int(opts.get("max_input_bytes", 0))
        requires_device = bool(getattr(cls, "REQUIRES_DEVICE", True))

        is_vp9_streamed = (
            cls.__module__ == "tensix_video.vp9_decoder_streamed" and cls.__name__ == "VP9DecoderStreamed"
        )
        is_h264_mc = (
            cls.__module__ == "tensix_video.h264_decoder_grid" and cls.__name__ == "H264Decoder"
        )
        is_hevc_builtin = (
            cls.__module__ == "tensix_video.hevc_decoder" and cls.__name__ == "HEVCDecoder"
        )
        is_av1_builtin = (
            cls.__module__ == "tensix_video.av1_decoder" and cls.__name__ == "AV1Decoder"
        )
        use_default_dev = (
            bool(getattr(cls, "OPEN_DEVICE_DEFAULT", False))
            or is_vp9_streamed
            or is_h264_mc
            or is_hevc_builtin
            or is_av1_builtin
        )

        if requires_device:
            self.device = self._open_device(device_id, use_legacy_l1=not use_default_dev)

        try:
            if is_vp9_streamed:
                return _VP9StreamedAdapter(
                    cls, self.device, max_width=max_w, max_height=max_h, max_input=max_in
                )
            if is_hevc_builtin:
                return _HEVCDecoderAdapter(
                    cls, self.device, extradata=self.extradata, max_input=max_in
                )
            if is_av1_builtin:
                return _AV1DecoderAdapter(
                    cls,
                    self.device,
                    max_width=max_w,
                    max_height=max_h,
                    extradata=self.extradata,
                )
            if is_h264_mc:
                if max_w > 0 and max_h > 0:
                    w_mbs = (max_w + 15) // 16
                    h_mbs = (max_h + 15) // 16
                    mbs = w_mbs * h_mbs
                else:
                    w_mbs, mbs = 22, 396
                return cls(
                    device=self.device,
                    max_mbs=mbs,
                    width_mbs=w_mbs,
                    max_input=max(131072, max_in),
                )

            kwargs: dict[str, Any] = {}
            if requires_device:
                kwargs["device"] = self.device
            if codec == "vp9":
                if 0 < max_w <= 352 and 0 < max_h <= 288:
                    kwargs["max_width"] = max_w
                    kwargs["max_height"] = max_h
                if max_in > 0:
                    kwargs["max_input"] = max(32768, max_in)
            elif codec == "h264":
                if max_w > 0 and max_h > 0:
                    kwargs["max_width"] = max_w
                    kwargs["max_height"] = max_h
                    w_mbs = (max_w + 15) // 16
                    mbs = w_mbs * ((max_h + 15) // 16)
                    if 1 <= mbs <= 8160:
                        kwargs["max_mbs"] = mbs
                        kwargs["width_mbs"] = w_mbs
                if max_in > 0:
                    kwargs["max_input"] = max(49152, max_in)
            else:
                if max_w > 0:
                    kwargs["max_width"] = max_w
                if max_h > 0:
                    kwargs["max_height"] = max_h
                if max_in > 0:
                    kwargs["max_input"] = max_in

            if not requires_device:
                kwargs["codec"] = codec
                kwargs["extradata"] = self.extradata
                if max_w > 0:
                    kwargs["max_width"] = max_w
                if max_h > 0:
                    kwargs["max_height"] = max_h

            filtered = _filter_kwargs(cls.__init__, kwargs)
            return cls(**filtered)
        except BaseException:
            if self.device is not None:
                import ttnn
                ttnn.close_device(self.device)
                self.device = None
            raise

    def _open_decoder_instance(self) -> None:
        opts = self.open_opts
        codec = opts["codec"]
        candidates, explicit = resolve_backend_candidates("decode", codec, opts.get("backend"))
        last_err: BaseException | None = None
        for idx, (spec, cls) in enumerate(candidates):
            try:
                self.decoder = self._instantiate_decoder(spec, cls)
                return
            except BaseException as exc:
                last_err = exc
                if explicit or idx + 1 >= len(candidates):
                    raise
        assert last_err is not None
        raise last_err

    def dec_open(self, opts: dict[str, Any], extradata: bytes) -> None:
        self.close()
        self.codec = opts["codec"]
        self.open_opts = dict(opts)
        self.extradata = extradata
        self.extradata_sent = False
        self._open_decoder_instance()

    def _pop_pkt_meta(self, ident: int, fallback: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        if ident in self.pkt_meta_by_id:
            return self.pkt_meta_by_id.pop(ident)
        if ident == 0 and self.pkt_meta_by_id:
            oldest_key = next(iter(self.pkt_meta_by_id))
            return self.pkt_meta_by_id.pop(oldest_key)
        return fallback

    def dec_send(self, pts: int, dts: int, duration: int, flags: int, data: bytes) -> None:
        if self.decoder is None:
            raise RuntimeError("decoder is not open")

        if (flags & TXV_PKT_FLAG_EOF) or len(data) == 0:
            if not self.eof:
                frames = self.decoder.drain()
                for fr in frames:
                    ident = int(getattr(fr, "identity", 0))
                    m_pts, m_dts, m_dur, m_flags = self._pop_pkt_meta(
                        ident, (TENSIX_NOPTS_VALUE, TENSIX_NOPTS_VALUE, 0, 0)
                    )
                    self.out_queue.append((fr, m_pts, m_dts, m_dur, m_flags))
                self.eof = True
            return

        unit = data
        if not self.extradata_sent and self.extradata:
            if self.codec in ("h264", "hevc") and _is_annex_b(self.extradata):
                if not unit.startswith(self.extradata):
                    unit = self.extradata + unit
                self.extradata_sent = True
            elif self.codec == "av1":
                seq_obu = _extract_av1_seq_obu(self.extradata)
                if seq_obu and len(unit) > 0 and not _av1_packet_has_seq_obu(unit):
                    unit = seq_obu + unit
                self.extradata_sent = True

        self.submit_seq += 1
        self.pkt_meta_by_id[self.submit_seq] = (pts, dts, duration, flags)
        frames = self.decoder.submit(unit)
        for fr in frames:
            ident = int(getattr(fr, "identity", 0))
            if self.codec == "vp9":
                self.pkt_meta_by_id.pop(self.submit_seq, None)
                m_pts, m_dts, m_dur, m_flags = pts, dts, duration, flags
            else:
                m_pts, m_dts, m_dur, m_flags = self._pop_pkt_meta(
                    ident, (pts, dts, duration, flags)
                )
            self.out_queue.append((fr, m_pts, m_dts, m_dur, m_flags))

    def dec_recv(self) -> tuple[int, bytes]:
        if self.out_queue:
            fr, m_pts, m_dts, m_dur, m_flags = self.out_queue.popleft()
            fr_pts = getattr(fr, "pts", None)
            if fr_pts is None:
                fr_pts = m_pts
            fr_dts = getattr(fr, "dts", None)
            if fr_dts is None:
                fr_dts = m_dts
            fr_dur = int(getattr(fr, "duration", m_dur) or m_dur)
            is_key = getattr(fr, "keyframe", None)
            if is_key is None:
                is_key = bool(m_flags & TENSIX_PKT_FLAG_KEY)
            raw_pt = getattr(fr, "pict_type", None)
            pict_type = int(raw_pt) if raw_pt is not None else (
                TENSIX_PICT_TYPE_I if is_key else TENSIX_PICT_TYPE_P
            )
            fr_flags = TENSIX_FRAME_FLAG_KEY if is_key else 0
            hdr = struct.pack(
                "<iiiiqqqIIiiiiii",
                int(fr.width),
                int(fr.height),
                int(getattr(fr, "poc", 0)),
                int(getattr(fr, "identity", 0)),
                int(fr_pts),
                int(fr_dts),
                int(fr_dur),
                int(pict_type),
                int(fr_flags),
                int(getattr(fr, "color_range", 0)),
                int(getattr(fr, "color_primaries", 2)),
                int(getattr(fr, "color_trc", 2)),
                int(getattr(fr, "colorspace", 2)),
                int(getattr(fr, "sar_num", 0)),
                int(getattr(fr, "sar_den", 1)),
            )
            return TENSIX_OK, hdr + bytes(fr.i420)
        if self.eof:
            return TENSIX_EOF, b""
        return TENSIX_EAGAIN, b""

    def dec_flush(self) -> None:
        if not self.open_opts:
            return
        if self.decoder is not None and callable(getattr(self.decoder, "flush", None)):
            self.decoder.flush()
            self.out_queue.clear()
            self.pkt_meta_by_id.clear()
            self.eof = False
            self.submit_seq = 0
            self.extradata_sent = False
            return
        opts = dict(self.open_opts)
        extra = self.extradata
        self.dec_open(opts, extra)

    def _compute_global_headers(self) -> bytes:
        opts = self.open_opts
        if not int(opts.get("global_header", 0)):
            return b""

        if self.encoder is not None:
            get_ed = getattr(self.encoder, "get_extradata", None)
            if callable(get_ed):
                ed = get_ed()
                if ed:
                    return bytes(ed)
            ed_attr = getattr(self.encoder, "extradata", None)
            if ed_attr:
                return bytes(ed_attr)

        codec = self.codec
        w = int(opts["width"])
        h = int(opts["height"])
        fps_num = max(1, int(opts.get("fps_num", 30)))
        fps_den = max(1, int(opts.get("fps_den", 1)))
        profile = str(opts.get("profile", "") or "")
        level = str(opts.get("level", "") or "")
        init_qp = int(getattr(self.encoder, "_init_qp", self.eff_qp))

        if codec == "h264":
            cabac = bool(getattr(self.encoder, "USE_CABAC", True))
            # Legacy Baseline H264Encoder is CAVLC (no CABAC); H264MainEncoder is Main+CABAC.
            if self.encoder is not None and type(self.encoder).__module__ == "tensix_video.encoder":
                cabac = False
            return _build_h264_extradata(w, h, fps_num, fps_den, init_qp, profile, level, cabac=cabac)
        if codec == "hevc":
            return _build_hevc_extradata(w, h, init_qp, level)
        if codec == "av1":
            return _build_av1_extradata(w, h)
        return b""

    def _instantiate_encoder(self, cls: Any) -> Any:
        opts = self.open_opts
        codec = opts["codec"]
        width = int(opts["width"])
        height = int(opts["height"])
        eff_qp = self.eff_qp
        fps_num = max(1, int(opts.get("fps_num", 30)))
        fps_den = max(1, int(opts.get("fps_den", 1)))
        device_id = int(opts.get("device_id", 0))
        want_recon = bool(opts.get("return_recon", 0)) or bool(self.recon_md5_path) or bool(self.recon_i420_path)
        requires_device = bool(getattr(cls, "REQUIRES_DEVICE", True))

        if requires_device:
            self.device = self._open_device(device_id, use_legacy_l1=False)

        try:
            gop = int(opts.get("gop_size", 0))
            bitrate = int(opts.get("bitrate", 0))
            all_kwargs: dict[str, Any] = {
                "qp": eff_qp,
                "base_q_idx": max(1, min(255, eff_qp)),
                "crf": int(opts.get("crf", -1)),
                "rc_mode": str(opts.get("rc_mode", "auto")),
                "fps": (fps_num, fps_den),
                "fps_num": fps_num,
                "fps_den": fps_den,
                "reconstruction": want_recon,
                "maxrate": int(opts.get("maxrate", 0)),
                "bufsize": int(opts.get("bufsize", 0)),
                "qmin": int(opts.get("qmin", -1)),
                "qmax": int(opts.get("qmax", -1)),
                "keyint_min": int(opts.get("keyint_min", 0)),
                "preset": str(opts.get("preset", "medium") or "medium"),
                "tune": str(opts.get("tune", "none") or "none"),
                "profile": str(opts.get("profile", "") or ""),
                "level": str(opts.get("level", "") or ""),
                "global_header": bool(opts.get("global_header", 0)),
                "sar": (int(opts.get("sar_num", 0)), max(1, int(opts.get("sar_den", 1)))),
                "color_range": int(opts.get("color_range", 0)),
                "color_primaries": int(opts.get("color_primaries", 2)),
                "color_trc": int(opts.get("color_trc", 2)),
                "colorspace": int(opts.get("colorspace", 2)),
            }
            if requires_device:
                all_kwargs["device"] = self.device
            else:
                all_kwargs["codec"] = codec
            if bitrate > 0:
                all_kwargs["bitrate"] = bitrate
                all_kwargs["target_bps"] = bitrate
            if gop > 0:
                eff_gop = min(128, gop) if codec == "hevc" else gop
                all_kwargs["gop_size"] = eff_gop
                all_kwargs["gop"] = eff_gop

            filtered = _filter_kwargs(cls.__init__, all_kwargs)
            return cls(width, height, **filtered)
        except BaseException:
            if self.device is not None:
                import ttnn
                ttnn.close_device(self.device)
                self.device = None
            raise

    def _open_encoder_instance(self) -> None:
        opts = self.open_opts
        codec = opts["codec"]
        self.eff_qp = _resolve_effective_qp(codec, opts)
        candidates, explicit = resolve_backend_candidates("encode", codec, opts.get("backend"))
        last_err: BaseException | None = None
        for idx, (_spec, cls) in enumerate(candidates):
            try:
                self.encoder = self._instantiate_encoder(cls)
                break
            except BaseException as exc:
                last_err = exc
                if explicit or idx + 1 >= len(candidates):
                    raise
        if self.encoder is None:
            assert last_err is not None
            raise last_err

        # Inspect encode() signature once for optional force_keyframe / force_key / meta kwargs.
        try:
            enc_sig = inspect.signature(self.encoder.encode)
            enc_params = enc_sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in enc_params.values())
            if has_var_kw or "force_keyframe" in enc_params:
                self.enc_force_key_kwarg = "force_keyframe"
            elif "force_key" in enc_params:
                self.enc_force_key_kwarg = "force_key"
            else:
                self.enc_force_key_kwarg = None
            self.enc_accepts_meta = has_var_kw or ("meta" in enc_params)
        except (TypeError, ValueError):
            self.enc_force_key_kwarg = None
            self.enc_accepts_meta = False

        self.enc_extradata = self._compute_global_headers()

        self.recon_frame_idx = 0
        if self.recon_md5_path:
            self.recon_md5_fp = open(self.recon_md5_path, "w", encoding="utf-8")
        if self.recon_i420_path:
            self.recon_i420_fp = open(self.recon_i420_path, "wb")

    def enc_open(self, opts: dict[str, Any]) -> bytes:
        self.close()
        self.codec = opts["codec"]
        self.open_opts = dict(opts)
        self._open_encoder_instance()
        return self.enc_extradata

    def enc_send(
        self,
        pts: int,
        dts: int,
        duration: int,
        pict_type: int,
        flags: int,
        meta: dict[str, int],
        i420: bytes,
    ) -> None:
        if self.encoder is None:
            raise RuntimeError("encoder is not open")

        if (flags & TXV_PKT_FLAG_EOF) or len(i420) == 0:
            if not self.eof:
                flush_fn = getattr(self.encoder, "flush", None)
                if callable(flush_fn):
                    flushed = flush_fn()
                    if flushed:
                        for item in flushed:
                            payload = getattr(item, "annex_b", None)
                            if payload is None:
                                payload = getattr(item, "payload", None)
                            if payload is None:
                                payload = getattr(item, "data", b"")
                            level_idc = int(getattr(item, "level_idc", 0))
                            if hasattr(item, "keyframe"):
                                is_key = bool(item.keyframe)
                            elif hasattr(item, "is_key"):
                                is_key = bool(item.is_key)
                            elif hasattr(item, "is_p"):
                                is_key = not bool(item.is_p)
                            elif hasattr(item, "is_inter"):
                                is_key = not bool(item.is_inter)
                            else:
                                is_key = True
                            pkt_flags = TENSIX_PKT_FLAG_KEY if is_key else 0
                            pkt_pts = int(getattr(item, "pts", TENSIX_NOPTS_VALUE))
                            pkt_dts = int(getattr(item, "dts", pkt_pts))
                            pkt_dur = int(getattr(item, "duration", 0))
                            pkt_pt = int(
                                getattr(
                                    item,
                                    "pict_type",
                                    TENSIX_PICT_TYPE_I if is_key else TENSIX_PICT_TYPE_P,
                                )
                            )
                            if hasattr(item, "qp"):
                                pkt_qp = int(item.qp)
                            elif hasattr(item, "qindex"):
                                pkt_qp = int(item.qindex)
                            else:
                                pkt_qp = self.eff_qp
                            self.out_queue.append(
                                (pkt_pts, pkt_dts, pkt_dur, pkt_flags, pkt_pt, pkt_qp, level_idc, bytes(payload))
                            )
                self.eof = True
            return

        force_key = bool(
            (flags & TENSIX_FRAME_FLAG_FORCE_KEY)
            or (pict_type == TENSIX_PICT_TYPE_I)
        )
        call_kwargs: dict[str, Any] = {}
        if self.enc_force_key_kwarg:
            call_kwargs[self.enc_force_key_kwarg] = force_key
        if self.enc_accepts_meta:
            call_kwargs["meta"] = meta

        enc_frame = self.encoder.encode(i420, **call_kwargs)
        payload = getattr(enc_frame, "annex_b", None)
        if payload is None:
            payload = getattr(enc_frame, "payload", None)
        if payload is None:
            payload = getattr(enc_frame, "data", b"")
        level_idc = int(getattr(enc_frame, "level_idc", 0))
        if hasattr(enc_frame, "keyframe"):
            is_key = bool(enc_frame.keyframe)
        elif hasattr(enc_frame, "is_key"):
            is_key = bool(enc_frame.is_key)
        elif hasattr(enc_frame, "is_p"):
            is_key = not bool(enc_frame.is_p)
        elif hasattr(enc_frame, "is_inter"):
            is_key = not bool(enc_frame.is_inter)
        else:
            is_key = (self.recon_frame_idx == 0) or force_key
        pkt_flags = TENSIX_PKT_FLAG_KEY if is_key else 0
        pkt_pt = int(
            getattr(
                enc_frame,
                "pict_type",
                TENSIX_PICT_TYPE_I if is_key else TENSIX_PICT_TYPE_P,
            )
        )
        if hasattr(enc_frame, "qp"):
            pkt_qp = int(enc_frame.qp)
        elif hasattr(enc_frame, "qindex"):
            pkt_qp = int(enc_frame.qindex)
        else:
            pkt_qp = self.eff_qp
        recon = getattr(enc_frame, "reconstruction", None)

        if recon is not None:
            if self.recon_md5_fp is not None:
                digest = hashlib.md5(recon).hexdigest()
                self.recon_md5_fp.write(f"{self.recon_frame_idx} {len(recon)} {digest}\n")
                self.recon_md5_fp.flush()
            if self.recon_i420_fp is not None:
                self.recon_i420_fp.write(recon)
                self.recon_i420_fp.flush()
        self.recon_frame_idx += 1

        pkt_dts = dts if dts != TENSIX_NOPTS_VALUE else pts
        self.out_queue.append(
            (pts, pkt_dts, duration, pkt_flags, pkt_pt, pkt_qp, level_idc, bytes(payload))
        )

    def enc_recv(self) -> tuple[int, bytes]:
        if self.out_queue:
            pts, dts, duration, flags, pict_type, qp, level_idc, payload = self.out_queue.popleft()
            hdr = struct.pack(
                "<qqqIIii",
                int(pts),
                int(dts),
                int(duration),
                int(flags),
                int(pict_type),
                int(qp),
                int(level_idc),
            )
            return TENSIX_OK, hdr + payload
        if self.eof:
            return TENSIX_EOF, b""
        return TENSIX_EAGAIN, b""

    def enc_flush(self) -> None:
        if not self.open_opts:
            return
        if self.encoder is not None and callable(getattr(self.encoder, "reset", None)):
            self.encoder.reset()
            self.out_queue.clear()
            self.eof = False
            self.recon_frame_idx = 0
            return
        self.enc_open(dict(self.open_opts))


def main() -> int:
    parser = argparse.ArgumentParser(description="libtensixvideo NPU runtime worker")
    parser.add_argument("--req-fd", type=int, default=3)
    parser.add_argument("--resp-fd", type=int, default=4)
    args = parser.parse_args()

    sys.stdout = sys.stderr
    _extend_sys_path()

    session = WorkerSession()
    req_fd = args.req_fd
    resp_fd = args.resp_fd

    try:
        while True:
            try:
                raw_hdr = _read_exact(req_fd, 16)
            except EOFError:
                break

            magic, opcode, payload_len = struct.unpack("<IIQ", raw_hdr)
            if magic != TXV_MAGIC:
                _send_resp(resp_fd, TENSIX_EIO, b"bad protocol magic")
                break

            payload = _read_exact(req_fd, payload_len) if payload_len else b""

            try:
                if opcode == OP_DEC_OPEN:
                    if len(payload) < 4:
                        raise ValueError("short dec_open payload")
                    (jlen,) = struct.unpack_from("<I", payload, 0)
                    opts = json.loads(payload[4 : 4 + jlen].decode("utf-8"))
                    extradata = payload[4 + jlen :]
                    session.dec_open(opts, extradata)
                    _send_resp(resp_fd, TENSIX_OK)

                elif opcode == OP_DEC_SEND:
                    if len(payload) < 32:
                        raise ValueError("short dec_send payload")
                    pts, dts, duration, flags, size = struct.unpack_from("<qqqII", payload, 0)
                    data = payload[32 : 32 + size]
                    session.dec_send(pts, dts, duration, flags, data)
                    _send_resp(resp_fd, TENSIX_OK)

                elif opcode == OP_DEC_RECV:
                    st, out = session.dec_recv()
                    _send_resp(resp_fd, st, out)

                elif opcode == OP_DEC_FLUSH:
                    session.dec_flush()
                    _send_resp(resp_fd, TENSIX_OK)

                elif opcode == OP_ENC_OPEN:
                    if len(payload) < 4:
                        raise ValueError("short enc_open payload")
                    (jlen,) = struct.unpack_from("<I", payload, 0)
                    opts = json.loads(payload[4 : 4 + jlen].decode("utf-8"))
                    ed = session.enc_open(opts)
                    _send_resp(resp_fd, TENSIX_OK, ed)

                elif opcode == OP_ENC_SEND:
                    if len(payload) < 72:
                        raise ValueError("short enc_send payload")
                    (
                        pts,
                        dts,
                        duration,
                        _w,
                        _h,
                        pict_type,
                        flags,
                        color_range,
                        color_primaries,
                        color_trc,
                        colorspace,
                        sar_num,
                        sar_den,
                        size,
                        _reserved,
                    ) = struct.unpack_from("<qqqiiIIiiiiiiII", payload, 0)
                    i420 = payload[72 : 72 + size]
                    meta = {
                        "color_range": color_range,
                        "color_primaries": color_primaries,
                        "color_trc": color_trc,
                        "colorspace": colorspace,
                        "sar_num": sar_num,
                        "sar_den": sar_den,
                    }
                    session.enc_send(pts, dts, duration, pict_type, flags, meta, i420)
                    _send_resp(resp_fd, TENSIX_OK)

                elif opcode == OP_ENC_RECV:
                    st, out = session.enc_recv()
                    _send_resp(resp_fd, st, out)

                elif opcode == OP_ENC_FLUSH:
                    session.enc_flush()
                    _send_resp(resp_fd, TENSIX_OK)

                elif opcode == OP_CLOSE:
                    session.close()
                    _send_resp(resp_fd, TENSIX_OK)
                    break

                else:
                    _send_resp(resp_fd, TENSIX_ENOSYS, f"unknown opcode {opcode}".encode("utf-8"))

            except NotImplementedError as exc:
                _send_resp(resp_fd, TENSIX_ENOSYS, str(exc).encode("utf-8"))
            except ValueError as exc:
                _send_resp(resp_fd, TENSIX_EINVAL, str(exc).encode("utf-8"))
            except Exception as exc:
                _send_resp(resp_fd, TENSIX_ECODEC, f"{type(exc).__name__}: {exc}".encode("utf-8"))
    finally:
        session.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
