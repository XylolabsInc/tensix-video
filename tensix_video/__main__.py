# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Command-line interface for VP9, H.264, HEVC, and AV1 decode and encode."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
from contextlib import ExitStack
from itertools import chain, islice
from pathlib import Path

from .containers import stream_units, write_ivf_frame, write_ivf_header
from .y4m import frames, read_header

_ANNEX_B_PREFIX = re.compile(rb"\x00{2,}\x01")
_H264_HIGH_PROFILES = frozenset({44, 83, 86, 100, 110, 118, 122, 128, 134, 135, 138, 139, 244})
_H264_GRID_MAX_MBS = 8160
_VP9_STREAMED_MAX_WIDTH = 20400
_VP9_STREAMED_MAX_HEIGHT = 2304
_VP9_STREAMED_MAX_SBS = 2304


class _BitReader:
    """MSB-first bit reader for bitstream header metadata."""

    __slots__ = ("_data", "_bit", "_end")

    def __init__(self, data: bytes):
        self._data = data
        self._bit = 0
        self._end = len(data) * 8

    def read_bits(self, count: int) -> int:
        if count < 0 or self._bit + count > self._end:
            raise ValueError("truncated bitstream header")
        value = 0
        for _ in range(count):
            byte = self._data[self._bit >> 3]
            shift = 7 - (self._bit & 7)
            value = (value << 1) | ((byte >> shift) & 1)
            self._bit += 1
        return value

    def read_ue(self) -> int:
        zeros = 0
        while self.read_bits(1) == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("invalid Exp-Golomb code")
        if zeros == 0:
            return 0
        return ((1 << zeros) - 1) + self.read_bits(zeros)

    def read_se(self) -> int:
        code = self.read_ue()
        return (code + 1) // 2 if code & 1 else -(code // 2)

    def read_uvlc(self) -> int:
        zeros = 0
        while self.read_bits(1) == 0:
            zeros += 1
            if zeros >= 32:
                return (1 << 32) - 1
        if zeros == 0:
            return 0
        return self.read_bits(zeros) + (1 << zeros) - 1


def _strip_epb(payload: bytes) -> bytes:
    """Remove Annex B emulation prevention bytes (00 00 03 -> 00 00)."""
    out = bytearray()
    zeros = 0
    for byte in payload:
        if zeros == 2 and byte == 0x03:
            zeros = 0
            continue
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def _ivf_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) >= 32 and data[:4] == b"DKIF":
        width, height = struct.unpack_from("<HH", data, 12)
        if width > 0 and height > 0:
            return width, height
    return None


def _vp9_keyframe_dimensions(unit: bytes) -> tuple[int, int] | None:
    """Parse coded (width, height) from a VP9 uncompressed keyframe header."""
    if len(unit) < 9:
        return None
    try:
        br = _BitReader(unit)
        if br.read_bits(2) != 2:
            return None
        profile_low = br.read_bits(1)
        profile_high = br.read_bits(1)
        profile = (profile_high << 1) | profile_low
        if profile == 3:
            br.read_bits(1)
        if br.read_bits(1) == 1:  # show_existing_frame
            return None
        frame_type = br.read_bits(1)
        if frame_type != 0:  # not a keyframe
            return None
        br.read_bits(2)  # show_frame, error_resilient_mode
        if (br.read_bits(8), br.read_bits(8), br.read_bits(8)) != (0x49, 0x83, 0x42):
            return None
        if profile >= 2:
            br.read_bits(1)  # ten_or_twelve_bit
        color_space = br.read_bits(3)
        if color_space != 7:
            br.read_bits(1)  # color_range
            if profile in (1, 3):
                br.read_bits(3)  # subsampling_x, subsampling_y, reserved_zero
        elif profile in (1, 3):
            br.read_bits(1)  # reserved_zero
        width = br.read_bits(16) + 1
        height = br.read_bits(16) + 1
        return width, height
    except ValueError:
        return None


def _vp9_explicit_dimensions(unit: bytes) -> tuple[int, int] | None:
    # Profile 0 inter frame, with show_frame and error_resilient_mode in the low bits.
    if not unit or unit[0] & 0xFC != 0x84:
        return _vp9_keyframe_dimensions(unit)
    br = _BitReader(unit)
    try:
        header = br.read_bits(8)
        intra_only = not (header & 2) and br.read_bits(1)
        if not (header & 1):
            br.read_bits(2)  # reset_frame_context
        if intra_only:
            if br.read_bits(24) != 0x498342:
                return None
            br.read_bits(8)  # refresh_frame_flags
        else:
            br.read_bits(8 + 3 * 4)  # refresh flags, three reference indices and sign biases
            if any(br.read_bits(1) for _ in range(3)):
                return None  # the referenced size was signaled in an earlier frame
        return br.read_bits(16) + 1, br.read_bits(16) + 1
    except ValueError:
        return None


def _vp9_stream_dimensions(data: bytes, units: list[bytes]) -> tuple[int, int] | None:
    """Find the largest coded width and height, including explicit inter-frame sizes."""
    width = height = 0
    for unit in units:
        dims = _vp9_explicit_dimensions(unit)
        if dims is not None:
            width, height = max(width, dims[0]), max(height, dims[1])
    return (width, height) if width else _ivf_dimensions(data)


def _h264_sps_mbs(units: list[bytes]) -> tuple[int, int] | None:
    """Parse (width_mbs, height_mbs) from the first H.264 SPS NAL unit."""
    for unit in units:
        matches = list(_ANNEX_B_PREFIX.finditer(unit))
        for idx, match in enumerate(matches):
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(unit)
            if start >= end:
                continue
            nal_type = unit[start] & 0x1F
            if nal_type != 7:
                continue
            try:
                br = _BitReader(_strip_epb(unit[start + 1 : end]))
                profile_idc = br.read_bits(8)
                br.read_bits(16)  # constraint flags + level_idc
                br.read_ue()  # seq_parameter_set_id
                if profile_idc in _H264_HIGH_PROFILES:
                    chroma_format_idc = br.read_ue()
                    if chroma_format_idc == 3:
                        br.read_bits(1)  # separate_colour_plane_flag
                    br.read_ue()  # bit_depth_luma_minus8
                    br.read_ue()  # bit_depth_chroma_minus8
                    br.read_bits(1)  # qpprime_y_zero_transform_bypass_flag
                    if br.read_bits(1):  # seq_scaling_matrix_present_flag
                        count = 8 if chroma_format_idc != 3 else 12
                        for i in range(count):
                            if br.read_bits(1):
                                size = 16 if i < 6 else 64
                                last_scale = 8
                                next_scale = 8
                                for _ in range(size):
                                    if next_scale != 0:
                                        delta = br.read_se()
                                        next_scale = (last_scale + delta + 256) % 256
                                    last_scale = last_scale if next_scale == 0 else next_scale
                br.read_ue()  # log2_max_frame_num_minus4
                poc_type = br.read_ue()
                if poc_type == 0:
                    br.read_ue()
                elif poc_type == 1:
                    br.read_bits(1)
                    br.read_se()
                    br.read_se()
                    for _ in range(br.read_ue()):
                        br.read_se()
                br.read_ue()  # max_num_ref_frames
                br.read_bits(1)  # gaps_in_frame_num_value_allowed_flag
                width_mbs = br.read_ue() + 1
                height_map_units = br.read_ue() + 1
                frame_mbs_only = br.read_bits(1)
                height_mbs = (2 - frame_mbs_only) * height_map_units
                return width_mbs, height_mbs
            except ValueError:
                continue
    return None


def _read_leb128(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for i in range(8):
        if pos + i >= len(data):
            raise ValueError("truncated OBU LEB128")
        byte = data[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not (byte & 0x80):
            return value, pos + i + 1
    raise ValueError("invalid OBU LEB128")


def _av1_sequence_dimensions(units: list[bytes]) -> tuple[int, int] | None:
    """Parse max (frame_width, frame_height) across all AV1 Sequence Header OBUs."""
    best_w = 0
    best_h = 0
    for unit in units:
        pos = 0
        end = len(unit)
        while pos < end:
            hdr = unit[pos]
            pos += 1
            if hdr & 0x80:
                break
            obu_type = (hdr >> 3) & 0x0F
            has_ext = bool(hdr & 0x04)
            has_size = bool(hdr & 0x02)
            if has_ext:
                if pos >= end:
                    break
                pos += 1
            if has_size:
                try:
                    obu_size, pos = _read_leb128(unit, pos)
                except ValueError:
                    break
                payload = unit[pos : pos + obu_size]
                pos += obu_size
            else:
                payload = unit[pos:end]
                pos = end
            if obu_type != 1:
                continue
            try:
                br = _BitReader(payload)
                br.read_bits(3)  # seq_profile
                br.read_bits(1)  # still_picture
                reduced = br.read_bits(1)
                if reduced:
                    br.read_bits(5)  # seq_level_idx[0]
                else:
                    timing_present = br.read_bits(1)
                    decoder_model_present = 0
                    buffer_delay_len = 0
                    if timing_present:
                        br.read_bits(32)  # num_units_in_display_tick
                        br.read_bits(32)  # time_scale
                        if br.read_bits(1):  # equal_picture_interval
                            br.read_uvlc()
                        decoder_model_present = br.read_bits(1)
                        if decoder_model_present:
                            buffer_delay_len = br.read_bits(5) + 1
                            br.read_bits(32)  # num_units_in_decoding_tick
                            br.read_bits(5)  # buffer_removal_time_length_minus_1
                            br.read_bits(5)  # frame_presentation_time_length_minus_1
                    initial_display_delay = br.read_bits(1)
                    op_cnt = br.read_bits(5) + 1
                    for _ in range(op_cnt):
                        br.read_bits(12)  # operating_point_idc
                        level = br.read_bits(5)
                        if level > 7:
                            br.read_bits(1)  # seq_tier
                        if decoder_model_present and br.read_bits(1):
                            br.read_bits(2 * buffer_delay_len + 1)
                        if initial_display_delay and br.read_bits(1):
                            br.read_bits(4)
                w_bits = br.read_bits(4) + 1
                h_bits = br.read_bits(4) + 1
                max_w = br.read_bits(w_bits) + 1
                max_h = br.read_bits(h_bits) + 1
                if max_w > best_w:
                    best_w = max_w
                if max_h > best_h:
                    best_h = max_h
            except ValueError:
                continue
    return (best_w, best_h) if best_w > 0 and best_h > 0 else None


def _av1_stream_dimensions(data: bytes, units: list[bytes]) -> tuple[int, int] | None:
    """Return max (width, height) across AV1 Sequence Header OBUs and IVF header."""
    seq_dims = _av1_sequence_dimensions(units)
    ivf_dims = _ivf_dimensions(data)
    if seq_dims is not None and ivf_dims is not None:
        return max(seq_dims[0], ivf_dims[0]), max(seq_dims[1], ivf_dims[1])
    return seq_dims or ivf_dims


def _open_ttnn_device(stack: ExitStack):
    import ttnn

    device = ttnn.open_device(device_id=0)
    stack.callback(ttnn.close_device, device)
    return device


def _emit_frame(i420: bytes, *, md5: bool, hashes, output) -> None:
    if md5:
        print(hashlib.md5(i420).hexdigest(), file=hashes, flush=True)
    if output is not None:
        output.write(i420)


def _decode_vp9(parser, args, data: bytes, units: list[bytes], maximum: int, stack: ExitStack, hashes, output):
    detected = _vp9_stream_dimensions(data, units)
    if detected is not None:
        width, height = detected
        if args.max_width is not None and width > args.max_width:
            parser.error(f"VP9 stream width {width} exceeds --max-width {args.max_width}")
        if args.max_height is not None and height > args.max_height:
            parser.error(f"VP9 stream height {height} exceeds --max-height {args.max_height}")
    else:
        width = args.max_width if args.max_width is not None else 352
        height = args.max_height if args.max_height is not None else 288

    sb_count = ((width + 63) // 64) * ((height + 63) // 64)
    if width > _VP9_STREAMED_MAX_WIDTH or height > _VP9_STREAMED_MAX_HEIGHT or sb_count > _VP9_STREAMED_MAX_SBS:
        parser.error(
            f"VP9 dimensions {width}x{height} exceed decoder limit "
            f"{_VP9_STREAMED_MAX_WIDTH}x{_VP9_STREAMED_MAX_HEIGHT} ({_VP9_STREAMED_MAX_SBS} superblocks)"
        )
    from . import VP9DecoderStreamed

    device = _open_ttnn_device(stack)
    decoder = stack.enter_context(
        VP9DecoderStreamed(device, width, height, largest_frame=max(maximum, 4096))
    )
    for unit in units:
        frame = decoder.decode_frame(unit)
        if frame.shown:
            _emit_frame(frame.i420, md5=args.md5, hashes=hashes, output=output)


def _decode_h264(parser, args, units: list[bytes], maximum: int, stack: ExitStack, hashes, output):
    sps_dims = _h264_sps_mbs(units)
    if sps_dims is not None:
        width_mbs, height_mbs = sps_dims
        stream_mbs = width_mbs * height_mbs
        if args.max_mbs is None:
            max_mbs = stream_mbs
        else:
            if args.max_mbs < stream_mbs:
                parser.error(f"--max-mbs {args.max_mbs} is smaller than stream macroblock count {stream_mbs}")
            if args.max_mbs > _H264_GRID_MAX_MBS:
                parser.error(f"--max-mbs {args.max_mbs} exceeds H.264 decoder limit {_H264_GRID_MAX_MBS}")
            rows = (args.max_mbs + width_mbs - 1) // width_mbs
            if rows * width_mbs <= _H264_GRID_MAX_MBS:
                max_mbs = rows * width_mbs
            else:
                max_mbs = (args.max_mbs // width_mbs) * width_mbs
    else:
        width_mbs = None
        max_mbs = 396 if args.max_mbs is None else args.max_mbs
        if max_mbs > _H264_GRID_MAX_MBS:
            parser.error(f"--max-mbs {max_mbs} exceeds H.264 decoder limit {_H264_GRID_MAX_MBS}")

    from . import H264MultiCoreDecoder

    decoder = stack.enter_context(
        H264MultiCoreDecoder(
            max_mbs=max_mbs,
            max_input=max(maximum, 4096),
            width_mbs=width_mbs,
        )
    )
    for frame in decoder.decode(units):
        _emit_frame(frame.i420, md5=args.md5, hashes=hashes, output=output)


def _decode_hevc(parser, args, data: bytes, units: list[bytes], maximum: int, stack: ExitStack, hashes, output):
    from . import HEVCDecoder

    decoder = stack.enter_context(HEVCDecoder())
    try:
        frames = decoder.decode_stream(data)
    except ValueError as exc:
        parser.error(str(exc))
    for frame in frames:
        _emit_frame(frame.i420, md5=args.md5, hashes=hashes, output=output)


def _decode_av1(parser, args, data: bytes, units: list[bytes], stack: ExitStack, hashes, output):
    detected = _av1_stream_dimensions(data, units)
    if detected is not None:
        width, height = detected
        if args.max_width is not None and width > args.max_width:
            parser.error(f"AV1 stream width {width} exceeds --max-width {args.max_width}")
        if args.max_height is not None and height > args.max_height:
            parser.error(f"AV1 stream height {height} exceeds --max-height {args.max_height}")
        max_width = args.max_width if args.max_width is not None else width
        max_height = args.max_height if args.max_height is not None else height
    else:
        max_width = args.max_width if args.max_width is not None else 352
        max_height = args.max_height if args.max_height is not None else 288

    from . import AV1Decoder

    device = _open_ttnn_device(stack)
    decoder = stack.enter_context(AV1Decoder(device, max_width, max_height))
    for idx, unit in enumerate(units, start=1):
        for frame in decoder.decode_packet(unit, identity=idx):
            if frame.show and frame.i420:
                _emit_frame(frame.i420, md5=args.md5, hashes=hashes, output=output)


def _decode(parser, args, *, redirect_runtime_output: bool):
    if not (args.md5 or args.out):
        parser.error("decode requires --md5 or --out")
    if args.out and args.out.resolve() == args.file.resolve():
        parser.error("input and output must have different paths")
    if args.max_mbs is not None and args.max_mbs < 1:
        parser.error("--max-mbs must be positive")
    if args.max_width is not None and args.max_width < 1:
        parser.error("--max-width must be positive")
    if args.max_height is not None and args.max_height < 1:
        parser.error("--max-height must be positive")

    data = args.file.read_bytes()
    try:
        codec, unit_iter = stream_units(data, codec=args.codec)
        units = list(unit_iter)
    except ValueError as exc:
        parser.error(str(exc))

    maximum = max((len(unit) for unit in units), default=0)
    if not maximum:
        parser.error("input contains no coded units")

    with ExitStack() as stack:
        hashes = sys.stdout
        if redirect_runtime_output:
            # Native simulator diagnostics continue through process shutdown.
            sys.stdout.flush()
            hashes = stack.enter_context(os.fdopen(os.dup(1), "w", encoding="ascii"))
            os.dup2(2, 1)
        output = stack.enter_context(args.out.open("wb")) if args.out else None
        try:
            if codec == "vp9":
                _decode_vp9(parser, args, data, units, maximum, stack, hashes, output)
            elif codec == "h264":
                _decode_h264(parser, args, units, maximum, stack, hashes, output)
            elif codec == "hevc":
                _decode_hevc(parser, args, data, units, maximum, stack, hashes, output)
            elif codec == "av1":
                _decode_av1(parser, args, data, units, stack, hashes, output)
            else:
                parser.error(f"unsupported codec: {codec}")
        except ValueError as exc:
            parser.error(str(exc))


def _encode(parser, args):
    paths = [path.resolve() for path in (args.input, args.out, args.recon) if path is not None]
    if len(paths) != len(set(paths)):
        parser.error("input, output, and reconstruction must have distinct paths")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.gop < 1:
        parser.error("--gop must be positive")
    if args.target_bps < 0:
        parser.error("--target-bps must be non-negative")
    if args.profile is not None and args.codec != "h264":
        parser.error("--profile is only supported for --codec h264")

    codec = args.codec
    if codec == "h264":
        profile = args.profile or "main"
        if profile == "baseline" and args.target_bps > 0:
            parser.error("--target-bps requires --profile main for h264")
        qp = 26 if args.qp is None else args.qp
        if not 0 <= qp <= 51:
            parser.error("H.264 --qp must be in 0..51")
    elif codec == "hevc":
        profile = None
        qp = 26 if args.qp is None else args.qp
        if not 0 <= qp <= 51:
            parser.error("HEVC --qp must be in 0..51")
    else:
        profile = None
        qp = 96 if args.qp is None else args.qp
        if not 0 <= qp <= 255:
            parser.error(f"{codec.upper()} --qp (base_q_idx) must be in 0..255")

    with ExitStack() as stack:
        src = stack.enter_context(args.input.open("rb"))
        try:
            fmt = read_header(src)
            raw_frames = islice(frames(src, fmt), args.frames)
            first = next(raw_frames, None)
            if first is None:
                parser.error("input contains no frames")
            fps = (fmt.fps_num, fmt.fps_den)
            want_recon = args.recon is not None

            if codec == "h264" and profile == "baseline":
                from . import H264Encoder

                encoder = stack.enter_context(
                    H264Encoder(
                        fmt.width,
                        fmt.height,
                        qp=qp,
                        gop=args.gop,
                        fps=fps,
                        reconstruction=want_recon,
                    )
                )
                ivf_fourcc = None
            elif codec == "h264":
                from . import H264MainEncoder

                encoder = stack.enter_context(
                    H264MainEncoder(
                        fmt.width,
                        fmt.height,
                        qp=qp,
                        target_bps=args.target_bps,
                        gop=args.gop,
                        fps=fps,
                        reconstruction=want_recon,
                    )
                )
                ivf_fourcc = None
            elif codec == "hevc":
                from . import HEVCEncoder

                encoder = stack.enter_context(
                    HEVCEncoder(
                        fmt.width,
                        fmt.height,
                        qp=qp,
                        target_bps=args.target_bps,
                        fps=fps,
                        gop=args.gop,
                        reconstruction=want_recon,
                    )
                )
                ivf_fourcc = None
            elif codec == "vp9":
                from . import VP9Encoder

                device = _open_ttnn_device(stack)
                encoder = stack.enter_context(
                    VP9Encoder(
                        fmt.width,
                        fmt.height,
                        device=device,
                        base_q_idx=qp,
                        gop=args.gop,
                        target_bps=args.target_bps,
                        fps=fps,
                        reconstruction=want_recon,
                    )
                )
                ivf_fourcc = b"VP90"
            elif codec == "av1":
                from . import AV1Encoder

                device = _open_ttnn_device(stack)
                encoder = stack.enter_context(
                    AV1Encoder(
                        fmt.width,
                        fmt.height,
                        device=device,
                        base_q_idx=qp,
                        gop=args.gop,
                        target_bps=args.target_bps,
                        fps=fps,
                        reconstruction=want_recon,
                    )
                )
                ivf_fourcc = b"AV01"
            else:
                parser.error(f"unsupported codec: {codec}")

            dst = stack.enter_context(args.out.open("wb"))
            recon = stack.enter_context(args.recon.open("wb")) if want_recon else None

            if ivf_fourcc is not None:
                dst.write(write_ivf_header(ivf_fourcc, fmt.width, fmt.height, fmt.fps_num, fmt.fps_den, 0))

            frame_count = 0
            for idx, i420 in enumerate(chain([first], raw_frames)):
                encoded = encoder.encode(i420)
                if ivf_fourcc is not None:
                    dst.write(write_ivf_frame(encoded.payload, pts=idx))
                else:
                    dst.write(encoded.annex_b)
                dst.flush()
                if recon is not None:
                    recon.write(encoded.reconstruction)
                frame_count += 1

            if ivf_fourcc is not None and dst.seekable():
                dst.seek(0)
                dst.write(
                    write_ivf_header(ivf_fourcc, fmt.width, fmt.height, fmt.fps_num, fmt.fps_den, frame_count)
                )
                dst.flush()
        except ValueError as exc:
            parser.error(str(exc))


def main(argv=None, *, redirect_runtime_output: bool = False):
    parser = argparse.ArgumentParser(prog="python -m tensix_video")
    subs = parser.add_subparsers(dest="command", required=True)

    decode = subs.add_parser("decode", help="decode VP9, H.264, HEVC, or AV1 bitstreams")
    decode.add_argument("file", type=Path)
    decode.add_argument(
        "--codec",
        choices=("auto", "vp9", "h264", "hevc", "av1"),
        default="auto",
        help="input bitstream codec (default: auto-detect)",
    )
    decode.add_argument("--md5", action="store_true", help="print per-frame I420 MD5 digests")
    decode.add_argument("--out", type=Path, help="write decoded I420 frames")
    decode.add_argument(
        "--max-mbs",
        type=int,
        default=None,
        metavar="N",
        help=f"H.264 coded macroblock capacity (auto-detected from SPS, up to {_H264_GRID_MAX_MBS})",
    )
    decode.add_argument(
        "--max-width",
        type=int,
        default=None,
        help=f"VP9/AV1 coded width capacity (auto-detected from header, up to {_VP9_STREAMED_MAX_WIDTH})",
    )
    decode.add_argument(
        "--max-height",
        type=int,
        default=None,
        help=f"VP9/AV1 coded height capacity (auto-detected from header, up to {_VP9_STREAMED_MAX_HEIGHT})",
    )

    encode = subs.add_parser("encode", help="encode Y4M input to H.264, VP9, HEVC, or AV1")
    encode.add_argument("input", type=Path)
    encode.add_argument(
        "--codec",
        choices=("h264", "vp9", "hevc", "av1"),
        default="h264",
        help="output video codec (default: h264)",
    )
    encode.add_argument(
        "--profile",
        choices=("baseline", "main"),
        default=None,
        help="H.264 profile (default: main)",
    )
    encode.add_argument(
        "--qp",
        type=int,
        default=None,
        help="quantization parameter (0..51 for H.264/HEVC, 0..255 base_q_idx for VP9/AV1)",
    )
    encode.add_argument(
        "--target-bps",
        type=int,
        default=0,
        help="target bitrate in bits per second (0 for constant QP)",
    )
    encode.add_argument("--gop", type=int, default=32, help="closed GOP length")
    encode.add_argument("--out", type=Path, required=True)
    encode.add_argument("--frames", type=int, default=None)
    encode.add_argument("--recon", type=Path, help="write visible I420 reconstruction")

    args = parser.parse_args(argv)
    if args.command == "decode":
        _decode(parser, args, redirect_runtime_output=redirect_runtime_output)
    else:
        _encode(parser, args)


if __name__ == "__main__":
    main(redirect_runtime_output=True)
