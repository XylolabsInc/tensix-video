# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core HEVC Main 8-bit decoder (I/P/B, deblocking, SAO, up to 1920x1080) on Tensix."""
from __future__ import annotations

from dataclasses import dataclass
import re
from struct import Struct

import torch

from kernels.hevc_grid.build import build_sources
from kernels.hevc_grid.program import program_image

PAGE = 1024
TILE = 4096
STACK = 8192
MAX_WIDTH = 2048
L1_MARGIN = 16 * 1024
DPB_SLOTS = 18

_FIELDS = (
    "status width height ctb cols rows output_rows crop_l crop_r crop_t crop_b "
    "ctus written slices dependent batches work_bytes stack_used ring_bytes "
    "flags cus tus pcm bypass skip qp_changed weak strong dct4 dct8 dct16 dct32 "
    "modes_lo modes_hi chroma_modes nal cabac_bit out_count type poc pus amp bi weighted tmvp_hits "
    "db_y db_c sao_band sao_edge pictures slot filters merges"
).split()
_HEADER = Struct(f"<{len(_FIELDS)}I")
_DISPLAY = Struct("<6H4BiI")
_TAIL = Struct("<I3QI")
_TAIL_OFFSET = _HEADER.size + DPB_SLOTS * _DISPLAY.size


def _pages(size: int, page: int = PAGE) -> int:
    return (size + page - 1) // page


class _Bits:
    def __init__(self, rbsp: bytes) -> None:
        self.data = rbsp
        self.pos = 0

    def take(self, width: int) -> int:
        end = self.pos + width
        if end > len(self.data) * 8:
            raise ValueError("truncated HEVC SPS")
        value = 0
        for pos in range(self.pos, end):
            value = (value << 1) | ((self.data[pos // 8] >> (7 - pos % 8)) & 1)
        self.pos = end
        return value

    def ue(self) -> int:
        width = 0
        while self.take(1) == 0:
            width += 1
        return (1 << width) - 1 + self.take(width)


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    ctu: int
    crop: tuple[int, int, int, int]

    @property
    def displayed(self) -> tuple[int, int]:
        left, right, top, bottom = self.crop
        return self.width - left - right, self.height - top - bottom


@dataclass(frozen=True)
class DecodedFrame:
    width: int
    height: int
    poc: int
    i420: bytes


def read_sps(nal: bytes) -> Geometry:
    bits = _Bits(re.sub(rb"\x00\x00\x03(?=[\x00-\x03])", b"\x00\x00", nal[2:]))
    bits.take(4)
    max_sublayer = bits.take(3)
    bits.take(1)
    bits.take(96)
    flags = [bits.take(2) for _ in range(max_sublayer)]
    if max_sublayer:
        bits.take(2 * (8 - max_sublayer))
    for flags_for_layer in flags:
        if flags_for_layer & 2:
            bits.take(88)
        if flags_for_layer & 1:
            bits.take(8)
    bits.ue()
    if bits.ue() != 1:
        raise ValueError("HEVC decoder requires 4:2:0 chroma")
    width, height = bits.ue(), bits.ue()
    crop = tuple(2 * bits.ue() for _ in range(4)) if bits.take(1) else (0, 0, 0, 0)
    if (bits.ue(), bits.ue()) != (0, 0):
        raise ValueError("HEVC decoder requires 8-bit samples")
    bits.ue()
    layer_start = 0 if bits.take(1) else max_sublayer
    for _ in range(3 * (max_sublayer - layer_start + 1)):
        bits.ue()
    log2_ctu = 3 + bits.ue() + bits.ue()
    if not (0 < width <= MAX_WIDTH and height > 0 and 4 <= log2_ctu <= 6):
        raise ValueError(f"unsupported SPS geometry {width}x{height}, log2 CTU={log2_ctu}")
    return Geometry(width, height, 1 << log2_ctu, crop)


def stream_geometry(stream: bytes) -> Geometry:
    geometries = {
        read_sps(nal)
        for nal in re.split(rb"\x00\x00(?:\x00)?\x01", stream)
        if len(nal) >= 2 and ((nal[0] >> 1) & 63) == 33
    }
    if len(geometries) != 1:
        raise ValueError("HEVC stream requires one fixed SPS geometry")
    return geometries.pop()


def _split_nals(data: bytes) -> list[bytes]:
    return [n for n in re.split(rb"\x00\x00(?:\x00)?\x01", data) if len(n) >= 2]


def _should_flush_between(seg_units: list[bytes], next_unit: bytes) -> bool:
    """Apply H.265 C.5.2.2 across CVS transitions (do not flush prior DPB before CRA after EOS)."""
    next_nt, next_no_out = -1, 0
    for nal in _split_nals(next_unit):
        nt = (nal[0] >> 1) & 0x3F
        if nt < 32:
            next_nt = nt
            next_no_out = (nal[2] >> 6) & 1 if nt >= 16 and len(nal) > 2 else 0
            break
    saw_eos = any(((nal[0] >> 1) & 0x3F) in (36, 37) for nal in _split_nals(seg_units[-1]))
    next_no_rasl = (16 <= next_nt <= 20) or (next_nt == 21 and saw_eos)
    return not (next_no_rasl and (next_no_out or next_nt == 21))


def _split_cvs_segments(units: list[bytes]) -> list[tuple[Geometry, list[bytes]]]:
    """Group Annex B access units into coded video sequences with uniform SPS geometry."""
    segments: list[tuple[Geometry, list[bytes]]] = []
    cur_geom: Geometry | None = None
    cur_units: list[bytes] = []
    cur_vps: bytes | None = None
    cur_sps: bytes | None = None
    cur_pps: bytes | None = None
    for unit in units:
        nals = [n for n in re.split(rb"\x00\x00(?:\x00)?\x01", unit) if len(n) >= 2]
        unit_geom: Geometry | None = None
        has_vps = has_sps = has_pps = False
        for nal in nals:
            nt = (nal[0] >> 1) & 63
            if nt == 32:
                cur_vps = b"\x00\x00\x00\x01" + nal
                has_vps = True
            elif nt == 33:
                cur_sps = b"\x00\x00\x00\x01" + nal
                has_sps = True
                unit_geom = read_sps(nal)
            elif nt == 34:
                cur_pps = b"\x00\x00\x00\x01" + nal
                has_pps = True
        if unit_geom is not None and cur_geom is not None and unit_geom != cur_geom:
            if cur_units:
                segments.append((cur_geom, cur_units))
            cur_units = []
            cur_geom = unit_geom
            prefix = b""
            if not has_vps and cur_vps is not None:
                prefix += cur_vps
            if not has_sps and cur_sps is not None:
                prefix += cur_sps
            if not has_pps and cur_pps is not None:
                prefix += cur_pps
            cur_units.append(prefix + unit)
        else:
            if unit_geom is not None and cur_geom is None:
                cur_geom = unit_geom
            cur_units.append(unit)
    if cur_units:
        if cur_geom is None:
            raise ValueError("HEVC stream contains no SPS NAL unit")
        segments.append((cur_geom, cur_units))
    return segments


def split_access_units(stream: bytes) -> list[bytes]:
    """Split an Annex B HEVC elementary stream into access units."""
    matches = list(re.finditer(rb"\x00\x00(?:\x00)?\x01", stream))
    if not matches:
        return []
    units: list[bytes] = []
    au_start = matches[0].start()
    saw_vcl = False
    for idx, match in enumerate(matches):
        nal_start = match.end()
        nal_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stream)
        if nal_end - nal_start < 2:
            continue
        nal_type = (stream[nal_start] >> 1) & 63
        is_vcl = nal_type < 32
        first_slice = is_vcl and nal_end - nal_start >= 3 and (stream[nal_start + 2] & 0x80) != 0
        starts_new = saw_vcl and (nal_type in (32, 33, 34, 35, 39) or first_slice)
        if starts_new:
            units.append(stream[au_start:match.start()])
            au_start = match.start()
            saw_vcl = False
        if is_vcl:
            saw_vcl = True
    units.append(stream[au_start:])
    return [u for u in units if u]


class HEVCDecoder:
    """Multi-core HEVC Main 8-bit decoder with DRAM-paged bitstream input on Tensix."""

    def __init__(
        self,
        device=None,
        *,
        geometry: Geometry | None = None,
        max_au_bytes: int = 131072,
        max_workers: int | None = None,
    ) -> None:
        import ttnn

        self._tt = ttnn
        self._owned = device is None
        self._device = ttnn.open_device(device_id=0) if self._owned else device
        self._tensors: list = []
        self._code = None
        self._scratch = None
        self._header = None
        self._motion = None
        self._slots: list = []
        try:
            self._l1_limit = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN
            grid = self._device.compute_with_storage_grid_size()
            self._grid_x = int(grid.x)
            self._grid_y = int(grid.y)
            total_cores = self._grid_x * self._grid_y
            if total_cores < 2:
                raise RuntimeError(f"HEVC decoder requires at least 2 cores, got {self._grid_x}x{self._grid_y}")
            avail_workers = total_cores - 1
            if max_workers is None:
                self._workers = avail_workers
            else:
                if max_workers < 1:
                    raise ValueError("max_workers must be >= 1")
                self._workers = min(max_workers, avail_workers)

            self._reader_src, self._worker_src, self._compute_src, self._layout = build_sources()
            code = program_image()
            self._code_pages = _pages(4 * len(code), TILE)
            self._code_words = code
            self._geometry: Geometry | None = None
            self._first = True
            self.last_stats: dict[str, int] = {}

            if geometry is not None:
                self._configure(geometry, max_au_bytes)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> HEVCDecoder:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _coords(self, rank: int) -> tuple[int, int]:
        return rank % self._grid_x, rank // self._grid_x

    def _core_range(self, ranks) -> object:
        ttnn = self._tt
        cores = [ttnn.CoreCoord(*self._coords(rank)) for rank in ranks]
        return ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])

    def _allocate(self, count: int):
        ttnn = self._tt
        tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape([count, PAGE // 4]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            self._device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self._tensors.append(tensor)
        return tensor

    def _upload(self, words: torch.Tensor):
        ttnn = self._tt
        host = ttnn.from_torch(words.view(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.to_device(host, self._device, ttnn.DRAM_MEMORY_CONFIG)

    def _read_words(self, tensor):
        ttnn = self._tt
        return ttnn.to_torch(ttnn.from_device(tensor)).view(torch.uint32).numpy()

    def _release_arena(self) -> None:
        ttnn = self._tt
        for tensor in self._tensors:
            if tensor is not None:
                ttnn.deallocate(tensor)
        self._tensors.clear()
        self._code = self._scratch = self._header = self._motion = None
        self._slots = []

    def _configure(self, geom: Geometry, max_au_bytes: int) -> None:
        self._release_arena()
        ttnn = self._tt
        layout = self._layout
        cols, rows = _pages(geom.width, geom.ctu), _pages(geom.height, geom.ctu)
        ctus = cols * rows
        pixel_pages = ctus * _pages(3 * geom.ctu * geom.ctu // 2)
        ring_pages = _pages(
            2 * cols * layout["ctu"] + _pages(geom.width, 4) * (geom.ctu // 2) * layout["cell"]
        )
        input_pages = max(1, _pages(max_au_bytes))
        frame_space = STACK // PAGE + 2
        parser_pages = _pages(layout["parser"]) + frame_space + ring_pages
        worker_pages = _pages(layout["work"]) + frame_space
        worker_bytes = worker_pages * PAGE + (self._code_pages + 5) * TILE + TILE // 2 + 64
        scratch_pages = (
            _pages(layout["stream"])
            + 2 * pixel_pages
            + ctus * (_pages(layout["meta"]) + _pages(layout["record"]))
            + 2
            + _pages(layout["config"])
            + self._workers
            + input_pages
        )
        largest_l1 = max(parser_pages * PAGE, worker_bytes)
        if largest_l1 > self._l1_limit:
            raise ValueError(f"HEVC L1 requirement {largest_l1} exceeds device limit {self._l1_limit}")

        self._geometry = geom
        self._ctus = ctus
        self._pixel_pages = pixel_pages
        self._ring_pages = ring_pages
        self._input_pages = input_pages
        self._parser_pages = parser_pages
        self._worker_pages = worker_pages
        self._first = True

        self._ranks = range(1, self._workers + 1)
        self._parser_core = self._core_range((0,))
        self._worker_cores = self._core_range(self._ranks)
        full_grid = self._core_range(range(self._workers + 1))
        self._signals = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=full_grid, initial_value=0)
            for i in range(7)
        ]

        code_buf = torch.zeros(self._code_pages * (TILE // 4), dtype=torch.uint32)
        code_buf[: len(self._code_words)] = torch.tensor(self._code_words, dtype=torch.uint32)
        self._code = self._upload(code_buf.reshape(-1, TILE // 4))
        self._tensors.append(self._code)
        self._scratch = self._allocate(scratch_pages)
        self._header = self._allocate(1)
        self._motion = self._allocate(DPB_SLOTS * ctus)
        self._slots = [self._allocate(pixel_pages) for _ in range(DPB_SLOTS)]

    def _cb(self, cores, index: int, dtype, page_bytes: int, total_bytes: int):
        ttnn = self._tt
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)
        return ttnn.CBDescriptor(total_size=total_bytes, core_ranges=cores, format_descriptors=[fmt])

    def _descriptor(self, src, length: int):
        ttnn = self._tt
        geom = self._geometry
        assert geom is not None
        tensors = (src, self._code, self._scratch, self._header, self._slots[0], self._motion)
        offsets, flat, addresses = [], [], []
        for tensor in tensors:
            args = ttnn.TensorAccessorArgs(tensor).get_compile_time_args()
            offsets.append(9 + len(flat))
            flat.extend(args)
            addresses.append(tensor.buffer_address())

        ct = [self._code_pages, *offsets, self._workers, self._grid_x, *flat]
        rt = [
            *addresses,
            length,
            self._parser_pages,
            geom.width,
            geom.height,
            self._ring_pages * PAGE,
            self._pixel_pages,
            self._ctus,
            int(self._first),
            *(slot.buffer_address() for slot in self._slots),
            self._worker_pages,
        ]
        slots = 36

        p_args = ttnn.RuntimeArgs()
        p_args[0][0] = [*rt, *([0] * (slots - len(rt)))]
        reader = ttnn.KernelDescriptor(
            kernel_source=self._reader_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self._parser_core,
            compile_time_args=ct,
            runtime_args=p_args,
            config=ttnn.ReaderConfigDescriptor(),
        )

        w_args = ttnn.RuntimeArgs()
        for rank in self._ranks:
            x, y = self._coords(rank)
            w_args[x][y] = [*rt, rank, *([0] * (slots - len(rt) - 1))]
        worker = ttnn.KernelDescriptor(
            kernel_source=self._worker_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self._worker_cores,
            compile_time_args=ct,
            runtime_args=w_args,
            config=ttnn.ReaderConfigDescriptor(),
        )

        math = ttnn.ComputeConfigDescriptor(math_approx_mode=False, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 1, 2, 7):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        math.unpack_to_dest_mode = modes
        compute = ttnn.KernelDescriptor(
            kernel_source=self._compute_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self._worker_cores,
            compile_time_args=[self._code_pages],
            runtime_args=ttnn.RuntimeArgs(),
            config=math,
        )

        parser_cb = self._cb(self._parser_core, 5, ttnn.int32, PAGE, self._parser_pages * PAGE)
        worker_cbs = [self._cb(self._worker_cores, i, ttnn.int32, TILE, TILE) for i in (0, 1, 2, 7, 16)]
        worker_cbs += [
            self._cb(self._worker_cores, 3, ttnn.bfloat16, TILE // 2, TILE // 2),
            self._cb(self._worker_cores, 4, ttnn.int32, 64, 64),
            self._cb(self._worker_cores, 5, ttnn.int32, PAGE, self._worker_pages * PAGE),
            self._cb(self._worker_cores, 6, ttnn.int32, TILE, self._code_pages * TILE),
        ]
        return ttnn.ProgramDescriptor(
            kernels=[reader, worker, compute],
            cbs=[parser_cb, *worker_cbs],
            semaphores=self._signals,
        )

    def _read_slot_i420(self, slot: int) -> bytes:
        geom = self._geometry
        assert geom is not None
        pixels = self._read_words(self._slots[slot]).tobytes()
        span = _pages(3 * geom.ctu * geom.ctu // 2) * PAGE
        cols = _pages(geom.width, geom.ctu)
        left, right, top, bottom = geom.crop
        out = bytearray()
        for plane in range(3):
            sub = int(plane != 0)
            side = geom.ctu >> sub
            offset = geom.ctu ** 2 + (plane - 1) * side ** 2 if sub else 0
            x0 = left >> sub
            x1 = (geom.width - right) >> sub
            for y in range(top >> sub, (geom.height - bottom) >> sub):
                x = x0
                while x < x1:
                    count = min(side - x % side, x1 - x)
                    start = ((y // side) * cols + x // side) * span + offset
                    start += (y % side) * side + x % side
                    out.extend(pixels[start : start + count])
                    x += count
        return bytes(out)

    def decode(self, access_unit: bytes) -> list[DecodedFrame]:
        """Submit one Annex B HEVC access unit (or b'' to flush) and return displayed frames."""
        ttnn = self._tt
        if self._geometry is None:
            if not access_unit:
                return []
            self._configure(stream_geometry(access_unit), max(len(access_unit), 65536))
        count = _pages(len(access_unit))
        if count > self._input_pages:
            raise ValueError(f"access unit ({len(access_unit)} B) exceeds configured arena")

        packed = bytearray(max(1, count) * PAGE)
        packed[: len(access_unit)] = access_unit
        src = self._upload(torch.frombuffer(packed, dtype=torch.uint32).reshape(-1, PAGE // 4))
        try:
            desc = self._descriptor(src, len(access_unit))
            ttnn.generic_op(
                [src, self._code, self._scratch, self._motion, *self._slots, self._header], desc
            )
            self._first = False
            payload = self._read_words(self._header).tobytes()
        finally:
            ttnn.deallocate(src)

        header = dict(zip(_FIELDS, _HEADER.unpack_from(payload)))
        if header["status"]:
            raise RuntimeError(f"HEVC device decode failed with status={header['status']}")
        active_w, parse_t, total_t, worker_t, _ = _TAIL.unpack_from(payload, _TAIL_OFFSET)
        self.last_stats = {
            "active_workers": active_w,
            "workers": self._workers,
            "parse_ticks": parse_t,
            "worker_ticks": worker_t,
            "total_ticks": total_t,
            "deblock": header["db_y"] + header["db_c"],
            "sao": header["sao_band"] + header["sao_edge"],
        }

        frames: list[DecodedFrame] = []
        geom = self._geometry
        assert geom is not None
        disp_w, disp_h = geom.displayed
        for idx in range(header["out_count"]):
            start = _HEADER.size + idx * _DISPLAY.size
            _, _, _, _, _, _, _, slot, _, _, poc, _ = _DISPLAY.unpack_from(payload, start)
            frames.append(DecodedFrame(disp_w, disp_h, poc, self._read_slot_i420(slot)))
        return frames

    def flush(self) -> list[DecodedFrame]:
        """Flush any remaining reordered pictures from the DPB."""
        return self.decode(b"")

    def decode_stream(self, stream: bytes) -> list[DecodedFrame]:
        """Decode a complete Annex B HEVC elementary stream (single or multi-CVS) and flush the DPB."""
        units = split_access_units(stream)
        if not units:
            return []
        segments = _split_cvs_segments(units)
        frames: list[DecodedFrame] = []
        for si, (geom, seg_units) in enumerate(segments):
            self._configure(geom, max(len(u) for u in seg_units))
            for unit in seg_units:
                frames.extend(self.decode(unit))
            do_flush = True
            if si + 1 < len(segments):
                do_flush = _should_flush_between(seg_units, segments[si + 1][1][0])
            if do_flush:
                frames.extend(self.flush())
        return frames

    def close(self) -> None:
        self._release_arena()
        if self._owned and self._device is not None:
            self._tt.close_device(self._device)
            self._device = None
