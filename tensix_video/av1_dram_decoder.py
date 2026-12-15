# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""DRAM-backed AV1 Main 8-bit decoder up to 1920x1088 on public ttnn."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch
import ttnn

from kernels.av1_dram.build import build_sources

ROM_DEFAULT = Path(__file__).resolve().parent.parent / "kernels" / "av1_grid" / "av1-rom.bin"

PAGE_WORDS = 1024
PAGE_BYTES = PAGE_WORDS * 4
L1_MARGIN_BYTES = 65536
MAX_WIDTH, MAX_HEIGHT = 1920, 1088
STACK_BYTES = 32768
CACHE_LINES = 64
CONTEXT_PAGES = 8
ENTROPY_PAGES = 96
STAGES = (
    ("header", 8),
    ("parse", ENTROPY_PAGES),
    ("recon", 24),
    ("loop", 8),
)


def _pages(length: int) -> int:
    return (length + PAGE_BYTES - 1) // PAGE_BYTES


def _padded_words(data: bytes) -> np.ndarray:
    pad = _pages(len(data)) * PAGE_BYTES - len(data)
    return np.frombuffer(data + bytes(pad), dtype=np.uint32).copy()


def _wait_cycles() -> int:
    budget = int(os.environ.get("AV1_WAIT_CYCLES", 1 << 29))
    if not 0 < budget <= (1 << 30):
        raise ValueError("AV1_WAIT_CYCLES must be in [1, 2**30]")
    return budget


def _upload(device, words: np.ndarray):
    arr = np.ascontiguousarray(words).view(np.uint32).reshape(-1, PAGE_WORDS)
    host = ttnn.from_torch(torch.from_numpy(arr), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_device(host, device)


def _alloc_pages(device, count: int):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([count, PAGE_WORDS]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )


def _read_words(tensor) -> np.ndarray:
    return ttnn.to_torch(ttnn.from_device(tensor)).numpy().view(np.uint32).reshape(-1, PAGE_WORDS).copy()


def _cropped_i420(raw: np.ndarray, width: int, height: int, stride: int, rows: int, monochrome: int) -> bytes:
    planes = []
    offset = 0
    for p in range(1 if monochrome else 3):
        sub = p != 0
        w, h = (width + sub) >> sub, (height + sub) >> sub
        pitch, count = stride >> sub, rows >> sub
        plane = raw[offset : offset + pitch * count].reshape(count, pitch)
        planes.append(plane[:h, :w].tobytes())
        offset += pitch * count
    return b"".join(planes)


def _read_leb128(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    for i in range(8):
        b = data[pos + i]
        val |= (b & 0x7F) << (7 * i)
        if not (b & 0x80):
            return val, pos + i + 1
    raise ValueError("invalid LEB128 in OBU")


def _split_obu_frames(packet: bytes) -> list[bytes]:
    obus = []
    pos, n = 0, len(packet)
    while pos < n:
        start = pos
        hdr = packet[pos]
        pos += 1
        obu_type = (hdr >> 3) & 0xF
        has_ext = (hdr >> 2) & 1
        has_size = (hdr >> 1) & 1
        if has_ext:
            pos += 1
        if has_size:
            sz, pos = _read_leb128(packet, pos)
            end = pos + sz
        else:
            end = n
        obus.append((obu_type, packet[start:end]))
        pos = end
    units: list[bytes] = []
    cur = bytearray()
    have_fh = False
    for obu_type, raw in obus:
        if have_fh and obu_type != 4:
            units.append(bytes(cur))
            cur = bytearray()
            have_fh = False
        cur.extend(raw)
        if obu_type == 6:
            units.append(bytes(cur))
            cur = bytearray()
            have_fh = False
        elif obu_type == 3:
            have_fh = True
    if cur:
        units.append(bytes(cur))
    return units


def _frame_unit_bytes(obu_unit: bytes) -> bytes:
    return struct.pack("<I", len(obu_unit)) + obu_unit + bytes(-len(obu_unit) % 4)


def _cb(cores, index: int, count: int):
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.int32, page_size=PAGE_BYTES)
    return ttnn.CBDescriptor(total_size=count * PAGE_BYTES, core_ranges=cores, format_descriptors=[fmt])


def _pack_dram_args(tensors: tuple, offset_start: int) -> tuple[list[int], list[int]]:
    offsets, flat, addrs = [], [], []
    for i, tensor in enumerate(tensors):
        ct = ttnn.TensorAccessorArgs(tensor).get_compile_time_args()
        addr = tensor.buffer_address()
        if i > 0:
            offsets.append(offset_start + len(flat))
        flat.extend(ct)
        addrs.append(addr)
    return [*offsets, *flat], addrs


@dataclass
class AV1DramDecodedFrame:
    width: int
    height: int
    i420: bytes
    poc: int
    identity: int
    frame_type: int
    existing: int
    show: int
    refresh: int
    l1_bytes: int
    stack_bytes: int
    seconds: float
    intra_blocks: int = 0
    inter_counts: tuple = ()
    parse_cycles: int = 0
    recon_cycles: int = 0
    loop_cycles: tuple = (0, 0, 0, 0)
    recon_workers: int = 1
    loop_workers: int = 1
    spatial_id: int = 0


_SOURCES_CACHE: dict[str, str] | None = None


def _get_sources() -> dict[str, str]:
    global _SOURCES_CACHE
    if _SOURCES_CACHE is None:
        _SOURCES_CACHE = build_sources()
    return _SOURCES_CACHE


class AV1DramDecoder:
    """Four-stage DRAM-backed AV1 Main 8-bit decoder (up to 1920x1088) on public ttnn."""

    def __init__(self, device, max_width: int, max_height: int, *, rom_path: Path | str | None = None):
        if not (0 < max_width <= MAX_WIDTH and 0 < max_height <= MAX_HEIGHT):
            raise ValueError(f"unsupported AV1 allocation {max_width}x{max_height}")
        self.device = device
        self.sources = _get_sources()
        self.max_width, self.max_height = max_width, max_height
        self.rom_bytes = (ROM_DEFAULT if rom_path is None else Path(rom_path)).read_bytes()
        self.rom_pages = _pages(len(self.rom_bytes))
        self.l1_limit_bytes = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN_BYTES
        self.frame_index = self.shown_index = 0
        self.cells = 4 * ((max_width + 7) // 8) * ((max_height + 7) // 8)
        self.sbs = ((max_width + 63) // 64) * ((max_height + 63) // 64)
        self.slot_pages = _pages(self.sbs * 64 * 64 * 3 // 2)
        slot = self.slot_pages * PAGE_BYTES
        self.event_bytes = self.cells * 640
        self.offsets: list[int] = []
        self.arena_pages = 0
        for size in (
            CONTEXT_PAGES * PAGE_BYTES, ENTROPY_PAGES * PAGE_BYTES,
            64 * self.cells, 8 * self.cells, 8 * 8 * (self.cells // 4),
            8 * (self.cells // 4), 8 * self.cells, 8 * self.sbs,
            3 * 16 * self.sbs, 2 * self.cells, 16 * self.sbs, 64 * self.sbs,
            8 * slot, slot, slot, slot, self.event_bytes,
        ):
            self.offsets.append(self.arena_pages * PAGE_BYTES)
            self.arena_pages += _pages(size)
        self.map_pages = _pages(4 * (CACHE_LINES + 5) + CACHE_LINES + self.arena_pages)
        self.tensors: list = []
        self._closed = False
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        try:
            self.rom = self._track(_upload(device, _padded_words(self.rom_bytes)))
            self.arena = self._track(_alloc_pages(device, self.arena_pages))
            self.status = self._track(_upload(device, np.zeros(PAGE_WORDS, dtype=np.uint32)))
            self.output = self._track(_alloc_pages(device, self.slot_pages))
        except Exception:
            self.close()
            raise

    def _track(self, tensor):
        self.tensors.append(tensor)
        return tensor

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for tensor in reversed(self.tensors):
            if tensor is not None:
                ttnn.deallocate(tensor)
        self.tensors.clear()

    def _buffers(self, name: str, scratch: int) -> tuple[int, ...]:
        return (
            scratch + STACK_BYTES // PAGE_BYTES, CONTEXT_PAGES,
            self.rom_pages if name == "parse" else 1, CACHE_LINES, self.map_pages, 1, 1,
        )

    def _descriptor(self, name: str, scratch: int, packet, packet_bytes: int):
        sizes = self._buffers(name, scratch)
        if sum(sizes) * PAGE_BYTES > self.l1_limit_bytes:
            raise RuntimeError(f"AV1 DRAM L1 capacity exceeded in {name}: {sum(sizes)*PAGE_BYTES} > {self.l1_limit_bytes}")
        ct, addrs = _pack_dram_args((packet, self.rom, self.arena, self.status, self.output), 4)
        rt_vals = [
            *addrs, self.frame_index, packet_bytes, self.max_width, self.max_height,
            self.arena_pages, sizes[0], sizes[2], _wait_cycles(), self.slot_pages * PAGE_BYTES,
            self.sbs, self.cells, self.event_bytes, *self.offsets,
        ]
        slots = (len(rt_vals) + 3) // 4 * 4
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [*rt_vals, *([0] * (slots - len(rt_vals)))]
        desc = ttnn.KernelDescriptor(
            kernel_source=self.sources[name],
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        cbs = [_cb(self.cores, i, n) for i, n in enumerate(sizes)]
        return ttnn.ProgramDescriptor(kernels=[desc], cbs=cbs)

    def decode_unit(self, framed_unit: bytes, identity: int = 0) -> AV1DramDecodedFrame:
        n, = struct.unpack_from("<I", framed_unit)
        if not n or n > len(framed_unit) - 4:
            raise ValueError("invalid framed OBU length")
        packet = _upload(self.device, _padded_words(framed_unit))
        peak = stack = 0
        cycles = []
        started = time.perf_counter()
        try:
            for index, (name, scratch) in enumerate(STAGES, 1):
                desc = self._descriptor(name, scratch, packet, n)
                ttnn.generic_op([packet, self.rom, self.arena, self.status, self.output], desc)
                head = [int(x) for x in _read_words(self.status)[0, :19]]
                if head[:3] != [0x49315641, 0, index] or head[18] != self.frame_index:
                    raise RuntimeError(f"frame={self.frame_index} stage={name} receipt={head[:6]}")
                peak, stack = max(peak, head[3]), max(stack, head[4])
                cycles.append(head[5])
        finally:
            ttnn.deallocate(packet)
        w, h, stride, rows, mono, show, ftype, existing, refresh, spatial = head[6:16]
        pixels = b""
        if show:
            raw = _read_words(self.output).reshape(-1).view(np.uint8)
            pixels = _cropped_i420(raw, w, h, stride, rows, mono)
        self.frame_index += 1
        return AV1DramDecodedFrame(
            w, h, pixels, self.shown_index, identity, ftype, existing, show, refresh,
            peak, stack, time.perf_counter() - started, head[17], (),
            cycles[0] + cycles[1], cycles[2], (cycles[3], 0, 0, 0), spatial_id=spatial,
        )

    def decode_packet(self, raw_packet: bytes, identity: int = 0) -> list[AV1DramDecodedFrame]:
        frames = [self.decode_unit(_frame_unit_bytes(u), identity) for u in _split_obu_frames(raw_packet)]
        shown = [f for f in frames if f.show]
        if shown:
            selected = max(shown, key=lambda f: f.spatial_id)
            for f in shown:
                if f is not selected:
                    f.show, f.i420 = 0, b""
            self.shown_index += 1
        return frames
