# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core three-stage AV1 Main 8-bit decoder (parse -> wavefront recon -> parallel loop)."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch
import ttnn

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "av1_grid"

PAGE_WORDS = 1024
PAGE_BYTES = PAGE_WORDS * 4
STACK_BYTES = 16384
STATUS_CB = 31
L1_MARGIN_BYTES = 16 * 1024
L1_RECON_TARGET_PAGES = 260
EVENT_MAX_PAGES = 512

STATE_DATA_PAGES = 195
PARSER_PAGES = 199
SCRATCH_PAGES = 18
FILTER_PAGES = 15
GRAIN_PAGES = 7
MAILBOX_PAGES = 3
SB_DIR_PAGES = 2
WAVE_SYNC_PAGES = 64

PARSE_SIG = 0x34564150
LOOP_SIG = 0x33564150

_CACHED_SOURCES: dict[str, str] | None = None


def _build_sources() -> dict[str, str]:
    global _CACHED_SOURCES
    if _CACHED_SOURCES is None:
        from kernels.av1_grid.build import build_sources

        _CACHED_SOURCES = build_sources()
    return _CACHED_SOURCES


def _pages(length: int) -> int:
    return (length + PAGE_BYTES - 1) // PAGE_BYTES


def _padded_words(data: bytes) -> np.ndarray:
    pad = _pages(len(data)) * PAGE_BYTES - len(data)
    return np.frombuffer(data + bytes(pad), dtype=np.uint32).copy()


def _wait_cycles() -> int:
    budget = int(os.environ.get("AV1_WAIT_CYCLES", 1 << 29))
    if not 0 < budget <= 1 << 30:
        raise ValueError("AV1_WAIT_CYCLES must be in [1, 2**30]")
    return budget


def _single_core_range(coord: tuple[int, int]) -> ttnn.CoreRangeSet:
    c = ttnn.CoreCoord(coord[0], coord[1])
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])


def _coords_to_range_set(coords: list[tuple[int, int]]) -> ttnn.CoreRangeSet:
    ranges = []
    by_row: dict[int, list[int]] = {}
    for x, y in coords:
        by_row.setdefault(y, []).append(x)
    for y in sorted(by_row):
        xs = sorted(by_row[y])
        start = prev = xs[0]
        for x in xs[1:]:
            if x == prev + 1:
                prev = x
            else:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
                start = prev = x
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
    return ttnn.CoreRangeSet(ranges)


def _control_semaphore(cores: ttnn.CoreRangeSet) -> ttnn.SemaphoreDescriptor:
    return ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)


def _slot_pages_for(width: int, height: int) -> int:
    mi_cols = 2 * ((width + 7) >> 3)
    mi_rows = 2 * ((height + 7) >> 3)
    stride = (mi_cols * 4 + 63) & ~63
    rows = (mi_rows * 4 + 63) & ~63
    return _pages(stride * rows * 3 // 2)


def _ref_slots_for(slot_pages: int, l1_limit_bytes: int) -> int:
    fixed = 1 + SB_DIR_PAGES + 1 + MAILBOX_PAGES + slot_pages + SCRATCH_PAGES + 1 + 1
    max_pages = l1_limit_bytes // PAGE_BYTES
    avail = max_pages - fixed
    if avail < slot_pages:
        avail = min(L1_RECON_TARGET_PAGES, max_pages) - fixed
    slots = avail // slot_pages
    return max(1, min(8, slots))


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


def _alloc_zero_pages(device, count: int):
    return _upload(device, np.zeros(count * PAGE_WORDS, dtype=np.uint32))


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


def split_obu_frames(packet: bytes) -> list[bytes]:
    """Split a temporal-unit packet into individual frame OBU units."""
    obus = []
    pos = 0
    n = len(packet)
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

    units = []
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


def frame_unit_bytes(obu_unit: bytes) -> bytes:
    return struct.pack("<I", len(obu_unit)) + obu_unit + bytes(-len(obu_unit) % 4)


def read_ivf_packets(path: Path, max_packets: int | None = None) -> tuple[int, int, list[bytes]]:
    with Path(path).open("rb") as f:
        hdr = f.read(32)
        if hdr[:12] != b"DKIF\x00\x00\x20\x00AV01":
            raise ValueError(f"{path} is not AV1 IVF")
        width, height = struct.unpack("<HH", hdr[12:16])
        packets = []
        while max_packets is None or len(packets) < max_packets:
            ph = f.read(12)
            if not ph:
                break
            length = struct.unpack("<IQ", ph)[0]
            pkt = f.read(length)
            if len(pkt) != length:
                raise ValueError(f"truncated IVF packet in {path}")
            packets.append(pkt)
    return width, height, packets


@dataclass
class AV1DecodedFrame:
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
    intra_blocks: int
    inter_counts: tuple
    parse_cycles: int = 0
    recon_cycles: int = 0
    loop_cycles: tuple = (0, 0, 0, 0)
    recon_workers: int = 1
    loop_workers: int = 1


def _cb(cores: ttnn.CoreRangeSet, index: int, count: int) -> ttnn.CBDescriptor:
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.int32, page_size=PAGE_BYTES)
    return ttnn.CBDescriptor(total_size=count * PAGE_BYTES, core_ranges=cores, format_descriptors=[fmt])


def _pack_dram_args(tensors: tuple, offset_start: int) -> tuple[list[int], list[int]]:
    offsets = []
    flat = []
    addrs = []
    for i, tensor in enumerate(tensors):
        ct = ttnn.TensorAccessorArgs(tensor).get_compile_time_args()
        addr = tensor.buffer_address()
        if i > 0:
            offsets.append(offset_start + len(flat))
        flat.extend(ct)
        addrs.append(addr)
    return [*offsets, *flat], addrs


def _make_kernel(
    source_text: str,
    cores: ttnn.CoreRangeSet,
    compile_args: list[int],
    coords_and_args: list[tuple[tuple[int, int], list[int]]],
    config,
) -> ttnn.KernelDescriptor:
    rt_args = ttnn.RuntimeArgs()
    for (cx, cy), vals in coords_and_args:
        slots = (len(vals) + 3) // 4 * 4
        rt_args[cx][cy] = [*vals, *([0] * (slots - len(vals)))]
    return ttnn.KernelDescriptor(
        kernel_source=source_text,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=compile_args,
        runtime_args=rt_args,
        config=config,
    )


class AV1Decoder:
    """Multi-core three-stage Tensix AV1 Main 8-bit decoder (public ttnn API)."""

    def __init__(
        self,
        device,
        max_width: int,
        max_height: int,
        *,
        max_workers: int | None = None,
        rom_path: Path | str | None = None,
        dram_backed: bool | None = None,
    ):
        self.device = device
        self.max_width = max_width
        self.max_height = max_height
        self.rom_bytes = (KERNELS / "av1-rom.bin" if rom_path is None else Path(rom_path)).read_bytes()
        self.rom_pages = _pages(len(self.rom_bytes))
        self.l1_limit_bytes = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN_BYTES
        self.slot_pages = _slot_pages_for(max_width, max_height)
        self.ref_slots = _ref_slots_for(self.slot_pages, self.l1_limit_bytes)
        self.event_max_pages = EVENT_MAX_PAGES
        self.frame_index = 0
        self.shown_index = 0
        self.tensors = []
        self._closed = False
        self._dram = None

        use_dram = dram_backed is True
        if dram_backed is None:
            if self.ref_slots < 8:
                use_dram = True
            else:
                try:
                    self._check_static_l1(input_pages=1)
                except RuntimeError:
                    use_dram = True
        if use_dram:
            from tensix_video.av1_dram_decoder import AV1DramDecoder
            self._dram = AV1DramDecoder(device, max_width, max_height, rom_path=rom_path)
            return

        self.sources = _build_sources()

        grid = device.compute_with_storage_grid_size()
        self.grid_x, self.grid_y = int(grid.x), int(grid.y)
        total_cores = self.grid_x * self.grid_y
        if total_cores < 1:
            raise ValueError(f"invalid device grid {self.grid_x}x{self.grid_y}")
        self.all_coords = [(x, y) for y in range(self.grid_y) for x in range(self.grid_x)]
        self.parser_coord = (self.grid_x - 1, self.grid_y - 1)
        self.worker_coords = [c for c in self.all_coords if c != self.parser_coord] or [self.parser_coord]

        cap_env = os.environ.get("AV1_MAX_WORKERS")
        cap = int(cap_env) if (max_workers is None and cap_env is not None) else max_workers
        if cap is None:
            self.max_recon_workers = len(self.worker_coords)
            self.max_loop_workers = len(self.all_coords)
        else:
            if cap < 1:
                raise ValueError("max_workers must be >= 1")
            self.max_recon_workers = min(cap, len(self.worker_coords))
            self.max_loop_workers = min(cap, len(self.all_coords))

        self._check_static_l1(input_pages=1)
        try:
            self.rom = self._track(_upload(device, _padded_words(self.rom_bytes)))
            self.state_dram = self._track(_alloc_pages(device, STATE_DATA_PAGES))
            self.filters_dram = self._track(_alloc_pages(device, FILTER_PAGES))
            self.events_dram = self._track(_alloc_pages(device, self.event_max_pages))
            self.sb_dir_dram = self._track(_alloc_pages(device, SB_DIR_PAGES))
            self.parse_hdr = self._track(_alloc_pages(device, 1))
            self.meta_dram = self._track(_alloc_pages(device, 1))
            self.refs_dram = self._track(_alloc_pages(device, 8 * self.slot_pages))
            self.wave_sync_dram = self._track(_alloc_zero_pages(device, WAVE_SYNC_PAGES))
            self.worker_done_dram = self._track(_alloc_zero_pages(device, self.max_recon_workers))
            self.loop_dram_a = self._track(_alloc_pages(device, self.slot_pages))
            self.loop_dram_b = self._track(_alloc_pages(device, self.slot_pages))
            self.loop_dram_c = self._track(_alloc_pages(device, self.slot_pages))
            self.loop_sync_dram = self._track(_alloc_zero_pages(device, self.max_loop_workers))
        except Exception:
            self.close()
            raise

    def __enter__(self) -> AV1Decoder:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _track(self, tensor):
        self.tensors.append(tensor)
        return tensor

    def _check_static_l1(self, input_pages: int) -> tuple[int, int, int]:
        parse_l1 = (
            input_pages + self.rom_pages + PARSER_PAGES + FILTER_PAGES + 1 + SB_DIR_PAGES + 1
        ) * PAGE_BYTES
        recon_l1 = (
            1 + SB_DIR_PAGES + 1 + MAILBOX_PAGES + self.slot_pages + SCRATCH_PAGES
            + self.ref_slots * self.slot_pages + 1 + 1
        ) * PAGE_BYTES
        loop_l1 = (4 * self.slot_pages + FILTER_PAGES + 1 + GRAIN_PAGES + 1 + 1 + 1) * PAGE_BYTES
        peak = max(parse_l1, recon_l1, loop_l1)
        if peak > self.l1_limit_bytes:
            raise RuntimeError(
                f"Static L1 budget exceeded: parse={parse_l1} recon={recon_l1} loop={loop_l1} "
                f"limit={self.l1_limit_bytes}"
            )
        return parse_l1, recon_l1, loop_l1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._dram is not None:
            self._dram.close()
            self._dram = None
            return
        for tensor in reversed(self.tensors):
            if tensor is not None:
                ttnn.deallocate(tensor)
        self.tensors.clear()

    def _build_parse(self, pkt_dev, input_pages: int, frame_index: int) -> ttnn.ProgramDescriptor:
        cores = _single_core_range(self.parser_coord)
        budget = _wait_cycles()
        ct, addrs = _pack_dram_args(
            (pkt_dev, self.rom, self.state_dram, self.filters_dram,
             self.events_dram, self.sb_dir_dram, self.parse_hdr),
            6,
        )
        rt = [*addrs, input_pages, PARSER_PAGES, self.event_max_pages, frame_index, budget]
        k = _make_kernel(
            self.sources["parse"], cores, ct, [(self.parser_coord, rt)], ttnn.ReaderConfigDescriptor()
        )
        cbs = [
            _cb(cores, 0, input_pages),
            _cb(cores, 1, self.rom_pages),
            _cb(cores, 2, PARSER_PAGES),
            _cb(cores, 3, FILTER_PAGES),
            _cb(cores, 4, 1),
            _cb(cores, 5, SB_DIR_PAGES),
            _cb(cores, STATUS_CB, 1),
        ]
        return ttnn.ProgramDescriptor(kernels=[k], cbs=cbs)

    def _build_recon(self, recon_dev, frame_index: int, n_workers: int) -> ttnn.ProgramDescriptor:
        active = self.worker_coords[:n_workers]
        cores = _coords_to_range_set(active)
        budget = _wait_cycles()
        ct, addrs = _pack_dram_args(
            (self.events_dram, self.meta_dram, self.refs_dram, self.parse_hdr,
             self.sb_dir_dram, self.wave_sync_dram, self.worker_done_dram, recon_dev),
            7,
        )
        base_rt = [
            *addrs, SCRATCH_PAGES, self.slot_pages, MAILBOX_PAGES, self.event_max_pages,
            frame_index, budget, self.ref_slots,
        ]
        r_k = _make_kernel(
            self.sources["recon_reader"],
            cores,
            ct,
            [(coord, [*base_rt, rank, n_workers]) for rank, coord in enumerate(active)],
            ttnn.ReaderConfigDescriptor(),
        )
        c_k = _make_kernel(
            self.sources["recon_compute"],
            cores,
            [],
            [(coord, [budget]) for coord in active],
            ttnn.ComputeConfigDescriptor(),
        )
        cbs = [
            _cb(cores, 0, 1),
            _cb(cores, 1, SB_DIR_PAGES),
            _cb(cores, 2, 1),
            _cb(cores, 3, MAILBOX_PAGES),
            _cb(cores, 4, self.slot_pages),
            _cb(cores, 5, SCRATCH_PAGES),
            _cb(cores, 7, self.ref_slots * self.slot_pages),
            _cb(cores, 8, 1),
            _cb(cores, STATUS_CB, 1),
        ]
        return ttnn.ProgramDescriptor(kernels=[r_k, c_k], semaphores=[_control_semaphore(cores)], cbs=cbs)

    def _build_loop(self, recon_dev, loop_dev, frame_index: int, n_loop: int) -> ttnn.ProgramDescriptor:
        active = self.all_coords[:n_loop]
        cores = _coords_to_range_set(active)
        budget = _wait_cycles()
        ct, addrs = _pack_dram_args(
            (recon_dev, self.filters_dram, self.meta_dram, self.refs_dram,
             self.loop_dram_a, self.loop_dram_b, self.loop_dram_c, self.loop_sync_dram, loop_dev),
            8,
        )
        base_rt = [*addrs, self.slot_pages, budget, frame_index]
        r_k = _make_kernel(
            self.sources["loop_reader"],
            cores,
            ct,
            [(coord, [*base_rt, rank, n_loop, self.max_loop_workers]) for rank, coord in enumerate(active)],
            ttnn.ReaderConfigDescriptor(),
        )
        c_k = _make_kernel(
            self.sources["loop_compute"],
            cores,
            [],
            [(coord, [budget]) for coord in active],
            ttnn.ComputeConfigDescriptor(),
        )
        sizes = (
            self.slot_pages, self.slot_pages, self.slot_pages, self.slot_pages,
            FILTER_PAGES, 1, GRAIN_PAGES, 1, 1,
        )
        cbs = [_cb(cores, i, sz) for i, sz in enumerate(sizes)] + [_cb(cores, STATUS_CB, 1)]
        return ttnn.ProgramDescriptor(kernels=[r_k, c_k], semaphores=[_control_semaphore(cores)], cbs=cbs)

    def decode_unit(self, framed_unit: bytes, identity: int = 0) -> AV1DecodedFrame:
        if self._dram is not None:
            return self._dram.decode_unit(framed_unit, identity=identity)
        input_pages = _pages(len(framed_unit))
        self._check_static_l1(input_pages)
        idx = self.frame_index
        pkt_dev = _upload(self.device, _padded_words(framed_unit))
        try:
            parse_desc = self._build_parse(pkt_dev, input_pages, idx)
            t0 = time.perf_counter()
            ttnn.generic_op(
                [pkt_dev, self.rom, self.state_dram, self.filters_dram,
                 self.events_dram, self.sb_dir_dram, self.parse_hdr],
                parse_desc,
            )
            psec = time.perf_counter() - t0
            pwords = _read_words(self.parse_hdr)
        finally:
            ttnn.deallocate(pkt_dev)

        phead = [int(w) for w in pwords[0, :23]]
        if (phead[0], phead[1], phead[2]) != (PARSE_SIG, 0, 1):
            raise RuntimeError(f"frame={idx}: parse status/header {phead[:12]}")
        existing_hdr = phead[5]
        parse_cycles = phead[10]
        l1_parse, stk_parse = phead[11], phead[12]
        sb_rows = max(1, phead[18])
        intrabc = phead[20]

        n_workers = 1 if (existing_hdr or intrabc) else max(1, min(self.max_recon_workers, sb_rows))

        recon_dev = _alloc_pages(self.device, 1 + self.slot_pages)
        try:
            recon_desc = self._build_recon(recon_dev, idx, n_workers)
            t0 = time.perf_counter()
            ttnn.generic_op(
                [self.events_dram, self.meta_dram, self.refs_dram, self.parse_hdr,
                 self.sb_dir_dram, self.wave_sync_dram, self.worker_done_dram, recon_dev],
                recon_desc,
            )
            rsec = time.perf_counter() - t0
            rwords = _read_words(recon_dev)
            head = [int(w) for w in rwords[0, :44]]
            if (head[0], head[1], head[2]) != (PARSE_SIG, 0, 1):
                raise RuntimeError(f"frame={idx}: recon status/header {head[:12]}")
            w, h, stride, rows, mono, ftype = head[3:9]
            recon_cycles = head[9]
            l1_recon, stk_recon = head[10], head[11]
            recon_workers = head[12] or n_workers
            intra_blocks = head[14]
            ic = tuple(head[18:28])
            refresh, show, existing = head[34], head[35], head[36]

            lsec = 0.0
            l1_loop = 0
            stk_loop = 0
            loop_cycles = (0, 0, 0, 0)
            loop_workers = 0
            if existing:
                pic_words = rwords[1 : 1 + self.slot_pages]
            else:
                n_loop = max(1, min(self.max_loop_workers, (h + 7) // 8))
                loop_dev = _alloc_pages(self.device, 1 + self.slot_pages)
                try:
                    loop_desc = self._build_loop(recon_dev, loop_dev, idx, n_loop)
                    t0 = time.perf_counter()
                    ttnn.generic_op(
                        [recon_dev, self.filters_dram, self.meta_dram, self.refs_dram,
                         self.loop_dram_a, self.loop_dram_b, self.loop_dram_c,
                         self.loop_sync_dram, loop_dev],
                        loop_desc,
                    )
                    lsec = time.perf_counter() - t0
                    lwords = _read_words(loop_dev)
                finally:
                    ttnn.deallocate(loop_dev)
                lhead = [int(x) for x in lwords[0, :26]]
                if (lhead[0], lhead[1]) != (LOOP_SIG, 0):
                    raise RuntimeError(f"frame={idx}: loop status/header {lhead[:10]}")
                l1_loop = lhead[8]
                loop_cycles = tuple(lhead[10:14])
                stk_loop = lhead[24]
                loop_workers = lhead[25] or n_loop
                pic_words = lwords[1 : 1 + self.slot_pages]

            i420 = b""
            poc = self.shown_index
            if show:
                i420 = _cropped_i420(pic_words.reshape(-1).view(np.uint8), w, h, stride, rows, mono)
                self.shown_index += 1
            self.frame_index += 1
            return AV1DecodedFrame(
                width=w,
                height=h,
                i420=i420,
                poc=poc,
                identity=identity,
                frame_type=ftype,
                existing=existing,
                show=show,
                refresh=refresh,
                l1_bytes=max(l1_parse, l1_recon, l1_loop),
                stack_bytes=max(stk_parse, stk_recon, stk_loop),
                seconds=psec + rsec + lsec,
                intra_blocks=intra_blocks,
                inter_counts=ic,
                parse_cycles=parse_cycles,
                recon_cycles=recon_cycles,
                loop_cycles=loop_cycles,
                recon_workers=recon_workers,
                loop_workers=loop_workers,
            )
        finally:
            ttnn.deallocate(recon_dev)

    def decode_packet(self, raw_packet: bytes, identity: int = 0) -> list[AV1DecodedFrame]:
        if self._dram is not None:
            return self._dram.decode_packet(raw_packet, identity=identity)
        return [self.decode_unit(frame_unit_bytes(u), identity=identity) for u in split_obu_frames(raw_packet)]
