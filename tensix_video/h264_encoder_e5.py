# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core H.264 Main profile (CABAC, quarter-pel ME, rate control) Tensix encoder.

Supports progressive 8-bit I420 frames up to 1920x1088 across generic Tensix grids:
  - Pass 1: worker cores + CABAC/RC entropy cores across horizontal slices
  - Pass 2: min(grid_cores, mb_rows) 2-MB wavefront H.264 section 8.7 deblocking cores
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from struct import pack_into, unpack_from
from time import perf_counter

import numpy as np

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "h264enc_e5"
PAGE = 1024
TILE = 4096
SLOT = 2048
DMA_ALIGNMENT = 64
STACK = 12288
WORKER_SCRATCH = 229376
DEBLOCK_SCRATCH = 102400
MAX_SLICES = 15
RUNTIME_SLOTS = 28
INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$')


def aligned(size: int, multiple: int) -> int:
    return (size + multiple - 1) // multiple * multiple


def pages(size: int, page: int = PAGE) -> int:
    return (size + page - 1) // page


def _inline_source(path: Path, seen: set[Path] | None = None) -> str:
    if seen is None:
        seen = set()
    resolved = path.resolve()
    if resolved in seen:
        return ""
    seen.add(resolved)
    out: list[str] = []
    for line in resolved.read_text().splitlines():
        if line.strip() == "#pragma once":
            continue
        m = INCLUDE_RE.match(line)
        if m:
            candidate = resolved.parent / m.group(1)
            if candidate.is_file():
                out.append(_inline_source(candidate, seen))
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def _coords_to_range_set(tt, coords: list[tuple[int, int]]):
    by_row: dict[int, list[int]] = {}
    for x, y in coords:
        by_row.setdefault(y, []).append(x)
    ranges: list[tuple[int, int, int, int]] = []
    for y in sorted(by_row):
        xs = sorted(by_row[y])
        x0 = prev = xs[0]
        for x in xs[1:]:
            if x == prev + 1:
                prev = x
            else:
                ranges.append((x0, y, prev, y))
                x0 = prev = x
        ranges.append((x0, y, prev, y))
    merged: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in ranges:
        if merged and merged[-1][0] == x0 and merged[-1][2] == x1 and merged[-1][3] + 1 == y0:
            merged[-1] = (x0, merged[-1][1], x1, y1)
        else:
            merged.append((x0, y0, x1, y1))
    return tt.CoreRangeSet([
        tt.CoreRange(tt.CoreCoord(x0, y0), tt.CoreCoord(x1, y1))
        for x0, y0, x1, y1 in merged
    ])


@dataclass(frozen=True)
class EncodedFrame:
    annex_b: bytes
    level_idc: int
    reconstruction: bytes | None = None
    is_p: bool = False
    qp: int = 26
    next_qp: int = 26
    debt_bits: int = 0
    device_s: float = 0.0
    deblock_s: float = 0.0


class H264Encoder:
    """Drop-in Main/CABAC/qpel/RC H.264 encoder for generic Tensix grids."""

    def __init__(self, width: int, height: int, *, qp: int = 26, target_bps: int = 0,
                 gop: int = 32, fps: tuple[int, int] = (30, 1), device=None,
                 reconstruction: bool = False, output_capacity: int | None = None,
                 num_slices: int | None = None,
                 core_coords: list[tuple[int, int]] | None = None):
        if not isinstance(width, int) or isinstance(width, bool) or (
            not isinstance(height, int) or isinstance(height, bool)
        ) or not (2 <= width <= 1920 and 2 <= height <= 1088) or width % 2 or height % 2:
            raise ValueError("dimensions must be even and within 1920 by 1088")
        if not isinstance(qp, int) or isinstance(qp, bool) or not 0 <= qp <= 51:
            raise ValueError("QP must be an integer from 0 through 51")
        if not isinstance(target_bps, int) or isinstance(target_bps, bool) or not 0 <= target_bps <= 0xFFFFFFFF:
            raise ValueError("target_bps must be a non-negative 32-bit integer")
        if not isinstance(gop, int) or isinstance(gop, bool) or gop < 1:
            raise ValueError("GOP must be a positive integer")
        fps_num, fps_den = fps
        if not (isinstance(fps_num, int) and isinstance(fps_den, int)
                and 1 <= fps_num <= 0x7FFFFFFF and 1 <= fps_den <= 0xFFFFFFFF):
            raise ValueError("invalid frame cadence")
        if output_capacity is not None and (
            not isinstance(output_capacity, int) or isinstance(output_capacity, bool)
            or not 1 <= output_capacity <= 0xFFFFFC00
        ):
            raise ValueError("invalid output capacity")
        if num_slices is not None and (
            not isinstance(num_slices, int) or isinstance(num_slices, bool)
            or not 1 <= num_slices <= MAX_SLICES
        ):
            raise ValueError(f"num_slices must be in 1..{MAX_SLICES}")

        import torch
        import ttnn
        from kernels.h264enc_e5.program import program_image

        self._torch = torch
        self._tt = ttnn
        self._owned = device is None
        self._device = ttnn.open_device(device_id=0) if self._owned else device

        self._cols = aligned(width, 16) // 16
        self._rows = aligned(height, 16) // 16
        self._layout = [(width, height, aligned(width, DMA_ALIGNMENT))] + [
            (width // 2, height // 2, aligned(width // 2, DMA_ALIGNMENT))
        ] * 2
        self._mb_layout = [
            (self._cols * 16, self._rows * 16, aligned(self._cols * 16, DMA_ALIGNMENT)),
            (self._cols * 8, self._rows * 8, aligned(self._cols * 8, DMA_ALIGNMENT)),
            (self._cols * 8, self._rows * 8, aligned(self._cols * 8, DMA_ALIGNMENT)),
        ]
        self._picture_bytes = sum(stride * h for _, h, stride in self._layout)
        self._mb_bytes = sum(stride * h for _, h, stride in self._mb_layout)
        self._visible_bytes = width * height * 3 // 2
        self._return_recon = reconstruction
        self._init_qp = 26 if target_bps else qp
        self._target_bps = target_bps
        self._picture = [width, height, fps_num, fps_den, self._init_qp]
        self._gop = gop
        self._frame_idx = 0
        self._idr_count = 0
        self._tag = 1
        self._failed = False

        if core_coords is not None:
            all_coords = [(int(x), int(y)) for x, y in core_coords]
            total_cores = len(all_coords)
            if total_cores < 2:
                raise ValueError(f"core_coords needs at least 2 cores, got {total_cores}")
        else:
            grid = self._device.compute_with_storage_grid_size()
            gx, gy = int(grid.x), int(grid.y)
            total_cores = gx * gy
            if total_cores < 2:
                raise ValueError(f"device grid {gx}x{gy} needs at least 2 cores")
            all_coords = [(x, y) for y in range(gy) for x in range(gx)]

        if num_slices is not None:
            self._num_slices = min(num_slices, self._rows, total_cores // 2)
        elif self._rows >= 25 and total_cores >= 10:
            self._num_slices = min(12, max(5, min(self._rows // 5, total_cores // 8)))
        elif self._rows >= 17 and total_cores >= 24:
            self._num_slices = 4
        elif self._rows >= 17 and total_cores >= 4:
            self._num_slices = 2
        else:
            self._num_slices = 1
        if self._num_slices < 1 or self._num_slices > MAX_SLICES:
            raise ValueError(f"slice count {self._num_slices} exceeds MAX_SLICES ({MAX_SLICES})")
        self._entropy_coords = all_coords[-self._num_slices:]
        avail_workers = all_coords[:-self._num_slices]
        self._worker_assignments: list[tuple[tuple[int, int], int, int, int]] = []
        rem_workers = list(avail_workers)
        for sid in range(self._num_slices):
            y0 = (sid * self._rows) // self._num_slices
            y1 = ((sid + 1) * self._rows) // self._num_slices
            s_rows = y1 - y0
            share = len(avail_workers) // self._num_slices + (1 if sid < (len(avail_workers) % self._num_slices) else 0)
            nw = max(1, min(share, s_rows))
            assigned = rem_workers[:nw]
            rem_workers = rem_workers[nw:]
            for r_idx, coord in enumerate(assigned):
                self._worker_assignments.append((coord, sid, r_idx, nw))
        self._worker_coords = [a[0] for a in self._worker_assignments]
        self._db_coords = all_coords[:min(len(all_coords), self._rows)]
        self.active_pass1_cores = len(self._worker_coords) + self._num_slices
        self.active_pass2_cores = len(self._db_coords)
        self._db_l1_sync = (
            len(self._db_coords) >= self._rows
            and hasattr(self._device, "worker_core_from_logical_core")
        )
        self._db_next_noc: list[tuple[int, int]] = []
        for rank in range(len(self._db_coords)):
            if self._db_l1_sync and rank + 1 < self._rows:
                nx, ny = self._db_coords[rank + 1]
                nc = self._device.worker_core_from_logical_core(ttnn.CoreCoord(nx, ny))
                self._db_next_noc.append((int(nc.x), int(nc.y)))
            else:
                self._db_next_noc.append((0xFFFFFFFF, 0xFFFFFFFF))

        if os.environ.get("TT_METAL_SIMULATOR"):
            self._wait_unit = max(1 << 26, self._cols * self._rows * 1048576) // 256
        else:
            self._wait_unit = (15 * 1_000_000_000) // 256

        code = program_image()
        self._code_pages = pages(len(code) * 4, TILE)
        self._worker_grid = _coords_to_range_set(ttnn, self._worker_coords)
        self._entropy_grid = _coords_to_range_set(ttnn, self._entropy_coords)
        self._deblock_grid = _coords_to_range_set(ttnn, self._db_coords)
        self._entropy_scratch = max(2 * DMA_ALIGNMENT, aligned(self._cols * 16, DMA_ALIGNMENT) + DMA_ALIGNMENT)

        self._reader_src = _inline_source(KERNELS / "reader.cpp")
        self._reader_i_src = "#define H264ENC_SLICE_I\n" + self._reader_src
        self._reader_p_src = "#define H264ENC_SLICE_P\n" + self._reader_src
        self._writer_src = _inline_source(KERNELS / "writer.cpp")
        self._writer_i_src = "#define H264ENC_SLICE_I\n" + self._writer_src
        self._writer_p_src = "#define H264ENC_SLICE_P\n" + self._writer_src
        self._entropy_reader_src = _inline_source(KERNELS / "entropy_reader.cpp")
        self._entropy_writer_src = _inline_source(KERNELS / "entropy_writer.cpp")
        self._deblock_reader_src = _inline_source(KERNELS / "deblock_reader.cpp")
        self._compute_src = (KERNELS / "compute.cpp").read_text()

        self._source = self._records = self._unfiltered = self._recon = self._ref = None
        self._dmeta = self._rc = self._db_sync = self._completion = self._output = self._code = None
        self._prev_used_qp = self._init_qp
        self._src_contiguous = all(w == s for w, _, s in self._layout)
        self._src_pages = pages(self._picture_bytes, PAGE)
        self._src_buf = np.zeros(self._src_pages * PAGE, dtype=np.uint8)
        self._src_torch = self._torch.from_numpy(self._src_buf).view(self._torch.uint32).reshape(self._src_pages, PAGE // 4)
        try:
            words = np.zeros(self._code_pages * (TILE // 4), dtype="<u4")
            words[:len(code)] = np.asarray(code, dtype="<u4")
            self._code = self._upload_u32(words.reshape(-1, TILE // 4))
            self._source = self._allocate(self._picture_bytes)
            self._records = self._upload_u32(np.zeros((SLOT * self._cols * self._rows // PAGE, PAGE // 4), dtype="<u4"))
            self._unfiltered = self._allocate(self._mb_bytes)
            self._recon = self._allocate(self._mb_bytes)
            self._ref = self._allocate(self._mb_bytes)
            dmeta_bytes = aligned(self._rows * aligned(self._cols * 16, DMA_ALIGNMENT), PAGE)
            self._dmeta = self._allocate(dmeta_bytes)
            sync_pages = pages(self._rows * self._cols * (4 * DMA_ALIGNMENT), PAGE)
            self._db_sync = self._upload_u32(np.zeros((sync_pages, PAGE // 4), dtype="<u4"))
            rc_init = bytearray(PAGE)
            pack_into("<qQ4I", rc_init, 0, 0, 0, self._init_qp, self._target_bps, 0, self._init_qp)
            self._rc = self._upload_bytes(rc_init)
            self._completion = self._upload_bytes(bytes(PAGE))
            default_cap = min(512 * 1024, max(256 * 1024, self._cols * self._rows * 64))
            raw_cap = default_cap if output_capacity is None else output_capacity
            cap = aligned(max(raw_cap, self._num_slices * PAGE), self._num_slices * PAGE)
            self._output = self._allocate(cap)
            self._output_pages = pages(cap, PAGE)

            self._ct = self._ct_args(self._source)
            self._db_ct = self._ct_args(self._unfiltered)
            self._entropy_cbs = [
                self._cb(self._entropy_grid, 8, ttnn.int32, SLOT + DMA_ALIGNMENT, 2 * (SLOT + DMA_ALIGNMENT)),
                self._cb(self._entropy_grid, 10, ttnn.int32, STACK, STACK),
                self._cb(self._entropy_grid, 11, ttnn.int32, self._entropy_scratch, self._entropy_scratch),
            ]
            self._worker_cbs = [
                *[self._cb(self._worker_grid, i, ttnn.int32, TILE, TILE) for i in (0, 1, 2, 16)],
                self._cb(self._worker_grid, 3, ttnn.bfloat16, 2048, 2048),
                self._cb(self._worker_grid, 4, ttnn.int32, 64, 64),
                self._cb(self._worker_grid, 6, ttnn.int32, TILE, self._code_pages * TILE),
                self._cb(self._worker_grid, 8, ttnn.int32, SLOT + DMA_ALIGNMENT, 8 * (SLOT + DMA_ALIGNMENT)),
                self._cb(self._worker_grid, 9, ttnn.int32, STACK, STACK),
                self._cb(self._worker_grid, 10, ttnn.int32, STACK, STACK),
                self._cb(self._worker_grid, 11, ttnn.int32, WORKER_SCRATCH + DMA_ALIGNMENT,
                         WORKER_SCRATCH + DMA_ALIGNMENT),
            ]
            self._all_pass1_cbs = [*self._entropy_cbs, *self._worker_cbs]
            math = ttnn.ComputeConfigDescriptor(math_approx_mode=False, fp32_dest_acc_en=True)
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for idx in (0, 1, 2):
                modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            math.unpack_to_dest_mode = modes
            self._compute_desc = self._kernel(
                self._compute_src, self._worker_grid, [self._code_pages], ttnn.RuntimeArgs(), math
            )
            self._deblock_cbs = [
                self._cb(self._deblock_grid, 9, ttnn.int32, STACK, STACK),
                self._cb(self._deblock_grid, 11, ttnn.int32, DEBLOCK_SCRATCH + DMA_ALIGNMENT,
                         DEBLOCK_SCRATCH + DMA_ALIGNMENT),
            ]
        except BaseException:
            self.close()
            raise

    def _allocate(self, byte_count: int):
        tt = self._tt
        return tt.allocate_tensor_on_device(
            tt.Shape([pages(byte_count, PAGE), PAGE // 4]),
            tt.uint32, tt.ROW_MAJOR_LAYOUT, self._device, tt.DRAM_MEMORY_CONFIG,
        )

    def _upload_u32(self, arr: np.ndarray):
        tt = self._tt
        return tt.Tensor(
            tensor=np.ascontiguousarray(arr, dtype="<u4"),
            data_type=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT,
            mem_config=tt.DRAM_MEMORY_CONFIG, device=self._device,
        )

    def _upload_bytes(self, data: bytes | bytearray):
        count = pages(len(data), PAGE)
        padded = bytearray(count * PAGE)
        padded[:len(data)] = data
        return self._upload_u32(np.frombuffer(padded, dtype="<u4").reshape(count, PAGE // 4))

    def _download(self, tensor) -> bytes:
        return np.ascontiguousarray(tensor.cpu().to_numpy(), dtype="<u4").tobytes()

    def _download_u8(self, tensor) -> np.ndarray:
        return np.ascontiguousarray(tensor.cpu().to_numpy(), dtype="<u4").view(np.uint8).ravel()

    def _download_prefix(self, tensor, byte_size: int, total_pages: int) -> bytes:
        need_pages = max(1, pages(byte_size, PAGE))
        if total_pages > 512 and need_pages * 2 < total_pages:
            sliced = self._tt.slice(tensor, [0, 0], [need_pages, PAGE // 4], [1, 1])
            try:
                return self._download(sliced)[:byte_size]
            finally:
                self._tt.deallocate(sliced)
        return self._download(tensor)[:byte_size]

    def _upload_source(self, raw: memoryview) -> None:
        src_arr = np.frombuffer(raw, dtype=np.uint8)
        if self._src_contiguous:
            self._src_buf[:self._visible_bytes] = src_arr
        else:
            src = dst = 0
            for width, height, stride in self._layout:
                plane_dst = self._src_buf[dst:dst + height * stride].reshape(height, stride)
                plane_dst[:, :width] = src_arr[src:src + height * width].reshape(height, width)
                src += height * width
                dst += height * stride
        host = self._tt.from_torch(self._src_torch, dtype=self._tt.uint32, layout=self._tt.ROW_MAJOR_LAYOUT)
        self._tt.copy_host_to_device_tensor(host, self._source)

    def _visible_from_mb(self, raw_u8: np.ndarray) -> bytes:
        result = np.empty(self._visible_bytes, dtype=np.uint8)
        src = dst = 0
        for (vw, vh, _), (_, mh, mstride) in zip(self._layout, self._mb_layout):
            plane = raw_u8[src:src + mh * mstride].reshape(mh, mstride)
            result[dst:dst + vh * vw].reshape(vh, vw)[:] = plane[:vh, :vw]
            src += mh * mstride
            dst += vh * vw
        return result.tobytes()

    def _pad_rt(self, values: list[int]) -> list[int]:
        if len(values) > RUNTIME_SLOTS:
            raise ValueError("runtime args exceed RUNTIME_SLOTS")
        return [*values, *([0] * (RUNTIME_SLOTS - len(values)))]

    def _cb(self, grid, index: int, dtype, page_bytes: int, total_bytes: int):
        tt = self._tt
        fmt = tt.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)
        return tt.CBDescriptor(total_size=total_bytes, core_ranges=grid, format_descriptors=[fmt])

    def _kernel(self, src: str, grid, ct_args: list[int], rt_args, config):
        tt = self._tt
        return tt.KernelDescriptor(
            kernel_source=src,
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid,
            compile_time_args=ct_args,
            runtime_args=rt_args,
            config=config,
        )

    def _ct_args(self, page_tensor) -> list[int]:
        tt = self._tt
        page_args = tt.TensorAccessorArgs(page_tensor).get_compile_time_args()
        code_args = tt.TensorAccessorArgs(self._code).get_compile_time_args()
        return [self._code_pages, 3, 3 + len(page_args), *page_args, *code_args]

    def _fill_pass1_rt(self, source, *, analyze: bool, is_p: bool, frame_num: int, idr_pic_id: int,
                       er_args, w_args=None) -> list:
        buffers = [source, self._records, self._unfiltered, self._output,
                   self._completion, self._code, self._ref, self._dmeta, self._rc]
        common = [b.buffer_address() for b in buffers] + [
            *self._picture, self._tag, int(is_p), frame_num, idr_pic_id, 1, 1, self._init_qp,
        ]
        count = len(self._worker_coords)
        out_pages = self._output_pages
        ns = self._num_slices
        for sid, (ex, ey) in enumerate(self._entropy_coords):
            er_args[ex][ey] = self._pad_rt([*common, 0, count, out_pages, self._wait_unit, sid, ns])
        if analyze and w_args is not None:
            for (x, y), sid, r_idx, nw in self._worker_assignments:
                w_args[x][y] = self._pad_rt([*common, r_idx, nw, out_pages, self._wait_unit, sid, ns])
        return buffers

    def _build_pass1(self, source, *, analyze: bool, is_p: bool, frame_num: int, idr_pic_id: int):
        tt = self._tt
        ct = self._ct
        er_args = tt.RuntimeArgs()
        w_args = tt.RuntimeArgs() if analyze else None
        buffers = self._fill_pass1_rt(source, analyze=analyze, is_p=is_p, frame_num=frame_num,
                                      idr_pic_id=idr_pic_id, er_args=er_args, w_args=w_args)
        er_desc = self._kernel(self._entropy_reader_src, self._entropy_grid, ct, er_args, tt.ReaderConfigDescriptor())
        ew_desc = self._kernel(self._entropy_writer_src, self._entropy_grid, ct, er_args, tt.WriterConfigDescriptor())
        if not analyze:
            return buffers, tt.ProgramDescriptor(kernels=[er_desc, ew_desc], semaphores=[], cbs=self._entropy_cbs)

        r_desc = self._kernel(
            self._reader_p_src if is_p else self._reader_i_src,
            self._worker_grid, ct, w_args, tt.ReaderConfigDescriptor(),
        )
        w_desc = self._kernel(
            self._writer_p_src if is_p else self._writer_i_src,
            self._worker_grid, ct, w_args, tt.WriterConfigDescriptor(),
        )
        return buffers, tt.ProgramDescriptor(
            kernels=[er_desc, ew_desc, r_desc, w_desc, self._compute_desc],
            semaphores=[],
            cbs=self._all_pass1_cbs,
        )

    def _fill_deblock_rt(self, *, is_p: bool, frame_num: int, idr_pic_id: int, db_args) -> list:
        buffers = [self._unfiltered, self._db_sync, self._recon, self._unfiltered,
                   self._completion, self._code, self._ref, self._dmeta, self._rc]
        common = [b.buffer_address() for b in buffers] + [
            *self._picture, self._tag, int(is_p), frame_num, idr_pic_id, 1, 1, self._init_qp,
        ]
        db_count = len(self._db_coords)
        use_l1 = 1 if self._db_l1_sync else 0
        for rank, (x, y) in enumerate(self._db_coords):
            nx, ny = self._db_next_noc[rank]
            db_args[x][y] = self._pad_rt([*common, rank, db_count, use_l1, self._wait_unit, nx, ny])
        return buffers

    def _build_deblock(self, *, is_p: bool, frame_num: int, idr_pic_id: int):
        tt = self._tt
        db_args = tt.RuntimeArgs()
        buffers = self._fill_deblock_rt(is_p=is_p, frame_num=frame_num, idr_pic_id=idr_pic_id, db_args=db_args)
        r_desc = self._kernel(self._deblock_reader_src, self._deblock_grid, self._db_ct, db_args, tt.ReaderConfigDescriptor())
        return buffers, tt.ProgramDescriptor(kernels=[r_desc], semaphores=[], cbs=self._deblock_cbs)

    def _run_op(self, buffers, desc) -> float:
        t0 = perf_counter()
        self._tt.generic_op(buffers, desc)
        self._tt.synchronize_device(self._device)
        return perf_counter() - t0

    def _validate_frame(self, i420) -> memoryview:
        if self._device is None or self._failed:
            raise RuntimeError("encoder is closed or failed")
        raw = memoryview(i420).cast("B")
        if len(raw) != self._visible_bytes:
            raise ValueError(f"expected {self._visible_bytes} bytes of I420")
        if self._tag > 0xFFFFFFFF:
            raise OverflowError("encoder frame tag overflowed uint32")
        return raw

    def _prepare_frame(self, raw: memoryview):
        is_p = (self._frame_idx % self._gop) != 0
        frame_num = (self._frame_idx % self._gop) % 16 if is_p else 0
        idr_pic_id = self._idr_count & 1
        self._upload_source(raw)
        p1_bufs, p1_desc = self._build_pass1(self._source, analyze=True, is_p=is_p,
                                             frame_num=frame_num, idr_pic_id=idr_pic_id)
        db_bufs, db_desc = self._build_deblock(is_p=is_p, frame_num=frame_num, idr_pic_id=idr_pic_id)
        return (is_p, frame_num, idr_pic_id), (p1_bufs, p1_desc), (db_bufs, db_desc)

    def _finish_frame(self, state, dev_s: float) -> EncodedFrame:
        is_p, frame_num, idr_pic_id = state
        deblock_s = 0.0
        comp = self._download(self._completion)
        status, size, level, next_qp, used_qp, debt_lo, debt_hi = unpack_from("<7I", comp)
        (db_status,) = unpack_from("<I", comp, DMA_ALIGNMENT)
        if status == 1:
            new_cap = aligned(max(size, self._output_pages * PAGE * 2), self._num_slices * PAGE)
            self._tt.deallocate(self._output)
            self._output = None
            self._output = self._allocate(new_cap)
            self._output_pages = pages(new_cap, PAGE)
            buffers, desc = self._build_pass1(self._source, analyze=False, is_p=is_p,
                                              frame_num=frame_num, idr_pic_id=idr_pic_id)
            dev_s += self._run_op(buffers, desc)
            comp = self._download(self._completion)
            status, size, level, next_qp, used_qp, debt_lo, debt_hi = unpack_from("<7I", comp)
            if status == 0 and self._target_bps > 0 and used_qp != self._prev_used_qp:
                self._tag += 1
                db_bufs, db_desc = self._build_deblock(is_p=is_p, frame_num=frame_num, idr_pic_id=idr_pic_id)
                deblock_s = self._run_op(db_bufs, db_desc)
                dev_s += deblock_s
                (db_status,) = unpack_from("<I", self._download(self._completion), DMA_ALIGNMENT)
        if status == 3:
            raise RuntimeError("encoder cross-core wait timed out")
        if status == 2:
            raise ValueError("picture exceeds supported Main profile levels")
        if status or not 0 < size <= self._output_pages * PAGE or not level:
            raise RuntimeError(f"invalid encoder completion status {status}, byte count {size}")

        if db_status != 0:
            raise RuntimeError(f"encoder Pass-2 deblock wait timed out (status={db_status})")

        debt_u64 = (debt_hi << 32) | debt_lo
        debt_s64 = debt_u64 - (1 << 64) if debt_u64 >= (1 << 63) else debt_u64

        annex_b = self._download_prefix(self._output, size, self._output_pages)
        recon = self._visible_from_mb(self._download_u8(self._recon)) if self._return_recon else None
        self._ref, self._recon = self._recon, self._ref

        if not is_p:
            self._idr_count += 1
        self._frame_idx += 1
        self._tag += 1
        self._prev_used_qp = used_qp
        return EncodedFrame(annex_b, level, recon, is_p, used_qp, next_qp, debt_s64, dev_s, deblock_s)

    def encode(self, i420) -> EncodedFrame:
        raw = self._validate_frame(i420)
        try:
            state, (p1_bufs, p1_desc), (db_bufs, db_desc) = self._prepare_frame(raw)
            t0 = perf_counter()
            self._tt.generic_op(p1_bufs, p1_desc)
            self._tt.generic_op(db_bufs, db_desc)
            self._tt.synchronize_device(self._device)
            dev_s = perf_counter() - t0
            return self._finish_frame(state, dev_s)
        except BaseException:
            self._failed = True
            raise

    def close(self) -> None:
        for name in ("_source", "_records", "_unfiltered", "_recon", "_ref", "_dmeta", "_rc",
                     "_db_sync", "_completion", "_output", "_code"):
            tensor = getattr(self, name, None)
            setattr(self, name, None)
            if tensor is not None:
                try:
                    self._tt.deallocate(tensor)
                except Exception:
                    pass
        if self._owned and self._device is not None:
            try:
                self._tt.close_device(self._device)
            except Exception:
                pass
        self._device = None
        self._owned = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


H264EncoderE5 = H264Encoder
