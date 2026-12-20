# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core HEVC Main 8-bit (quarter-pel ME, parallel deblocking, rate control) Tensix encoder."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from struct import pack, unpack_from
from time import perf_counter

import numpy as np

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "hevcenc"
PAGE = 1024
TILE = 4096
SLOT = 2048
DMA_ALIGNMENT = 64
STACK = 16384
WORKER_SCRATCH = 245760
DEBLOCK_SCRATCH = 81920
MAX_SLICES = 15
RUNTIME_SLOTS = 32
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
    by_y: dict[int, list[int]] = {}
    for x, y in coords:
        by_y.setdefault(y, []).append(x)
    row_spans: list[tuple[int, int, int, int]] = []
    for y in sorted(by_y):
        xs = sorted(by_y[y])
        s = e = xs[0]
        for x in xs[1:]:
            if x == e + 1:
                e = x
            else:
                row_spans.append((s, y, e, y))
                s = e = x
        row_spans.append((s, y, e, y))
    merged: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in row_spans:
        if merged and merged[-1][0] == x0 and merged[-1][2] == x1 and merged[-1][3] + 1 == y0:
            merged[-1] = (x0, merged[-1][1], x1, y1)
        else:
            merged.append((x0, y0, x1, y1))
    return tt.CoreRangeSet([
        tt.CoreRange(tt.CoreCoord(x0, y0), tt.CoreCoord(x1, y1))
        for x0, y0, x1, y1 in merged
    ])


@dataclass(frozen=True)
class HEVCEncodedFrame:
    annex_b: bytes
    level_idc: int
    is_p: bool
    poc: int
    qp: int
    next_qp: int
    debt: int
    reconstruction: bytes | None
    device_s: float
    deblock_s: float
    deblock_v_s: float
    deblock_h_s: float


class HEVCEncoder:
    """HEVC Main 8-bit multi-core inter encoder for generic Tensix grids."""

    def __init__(self, width: int, height: int, *, qp: int = 26, target_bps: int = 0,
                 fps: tuple[int, int] | None = None, fps_num: int = 30000, fps_den: int = 1001,
                 gop: int = 32, device=None, reconstruction: bool = False,
                 num_slices: int | None = None,
                 core_coords: list[tuple[int, int]] | None = None):
        if fps is not None:
            fps_num, fps_den = fps
        if width <= 0 or height <= 0 or width % 2 or height % 2 or width > 1920 or height > 1088:
            raise ValueError("HEVC encoder requires even dimensions up to 1920x1088")
        if not 0 <= qp <= 51:
            raise ValueError("QP must lie in 0..51")
        if target_bps < 0 or fps_num <= 0 or fps_den <= 0:
            raise ValueError("invalid rate control or frame rate parameters")
        if gop < 1 or gop > 128:
            raise ValueError("GOP must lie in 1..128")
        if num_slices is not None and (
            not isinstance(num_slices, int) or isinstance(num_slices, bool)
            or not 1 <= num_slices <= MAX_SLICES
        ):
            raise ValueError(f"num_slices must be in 1..{MAX_SLICES}")

        import torch
        import ttnn
        from kernels.hevcenc.program import program_image

        self._torch = torch
        self._tt = ttnn
        self._width = width
        self._height = height
        self._qp = qp
        self._target_bps = int(target_bps)
        self._fps_num = int(fps_num)
        self._fps_den = int(fps_den)
        self._init_qp = 26 if self._target_bps > 0 else int(qp)
        self._gop = gop
        self._owned = device is None
        self._device = ttnn.open_device(device_id=0) if self._owned else device

        self._cols = aligned(width, 16) // 16
        self._rows = aligned(height, 16) // 16
        self._layout = [(width, height, aligned(width, DMA_ALIGNMENT))] + [
            (width // 2, height // 2, aligned(width // 2, DMA_ALIGNMENT))
        ] * 2
        self._ctu_layout = [
            (self._cols * 16, self._rows * 16, aligned(self._cols * 16, DMA_ALIGNMENT)),
            (self._cols * 8, self._rows * 8, aligned(self._cols * 8, DMA_ALIGNMENT)),
            (self._cols * 8, self._rows * 8, aligned(self._cols * 8, DMA_ALIGNMENT)),
        ]
        self._picture_bytes = sum(stride * h for _, h, stride in self._layout)
        self._ctu_bytes = sum(stride * h for _, h, stride in self._ctu_layout)
        self._visible_bytes = width * height * 3 // 2
        self._return_recon = reconstruction
        self._frame_idx = 0
        self._tag = 1
        self._failed = False

        if core_coords is not None:
            all_coords = [(int(x), int(y)) for x, y in core_coords]
            total_cores = len(all_coords)
            if total_cores < 2:
                raise ValueError("core_coords needs at least 2 cores")
        else:
            grid = self._device.compute_with_storage_grid_size()
            gx, gy = int(grid.x), int(grid.y)
            total_cores = gx * gy
            if total_cores < 2:
                raise ValueError("device grid needs at least 2 cores")
            all_coords = [(x, y) for y in range(gy) for x in range(gx)]

        if num_slices is not None:
            want_slices = num_slices
        elif self._rows >= 25 and total_cores >= 10:
            want_slices = min(12, max(5, min(self._rows // 5, total_cores // 8)))
        elif self._rows >= 17 and total_cores >= 24:
            want_slices = 4
        else:
            want_slices = 1
        self._slice_count = min(want_slices, self._rows, total_cores // 2)
        if self._slice_count < 1 or self._slice_count > MAX_SLICES:
            raise ValueError(f"slice count {self._slice_count} exceeds MAX_SLICES ({MAX_SLICES})")
        self._entropy_coords = list(reversed(all_coords))[:self._slice_count]
        entropy_set = set(self._entropy_coords)
        worker_pool = [c for c in all_coords if c not in entropy_set]

        self._slice_rows: list[tuple[int, int]] = []
        self._slice_workers: list[list[tuple[int, int]]] = []
        w_used = 0
        for sid in range(self._slice_count):
            r0 = (self._rows * sid) // self._slice_count
            r1 = (self._rows * (sid + 1)) // self._slice_count
            self._slice_rows.append((r0, r1))
            rem_slices = self._slice_count - sid
            rem_workers = len(worker_pool) - w_used
            nw = max(1, min(r1 - r0, (rem_workers + rem_slices - 1) // rem_slices))
            self._slice_workers.append(worker_pool[w_used:w_used + nw])
            w_used += nw

        self._worker_coords = [c for grp in self._slice_workers for c in grp]
        self._deblock_coords = all_coords[:min(total_cores, self._rows)]
        self.pass1_cores = len(self._worker_coords) + len(self._entropy_coords)
        self.pass2_cores = len(self._deblock_coords)
        self._db_l1_sync = (
            len(self._deblock_coords) >= self._rows
            and hasattr(self._device, "worker_core_from_logical_core")
        )
        self._db_prev_noc: list[tuple[int, int]] = []
        self._db_next_noc: list[tuple[int, int]] = []
        for rank in range(len(self._deblock_coords)):
            if self._db_l1_sync and rank > 0:
                px, py = self._deblock_coords[rank - 1]
                pc = self._device.worker_core_from_logical_core(ttnn.CoreCoord(px, py))
                self._db_prev_noc.append((int(pc.x), int(pc.y)))
            else:
                self._db_prev_noc.append((0xFFFFFFFF, 0xFFFFFFFF))
            if self._db_l1_sync and rank + 1 < self._rows:
                nx, ny = self._deblock_coords[rank + 1]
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
        self._deblock_grid = _coords_to_range_set(ttnn, self._deblock_coords)

        self._reader_src = _inline_source(KERNELS / "reader.cpp")
        self._reader_i_src = "#define HEVCENC_SLICE_I\n" + self._reader_src
        self._reader_p_src = "#define HEVCENC_SLICE_P\n" + self._reader_src
        self._writer_src = _inline_source(KERNELS / "writer.cpp")
        self._writer_i_src = "#define HEVCENC_SLICE_I\n" + self._writer_src
        self._writer_p_src = "#define HEVCENC_SLICE_P\n" + self._writer_src
        self._entropy_reader_src = _inline_source(KERNELS / "entropy_reader.cpp")
        self._entropy_writer_src = _inline_source(KERNELS / "entropy_writer.cpp")
        self._deblock_reader_src = _inline_source(KERNELS / "deblock_reader.cpp")
        self._compute_src = (KERNELS / "compute.cpp").read_text()

        self._source = self._records = self._unfiltered = self._recon = self._ref = None
        self._dmeta = self._completion = self._output = self._code = self._rc = None
        self._prev_used_qp = self._init_qp
        self._prev_next_qp = self._init_qp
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
            self._unfiltered = self._allocate(self._ctu_bytes)
            self._recon = self._allocate(self._ctu_bytes)
            self._ref = self._allocate(self._ctu_bytes)
            self._dmeta_row_stride = aligned(self._cols * 16, DMA_ALIGNMENT)
            self._dmeta = self._allocate(max(PAGE, self._rows * self._dmeta_row_stride))
            self._completion = self._upload_bytes(bytes(PAGE))
            total_init_pages = min(512, pages(max(65536, self._visible_bytes // 4), PAGE))
            self._slice_cap_pages = max(8, (total_init_pages + self._slice_count - 1) // self._slice_count)
            self._output_pages = self._slice_cap_pages * self._slice_count
            self._output = self._allocate(self._output_pages * PAGE)
            rc_init = pack("<qQIIII8I", 0, 0, self._init_qp, self._target_bps, 0, self._init_qp, *([0] * 8))
            self._rc = self._upload_bytes(rc_init)

            self._ct = self._ct_args()
            self._entropy_cbs = [
                self._cb(self._entropy_grid, 8, ttnn.int32, SLOT + DMA_ALIGNMENT, 2 * (SLOT + DMA_ALIGNMENT)),
                self._cb(self._entropy_grid, 10, ttnn.int32, STACK, STACK),
                self._cb(self._entropy_grid, 11, ttnn.int32, 2 * DMA_ALIGNMENT, 2 * DMA_ALIGNMENT),
            ]
            self._worker_cbs = [
                self._cb(self._worker_grid, 0, ttnn.int32, TILE, TILE),
                self._cb(self._worker_grid, 3, ttnn.bfloat16, TILE // 2, TILE // 2),
                self._cb(self._worker_grid, 4, ttnn.int32, 64, 64),
                self._cb(self._worker_grid, 6, ttnn.int32, TILE, self._code_pages * TILE),
                self._cb(self._worker_grid, 8, ttnn.int32, SLOT + DMA_ALIGNMENT, 8 * (SLOT + DMA_ALIGNMENT)),
                self._cb(self._worker_grid, 9, ttnn.int32, STACK, STACK),
                self._cb(self._worker_grid, 10, ttnn.int32, STACK, STACK),
                self._cb(self._worker_grid, 11, ttnn.int32, WORKER_SCRATCH + DMA_ALIGNMENT, WORKER_SCRATCH + DMA_ALIGNMENT),
                self._cb(self._worker_grid, 16, ttnn.int32, TILE, TILE),
            ]
            self._all_pass1_cbs = [*self._worker_cbs, *self._entropy_cbs]
            math = ttnn.ComputeConfigDescriptor(math_approx_mode=False, fp32_dest_acc_en=True)
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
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
        if len(raw) != self._visible_bytes:
            raise ValueError(f"expected {self._visible_bytes} I420 bytes, got {len(raw)}")
        src_arr = np.frombuffer(raw, dtype=np.uint8)
        if self._src_contiguous:
            self._src_buf[:self._visible_bytes] = src_arr
        else:
            src = dst = 0
            for w, h, stride in self._layout:
                plane_dst = self._src_buf[dst:dst + h * stride].reshape(h, stride)
                plane_dst[:, :w] = src_arr[src:src + h * w].reshape(h, w)
                src += h * w
                dst += h * stride
        host = self._tt.from_torch(self._src_torch, dtype=self._tt.uint32, layout=self._tt.ROW_MAJOR_LAYOUT)
        self._tt.copy_host_to_device_tensor(host, self._source)

    def _visible_from_ctu(self, raw_u8: np.ndarray) -> bytes:
        out = np.empty(self._visible_bytes, dtype=np.uint8)
        src = dst = 0
        for (vw, vh, _), (_, ch, cstride) in zip(self._layout, self._ctu_layout):
            plane = raw_u8[src:src + ch * cstride].reshape(ch, cstride)
            out[dst:dst + vh * vw].reshape(vh, vw)[:] = plane[:vh, :vw]
            src += ch * cstride
            dst += vh * vw
        return out.tobytes()

    def _base_args(self, stream_buf, recon_buf, *, is_p: bool, poc: int, workers: int, db_pass: int = 0) -> list[int]:
        return [
            stream_buf.buffer_address(), self._records.buffer_address(), recon_buf.buffer_address(),
            self._completion.buffer_address(), self._code.buffer_address(),
            self._ref.buffer_address(), self._dmeta.buffer_address(),
            self._width, self._height, self._init_qp, self._tag, int(is_p), poc,
            0, workers, self._output_pages, self._wait_unit,
            self._rc.buffer_address(), self._fps_num, self._fps_den, self._init_qp, db_pass,
            0, self._slice_count, 0, self._rows, self._slice_cap_pages,
        ]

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

    def _ct_args(self) -> list[int]:
        tt = self._tt
        page_ct = tt.TensorAccessorArgs(self._records).get_compile_time_args()
        code_ct = tt.TensorAccessorArgs(self._code).get_compile_time_args()
        return [self._code_pages, 3, 3 + len(page_ct), *page_ct, *code_ct]

    def _fill_pass1_rt(self, source, *, analyze: bool, is_p: bool, poc: int, e_rt, w_rt=None) -> list:
        workers = len(self._worker_coords)
        base_entropy = self._base_args(self._output, self._unfiltered, is_p=is_p, poc=poc, workers=workers)
        for sid, (ex, ey) in enumerate(self._entropy_coords):
            r0, r1 = self._slice_rows[sid]
            args = list(base_entropy)
            args[22] = sid
            args[23] = self._slice_count
            args[24] = r0
            args[25] = r1
            args[26] = self._slice_cap_pages
            e_rt[ex][ey] = args + [0] * (RUNTIME_SLOTS - len(args))
        if not analyze:
            return [self._output, self._records, self._unfiltered, self._completion,
                    self._code, self._ref, self._dmeta, self._rc]
        base_worker = self._base_args(source, self._unfiltered, is_p=is_p, poc=poc, workers=workers)
        for sid, grp in enumerate(self._slice_workers):
            r0, r1 = self._slice_rows[sid]
            sw = len(grp)
            for rank, (x, y) in enumerate(grp):
                args = list(base_worker)
                args[13] = rank
                args[14] = sw
                args[22] = sid
                args[23] = self._slice_count
                args[24] = r0
                args[25] = r1
                args[26] = self._slice_cap_pages
                w_rt[x][y] = args + [0] * (RUNTIME_SLOTS - len(args))
        return [source, self._records, self._unfiltered, self._completion,
                self._code, self._ref, self._dmeta, self._output, self._rc]

    def _build_pass1(self, source, *, analyze: bool, is_p: bool, poc: int):
        tt = self._tt
        ct = self._ct
        e_rt = tt.RuntimeArgs()
        w_rt = tt.RuntimeArgs() if analyze else None
        buffers = self._fill_pass1_rt(source, analyze=analyze, is_p=is_p, poc=poc, e_rt=e_rt, w_rt=w_rt)
        e_reader = self._kernel(self._entropy_reader_src, self._entropy_grid, ct, e_rt, tt.ReaderConfigDescriptor())
        e_writer = self._kernel(self._entropy_writer_src, self._entropy_grid, ct, e_rt, tt.WriterConfigDescriptor())
        if not analyze:
            desc = tt.ProgramDescriptor(kernels=[e_reader, e_writer], semaphores=[], cbs=self._entropy_cbs)
            return buffers, desc
        reader = self._kernel(
            self._reader_p_src if is_p else self._reader_i_src,
            self._worker_grid, ct, w_rt, tt.ReaderConfigDescriptor(),
        )
        writer = self._kernel(
            self._writer_p_src if is_p else self._writer_i_src,
            self._worker_grid, ct, w_rt, tt.WriterConfigDescriptor(),
        )
        desc = tt.ProgramDescriptor(
            kernels=[reader, writer, self._compute_desc, e_reader, e_writer],
            semaphores=[],
            cbs=self._all_pass1_cbs,
        )
        return buffers, desc

    def _fill_deblock_rt(self, *, is_p: bool, poc: int, db_pass: int, db_rt) -> list:
        n_db = len(self._deblock_coords)
        base_db = self._base_args(self._unfiltered, self._recon, is_p=is_p, poc=poc, workers=n_db, db_pass=db_pass)
        for rank, (x, y) in enumerate(self._deblock_coords):
            args = list(base_db)
            args[13] = rank
            if db_pass == 2:
                px, py = self._db_prev_noc[rank]
                nx, ny = self._db_next_noc[rank]
                args.extend([px, py, nx, ny])
            db_rt[x][y] = args + [0] * (RUNTIME_SLOTS - len(args))
        return [self._unfiltered, self._records, self._recon, self._completion,
                self._code, self._ref, self._dmeta, self._rc]

    def _build_deblock(self, *, is_p: bool, poc: int, db_pass: int):
        tt = self._tt
        db_rt = tt.RuntimeArgs()
        buffers = self._fill_deblock_rt(is_p=is_p, poc=poc, db_pass=db_pass, db_rt=db_rt)
        db_reader = self._kernel(self._deblock_reader_src, self._deblock_grid, self._ct, db_rt, tt.ReaderConfigDescriptor())
        desc = tt.ProgramDescriptor(kernels=[db_reader], semaphores=[], cbs=self._deblock_cbs)
        return buffers, desc

    def _run_op(self, buffers, desc) -> float:
        t0 = perf_counter()
        self._tt.generic_op(buffers, desc)
        self._tt.synchronize_device(self._device)
        return perf_counter() - t0

    @property
    def _can_fuse_deblock(self) -> bool:
        return self._target_bps == 0 or self._prev_used_qp == self._prev_next_qp

    def _validate_frame(self, raw) -> memoryview:
        if self._failed or self._device is None:
            raise RuntimeError("encoder is closed or failed")
        mv = memoryview(raw).cast("B")
        if len(mv) != self._visible_bytes:
            raise ValueError(f"expected {self._visible_bytes} I420 bytes, got {len(mv)}")
        return mv

    def _prepare_frame(self, mv: memoryview):
        poc = self._frame_idx % self._gop
        is_p = (poc != 0)
        self._upload_source(mv)
        p1 = self._build_pass1(self._source, analyze=True, is_p=is_p, poc=poc)
        if self._db_l1_sync:
            db_fused = self._build_deblock(is_p=is_p, poc=poc, db_pass=2)
            return (is_p, poc), p1, db_fused, None
        db_v = self._build_deblock(is_p=is_p, poc=poc, db_pass=0)
        db_h = self._build_deblock(is_p=is_p, poc=poc, db_pass=1)
        return (is_p, poc), p1, db_v, db_h

    def _check_pass1(self, is_p: bool, poc: int, dev_s: float):
        status, size, level, next_qp, used_qp, debt = unpack_from("<5Iq", self._download(self._completion))
        if status == 1 and size > 0:
            new_cap_pages = max(self._slice_cap_pages * 2, pages((size + self._slice_count - 1) // self._slice_count, PAGE))
            self._tt.deallocate(self._output)
            self._output = None
            self._slice_cap_pages = new_cap_pages
            self._output_pages = new_cap_pages * self._slice_count
            self._output = self._allocate(self._output_pages * PAGE)
            buffers, desc = self._build_pass1(self._source, analyze=False, is_p=is_p, poc=poc)
            dev_s += self._run_op(buffers, desc)
            status, size, level, next_qp, used_qp, debt = unpack_from("<5Iq", self._download(self._completion))
        if status == 3:
            raise RuntimeError("HEVC encoder cross-core wait timed out")
        if status == 2:
            raise ValueError("picture exceeds supported HEVC Main levels")
        if status or not 0 < size <= self._output_pages * PAGE or not level:
            raise RuntimeError(f"invalid HEVC encoder completion status={status} bytes={size}")
        return size, level, next_qp, used_qp, debt, dev_s

    def _finalize_frame(self, is_p: bool, poc: int, size: int, level: int,
                        next_qp: int, used_qp: int, debt: int,
                        dev_s: float, deblock_s: float) -> HEVCEncodedFrame:
        annex_b = self._download_prefix(self._output, size, self._output_pages)
        recon = self._visible_from_ctu(self._download_u8(self._recon)) if self._return_recon else None
        self._ref, self._recon = self._recon, self._ref
        self._frame_idx += 1
        self._tag += 1
        self._prev_used_qp = used_qp
        self._prev_next_qp = next_qp
        return HEVCEncodedFrame(annex_b, level, is_p, poc, used_qp, next_qp, debt, recon,
                                dev_s + deblock_s, deblock_s, deblock_s, 0.0)

    def encode(self, raw) -> HEVCEncodedFrame:
        mv = self._validate_frame(raw)
        try:
            (is_p, poc), (p1_bufs, p1_desc), (db_v_bufs, db_v_desc), db_h = self._prepare_frame(mv)
            if self._can_fuse_deblock:
                t0 = perf_counter()
                self._tt.generic_op(p1_bufs, p1_desc)
                self._tt.generic_op(db_v_bufs, db_v_desc)
                if db_h is not None:
                    self._tt.generic_op(db_h[0], db_h[1])
                self._tt.synchronize_device(self._device)
                dev_s = perf_counter() - t0
                size, level, next_qp, used_qp, debt, dev_s = self._check_pass1(is_p, poc, dev_s)
                return self._finalize_frame(is_p, poc, size, level, next_qp, used_qp, debt, dev_s, 0.0)
            dev_s = self._run_op(p1_bufs, p1_desc)
            size, level, next_qp, used_qp, debt, dev_s = self._check_pass1(is_p, poc, dev_s)
            t_db = perf_counter()
            self._tt.generic_op(db_v_bufs, db_v_desc)
            if db_h is not None:
                self._tt.generic_op(db_h[0], db_h[1])
            self._tt.synchronize_device(self._device)
            deblock_s = perf_counter() - t_db
            return self._finalize_frame(is_p, poc, size, level, next_qp, used_qp, debt, dev_s, deblock_s)
        except BaseException:
            self._failed = True
            raise

    def close(self) -> None:
        for name in ("_source", "_records", "_unfiltered", "_recon", "_ref", "_dmeta",
                     "_completion", "_output", "_code", "_rc"):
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
