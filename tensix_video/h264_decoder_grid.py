# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core diagonal-wavefront H.264 decoder (Baseline/Main/High up to 1920x1088)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from time import perf_counter_ns

import numpy as np

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "h264_grid"
INTER = KERNELS / "inter"
PAGE = 1024
TILE = 4096
STACK = 12288
L1_MARGIN = 16 * 1024
MAX_MBS = 8160
MAX_W = 128
MAX_ROWS = 68
MAX_WORKERS_CAP = 256
MAX_ROW_SLOTS = MAX_ROWS
MAX_SLICES = 256
JOB_PAGES = 2
SLICE_PAGES = 2
SLOTS = 17
CACHE_PAGES = 32
IN_WIN_PAGES = 32
RBSP_WIN_PAGES = 64

_HEADER = Struct("<24I")
_DISPLAY = Struct("<IIIi")
_CACHED_SOURCES: tuple[str, str, dict[str, int]] | None = None


def _pages(size: int, page: int = PAGE) -> int:
    return (size + page - 1) // page


def _align64(size: int) -> int:
    return (size + 63) & ~63


def _infer_width_mbs(max_mbs: int, width_mbs: int | None = None) -> int:
    if width_mbs is not None:
        return width_mbs
    known = {99: 11, 396: 22, 1350: 45, 3600: 80, 8160: 120}
    if max_mbs in known:
        return known[max_mbs]
    for w in range(min(max_mbs, MAX_W), 0, -1):
        if max_mbs % w == 0:
            return w
    return min(max_mbs, MAX_W)


def _strip_includes(text: str) -> str:
    return (
        text.replace('#include "../parser/h264.h"', "")
        .replace("#include <stddef.h>", "")
        .replace("#pragma once", "")
    )


def _build_kernel_sources() -> tuple[str, str, dict[str, int]]:
    global _CACHED_SOURCES
    if _CACHED_SOURCES is not None:
        return _CACHED_SOURCES
    from kernels.h264_grid.build import build_parser, embed_parser

    assembly, layout = build_parser(KERNELS / "parser.c", INTER / "layout.cpp")
    parser_body = embed_parser(assembly)
    parser_headers = [_strip_includes((INTER / f"{name}.h").read_text()) for name in ("device", "sync", "dpb")]
    writer = (INTER / "writer.cpp").read_text().replace(
        "// H264_PARSER_SOURCE", "\n".join([parser_body, *parser_headers])
    )
    h264_api = (KERNELS / "parser" / "h264.h").read_text()
    worker_prelude = (
        f'extern "C" {{\n{h264_api}\n}}\n'
        + _strip_includes((INTER / "device.h").read_text()) + "\n"
        + _strip_includes((INTER / "sync.h").read_text()) + "\n"
        + "using Work = WorkerWork;\n"
        + "static inline const H264Mb* pic_mb(const WorkerWork& w, unsigned addr) {\n"
        + "    return &w.mb_rows[(addr / w.picture.width) & 1][addr % w.picture.width];\n"
        + "}\n"
        + "static inline const FilterMb& pic_filter(const WorkerWork& w, unsigned addr) {\n"
        + "    return w.filter_rows[(addr / w.picture.width) & 1][addr % w.picture.width];\n"
        + "}\n"
    )
    worker_headers = [_strip_includes((INTER / f"{name}.h").read_text())
                      for name in ("tiles", "residual", "prediction", "inter", "deblock")]
    reader = (INTER / "reader.cpp").read_text().replace(
        "// H264_WORKER_SOURCE", "\n".join([worker_prelude, *worker_headers])
    )
    _CACHED_SOURCES = (writer, reader, layout)
    return _CACHED_SOURCES


@dataclass(frozen=True)
class DecodedFrame:
    identity: int
    width: int
    height: int
    poc: int
    i420: bytes


class H264Decoder:
    """Multi-core diagonal-wavefront H.264 decoder (up to 1920x1088) on Tensix."""

    def __init__(self, device=None, *, max_mbs: int = 396, max_input: int = 131072,
                 width_mbs: int | None = None):
        width = _infer_width_mbs(max_mbs, width_mbs)
        if not 0 < max_mbs <= MAX_MBS or not 0 < width <= MAX_W or max_mbs % width or not max_input:
            raise ValueError("unsupported decoder arena dimensions")
        height = max_mbs // width
        if height > MAX_ROWS:
            raise ValueError("unsupported picture height in macroblocks")

        import ttnn
        from kernels.h264_grid.inter.program import program_image

        self._tt = ttnn
        self._owned = device is None
        self._device = ttnn.open_device(device_id=0) if self._owned else device

        self._state = self._sync = self._comm = self._pixels = self._motion = None
        self._rbsp = self._jobs = self._slices = self._meta = self._code = None
        self._outputs: list = []
        try:
            writer_src, reader_src, layout = _build_kernel_sources()
            self._writer_src = writer_src
            self._reader_src = reader_src
            self._compute_src = (INTER / "compute.cpp").read_text()

            p_work = layout["parser_work"]
            w_work = layout["worker_work"]
            stream = layout["stream"]
            mb = layout["macroblock"]
            filter_mb = layout["filter_mb"]
            recon_b = layout["recon_border"]
            deblock_b = layout["deblock_border"]
            sync_pages = _pages(layout["sync_page"])

            grid = self._device.compute_with_storage_grid_size()
            self._grid_x = int(grid.x)
            self._grid_y = int(grid.y)
            self._grid_cores = self._grid_x * self._grid_y
            min_cores = 3 if height > 1 else 2
            if self._grid_cores < min_cores:
                raise RuntimeError(
                    f"H.264 decoder requires at least {min_cores} cores, got {self._grid_x}x{self._grid_y}"
                )
            self._num_workers = self._grid_cores - 1
            if self._num_workers > MAX_WORKERS_CAP:
                raise ValueError(
                    f"H.264 worker count {self._num_workers} exceeds kernel limit {MAX_WORKERS_CAP}"
                )
            self._parser_rank = self._grid_cores - 1
            self._row_slots = max(1, (height + self._num_workers - 1) // self._num_workers)
            if self._row_slots > MAX_ROW_SLOTS:
                raise ValueError(
                    f"H.264 row slots {self._row_slots} exceed kernel limit {MAX_ROW_SLOTS}"
                )

            self._capacity = max_mbs
            self._width_mbs = width
            self._height_mbs = height
            self._first = True
            self._finished = False
            self._failed = False
            self._epoch = 0
            self.device_call_ns: int | None = None

            self._input_pages = _pages(max_input)
            self._y_row_pages = _pages(256 * width)
            self._c_row_pages = _pages(64 * width)
            self._row_motion_pages = _pages(width * mb)
            self._pixel_pages = height * (self._y_row_pages + 2 * self._c_row_pages)
            self._motion_pages = height * self._row_motion_pages
            self._output_pages = _pages(max_mbs * 384)

            self._top_recon_slot_bytes = _align64(width * recon_b)
            self._top_deblock_slot_bytes = _align64(width * deblock_b)
            self._bot3_bytes = _align64(96 * width)
            self._top_recon_off = 0
            self._top_deblock_off = self._top_recon_off + self._row_slots * self._top_recon_slot_bytes
            self._bot3_off = self._top_deblock_off + self._row_slots * self._top_deblock_slot_bytes
            self._comm_pages = _pages(self._bot3_off + self._bot3_bytes)

            self._parser_arena_pages = (
                IN_WIN_PAGES + RBSP_WIN_PAGES + 1 + STACK // PAGE + _pages(p_work) + 1
                + 3 * self._row_motion_pages + self._y_row_pages
            )
            filt_pages = _pages(width * filter_mb)
            y_plane_pages = _pages(4 * 16 * width) + self._y_row_pages
            c_plane_pages = _pages(4 * 8 * width) + self._c_row_pages
            bot3_pages = _pages(self._bot3_bytes)
            self._worker_arena_pages = (
                STACK // PAGE + _pages(w_work) + 1 + 2 * self._row_motion_pages
                + 2 * filt_pages + y_plane_pages + 2 * c_plane_pages + bot3_pages + CACHE_PAGES
            )

            code, deblock_op = program_image()
            self._code_pages = _pages(len(code) * 4, TILE)
            state_pages = _pages(stream)
            l1_limit = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN
            parser_l1 = (state_pages + sync_pages + self._parser_arena_pages) * PAGE
            # Shared sync storage follows the parser state allocation.
            worker_l1 = (
                (state_pages + sync_pages + self._comm_pages + self._worker_arena_pages) * PAGE
                + (5 + self._code_pages) * TILE
                + 2048
                + 64
            )
            if max(parser_l1, worker_l1) > l1_limit:
                raise ValueError(
                    f"H.264 L1 requirement (parser={parser_l1}, worker={worker_l1}) exceeds device limit {l1_limit}"
                )

            self._parser_cores = ttnn.CoreRangeSet([
                ttnn.CoreRange(
                    ttnn.CoreCoord(self._grid_x - 1, self._grid_y - 1),
                    ttnn.CoreCoord(self._grid_x - 1, self._grid_y - 1),
                )
            ])
            worker_ranges = []
            if self._grid_y > 1:
                worker_ranges.append(
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self._grid_x - 1, self._grid_y - 2))
                )
            if self._grid_x > 1:
                worker_ranges.append(
                    ttnn.CoreRange(
                        ttnn.CoreCoord(0, self._grid_y - 1),
                        ttnn.CoreCoord(self._grid_x - 2, self._grid_y - 1),
                    )
                )
            self._worker_cores = ttnn.CoreRangeSet(worker_ranges)
            self._all_cores = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self._grid_x - 1, self._grid_y - 1))
            ])

            state_mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(self._parser_cores, [state_pages, PAGE // 4], ttnn.ShardOrientation.ROW_MAJOR),
            )
            sync_mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(self._all_cores, [sync_pages, PAGE // 4], ttnn.ShardOrientation.ROW_MAJOR),
            )
            comm_mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(self._worker_cores, [self._comm_pages, PAGE // 4], ttnn.ShardOrientation.ROW_MAJOR),
            )

            self._state = self._alloc([state_pages, PAGE // 4], state_mem)
            self._sync = self._upload_u32(
                np.zeros((self._grid_cores * sync_pages, PAGE // 4), dtype="<u4"), sync_mem
            )
            self._comm = self._alloc([self._num_workers * self._comm_pages, PAGE // 4], comm_mem)
            self._pixels = self._alloc([SLOTS * self._pixel_pages, PAGE // 4])
            self._motion = self._alloc([SLOTS * self._motion_pages, PAGE // 4])
            self._rbsp = self._alloc([self._input_pages, PAGE // 4])
            self._jobs = self._alloc([max_mbs * JOB_PAGES, PAGE // 4])
            self._slices = self._alloc([MAX_SLICES * SLICE_PAGES + 1, PAGE // 4])
            self._meta = self._alloc([self._grid_cores, PAGE // 4])
            self._outputs = [self._alloc([self._output_pages, PAGE // 4]) for _ in range(SLOTS)]

            words = np.zeros(self._code_pages * (TILE // 4), dtype="<u4")
            words[:len(code)] = np.asarray(code, dtype="<u4")
            self._code = self._upload_u32(words.reshape(-1, TILE // 4))

            math = ttnn.ComputeConfigDescriptor(math_approx_mode=False, fp32_dest_acc_en=True)
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for idx in (0, 1, 2, 7):
                modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            math.unpack_to_dest_mode = modes
            self._compute = ttnn.KernelDescriptor(
                kernel_source=self._compute_src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self._worker_cores,
                compile_time_args=[self._code_pages, deblock_op],
                runtime_args=ttnn.RuntimeArgs(),
                config=math,
            )
            self._buffers = [self._cb(self._worker_cores, i, ttnn.int32, TILE, TILE) for i in (0, 1, 2, 7, 16)]
            self._buffers += [
                self._cb(self._worker_cores, 3, ttnn.bfloat16, 2048, 2048),
                self._cb(self._worker_cores, 4, ttnn.int32, 64, 64),
                self._cb(self._worker_cores, 6, ttnn.int32, TILE, self._code_pages * TILE),
                self._cb(self._worker_cores, 5, ttnn.int32, PAGE, self._worker_arena_pages * PAGE),
                self._cb(self._parser_cores, 5, ttnn.int32, PAGE, self._parser_arena_pages * PAGE),
            ]
        except BaseException:
            self.close()
            raise

    def _alloc(self, shape: list[int], mem=None):
        tt = self._tt
        return tt.allocate_tensor_on_device(
            tt.Shape(shape), tt.uint32, tt.ROW_MAJOR_LAYOUT,
            self._device, tt.DRAM_MEMORY_CONFIG if mem is None else mem,
        )

    def _upload_u32(self, arr: np.ndarray, mem=None):
        tt = self._tt
        return tt.Tensor(
            tensor=np.ascontiguousarray(arr, dtype="<u4"),
            data_type=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT,
            mem_config=tt.DRAM_MEMORY_CONFIG if mem is None else mem, device=self._device,
        )

    def _download(self, tensor) -> bytes:
        return tensor.cpu().to_numpy().astype("<u4", copy=False).tobytes()

    def _cb(self, cores, index: int, dtype, page_bytes: int, total_bytes: int):
        tt = self._tt
        fmt = tt.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)
        return tt.CBDescriptor(total_size=total_bytes, core_ranges=cores, format_descriptors=[fmt])

    def submit(self, unit: bytes, *, measure: bool = False) -> list[DecodedFrame]:
        if self._finished or self._failed or self._device is None:
            raise RuntimeError("decoder is closed, drained, or failed")
        tt = self._tt
        blocks = max(1, _pages(len(unit)))
        if blocks > self._input_pages:
            raise ValueError("access unit exceeds configured input arena")
        self._epoch = (self._epoch % 65535) + 1
        payload = bytearray(blocks * PAGE)
        payload[:len(unit)] = unit
        compressed = None
        try:
            compressed = self._upload_u32(np.frombuffer(payload, dtype="<u4").reshape(blocks, PAGE // 4))
            tensors = [
                compressed, self._code, self._pixels, self._motion, self._meta,
                self._state, self._rbsp, self._jobs, self._slices, self._sync, self._comm,
                *self._outputs,
            ]
            p_ct = list(tt.TensorAccessorArgs(compressed).get_compile_time_args())
            p_rt = [
                compressed.buffer_address(), self._pixels.buffer_address(), self._motion.buffer_address(),
                self._meta.buffer_address(), self._state.buffer_address(), self._rbsp.buffer_address(),
                self._jobs.buffer_address(), self._slices.buffer_address(), self._sync.buffer_address(),
                len(unit), int(self._first), self._capacity, self._input_pages,
                self._pixel_pages, self._motion_pages, self._parser_arena_pages,
                self._width_mbs, self._epoch,
                self._grid_x, self._num_workers, self._parser_rank, self._row_slots,
                *(t.buffer_address() for t in self._outputs),
            ]
            p_slots = (len(p_rt) + 3) // 4 * 4
            p_args = tt.RuntimeArgs()
            p_args[self._grid_x - 1][self._grid_y - 1] = [*p_rt, *([0] * (p_slots - len(p_rt)))]
            writer = tt.KernelDescriptor(
                kernel_source=self._writer_src,
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self._parser_cores,
                compile_time_args=p_ct,
                runtime_args=p_args,
                config=tt.WriterConfigDescriptor(),
            )

            prog_args = list(tt.TensorAccessorArgs(self._code).get_compile_time_args())
            page_args = list(tt.TensorAccessorArgs(self._pixels).get_compile_time_args())
            w_ct = [self._code_pages, 2 + len(prog_args), *prog_args, *page_args]
            w_args = tt.RuntimeArgs()
            for rank in range(self._num_workers):
                x, y = rank % self._grid_x, rank // self._grid_x
                w_args[x][y] = [
                    self._code.buffer_address(), self._pixels.buffer_address(), self._motion.buffer_address(),
                    self._meta.buffer_address(), self._jobs.buffer_address(), self._slices.buffer_address(),
                    self._sync.buffer_address(), self._comm.buffer_address(),
                    rank, self._width_mbs, self._pixel_pages, self._motion_pages,
                    self._worker_arena_pages, self._epoch,
                    self._top_recon_off, self._top_deblock_off, self._bot3_off,
                    self._top_recon_slot_bytes, self._top_deblock_slot_bytes, self._bot3_bytes,
                    self._grid_x, self._num_workers, self._parser_rank, 0,
                ]
            reader = tt.KernelDescriptor(
                kernel_source=self._reader_src,
                source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self._worker_cores,
                compile_time_args=w_ct,
                runtime_args=w_args,
                config=tt.ReaderConfigDescriptor(),
            )

            desc = tt.ProgramDescriptor(kernels=[writer, reader, self._compute], semaphores=[], cbs=self._buffers)
            if measure:
                tt.synchronize_device(self._device)
                t0 = perf_counter_ns()
                tt.generic_op(tensors, desc)
                tt.synchronize_device(self._device)
                self.device_call_ns = perf_counter_ns() - t0
            else:
                tt.generic_op(tensors, desc)
                tt.synchronize_device(self._device)
            self._first = False
            meta = self._download(self._meta)[:PAGE]
            header = _HEADER.unpack_from(meta, 0)
            status, count = header[0], header[23]
            if status:
                raise ValueError(f"H.264 device decoder returned status {status}")
            if count > SLOTS:
                raise RuntimeError(f"invalid decoded frame count {count}")
            frames: list[DecodedFrame] = []
            for slot in range(count):
                identity, width, height, poc = _DISPLAY.unpack_from(meta, _HEADER.size + slot * _DISPLAY.size)
                size = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)
                raw = self._download(self._outputs[slot])[:size]
                frames.append(DecodedFrame(identity, width, height, poc, raw))
            if not unit:
                self._finished = True
            return frames
        except BaseException:
            self._failed = True
            raise
        finally:
            if compressed is not None:
                try:
                    tt.deallocate(compressed)
                except Exception:
                    pass

    def drain(self) -> list[DecodedFrame]:
        if self._finished:
            return []
        return self.submit(b"")

    def decode(self, units):
        for unit in units:
            yield from self.submit(unit)
        yield from self.drain()

    def close(self) -> None:
        for name in ("_state", "_sync", "_comm", "_pixels", "_motion",
                     "_rbsp", "_jobs", "_slices", "_meta", "_code"):
            tensor = getattr(self, name, None)
            setattr(self, name, None)
            if tensor is not None:
                try:
                    self._tt.deallocate(tensor)
                except Exception:
                    pass
        for t in self._outputs:
            if t is not None:
                try:
                    self._tt.deallocate(t)
                except Exception:
                    pass
        self._outputs = []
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
