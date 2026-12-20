# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core AV1 Main 8-bit encoder (2D multi-tile, parallel entropy coding, deblocking, CDEF, adaptive CDFs, and 64-bit rate control)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack_from
from time import perf_counter_ns

import numpy as np
import torch
import ttnn

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "av1enc"
CODEC_STATE_H = Path(__file__).resolve().parents[1] / "kernels" / "codec_state.h"

PAGE_BYTES = 1024
CODE_PAGE_BYTES = 4096
DMA_ALIGN = 64
SB_SLOT_BYTES = 20480
CDF_PAGES = 6
EC_BODY_BYTES = 131072
TILE_STAGE_BYTES = 131072
MAX_TILES = 16
WORKER_SCRATCH_BYTES = 65536
EC_SCRATCH_BYTES = 32768
L1_MARGIN = 16 * 1024

STATUS_OK = 0
STATUS_NEED_CAPACITY = 1
STATUS_TIMEOUT = 0x54494D45

FLAG_ALLOW_HP = 1 << 0
FLAG_SUBPEL = 1 << 1
FLAG_LOOP_FLT = 1 << 2

_CACHED_SOURCES: tuple[str, str, str, str, str, list[int]] | None = None


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _ceil_pages(size: int, page: int = PAGE_BYTES) -> int:
    return (size + page - 1) // page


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


def _cb(cores: ttnn.CoreRangeSet, index: int, dtype, page_bytes: int, total_bytes: int) -> ttnn.CBDescriptor:
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)
    return ttnn.CBDescriptor(total_size=total_bytes, core_ranges=cores, format_descriptors=[fmt])


def _allocate_u32(shape: list[int], device):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def _upload_u32(words: torch.Tensor, device):
    host = ttnn.from_torch(words.view(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_device(host, device, ttnn.DRAM_MEMORY_CONFIG)


def _read_u32(tensor):
    return ttnn.to_torch(ttnn.from_device(tensor)).view(torch.uint32).numpy()


def _read_prefix_bytes(tensor, byte_size: int, total_pages: int) -> bytes:
    need_pages = max(1, _ceil_pages(byte_size))
    if total_pages > 512 and need_pages * 2 < total_pages:
        sliced = ttnn.slice(tensor, [0, 0], [need_pages, PAGE_BYTES // 4], [1, 1])
        try:
            return _read_u32(sliced).tobytes()[:byte_size]
        finally:
            ttnn.deallocate(sliced)
    return _read_u32(tensor).tobytes()[:byte_size]


def _load_sources() -> tuple[str, str, str, str, str, list[int]]:
    global _CACHED_SOURCES
    if _CACHED_SOURCES is not None:
        return _CACHED_SOURCES
    from kernels.av1enc.sfpu_image import program_image

    tables = (KERNELS / "av1enc_tables.h").read_text()
    v3_tables = (KERNELS / "av1enc_v3_tables.h").read_text()
    ec_h = (KERNELS / "av1enc_ec.h").read_text()
    math_h = (KERNELS / "av1enc_math.h").read_text().replace('#include "av1enc_tables.h"', "")
    loop_h = (KERNELS / "av1enc_loop.h").read_text()
    v3_tile = (
        (KERNELS / "av1enc_v3_tile.h")
        .read_text()
        .replace('#include "av1enc_tables.h"', "")
        .replace('#include "av1enc_v3_tables.h"', "")
        .replace('#include "av1enc_ec.h"', "")
        .replace('#include "av1enc_math.h"', "")
        .replace('#include "av1enc_loop.h"', "")
    )
    common = (KERNELS / "common.hpp").read_text().replace("#pragma once", "")

    def expand(path: Path, role_define: str, extra_define: str = "") -> str:
        prefix = f"#define {role_define}\n" + (f"#define {extra_define}\n" if extra_define else "")
        text = prefix + path.read_text()
        text = text.replace("// AV1ENC_INCLUDE_TABLES", tables)
        text = text.replace("// AV1ENC_INCLUDE_V3_TABLES", v3_tables)
        text = text.replace("// AV1ENC_INCLUDE_EC", ec_h)
        text = text.replace("// AV1ENC_INCLUDE_MATH", math_h)
        text = text.replace("// AV1ENC_INCLUDE_LOOP", loop_h)
        text = text.replace("// AV1ENC_INCLUDE_V3_TILE", v3_tile)
        text = text.replace("// AV1ENC_INCLUDE_COMMON", common)
        return text

    compute_src = (KERNELS / "compute.cpp").read_text().replace(
        '#include "codec_state.h"', CODEC_STATE_H.read_text()
    )
    _CACHED_SOURCES = (
        expand(KERNELS / "reader.cpp", "AV1ENC_ROLE_WORKER"),
        expand(KERNELS / "writer.cpp", "AV1ENC_ROLE_WORKER"),
        expand(KERNELS / "reader.cpp", "AV1ENC_ROLE_EC"),
        expand(KERNELS / "writer.cpp", "AV1ENC_ROLE_EC"),
        expand(KERNELS / "writer.cpp", "AV1ENC_ROLE_PHASEB"),
        expand(KERNELS / "writer.cpp", "AV1ENC_ROLE_PHASEB", "AV1ENC_PHASEB_CB10"),
        compute_src,
        program_image(),
    )
    return _CACHED_SOURCES


def ivf_header(width: int, height: int, fps_num: int = 30, fps_den: int = 1, frames: int = 0) -> bytes:
    return pack("<4sHH4sHHIII4x", b"DKIF", 0, 32, b"AV01", width, height, fps_num, fps_den, frames)


def ivf_frame(payload: bytes, pts: int) -> bytes:
    return pack("<IQ", len(payload), pts) + payload


@dataclass
class AV1EncodedFrame:
    payload: bytes
    reconstruction: bytes | None
    is_inter: bool
    qindex: int
    loop_filter_level: int
    elapsed_ns: int
    device_ticks: int


class AV1Encoder:
    """Multi-core AV1 Main 8-bit encoder on public ttnn (up to 1920x1088)."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        device,
        base_q_idx: int = 96,
        gop: int = 32,
        target_bps: int = 0,
        fps: tuple[int, int] = (30, 1),
        reconstruction: bool = True,
        allow_hp: bool = False,
        enable_subpel: bool = True,
        enable_lf: bool = True,
        output_capacity: int | None = None,
        max_workers: int | None = None,
        core_coords: list[tuple[int, int]] | None = None,
    ):
        if not (16 <= width <= 1920 and 16 <= height <= 1088 and width % 16 == 0 and height % 16 == 0):
            raise ValueError(f"Unsupported AV1 dimensions {width}x{height} (must be multiples of 16)")
        if not (1 <= base_q_idx <= 255):
            raise ValueError(f"base_q_idx must be in 1..255, got {base_q_idx}")

        (
            self.w_reader_src,
            self.w_writer_src,
            self.ec_reader_src,
            self.ec_writer_src,
            self.pb_reader_src,
            self.pb_writer_src,
            self.compute_src,
            code_words,
        ) = _load_sources()
        self.device = device
        self.width = width
        self.height = height
        self.base_q_idx = int(base_q_idx)
        self.gop = int(gop)
        self.target_bit_s = int(target_bps)
        self.fps_num = int(fps[0])
        self.fps_den = int(fps[1])
        self.return_recon = bool(reconstruction)
        self.flags = (
            (FLAG_ALLOW_HP if allow_hp else 0)
            | (FLAG_SUBPEL if enable_subpel else 0)
            | (FLAG_LOOP_FLT if enable_lf else 0)
        )
        self.tag = 0
        self.frame_idx = 0
        self.last_device_ticks = 0

        self.cw = width // 2
        self.ch = height // 2
        self.y_stride = _align_up(width, DMA_ALIGN)
        self.uv_stride = _align_up(self.cw, DMA_ALIGN)
        self.picture_bytes = self.y_stride * height + 2 * self.uv_stride * self.ch
        self.visible_bytes = width * height + 2 * self.cw * self.ch

        self.sb_cols = ((width // 16) + 3) // 4
        self.sb_rows = ((height // 16) + 3) // 4
        self.total_sbs = self.sb_cols * self.sb_rows

        t_cols_log2 = 2 if self.sb_cols >= 12 else (1 if self.sb_cols >= 6 else 0)
        tw = (self.sb_cols + (1 << t_cols_log2) - 1) >> t_cols_log2
        t_cols = (self.sb_cols + tw - 1) // tw
        t_rows_log2 = 2 if self.sb_rows >= 12 else (1 if self.sb_rows >= 4 else 0)
        th = (self.sb_rows + (1 << t_rows_log2) - 1) >> t_rows_log2
        t_rows = (self.sb_rows + th - 1) // th
        num_tiles = t_cols * t_rows
        if num_tiles > MAX_TILES:
            raise ValueError(
                f"AV1 encoder tile count {num_tiles} exceeds staging capacity {MAX_TILES}"
            )

        if core_coords is not None:
            all_coords = [(int(x), int(y)) for x, y in core_coords]
            total_cores = len(all_coords)
            if total_cores < 2:
                raise RuntimeError(f"core_coords needs at least 2 cores, got {total_cores}")
            raw_ec = min(num_tiles, max(1, total_cores // 5))
            tiles_per_ec = (num_tiles + raw_ec - 1) // raw_ec
            target_ec = (num_tiles + tiles_per_ec - 1) // tiles_per_ec
            self.ec_coords = all_coords[-target_ec:]
        else:
            grid = device.compute_with_storage_grid_size()
            gx, gy = int(grid.x), int(grid.y)
            total_cores = gx * gy
            if total_cores < 2:
                raise RuntimeError(f"Device grid {gx}x{gy} needs at least 2 cores")
            all_coords = [(x, y) for y in range(gy) for x in range(gx)]
            raw_ec = min(num_tiles, max(1, total_cores // 5))
            tiles_per_ec = (num_tiles + raw_ec - 1) // raw_ec
            target_ec = (num_tiles + tiles_per_ec - 1) // tiles_per_ec
            if target_ec == 1:
                self.ec_coords = [(gx - 1, gy - 1)]
            elif gx >= 2 and gy >= target_ec:
                self.ec_coords = [(gx - 1, y) for y in range(target_ec)]
            else:
                self.ec_coords = all_coords[-target_ec:]
        ec_set = set(self.ec_coords)
        avail_workers = [c for c in all_coords if c not in ec_set]
        if max_workers is not None:
            if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
                raise ValueError("max_workers must be a positive integer")
            worker_cap = min(len(avail_workers), max_workers)
        else:
            worker_cap = len(avail_workers)
        self.worker_coords = avail_workers[:worker_cap]
        self.num_workers = len(self.worker_coords)
        self.num_ec = len(self.ec_coords)
        self.all_coords = [*self.worker_coords, *self.ec_coords]
        self.num_pb = 2 * len(self.all_coords)
        self.worker_cores = _coords_to_range_set(self.worker_coords)
        self.ec_core = _coords_to_range_set(self.ec_coords)
        self.all_cores = _coords_to_range_set(self.all_coords)

        self.wait_unit = (1 << 28) // 256
        self.code_pages = _ceil_pages(len(code_words) * 4, CODE_PAGE_BYTES)

        math_cfg = ttnn.ComputeConfigDescriptor(math_approx_mode=False, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        math_cfg.unpack_to_dest_mode = modes
        self.compute_desc = ttnn.KernelDescriptor(
            kernel_source=self.compute_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.worker_cores,
            compile_time_args=[self.code_pages],
            runtime_args=ttnn.RuntimeArgs(),
            config=math_cfg,
        )

        self.cbs = [
            _cb(self.worker_cores, 0, ttnn.int32, 4096, 4096),
            _cb(self.worker_cores, 1, ttnn.int32, 4096, 4096),
            _cb(self.worker_cores, 2, ttnn.int32, 4096, self.code_pages * 4096),
            _cb(self.worker_cores, 3, ttnn.bfloat16, 2048, 2048),
            _cb(self.worker_cores, 4, ttnn.int32, 64, 64),
            _cb(self.worker_cores, 16, ttnn.int32, 4096, 4096),
            _cb(self.all_cores, 8, ttnn.int32, SB_SLOT_BYTES, 2 * SB_SLOT_BYTES),
            _cb(self.all_cores, 9, ttnn.int32, WORKER_SCRATCH_BYTES, WORKER_SCRATCH_BYTES),
            _cb(self.all_cores, 10, ttnn.int32, EC_SCRATCH_BYTES, EC_SCRATCH_BYTES),
            _cb(self.ec_core, 11, ttnn.int32, EC_BODY_BYTES, EC_BODY_BYTES),
        ]
        self.pb_cbs = [
            _cb(self.all_cores, 9, ttnn.int32, WORKER_SCRATCH_BYTES, WORKER_SCRATCH_BYTES),
            _cb(self.all_cores, 10, ttnn.int32, WORKER_SCRATCH_BYTES, WORKER_SCRATCH_BYTES),
        ]
        worker_cb_bytes = (
            4096 + 4096 + self.code_pages * 4096 + 2048 + 64 + 4096
            + 2 * SB_SLOT_BYTES + WORKER_SCRATCH_BYTES + EC_SCRATCH_BYTES
        )
        ec_cb_bytes = 2 * SB_SLOT_BYTES + WORKER_SCRATCH_BYTES + EC_SCRATCH_BYTES + EC_BODY_BYTES
        l1_limit = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN
        if max(worker_cb_bytes, ec_cb_bytes) > l1_limit:
            raise ValueError(f"CBs {max(worker_cb_bytes, ec_cb_bytes)} exceed device L1 limit {l1_limit}")

        self.output_pages = _ceil_pages(output_capacity or max(self.visible_bytes, 262144))
        self.record_pages = (self.total_sbs + 8 + max(self.num_workers, self.num_pb)) * (SB_SLOT_BYTES // PAGE_BYTES)
        self.recon_pages = _ceil_pages(self.picture_bytes)

        code_buf = torch.zeros(self.code_pages * (CODE_PAGE_BYTES // 4), dtype=torch.uint32)
        code_buf[: len(code_words)] = torch.tensor(code_words, dtype=torch.int64).to(torch.uint32)

        rc_init_bytes = bytearray(PAGE_BYTES)
        rc_init_bytes[:24] = pack("<qqII", 0, 0, self.base_q_idx, 0)
        rc_buf = torch.frombuffer(rc_init_bytes, dtype=torch.uint32).reshape(1, PAGE_BYTES // 4)

        self.source = self.code = self.records = self.ref_buf = self.recon_buf = None
        self.unfilt = self.rc_state = self.output = self.completion = None
        self.tile_stage = self.cdf_state = None
        self._src_contiguous = (self.width == self.y_stride and self.cw == self.uv_stride)
        self._src_buf = np.zeros(self.recon_pages * PAGE_BYTES, dtype=np.uint8)
        self._src_torch = torch.from_numpy(self._src_buf).view(torch.uint32).reshape(self.recon_pages, PAGE_BYTES // 4)
        try:
            self.source = _allocate_u32([self.recon_pages, PAGE_BYTES // 4], device)
            self.code = _upload_u32(code_buf.reshape(-1, CODE_PAGE_BYTES // 4), device)
            self.records = _upload_u32(
                torch.zeros([self.record_pages, PAGE_BYTES // 4], dtype=torch.uint32), device
            )
            self.ref_buf = _upload_u32(
                torch.zeros([self.recon_pages, PAGE_BYTES // 4], dtype=torch.uint32), device
            )
            self.recon_buf = _allocate_u32([self.recon_pages, PAGE_BYTES // 4], device)
            self.unfilt = _allocate_u32([self.recon_pages, PAGE_BYTES // 4], device)
            self.rc_state = _upload_u32(rc_buf, device)
            self.output = _allocate_u32([self.output_pages, PAGE_BYTES // 4], device)
            self.completion = _upload_u32(torch.zeros([1, PAGE_BYTES // 4], dtype=torch.uint32), device)
            self.tile_stage = _upload_u32(
                torch.zeros([MAX_TILES * (TILE_STAGE_BYTES // PAGE_BYTES), PAGE_BYTES // 4], dtype=torch.uint32),
                device,
            )
            self.cdf_state = _upload_u32(
                torch.zeros([CDF_PAGES, PAGE_BYTES // 4], dtype=torch.uint32), device
            )
            proto_tensors = [
                self.source, self.ref_buf, self.records, self.recon_buf, self.output,
                self.completion, self.code, self.unfilt, self.rc_state,
                self.tile_stage, self.cdf_state,
            ]
            access = [ttnn.TensorAccessorArgs(t).get_compile_time_args() for t in proto_tensors]
            flat, offsets = [], []
            header_len = 1 + len(proto_tensors)
            for field in access:
                offsets.append(header_len + len(flat))
                flat.extend(field)
            self._ct = [self.code_pages, *offsets, *flat]
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> AV1Encoder:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _upload_source(self, raw_i420: bytes) -> None:
        src_arr = np.frombuffer(raw_i420, dtype=np.uint8)
        if self._src_contiguous:
            self._src_buf[: self.visible_bytes] = src_arr
        else:
            src = dst = 0
            for w, h, stride in (
                (self.width, self.height, self.y_stride),
                (self.cw, self.ch, self.uv_stride),
                (self.cw, self.ch, self.uv_stride),
            ):
                self._src_buf[dst : dst + h * stride].reshape(h, stride)[:, :w] = (
                    src_arr[src : src + h * w].reshape(h, w)
                )
                dst += h * stride
                src += h * w
        host = ttnn.from_torch(self._src_torch, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.source)

    def _unpack_recon(self, raw_words) -> bytes:
        raw = np.ascontiguousarray(raw_words, dtype="<u4").view(np.uint8).ravel()
        out = np.empty(self.visible_bytes, dtype=np.uint8)
        src = dst = 0
        for w, h, stride in (
            (self.width, self.height, self.y_stride),
            (self.cw, self.ch, self.uv_stride),
            (self.cw, self.ch, self.uv_stride),
        ):
            out[dst : dst + h * w].reshape(h, w)[:] = (
                raw[src : src + h * stride].reshape(h, stride)[:, :w]
            )
            src += h * stride
            dst += h * w
        return out.tobytes()

    def _fill_program_rt(self, raw_i420: bytes, *, force_key: bool, w_rt, ec_rt, pb_r_rt=None, pb_w_rt=None):
        self.tag += 1
        frame_tag = self.frame_idx + 1
        is_inter = 0 if (force_key or self.gop <= 0 or (self.frame_idx % self.gop) == 0) else 1
        self._upload_source(raw_i420)
        tensors = [
            self.source,
            self.ref_buf,
            self.records,
            self.recon_buf,
            self.output,
            self.completion,
            self.code,
            self.unfilt,
            self.rc_state,
            self.tile_stage,
            self.cdf_state,
        ]
        common_rt = [
            *(t.buffer_address() for t in tensors),
            self.width,
            self.height,
            self.base_q_idx,
            self.tag,
            is_inter,
        ]
        tail_rt = [
            self.num_workers,
            self.output_pages,
            self.wait_unit,
            self.flags,
            self.target_bit_s & 0xFFFFFFFF,
            (self.target_bit_s >> 32) & 0xFFFFFFFF,
            self.fps_num,
            self.fps_den,
            frame_tag,
            self.num_ec,
        ]
        pad = [0] * (32 - len(common_rt) - 1 - len(tail_rt))
        for rank, (x, y) in enumerate(self.worker_coords):
            w_rt[x][y] = [*common_rt, rank, *tail_rt, *pad]
        for idx, (ex, ey) in enumerate(self.ec_coords):
            ec_rt[ex][ey] = [*common_rt, self.num_workers + idx, *tail_rt, *pad]
        if pb_r_rt is not None and pb_w_rt is not None:
            pb_tail = [self.num_pb, *tail_rt[1:]]
            for idx, (x, y) in enumerate(self.all_coords):
                pb_r_rt[x][y] = [*common_rt, 2 * idx, *pb_tail, *pad]
                pb_w_rt[x][y] = [*common_rt, 2 * idx + 1, *pb_tail, *pad]
        return is_inter, tensors

    def _prepare_programs(self, raw_i420: bytes, *, force_key: bool = False):
        w_rt, ec_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        pb_r_rt, pb_w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        is_inter, tensors = self._fill_program_rt(
            raw_i420, force_key=force_key, w_rt=w_rt, ec_rt=ec_rt, pb_r_rt=pb_r_rt, pb_w_rt=pb_w_rt
        )
        ct = self._ct
        src_t = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
        w_reader = ttnn.KernelDescriptor(
            kernel_source=self.w_reader_src,
            source_type=src_t,
            core_ranges=self.worker_cores,
            compile_time_args=ct,
            runtime_args=w_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        w_writer = ttnn.KernelDescriptor(
            kernel_source=self.w_writer_src,
            source_type=src_t,
            core_ranges=self.worker_cores,
            compile_time_args=ct,
            runtime_args=w_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        ec_reader = ttnn.KernelDescriptor(
            kernel_source=self.ec_reader_src,
            source_type=src_t,
            core_ranges=self.ec_core,
            compile_time_args=ct,
            runtime_args=ec_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ec_writer = ttnn.KernelDescriptor(
            kernel_source=self.ec_writer_src,
            source_type=src_t,
            core_ranges=self.ec_core,
            compile_time_args=ct,
            runtime_args=ec_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        p1_desc = ttnn.ProgramDescriptor(
            kernels=[w_writer, w_reader, ec_writer, ec_reader, self.compute_desc],
            cbs=self.cbs,
        )
        pb_reader = ttnn.KernelDescriptor(
            kernel_source=self.pb_reader_src,
            source_type=src_t,
            core_ranges=self.all_cores,
            compile_time_args=ct,
            runtime_args=pb_r_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        pb_writer = ttnn.KernelDescriptor(
            kernel_source=self.pb_writer_src,
            source_type=src_t,
            core_ranges=self.all_cores,
            compile_time_args=ct,
            runtime_args=pb_w_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        p2_desc = ttnn.ProgramDescriptor(
            kernels=[pb_writer, pb_reader],
            cbs=self.pb_cbs,
        )
        return is_inter, tensors, p1_desc, p2_desc

    def _finish_program(self, is_inter: int, elapsed_ns: int) -> AV1EncodedFrame:
        comp = _read_u32(self.completion).tobytes()
        status, frame_bytes, _hdr_len, timeout_site, done_tag, chosen_q, chosen_lf = unpack_from("<7I", comp)
        self.last_device_ticks = unpack_from("<I", comp, 44)[0]
        if status == STATUS_TIMEOUT:
            raise RuntimeError(f"AV1 encoder timeout site={timeout_site} tag={self.tag}")
        if status != STATUS_OK or done_tag != self.tag:
            raise RuntimeError(
                f"AV1 encoder failed status={status} bytes={frame_bytes} tag={done_tag}/{self.tag}"
            )
        payload = _read_prefix_bytes(self.output, frame_bytes, self.output_pages)
        recon = self._unpack_recon(_read_u32(self.recon_buf)) if self.return_recon else None
        self.ref_buf, self.recon_buf = self.recon_buf, self.ref_buf
        self.frame_idx += 1
        return AV1EncodedFrame(
            payload=payload,
            reconstruction=recon,
            is_inter=bool(is_inter),
            qindex=chosen_q,
            loop_filter_level=chosen_lf,
            elapsed_ns=elapsed_ns,
            device_ticks=self.last_device_ticks,
        )

    def encode(self, raw_i420: bytes, *, force_key: bool = False, timed: bool = False) -> AV1EncodedFrame:
        is_inter, tensors, p1_desc, p2_desc = self._prepare_programs(raw_i420, force_key=force_key)
        if timed:
            ttnn.synchronize_device(self.device)
            t0 = perf_counter_ns()
            ttnn.generic_op(tensors, p1_desc)
            ttnn.generic_op(tensors, p2_desc)
            ttnn.synchronize_device(self.device)
            elapsed_ns = perf_counter_ns() - t0
        else:
            ttnn.generic_op(tensors, p1_desc)
            ttnn.generic_op(tensors, p2_desc)
            elapsed_ns = 0
        return self._finish_program(is_inter, elapsed_ns)

    def close(self) -> None:
        for name in (
            "source", "tile_stage", "cdf_state", "code", "records", "ref_buf", "recon_buf",
            "unfilt", "rc_state", "output", "completion",
        ):
            tensor = getattr(self, name, None)
            setattr(self, name, None)
            if tensor is not None:
                try:
                    ttnn.deallocate(tensor)
                except Exception:
                    pass
