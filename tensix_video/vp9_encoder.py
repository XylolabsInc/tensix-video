# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core VP9 Profile 0 encoder (multi-tile, overlapped wavefront loop filter, adaptive probabilities, and 64-bit rate control)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack_from
from time import perf_counter_ns

import numpy as np
import torch
import ttnn

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "vp9enc"
CODEC_STATE_H = Path(__file__).resolve().parents[1] / "kernels" / "codec_state.h"

PAGE_BYTES = 1024
CODE_PAGE_BYTES = 4096
DMA_ALIGN = 64
SB_SLOT_BYTES = 20480
MI_SLOT_BYTES = 512
TILE_BUF_BYTES = 131072
COUNTS_STAGE_BYTES = 16384
TILE_STAGE_SLOT_BYTES = TILE_BUF_BYTES + COUNTS_STAGE_BYTES
PROBS_PAGES = 3
MAX_TILE_COLS = 4
L1_MARGIN = 16 * 1024

STATUS_OK = 0
STATUS_NEED_CAPACITY = 1
STATUS_TIMEOUT = 0x54494D45

FLAG_ALLOW_HP = 1 << 0
FLAG_SUBPEL = 1 << 1
FLAG_LOOP_FLT = 1 << 2

_CACHED_SOURCES: tuple[str, str, str, str, str, str, str, list[int]] | None = None


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _ceil_pages(size: int, page: int = PAGE_BYTES) -> int:
    return (size + page - 1) // page


def _vp9_tile_cols(sb_cols: int) -> int:
    min_cols = 0
    while (64 << min_cols) < sb_cols:
        min_cols += 1
    max_cols = 0
    while (sb_cols >> (max_cols + 1)) >= 4:
        max_cols += 1
    log2_tc = max(min_cols, min(2, max_cols))
    return 1 << log2_tc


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


def _load_sources() -> tuple[str, str, str, str, str, str, str, list[int]]:
    global _CACHED_SOURCES
    if _CACHED_SOURCES is not None:
        return _CACHED_SOURCES
    from kernels.vp9enc.sfpu_image import program_image

    tables = (KERNELS / "vp9enc_tables.h").read_text()
    bool_h = (KERNELS / "vp9enc_bool.h").read_text().replace('#include "vp9enc_tables.h"', "")
    math_h = (KERNELS / "vp9enc_math.h").read_text().replace('#include "vp9enc_tables.h"', "")
    v2_tables = (KERNELS / "vp9enc_v2_tables.h").read_text()
    v5_tables = (KERNELS / "vp9enc_v5_tables.h").read_text()
    v3_tables = (KERNELS / "vp9enc_v3_tables.h").read_text()
    v3_math = (KERNELS / "vp9enc_v3_math.h").read_text().replace('#include "vp9enc_math.h"', "")
    v3_tile = (
        (KERNELS / "vp9enc_v3_tile.h")
        .read_text()
        .replace('#include "vp9enc_tables.h"', "")
        .replace('#include "vp9enc_bool.h"', "")
        .replace('#include "vp9enc_math.h"', "")
        .replace('#include "vp9enc_v2_tables.h"', "")
        .replace('#include "vp9enc_v5_tables.h"', "")
        .replace('#include "vp9enc_v3_tables.h"', "")
        .replace('#include "vp9enc_v3_math.h"', "")
    )
    common = (KERNELS / "common.hpp").read_text().replace("#pragma once", "")

    def expand(path: Path, role_define: str, extra_define: str = "") -> str:
        prefix = f"#define {role_define}\n" + (f"#define {extra_define}\n" if extra_define else "")
        text = prefix + path.read_text()
        text = text.replace("// VP9ENC_INCLUDE_TABLES", tables)
        text = text.replace("// VP9ENC_INCLUDE_BOOL", bool_h)
        text = text.replace("// VP9ENC_INCLUDE_MATH", math_h)
        text = text.replace("// VP9ENC_INCLUDE_V2_TABLES", v2_tables)
        text = text.replace("// VP9ENC_INCLUDE_V5_TABLES", v5_tables)
        text = text.replace("// VP9ENC_INCLUDE_V3_TABLES", v3_tables)
        text = text.replace("// VP9ENC_INCLUDE_V3_MATH", v3_math)
        text = text.replace("// VP9ENC_INCLUDE_V3_TILE", v3_tile)
        text = text.replace("// VP9ENC_INCLUDE_COMMON", common)
        return text

    compute_src = (KERNELS / "compute.cpp").read_text().replace(
        '#include "codec_state.h"', CODEC_STATE_H.read_text()
    )
    _CACHED_SOURCES = (
        expand(KERNELS / "reader.cpp", "VP9ENC_ROLE_WORKER"),
        expand(KERNELS / "reader.cpp", "VP9ENC_ROLE_WORKER", "VP9ENC_NO_WPP_LF"),
        expand(KERNELS / "reader.cpp", "VP9ENC_ROLE_LF"),
        expand(KERNELS / "writer.cpp", "VP9ENC_ROLE_WORKER"),
        expand(KERNELS / "reader.cpp", "VP9ENC_ROLE_BOOL"),
        expand(KERNELS / "writer.cpp", "VP9ENC_ROLE_BOOL"),
        compute_src,
        program_image(),
    )
    return _CACHED_SOURCES


def ivf_header(width: int, height: int, fps_num: int = 30, fps_den: int = 1, frames: int = 0) -> bytes:
    return pack("<4sHH4sHHIII4x", b"DKIF", 0, 32, b"VP90", width, height, fps_num, fps_den, frames)


def ivf_frame(payload: bytes, pts: int) -> bytes:
    return pack("<IQ", len(payload), pts) + payload


@dataclass
class VP9EncodedFrame:
    payload: bytes
    reconstruction: bytes | None
    is_key: bool
    qindex: int
    loop_filter_level: int
    elapsed_ns: int
    device_ticks: int


class VP9Encoder:
    """Multi-core VP9 Profile 0 encoder on public ttnn (up to 1920x1088)."""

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
        if not (2 <= width <= 1920 and 2 <= height <= 1088 and width % 2 == 0 and height % 2 == 0):
            raise ValueError(f"Unsupported dimensions {width}x{height}")
        if not (1 <= base_q_idx <= 255):
            raise ValueError(f"base_q_idx must be in 1..255, got {base_q_idx}")
        if gop < 1:
            raise ValueError(f"gop must be >= 1, got {gop}")

        (
            self.w_reader_src,
            self.w_enc_reader_src,
            self.w_lf_reader_src,
            self.w_writer_src,
            self.b_reader_src,
            self.b_writer_src,
            self.compute_src,
            code_words,
        ) = _load_sources()
        self.device = device
        self.width = width
        self.height = height
        self.base_q_idx = int(base_q_idx)
        self.gop_size = int(gop)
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
        self.last_slot = 0
        self.prev_mi_valid = False
        self.mi_toggle = 0
        self.last_device_ticks = 0

        self.cw = (width + 1) // 2
        self.ch = (height + 1) // 2
        self.y_stride = _align_up(width, DMA_ALIGN)
        self.uv_stride = _align_up(self.cw, DMA_ALIGN)
        self.picture_bytes = self.y_stride * height + 2 * self.uv_stride * self.ch
        self.visible_bytes = width * height + 2 * self.cw * self.ch

        mi_cols = (width + 7) // 8
        mi_rows = (height + 7) // 8
        self.sb_cols = (mi_cols + 7) // 8
        self.sb_rows = (mi_rows + 7) // 8
        self.total_sbs = self.sb_cols * self.sb_rows

        ntc = _vp9_tile_cols(self.sb_cols)
        if ntc > MAX_TILE_COLS:
            raise ValueError(
                f"VP9 encoder tile column count {ntc} exceeds staging capacity {MAX_TILE_COLS}"
            )

        min_cores = 2 * ntc
        if core_coords is not None:
            all_coords = [(int(x), int(y)) for x, y in core_coords]
            total_cores = len(all_coords)
            if total_cores < min_cores:
                raise RuntimeError(
                    f"core_coords needs at least {min_cores} cores for {ntc} tile column(s)"
                )
            self.bool_coords = all_coords[-ntc:]
        else:
            grid = device.compute_with_storage_grid_size()
            gx, gy = int(grid.x), int(grid.y)
            total_cores = gx * gy
            if total_cores < min_cores:
                raise RuntimeError(
                    f"Device grid {gx}x{gy} needs at least {min_cores} cores for {ntc} tile column(s)"
                )
            all_coords = [(x, y) for y in range(gy) for x in range(gx)]
            if ntc == 1:
                self.bool_coords = [(gx - 1, gy - 1)]
            elif gx >= 2 and gy >= ntc:
                self.bool_coords = [(gx - 1, y) for y in range(ntc)]
            else:
                self.bool_coords = all_coords[-ntc:]
        bool_set = set(self.bool_coords)
        avail_workers = [c for c in all_coords if c not in bool_set]
        if max_workers is not None:
            if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
                raise ValueError("max_workers must be a positive integer")
            self.num_lf_workers = 0
            enc_cap = min(len(avail_workers), max_workers)
        elif enable_lf and len(avail_workers) >= max(32, 4 * ntc) + self.sb_rows:
            self.num_lf_workers = self.sb_rows
            enc_cap = len(avail_workers) - self.num_lf_workers
            if self.total_sbs < enc_cap:
                enc_cap = max(ntc, self.total_sbs)
        elif self.total_sbs >= 400 and len(avail_workers) > 64:
            self.num_lf_workers = 0
            enc_cap = 64
        else:
            self.num_lf_workers = 0
            enc_cap = len(avail_workers)
        self.enc_worker_coords = avail_workers[:enc_cap]
        self.lf_worker_coords = avail_workers[enc_cap : enc_cap + self.num_lf_workers]
        self.worker_coords = [*self.enc_worker_coords, *self.lf_worker_coords]
        self.num_enc_workers = len(self.enc_worker_coords)
        self.num_workers = len(self.worker_coords)
        self.num_bool = len(self.bool_coords)
        self.enc_worker_cores = _coords_to_range_set(self.enc_worker_coords)
        self.lf_worker_cores = _coords_to_range_set(self.lf_worker_coords) if self.lf_worker_coords else None
        self.worker_cores = _coords_to_range_set(self.worker_coords)
        self.bool_cores = _coords_to_range_set(self.bool_coords)
        self.all_cores = _coords_to_range_set([*self.worker_coords, *self.bool_coords])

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
            core_ranges=self.enc_worker_cores,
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
            _cb(self.all_cores, 9, ttnn.int32, 65536, 65536),
            _cb(self.all_cores, 10, ttnn.int32, 49152, 49152),
            _cb(self.bool_cores, 11, ttnn.int32, TILE_BUF_BYTES, TILE_BUF_BYTES),
        ]
        worker_cb_bytes = (
            4096 + 4096 + self.code_pages * 4096 + 2048 + 64 + 4096
            + 2 * SB_SLOT_BYTES + 65536 + 49152
        )
        bool_cb_bytes = 2 * SB_SLOT_BYTES + 65536 + 49152 + TILE_BUF_BYTES
        l1_limit = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN
        if max(worker_cb_bytes, bool_cb_bytes) > l1_limit:
            raise ValueError(
                f"CBs {max(worker_cb_bytes, bool_cb_bytes)} exceed device L1 limit {l1_limit}"
            )

        self.output_pages = _ceil_pages(output_capacity or max(self.visible_bytes, 262144))
        self.record_pages = (self.total_sbs + 8 + self.num_workers) * (SB_SLOT_BYTES // PAGE_BYTES)
        self.tile_stage_pages = MAX_TILE_COLS * (TILE_STAGE_SLOT_BYTES // PAGE_BYTES)
        self.recon_pages = _ceil_pages(self.picture_bytes)
        self.mi_pages = _ceil_pages(self.total_sbs * MI_SLOT_BYTES)

        code_buf = torch.zeros(self.code_pages * (CODE_PAGE_BYTES // 4), dtype=torch.uint32)
        code_buf[: len(code_words)] = torch.tensor(code_words, dtype=torch.int64).to(torch.uint32)

        rc_init_bytes = bytearray(PAGE_BYTES)
        init_q = max(4, min(255, 96 if self.target_bit_s > 0 else self.base_q_idx))
        rc_init_bytes[:24] = pack("<qqII", 0, 0, init_q, 0)
        rc_buf = torch.frombuffer(rc_init_bytes, dtype=torch.uint32).reshape(1, PAGE_BYTES // 4)

        self.source = self.code = self.records = self.output = self.completion = self.tile_stage = None
        self.unfilt = self.rc_state = self.probs_state = None
        self.pic_slots = [None, None, None]
        self.mi_slots = [None, None]
        self._src_contiguous = (self.width == self.y_stride and self.cw == self.uv_stride)
        self._src_buf = np.zeros(self.recon_pages * PAGE_BYTES, dtype=np.uint8)
        self._src_torch = torch.from_numpy(self._src_buf).view(torch.uint32).reshape(self.recon_pages, PAGE_BYTES // 4)
        try:
            self.source = _allocate_u32([self.recon_pages, PAGE_BYTES // 4], device)
            self.code = _upload_u32(code_buf.reshape(-1, CODE_PAGE_BYTES // 4), device)
            self.records = _upload_u32(
                torch.zeros([self.record_pages, PAGE_BYTES // 4], dtype=torch.uint32), device
            )
            self.pic_slots = [_allocate_u32([self.recon_pages, PAGE_BYTES // 4], device) for _ in range(3)]
            self.mi_slots = [
                _upload_u32(torch.zeros([self.mi_pages, PAGE_BYTES // 4], dtype=torch.uint32), device)
                for _ in range(2)
            ]
            self.unfilt = _allocate_u32([self.recon_pages, PAGE_BYTES // 4], device)
            self.rc_state = _upload_u32(rc_buf, device)
            self.output = _allocate_u32([self.output_pages, PAGE_BYTES // 4], device)
            self.completion = _upload_u32(torch.zeros([1, PAGE_BYTES // 4], dtype=torch.uint32), device)
            self.tile_stage = _allocate_u32([self.tile_stage_pages, PAGE_BYTES // 4], device)
            self.probs_state = _upload_u32(
                torch.zeros([PROBS_PAGES, PAGE_BYTES // 4], dtype=torch.uint32), device
            )
            proto_tensors = [
                self.source, self.records, self.pic_slots[0], self.output, self.completion,
                self.code, self.pic_slots[0], self.mi_slots[0], self.mi_slots[1],
                self.unfilt, self.rc_state, self.tile_stage, self.probs_state,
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

    def __enter__(self) -> VP9Encoder:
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

    def _fill_program_rt(self, raw_i420: bytes, *, force_key: bool, w_rt, b_rt, lf_rt=None):
        self.tag += 1
        frame_tag = self.frame_idx + 1
        is_key = bool(force_key or (self.frame_idx % self.gop_size == 0))
        if is_key:
            recon_slot = 0
            ref_slot = 0
            use_prev_mvs = False
        else:
            ref_slot = self.last_slot
            recon_slot = (self.last_slot + 1) % 3
            use_prev_mvs = self.prev_mi_valid
        prev_mi_idx = 1 - self.mi_toggle
        cur_mi_idx = self.mi_toggle

        self._upload_source(raw_i420)
        tensors = [
            self.source,
            self.records,
            self.pic_slots[recon_slot],
            self.output,
            self.completion,
            self.code,
            self.pic_slots[ref_slot],
            self.mi_slots[prev_mi_idx],
            self.mi_slots[cur_mi_idx],
            self.unfilt,
            self.rc_state,
            self.tile_stage,
            self.probs_state,
        ]
        common_rt = [
            *(t.buffer_address() for t in tensors[:11]),
            self.width,
            self.height,
            self.base_q_idx,
            self.tag,
        ]
        tail_rt = [
            (self.num_lf_workers << 16) | self.num_enc_workers,
            self.output_pages,
            self.wait_unit,
            int(is_key),
            int(use_prev_mvs),
            self.flags,
            self.target_bit_s & 0xFFFFFFFF,
            (self.target_bit_s >> 32) & 0xFFFFFFFF,
            self.fps_num,
            self.fps_den,
            frame_tag,
            tensors[11].buffer_address(),
            tensors[12].buffer_address(),
        ]
        pad = [0] * (32 - len(common_rt) - 1 - len(tail_rt))
        if lf_rt is not None and self.num_lf_workers > 0:
            for rank, (x, y) in enumerate(self.enc_worker_coords):
                w_rt[x][y] = [*common_rt, rank, *tail_rt, *pad]
            for idx, (x, y) in enumerate(self.lf_worker_coords):
                lf_rt[x][y] = [*common_rt, self.num_enc_workers + idx, *tail_rt, *pad]
        else:
            for rank, (x, y) in enumerate(self.worker_coords):
                w_rt[x][y] = [*common_rt, rank, *tail_rt, *pad]
        for br, (bx, by) in enumerate(self.bool_coords):
            b_rt[bx][by] = [*common_rt, br, *tail_rt, *pad]
        return (is_key, recon_slot), tensors

    def _prepare_program(self, raw_i420: bytes, *, force_key: bool = False):
        split_lf = self.num_lf_workers > 0 and self.lf_worker_cores is not None
        w_rt, b_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        lf_rt = ttnn.RuntimeArgs() if split_lf else None
        state, tensors = self._fill_program_rt(raw_i420, force_key=force_key, w_rt=w_rt, b_rt=b_rt, lf_rt=lf_rt)
        ct = self._ct
        if split_lf:
            worker_kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=self.w_writer_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.enc_worker_cores,
                    compile_time_args=ct,
                    runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=self.w_enc_reader_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.enc_worker_cores,
                    compile_time_args=ct,
                    runtime_args=w_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=self.w_lf_reader_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.lf_worker_cores,
                    compile_time_args=ct,
                    runtime_args=lf_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ]
        else:
            worker_kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=self.w_writer_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.worker_cores,
                    compile_time_args=ct,
                    runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=self.w_reader_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.worker_cores,
                    compile_time_args=ct,
                    runtime_args=w_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ]
        b_reader = ttnn.KernelDescriptor(
            kernel_source=self.b_reader_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.bool_cores,
            compile_time_args=ct,
            runtime_args=b_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        b_writer = ttnn.KernelDescriptor(
            kernel_source=self.b_writer_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.bool_cores,
            compile_time_args=ct,
            runtime_args=b_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        desc = ttnn.ProgramDescriptor(
            kernels=[*worker_kernels, b_writer, b_reader, self.compute_desc],
            cbs=self.cbs,
        )
        return state, tensors, desc

    def _finish_program(self, state, elapsed_ns: int) -> VP9EncodedFrame:
        is_key, recon_slot = state
        comp = _read_u32(self.completion).tobytes()
        status, frame_bytes, _comp_hdr, timeout_site, done_tag, chosen_q, chosen_lf = unpack_from("<7I", comp)
        self.last_device_ticks = unpack_from("<I", comp, 44)[0]
        if status == STATUS_TIMEOUT:
            raise RuntimeError(f"VP9 encoder timeout site={timeout_site} tag={self.tag}")
        if status != STATUS_OK or done_tag != self.tag:
            raise RuntimeError(
                f"VP9 encoder failed status={status} bytes={frame_bytes} tag={done_tag}/{self.tag}"
            )
        payload = _read_prefix_bytes(self.output, frame_bytes, self.output_pages)
        recon = self._unpack_recon(_read_u32(self.pic_slots[recon_slot])) if self.return_recon else None

        self.last_slot = recon_slot
        if is_key:
            self.prev_mi_valid = False
            self.mi_toggle = 0
        else:
            self.prev_mi_valid = True
            self.mi_toggle = 1 - self.mi_toggle
        self.frame_idx += 1
        return VP9EncodedFrame(
            payload=payload,
            reconstruction=recon,
            is_key=is_key,
            qindex=chosen_q,
            loop_filter_level=chosen_lf,
            elapsed_ns=elapsed_ns,
            device_ticks=self.last_device_ticks,
        )

    def encode(self, raw_i420: bytes, *, force_key: bool = False, timed: bool = False) -> VP9EncodedFrame:
        state, tensors, desc = self._prepare_program(raw_i420, force_key=force_key)
        if timed:
            ttnn.synchronize_device(self.device)
            t0 = perf_counter_ns()
            ttnn.generic_op(tensors, desc)
            ttnn.synchronize_device(self.device)
            elapsed_ns = perf_counter_ns() - t0
        else:
            ttnn.generic_op(tensors, desc)
            elapsed_ns = 0
        return self._finish_program(state, elapsed_ns)

    def close(self) -> None:
        for name in (
            "source", "tile_stage", "probs_state", "code", "records", "output",
            "completion", "unfilt", "rc_state",
        ):
            tensor = getattr(self, name, None)
            setattr(self, name, None)
            if tensor is not None:
                try:
                    ttnn.deallocate(tensor)
                except Exception:
                    pass
        for attr in ("pic_slots", "mi_slots"):
            lst = getattr(self, attr, None)
            if lst:
                for i in range(len(lst)):
                    t = lst[i]
                    lst[i] = None
                    if t is not None:
                        try:
                            ttnn.deallocate(t)
                        except Exception:
                            pass
