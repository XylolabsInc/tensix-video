# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Multi-core streamed VP9 Profile 0 decoder on public ttnn (up to 20400x2304, 2304 superblocks)."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

import torch
import ttnn

KERNELS = Path(__file__).resolve().parents[1] / "kernels" / "vp9_streamed"
CODEC_STATE_H = Path(__file__).resolve().parents[1] / "kernels" / "codec_state.h"

MAX_WIDTH, MAX_HEIGHT = 20400, 2304
PAGE, STACK = 1024, 8192
INPUT_RING_PAGES, INPUT_STAGE_PAGES = 8, 1
REC_RING_SLOTS = 16
REF_SLOTS = 9
FIXED_ARENA_PAGES = STACK // PAGE + 16 + 14 + 6 + 12 + 2
STAGE = 3
MAX_GRID_CORES = 256
L1_MARGIN = 16 * 1024
GRID_TIMEOUT_STATUS = 0x47544F55

_CACHED_SOURCES: tuple[str, str, int, int] | None = None


class VP9GridTimeout(RuntimeError):
    pass


def _ceil_pages(size: int, page: int = PAGE) -> int:
    return (size + page - 1) // page


def _i420_bytes(width: int, height: int) -> int:
    return width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)


def _sfpi_prefix() -> str:
    compiler = shutil.which("riscv-tt-elf-gcc")
    if compiler:
        return compiler.removesuffix("-gcc")
    candidates = [Path(ttnn.__file__).resolve().parent]
    for var in ("TT_METAL_RUNTIME_ROOT", "TT_METAL_HOME"):
        if root := os.environ.get(var):
            candidates.append(Path(root))
    for root in candidates:
        for tree in ("runtime/sfpi", "tt_metal/sfpi"):
            prefix = root / tree / "compiler/bin/riscv-tt-elf"
            if os.access(f"{prefix}-gcc", os.X_OK) and os.access(f"{prefix}-nm", os.X_OK):
                return str(prefix)
    raise RuntimeError("Cannot locate riscv-tt-elf-gcc and riscv-tt-elf-nm")


def _build_reader_writer() -> tuple[str, str, int, int]:
    global _CACHED_SOURCES
    if _CACHED_SOURCES is not None:
        return _CACHED_SOURCES
    sfpi = _sfpi_prefix()
    arch = [
        "-mcpu=tt-bh",
        "-mabi=ilp32",
        f"-DVP9_MAX_WIDTH={MAX_WIDTH}",
        f"-DVP9_MAX_HEIGHT={MAX_HEIGHT}",
    ]
    with tempfile.TemporaryDirectory(prefix="vp9_streamed_") as tmp:
        work = Path(tmp)
        assembly, layout = work / "parser.s", work / "layout.o"
        subprocess.run(
            [
                sfpi + "-gcc", *arch, "-std=c99", "-O2", "-ffreestanding",
                "-fno-tree-loop-distribute-patterns", "-ffunction-sections", "-fdata-sections",
                "-mcmodel=medany", "-msmall-data-limit=0", "-fno-jump-tables", "-msave-restore",
                "-S", str(KERNELS / "parser.c"), "-o", str(assembly),
            ],
            check=True,
            timeout=60,
        )
        subprocess.run(
            [sfpi + "-gcc", *arch, "-I", str(KERNELS), "-x", "c", "-c", "-", "-o", str(layout)],
            input='#include "frame.h"\nFrameWork work; Record record;\n',
            text=True,
            check=True,
            timeout=30,
        )
        symbols = subprocess.check_output([sfpi + "-nm", "-S", "--radix=d", str(layout)], text=True, timeout=10)
        sizes = {name: int(size) for _, size, _, name in (line.split() for line in symbols.splitlines())}
        asm = assembly.read_text()

    def section(match):
        return match[1] + ".text.vp9_constants" + match[2]

    asm = re.sub(r"(?m)^[ \t]*\.(?:file|attribute|ident)\b.*\n", "", asm)
    asm = re.sub(r"(?m)^([ \t]*\.section[ \t]+)(\.s?rodata[\w.]*)", section, asm)
    asm = re.sub(r"\.L([\w.$]+)", r".Lvp9_\1", asm)
    api = (KERNELS / "vp9/vp9.h").read_text() + (KERNELS / "frame.h").read_text().replace(
        '#include "vp9/vp9.h"', ""
    ).replace("#pragma once", "")
    combined = (
        f"#define VP9_STAGE {STAGE}\n#define VP9_MAX_WIDTH {MAX_WIDTH}\n#define VP9_MAX_HEIGHT {MAX_HEIGHT}\n"
        f'extern "C" {{\n{api}\n}}\n'
        f'asm(R"vp9_asm(\n.option push\n{asm}\n.option pop\n.text\n)vp9_asm");'
    )
    grid_h = (KERNELS / "grid.h").read_text()
    writer = (KERNELS / "entropy.cpp").read_text().replace("// VP9_PARSER_SOURCE", combined)
    declarations = combined.split('asm(R"vp9_asm(')[0]
    reader = (KERNELS / "reader.cpp").read_text().replace("// VP9_FRAME_SOURCE", declarations)
    for marker, name in (("MOTION", "motion.cpp"), ("LOOP", "loop_filter.cpp"), ("STORAGE", "storage.cpp")):
        reader = reader.replace(f"// VP9_{marker}_SOURCE", (KERNELS / name).read_text())
    reader += (KERNELS / "wave.cpp").read_text()
    _CACHED_SOURCES = (
        reader.replace("// VP9_GRID_SOURCE", grid_h),
        writer.replace("// VP9_GRID_SOURCE", grid_h),
        sizes["work"],
        sizes["record"],
    )
    return _CACHED_SOURCES


def _allocate(shape: list[int], memory, device):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, memory)


def _upload(words: torch.Tensor, device, memory=ttnn.DRAM_MEMORY_CONFIG):
    host = ttnn.from_torch(words.view(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.to_device(host, device, memory)


def _read_words(tensor):
    return ttnn.to_torch(ttnn.from_device(tensor)).view(torch.uint32).numpy()


def _cb(cores: ttnn.CoreRangeSet, index: int, dtype, page_bytes: int, total_bytes: int) -> ttnn.CBDescriptor:
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)
    return ttnn.CBDescriptor(total_size=total_bytes, core_ranges=cores, format_descriptors=[fmt])


@dataclass
class VP9DecodedFrame:
    width: int
    height: int
    i420: bytes
    shown: bool
    frame_type: int
    elapsed_ns: int


class VP9DecoderStreamed:
    """Multi-core streamed VP9 Profile 0 decoder (public ttnn API)."""

    def __init__(self, device, width: int, height: int, largest_frame: int = 65536):
        from kernels.vp9_streamed.program import program_image

        self.device = device
        self.width = width
        self.height = height
        self.epoch = 0
        self.reader, self.writer, work_bytes, record_bytes = _build_reader_writer()

        cols, rows = _ceil_pages(width, 64), _ceil_pages(height, 64)
        self.max_sb_cols = cols
        self.sb_count = cols * rows
        self.frame_pages = self.sb_count * 6
        self.input_pages = max(1, _ceil_pages(largest_frame))
        sim_ticks = max(1 << 31, 1024 * largest_frame, 128 * self.sb_count * 1024)
        # The grid compares elapsed uint32 wall units against four times this base.
        self.wait_unit = min(sim_ticks // 256, 0xFFFFFFFF // 4)

        grid = device.compute_with_storage_grid_size()
        self.nx, self.ny = int(grid.x), int(grid.y)
        if self.nx * self.ny < 1:
            raise RuntimeError(f"Invalid device grid {self.nx}x{self.ny}")
        max_tile_cols = 1
        while cols >= 8 * max_tile_cols and max_tile_cols < 16:
            max_tile_cols *= 2
        self.workers = min(max(1, self.sb_count), max(1, rows * max_tile_cols), self.nx * self.ny)
        if self.workers > MAX_GRID_CORES:
            raise ValueError(
                f"VP9 streamed worker count {self.workers} exceeds kernel limit {MAX_GRID_CORES}"
            )
        self.parsers = min(self.workers, max_tile_cols)
        tile_sb_cap = min(cols, 64)
        self.row_slots = max(min(cols, 64), 2 * _ceil_pages(cols, 16), 8)
        intra_pages = _ceil_pages(2 * tile_sb_cap * 128)
        self.state_pages = _ceil_pages(work_bytes + REC_RING_SLOTS * record_bytes)
        self.arena_pages = FIXED_ARENA_PAGES + intra_pages + self.row_slots * 3
        self.cores = self._ranges(self.workers)
        self.entropy_ranks = self.parsers
        self.entropy_cores = self._ranges(self.entropy_ranks)
        self.i420_bytes = _i420_bytes(width, height)
        self.output_pages = _ceil_pages(self.i420_bytes)

        code, *dirs = program_image(False)
        self.code_pages = _ceil_pages(len(code) * 4, 4096)

        math_cfg = ttnn.ComputeConfigDescriptor(math_approx_mode=False, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 1, 7):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        math_cfg.unpack_to_dest_mode = modes
        compute_src = f"#define VP9_STAGE {STAGE}\n" + (KERNELS / "compute.cpp").read_text().replace(
            '#include "codec_state.h"', CODEC_STATE_H.read_text()
        )
        self.compute = ttnn.KernelDescriptor(
            kernel_source=compute_src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.cores,
            compile_time_args=[self.code_pages, *dirs],
            runtime_args=ttnn.RuntimeArgs(),
            config=math_cfg,
        )

        cb6_pages = INPUT_RING_PAGES + INPUT_STAGE_PAGES + STACK // PAGE
        self.buffers = [_cb(self.cores, i, ttnn.int32, 4096, 4096) for i in (0, 1, 7, 16, 24, 25)]
        self.buffers.append(_cb(self.cores, 3, ttnn.bfloat16, 2048, 2048))
        self.buffers += [
            _cb(self.cores, 2, ttnn.int32, 4096, self.code_pages * 4096),
            _cb(self.cores, 4, ttnn.int32, 64, 64),
            _cb(self.cores, 5, ttnn.int32, PAGE, self.arena_pages * PAGE),
            _cb(self.cores, 6, ttnn.int32, PAGE, cb6_pages * PAGE),
        ]
        used = sum([
            self.state_pages * PAGE,
            self.arena_pages * PAGE,
            self.code_pages * 4096,
            6 * 4096,
            64,
            2048,
            cb6_pages * PAGE,
        ])
        l1_limit = int(ttnn.get_max_worker_l1_unreserved_size()) - L1_MARGIN
        if used > l1_limit:
            raise ValueError(f"VP9 streamed L1 {used} exceeds device limit {l1_limit}")

        shard = [self.state_pages, PAGE // 4]
        memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.cores, shard, ttnn.ShardOrientation.ROW_MAJOR),
        )
        rom = torch.frombuffer(bytearray((KERNELS / "rom.bin").read_bytes()), dtype=torch.uint32)
        initial = torch.zeros([self.workers, self.state_pages * PAGE // 4], dtype=torch.uint32)
        initial[:, : rom.numel()] = rom
        words = torch.zeros(self.code_pages * 1024, dtype=torch.uint32)
        words[: len(code)] = torch.tensor(code, dtype=torch.uint32)

        self.state = self.refs = self.out = self.profile = self.code = self.motion_seg = None
        try:
            self.state = _upload(initial.reshape(-1, PAGE // 4), device, memory)
            self.refs = _allocate([REF_SLOTS * self.frame_pages, PAGE // 4], ttnn.DRAM_MEMORY_CONFIG, device)
            self.out = _allocate([self.output_pages, PAGE // 4], ttnn.DRAM_MEMORY_CONFIG, device)
            self.profile = _upload(
                torch.zeros([self.workers + self.entropy_ranks, PAGE // 4], dtype=torch.uint32), device
            )
            self.code = _upload(words.reshape(-1, 1024), device)
            self.motion_seg = _allocate([4 * self.sb_count, PAGE // 4], ttnn.DRAM_MEMORY_CONFIG, device)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> VP9DecoderStreamed:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _ranges(self, count: int) -> ttnn.CoreRangeSet:
        ranges = []
        for start in range(0, count, self.nx):
            y = start // self.nx
            end = min(self.nx, count - start) - 1
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(end, y)))
        return ttnn.CoreRangeSet(ranges)

    def _data_kernel(self, text: str, config, ct: list[int], rt: list[int], count: int, cores: ttnn.CoreRangeSet):
        args = ttnn.RuntimeArgs()
        for rank in range(count):
            x, y = rank % self.nx, rank // self.nx
            row = [*rt, rank, self.nx, self.output_pages, self.parsers, self.max_sb_cols, 0, self.wait_unit]
            args[x][y] = row
        return ttnn.KernelDescriptor(
            kernel_source=text,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=args,
            config=config,
        )

    def decode_frame(self, frame: bytes, *, timed: bool = False) -> VP9DecodedFrame:
        self.epoch += 1
        step = self.input_pages * PAGE
        if len(frame) > step:
            raise ValueError(f"Compressed frame ({len(frame)} B) exceeds allocated input stride ({step} B)")
        payload = bytearray(step)
        payload[: len(frame)] = frame
        words = torch.frombuffer(payload, dtype=torch.uint32).reshape(-1, PAGE // 4)
        compressed = _upload(words, self.device)
        tensors = [compressed, self.code, self.out, self.refs, self.state, self.profile, self.motion_seg]
        try:
            access = [ttnn.TensorAccessorArgs(tensors[i]).get_compile_time_args() for i in (0, 1, 2, 3, 5, 6)]
            flat, offsets = [], []
            for field in access:
                offsets.append(7 + len(flat))
                flat.extend(field)
            ct = [self.code_pages, *offsets, *flat]
            rt = [
                *(t.buffer_address() for t in tensors),
                self.epoch,
                len(frame),
                self.frame_pages,
                self.sb_count,
                self.row_slots,
                self.workers,
            ]
            read_k = self._data_kernel(self.reader, ttnn.ReaderConfigDescriptor(), ct, rt, self.workers, self.cores)
            write_k = self._data_kernel(
                self.writer, ttnn.WriterConfigDescriptor(), ct, rt, self.entropy_ranks, self.entropy_cores
            )
            desc = ttnn.ProgramDescriptor(kernels=[write_k, read_k, self.compute], cbs=self.buffers)
            if timed:
                ttnn.synchronize_device(self.device)
                t0 = perf_counter_ns()
            ttnn.generic_op(tensors, desc)
            if timed:
                ttnn.synchronize_device(self.device)
                elapsed_ns = perf_counter_ns() - t0
            else:
                elapsed_ns = 0
        finally:
            ttnn.deallocate(compressed)

        pages = _read_words(self.profile)
        readers, writers = pages[: self.workers], pages[self.workers :]
        failures = []
        reader_errors = []
        writer_errors = []
        completed = []
        for role, errors, rows, epoch_word, site_word in (
            ("reader", reader_errors, readers, -3, -2), ("writer", writer_errors, writers, 2, 3)
        ):
            count = 0
            for rank, row in enumerate(rows):
                if int(row[1]) == rank and int(row[epoch_word]) == self.epoch:
                    count += 1
                    if int(row[0]) == GRID_TIMEOUT_STATUS:
                        failures.append((role, rank, int(row[site_word])))
                    elif int(row[0]):
                        errors.append((rank, int(row[0])))
            completed.append(count)
        if failures:
            raise VP9GridTimeout(f"VP9 frame {self.epoch} timeout (role, rank, site): {failures}")
        if completed != [self.workers, self.entropy_ranks]:
            raise RuntimeError(f"Missing VP9 grid completion record for frame {self.epoch}: {completed}")
        if writer_errors:
            raise RuntimeError(f"VP9 parser error on frame {self.epoch} (rank, status): {writer_errors[0]}")
        if reader_errors:
            raise RuntimeError(f"VP9 reconstruction error on frame {self.epoch} (rank, status): {reader_errors[0]}")

        # Profile 0 signals show_existing_frame and show_frame in the first byte.
        shown = bool(frame[0] & 0x0A)
        for rank, row in enumerate(readers):
            if int(row[-1]) != int(shown):
                raise RuntimeError(
                    f"VP9 frame {self.epoch} display mismatch on reader {rank}: "
                    f"header={int(shown)}, completion={int(row[-1])}"
                )
        frame_type = int(readers[0][27])
        width, height = map(int, readers[0][28:30])
        if not (0 < width <= self.width and 0 < height <= self.height):
            raise ValueError(f"VP9 picture {width}x{height} exceeds allocated {self.width}x{self.height}")
        i420 = b""
        if shown:
            size = _i420_bytes(width, height)
            i420 = _read_words(self.out).tobytes()[:size]
            if len(i420) != size:
                raise RuntimeError(f"VP9 frame {self.epoch} returned {len(i420)} of {size} output bytes")
        return VP9DecodedFrame(
            width=width,
            height=height,
            i420=i420,
            shown=shown,
            frame_type=frame_type,
            elapsed_ns=elapsed_ns,
        )

    def close(self) -> None:
        for attr in ("state", "refs", "out", "code", "profile", "motion_seg"):
            tensor = getattr(self, attr, None)
            if tensor is not None:
                ttnn.deallocate(tensor)
                setattr(self, attr, None)
