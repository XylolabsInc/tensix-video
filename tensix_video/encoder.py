# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Submit progressive I420 frames and return one Annex B access unit per frame."""

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from struct import unpack_from

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "kernels" / "h264enc"
CAVLC_TABLES = ROOT / "parsers" / "h264" / "cavlc_tables.inc"
H264_CONSTANTS = ROOT / "kernels" / "h264" / "constants.inc"
PAGE = 1024
SLOT = 2048
DMA_ALIGNMENT = 64


def aligned(size, multiple):
    return (size + multiple - 1) // multiple * multiple


@dataclass(frozen=True)
class EncodedFrame:
    annex_b: bytes
    level_idc: int
    reconstruction: bytes | None = None


class H264Encoder:
    def __init__(self, width, height, *, qp, gop=32, fps=(30, 1), device=None,
                 reconstruction=False, output_capacity=None):
        """Create a fixed-QP Baseline I/P stream with one slice per picture."""
        if not isinstance(width, int) or isinstance(width, bool) or (
            not isinstance(height, int) or isinstance(height, bool)
        ) or (
            not 2 <= width <= 1280 or not 2 <= height <= 720 or width % 2 or height % 2
        ):
            raise ValueError("dimensions must be even and within 1280 by 720")
        if not isinstance(qp, int) or isinstance(qp, bool) or not 0 <= qp <= 51:
            raise ValueError("QP must be an integer from 0 through 51")
        if not isinstance(gop, int) or isinstance(gop, bool) or not 1 <= gop <= 0xFFFFFFFF:
            raise ValueError("GOP length must be a positive integer")
        a, b = fps
        if not isinstance(a, int) or isinstance(a, bool) or (
            not isinstance(b, int) or isinstance(b, bool)
        ) or not (
            1 <= a <= 0x7FFFFFFF and 1 <= b <= 0xFFFFFFFF
        ):
            raise ValueError("invalid frame cadence")
        if output_capacity is not None and (
            not isinstance(output_capacity, int) or isinstance(output_capacity, bool)
            or not 1 <= output_capacity <= 0xFFFFFC00
        ):
            raise ValueError("output capacity must be a positive byte count")
        import numpy
        import ttnn

        self._np, self._tt = numpy, ttnn
        self._owned = device is None
        self._device = ttnn.open_device(device_id=0) if self._owned else device
        cols, rows = aligned(width, 16) // 16, aligned(height, 16) // 16
        self._layout = [(width, height, aligned(width, DMA_ALIGNMENT))] + [
            (width // 2, height // 2, aligned(width // 2, DMA_ALIGNMENT))
        ] * 2
        self._recon_layout = [
            (width, height, 16 * rows, aligned(16 * cols, DMA_ALIGNMENT)),
            (width // 2, height // 2, 8 * rows, aligned(8 * cols, DMA_ALIGNMENT)),
            (width // 2, height // 2, 8 * rows, aligned(8 * cols, DMA_ALIGNMENT)),
        ]
        self._picture_bytes = sum(stride * h for _, h, stride in self._layout)
        self._coded_bytes = sum(stride * coded_h for _, _, coded_h, stride in self._recon_layout)
        self._visible_bytes = width * height * 3 // 2
        self._return_recon = reconstruction
        self._picture = [width, height, a, b, qp, gop]
        self._tag = 1
        self._failed = False
        self._grid_width = 2 if cols <= 22 and rows <= 18 else 4
        try:
            grid = self._device.compute_with_storage_grid_size()
            if grid.x <= self._grid_width or grid.y < 2:
                raise ValueError("device grid cannot fit the encoder workers and entropy core")
            self._worker_grid = self._range(0, 0, self._grid_width - 1, 1)
            self._entropy_grid = self._range(self._grid_width, 0, self._grid_width, 0)
            digest = sha256()
            sources = [path for path in sorted(KERNELS.iterdir())
                       if path.suffix in {".cpp", ".hpp", ".inc"}]
            sources.extend([CAVLC_TABLES, H264_CONSTANTS])
            for path in sources:
                digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
                digest.update(path.read_bytes())
            self._defines = [("H264ENC_SOURCE_REVISION", "0x" + digest.hexdigest()[:16] + "ULL")]
            self._compute_defines = list(self._defines)
            if os.environ.get("TT_METAL_SIMULATOR"):
                self._compute_defines.append(("DISABLE_SFPLOADMACRO", "1"))
            self._records = self._upload(bytearray(SLOT * cols * rows))
            self._recon = self._allocate(self._coded_bytes)
            self._ref = self._allocate(self._coded_bytes)
            self._completion = self._allocate(PAGE)
            self._output = self._allocate(output_capacity or self._visible_bytes)
        except BaseException:
            self.close()
            raise

    def _allocate(self, size):
        tt = self._tt
        return tt.allocate_tensor_on_device(tt.Shape([aligned(size, PAGE) // PAGE, PAGE // 4]),
                                            tt.uint32, tt.ROW_MAJOR_LAYOUT, self._device,
                                            tt.DRAM_MEMORY_CONFIG)

    def _upload(self, data):
        tt = self._tt
        values = self._np.frombuffer(data, dtype="<u4").reshape(-1, PAGE // 4)
        return tt.Tensor(tensor=values, data_type=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT,
                         mem_config=tt.DRAM_MEMORY_CONFIG, device=self._device)

    def _download(self, buffer):
        return buffer.cpu().to_numpy().astype("<u4", copy=False).tobytes()

    def _planes(self, raw):
        padded = bytearray(aligned(self._picture_bytes, PAGE))
        dst = src = 0
        for w, h, stride in self._layout:
            for _ in range(h):
                padded[dst:dst + w] = raw[src:src + w]
                dst += stride
                src += w
        return padded

    def _visible(self, raw):
        result = bytearray()
        offset = 0
        for w, h, coded_h, stride in self._recon_layout:
            for row in range(h):
                start = offset + row * stride
                result.extend(raw[start:start + w])
            offset += coded_h * stride
        return bytes(result)

    def _range(self, x1, y1, x2, y2):
        t = self._tt
        return t.CoreRangeSet([t.CoreRange(t.CoreCoord(x1, y1), t.CoreCoord(x2, y2))])

    def _dispatch(self, source, *, analyze):
        t = self._tt
        buffers = [source, self._ref, self._records, self._recon, self._output, self._completion]
        common = [b.buffer_address() for b in buffers] + [*self._picture, self._tag]
        count = 2 * self._grid_width
        output_pages = self._output.shape[0]
        entropy_args = t.RuntimeArgs()
        entropy_args[self._grid_width][0] = [*common, 0, count, output_pages, int(self._return_recon)]
        access = t.TensorAccessorArgs(source).get_compile_time_args()

        def kernel(file, grid, args, config):
            return t.KernelDescriptor(kernel_source=str(KERNELS / file), core_ranges=grid,
                                      runtime_args=args, compile_time_args=access,
                                      defines=self._defines, config=config)

        def cb(index, size, pages, grid):
            format = t.CBFormatDescriptor(buffer_index=index, data_format=t.uint32, page_size=size)
            return t.CBDescriptor(total_size=size * pages, core_ranges=grid,
                                  format_descriptors=[format])

        entropy = self._entropy_grid
        reader = t.ReaderConfigDescriptor()
        writer = t.WriterConfigDescriptor()
        kernels = [kernel("entropy_reader.cpp", entropy, entropy_args, reader),
                   kernel("entropy_writer.cpp", entropy, entropy_args, writer)]
        cbs = [cb(8, SLOT + DMA_ALIGNMENT, 2, entropy), cb(10, 8192, 1, entropy)]
        if analyze:
            grid = self._worker_grid
            worker_args = t.RuntimeArgs()
            for worker in range(count):
                x, y = worker % self._grid_width, worker // self._grid_width
                worker_args[x][y] = [*common, worker, count, output_pages, int(self._return_recon)]
            kernels.extend([kernel("reader.cpp", grid, worker_args, reader),
                            kernel("writer.cpp", grid, worker_args, writer)])
            compute = t.ComputeConfigDescriptor(fp32_dest_acc_en=True)
            mode = t.UnpackToDestMode
            for i in range(64):
                compute.unpack_to_dest_mode.append(mode.UnpackToDestFp32 if i < 4 else mode.Default)
            kernels.append(t.KernelDescriptor(kernel_source=str(KERNELS / "compute.cpp"),
                                             core_ranges=grid, config=compute, defines=self._compute_defines))
            cbs.extend([cb(8, SLOT + DMA_ALIGNMENT, 2, grid), cb(9, 8192, 1, grid),
                        cb(10, 8192, 1, grid), cb(11, 8192, 2, grid), cb(12, 4096, 2, grid)])
            cbs.extend(cb(index, 4096, 1, grid) for index in (0, 1, 2, 3, 16))
            cbs.append(cb(4, 64, 1, grid))
        t.generic_op(buffers, t.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return unpack_from("<III", self._download(self._completion))

    def encode(self, i420):
        """Encode one row-packed Y, U, V frame."""
        if self._device is None or self._failed:
            raise RuntimeError("encoder is closed or failed")
        raw = memoryview(i420).cast("B")
        if len(raw) != self._visible_bytes:
            raise ValueError(f"expected {self._visible_bytes} bytes of I420")
        if self._tag > 0xFFFFFFFF:
            raise RuntimeError("picture tag space exhausted")
        try:
            source = self._upload(self._planes(raw))
            status, size, level = self._dispatch(source, analyze=True)
            if status == 1 and size > self._output.shape[0] * PAGE:
                self._output = self._allocate(size)
                status, size, level = self._dispatch(source, analyze=False)
            if status == 2:
                raise ValueError("picture exceeds the supported Baseline levels")
            if status or not 0 < size <= self._output.shape[0] * PAGE or not level:
                raise RuntimeError(f"invalid encoder completion status {status}, byte count {size}")
            annex_b = self._download(self._output)[:size]
            recon = self._visible(self._download(self._recon)) if self._return_recon else None
            self._recon, self._ref = self._ref, self._recon
        except BaseException:
            self._failed = True
            raise
        self._tag += 1
        return EncodedFrame(annex_b, level, recon)

    def close(self):
        if self._device is not None:
            for name in ("_records", "_recon", "_ref", "_completion", "_output"):
                tensor = getattr(self, name, None)
                if tensor is not None:
                    tensor.deallocate()
                    setattr(self, name, None)
            if self._owned:
                self._tt.close_device(self._device)
            self._device = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
