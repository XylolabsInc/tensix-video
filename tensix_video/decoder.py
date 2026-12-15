# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Stream-scoped tt-metal allocations and coded-picture dispatch."""

import os
import struct
from hashlib import sha256
from array import array
from dataclasses import dataclass
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
PAGE = 1024
# L1 kept free for kernel binaries and program configuration.
PROGRAM_RESERVE = 119 * PAGE


def worker_l1_bytes():
    """L1 left for buffers on each worker core of the attached device."""
    import ttnn
    return int(ttnn.get_max_worker_l1_unreserved_size()) - PROGRAM_RESERVE


def open_decoder_device(device_id=0):
    """Open a device with enough program space for both reconstruction kernels."""
    import ttnn
    return ttnn.open_device(device_id=device_id, worker_l1_size=worker_l1_bytes())


def pages(size):
    return (size + PAGE - 1) // PAGE


@dataclass(frozen=True)
class Frame:
    identity: int
    width: int
    height: int
    poc: int
    i420: bytes


class Decoder:
    def __init__(self, device, max_input, state_pages, frame_pages, stores, storage_pages,
                 workspace_pages, defines, programs, image_cb, *, motion_pages=0):
        import numpy
        import ttnn

        if not 1 <= max_input <= 2**32 - 1:
            raise ValueError("invalid coded input capacity")
        self.tt, self.numpy = ttnn, numpy
        self.owned = device is None
        self.max_input, self.state_pages, self.frame_pages = max_input, state_pages, frame_pages
        self.stores, self.workspace_pages = stores, workspace_pages
        fingerprint = sha256()
        for folder in (KERNELS / "common", KERNELS / self.codec, KERNELS.parent / "parsers" / self.codec):
            for source in sorted(folder.rglob("*")):
                if source.suffix in {".c", ".cpp", ".h", ".hpp", ".inc"}:
                    fingerprint.update(source.relative_to(KERNELS.parent).as_posix().encode()+bytes(1))
                    fingerprint.update(source.read_bytes())
        self.defines = [*defines, ("VIDEO_SOURCE_REVISION", "0x"+fingerprint.hexdigest()[:16]+"ULL")]
        self.image_cb = image_cb
        self.first, self.finished, self.failed = True, False, False
        self.device = open_decoder_device() if self.owned else device
        try:
            wormhole = ttnn.device.is_wormhole_b0(self.device)
            self.compute_defines = self.defines[-1:]
            if wormhole and os.environ.get("TT_METAL_SIMULATOR"):
                self.compute_defines.append(("VIDEO_WH_SIM_UNPACK", "1"))
            # The Wormhole NCRISC instruction RAM cannot hold either full parser.
            self.reader_config = ttnn.WriterConfigDescriptor() if wormhole else ttnn.ReaderConfigDescriptor()
            words = array("I", programs(wormhole=wormhole))
            if words.itemsize != 4:
                raise RuntimeError("fixed instructions require 32-bit words")
            self.image_pages = (len(words) + 1023) // 1024
            if motion_pages > 2:
                # H.264 has five single-tile operands/results and one control page.
                fixed_pages = 4 * (5 + self.image_pages) + 1
                if (state_pages + workspace_pages + fixed_pages) * PAGE > worker_l1_bytes():
                    self.workspace_pages -= motion_pages - 2
                    self.defines.insert(0, ("H264_COLOCATED_WINDOW", "2"))
            self.instructions = self._upload(words.tobytes(), self.image_pages * 4)
            coord = ttnn.CoreCoord(0, 0)
            self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(coord, coord)])
            shard = ttnn.ShardSpec(self.cores, [state_pages, 256], ttnn.ShardOrientation.ROW_MAJOR)
            local = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
            self.persistent = self._alloc(state_pages, local)
            self.storage = self._alloc(storage_pages)
            self.outputs = [self._alloc(frame_pages) for _ in range(stores)]
            self.completion = self._alloc(1)
        except BaseException:
            self.close()
            raise

    def _alloc(self, count, memory=None):
        t = self.tt
        return t.allocate_tensor_on_device(t.Shape([count, 256]), t.uint32, t.ROW_MAJOR_LAYOUT,
                                           self.device, t.DRAM_MEMORY_CONFIG if memory is None else memory)

    def _upload(self, data, count):
        t, np = self.tt, self.numpy
        buf = bytearray(count * PAGE)
        buf[:len(data)] = data
        src = np.frombuffer(buf, dtype="<u4").reshape(count, 256)
        return t.Tensor(tensor=src, data_type=t.uint32, layout=t.ROW_MAJOR_LAYOUT,
                        mem_config=t.DRAM_MEMORY_CONFIG, device=self.device)

    def _bytes(self, tensor):
        return tensor.cpu().to_numpy().astype("<u4", copy=False).tobytes()

    def _dispatch(self, unit):
        t = self.tt
        coded = self._upload(unit, max(1, pages(len(unit))))
        tensors = [coded, self.instructions, self.storage, self.outputs[0], self.completion]
        cores = self.cores
        rt = t.RuntimeArgs()
        rt[0][0] = [a.buffer_address() for a in tensors] + [
            len(unit), int(self.first), pages(self.max_input), self.image_pages,
            self.workspace_pages, self.state_pages, self.frame_pages, self.persistent.buffer_address(),
            *(output.buffer_address() for output in self.outputs[1:]),
        ]
        reader = t.KernelDescriptor(
            kernel_source=str(KERNELS / self.codec / "reader.cpp"), core_ranges=cores,
            runtime_args=rt, compile_time_args=t.TensorAccessorArgs(coded).get_compile_time_args(),
            defines=self.defines, config=self.reader_config,
        )
        compute = t.ComputeConfigDescriptor(fp32_dest_acc_en=True)
        # Route both operands directly to DEST so every integer bit reaches the SFPU.
        mode = t.UnpackToDestMode
        # The release accepts a vector sized for the larger supported target.
        for i in range(64):
            compute.unpack_to_dest_mode.append(mode.UnpackToDestFp32 if i < 2 else mode.Default)
        math = t.KernelDescriptor(
            kernel_source=str(KERNELS / "common" / "compute.cpp"), core_ranges=cores,
            compile_time_args=[self.image_cb, self.image_pages],
            defines=self.compute_defines, config=compute,
        )
        slots = [(i, 4096, 1) for i in ((0, 1, 3, 16, 24, 25) if self.codec == "vp9"
                                         else (0, 1, 2, 3, 16))]
        slots.extend([(4, 64, 1), (5, PAGE, self.workspace_pages),
                      (self.image_cb, 4096, self.image_pages)])
        cbs = [t.CBDescriptor(total_size=size * count, core_ranges=cores,
                              format_descriptors=[t.CBFormatDescriptor(
                                  buffer_index=i, data_format=t.uint32, page_size=size)])
               for i, size, count in slots]
        program = t.ProgramDescriptor(kernels=[reader, math], semaphores=[], cbs=cbs)
        t.generic_op([*tensors, self.persistent, *self.outputs[1:]], program)
        raw = self._bytes(self.completion)
        status, count = struct.unpack_from("<II", raw)
        if status:
            raise ValueError(f"{self.codec} device decoder returned status {status}")
        if count > self.stores:
            raise RuntimeError("invalid device completion count")
        self.first = False
        frames = []
        for i in range(count):
            identity, width, height, poc = struct.unpack_from("<4i", raw, 8 + 16*i)
            size = width*height + 2*((width+1)//2)*((height+1)//2)
            if identity <= 0 or min(width, height) <= 0 or size > self.frame_pages*PAGE:
                raise RuntimeError("invalid device output descriptor")
            output = self._bytes(self.outputs[i])
            frames.append(Frame(identity, width, height, poc, output[:size]))
        return frames

    def submit(self, unit):
        if self.finished or self.failed or self.device is None:
            raise RuntimeError("stream is closed, drained or failed")
        if len(unit) > self.max_input:
            raise ValueError("coded picture exceeds max_input")
        try:
            if not unit and self.codec == "vp9":
                raise ValueError("empty VP9 coded picture")
            frames = self._dispatch(unit)
            if not unit:
                self.finished = True
            return frames
        except BaseException:
            self.failed = True
            raise

    def drain(self):
        if self.finished:
            return []
        if self.codec == "h264":
            return self.submit(b"")
        self.finished = True
        return []

    def decode(self, units):
        for unit in units:
            yield from self.submit(unit)
        yield from self.drain()

    def close(self):
        self.completion = self.outputs = self.storage = self.persistent = self.instructions = None
        if self.device is not None and self.owned:
            self.tt.close_device(self.device)
        self.device = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VP9Decoder(Decoder):
    codec = "vp9"

    def submit(self, unit):
        from .containers import split_superframe
        submit_frame = super().submit
        frames = tuple(split_superframe(unit))
        return [shown for frame in frames for shown in submit_frame(frame)]

    def __init__(self, device=None, *, max_width=352, max_height=288, max_input=32768):
        from kernels.vp9.programs import instruction_image
        if not (0 < max_width <= 352 and 0 < max_height <= 288):
            raise ValueError("VP9 coded bounds exceed 352 by 288")
        cols, rows = (max_width+63)//64*8, (max_height+63)//64*8
        f = pages(96*cols*rows)
        state = pages(90*cols*rows + 64*1024) + 22 + pages(6*cols*rows) + 2
        workspace = pages(max_input) + 8 + 4*f
        defines = [("VP9_MAX_WIDTH", str(max_width)), ("VP9_MAX_HEIGHT", str(max_height)),
                   ("TENSIX_VIDEO_RECONSTRUCT", "1")]
        super().__init__(device, max_input, state, f, 1, 8*f, workspace,
                         defines, instruction_image, 2)


class H264Decoder(Decoder):
    codec = "h264"

    def __init__(self, device=None, *, max_mbs=396, max_input=49152):
        from kernels.h264.programs import instruction_image
        if not 1 <= max_mbs <= 1200:
            raise ValueError("H.264 macroblock capacity must be in 1 through 1200")
        f = pages(384*max_mbs)
        state = 208
        motion = pages(304*max_mbs)
        workspace = (2*pages(max_input)+12+2+f+2*motion
                     +pages(12*max_mbs)+32+36)
        defines = [("H264_MAX_MBS", str(max_mbs)), ("TENSIX_VIDEO_RECONSTRUCT", "1")]
        super().__init__(device, max_input, state, f, 17, 17*(f+motion),
                         workspace, defines, instruction_image, 6, motion_pages=motion)
