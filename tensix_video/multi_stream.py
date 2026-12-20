# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Hardware-concurrent multi-stream encoder fusing N independent codecs on one Tensix chip.

Partitions a single Tensix worker grid into N disjoint core subsets and merges the
per-stream ttnn ProgramDescriptors into one fused generic_op per pass so all N
independent video streams execute simultaneously on silicon with zero kernel edits
and bit-exact identical output to single-stream encoding.
"""
from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter, perf_counter_ns

from .av1_encoder import AV1Encoder
from .h264_encoder_e5 import H264Encoder as H264MainEncoder
from .hevc_encoder import HEVCEncoder
from .vp9_encoder import VP9Encoder


def partition_grid(device, num_streams: int) -> list[list[tuple[int, int]]]:
    """Split a device's worker grid into ``num_streams`` disjoint compact core lists."""
    if not isinstance(num_streams, int) or isinstance(num_streams, bool) or num_streams < 1:
        raise ValueError(f"num_streams must be a positive integer, got {num_streams}")
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    total = gx * gy
    if num_streams * 2 > total:
        raise ValueError(f"grid {gx}x{gy} ({total} cores) cannot host {num_streams} streams (need >=2 cores/stream)")
    if gy % num_streams == 0:
        band = gy // num_streams
        return [
            [(x, y) for y in range(i * band, (i + 1) * band) for x in range(gx)]
            for i in range(num_streams)
        ]
    if gx % num_streams == 0:
        band = gx // num_streams
        return [
            [(x, y) for y in range(gy) for x in range(i * band, (i + 1) * band)]
            for i in range(num_streams)
        ]
    all_coords = [(x, y) for y in range(gy) for x in range(gx)]
    base, rem = divmod(total, num_streams)
    out: list[list[tuple[int, int]]] = []
    pos = 0
    for i in range(num_streams):
        take = base + (1 if i < rem else 0)
        out.append(all_coords[pos : pos + take])
        pos += take
    return out


def _merge_core_ranges(range_sets: Sequence):
    crs = range_sets[0]
    for other in range_sets[1:]:
        crs = crs.merge(other)
    return crs


def _merge_cbs(tt, cb_lists: Sequence[Sequence]):
    cb_groups: dict[tuple, list] = {}
    for cbs in cb_lists:
        for cb in cbs:
            fmt_key = tuple(
                (int(f.buffer_index), int(f.data_format_as_uint8), int(f.page_size))
                for f in cb.format_descriptors
            )
            key = (int(cb.total_size), fmt_key)
            cb_groups.setdefault(key, []).append(cb)
    return [
        tt.CBDescriptor(
            total_size=grp[0].total_size,
            core_ranges=_merge_core_ranges([c.core_ranges for c in grp]),
            format_descriptors=grp[0].format_descriptors,
        )
        for grp in cb_groups.values()
    ]


def _config_key(tt, cfg):
    if isinstance(cfg, tt.ReaderConfigDescriptor):
        return ("reader",)
    if isinstance(cfg, tt.WriterConfigDescriptor):
        return ("writer",)
    if isinstance(cfg, tt.ComputeConfigDescriptor):
        return (
            "compute",
            bool(cfg.math_approx_mode),
            bool(cfg.fp32_dest_acc_en),
            str(cfg.math_fidelity),
            tuple(str(m) for m in cfg.unpack_to_dest_mode),
        )
    return ("other", type(cfg).__name__)


def merge_program_descriptors(tt, items: Sequence[tuple[list, object]]):
    """Merge pairwise-disjoint ``(buffers, ProgramDescriptor)`` pairs into one fused op."""
    if not items:
        raise ValueError("merge_program_descriptors requires at least one item")
    if len(items) == 1:
        return items[0]

    seen_bufs: set[int] = set()
    merged_buffers: list = []
    for bufs, _ in items:
        for b in bufs:
            bid = id(b)
            if bid not in seen_bufs:
                seen_bufs.add(bid)
                merged_buffers.append(b)

    kernel_groups: dict[tuple, list[tuple[object, str]]] = {}
    for _, desc in items:
        for kd in desc.kernels:
            src = kd.kernel_source
            key = (
                _config_key(tt, kd.config),
                src,
                tuple(int(v) for v in kd.compile_time_args),
            )
            kernel_groups.setdefault(key, []).append((kd, src))

    merged_kernels: list = []
    for grp in kernel_groups.values():
        kd0, src0 = grp[0]
        crs = _merge_core_ranges([kd.core_ranges for kd, _ in grp])
        rt = tt.RuntimeArgs()
        for kd, _ in grp:
            k_rt = kd.runtime_args
            if len(k_rt) == 0:
                continue
            for r in kd.core_ranges.ranges():
                for y in range(int(r.start.y), int(r.end.y) + 1):
                    for x in range(int(r.start.x), int(r.end.x) + 1):
                        vals = k_rt[x][y]
                        if len(vals):
                            rt[x][y] = list(vals)
        merged_kernels.append(
            tt.KernelDescriptor(
                kernel_source=src0,
                source_type=kd0.source_type,
                core_ranges=crs,
                compile_time_args=list(kd0.compile_time_args),
                runtime_args=rt,
                config=kd0.config,
            )
        )

    merged_cbs = _merge_cbs(tt, [desc.cbs for _, desc in items])
    return merged_buffers, tt.ProgramDescriptor(
        kernels=merged_kernels,
        semaphores=[],
        cbs=merged_cbs,
    )


def _encoder_device(enc):
    if isinstance(enc, (H264MainEncoder, HEVCEncoder)):
        return enc._device
    if isinstance(enc, (VP9Encoder, AV1Encoder)):
        return enc.device
    raise TypeError(f"unsupported encoder type {type(enc).__name__}")


def _encoder_cores(enc) -> set[tuple[int, int]]:
    if isinstance(enc, H264MainEncoder):
        return set(enc._worker_coords) | set(enc._entropy_coords) | set(enc._db_coords)
    if isinstance(enc, HEVCEncoder):
        return set(enc._worker_coords) | set(enc._entropy_coords) | set(enc._deblock_coords)
    if isinstance(enc, VP9Encoder):
        return set(enc.worker_coords) | set(enc.bool_coords)
    if isinstance(enc, AV1Encoder):
        return set(enc.worker_coords) | set(enc.ec_coords)
    raise TypeError(f"unsupported encoder type {type(enc).__name__}")


def _dedup_buffers(buf_lists: Sequence[Sequence]) -> list:
    seen: set[int] = set()
    out: list = []
    for bufs in buf_lists:
        for b in bufs:
            bid = id(b)
            if bid not in seen:
                seen.add(bid)
                out.append(b)
    return out


class MultiStreamEncoder:
    """Fuses N independent encoder instances onto disjoint cores of one Tensix chip."""

    def __init__(self, encoders: Sequence, *, owns_encoders: bool = False):
        if not encoders:
            raise ValueError("MultiStreamEncoder requires at least one encoder")
        import ttnn

        self._tt = ttnn
        self.encoders = list(encoders)
        self._owns_encoders = bool(owns_encoders)
        self.last_device_s: float = 0.0

        dev = _encoder_device(self.encoders[0])
        if dev is None:
            raise RuntimeError("encoder has no open device")
        self.device = dev

        used_cores: set[tuple[int, int]] = set()
        for idx, enc in enumerate(self.encoders):
            if _encoder_device(enc) is not dev:
                raise ValueError(f"encoder {idx} uses a different device")
            cores = _encoder_cores(enc)
            overlap = used_cores & cores
            if overlap:
                raise ValueError(f"encoder {idx} overlaps cores {sorted(overlap)[:4]} with an earlier stream")
            used_cores |= cores

        e0 = self.encoders[0]
        self._homogeneous = all(type(e) is type(e0) and e._ct == e0._ct for e in self.encoders)
        if all(isinstance(e, H264MainEncoder) for e in self.encoders):
            self._mode = "h264"
            if self._homogeneous:
                self._h264_e_grid = _merge_core_ranges([e._entropy_grid for e in self.encoders])
                self._h264_w_grid = _merge_core_ranges([e._worker_grid for e in self.encoders])
                self._h264_db_grid = _merge_core_ranges([e._deblock_grid for e in self.encoders])
                self._h264_p1_cbs = _merge_cbs(ttnn, [e._all_pass1_cbs for e in self.encoders])
                self._h264_db_cbs = _merge_cbs(ttnn, [e._deblock_cbs for e in self.encoders])
                self._h264_compute = e0._kernel(
                    e0._compute_src, self._h264_w_grid, [e0._code_pages],
                    ttnn.RuntimeArgs(), e0._compute_desc.config,
                )
        elif all(isinstance(e, HEVCEncoder) for e in self.encoders):
            self._mode = "hevc"
            if self._homogeneous:
                self._hevc_e_grid = _merge_core_ranges([e._entropy_grid for e in self.encoders])
                self._hevc_w_grid = _merge_core_ranges([e._worker_grid for e in self.encoders])
                self._hevc_db_grid = _merge_core_ranges([e._deblock_grid for e in self.encoders])
                self._hevc_p1_cbs = _merge_cbs(ttnn, [e._all_pass1_cbs for e in self.encoders])
                self._hevc_db_cbs = _merge_cbs(ttnn, [e._deblock_cbs for e in self.encoders])
                self._hevc_compute = e0._kernel(
                    e0._compute_src, self._hevc_w_grid, [e0._code_pages],
                    ttnn.RuntimeArgs(), e0._compute_desc.config,
                )
        elif all(isinstance(e, VP9Encoder) for e in self.encoders):
            self._mode = "vp9"
            if self._homogeneous:
                self._vp9_w_grid = _merge_core_ranges([e.worker_cores for e in self.encoders])
                self._vp9_b_grid = _merge_core_ranges([e.bool_cores for e in self.encoders])
                self._vp9_c_grid = _merge_core_ranges([e.enc_worker_cores for e in self.encoders])
                self._vp9_split_lf = all(e.num_lf_workers > 0 and e.lf_worker_cores is not None for e in self.encoders)
                self._vp9_no_lf = all(e.num_lf_workers == 0 for e in self.encoders)
                if self._vp9_split_lf:
                    self._vp9_lf_grid = _merge_core_ranges([e.lf_worker_cores for e in self.encoders])
                self._vp9_cbs = _merge_cbs(ttnn, [e.cbs for e in self.encoders])
                self._vp9_compute = ttnn.KernelDescriptor(
                    kernel_source=e0.compute_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self._vp9_c_grid,
                    compile_time_args=[e0.code_pages],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=e0.compute_desc.config,
                )
        elif all(isinstance(e, AV1Encoder) for e in self.encoders):
            self._mode = "av1"
            if self._homogeneous:
                self._av1_w_grid = _merge_core_ranges([e.worker_cores for e in self.encoders])
                self._av1_ec_grid = _merge_core_ranges([e.ec_core for e in self.encoders])
                self._av1_all_grid = _merge_core_ranges([e.all_cores for e in self.encoders])
                self._av1_cbs = _merge_cbs(ttnn, [e.cbs for e in self.encoders])
                self._av1_pb_cbs = _merge_cbs(ttnn, [e.pb_cbs for e in self.encoders])
                self._av1_compute = ttnn.KernelDescriptor(
                    kernel_source=e0.compute_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self._av1_w_grid,
                    compile_time_args=[e0.code_pages],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=e0.compute_desc.config,
                )
        elif all(isinstance(e, (VP9Encoder, AV1Encoder)) for e in self.encoders):
            self._mode = "single_pass"
        else:
            raise TypeError(
                "MultiStreamEncoder supports all-H264MainEncoder, all-HEVCEncoder, "
                "or single-pass VP9Encoder/AV1Encoder streams"
            )

    @classmethod
    def create(
        cls,
        codec: str,
        width: int,
        height: int,
        num_streams: int,
        *,
        device,
        **kwargs,
    ) -> MultiStreamEncoder:
        """Create ``num_streams`` partitioned encoders of ``codec`` on ``device``."""
        key = codec.lower()
        codec_map = {
            "h264": H264MainEncoder,
            "hevc": HEVCEncoder,
            "vp9": VP9Encoder,
            "av1": AV1Encoder,
        }
        enc_cls = codec_map.get(key)
        if enc_cls is None:
            raise ValueError(f"unsupported codec {codec!r}; expected one of {sorted(codec_map)}")
        partitions = partition_grid(device, num_streams)
        encoders = []
        try:
            for part in partitions:
                encoders.append(enc_cls(width, height, device=device, core_coords=part, **kwargs))
        except BaseException:
            for enc in encoders:
                enc.close()
            raise
        return cls(encoders, owns_encoders=True)

    def _run_single_pass(self, merged_tensors, merged_desc, *, timed: bool) -> int:
        if timed:
            self._tt.synchronize_device(self.device)
        t0 = perf_counter_ns()
        self._tt.generic_op(merged_tensors, merged_desc)
        self._tt.synchronize_device(self.device)
        elapsed_ns = perf_counter_ns() - t0
        self.last_device_s = elapsed_ns * 1e-9
        return elapsed_ns

    def _run_two_pass(self, bufs1, desc1, bufs2, desc2, *, timed: bool) -> int:
        if timed:
            self._tt.synchronize_device(self.device)
        t0 = perf_counter_ns()
        self._tt.generic_op(bufs1, desc1)
        self._tt.generic_op(bufs2, desc2)
        self._tt.synchronize_device(self.device)
        elapsed_ns = perf_counter_ns() - t0
        self.last_device_s = elapsed_ns * 1e-9
        return elapsed_ns

    def encode_batch(
        self,
        frames: Sequence[bytes],
        *,
        force_key: bool | Sequence[bool] = False,
        timed: bool = False,
    ) -> list:
        """Encode one frame per stream concurrently in fused hardware passes."""
        n = len(self.encoders)
        if len(frames) != n:
            raise ValueError(f"expected {n} frames, got {len(frames)}")

        tt = self._tt
        e0 = self.encoders[0]

        if self._mode in ("vp9", "av1", "single_pass"):
            if isinstance(force_key, bool):
                fks = [force_key] * n
            else:
                if len(force_key) != n:
                    raise ValueError(f"expected {n} force_key flags, got {len(force_key)}")
                fks = [bool(v) for v in force_key]

            if self._mode == "vp9" and self._homogeneous and (self._vp9_split_lf or self._vp9_no_lf):
                w_rt, b_rt = tt.RuntimeArgs(), tt.RuntimeArgs()
                lf_rt = tt.RuntimeArgs() if self._vp9_split_lf else None
                states, buf_lists = [], []
                for enc, frame, fk in zip(self.encoders, frames, fks):
                    st, tensors = enc._fill_program_rt(frame, force_key=fk, w_rt=w_rt, b_rt=b_rt, lf_rt=lf_rt)
                    states.append(st)
                    buf_lists.append(tensors)
                ct = e0._ct
                src_t = tt.KernelDescriptor.SourceType.SOURCE_CODE
                if self._vp9_split_lf:
                    w_kernels = [
                        tt.KernelDescriptor(kernel_source=e0.w_writer_src, source_type=src_t, core_ranges=self._vp9_c_grid, compile_time_args=ct, runtime_args=w_rt, config=tt.WriterConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.w_enc_reader_src, source_type=src_t, core_ranges=self._vp9_c_grid, compile_time_args=ct, runtime_args=w_rt, config=tt.ReaderConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.w_lf_reader_src, source_type=src_t, core_ranges=self._vp9_lf_grid, compile_time_args=ct, runtime_args=lf_rt, config=tt.ReaderConfigDescriptor()),
                    ]
                else:
                    w_kernels = [
                        tt.KernelDescriptor(kernel_source=e0.w_writer_src, source_type=src_t, core_ranges=self._vp9_w_grid, compile_time_args=ct, runtime_args=w_rt, config=tt.WriterConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.w_reader_src, source_type=src_t, core_ranges=self._vp9_w_grid, compile_time_args=ct, runtime_args=w_rt, config=tt.ReaderConfigDescriptor()),
                    ]
                desc = tt.ProgramDescriptor(
                    kernels=[
                        *w_kernels,
                        tt.KernelDescriptor(kernel_source=e0.b_writer_src, source_type=src_t, core_ranges=self._vp9_b_grid, compile_time_args=ct, runtime_args=b_rt, config=tt.WriterConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.b_reader_src, source_type=src_t, core_ranges=self._vp9_b_grid, compile_time_args=ct, runtime_args=b_rt, config=tt.ReaderConfigDescriptor()),
                        self._vp9_compute,
                    ],
                    cbs=self._vp9_cbs,
                )
                elapsed_ns = self._run_single_pass(_dedup_buffers(buf_lists), desc, timed=timed)
                return [enc._finish_program(st, elapsed_ns if timed else 0) for enc, st in zip(self.encoders, states)]

            if self._mode == "av1" and self._homogeneous:
                w_rt, ec_rt = tt.RuntimeArgs(), tt.RuntimeArgs()
                pb_r_rt, pb_w_rt = tt.RuntimeArgs(), tt.RuntimeArgs()
                states, buf_lists = [], []
                for enc, frame, fk in zip(self.encoders, frames, fks):
                    st, tensors = enc._fill_program_rt(
                        frame, force_key=fk, w_rt=w_rt, ec_rt=ec_rt, pb_r_rt=pb_r_rt, pb_w_rt=pb_w_rt
                    )
                    states.append(st)
                    buf_lists.append(tensors)
                ct = e0._ct
                src_t = tt.KernelDescriptor.SourceType.SOURCE_CODE
                p1_desc = tt.ProgramDescriptor(
                    kernels=[
                        tt.KernelDescriptor(kernel_source=e0.w_writer_src, source_type=src_t, core_ranges=self._av1_w_grid, compile_time_args=ct, runtime_args=w_rt, config=tt.WriterConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.w_reader_src, source_type=src_t, core_ranges=self._av1_w_grid, compile_time_args=ct, runtime_args=w_rt, config=tt.ReaderConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.ec_writer_src, source_type=src_t, core_ranges=self._av1_ec_grid, compile_time_args=ct, runtime_args=ec_rt, config=tt.WriterConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.ec_reader_src, source_type=src_t, core_ranges=self._av1_ec_grid, compile_time_args=ct, runtime_args=ec_rt, config=tt.ReaderConfigDescriptor()),
                        self._av1_compute,
                    ],
                    cbs=self._av1_cbs,
                )
                p2_desc = tt.ProgramDescriptor(
                    kernels=[
                        tt.KernelDescriptor(kernel_source=e0.pb_writer_src, source_type=src_t, core_ranges=self._av1_all_grid, compile_time_args=ct, runtime_args=pb_w_rt, config=tt.WriterConfigDescriptor()),
                        tt.KernelDescriptor(kernel_source=e0.pb_reader_src, source_type=src_t, core_ranges=self._av1_all_grid, compile_time_args=ct, runtime_args=pb_r_rt, config=tt.ReaderConfigDescriptor()),
                    ],
                    cbs=self._av1_pb_cbs,
                )
                merged_bufs = _dedup_buffers(buf_lists)
                elapsed_ns = self._run_two_pass(merged_bufs, p1_desc, merged_bufs, p2_desc, timed=timed)
                return [enc._finish_program(st, elapsed_ns if timed else 0) for enc, st in zip(self.encoders, states)]

            states, p1_items, p2_items = [], [], []
            for enc, frame, fk in zip(self.encoders, frames, fks):
                if isinstance(enc, AV1Encoder):
                    st, tensors, p1_desc, p2_desc = enc._prepare_programs(frame, force_key=fk)
                    states.append(st)
                    p1_items.append((tensors, p1_desc))
                    p2_items.append((tensors, p2_desc))
                else:
                    st, tensors, desc = enc._prepare_program(frame, force_key=fk)
                    states.append(st)
                    p1_items.append((tensors, desc))
            p1_bufs, p1_desc = merge_program_descriptors(tt, p1_items)
            if p2_items:
                p2_bufs, p2_desc = merge_program_descriptors(tt, p2_items)
                elapsed_ns = self._run_two_pass(p1_bufs, p1_desc, p2_bufs, p2_desc, timed=timed)
            else:
                elapsed_ns = self._run_single_pass(p1_bufs, p1_desc, timed=timed)
            return [enc._finish_program(st, elapsed_ns if timed else 0) for enc, st in zip(self.encoders, states)]

        if self._mode == "h264":
            raws = [enc._validate_frame(f) for enc, f in zip(self.encoders, frames)]
            try:
                if self._homogeneous:
                    er_rt, w_rt, db_rt = tt.RuntimeArgs(), tt.RuntimeArgs(), tt.RuntimeArgs()
                    states, p1_bufs_l, db_bufs_l = [], [], []
                    for enc, raw in zip(self.encoders, raws):
                        is_p = (enc._frame_idx % enc._gop) != 0
                        frame_num = (enc._frame_idx % enc._gop) % 16 if is_p else 0
                        idr_pic_id = enc._idr_count & 1
                        enc._upload_source(raw)
                        p1_bufs_l.append(enc._fill_pass1_rt(
                            enc._source, analyze=True, is_p=is_p, frame_num=frame_num,
                            idr_pic_id=idr_pic_id, er_args=er_rt, w_args=w_rt,
                        ))
                        db_bufs_l.append(enc._fill_deblock_rt(
                            is_p=is_p, frame_num=frame_num, idr_pic_id=idr_pic_id, db_args=db_rt,
                        ))
                        states.append((is_p, frame_num, idr_pic_id))
                    ct, db_ct = e0._ct, e0._db_ct
                    all_p = all(st[0] for st in states)
                    all_i = all(not st[0] for st in states)
                    r_src = e0._reader_p_src if all_p else (e0._reader_i_src if all_i else e0._reader_src)
                    w_src = e0._writer_p_src if all_p else (e0._writer_i_src if all_i else e0._writer_src)
                    p1_desc = tt.ProgramDescriptor(
                        kernels=[
                            e0._kernel(e0._entropy_reader_src, self._h264_e_grid, ct, er_rt, tt.ReaderConfigDescriptor()),
                            e0._kernel(e0._entropy_writer_src, self._h264_e_grid, ct, er_rt, tt.WriterConfigDescriptor()),
                            e0._kernel(r_src, self._h264_w_grid, ct, w_rt, tt.ReaderConfigDescriptor()),
                            e0._kernel(w_src, self._h264_w_grid, ct, w_rt, tt.WriterConfigDescriptor()),
                            self._h264_compute,
                        ],
                        semaphores=[],
                        cbs=self._h264_p1_cbs,
                    )
                    db_desc = tt.ProgramDescriptor(
                        kernels=[e0._kernel(e0._deblock_reader_src, self._h264_db_grid, db_ct, db_rt, tt.ReaderConfigDescriptor())],
                        semaphores=[],
                        cbs=self._h264_db_cbs,
                    )
                    p1_bufs, db_bufs = _dedup_buffers(p1_bufs_l), _dedup_buffers(db_bufs_l)
                else:
                    states, p1_items, db_items = [], [], []
                    for enc, raw in zip(self.encoders, raws):
                        st, p1, db = enc._prepare_frame(raw)
                        states.append(st)
                        p1_items.append(p1)
                        db_items.append(db)
                    p1_bufs, p1_desc = merge_program_descriptors(tt, p1_items)
                    db_bufs, db_desc = merge_program_descriptors(tt, db_items)

                t0 = perf_counter()
                tt.generic_op(p1_bufs, p1_desc)
                tt.generic_op(db_bufs, db_desc)
                tt.synchronize_device(self.device)
                dev_s = perf_counter() - t0
                self.last_device_s = dev_s
                return [enc._finish_frame(st, dev_s) for enc, st in zip(self.encoders, states)]
            except BaseException:
                for enc in self.encoders:
                    enc._failed = True
                raise

        # HEVC 2-pass (fused L1-to-L1 V+H deblock) or 3-pass fallback (Pass 1 + V + H)
        mvs = [enc._validate_frame(f) for enc, f in zip(self.encoders, frames)]
        try:
            if self._homogeneous:
                all_fused = all(enc._db_l1_sync for enc in self.encoders)
                e_rt, w_rt = tt.RuntimeArgs(), tt.RuntimeArgs()
                db_v_rt = tt.RuntimeArgs()
                db_h_rt = None if all_fused else tt.RuntimeArgs()
                states, p1_bufs_l, db_v_bufs_l, db_h_bufs_l = [], [], [], []
                for enc, mv in zip(self.encoders, mvs):
                    poc = enc._frame_idx % enc._gop
                    is_p = (poc != 0)
                    enc._upload_source(mv)
                    p1_bufs_l.append(enc._fill_pass1_rt(enc._source, analyze=True, is_p=is_p, poc=poc, e_rt=e_rt, w_rt=w_rt))
                    if all_fused:
                        db_v_bufs_l.append(enc._fill_deblock_rt(is_p=is_p, poc=poc, db_pass=2, db_rt=db_v_rt))
                    else:
                        db_v_bufs_l.append(enc._fill_deblock_rt(is_p=is_p, poc=poc, db_pass=0, db_rt=db_v_rt))
                        db_h_bufs_l.append(enc._fill_deblock_rt(is_p=is_p, poc=poc, db_pass=1, db_rt=db_h_rt))
                    states.append((is_p, poc))
                ct = e0._ct
                all_p = all(st[0] for st in states)
                all_i = all(not st[0] for st in states)
                r_src = e0._reader_p_src if all_p else (e0._reader_i_src if all_i else e0._reader_src)
                w_src = e0._writer_p_src if all_p else (e0._writer_i_src if all_i else e0._writer_src)
                p1_desc = tt.ProgramDescriptor(
                    kernels=[
                        e0._kernel(r_src, self._hevc_w_grid, ct, w_rt, tt.ReaderConfigDescriptor()),
                        e0._kernel(w_src, self._hevc_w_grid, ct, w_rt, tt.WriterConfigDescriptor()),
                        self._hevc_compute,
                        e0._kernel(e0._entropy_reader_src, self._hevc_e_grid, ct, e_rt, tt.ReaderConfigDescriptor()),
                        e0._kernel(e0._entropy_writer_src, self._hevc_e_grid, ct, e_rt, tt.WriterConfigDescriptor()),
                    ],
                    semaphores=[],
                    cbs=self._hevc_p1_cbs,
                )
                db_v_desc = tt.ProgramDescriptor(
                    kernels=[e0._kernel(e0._deblock_reader_src, self._hevc_db_grid, ct, db_v_rt, tt.ReaderConfigDescriptor())],
                    semaphores=[],
                    cbs=self._hevc_db_cbs,
                )
                db_h_desc = None if all_fused else tt.ProgramDescriptor(
                    kernels=[e0._kernel(e0._deblock_reader_src, self._hevc_db_grid, ct, db_h_rt, tt.ReaderConfigDescriptor())],
                    semaphores=[],
                    cbs=self._hevc_db_cbs,
                )
                p1_bufs = _dedup_buffers(p1_bufs_l)
                db_v_bufs = _dedup_buffers(db_v_bufs_l)
                db_h_bufs = None if all_fused else _dedup_buffers(db_h_bufs_l)
            else:
                states, p1_items, db_v_items, db_h_items = [], [], [], []
                for enc, mv in zip(self.encoders, mvs):
                    st, p1, db_v, db_h = enc._prepare_frame(mv)
                    states.append(st)
                    p1_items.append(p1)
                    db_v_items.append(db_v)
                    if db_h is not None:
                        db_h_items.append(db_h)
                p1_bufs, p1_desc = merge_program_descriptors(tt, p1_items)
                db_v_bufs, db_v_desc = merge_program_descriptors(tt, db_v_items)
                if db_h_items:
                    db_h_bufs, db_h_desc = merge_program_descriptors(tt, db_h_items)
                else:
                    db_h_bufs, db_h_desc = None, None

            if all(enc._can_fuse_deblock for enc in self.encoders):
                t0 = perf_counter()
                tt.generic_op(p1_bufs, p1_desc)
                tt.generic_op(db_v_bufs, db_v_desc)
                if db_h_desc is not None:
                    tt.generic_op(db_h_bufs, db_h_desc)
                tt.synchronize_device(self.device)
                dev_s = perf_counter() - t0
                self.last_device_s = dev_s
                out = []
                for enc, (is_p, poc) in zip(self.encoders, states):
                    size, level, next_qp, used_qp, debt, s_dev = enc._check_pass1(is_p, poc, dev_s)
                    out.append(enc._finalize_frame(is_p, poc, size, level, next_qp, used_qp, debt, s_dev, 0.0))
                return out

            t0 = perf_counter()
            tt.generic_op(p1_bufs, p1_desc)
            tt.synchronize_device(self.device)
            p1_s = perf_counter() - t0
            checked = [
                enc._check_pass1(is_p, poc, p1_s)
                for enc, (is_p, poc) in zip(self.encoders, states)
            ]
            t_db = perf_counter()
            tt.generic_op(db_v_bufs, db_v_desc)
            if db_h_desc is not None:
                tt.generic_op(db_h_bufs, db_h_desc)
            tt.synchronize_device(self.device)
            db_s = perf_counter() - t_db
            self.last_device_s = p1_s + db_s
            return [
                enc._finalize_frame(is_p, poc, size, level, next_qp, used_qp, debt, s_dev, db_s)
                for enc, (is_p, poc), (size, level, next_qp, used_qp, debt, s_dev)
                in zip(self.encoders, states, checked)
            ]
        except BaseException:
            for enc in self.encoders:
                enc._failed = True
            raise

    def close(self) -> None:
        if self._owns_encoders:
            for enc in self.encoders:
                enc.close()
        self.encoders = []

    def __enter__(self) -> MultiStreamEncoder:
        return self

    def __exit__(self, *_) -> None:
        self.close()
