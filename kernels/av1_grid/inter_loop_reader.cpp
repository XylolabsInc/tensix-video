// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"

// AV1_FILTER_TYPES
// AV1_FILTER_JOB
// AV1_DEVICE_WAIT

using namespace av1_loop_job;

namespace {
struct RefSlotMeta {
    uint32_t width, height, stride, rows, valid, bytes, pad0, pad1;
};
constexpr uint32_t filters_arg = get_compile_time_arg_val(0);
constexpr uint32_t meta_arg = get_compile_time_arg_val(1);
constexpr uint32_t refs_arg = get_compile_time_arg_val(2);
constexpr uint32_t dram_a_arg = get_compile_time_arg_val(3);
constexpr uint32_t dram_b_arg = get_compile_time_arg_val(4);
constexpr uint32_t dram_c_arg = get_compile_time_arg_val(5);
constexpr uint32_t sync_arg = get_compile_time_arg_val(6);
constexpr uint32_t out_arg = get_compile_time_arg_val(7);

static inline void pack_counts(uint32_t dst[10], const Av1LoopCounts& c) {
    for (uint32_t i = 0; i < 4; ++i) dst[i] = c.deblock_samples[i];
    dst[4] = c.cdef_blocks;
    dst[5] = c.cdef_skips;
    dst[6] = c.wiener_units;
    dst[7] = c.sgr_units;
    dst[8] = c.none_units;
    dst[9] = c.boundaries;
}

static inline void add_counts(Av1LoopCounts& dst, const uint32_t src[10]) {
    for (uint32_t i = 0; i < 4; ++i) dst.deblock_samples[i] += src[i];
    dst.cdef_blocks += src[4];
    dst.cdef_skips += src[5];
    dst.wiener_units += src[6];
    dst.sgr_units += src[7];
    dst.none_units += src[8];
    dst.boundaries += src[9];
}
}

void kernel_main() {
    const auto input = TensorAccessor(TensorAccessorArgs<8>(), get_arg_val<uint32_t>(0), page_bytes);
    const auto filters_dram = TensorAccessor(TensorAccessorArgs<filters_arg>(), get_arg_val<uint32_t>(1), page_bytes);
    const auto meta_dram = TensorAccessor(TensorAccessorArgs<meta_arg>(), get_arg_val<uint32_t>(2), page_bytes);
    const auto refs_dram = TensorAccessor(TensorAccessorArgs<refs_arg>(), get_arg_val<uint32_t>(3), page_bytes);
    const auto dram_a = TensorAccessor(TensorAccessorArgs<dram_a_arg>(), get_arg_val<uint32_t>(4), page_bytes);
    const auto dram_b = TensorAccessor(TensorAccessorArgs<dram_b_arg>(), get_arg_val<uint32_t>(5), page_bytes);
    const auto dram_c = TensorAccessor(TensorAccessorArgs<dram_c_arg>(), get_arg_val<uint32_t>(6), page_bytes);
    const auto loop_sync = TensorAccessor(TensorAccessorArgs<sync_arg>(), get_arg_val<uint32_t>(7), page_bytes);
    const auto output = TensorAccessor(TensorAccessorArgs<out_arg>(), get_arg_val<uint32_t>(8), page_bytes);

    const uint32_t slot_pages = get_arg_val<uint32_t>(9);
    const uint32_t budget = get_arg_val<uint32_t>(10);
    const uint32_t frame_index = get_arg_val<uint32_t>(11);
    const uint32_t rank = get_arg_val<uint32_t>(12);
    const uint32_t n_loop = get_arg_val<uint32_t>(13);
    const uint32_t max_loop_workers = get_arg_val<uint32_t>(14);

    av1_wait::control_address() = 0;
    const bool control_reserved = av1_wait::reserve(control_cb, 1, budget);
    const auto abort_startup = [&](Av1Status status) {
        if (control_reserved) av1_wait::publish_control(control_cb, 1, av1_wait::aborted);
        if (rank == 0) av1_wait::report_status(output, signature, status, budget);
    };
    if (!slot_pages || slot_pages > picture_pages || !n_loop || n_loop > max_loop_workers || rank >= n_loop)
        return abort_startup(AV1_CAPACITY);
    if (!control_reserved || !av1_wait::reserve(deblock_cb, slot_pages, budget) ||
        !av1_wait::reserve(cdef_cb, slot_pages, budget) ||
        !av1_wait::reserve(reference_cb, slot_pages, budget) ||
        !av1_wait::reserve(display_cb, slot_pages, budget) ||
        !av1_wait::reserve(metadata_cb, metadata_pages, budget) ||
        !av1_wait::reserve(scratch_cb, scratch_pages, budget) ||
        !av1_wait::reserve(ref_meta_cb, 1, budget) ||
        !av1_wait::reserve(sync_cb, 1, budget)) return abort_startup(AV1_TIMEOUT);

    const uint32_t control = get_write_ptr(control_cb), deblocked = get_write_ptr(deblock_cb);
    const uint32_t cdef = get_write_ptr(cdef_cb), reference = get_write_ptr(reference_cb);
    const uint32_t display = get_write_ptr(display_cb), metadata = get_write_ptr(metadata_cb);
    const uint32_t scratch = get_write_ptr(scratch_cb), meta_l1 = get_write_ptr(ref_meta_cb);
    const uint32_t sync_buf = get_write_ptr(sync_cb);

    noc_async_read_page(0, input, control);
    for (uint32_t i = 0; i < metadata_pages; ++i)
        noc_async_read_page(i, filters_dram, metadata + i * page_bytes);
    if (rank == 0) noc_async_read_page(0, meta_dram, meta_l1);
    if (!av1_wait::reads_done(budget)) return abort_startup(AV1_TIMEOUT);

    auto* head = reinterpret_cast<uint32_t*>(control);
    const auto& info = *reinterpret_cast<const Av1FilterFrame*>(metadata);
    const bool apply_grain = info.frame.show && info.frame.grain.apply;
    const Av1PictureLayout layout = {head[5], head[6]};
    const uint32_t bytes = filter_picture_bytes(layout, info.monochrome);
    const uint32_t used = (bytes + page_bytes - 1) / page_bytes;
    if ((head[0] != 0x32564150 && head[0] != 0x34564150) || head[1] || head[2] != 1 || used > slot_pages ||
        !layout.stride || !layout.rows || layout.stride > AV1_FILTER_SIDE || layout.rows > AV1_FILTER_SIDE)
        return abort_startup(AV1_INVALID);
    if (info.frame.upscaled_width != info.frame.width) return abort_startup(AV1_UNSUPPORTED);
    for (uint32_t i = 0; i < used; ++i) noc_async_read_page(1 + i, input, deblocked + i * page_bytes);
    if (!av1_wait::reads_done(budget)) return abort_startup(AV1_TIMEOUT);

    av1_zero(head, page_bytes);
    auto& job = *reinterpret_cast<Control*>(control);
    job.deblocked = deblocked;
    job.cdef = cdef;
    job.reference = reference;
    job.display = display;
    job.metadata = metadata;
    job.scratch = scratch;
    job.stack_top = scratch + scratch_pages * page_bytes;
    job.budget = budget;
    job.rank = rank;
    job.n_loop = n_loop;
    job.layout = layout;
    constexpr uint32_t stack_pattern = 0x846feedb;
    auto* stack = reinterpret_cast<volatile uint32_t*>(job.stack_top - stack_bytes);
    for (uint32_t i = 0; i < stack_bytes / 4; ++i) stack[i] = stack_pattern;

    av1_wait::publish_control(control_cb, 1, control);

    const auto timeout = [&] {
        av1_wait::publish(job.cancelled, 1);
        if (rank == 0) av1_wait::report_status(output, signature, AV1_TIMEOUT, budget);
    };
    const auto run_stage = [&](uint32_t stage) -> bool {
        av1_wait::publish(job.go_stage, stage);
        return av1_wait::until(av1_wait::cycles64(), budget, [&] { return job.done_stage >= stage; });
    };
    const uint32_t tag_base = AV1_LOOP_TAG_BASE + frame_index * 16;
    uint32_t cycles[4] = {};

    const auto barrier = [&](uint32_t stage, bool final_reduce, Av1LoopCounts* out_counts,
                             uint32_t* out_max_cycles, uint32_t* out_max_stack,
                             uint32_t my_stack) -> bool {
        const uint32_t tag = tag_base + stage;
        auto* ls = reinterpret_cast<Av1LoopSync*>(sync_buf);
        ls->tag = tag;
        ls->status = AV1_OK;
        for (uint32_t i = 0; i < 4; ++i) ls->cycles[i] = cycles[i];
        ls->stack_used = my_stack;
        ls->pad = 0;
        if (final_reduce) pack_counts(ls->counts, job.counts);
        av1_wait::fence();
        noc_async_write_page(rank, loop_sync, sync_buf);
        if (!av1_wait::writes_done(budget)) return false;

        const uint64_t t0 = av1_wait::cycles64();
        auto* peer = reinterpret_cast<const volatile Av1LoopSync*>(sync_buf);
        for (uint32_t k = 0; k < n_loop; ++k) {
            if (k == rank) continue;
            bool ok = false;
            do {
                noc_async_read_page(k, loop_sync, sync_buf);
                if (!av1_wait::reads_done(budget)) return false;
                if (peer->tag >= tag) { ok = true; break; }
                for (volatile uint32_t d = 0; d < 64; ++d) {}
            } while (av1_wait::cycles64() - t0 < budget);
            if (!ok) return false;
            if (final_reduce && rank == 0) {
                const auto* pc = reinterpret_cast<const Av1LoopSync*>(sync_buf);
                add_counts(*out_counts, pc->counts);
                for (uint32_t i = 0; i < 4; ++i)
                    if (pc->cycles[i] > out_max_cycles[i]) out_max_cycles[i] = pc->cycles[i];
                if (pc->stack_used > *out_max_stack) *out_max_stack = pc->stack_used;
            }
        }
        return true;
    };

    const uint32_t planes = info.monochrome ? 1u : 3u;
    const bool has_deblock = (info.frame.lf.level[0] || info.frame.lf.level[1]);
    uint32_t stamp = av1_wait::cycles();

    /* Stage 1 & 2: Deblock */
    if (n_loop == 1) {
        if (!run_stage(1)) return timeout();
        cycles[0] = av1_wait::cycles() - stamp;
        stamp = av1_wait::cycles();
        if (!run_stage(3)) return timeout();
        cycles[1] = av1_wait::cycles() - stamp;
        stamp = av1_wait::cycles();
        if (!run_stage(4)) return timeout();
        cycles[2] = av1_wait::cycles() - stamp;
    } else {
        if (has_deblock) {
            /* Sub-pass 1: Vertical deblock (8-row strips) */
            if (!run_stage(1)) return timeout();
            const uint32_t total_strips = layout.rows / 8u;
            for (uint32_t strip = rank; strip < total_strips; strip += n_loop) {
                for (uint32_t p = 0; p < planes; ++p) {
                    const uint32_t sub = p != 0, stride = layout.stride >> sub;
                    const uint32_t off = filter_plane_offset(layout, p) + (strip * (8u >> sub)) * stride;
                    const uint32_t nb = (8u >> sub) * stride;
                    av1_wait::write_dram_bytes(dram_a, 0, off, deblocked + off, nb);
                }
            }
            if (!av1_wait::writes_done(budget)) return timeout();
            if (!barrier(1, false, nullptr, nullptr, nullptr, 0)) return timeout();
            for (uint32_t i = 0; i < used; ++i) noc_async_read_page(i, dram_a, deblocked + i * page_bytes);
            if (!av1_wait::reads_done(budget)) return timeout();

            /* Sub-pass 2: Horizontal deblock (64B-aligned column chunks) */
            if (!run_stage(2)) return timeout();
            uint32_t task = 0;
            for (uint32_t p = 0; p < planes; ++p) {
                const uint32_t sub = p != 0, stride = layout.stride >> sub, prows = layout.rows >> sub;
                /* Transfer whole chroma planes when the stride is an odd multiple of 32 bytes. */
                const uint32_t chunk_w = stride % 64u == 0 ? 64u : stride;
                const uint32_t chunks = stride / chunk_w;
                const uint32_t base = filter_plane_offset(layout, p);
                for (uint32_t ch = 0; ch < chunks; ++ch) {
                    if (task++ % n_loop != rank) continue;
                    if (chunk_w == stride) {
                        av1_wait::write_dram_bytes(dram_b, 0, base, deblocked + base, prows * stride);
                    } else {
                        for (uint32_t r = 0; r < prows; ++r) {
                            const uint32_t off = base + r * stride + ch * chunk_w;
                            av1_wait::write_dram_bytes(dram_b, 0, off, deblocked + off, chunk_w);
                        }
                    }
                }
            }
            if (!av1_wait::writes_done(budget)) return timeout();
            if (!barrier(2, false, nullptr, nullptr, nullptr, 0)) return timeout();
            for (uint32_t i = 0; i < used; ++i) noc_async_read_page(i, dram_b, deblocked + i * page_bytes);
            if (!av1_wait::reads_done(budget)) return timeout();
        }
        cycles[0] = av1_wait::cycles() - stamp;
        stamp = av1_wait::cycles();

        /* Stage 3: CDEF (8-row strips across all active cores) */
        if (!run_stage(3)) return timeout();
        {
            const uint32_t total_strips = layout.rows / 8u;
            for (uint32_t strip = rank; strip < total_strips; strip += n_loop) {
                for (uint32_t p = 0; p < planes; ++p) {
                    const uint32_t sub = p != 0, stride = layout.stride >> sub;
                    const uint32_t off = filter_plane_offset(layout, p) + (strip * (8u >> sub)) * stride;
                    const uint32_t nb = (8u >> sub) * stride;
                    av1_wait::write_dram_bytes(dram_c, 0, off, cdef + off, nb);
                }
            }
            if (!av1_wait::writes_done(budget)) return timeout();
            if (!barrier(3, false, nullptr, nullptr, nullptr, 0)) return timeout();
            for (uint32_t i = 0; i < used; ++i) noc_async_read_page(i, dram_c, cdef + i * page_bytes);
            if (!av1_wait::reads_done(budget)) return timeout();
        }
        cycles[1] = av1_wait::cycles() - stamp;
        stamp = av1_wait::cycles();

        /* Stage 4: Loop Restoration (horizontal bands across all active cores, direct to output pages 1..used) */
        if (!run_stage(4)) return timeout();
        {
            uint32_t task = 0;
            const Av1Frame& frame = info.frame;
            for (uint32_t p = 0; p < planes; ++p) {
                const uint32_t sub = p != 0, stride = layout.stride >> sub, prows = layout.rows >> sub;
                const uint32_t base = filter_plane_offset(layout, p);
                if (!frame.lr_type[p]) {
                    const uint32_t step = 8u >> sub;
                    for (uint32_t y = 0; y < prows; y += step) {
                        if (task++ % n_loop != rank) continue;
                        av1_wait::write_dram_bytes(output, 1, base + y * stride,
                                                   reference + base + y * stride, step * stride);
                    }
                    continue;
                }
                const uint32_t height = (frame.height + sub) >> sub;
                const uint32_t unit = frame.lr_size[p], distance = 64u >> sub, offset = 8u >> sub;
                const uint32_t urows = av1_max(1, (height + unit / 2) / unit);
                for (uint32_t r = 0; r < urows; ++r) {
                    const uint32_t y0 = r ? r * unit - offset : 0;
                    const uint32_t y1 = r + 1 == urows ? height : (r + 1) * unit - offset;
                    uint32_t y = y0;
                    while (y < y1) {
                        const uint32_t stripe = (y + offset) / distance;
                        const int first = static_cast<int>(stripe * distance) - static_cast<int>(offset);
                        const int last = first + static_cast<int>(distance) - 1;
                        const uint32_t end = av1_min(y1, static_cast<uint32_t>(last + 1));
                        for (; y < end; y += 8u) {
                            const uint32_t h = av1_min(8u, end - y);
                            const bool is_last = (r + 1 == urows) && (y + h == height);
                            if (task++ % n_loop == rank) {
                                const uint32_t wrows = is_last ? (prows - y) : h;
                                av1_wait::write_dram_bytes(output, 1, base + y * stride,
                                                           reference + base + y * stride, wrows * stride);
                            }
                            if (h < 8u) { y = end; break; }
                        }
                    }
                }
            }
            if (!av1_wait::writes_done(budget)) return timeout();
        }
        cycles[2] = av1_wait::cycles() - stamp;
    }

    uint32_t untouched = 0;
    while (untouched < stack_bytes / 4 && stack[untouched] == stack_pattern) ++untouched;
    const uint32_t my_stack = stack_bytes - 4 * untouched;

    Av1LoopCounts total_counts = job.counts;
    uint32_t max_cycles[4] = {cycles[0], cycles[1], cycles[2], 0};
    uint32_t max_stack = my_stack;

    if (n_loop > 1) {
        if (!barrier(4, true, &total_counts, max_cycles, &max_stack, my_stack)) return timeout();
        if (rank > 0) {
            if (!run_stage(5)) return timeout();
            return;
        }
        /* Rank 0 reads assembled restored picture only if needed for ref refresh or film grain. */
        if (info.frame.refresh || apply_grain) {
            for (uint32_t i = 0; i < used; ++i)
                noc_async_read_page(1 + i, output, reference + i * page_bytes);
            if (!av1_wait::reads_done(budget)) return timeout();
        }
    }

    /* Update device DRAM reference frame slots directly from L1 reference_cb */
    av1_wait::fence();
    auto* meta = reinterpret_cast<RefSlotMeta*>(meta_l1);
    const uint32_t refresh = info.frame.refresh;
    if (refresh) {
        for (uint32_t slot = 0; slot < 8; ++slot) {
            if (!(refresh & (1u << slot))) continue;
            meta[slot].width = info.frame.upscaled_width;
            meta[slot].height = info.frame.height;
            meta[slot].stride = layout.stride;
            meta[slot].rows = layout.rows;
            meta[slot].valid = 1;
            meta[slot].bytes = bytes;
            for (uint32_t i = 0; i < used; ++i)
                noc_async_write_page(slot * slot_pages + i, refs_dram, reference + i * page_bytes);
        }
        av1_wait::fence();
        noc_async_write_page(0, meta_dram, meta_l1);
    }
    if (n_loop == 1 && !apply_grain) {
        for (uint32_t i = 0; i < used; ++i)
            noc_async_write_page(1 + i, output, reference + i * page_bytes);
    }
    if (!av1_wait::writes_done(budget)) return timeout();

    stamp = av1_wait::cycles();
    if (!run_stage(5)) return timeout();
    if (job.status != AV1_OK) {
        av1_wait::report_status(output, signature, job.status, budget);
        return;
    }
    if (apply_grain) {
        max_cycles[3] = av1_wait::cycles() - stamp;
        for (uint32_t i = 0; i < used; ++i)
            noc_async_write_page(1 + i, output, display + i * page_bytes);
        if (!av1_wait::writes_done(budget)) return timeout();
        untouched = 0;
        while (untouched < stack_bytes / 4 && stack[untouched] == stack_pattern) ++untouched;
        const uint32_t s5 = stack_bytes - 4 * untouched;
        if (s5 > max_stack) max_stack = s5;
    }

    head[0] = signature;
    head[1] = (max_stack < stack_bytes) ? AV1_OK : AV1_CAPACITY;
    head[2] = info.frame.upscaled_width;
    head[3] = info.frame.height;
    head[4] = layout.stride;
    head[5] = layout.rows;
    head[6] = info.monochrome;
    head[7] = apply_grain;
    head[8] = (4 * slot_pages + metadata_pages + 4 + scratch_pages) * page_bytes;
    head[9] = used;
    for (uint32_t i = 0; i < 4; ++i) {
        head[10 + i] = max_cycles[i];
        head[14 + i] = total_counts.deblock_samples[i];
    }
    head[18] = total_counts.cdef_blocks;
    head[19] = total_counts.cdef_skips;
    head[20] = total_counts.wiener_units;
    head[21] = total_counts.sgr_units;
    head[22] = total_counts.none_units;
    head[23] = total_counts.boundaries;
    head[24] = max_stack;
    head[25] = n_loop;
    av1_wait::fence();
    noc_async_write_page(0, output, control);
    if (!av1_wait::writes_done(budget)) return timeout();
}
