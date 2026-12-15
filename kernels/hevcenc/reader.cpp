// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "tile_math.hpp"

namespace {
using namespace hevcenc;

constexpr unsigned ref_pad = dma_alignment;
constexpr unsigned strip_y_max_stride = max_width + 2 * ref_pad;      // 2048 B @ 1080p
constexpr unsigned strip_uv_max_stride = max_width / 2 + 2 * ref_pad; // 1088 B @ 1080p

struct alignas(dma_alignment) WorkerScratch {
    CtuPixels pixels;
    CtuNeighbors nb;
    alignas(dma_alignment) uint8_t src_y[16 * max_width];
    alignas(dma_alignment) uint8_t src_u[8 * (max_width / 2)];
    alignas(dma_alignment) uint8_t src_v[8 * (max_width / 2)];
    alignas(dma_alignment) uint8_t ref_y[56 * strip_y_max_stride];
    alignas(dma_alignment) uint8_t ref_u[28 * strip_uv_max_stride];
    alignas(dma_alignment) uint8_t ref_v[28 * strip_uv_max_stride];
    alignas(dma_alignment) Edges above_buf;
    alignas(dma_alignment) Edges above_right_buf;
    alignas(dma_alignment) MotionInfo above_mv_buf;
    alignas(dma_alignment) MotionInfo above_right_mv_buf;
    alignas(dma_alignment) uint32_t ready[dma_alignment / sizeof(uint32_t)];
    alignas(dma_alignment) RateControlState rc;
};
static_assert(sizeof(WorkerScratch) <= 245760);

template<class Access>
void load_row_source_strip(const Access &src, const Picture &p, unsigned y, WorkerScratch &ws) {
    uint8_t *dsts[3] = {ws.src_y, ws.src_u, ws.src_v};
    for (unsigned plane = 0; plane < 3; ++plane) {
        const unsigned span = p.span(plane);
        const unsigned vw = p.visible_width(plane);
        const unsigned vh = p.visible_height(plane);
        const unsigned stride = p.stride(plane);
        const unsigned base_off = p.offset(plane);
        uint8_t *dst = dsts[plane];
        unsigned prev_sy = ~0u;
        for (unsigned r = 0; r < span; ++r) {
            const unsigned sy = unsigned(minimum(int(y * span + r), int(vh) - 1));
            uint8_t *row_dst = dst + r * stride;
            if (sy == prev_sy) {
                noc_async_read_barrier();
                invalidate_l1_cache();
                const uint8_t *prev = dst + (r - 1) * stride;
                for (unsigned c = 0; c < stride; ++c) row_dst[c] = prev[c];
            } else {
                for (unsigned col = 0; col < stride; col += dma_alignment)
                    read_bytes(src, base_off + sy * stride + col, row_dst + col, dma_alignment);
                prev_sy = sy;
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const unsigned ctu_w = p.ctu_width(plane);
        if (vw < ctu_w) {
            for (unsigned r = 0; r < span; ++r) {
                uint8_t *row_dst = dst + r * stride;
                const uint8_t edge = row_dst[vw - 1];
                for (unsigned c = vw; c < ctu_w; ++c) row_dst[c] = edge;
            }
        }
    }
}

inline void copy_ctu_source_from_strip(const Picture &p, unsigned x, WorkerScratch &ws) {
    const unsigned sy = p.stride(0), su = p.stride(1), sv = p.stride(2);
    const uint8_t *sry = ws.src_y + x * 16;
    for (unsigned i = 0; i < 16; ++i) {
        const auto *sr = reinterpret_cast<const uint32_t *>(sry + i * sy);
        auto *dr = reinterpret_cast<uint32_t *>(ws.pixels.source + i * 16);
        dr[0] = sr[0]; dr[1] = sr[1]; dr[2] = sr[2]; dr[3] = sr[3];
    }
    const uint8_t *sru = ws.src_u + x * 8;
    const uint8_t *srv = ws.src_v + x * 8;
    for (unsigned i = 0; i < 8; ++i) {
        const auto *ru = reinterpret_cast<const uint32_t *>(sru + i * su);
        const auto *rv = reinterpret_cast<const uint32_t *>(srv + i * sv);
        auto *du = reinterpret_cast<uint32_t *>(ws.pixels.source + 256 + i * 8);
        auto *dv = reinterpret_cast<uint32_t *>(ws.pixels.source + 320 + i * 8);
        du[0] = ru[0]; du[1] = ru[1];
        dv[0] = rv[0]; dv[1] = rv[1];
    }
}

template<class Access>
void load_ref_plane_strip(const Access &ref, const Picture &p, unsigned plane,
                          int oy, unsigned win_h, unsigned lpad, unsigned rpad,
                          uint8_t *dst, unsigned dst_stride) {
    const int pw = int(p.ctu_width(plane)), ph = int(p.ctu_height(plane));
    const unsigned dram_stride = p.ctu_stride(plane), base_off = p.ctu_offset(plane);
    // Batch unique DRAM row reads for this plane behind a single read barrier.
    int prev_sy = -1;
    for (unsigned r = 0; r < win_h; ++r) {
        const int sy = clamp_int(oy + int(r), 0, ph - 1);
        if (sy != prev_sy) {
            uint8_t *row_dst = dst + r * dst_stride + ref_pad;
            for (unsigned col = 0; col < dram_stride; col += dma_alignment)
                read_bytes(ref, base_off + unsigned(sy) * dram_stride + col, row_dst + col, dma_alignment);
            prev_sy = sy;
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    prev_sy = -1;
    for (unsigned r = 0; r < win_h; ++r) {
        const int sy = clamp_int(oy + int(r), 0, ph - 1);
        uint8_t *row_dst = dst + r * dst_stride;
        if (sy == prev_sy) {
            const uint8_t *prev = dst + (r - 1) * dst_stride;
            for (unsigned c = ref_pad - lpad; c < ref_pad + unsigned(pw) + rpad; ++c)
                row_dst[c] = prev[c];
        } else {
            const uint8_t lval = row_dst[ref_pad];
            for (unsigned k = 1; k <= lpad; ++k) row_dst[ref_pad - k] = lval;
            const uint8_t rval = row_dst[ref_pad + unsigned(pw) - 1];
            for (unsigned k = 0; k < rpad; ++k) row_dst[ref_pad + unsigned(pw) + k] = rval;
            prev_sy = sy;
        }
    }
}

template<class Access>
void load_row_ref_strip(const Access &ref, const Picture &p, unsigned y,
                        WorkerScratch &ws, unsigned &ry_stride, unsigned &ruv_stride) {
    ry_stride = p.ctu_stride(0) + 2 * ref_pad;
    ruv_stride = p.ctu_stride(1) + 2 * ref_pad;
    load_ref_plane_strip(ref, p, 0, int(y) * 16 - 20, 56, 20, 24, ws.ref_y, ry_stride);
    load_ref_plane_strip(ref, p, 1, int(y) * 8 - 10, 28, 10, 12, ws.ref_u, ruv_stride);
    load_ref_plane_strip(ref, p, 2, int(y) * 8 - 10, 28, 10, 12, ws.ref_v, ruv_stride);
}
}  // namespace

extern "C" void hevcenc_thread() {
    Picture p = picture_args();
    const auto source = dram(stream_buffer);
    const auto slots = dram(record_buffer);
    const auto ref = dram(ref_buffer);
    const auto rc_buf = dram(rc_buffer);
    const uint32_t start_wall = wall_units(), budget = arg(wait_unit);
    cb_reserve_back(scratch_cb, 1);
    auto &ws = *reinterpret_cast<WorkerScratch *>(aligned_slot(get_write_ptr(scratch_cb)));
    read_bytes(rc_buf, 0, &ws.rc, sizeof(ws.rc));
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = ws.rc.next_qp;

    TileMath math;
    const unsigned row0 = arg(slice_row0), row1 = arg(slice_row1);
    bool aborted = false;

    for (unsigned y = row0 + arg(worker_id); y < row1 && !aborted; y += arg(worker_count)) {
        // Cache the CTU row source strip and reference search band once per row.
        load_row_source_strip(source, p, y, ws);
        unsigned ry_stride = 0, ruv_stride = 0;
        if (p.is_p)
            load_row_ref_strip(ref, p, y, ws, ry_stride, ruv_stride);

        uint8_t prev_above_tl_y = 128, prev_above_tl_u = 128, prev_above_tl_v = 128;
        uint8_t left_y[16]{}, left_u[8]{}, left_v[8]{};
        uint8_t left_luma_mode[2] = {mode_dc, mode_dc};
        MotionInfo left_mv{}, prev_above_mv{};

        for (unsigned x = 0; x < p.cols(); ++x) {
            ws.nb.has_left = (x > 0);
            ws.nb.has_above = (y > row0);
            ws.nb.has_above_right = (y > row0 && x + 1 < p.cols());
            ws.nb.has_above_left = (x > 0 && y > row0);
            ws.nb.left_luma_mode[0] = (x > 0) ? left_luma_mode[0] : mode_dc;
            ws.nb.left_luma_mode[1] = (x > 0) ? left_luma_mode[1] : mode_dc;
            ws.nb.mv_a1 = left_mv;
            ws.nb.mv_b1 = MotionInfo{};
            ws.nb.mv_b0 = MotionInfo{};
            ws.nb.mv_b2 = MotionInfo{};

            if (ws.nb.has_left) {
                for (int i = 0; i < 16; ++i) ws.nb.left_y[i] = left_y[i];
                for (int i = 0; i < 8; ++i) { ws.nb.left_u[i] = left_u[i]; ws.nb.left_v[i] = left_v[i]; }
            }

            if (y > row0) {
                const unsigned prev_row = (y - 1) * p.cols();
                const unsigned dep = prev_row + x + (x + 1 < p.cols() ? 1u : 0u);
                if (!wait_record(slots, dep, p.tag, ws.ready, start_wall, budget)) {
                    cb_reserve_back(record_cb, 1);
                    auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
                    *reinterpret_cast<volatile uint32_t *>(&slot.ready) = ready_abort;
                    asm volatile("fence" ::: "memory");
                    cb_push_back(record_cb, 1);
                    aborted = true;
                    break;
                }
                read_bytes(slots, (prev_row + x) * slot_size + dma_alignment, &ws.above_buf, dma_alignment);
                if (ws.nb.has_above_right)
                    read_bytes(slots, (prev_row + x + 1) * slot_size + dma_alignment, &ws.above_right_buf, dma_alignment);
                if (p.is_p) {
                    read_bytes(slots, (prev_row + x) * slot_size + 2 * dma_alignment, &ws.above_mv_buf, dma_alignment);
                    if (ws.nb.has_above_right)
                        read_bytes(slots, (prev_row + x + 1) * slot_size + 2 * dma_alignment, &ws.above_right_mv_buf, dma_alignment);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                for (int i = 0; i < 16; ++i) ws.nb.above_y[i] = ws.above_buf.y[i];
                for (int i = 0; i < 8; ++i) {
                    ws.nb.above_u[i] = ws.above_buf.u[i];
                    ws.nb.above_v[i] = ws.above_buf.v[i];
                }
                if (ws.nb.has_above_right) {
                    for (int i = 0; i < 16; ++i) ws.nb.above_right_y[i] = ws.above_right_buf.y[i];
                    for (int i = 0; i < 8; ++i) {
                        ws.nb.above_right_u[i] = ws.above_right_buf.u[i];
                        ws.nb.above_right_v[i] = ws.above_right_buf.v[i];
                    }
                }
                if (ws.nb.has_above_left) {
                    ws.nb.tl_y = prev_above_tl_y;
                    ws.nb.tl_u = prev_above_tl_u;
                    ws.nb.tl_v = prev_above_tl_v;
                }
                prev_above_tl_y = ws.above_buf.y[15];
                prev_above_tl_u = ws.above_buf.u[7];
                prev_above_tl_v = ws.above_buf.v[7];

                if (p.is_p) {
                    ws.nb.mv_b1 = ws.above_mv_buf;
                    if (ws.nb.has_above_right) ws.nb.mv_b0 = ws.above_right_mv_buf;
                    if (ws.nb.has_above_left) ws.nb.mv_b2 = prev_above_mv;
                    prev_above_mv = ws.above_mv_buf;
                }
            }

            copy_ctu_source_from_strip(p, x, ws);

            cb_reserve_back(record_cb, 1);
            auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
            *reinterpret_cast<volatile uint32_t *>(&slot.ready) = 0;
            asm volatile("fence" ::: "memory");
            if (!p.is_p) {
                analyze_ctu_i(ws.pixels, slot.record, ws.nb, int(p.qp), math);
            } else {
                const RefView rv{
                    ws.ref_y + 20 * ry_stride + ref_pad + x * 16,
                    ws.ref_u + 10 * ruv_stride + ref_pad + x * 8,
                    ws.ref_v + 10 * ruv_stride + ref_pad + x * 8,
                    int(ry_stride),
                    int(ruv_stride),
                };
                analyze_ctu_p(ws.pixels, slot.record, rv, ws.nb, int(p.qp), math);
            }

            for (int i = 0; i < 16; ++i) left_y[i] = slot.record.pixels[i * 16 + 15];
            for (int i = 0; i < 8; ++i) {
                left_u[i] = slot.record.pixels[256 + i * 8 + 7];
                left_v[i] = slot.record.pixels[320 + i * 8 + 7];
            }
            left_mv = slot.record.motion;
            if (slot.record.cu_kind == cu_intra) {
                left_luma_mode[0] = slot.record.split_cu ? slot.record.luma_mode[1] : slot.record.luma_mode[0];
                left_luma_mode[1] = slot.record.split_cu ? slot.record.luma_mode[3] : slot.record.luma_mode[0];
            } else {
                left_luma_mode[0] = left_luma_mode[1] = mode_dc;
            }
            asm volatile("fence" ::: "memory");
            cb_push_back(record_cb, 1);
        }
    }
    math.finish();
}

void kernel_main() {
    constexpr unsigned cp = get_compile_time_arg_val(0);
    const auto code = hevcenc::dram_code();
    cb_reserve_back(hevcenc::code_cb, cp);
    const uint32_t img_addr = get_write_ptr(hevcenc::code_cb);
    for (unsigned i = 0; i < cp; ++i)
        noc_async_read_page(i, code, img_addr + hevcenc::tile_bytes * i);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    cb_push_back(hevcenc::code_cb, cp);
    hevcenc_entry<hevcenc::reader_stack_cb>(hevcenc::reader_stack);
}
