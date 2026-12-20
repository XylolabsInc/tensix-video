// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "tile_math.hpp"
#include "worker_scratch.hpp"

namespace {
using namespace hevcenc;

template<class Access>
__attribute__((noinline, optimize("Os")))
void load_row_source_strip(const Access &src, const Picture &p, unsigned y, WorkerScratch &ws) {
    uint8_t *dsts[3] = {ws.src_y, ws.src_u, ws.src_v};
    for (unsigned plane = 0; plane < 3; ++plane) {
        const unsigned span = p.span(plane);
        const unsigned vh = p.visible_height(plane);
        const unsigned stride = p.stride(plane);
        const unsigned base_off = p.offset(plane);
        uint8_t *dst = dsts[plane];
        unsigned prev_sy = ~0u;
        for (unsigned r = 0; r < span; ++r) {
            const unsigned sy = unsigned(minimum(int(y * span + r), int(vh) - 1));
            if (sy != prev_sy) {
                read_range(src, base_off + sy * stride, dst + r * stride, stride);
                prev_sy = sy;
            }
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (unsigned plane = 0; plane < 3; ++plane) {
        const unsigned span = p.span(plane);
        const unsigned vw = p.visible_width(plane);
        const unsigned vh = p.visible_height(plane);
        const unsigned stride = p.stride(plane);
        uint8_t *dst = dsts[plane];
        unsigned prev_sy = ~0u;
        for (unsigned r = 0; r < span; ++r) {
            const unsigned sy = unsigned(minimum(int(y * span + r), int(vh) - 1));
            uint8_t *row_dst = dst + r * stride;
            if (sy == prev_sy) {
                const uint32_t *prev_w = reinterpret_cast<const uint32_t *>(dst + (r - 1) * stride);
                uint32_t *cur_w = reinterpret_cast<uint32_t *>(row_dst);
                for (unsigned c = 0; c < stride / 4; ++c) cur_w[c] = prev_w[c];
            } else {
                prev_sy = sy;
            }
        }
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
__attribute__((optimize("Os")))
void issue_ref_plane_strip(const Access &ref, const Picture &p, unsigned plane,
                           int oy, unsigned win_h, uint8_t *dst, unsigned dst_stride) {
    const int ph = int(p.ctu_height(plane));
    const unsigned dram_stride = p.ctu_stride(plane), base_off = p.ctu_offset(plane);
    int prev_sy = -1;
    for (unsigned r = 0; r < win_h; ++r) {
        const int sy = clamp_int(oy + int(r), 0, ph - 1);
        if (sy != prev_sy) {
            read_range(ref, base_off + unsigned(sy) * dram_stride, dst + r * dst_stride + ref_pad, dram_stride);
            prev_sy = sy;
        }
    }
}

__attribute__((noinline, optimize("Os")))
void pad_ref_plane_strip(const Picture &p, unsigned plane, int oy, unsigned win_h,
                         unsigned lpad, unsigned rpad, uint8_t *dst, unsigned dst_stride) {
    const int pw = int(p.ctu_width(plane)), ph = int(p.ctu_height(plane));
    int prev_sy = -1;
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
__attribute__((noinline, optimize("Os")))
void load_row_ref_strip(const Access &ref, const Picture &p, unsigned y,
                        WorkerScratch &ws, unsigned &ry_stride, unsigned &ruv_stride) {
    ry_stride = p.ctu_stride(0) + 2 * ref_pad;
    ruv_stride = p.ctu_stride(1) + 2 * ref_pad;
    const int oy_y = int(y) * 16 - 20;
    const int oy_c = int(y) * 8 - 10;
    issue_ref_plane_strip(ref, p, 0, oy_y, 56, ws.ref_y, ry_stride);
    issue_ref_plane_strip(ref, p, 1, oy_c, 28, ws.ref_u, ruv_stride);
    issue_ref_plane_strip(ref, p, 2, oy_c, 28, ws.ref_v, ruv_stride);
    noc_async_read_barrier();
    invalidate_l1_cache();
    pad_ref_plane_strip(p, 0, oy_y, 56, 20, 24, ws.ref_y, ry_stride);
    pad_ref_plane_strip(p, 1, oy_c, 28, 10, 12, ws.ref_u, ruv_stride);
    pad_ref_plane_strip(p, 2, oy_c, 28, 10, 12, ws.ref_v, ruv_stride);
}
}  // namespace

extern "C" __attribute__((optimize("Os"))) void hevcenc_thread() {
    Picture p = picture_args();
    const auto source = dram(stream_buffer);
    const auto slots = dram(record_buffer);
    const auto ref = dram(ref_buffer);
    const auto rc_buf = dram(rc_buffer);
    const uint32_t start_wall = wall_units(), budget = arg(wait_unit);
    cb_reserve_back(scratch_cb, 1);
    auto &ws = *reinterpret_cast<WorkerScratch *>(aligned_slot(get_write_ptr(scratch_cb)));
    const unsigned cols = p.cols();
    if (p.is_p) {
        ws.me_row_seq = 0u;
        ws.me_row_ack = 0u;
        for (unsigned i = 0; i < cols; ++i) ws.me_hint[i].token = 0u;
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(scratch_cb, 1);
    read_bytes(rc_buf, 0, &ws.rc, sizeof(ws.rc));
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = ws.rc.next_qp;

    TileMath math;
    const unsigned row0 = arg(slice_row0), row1 = arg(slice_row1);
    const unsigned dep_bytes = p.is_p ? (3 * dma_alignment) : (2 * dma_alignment);
    bool aborted = false;

    for (unsigned y = row0 + arg(worker_id); y < row1 && !aborted; y += arg(worker_count)) {
        const uint32_t row_token = (p.tag << 12) | (y + 1u);
        // Cache the CTU row source strip and reference search band once per row.
        load_row_source_strip(source, p, y, ws);
        unsigned ry_stride = 0, ruv_stride = 0;
#ifndef HEVCENC_SLICE_I
        if (p.is_p) {
            load_row_ref_strip(ref, p, y, ws, ry_stride, ruv_stride);
            ws.me_ry_stride = ry_stride;
            ws.me_src_stride = p.stride(0);
            ws.me_qp = int32_t(p.qp);
            asm volatile("fence" ::: "memory");
            ws.me_row_seq = row_token;
            asm volatile("fence" ::: "memory");
        }
#endif

        uint8_t prev_above_tl_y = 128, prev_above_tl_u = 128, prev_above_tl_v = 128;
        uint8_t left_y[16]{}, left_u[8]{}, left_v[8]{};
        uint8_t left_luma_mode[2] = {mode_dc, mode_dc};
        MotionInfo left_mv{}, prev_above_mv{}, cur_above_mv{}, next_above_mv{};
        Edges cur_above_edge{}, next_above_edge{};

        for (unsigned x = 0; x < cols; ++x) {
            ws.nb.has_left = (x > 0);
            ws.nb.has_above = (y > row0);
            ws.nb.has_above_right = (y > row0 && x + 1 < cols);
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
                const unsigned prev_row = (y - 1) * cols;
                if (x > 0) {
                    cur_above_edge = next_above_edge;
                    if (p.is_p) cur_above_mv = next_above_mv;
                }
                if (x == 0 || x + 1 < cols) {
                    const unsigned dep = prev_row + x + (x + 1 < cols ? 1u : 0u);
                    if (!wait_record_bytes(slots, dep, p.tag, ws.dep_buf, dep_bytes, start_wall, budget)) {
                        cb_reserve_back(record_cb, 1);
                        auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
                        *reinterpret_cast<volatile uint32_t *>(&slot.ready) = ready_abort;
                        asm volatile("fence" ::: "memory");
                        cb_push_back(record_cb, 1);
                        aborted = true;
                        break;
                    }
                    if (x + 1 < cols) {
                        next_above_edge = *reinterpret_cast<const Edges *>(ws.dep_buf + dma_alignment);
                        if (p.is_p)
                            next_above_mv = *reinterpret_cast<const MotionInfo *>(ws.dep_buf + 2 * dma_alignment);
                    } else {
                        cur_above_edge = *reinterpret_cast<const Edges *>(ws.dep_buf + dma_alignment);
                        if (p.is_p)
                            cur_above_mv = *reinterpret_cast<const MotionInfo *>(ws.dep_buf + 2 * dma_alignment);
                    }
                    if (x == 0 && cols > 1) {
                        read_bytes(slots, prev_row * slot_size + dma_alignment, ws.above_pair,
                                   p.is_p ? (2 * dma_alignment) : dma_alignment);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        cur_above_edge = *reinterpret_cast<const Edges *>(ws.above_pair);
                        if (p.is_p)
                            cur_above_mv = *reinterpret_cast<const MotionInfo *>(ws.above_pair + dma_alignment);
                    }
                }

                for (int i = 0; i < 16; ++i) ws.nb.above_y[i] = cur_above_edge.y[i];
                for (int i = 0; i < 8; ++i) {
                    ws.nb.above_u[i] = cur_above_edge.u[i];
                    ws.nb.above_v[i] = cur_above_edge.v[i];
                }
                if (ws.nb.has_above_right) {
                    for (int i = 0; i < 16; ++i) ws.nb.above_right_y[i] = next_above_edge.y[i];
                    for (int i = 0; i < 8; ++i) {
                        ws.nb.above_right_u[i] = next_above_edge.u[i];
                        ws.nb.above_right_v[i] = next_above_edge.v[i];
                    }
                }
                if (ws.nb.has_above_left) {
                    ws.nb.tl_y = prev_above_tl_y;
                    ws.nb.tl_u = prev_above_tl_u;
                    ws.nb.tl_v = prev_above_tl_v;
                }
                prev_above_tl_y = cur_above_edge.y[15];
                prev_above_tl_u = cur_above_edge.u[7];
                prev_above_tl_v = cur_above_edge.v[7];

                if (p.is_p) {
                    ws.nb.mv_b1 = cur_above_mv;
                    if (ws.nb.has_above_right) ws.nb.mv_b0 = next_above_mv;
                    if (ws.nb.has_above_left) ws.nb.mv_b2 = prev_above_mv;
                    prev_above_mv = cur_above_mv;
                }
            }

            copy_ctu_source_from_strip(p, x, ws);

            const bool use_hint = p.is_p && (x > 0 || y > row0);
            const MeHint *hint_ptr = use_hint ? &ws.me_hint[x] : nullptr;
            const uint32_t hint_tok = use_hint ? row_token : 0u;

            cb_reserve_back(record_cb, 1);
            auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
            *reinterpret_cast<volatile uint32_t *>(&slot.ready) = 0;
            asm volatile("fence" ::: "memory");
#if defined(HEVCENC_SLICE_I)
            analyze_ctu_i(ws.pixels, slot.record, ws.nb, int(p.qp), math);
#elif defined(HEVCENC_SLICE_P)
            const RefView rv{
                ws.ref_y + 20 * ry_stride + ref_pad + x * 16,
                ws.ref_u + 10 * ruv_stride + ref_pad + x * 8,
                ws.ref_v + 10 * ruv_stride + ref_pad + x * 8,
                int(ry_stride),
                int(ruv_stride),
            };
            analyze_ctu_p(ws.pixels, slot.record, rv, ws.nb, int(p.qp), math, hint_ptr, hint_tok);
#else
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
                analyze_ctu_p(ws.pixels, slot.record, rv, ws.nb, int(p.qp), math, hint_ptr, hint_tok);
            }
#endif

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
        if (p.is_p && !aborted && y + arg(worker_count) < row1) {
            for (;;) {
                invalidate_l1_cache();
                if (ws.me_row_ack == row_token) break;
                asm volatile("nop");
            }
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
