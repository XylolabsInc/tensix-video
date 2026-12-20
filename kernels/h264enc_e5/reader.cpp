// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "tile_math.hpp"
#include "worker_scratch.hpp"

namespace {
using namespace h264enc;

template<class Access>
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
            const unsigned sy = minimum(y * span + r, vh - 1);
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
            const unsigned sy = minimum(y * span + r, vh - 1);
            uint8_t *row_dst = dst + r * stride;
            if (sy == prev_sy) {
                const uint32_t *prev_w = reinterpret_cast<const uint32_t *>(dst + (r - 1) * stride);
                uint32_t *cur_w = reinterpret_cast<uint32_t *>(row_dst);
                for (unsigned c = 0; c < stride / 4; ++c) cur_w[c] = prev_w[c];
            } else {
                prev_sy = sy;
            }
        }
        const unsigned mb_w = p.mb_width(plane);
        if (vw < mb_w) {
            for (unsigned r = 0; r < span; ++r) {
                uint8_t *row_dst = dst + r * stride;
                const uint8_t edge = row_dst[vw - 1];
                for (unsigned c = vw; c < mb_w; ++c) row_dst[c] = edge;
            }
        }
    }
}

inline void copy_mb_source_from_strip(const Picture &p, unsigned x, WorkerScratch &ws) {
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
void issue_ref_plane_strip(const Access &ref, const Picture &p, unsigned plane,
                           int oy, unsigned win_h, uint8_t *dst, unsigned dst_stride) {
    const int ph = int(p.mb_height(plane));
    const unsigned dram_stride = p.mb_stride(plane), base_off = p.mb_offset(plane);
    int prev_sy = -1;
    for (unsigned r = 0; r < win_h; ++r) {
        const int sy = clamp_int(oy + int(r), 0, ph - 1);
        if (sy != prev_sy) {
            read_range(ref, base_off + unsigned(sy) * dram_stride, dst + r * dst_stride + ref_pad, dram_stride);
            prev_sy = sy;
        }
    }
}

void pad_ref_plane_strip(const Picture &p, unsigned plane, int oy, unsigned win_h,
                         unsigned lpad, unsigned rpad, uint8_t *dst, unsigned dst_stride) {
    const int pw = int(p.mb_width(plane)), ph = int(p.mb_height(plane));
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
void load_row_ref_strip(const Access &ref, const Picture &p, unsigned y,
                        WorkerScratch &ws, unsigned &ry_stride, unsigned &ruv_stride) {
    ry_stride = p.mb_stride(0) + 2 * ref_pad;
    ruv_stride = p.mb_stride(1) + 2 * ref_pad;
    const int oy_y = int(y * 16) - int(ref_luma_origin);
    const int oy_c = int(y * 8) - int(ref_chroma_origin);
    issue_ref_plane_strip(ref, p, 0, oy_y, ref_luma_span, ws.ref_y, ry_stride);
    issue_ref_plane_strip(ref, p, 1, oy_c, ref_chroma_span, ws.ref_u, ruv_stride);
    issue_ref_plane_strip(ref, p, 2, oy_c, ref_chroma_span, ws.ref_v, ruv_stride);
    noc_async_read_barrier();
    invalidate_l1_cache();
    pad_ref_plane_strip(p, 0, oy_y, ref_luma_span, 18, 20, ws.ref_y, ry_stride);
    pad_ref_plane_strip(p, 1, oy_c, ref_chroma_span, 8, 10, ws.ref_u, ruv_stride);
    pad_ref_plane_strip(p, 2, oy_c, ref_chroma_span, 8, 10, ws.ref_v, ruv_stride);
}
}  // namespace

extern "C" void h264enc_thread() {
    Picture p = picture_args();
    const auto source = dram(source_buffer), slots = dram(record_buffer);
    const auto ref = dram(ref_buffer), rc_acc = dram(rc_buffer);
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

    read_bytes(rc_acc, 0, &ws.rc, dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = ws.rc.next_qp;

    unsigned y0 = 0, y1 = p.rows();
    slice_row_bounds(p.rows(), arg(slice_id), arg(num_slices), y0, y1);

    Edges left{}, cur_above_edge{}, next_above_edge{};
    MotionInfo left_mv{}, mv_b{}, mv_c{}, mv_d{};
    TileMath math;
    bool aborted = false;
    const unsigned dep_bytes = p.is_p ? (3 * dma_alignment) : (2 * dma_alignment);

    for (unsigned y = y0 + arg(worker); y < y1 && !aborted; y += arg(workers)) {
        const uint32_t row_token = (p.tag << 12) | (y + 1u);
        load_row_source_strip(source, p, y, ws);
        unsigned ry_stride = 0, ruv_stride = 0;
#ifndef H264ENC_SLICE_I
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

        uint8_t prev_above_tl[3] = {128, 128, 128};
        uint8_t cur_tl[3] = {128, 128, 128};
        for (unsigned x = 0; x < cols; ++x) {
            const Edges *above_ptr = nullptr;
            const uint8_t *tl_ptr = nullptr;
            const MotionInfo *mv_a_ptr = x ? &left_mv : nullptr;
            const MotionInfo *mv_b_ptr = nullptr;
            const MotionInfo *mv_c_ptr = nullptr;
            const MotionInfo *mv_d_ptr = nullptr;

            if (y > y0) {
                const unsigned previous = (y - 1) * cols;
                if (x == 0) {
                    const unsigned dependency = previous + (cols > 1 ? 1u : 0u);
                    if (!wait_record_bytes(slots, dependency, p.tag, ws.dep_buf, dep_bytes, start_wall, budget)) {
                        cb_reserve_back(record_cb, 1);
                        auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
                        *reinterpret_cast<volatile uint32_t *>(&slot.ready) = ready_abort;
                        asm volatile("fence" ::: "memory");
                        cb_push_back(record_cb, 1);
                        aborted = true;
                        break;
                    }
                    if (cols > 1) {
                        next_above_edge = *reinterpret_cast<const Edges *>(ws.dep_buf + dma_alignment);
                        if (p.is_p) {
                            mv_c = *reinterpret_cast<const MotionInfo *>(ws.dep_buf + 2 * dma_alignment);
                            mv_c_ptr = &mv_c;
                        }
                        read_bytes(slots, previous * slot_size + dma_alignment, ws.above_buf,
                                   p.is_p ? (2 * dma_alignment) : dma_alignment);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        cur_above_edge = *reinterpret_cast<const Edges *>(ws.above_buf);
                        if (p.is_p) {
                            mv_b = *reinterpret_cast<const MotionInfo *>(ws.above_buf + dma_alignment);
                            mv_b_ptr = &mv_b;
                        }
                    } else {
                        cur_above_edge = *reinterpret_cast<const Edges *>(ws.dep_buf + dma_alignment);
                        if (p.is_p) {
                            mv_b = *reinterpret_cast<const MotionInfo *>(ws.dep_buf + 2 * dma_alignment);
                            mv_b_ptr = &mv_b;
                        }
                    }
                } else {
                    cur_tl[0] = prev_above_tl[0];
                    cur_tl[1] = prev_above_tl[1];
                    cur_tl[2] = prev_above_tl[2];
                    tl_ptr = cur_tl;
                    cur_above_edge = next_above_edge;
                    if (p.is_p) {
                        mv_d = mv_b;
                        mv_d_ptr = &mv_d;
                        mv_b = mv_c;
                        mv_b_ptr = &mv_b;
                    }
                    if (x + 1 < cols) {
                        const unsigned dependency = previous + x + 1;
                        if (!wait_record_bytes(slots, dependency, p.tag, ws.dep_buf, dep_bytes, start_wall, budget)) {
                            cb_reserve_back(record_cb, 1);
                            auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
                            *reinterpret_cast<volatile uint32_t *>(&slot.ready) = ready_abort;
                            asm volatile("fence" ::: "memory");
                            cb_push_back(record_cb, 1);
                            aborted = true;
                            break;
                        }
                        next_above_edge = *reinterpret_cast<const Edges *>(ws.dep_buf + dma_alignment);
                        if (p.is_p) {
                            mv_c = *reinterpret_cast<const MotionInfo *>(ws.dep_buf + 2 * dma_alignment);
                            mv_c_ptr = &mv_c;
                        }
                    }
                }
                above_ptr = &cur_above_edge;
                prev_above_tl[0] = cur_above_edge.bottom[15];
                prev_above_tl[1] = cur_above_edge.bottom[23];
                prev_above_tl[2] = cur_above_edge.bottom[31];
            }

            copy_mb_source_from_strip(p, x, ws);

            const bool use_hint = p.is_p && (x > 0 || y > y0);
            const MeHint *hint_ptr = use_hint ? &ws.me_hint[x] : nullptr;
            const uint32_t hint_tok = use_hint ? row_token : 0u;

            cb_reserve_back(record_cb, 1);
            auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
            *reinterpret_cast<volatile uint32_t *>(&slot.ready) = 0;
            asm volatile("fence" ::: "memory");
#if defined(H264ENC_SLICE_I)
            analyze_i16(ws.pixels, slot.record, above_ptr, x ? &left : nullptr, int(p.qp), math, tl_ptr);
#elif defined(H264ENC_SLICE_P)
            const RefView rv{
                ws.ref_y + ref_luma_origin * ry_stride + ref_pad + x * 16,
                ws.ref_u + ref_chroma_origin * ruv_stride + ref_pad + x * 8,
                ws.ref_v + ref_chroma_origin * ruv_stride + ref_pad + x * 8,
                int(ry_stride),
                int(ruv_stride),
            };
            analyze_p(ws.pixels, slot.record, rv, above_ptr, x ? &left : nullptr,
                      mv_a_ptr, mv_b_ptr, mv_c_ptr, mv_d_ptr, int(p.qp), math, tl_ptr, hint_ptr, hint_tok);
#else
            if (!p.is_p) {
                analyze_i16(ws.pixels, slot.record, above_ptr, x ? &left : nullptr, int(p.qp), math, tl_ptr);
            } else {
                const RefView rv{
                    ws.ref_y + ref_luma_origin * ry_stride + ref_pad + x * 16,
                    ws.ref_u + ref_chroma_origin * ruv_stride + ref_pad + x * 8,
                    ws.ref_v + ref_chroma_origin * ruv_stride + ref_pad + x * 8,
                    int(ry_stride),
                    int(ruv_stride),
                };
                analyze_p(ws.pixels, slot.record, rv, above_ptr, x ? &left : nullptr,
                          mv_a_ptr, mv_b_ptr, mv_c_ptr, mv_d_ptr, int(p.qp), math, tl_ptr, hint_ptr, hint_tok);
            }
#endif
            left = slot.record.edge;
            left_mv = slot.record.motion;
            asm volatile("fence" ::: "memory");
            cb_push_back(record_cb, 1);
        }
        if (p.is_p && !aborted && y + arg(workers) < y1) {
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
    const auto code = h264enc::dram_code();
    cb_reserve_back(h264enc::code_cb, cp);
    const uint32_t img_addr = get_write_ptr(h264enc::code_cb);
    for (unsigned i = 0; i < cp; ++i)
        noc_async_read_page(i, code, img_addr + h264enc::tile_bytes * i);
    noc_async_read_barrier();
    cb_push_back(h264enc::code_cb, cp);
    h264enc_entry(h264enc::reader_stack);
}
