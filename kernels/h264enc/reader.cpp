// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "noc.hpp"
#include "tile_math.hpp"

namespace {
using namespace h264enc;

struct alignas(dma_alignment) WorkerScratch {
    RefWindow ref;
    Pixels pixels;
    Record alt;
    Neighbor above, above_right, above_left, left;
    alignas(dma_alignment) uint8_t dma[16][2 * dma_alignment];
    alignas(dma_alignment) uint32_t ready[dma_alignment / sizeof(uint32_t)];
};
static_assert(sizeof(WorkerScratch) + dma_alignment <= 2 * 8192);

struct alignas(dma_alignment) DeblockStrip {
    uint8_t y[20][3 * dma_alignment];
    uint8_t u[12][2 * dma_alignment];
    uint8_t v[12][2 * dma_alignment];
    Neighbor cur, above, left;
};
static_assert(sizeof(DeblockStrip) + dma_alignment <= 2 * 4096);

template<class Access>
void read_source(const Access &src, const Picture &p, unsigned x, unsigned y,
                 WorkerScratch &ws) {
    for (unsigned plane = 0; plane < 3; ++plane) {
        const unsigned span = p.span(plane), sx = x * span, off = pixel_offset(plane);
        const unsigned aligned_x = sx / dma_alignment * dma_alignment;
        for (unsigned i = 0; i < span; ++i) {
            const unsigned sy = minimum(y * span + i, p.visible_height(plane) - 1);
            read_bytes(src, p.offset(plane) + sy * p.stride(plane) + aligned_x,
                       ws.dma[i], dma_alignment);
        }
        noc_async_read_barrier();
        for (unsigned i = 0; i < span; ++i) {
            for (unsigned j = 0; j < span; ++j) {
                const unsigned px = minimum(sx + j, p.visible_width(plane) - 1);
                ws.pixels.source[off + i * span + j] = ws.dma[i][px % dma_alignment];
            }
        }
    }
}

template<class Access>
void read_ref_plane(const Access &ref, const Picture &p, unsigned plane,
                    int origin_x, int origin_y, unsigned span, uint8_t *dst,
                    WorkerScratch &ws) {
    const int w = int(p.coded_width(plane)), h = int(p.coded_height(plane));
    const unsigned stride = p.coded_stride(plane), base = p.coded_offset(plane);
    const unsigned min_cx = unsigned(clamp_int(origin_x, 0, w - 1));
    const unsigned max_cx = unsigned(clamp_int(origin_x + int(span) - 1, 0, w - 1));
    const unsigned first_chunk = min_cx / dma_alignment * dma_alignment;
    const unsigned last_chunk = max_cx / dma_alignment * dma_alignment;
    const unsigned chunks = (last_chunk - first_chunk) / dma_alignment + 1;
    for (unsigned row = 0; row < span; row += 16) {
        const unsigned count = minimum(16u, span - row);
        for (unsigned i = 0; i < count; ++i) {
            const unsigned cy = unsigned(clamp_int(origin_y + int(row + i), 0, h - 1));
            const unsigned row_off = base + cy * stride + first_chunk;
            for (unsigned c = 0; c < chunks; ++c)
                read_bytes(ref, row_off + c * dma_alignment,
                           ws.dma[i] + c * dma_alignment, dma_alignment);
        }
        noc_async_read_barrier();
        for (unsigned i = 0; i < count; ++i) {
            uint8_t *out = dst + (row + i) * span;
            for (unsigned col = 0; col < span; ++col) {
                const unsigned cx = unsigned(clamp_int(origin_x + int(col), 0, w - 1));
                out[col] = ws.dma[i][cx - first_chunk];
            }
        }
    }
}

template<class Access>
void read_ref_window(const Access &ref, const Picture &p, unsigned x, unsigned y,
                     WorkerScratch &ws) {
    read_ref_plane(ref, p, 0, int(16 * x) - search_range, int(16 * y) - search_range,
                   ref_luma_span, ws.ref.y, ws);
    read_ref_plane(ref, p, 1, int(8 * x) - 8, int(8 * y) - 8,
                   ref_chroma_span, ws.ref.u, ws);
    read_ref_plane(ref, p, 2, int(8 * x) - 8, int(8 * y) - 8,
                   ref_chroma_span, ws.ref.v, ws);
}

template<class Access>
void read_neighbor(const Access &slots, unsigned index, Neighbor &dst) {
    read_bytes(slots, index * slot_size + dma_alignment, &dst, sizeof(Neighbor));
}

template<class Access>
void deblock_picture(const Access &slots, const Access &recon, const Picture &p,
                     DeblockStrip &strip, TileMath &math) {
    constexpr unsigned group = dma_alignment / 8;
    const unsigned cols = p.cols(), rows = p.rows();
    const int luma_qp = int(p.qp), uv_qp = chroma_qp(luma_qp);
    const unsigned y_stride = p.coded_stride(0), c_stride = p.coded_stride(1);
    const unsigned y_base = p.coded_offset(0), u_base = p.coded_offset(1), v_base = p.coded_offset(2);
    for (unsigned my = 0; my < rows; ++my) {
        for (unsigned gx = 0; gx < cols; gx += group) {
            const unsigned gw = minimum(group, cols - gx);
            const unsigned y_chunks = (16 * gw + dma_alignment - 1) / dma_alignment;
            const unsigned y_col = 16 * gx, c_col = 8 * gx;
            const unsigned first_row = my ? 0u : 4u;

            for (unsigned r = first_row; r < 20; ++r) {
                const unsigned sy = 16 * my + r - 4;
                if (gx && r >= 4)
                    read_bytes(recon, y_base + sy * y_stride + y_col - dma_alignment,
                               strip.y[r], dma_alignment);
                for (unsigned c = 0; c < y_chunks; ++c)
                    read_bytes(recon, y_base + sy * y_stride + y_col + c * dma_alignment,
                               strip.y[r] + (c + 1) * dma_alignment, dma_alignment);
            }
            noc_async_read_barrier();

            for (unsigned r = first_row; r < 12; ++r) {
                const unsigned sy = 8 * my + r - 4;
                if (gx && r >= 4) {
                    read_bytes(recon, u_base + sy * c_stride + c_col - dma_alignment,
                               strip.u[r], dma_alignment);
                    read_bytes(recon, v_base + sy * c_stride + c_col - dma_alignment,
                               strip.v[r], dma_alignment);
                }
                read_bytes(recon, u_base + sy * c_stride + c_col,
                           strip.u[r] + dma_alignment, dma_alignment);
                read_bytes(recon, v_base + sy * c_stride + c_col,
                           strip.v[r] + dma_alignment, dma_alignment);
            }
            noc_async_read_barrier();

            for (unsigned k = 0; k < gw; ++k) {
                const unsigned mx = gx + k;
                const unsigned idx = my * cols + mx;
                read_neighbor(slots, idx, strip.cur);
                if (my)
                    read_neighbor(slots, idx - cols, strip.above);
                noc_async_read_barrier();
                const DeblockPlanes planes{
                    {&strip.y[4][dma_alignment + 16 * k],
                     &strip.u[4][dma_alignment + 8 * k],
                     &strip.v[4][dma_alignment + 8 * k]},
                    {3 * dma_alignment, 2 * dma_alignment, 2 * dma_alignment}
                };
                math.deblock_mb(planes, strip.cur, mx ? &strip.left : nullptr, 0, luma_qp, uv_qp);
                math.deblock_mb(planes, strip.cur, my ? &strip.above : nullptr, 1, luma_qp, uv_qp);
                strip.left = strip.cur;
            }

            const unsigned write_row = my ? 1u : 4u;
            for (unsigned r = write_row; r < 20; ++r) {
                const unsigned sy = 16 * my + r - 4;
                if (gx && r >= 4)
                    write_bytes(recon, y_base + sy * y_stride + y_col - dma_alignment,
                                strip.y[r], dma_alignment);
                for (unsigned c = 0; c < y_chunks; ++c)
                    write_bytes(recon, y_base + sy * y_stride + y_col + c * dma_alignment,
                                strip.y[r] + (c + 1) * dma_alignment, dma_alignment);
            }
            noc_async_write_barrier();

            for (unsigned r = write_row; r < 12; ++r) {
                const unsigned sy = 8 * my + r - 4;
                if (gx && r >= 4) {
                    write_bytes(recon, u_base + sy * c_stride + c_col - dma_alignment,
                                strip.u[r], dma_alignment);
                    write_bytes(recon, v_base + sy * c_stride + c_col - dma_alignment,
                                strip.v[r], dma_alignment);
                }
                write_bytes(recon, u_base + sy * c_stride + c_col,
                            strip.u[r] + dma_alignment, dma_alignment);
                write_bytes(recon, v_base + sy * c_stride + c_col,
                            strip.v[r] + dma_alignment, dma_alignment);
            }
            noc_async_write_barrier();
        }
    }
}
}  // namespace

extern "C" void h264enc_thread() {
    const Picture p = picture_args();
    const auto source = dram(source_buffer), ref = dram(ref_buffer);
    const auto slots = dram(record_buffer), recon = dram(recon_buffer);
    const bool p_slice = !p.is_idr();
    cb_reserve_back(ref_cb, 2);
    auto &ws = *reinterpret_cast<WorkerScratch *>(aligned_slot(get_write_ptr(ref_cb)));
    cb_reserve_back(deblock_cb, 2);
    auto &strip = *reinterpret_cast<DeblockStrip *>(aligned_slot(get_write_ptr(deblock_cb)));
    TileMath math;
    for (unsigned y = arg(worker); y < p.rows(); y += arg(workers)) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            if (y) {
                const unsigned previous = (y - 1) * p.cols();
                if (!x) {
                    const unsigned dependency = previous + (1 < p.cols());
                    wait_record(slots, dependency, p.tag, ws.ready);
                    read_neighbor(slots, previous, ws.above);
                    if (1 < p.cols())
                        read_neighbor(slots, previous + 1, ws.above_right);
                    noc_async_read_barrier();
                } else {
                    ws.above_left = ws.above;
                    ws.above = ws.above_right;
                    if (x + 1 < p.cols()) {
                        wait_record(slots, previous + x + 1, p.tag, ws.ready);
                        read_neighbor(slots, previous + x + 1, ws.above_right);
                        noc_async_read_barrier();
                    }
                }
            }
            read_source(source, p, x, y, ws);
            if (p_slice)
                read_ref_window(ref, p, x, y, ws);
            cb_reserve_back(record_cb, 1);
            auto &slot = *reinterpret_cast<Slot *>(aligned_slot(get_write_ptr(record_cb)));
            slot.ready = 0;
            if (p_slice) {
                analyze_p(ws.pixels, ws.ref, slot.record, ws.alt,
                          y ? &ws.above : nullptr,
                          x ? &ws.left : nullptr,
                          (y && x + 1 < p.cols()) ? &ws.above_right : nullptr,
                          (y && x) ? &ws.above_left : nullptr,
                          int(p.qp), math);
            } else {
                analyze(ws.pixels, slot.record,
                        y ? &ws.above.edge : nullptr,
                        x ? &ws.left.edge : nullptr,
                        int(p.qp), math);
            }
            ws.left = slot.record.info;
            cb_push_back(record_cb, 1);
        }
    }
    if (arg(worker) == 0) {
        for (unsigned y = 0; y < p.rows(); ++y)
            wait_record(slots, y * p.cols() + p.cols() - 1, p.tag, ws.ready);
        deblock_picture(slots, recon, p, strip, math);
    }
    math.finish();
}

void kernel_main() { h264enc_entry(reader_stack); }
