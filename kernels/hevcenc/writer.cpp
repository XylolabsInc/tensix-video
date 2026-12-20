// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#define HEVCENC_BRISC_WRITER
#include "noc.hpp"
#include "worker_scratch.hpp"

namespace {
using namespace hevcenc;

constexpr unsigned group = dma_alignment / 8;

struct alignas(dma_alignment) VisibleRows {
    uint8_t data[32][group * 16];

    void append(const Picture &p, const CtuRecord &m, unsigned group_index) {
        for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
            const unsigned span = p.span(plane), off = pixel_offset(plane);
            for (unsigned iy = 0; iy < span; ++iy, ++line)
                for (unsigned ix = 0; ix < span; ++ix)
                    data[line][group_index * span + ix] = m.pixels[off + iy * span + ix];
        }
    }

    template<class Access>
    void flush(const Access &dst, const Picture &p, unsigned x, unsigned y) {
        asm volatile("fence" ::: "memory");
        for (unsigned plane = 0, line = 0; plane < 3; ++plane) {
            const unsigned span = p.span(plane), stride = p.ctu_stride(plane), start = x * span;
            for (unsigned iy = 0; iy < span; ++iy, ++line) {
                const unsigned sy = y * span + iy;
                for (unsigned col = 0; col < group * span && start + col < stride; col += dma_alignment)
                    write_bytes(dst, p.ctu_offset(plane) + sy * stride + start + col, data[line] + col, dma_alignment);
            }
        }
        noc_async_write_barrier();
    }
};

inline void copy_luma_16x16(uint8_t *dst, const uint8_t *src, unsigned stride) {
    for (unsigned i = 0; i < 16; ++i) {
        const auto *sr = reinterpret_cast<const uint32_t *>(src + i * stride);
        auto *dr = reinterpret_cast<uint32_t *>(dst + i * 16);
        dr[0] = sr[0]; dr[1] = sr[1]; dr[2] = sr[2]; dr[3] = sr[3];
    }
}
}  // namespace

extern "C" __attribute__((optimize("Os"))) void hevcenc_thread() {
    const Picture p = picture_args();
    const auto slots = dram(record_buffer), recon = dram(recon_buffer);
    cb_wait_front(scratch_cb, 1);
    invalidate_l1_cache();
    auto &ws = *reinterpret_cast<WorkerScratch *>(aligned_slot(get_read_ptr(scratch_cb)));
    cb_pop_front(scratch_cb, 1);
    VisibleRows visible{};
    bool aborted = false;
    const unsigned row0 = arg(slice_row0), row1 = arg(slice_row1);
    const unsigned cols = p.cols();

    for (unsigned y = row0 + arg(worker_id); y < row1 && !aborted; y += arg(worker_count)) {
        unsigned flushed_x = 0;
        auto flush_one = [&]() {
            invalidate_l1_cache();
            auto *slot = reinterpret_cast<Slot *>(aligned_slot(get_read_ptr(record_cb)));
            if (slot->ready == ready_abort) {
                cb_pop_front(record_cb, 1);
                aborted = true;
                return;
            }
            const unsigned x = flushed_x;
            const unsigned base = (y * cols + x) * (slot_size / page_size);
            const uint32_t addr = local(slot);
            asm volatile("fence" ::: "memory");
            noc_async_write_page(base, slots, addr);
            noc_async_write_page(base + 1, slots, addr + page_size);
            noc_async_write_barrier();
            *reinterpret_cast<volatile uint32_t *>(&slot->ready) = p.tag;
            asm volatile("fence" ::: "memory");
            write_bytes(slots, base * page_size, slot, dma_alignment);

            const unsigned index = x % group;
            visible.append(p, slot->record, index);
            if (index + 1 == group || x + 1 == cols)
                visible.flush(recon, p, x - index, y);
            else
                noc_async_write_barrier();
            cb_pop_front(record_cb, 1);
            ++flushed_x;
        };

#ifdef HEVCENC_SLICE_I
        while (flushed_x < cols && !aborted) {
            cb_wait_front(record_cb, 1);
            flush_one();
        }
        continue;
#else
        if (!p.is_p) {
            while (flushed_x < cols && !aborted) {
                cb_wait_front(record_cb, 1);
                flush_one();
            }
            continue;
        }

        const uint32_t row_token = (p.tag << 12) | (y + 1u);
        unsigned me_x = (y == row0) ? 1u : 0u;
        bool me_started = false;
        unsigned ry_stride = 0, src_stride = 0;
        int me_qp = int(p.qp);
        int prev_qx = 0, prev_qy = 0;
        uint8_t src16[256];

        auto drain_records = [&]() {
            while (flushed_x < cols && !aborted && cb_pages_available_at_front(record_cb, 1))
                flush_one();
        };

        while (flushed_x < cols && !aborted) {
            drain_records();
            if (flushed_x >= cols || aborted) break;

            if (!me_started) {
                invalidate_l1_cache();
                if (ws.me_row_seq == row_token) {
                    invalidate_l1_cache();
                    ry_stride = ws.me_ry_stride;
                    src_stride = ws.me_src_stride;
                    me_qp = int(ws.me_qp);
                    me_started = true;
                } else {
                    for (unsigned k = 0; k < 16; ++k) asm volatile("nop");
                    continue;
                }
            }

            if (me_x < cols) {
                copy_luma_16x16(src16, ws.src_y + me_x * 16, src_stride);
                const RefView rv{
                    ws.ref_y + 20 * ry_stride + ref_pad + me_x * 16,
                    nullptr, nullptr, int(ry_stride), 0,
                };
                int qx = 0, qy = 0;
                uint32_t sad = 0;
                const unsigned cur_me = me_x;
                auto poll_cb = [&]() -> bool {
                    drain_records();
                    return aborted || flushed_x >= cols;
                };
                if (search_qpel_mv_lookahead(src16, rv, prev_qx, prev_qy,
                                             me_qp, qx, qy, sad, poll_cb)) {
                    MeHint &h = ws.me_hint[cur_me];
                    h.qx = int16_t(qx);
                    h.qy = int16_t(qy);
                    h.seed_x = int16_t(prev_qx);
                    h.seed_y = int16_t(prev_qy);
                    h.sad = sad;
                    if (sad > 640u && !poll_cb()) {
                        const Mv h0 = search_pu_lookahead(src16, rv, 0, 0, 16, 8, qx, qy, prev_qx, prev_qy, me_qp);
                        if (!poll_cb()) {
                            const Mv h1 = search_pu_lookahead(src16, rv, 0, 8, 16, 8, qx, qy, prev_qx, prev_qy, me_qp);
                            if (!poll_cb()) {
                                const Mv v0 = search_pu_lookahead(src16, rv, 0, 0, 8, 16, qx, qy, prev_qx, prev_qy, me_qp);
                                if (!poll_cb()) {
                                    const Mv v1 = search_pu_lookahead(src16, rv, 8, 0, 8, 16, qx, qy, prev_qx, prev_qy, me_qp);
                                    h.ph0x = h0.x; h.ph0y = h0.y;
                                    h.ph1x = h1.x; h.ph1y = h1.y;
                                    h.pv0x = v0.x; h.pv0y = v0.y;
                                    h.pv1x = v1.x; h.pv1y = v1.y;
                                    h.has_part = 1u;
                                } else {
                                    h.has_part = 0u;
                                }
                            } else {
                                h.has_part = 0u;
                            }
                        } else {
                            h.has_part = 0u;
                        }
                    } else {
                        h.has_part = 0u;
                    }
                    asm volatile("fence" ::: "memory");
                    h.token = row_token;
                    asm volatile("fence" ::: "memory");
                    prev_qx = qx;
                    prev_qy = qy;
                    ++me_x;
                }
            } else {
                cb_wait_front(record_cb, 1);
                flush_one();
            }
        }
        ws.me_row_ack = row_token;
        asm volatile("fence" ::: "memory");
#endif
    }
}

void kernel_main() { hevcenc_entry<hevcenc::writer_stack_cb>(hevcenc::writer_stack); }
