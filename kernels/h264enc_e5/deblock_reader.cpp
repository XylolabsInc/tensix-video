// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

// Multi-core 2-MB wavefront H.264 §8.7 in-loop deblocking.
// Each MB slot in db_sync (256 B, 4 slots/page) carries the finalized bottom-4 luma (64 B)
// and bottom-4 U/V (32+32 B) rows at [0..127] plus a 64 B sync tag at [128..191].
// Each core writes strictly disjoint pixel rows to recon once per MB row, guaranteeing
// 100% bit-exact H.264 §8.7 order with minimal 2-MB inter-row wavefront lag.

#include "noc.hpp"
#include "deblock.hpp"

namespace {
using namespace h264enc;

constexpr unsigned max_stride_y = max_width;
constexpr unsigned max_stride_uv = max_width / 2;
constexpr unsigned meta_per_page = page_size / sizeof(DeblockMeta);
constexpr unsigned db_slot_bytes = 256;  // 4 slots/page: [0..127] pixels, [128..191] tag

struct alignas(dma_alignment) DeblockScratch {
    alignas(dma_alignment) uint8_t band_y[20 * max_stride_y];
    alignas(dma_alignment) uint8_t band_u[12 * max_stride_uv];
    alignas(dma_alignment) uint8_t band_v[12 * max_stride_uv];
    DeblockMeta meta_row[2][max_cols];
    alignas(dma_alignment) DeblockMeta meta_cache[meta_per_page];
    alignas(dma_alignment) RateControlState rc;
    alignas(dma_alignment) uint8_t sync_pkt[db_slot_bytes];
    unsigned cached_page;
};
static_assert(sizeof(DeblockScratch) <= 69632);

template<class Access>
void load_meta_row(const Access &dmeta, unsigned cols, unsigned mb_y,
                   DeblockMeta *dst, DeblockScratch &ds) {
    for (unsigned mb_x = 0; mb_x < cols; ++mb_x) {
        const unsigned idx = mb_y * cols + mb_x;
        const unsigned pg = idx / meta_per_page;
        if (pg != ds.cached_page) {
            noc_async_read_page(pg, dmeta, local(ds.meta_cache));
            noc_async_read_barrier();
            invalidate_l1_cache();
            ds.cached_page = pg;
        }
        dst[mb_x] = ds.meta_cache[idx % meta_per_page];
    }
}

template<class Access>
void read_plane_rows_async(const Access &src, const Picture &p, unsigned plane,
                           unsigned first_row, unsigned count, uint8_t *dst) {
    const unsigned stride = p.mb_stride(plane), base_off = p.mb_offset(plane);
    for (unsigned r = 0; r < count; ++r) {
        for (unsigned col = 0; col < stride; col += dma_alignment)
            read_bytes(src, base_off + (first_row + r) * stride + col,
                       dst + r * stride + col, dma_alignment);
    }
}

template<class Access>
void write_plane_rows_async(const Access &dst, const Picture &p, unsigned plane,
                            unsigned first_row, unsigned count, const uint8_t *src) {
    const unsigned stride = p.mb_stride(plane), base_off = p.mb_offset(plane);
    for (unsigned r = 0; r < count; ++r) {
        for (unsigned col = 0; col < stride; col += dma_alignment)
            write_bytes(dst, base_off + (first_row + r) * stride + col,
                        src + r * stride + col, dma_alignment);
    }
}

template<class Access>
bool wait_and_load_top_mb(const Access &sync, unsigned slot_idx, unsigned tag,
                          DeblockScratch &ds, unsigned mb_x,
                          unsigned sy, unsigned su, unsigned sv,
                          uint32_t start_wall, uint32_t budget_units) {
    uint8_t *pkt = ds.sync_pkt;
    const auto *ready = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(pkt + 2 * dma_alignment);
    const unsigned base_off = slot_idx * db_slot_bytes;
    for (;;) {
        read_bytes(sync, base_off + 2 * dma_alignment, pkt + 2 * dma_alignment, dma_alignment);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*ready == tag)
            break;
        if (wall_units() - start_wall >= budget_units)
            return false;
    }
    read_bytes(sync, base_off, pkt, 2 * dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (unsigned r = 0; r < 4; ++r) {
        uint8_t *dy = ds.band_y + r * sy + mb_x * 16;
        const uint8_t *py = pkt + r * 16;
        for (unsigned i = 0; i < 16; ++i) dy[i] = py[i];
        uint8_t *du = ds.band_u + r * su + mb_x * 8;
        uint8_t *dv = ds.band_v + r * sv + mb_x * 8;
        const uint8_t *pu = pkt + 64 + r * 8;
        const uint8_t *pv = pkt + 96 + r * 8;
        for (unsigned i = 0; i < 8; ++i) {
            du[i] = pu[i];
            dv[i] = pv[i];
        }
    }
    return true;
}

template<class Access>
void publish_bottom_mb(const Access &sync, unsigned slot_idx, unsigned tag,
                       DeblockScratch &ds, unsigned mb_x,
                       unsigned sy, unsigned su, unsigned sv) {
    uint8_t *pkt = ds.sync_pkt;
    for (unsigned r = 0; r < 4; ++r) {
        const uint8_t *py = ds.band_y + (16 + r) * sy + mb_x * 16;
        uint8_t *dy = pkt + r * 16;
        for (unsigned i = 0; i < 16; ++i) dy[i] = py[i];
        const uint8_t *pu = ds.band_u + (8 + r) * su + mb_x * 8;
        const uint8_t *pv = ds.band_v + (8 + r) * sv + mb_x * 8;
        uint8_t *du = pkt + 64 + r * 8;
        uint8_t *dv = pkt + 96 + r * 8;
        for (unsigned i = 0; i < 8; ++i) {
            du[i] = pu[i];
            dv[i] = pv[i];
        }
    }
    const unsigned base_off = slot_idx * db_slot_bytes;
    write_bytes(sync, base_off, pkt, 2 * dma_alignment);
    noc_async_write_barrier();
    *reinterpret_cast<volatile uint32_t *>(pkt + 2 * dma_alignment) = tag;
    asm volatile("fence" ::: "memory");
    write_bytes(sync, base_off + 2 * dma_alignment, pkt + 2 * dma_alignment, dma_alignment);
    noc_async_write_barrier();
}

inline void filter_mb_in_band(DeblockScratch &ds, unsigned mb_x, unsigned mb_y,
                              unsigned sy, unsigned su, unsigned sv, int qp,
                              const DeblockMeta *cur_meta, const DeblockMeta *prev_meta) {
    const int l_alpha = deblock_alpha[qp];
    const int l_beta = deblock_beta[qp];
    const int uv_qp = chroma_qp(qp);
    const int c_alpha = deblock_alpha[uv_qp];
    const int c_beta = deblock_beta[uv_qp];

    const DeblockMeta &mq = cur_meta[mb_x];
    unsigned bs_v[4][4]{};
    unsigned bs_h[4][4]{};

    uint8_t *y_cur = ds.band_y + 4 * sy;
    uint8_t *u_cur = ds.band_u + 4 * su;
    uint8_t *v_cur = ds.band_v + 4 * sv;

    // 1. Luma vertical edges (e = 0..3)
    for (unsigned e = 0; e < 4; ++e) {
        if (e == 0 && mb_x == 0) continue;
        const DeblockMeta &mp = (e == 0) ? cur_meta[mb_x - 1] : mq;
        const unsigned pbx = (e == 0) ? 3u : e - 1;
        for (unsigned seg = 0; seg < 4; ++seg) {
            const unsigned bs = derive_bs(mp, mq, pbx, seg, e, seg, e == 0);
            bs_v[e][seg] = bs;
            if (!bs) continue;
            const int tc0 = bs < 4 ? deblock_tc0[bs - 1][qp] : 0;
            for (unsigned dy = 0; dy < 4; ++dy) {
                uint8_t *q0 = y_cur + (seg * 4 + dy) * sy + (mb_x * 16 + e * 4);
                filter_sample_luma(q0, 1, bs, l_alpha, l_beta, tc0);
            }
        }
    }

    // 2. Luma horizontal edges (e = 0..3)
    for (unsigned e = 0; e < 4; ++e) {
        if (e == 0 && mb_y == 0) continue;
        const DeblockMeta &mp = (e == 0) ? prev_meta[mb_x] : mq;
        const unsigned pby = (e == 0) ? 3u : e - 1;
        for (unsigned seg = 0; seg < 4; ++seg) {
            const unsigned bs = derive_bs(mp, mq, seg, pby, seg, e, e == 0);
            bs_h[e][seg] = bs;
            if (!bs) continue;
            const int tc0 = bs < 4 ? deblock_tc0[bs - 1][qp] : 0;
            for (unsigned dx = 0; dx < 4; ++dx) {
                uint8_t *q0 = y_cur + (e * 4) * sy + (mb_x * 16 + seg * 4 + dx);
                filter_sample_luma(q0, int(sy), bs, l_alpha, l_beta, tc0);
            }
        }
    }

    // 3. Chroma U & V vertical + horizontal edges
    for (unsigned plane = 0; plane < 2; ++plane) {
        uint8_t *c_cur = plane ? v_cur : u_cur;
        const unsigned sc = plane ? sv : su;
        for (unsigned ce = 0; ce < 2; ++ce) {
            if (ce == 0 && mb_x == 0) continue;
            const unsigned le = ce * 2;
            for (unsigned seg = 0; seg < 4; ++seg) {
                const unsigned bs = bs_v[le][seg];
                if (!bs) continue;
                const int tc0 = bs < 4 ? deblock_tc0[bs - 1][uv_qp] : 0;
                for (unsigned dy = 0; dy < 2; ++dy) {
                    uint8_t *q0 = c_cur + (seg * 2 + dy) * sc + (mb_x * 8 + ce * 4);
                    filter_sample_chroma(q0, 1, bs, c_alpha, c_beta, tc0);
                }
            }
        }
        for (unsigned ce = 0; ce < 2; ++ce) {
            if (ce == 0 && mb_y == 0) continue;
            const unsigned le = ce * 2;
            for (unsigned seg = 0; seg < 4; ++seg) {
                const unsigned bs = bs_h[le][seg];
                if (!bs) continue;
                const int tc0 = bs < 4 ? deblock_tc0[bs - 1][uv_qp] : 0;
                for (unsigned dx = 0; dx < 2; ++dx) {
                    uint8_t *q0 = c_cur + (ce * 4) * sc + (mb_x * 8 + seg * 2 + dx);
                    filter_sample_chroma(q0, int(sc), bs, c_alpha, c_beta, tc0);
                }
            }
        }
    }
}

}  // namespace

extern "C" void h264enc_thread() {
    Picture p = picture_args();
    const auto unfilt = dram(stream_buffer);
    const auto sync = dram(record_buffer);
    const auto recon = dram(recon_buffer);
    const auto dmeta = dram(dmeta_buffer);
    const auto rc_acc = dram(rc_buffer);
    const uint32_t start_wall = wall_units(), budget = arg(wait_unit);

    cb_reserve_back(scratch_cb, 1);
    auto &ds = *reinterpret_cast<DeblockScratch *>(aligned_slot(get_write_ptr(scratch_cb)));

    // Pass 2 runs after Pass 1 committed rc_commit -> current frame QP is rc.last_qp.
    read_bytes(rc_acc, 0, &ds.rc, dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    ds.cached_page = ~0u;
    p.qp = ds.rc.last_qp;

    const unsigned cols = p.cols(), rows = p.rows();
    const unsigned sy = p.mb_stride(0), su = p.mb_stride(1), sv = p.mb_stride(2);
    const unsigned rank = arg(worker), stride_workers = arg(workers);
    bool aborted = false;

    for (unsigned mb_y = rank; mb_y < rows && !aborted; mb_y += stride_workers) {
        load_meta_row(dmeta, cols, mb_y, ds.meta_row[0], ds);
        if (mb_y > 0)
            load_meta_row(dmeta, cols, mb_y - 1, ds.meta_row[1], ds);

        read_plane_rows_async(unfilt, p, 0, mb_y * 16, 16, ds.band_y + 4 * sy);
        read_plane_rows_async(unfilt, p, 1, mb_y * 8, 8, ds.band_u + 4 * su);
        read_plane_rows_async(unfilt, p, 2, mb_y * 8, 8, ds.band_v + 4 * sv);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const bool has_next_row = (mb_y + 1 < rows);
        for (unsigned mb_x = 0; mb_x < cols; ++mb_x) {
            if (mb_y > 0) {
                if (!wait_and_load_top_mb(sync, (mb_y - 1) * cols + mb_x, p.tag,
                                          ds, mb_x, sy, su, sv, start_wall, budget)) {
                    aborted = true;
                    break;
                }
            }

            filter_mb_in_band(ds, mb_x, mb_y, sy, su, sv, int(p.qp),
                              ds.meta_row[0], ds.meta_row[1]);

            // Once mb_x finishes, mb_x - 1's bottom-4 rows are 100% final for row mb_y + 1.
            if (has_next_row && mb_x > 0)
                publish_bottom_mb(sync, mb_y * cols + (mb_x - 1), p.tag, ds, mb_x - 1, sy, su, sv);
            if (has_next_row && mb_x + 1 == cols)
                publish_bottom_mb(sync, mb_y * cols + mb_x, p.tag, ds, mb_x, sy, su, sv);
        }

        if (aborted) {
            const auto done = dram(completion_buffer);
            alignas(dma_alignment) uint32_t err[dma_alignment / sizeof(uint32_t)]{wait_timeout};
            asm volatile("fence" ::: "memory");
            write_bytes(done, 0, err, dma_alignment);
            noc_async_write_barrier();
        } else {
            // Write strictly disjoint rows to recon in one clean pass per MB row.
            const unsigned y_start = mb_y ? (mb_y * 16 - 4) : 0;
            const unsigned y_count = (mb_y ? 4u : 0u) + (has_next_row ? 12u : 16u);
            const uint8_t *y_src = ds.band_y + (mb_y ? 0u : 4u * sy);
            write_plane_rows_async(recon, p, 0, y_start, y_count, y_src);

            const unsigned uv_start = mb_y ? (mb_y * 8 - 4) : 0;
            const unsigned uv_count = (mb_y ? 4u : 0u) + (has_next_row ? 4u : 8u);
            const uint8_t *u_src = ds.band_u + (mb_y ? 0u : 4u * su);
            const uint8_t *v_src = ds.band_v + (mb_y ? 0u : 4u * sv);
            write_plane_rows_async(recon, p, 1, uv_start, uv_count, u_src);
            write_plane_rows_async(recon, p, 2, uv_start, uv_count, v_src);
            noc_async_write_barrier();
        }
    }
}

void kernel_main() { h264enc_entry(h264enc::reader_stack); }
