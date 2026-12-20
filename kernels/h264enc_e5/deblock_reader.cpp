// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Multi-core 2-MB wavefront H.264 section 8.7 in-loop deblocking.

#include "noc.hpp"
#include "deblock.hpp"

namespace {
using namespace h264enc;

constexpr unsigned max_stride_y = max_width;
constexpr unsigned max_stride_uv = max_width / 2;
constexpr unsigned db_slot_bytes = 256;

struct alignas(dma_alignment) DeblockScratch {
    alignas(dma_alignment) uint8_t band_y[20 * max_stride_y];
    alignas(dma_alignment) uint8_t band_u[12 * max_stride_uv];
    alignas(dma_alignment) uint8_t band_v[12 * max_stride_uv];
    alignas(dma_alignment) DeblockMeta meta_row[2][max_cols];
    alignas(dma_alignment) RateControlState rc;
    alignas(dma_alignment) uint8_t sync_pkt[2][db_slot_bytes];
    alignas(dma_alignment) uint8_t sync_ring[max_cols][db_slot_bytes];
};
static_assert(sizeof(DeblockScratch) <= 102400);

template<class Access>
void load_meta_row_async(const Access &dmeta, const Picture &p, unsigned mb_y, DeblockMeta *dst) {
    const unsigned stride = p.dmeta_row_stride();
    read_range(dmeta, mb_y * stride, dst, stride);
}

template<class Access>
void read_plane_rows_async(const Access &src, const Picture &p, unsigned plane,
                           unsigned first_row, unsigned count, uint8_t *dst) {
    const unsigned stride = p.mb_stride(plane), base_off = p.mb_offset(plane);
    read_range(src, base_off + first_row * stride, dst, count * stride);
}

template<class Access>
void write_plane_rows_async(const Access &dst, const Picture &p, unsigned plane,
                            unsigned first_row, unsigned count, const uint8_t *src) {
    const unsigned stride = p.mb_stride(plane), base_off = p.mb_offset(plane);
    write_range(dst, base_off + first_row * stride, src, count * stride);
}

inline uint32_t l1_sync_magic0(unsigned tag) { return 0xD3B10C00u ^ tag; }
inline uint32_t l1_sync_magic1(unsigned tag) { return (tag * 2654435761u) ^ 0xA55A5AA5u; }

inline void unpack_top_mb_pixels(const uint8_t *pix, DeblockScratch &ds, unsigned mb_x,
                                 unsigned sy, unsigned su, unsigned sv) {
    for (unsigned r = 0; r < 4; ++r) {
        auto *dy = reinterpret_cast<uint32_t *>(ds.band_y + r * sy + mb_x * 16);
        const auto *py = reinterpret_cast<const uint32_t *>(pix + r * 16);
        dy[0] = py[0]; dy[1] = py[1]; dy[2] = py[2]; dy[3] = py[3];
        auto *du = reinterpret_cast<uint32_t *>(ds.band_u + r * su + mb_x * 8);
        auto *dv = reinterpret_cast<uint32_t *>(ds.band_v + r * sv + mb_x * 8);
        const auto *pu = reinterpret_cast<const uint32_t *>(pix + 64 + r * 8);
        const auto *pv = reinterpret_cast<const uint32_t *>(pix + 96 + r * 8);
        du[0] = pu[0]; du[1] = pu[1];
        dv[0] = pv[0]; dv[1] = pv[1];
    }
}

inline void pack_bottom_mb_pixels(uint8_t *pix, const DeblockScratch &ds, unsigned mb_x,
                                  unsigned sy, unsigned su, unsigned sv) {
    for (unsigned r = 0; r < 4; ++r) {
        const auto *py = reinterpret_cast<const uint32_t *>(ds.band_y + (16 + r) * sy + mb_x * 16);
        auto *dy = reinterpret_cast<uint32_t *>(pix + r * 16);
        dy[0] = py[0]; dy[1] = py[1]; dy[2] = py[2]; dy[3] = py[3];
        const auto *pu = reinterpret_cast<const uint32_t *>(ds.band_u + (8 + r) * su + mb_x * 8);
        const auto *pv = reinterpret_cast<const uint32_t *>(ds.band_v + (8 + r) * sv + mb_x * 8);
        auto *du = reinterpret_cast<uint32_t *>(pix + 64 + r * 8);
        auto *dv = reinterpret_cast<uint32_t *>(pix + 96 + r * 8);
        du[0] = pu[0]; du[1] = pu[1];
        dv[0] = pv[0]; dv[1] = pv[1];
    }
}

// Direct L1-to-L1 NoC consumer: polls local ds.sync_ring[mb_x] with zero NoC/DRAM reads.
inline bool wait_and_load_top_mb_l1(unsigned tag, DeblockScratch &ds, unsigned mb_x,
                                    unsigned sy, unsigned su, unsigned sv,
                                    uint32_t start_wall, uint32_t budget_units) {
    uint8_t *slot = ds.sync_ring[mb_x];
    auto *ready = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(slot);
    const uint32_t m0 = l1_sync_magic0(tag), m1 = l1_sync_magic1(tag);
    for (;;) {
        invalidate_l1_cache();
        if (ready[0] == m0 && ready[1] == m1)
            break;
        if (wall_units() - start_wall >= budget_units)
            return false;
        asm volatile("nop");
    }
    unpack_top_mb_pixels(slot + dma_alignment, ds, mb_x, sy, su, sv);
    ready[0] = 0;
    ready[1] = 0;
    return true;
}

// Direct L1-to-L1 NoC producer: pushes 128B pixels + 64B 64-bit magic tag directly to core (rank+1)'s L1.
inline void publish_bottom_mb_l1(uint32_t next_noc_x, uint32_t next_noc_y, unsigned tag,
                                 DeblockScratch &ds, unsigned mb_x,
                                 unsigned sy, unsigned su, unsigned sv) {
    noc_async_write_barrier();
    uint8_t *pkt = ds.sync_pkt[1];
    uint8_t *pix = pkt + dma_alignment;
    pack_bottom_mb_pixels(pix, ds, mb_x, sy, su, sv);
    const uint64_t dst_noc = get_noc_addr(next_noc_x, next_noc_y, local(ds.sync_ring[mb_x]));
    asm volatile("fence" ::: "memory");
    noc_async_write(local(pix), dst_noc + dma_alignment, 2 * dma_alignment);
    noc_async_write_barrier();
    auto *hdr = reinterpret_cast<volatile uint32_t *>(pkt);
    hdr[0] = l1_sync_magic0(tag);
    hdr[1] = l1_sync_magic1(tag);
    asm volatile("fence" ::: "memory");
    noc_async_write(local(pkt), dst_noc, dma_alignment);
}

// Slot layout (256 B): [0..63]=tag, [64..191]=bottom 4 rows Y/U/V pixels.
// Producer writes pixels (+64), drains write barrier, then writes tag (+0).
// Consumer reads 192 B (+0..+191) in ONE single read: beat 0 observes tag before beats 2..5 read pixels.
template<class Access>
bool wait_and_load_top_mb(const Access &sync, unsigned slot_idx, unsigned tag,
                          DeblockScratch &ds, unsigned mb_x,
                          unsigned sy, unsigned su, unsigned sv,
                          uint32_t start_wall, uint32_t budget_units) {
    uint8_t *pkt = ds.sync_pkt[0];
    const auto *ready = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(pkt);
    const unsigned base_off = slot_idx * db_slot_bytes;
    for (;;) {
        read_bytes(sync, base_off, pkt, 3 * dma_alignment);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*ready == tag)
            break;
        if (wall_units() - start_wall >= budget_units)
            return false;
    }
    unpack_top_mb_pixels(pkt + dma_alignment, ds, mb_x, sy, su, sv);
    return true;
}

template<class Access>
void publish_bottom_mb(const Access &sync, unsigned slot_idx, unsigned tag,
                       DeblockScratch &ds, unsigned mb_x,
                       unsigned sy, unsigned su, unsigned sv) {
    // Use sync_pkt[1] (disjoint from wait_and_load_top_mb's sync_pkt[0]).
    // Drain any prior async tag write before reusing sync_pkt[1] for this MB.
    noc_async_write_barrier();
    uint8_t *pkt = ds.sync_pkt[1];
    uint8_t *pix = pkt + dma_alignment;
    pack_bottom_mb_pixels(pix, ds, mb_x, sy, su, sv);
    const unsigned base_off = slot_idx * db_slot_bytes;
    write_bytes(sync, base_off + dma_alignment, pix, 2 * dma_alignment);
    noc_async_write_barrier();
    *reinterpret_cast<volatile uint32_t *>(pkt) = tag;
    write_bytes(sync, base_off, pkt, dma_alignment);
}

inline void filter_mb_in_band(DeblockScratch &ds, unsigned mb_x, unsigned mb_y,
                              unsigned sy, unsigned su, unsigned sv, int qp,
                              const DeblockMeta *cur_meta, const DeblockMeta *prev_meta) {
    const int l_alpha = deblock_alpha[qp];
    const int l_beta = deblock_beta[qp];
    const int uv_qp = chroma_qp(qp);
    const int c_alpha = deblock_alpha[uv_qp];
    const int c_beta = deblock_beta[uv_qp];
    if (!l_alpha && !c_alpha) return;

    const DeblockMeta &mq = cur_meta[mb_x];
    const bool has_inner = mq.is_intra || mq.nz_mask_lo || mq.nz_mask_hi || mq.part_mode;
    const unsigned e_limit = has_inner ? 4u : 1u;
    uint8_t bs_v[4][4]{};
    uint8_t bs_h[4][4]{};
    unsigned cv_mask = 0, ch_mask = 0;

    uint8_t *y_cur = ds.band_y + 4 * sy;
    uint8_t *u_cur = ds.band_u + 4 * su;
    uint8_t *v_cur = ds.band_v + 4 * sv;

    for (unsigned e = 0; e < e_limit; ++e) {
        if (e == 0 && mb_x == 0) continue;
        const DeblockMeta &mp = (e == 0) ? cur_meta[mb_x - 1] : mq;
        const unsigned pbx = (e == 0) ? 3u : e - 1;
        for (unsigned seg = 0; seg < 4; ++seg) {
            const unsigned bs = derive_bs(mp, mq, pbx, seg, e, seg, e == 0);
            bs_v[e][seg] = uint8_t(bs);
            if (!bs) continue;
            if ((e & 1u) == 0u) cv_mask |= (1u << (e >> 1));
            const int tc0 = bs < 4 ? deblock_tc0[bs - 1][qp] : 0;
            uint8_t *q0 = y_cur + (seg * 4) * sy + (mb_x * 16 + e * 4);
            filter_sample_luma(q0, 1, bs, l_alpha, l_beta, tc0); q0 += sy;
            filter_sample_luma(q0, 1, bs, l_alpha, l_beta, tc0); q0 += sy;
            filter_sample_luma(q0, 1, bs, l_alpha, l_beta, tc0); q0 += sy;
            filter_sample_luma(q0, 1, bs, l_alpha, l_beta, tc0);
        }
    }

    for (unsigned e = 0; e < e_limit; ++e) {
        if (e == 0 && mb_y == 0) continue;
        const DeblockMeta &mp = (e == 0) ? prev_meta[mb_x] : mq;
        const unsigned pby = (e == 0) ? 3u : e - 1;
        for (unsigned seg = 0; seg < 4; ++seg) {
            const unsigned bs = derive_bs(mp, mq, seg, pby, seg, e, e == 0);
            bs_h[e][seg] = uint8_t(bs);
            if (!bs) continue;
            if ((e & 1u) == 0u) ch_mask |= (1u << (e >> 1));
            const int tc0 = bs < 4 ? deblock_tc0[bs - 1][qp] : 0;
            uint8_t *q0 = y_cur + (e * 4) * sy + (mb_x * 16 + seg * 4);
            filter_sample_luma(q0 + 0, int(sy), bs, l_alpha, l_beta, tc0);
            filter_sample_luma(q0 + 1, int(sy), bs, l_alpha, l_beta, tc0);
            filter_sample_luma(q0 + 2, int(sy), bs, l_alpha, l_beta, tc0);
            filter_sample_luma(q0 + 3, int(sy), bs, l_alpha, l_beta, tc0);
        }
    }

    if (cv_mask | ch_mask) {
        for (unsigned plane = 0; plane < 2; ++plane) {
            uint8_t *c_cur = plane ? v_cur : u_cur;
            const unsigned sc = plane ? sv : su;
            for (unsigned ce = 0; ce < 2; ++ce) {
                if (!(cv_mask & (1u << ce))) continue;
                const unsigned le = ce * 2;
                for (unsigned seg = 0; seg < 4; ++seg) {
                    const unsigned bs = bs_v[le][seg];
                    if (!bs) continue;
                    const int tc0 = bs < 4 ? deblock_tc0[bs - 1][uv_qp] : 0;
                    uint8_t *q0 = c_cur + (seg * 2) * sc + (mb_x * 8 + ce * 4);
                    filter_sample_chroma(q0, 1, bs, c_alpha, c_beta, tc0);
                    filter_sample_chroma(q0 + sc, 1, bs, c_alpha, c_beta, tc0);
                }
            }
            for (unsigned ce = 0; ce < 2; ++ce) {
                if (!(ch_mask & (1u << ce))) continue;
                const unsigned le = ce * 2;
                for (unsigned seg = 0; seg < 4; ++seg) {
                    const unsigned bs = bs_h[le][seg];
                    if (!bs) continue;
                    const int tc0 = bs < 4 ? deblock_tc0[bs - 1][uv_qp] : 0;
                    uint8_t *q0 = c_cur + (ce * 4) * sc + (mb_x * 8 + seg * 2);
                    filter_sample_chroma(q0, int(sc), bs, c_alpha, c_beta, tc0);
                    filter_sample_chroma(q0 + 1, int(sc), bs, c_alpha, c_beta, tc0);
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

    read_bytes(rc_acc, 0, &ds.rc, dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    p.qp = ds.rc.last_qp;

    const unsigned cols = p.cols(), rows = p.rows();
    const unsigned sy = p.mb_stride(0), su = p.mb_stride(1), sv = p.mb_stride(2);
    const unsigned rank = arg(worker), stride_workers = arg(workers);
    const bool use_l1_sync = (arg(output_pages) != 0) && (stride_workers >= rows);
    const uint32_t next_noc_x = arg(slice_id), next_noc_y = arg(num_slices);
    bool aborted = false;

    for (unsigned mb_y = rank; mb_y < rows && !aborted; mb_y += stride_workers) {
        load_meta_row_async(dmeta, p, mb_y, ds.meta_row[0]);
        if (mb_y > 0)
            load_meta_row_async(dmeta, p, mb_y - 1, ds.meta_row[1]);
        read_plane_rows_async(unfilt, p, 0, mb_y * 16, 16, ds.band_y + 4 * sy);
        read_plane_rows_async(unfilt, p, 1, mb_y * 8, 8, ds.band_u + 4 * su);
        read_plane_rows_async(unfilt, p, 2, mb_y * 8, 8, ds.band_v + 4 * sv);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const bool has_next_row = (mb_y + 1 < rows);
        const bool l1_push = use_l1_sync && has_next_row && (next_noc_x != 0xffffffffu);
        for (unsigned mb_x = 0; mb_x < cols; ++mb_x) {
            if (mb_y > 0) {
                const bool ok = use_l1_sync
                    ? wait_and_load_top_mb_l1(p.tag, ds, mb_x, sy, su, sv, start_wall, budget)
                    : wait_and_load_top_mb(sync, (mb_y - 1) * cols + mb_x, p.tag,
                                           ds, mb_x, sy, su, sv, start_wall, budget);
                if (!ok) {
                    aborted = true;
                    break;
                }
            }

            filter_mb_in_band(ds, mb_x, mb_y, sy, su, sv, int(p.qp),
                              ds.meta_row[0], ds.meta_row[1]);

            if (has_next_row && mb_x > 0) {
                if (l1_push)
                    publish_bottom_mb_l1(next_noc_x, next_noc_y, p.tag, ds, mb_x - 1, sy, su, sv);
                else
                    publish_bottom_mb(sync, mb_y * cols + (mb_x - 1), p.tag, ds, mb_x - 1, sy, su, sv);
            }
            if (has_next_row && mb_x + 1 == cols) {
                if (l1_push)
                    publish_bottom_mb_l1(next_noc_x, next_noc_y, p.tag, ds, mb_x, sy, su, sv);
                else
                    publish_bottom_mb(sync, mb_y * cols + mb_x, p.tag, ds, mb_x, sy, su, sv);
            }
        }

        if (aborted) {
            const auto done = dram(completion_buffer);
            alignas(dma_alignment) uint32_t err[dma_alignment / sizeof(uint32_t)]{wait_timeout};
            write_bytes(done, 0, err, dma_alignment);
            noc_async_write_barrier();
        } else {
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
