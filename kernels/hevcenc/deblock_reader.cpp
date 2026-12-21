// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma GCC optimize("O2")
#include "noc.hpp"
#include "hevc_deblock.hpp"

namespace {
using namespace hevcenc;

constexpr unsigned max_stride_y = max_width;
constexpr unsigned max_stride_uv = max_width / 2;

struct alignas(dma_alignment) DeblockScratch {
    alignas(dma_alignment) uint8_t band_y[24 * max_stride_y];
    alignas(dma_alignment) uint8_t band_u[12 * max_stride_uv];
    alignas(dma_alignment) uint8_t band_v[12 * max_stride_uv];
    alignas(dma_alignment) DeblockMeta meta_row[3][max_cols];
    alignas(dma_alignment) RateControlState rc;
    alignas(dma_alignment) uint32_t sync_top[dma_alignment / 4];
    alignas(dma_alignment) uint32_t sync_bot[dma_alignment / 4];
    alignas(dma_alignment) uint32_t sync_tx[dma_alignment / 4];
};
static_assert(sizeof(DeblockScratch) <= 81920);

inline uint32_t l1_sync_magic0(unsigned tag) { return 0xD3B10C00u ^ tag; }
inline uint32_t l1_sync_magic1(unsigned tag) { return (tag * 2654435761u) ^ 0xA55A5AA5u; }

inline bool wait_l1_flag(volatile tt_l1_ptr uint32_t *flag, uint32_t m0, uint32_t m1,
                         uint32_t start_wall, uint32_t budget) {
    uint32_t spins = 0;
    for (;;) {
        invalidate_l1_cache();
        if (flag[0] == m0 && flag[1] == m1) {
            flag[0] = 0;
            flag[1] = 0;
            return true;
        }
        if (budget && (++spins & 63u) == 0u && uint32_t(wall_units() - start_wall) > budget)
            return false;
        asm volatile("nop");
    }
}

inline void filter_ctu_row_v(uint8_t *cur_y, uint8_t *cur_u, uint8_t *cur_v,
                             const DeblockMeta *meta, unsigned cols,
                             int sy, int su, int sv, int qp, bool do_luma, bool do_chroma) {
    const int beta = hevc_beta_tbl[clamp_int(qp, 0, 51)];
    const int tc1 = hevc_tc_tbl[clamp_int(qp, 0, 53)];
    const int tc2 = hevc_tc_tbl[clamp_int(qp + 2, 0, 53)];
    const int tc_c = do_chroma ? hevc_tc_tbl[clamp_int(chroma_qp(qp) + 2, 0, 53)] : 0;
    for (unsigned cx = 0; cx < cols; ++cx) {
        const DeblockMeta &cur = meta[cx];
        if (cx > 0) {
            const DeblockMeta &left = meta[cx - 1];
            const unsigned bs_top = hevc_bs_edge(left, 1, cur, 0, true);
            const unsigned bs_bot = hevc_bs_edge(left, 3, cur, 2, true);
            if (bs_top) {
                const int tc = (bs_top == 2u) ? tc2 : tc1;
                deblock_luma_4_v(cur_y + 0 * sy + int(cx) * 16, sy, beta, tc);
                deblock_luma_4_v(cur_y + 4 * sy + int(cx) * 16, sy, beta, tc);
                if (bs_top == 2u && tc_c) {
                    deblock_chroma_4_v(cur_u + 0 * su + int(cx) * 8, su, tc_c);
                    deblock_chroma_4_v(cur_v + 0 * sv + int(cx) * 8, sv, tc_c);
                }
            }
            if (bs_bot) {
                const int tc = (bs_bot == 2u) ? tc2 : tc1;
                deblock_luma_4_v(cur_y + 8 * sy + int(cx) * 16, sy, beta, tc);
                deblock_luma_4_v(cur_y + 12 * sy + int(cx) * 16, sy, beta, tc);
                if (bs_bot == 2u && tc_c) {
                    deblock_chroma_4_v(cur_u + 4 * su + int(cx) * 8, su, tc_c);
                    deblock_chroma_4_v(cur_v + 4 * sv + int(cx) * 8, sv, tc_c);
                }
            }
        }
        if (do_luma && (cur.is_intra || cur.cbf_y_quad || cur.part_mode == 2u)) {
            const bool v_pu = (cur.part_mode == 2u);
            const unsigned bs_top = hevc_bs_edge(cur, 0, cur, 1, v_pu);
            const unsigned bs_bot = hevc_bs_edge(cur, 2, cur, 3, v_pu);
            if (bs_top) {
                const int tc = (bs_top == 2u) ? tc2 : tc1;
                deblock_luma_4_v(cur_y + 0 * sy + int(cx) * 16 + 8, sy, beta, tc);
                deblock_luma_4_v(cur_y + 4 * sy + int(cx) * 16 + 8, sy, beta, tc);
            }
            if (bs_bot) {
                const int tc = (bs_bot == 2u) ? tc2 : tc1;
                deblock_luma_4_v(cur_y + 8 * sy + int(cx) * 16 + 8, sy, beta, tc);
                deblock_luma_4_v(cur_y + 12 * sy + int(cx) * 16 + 8, sy, beta, tc);
            }
        }
    }
}

inline void filter_ctu_row_h(const DeblockScratch &ds, uint8_t *cur_y, uint8_t *cur_u, uint8_t *cur_v,
                             unsigned cy, unsigned rows, unsigned cols,
                             int sy, int su, int sv, int qp, bool do_luma, bool do_chroma) {
    const int beta = hevc_beta_tbl[clamp_int(qp, 0, 51)];
    const int tc1 = hevc_tc_tbl[clamp_int(qp, 0, 53)];
    const int tc2 = hevc_tc_tbl[clamp_int(qp + 2, 0, 53)];
    const int tc_c = do_chroma ? hevc_tc_tbl[clamp_int(chroma_qp(qp) + 2, 0, 53)] : 0;
    for (unsigned cx = 0; cx < cols; ++cx) {
        const DeblockMeta &cur = ds.meta_row[1][cx];
        if (cy > 0) {
            const DeblockMeta &above = ds.meta_row[0][cx];
            const unsigned bs_l = hevc_bs_edge(above, 2, cur, 0, true);
            const unsigned bs_r = hevc_bs_edge(above, 3, cur, 1, true);
            if (bs_l) {
                const int tc = (bs_l == 2u) ? tc2 : tc1;
                deblock_luma_4_h(cur_y + int(cx) * 16 + 0, sy, beta, tc);
                deblock_luma_4_h(cur_y + int(cx) * 16 + 4, sy, beta, tc);
                if (bs_l == 2u && tc_c) {
                    deblock_chroma_4_h(cur_u + int(cx) * 8 + 0, su, tc_c);
                    deblock_chroma_4_h(cur_v + int(cx) * 8 + 0, sv, tc_c);
                }
            }
            if (bs_r) {
                const int tc = (bs_r == 2u) ? tc2 : tc1;
                deblock_luma_4_h(cur_y + int(cx) * 16 + 8, sy, beta, tc);
                deblock_luma_4_h(cur_y + int(cx) * 16 + 12, sy, beta, tc);
                if (bs_r == 2u && tc_c) {
                    deblock_chroma_4_h(cur_u + int(cx) * 8 + 4, su, tc_c);
                    deblock_chroma_4_h(cur_v + int(cx) * 8 + 4, sv, tc_c);
                }
            }
        }
        if (do_luma && (cur.is_intra || cur.cbf_y_quad || cur.part_mode == 1u)) {
            const bool h_pu = (cur.part_mode == 1u);
            const unsigned bs_l = hevc_bs_edge(cur, 0, cur, 2, h_pu);
            const unsigned bs_r = hevc_bs_edge(cur, 1, cur, 3, h_pu);
            if (bs_l) {
                const int tc = (bs_l == 2u) ? tc2 : tc1;
                deblock_luma_4_h(cur_y + 8 * sy + int(cx) * 16 + 0, sy, beta, tc);
                deblock_luma_4_h(cur_y + 8 * sy + int(cx) * 16 + 4, sy, beta, tc);
            }
            if (bs_r) {
                const int tc = (bs_r == 2u) ? tc2 : tc1;
                deblock_luma_4_h(cur_y + 8 * sy + int(cx) * 16 + 8, sy, beta, tc);
                deblock_luma_4_h(cur_y + 8 * sy + int(cx) * 16 + 12, sy, beta, tc);
            }
        }
        if (cy + 1 < rows) {
            const DeblockMeta &below = ds.meta_row[2][cx];
            const unsigned bs_l = hevc_bs_edge(cur, 2, below, 0, true);
            const unsigned bs_r = hevc_bs_edge(cur, 3, below, 1, true);
            if (bs_l) {
                const int tc = (bs_l == 2u) ? tc2 : tc1;
                deblock_luma_4_h(cur_y + 16 * sy + int(cx) * 16 + 0, sy, beta, tc);
                deblock_luma_4_h(cur_y + 16 * sy + int(cx) * 16 + 4, sy, beta, tc);
                if (bs_l == 2u && tc_c) {
                    deblock_chroma_4_h(cur_u + 8 * su + int(cx) * 8 + 0, su, tc_c);
                    deblock_chroma_4_h(cur_v + 8 * sv + int(cx) * 8 + 0, sv, tc_c);
                }
            }
            if (bs_r) {
                const int tc = (bs_r == 2u) ? tc2 : tc1;
                deblock_luma_4_h(cur_y + 16 * sy + int(cx) * 16 + 8, sy, beta, tc);
                deblock_luma_4_h(cur_y + 16 * sy + int(cx) * 16 + 12, sy, beta, tc);
                if (bs_r == 2u && tc_c) {
                    deblock_chroma_4_h(cur_u + 8 * su + int(cx) * 8 + 4, su, tc_c);
                    deblock_chroma_4_h(cur_v + 8 * sv + int(cx) * 8 + 4, sv, tc_c);
                }
            }
        }
    }
}

template<class Access>
void load_meta_row_async(const Access &dmeta, const Picture &p, unsigned cy,
                         DeblockMeta *dst) {
    const unsigned row_stride = p.dmeta_row_stride();
    read_range(dmeta, cy * row_stride, dst, row_stride);
}

template<class Access>
void read_plane_rows_async(const Access &src, const Picture &p, unsigned plane,
                           unsigned first_row, unsigned count, uint8_t *dst) {
    const unsigned stride = p.ctu_stride(plane), base_off = p.ctu_offset(plane);
    read_range(src, base_off + first_row * stride, dst, count * stride);
}

template<class Access>
void write_plane_rows_async(const Access &dst, const Picture &p, unsigned plane,
                            unsigned first_row, unsigned count, const uint8_t *src) {
    const unsigned stride = p.ctu_stride(plane), base_off = p.ctu_offset(plane);
    write_range(dst, base_off + first_row * stride, src, count * stride);
}

}  // namespace

extern "C" void hevcenc_thread() {
    const Picture p = picture_args();
    const auto unfilt = dram(stream_buffer);
    const auto recon = dram(recon_buffer);
    const auto dmeta = dram(dmeta_buffer);
    const auto rc_buf = dram(rc_buffer);
    const unsigned wid = arg(worker_id), wcnt = arg(worker_count), pass = arg(db_pass);

    cb_reserve_back(scratch_cb, 1);
    auto &ds = *reinterpret_cast<DeblockScratch *>(aligned_slot(get_write_ptr(scratch_cb)));
    read_bytes(rc_buf, 0, &ds.rc, sizeof(ds.rc));
    noc_async_read_barrier();
    invalidate_l1_cache();

    const unsigned cols = p.cols(), rows = p.rows();
    const int sy = int(p.ctu_stride(0)), su = int(p.ctu_stride(1)), sv = int(p.ctu_stride(2));
    const int qp = int(ds.rc.last_qp);
    const bool do_luma = hevc_beta_tbl[clamp_int(qp, 0, 51)] != 0;
    const bool do_chroma = hevc_tc_tbl[clamp_int(chroma_qp(qp) + 2, 0, 53)] != 0;

    if (pass == 2) {
        // Fused single-pass V+H deblock (1 core per CTU row, direct L1-to-L1 NoC halo exchange, zero intermediate DRAM!).
        if (wid >= rows) return;
        const unsigned cy = wid;
        uint8_t *cur_y = ds.band_y + 4 * sy;
        uint8_t *cur_u = ds.band_u + 2 * su;
        uint8_t *cur_v = ds.band_v + 2 * sv;
        if (do_luma || do_chroma) {
            if (cy > 0) load_meta_row_async(dmeta, p, cy - 1, ds.meta_row[0]);
            load_meta_row_async(dmeta, p, cy, ds.meta_row[1]);
            if (cy + 1 < rows) load_meta_row_async(dmeta, p, cy + 1, ds.meta_row[2]);
        }
        read_plane_rows_async(unfilt, p, 0, cy * 16, 16, cur_y);
        read_plane_rows_async(unfilt, p, 1, cy * 8, 8, cur_u);
        read_plane_rows_async(unfilt, p, 2, cy * 8, 8, cur_v);
        noc_async_read_barrier();
        invalidate_l1_cache();

        if (do_luma || do_chroma) {
            filter_ctu_row_v(cur_y, cur_u, cur_v, ds.meta_row[1], cols, sy, su, sv, qp, do_luma, do_chroma);
            asm volatile("fence" ::: "memory");

            const uint32_t prev_x = arg(db_prev_noc_x), prev_y = arg(db_prev_noc_y);
            const uint32_t next_x = arg(db_next_noc_x), next_y = arg(db_next_noc_y);
            if (cy > 0) {
                noc_async_write(local(cur_y), get_noc_addr(prev_x, prev_y, local(ds.band_y + 20 * sy)), 4u * unsigned(sy));
                noc_async_write(local(cur_u), get_noc_addr(prev_x, prev_y, local(ds.band_u + 10 * su)), 2u * unsigned(su));
                noc_async_write(local(cur_v), get_noc_addr(prev_x, prev_y, local(ds.band_v + 10 * sv)), 2u * unsigned(sv));
            }
            if (cy + 1 < rows) {
                noc_async_write(local(cur_y + 12 * sy), get_noc_addr(next_x, next_y, local(ds.band_y)), 4u * unsigned(sy));
                noc_async_write(local(cur_u + 6 * su), get_noc_addr(next_x, next_y, local(ds.band_u)), 2u * unsigned(su));
                noc_async_write(local(cur_v + 6 * sv), get_noc_addr(next_x, next_y, local(ds.band_v)), 2u * unsigned(sv));
            }
            if (cy > 0 || cy + 1 < rows) {
                noc_async_write_barrier();
                const uint32_t m0 = l1_sync_magic0(p.tag), m1 = l1_sync_magic1(p.tag);
                ds.sync_tx[0] = m0;
                ds.sync_tx[1] = m1;
                asm volatile("fence" ::: "memory");
                if (cy > 0)
                    noc_async_write(local(ds.sync_tx), get_noc_addr(prev_x, prev_y, local(ds.sync_bot)), dma_alignment);
                if (cy + 1 < rows)
                    noc_async_write(local(ds.sync_tx), get_noc_addr(next_x, next_y, local(ds.sync_top)), dma_alignment);

                const uint32_t start_wall = wall_units(), budget = arg(wait_unit);
                if (cy > 0)
                    wait_l1_flag(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ds.sync_top), m0, m1, start_wall, budget);
                if (cy + 1 < rows)
                    wait_l1_flag(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ds.sync_bot), m0, m1, start_wall, budget);
            }
            filter_ctu_row_h(ds, cur_y, cur_u, cur_v, cy, rows, cols, sy, su, sv, qp, do_luma, do_chroma);
        }

        write_plane_rows_async(recon, p, 0, cy * 16, 16, cur_y);
        write_plane_rows_async(recon, p, 1, cy * 8, 8, cur_u);
        write_plane_rows_async(recon, p, 2, cy * 8, 8, cur_v);
        noc_async_write_barrier();
        return;
    }

    if (pass == 0) {
        if (!do_luma && !do_chroma) return;
        // Pass 2A: All vertical 8x8 edges across all CTU rows in parallel (1 read barrier + 1 write barrier/row).
        uint8_t *cur_y = ds.band_y;
        uint8_t *cur_u = ds.band_u;
        uint8_t *cur_v = ds.band_v;
        for (unsigned cy = wid; cy < rows; cy += wcnt) {
            load_meta_row_async(dmeta, p, cy, ds.meta_row[0]);
            read_plane_rows_async(unfilt, p, 0, cy * 16, 16, cur_y);
            read_plane_rows_async(unfilt, p, 1, cy * 8, 8, cur_u);
            read_plane_rows_async(unfilt, p, 2, cy * 8, 8, cur_v);
            noc_async_read_barrier();
            invalidate_l1_cache();

            filter_ctu_row_v(cur_y, cur_u, cur_v, ds.meta_row[0], cols, sy, su, sv, qp, do_luma, do_chroma);

            write_plane_rows_async(unfilt, p, 0, cy * 16, 16, cur_y);
            write_plane_rows_async(unfilt, p, 1, cy * 8, 8, cur_u);
            write_plane_rows_async(unfilt, p, 2, cy * 8, 8, cur_v);
            noc_async_write_barrier();
        }
        return;
    }

    // Pass 2B: All horizontal 8x8 edges across all CTU rows in parallel (1 read barrier + 1 write barrier/row).
    uint8_t *cur_y = ds.band_y + 4 * sy;
    uint8_t *cur_u = ds.band_u + 2 * su;
    uint8_t *cur_v = ds.band_v + 2 * sv;

    for (unsigned cy = wid; cy < rows; cy += wcnt) {
        if (do_luma || do_chroma) {
            if (cy > 0) load_meta_row_async(dmeta, p, cy - 1, ds.meta_row[0]);
            load_meta_row_async(dmeta, p, cy, ds.meta_row[1]);
            if (cy + 1 < rows) load_meta_row_async(dmeta, p, cy + 1, ds.meta_row[2]);
        }

        const unsigned y_first = cy > 0 ? (cy * 16 - 4) : 0u;
        const unsigned y_count = 16u + (cy > 0 ? 4u : 0u) + (cy + 1 < rows ? 4u : 0u);
        uint8_t *y_dst = cy > 0 ? ds.band_y : cur_y;
        read_plane_rows_async(unfilt, p, 0, y_first, y_count, y_dst);

        const unsigned uv_first = cy > 0 ? (cy * 8 - 2) : 0u;
        const unsigned uv_count = 8u + (cy > 0 ? 2u : 0u) + (cy + 1 < rows ? 2u : 0u);
        uint8_t *u_dst = cy > 0 ? ds.band_u : cur_u;
        uint8_t *v_dst = cy > 0 ? ds.band_v : cur_v;
        read_plane_rows_async(unfilt, p, 1, uv_first, uv_count, u_dst);
        read_plane_rows_async(unfilt, p, 2, uv_first, uv_count, v_dst);
        noc_async_read_barrier();
        invalidate_l1_cache();

        if (do_luma || do_chroma)
            filter_ctu_row_h(ds, cur_y, cur_u, cur_v, cy, rows, cols, sy, su, sv, qp, do_luma, do_chroma);

        write_plane_rows_async(recon, p, 0, cy * 16, 16, cur_y);
        write_plane_rows_async(recon, p, 1, cy * 8, 8, cur_u);
        write_plane_rows_async(recon, p, 2, cy * 8, 8, cur_v);
        noc_async_write_barrier();
    }
}

void kernel_main() { hevcenc_entry<hevcenc::reader_stack_cb>(hevcenc::reader_stack); }
