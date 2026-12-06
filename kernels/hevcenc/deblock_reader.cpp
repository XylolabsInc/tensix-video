// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "noc.hpp"
#include "hevc_deblock.hpp"

namespace {
using namespace hevcenc;

constexpr unsigned max_stride_y = max_width;
constexpr unsigned max_stride_uv = max_width / 2;
constexpr unsigned meta_per_page = page_size / sizeof(DeblockMeta);

struct alignas(dma_alignment) DeblockScratch {
    alignas(dma_alignment) uint8_t band_y[24 * max_stride_y];
    alignas(dma_alignment) uint8_t band_u[12 * max_stride_uv];
    alignas(dma_alignment) uint8_t band_v[12 * max_stride_uv];
    DeblockMeta meta_row[3][max_cols];
    alignas(dma_alignment) DeblockMeta meta_cache[meta_per_page];
    alignas(dma_alignment) RateControlState rc;
    unsigned cached_page;
};
static_assert(sizeof(DeblockScratch) <= 81920);

template<class Access>
void load_meta_row(const Access &dmeta, const Picture &p, unsigned cy,
                   DeblockMeta *dst, DeblockScratch &ds) {
    const unsigned row_stride = p.dmeta_row_stride();
    const unsigned base = cy * row_stride;
    for (unsigned off = 0; off < row_stride; off += dma_alignment)
        read_bytes(dmeta, base + off, reinterpret_cast<uint8_t *>(ds.meta_cache) + off, dma_alignment);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const unsigned cols = p.cols();
    for (unsigned cx = 0; cx < cols; ++cx) dst[cx] = ds.meta_cache[cx];
}

template<class Access>
void read_plane_rows(const Access &src, const Picture &p, unsigned plane,
                     unsigned first_row, unsigned count, uint8_t *dst) {
    const unsigned stride = p.ctu_stride(plane), base_off = p.ctu_offset(plane);
    for (unsigned r = 0; r < count; ++r) {
        for (unsigned col = 0; col < stride; col += dma_alignment)
            read_bytes(src, base_off + (first_row + r) * stride + col,
                       dst + r * stride + col, dma_alignment);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
}

template<class Access>
void write_plane_rows(const Access &dst, const Picture &p, unsigned plane,
                      unsigned first_row, unsigned count, const uint8_t *src) {
    const unsigned stride = p.ctu_stride(plane), base_off = p.ctu_offset(plane);
    for (unsigned r = 0; r < count; ++r) {
        for (unsigned col = 0; col < stride; col += dma_alignment)
            write_bytes(dst, base_off + (first_row + r) * stride + col,
                        src + r * stride + col, dma_alignment);
    }
    noc_async_write_barrier();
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
    ds.cached_page = ~0u;
    read_bytes(rc_buf, 0, &ds.rc, sizeof(ds.rc));
    noc_async_read_barrier();
    invalidate_l1_cache();

    const unsigned cols = p.cols(), rows = p.rows();
    const int sy = int(p.ctu_stride(0)), su = int(p.ctu_stride(1)), sv = int(p.ctu_stride(2));
    const int qp = int(ds.rc.last_qp);

    if (pass == 0) {
        // Pass 2A: All vertical 8x8 edges across all CTU rows in parallel (strictly independent, zero waits).
        uint8_t *cur_y = ds.band_y;
        uint8_t *cur_u = ds.band_u;
        uint8_t *cur_v = ds.band_v;
        for (unsigned cy = wid; cy < rows; cy += wcnt) {
            load_meta_row(dmeta, p, cy, ds.meta_row[0], ds);
            read_plane_rows(unfilt, p, 0, cy * 16, 16, cur_y);
            read_plane_rows(unfilt, p, 1, cy * 8, 8, cur_u);
            read_plane_rows(unfilt, p, 2, cy * 8, 8, cur_v);

            for (unsigned cx = 0; cx < cols; ++cx) {
                const DeblockMeta &cur = ds.meta_row[0][cx];
                if (cx > 0) {
                    const DeblockMeta &left = ds.meta_row[0][cx - 1];
                    const unsigned bs_top = hevc_bs_edge(left, 1, cur, 0, true);
                    const unsigned bs_bot = hevc_bs_edge(left, 3, cur, 2, true);
                    deblock_luma_4(cur_y + 0 * sy + int(cx) * 16, 1, sy, qp, bs_top);
                    deblock_luma_4(cur_y + 4 * sy + int(cx) * 16, 1, sy, qp, bs_top);
                    deblock_luma_4(cur_y + 8 * sy + int(cx) * 16, 1, sy, qp, bs_bot);
                    deblock_luma_4(cur_y + 12 * sy + int(cx) * 16, 1, sy, qp, bs_bot);
                    deblock_chroma_4(cur_u + 0 * su + int(cx) * 8, 1, su, qp, bs_top);
                    deblock_chroma_4(cur_u + 4 * su + int(cx) * 8, 1, su, qp, bs_bot);
                    deblock_chroma_4(cur_v + 0 * sv + int(cx) * 8, 1, sv, qp, bs_top);
                    deblock_chroma_4(cur_v + 4 * sv + int(cx) * 8, 1, sv, qp, bs_bot);
                }
                {
                    const unsigned bs_top = hevc_bs_edge(cur, 0, cur, 1, false);
                    const unsigned bs_bot = hevc_bs_edge(cur, 2, cur, 3, false);
                    deblock_luma_4(cur_y + 0 * sy + int(cx) * 16 + 8, 1, sy, qp, bs_top);
                    deblock_luma_4(cur_y + 4 * sy + int(cx) * 16 + 8, 1, sy, qp, bs_top);
                    deblock_luma_4(cur_y + 8 * sy + int(cx) * 16 + 8, 1, sy, qp, bs_bot);
                    deblock_luma_4(cur_y + 12 * sy + int(cx) * 16 + 8, 1, sy, qp, bs_bot);
                }
            }

            write_plane_rows(unfilt, p, 0, cy * 16, 16, cur_y);
            write_plane_rows(unfilt, p, 1, cy * 8, 8, cur_u);
            write_plane_rows(unfilt, p, 2, cy * 8, 8, cur_v);
        }
        return;
    }

    // Pass 2B: All horizontal 8x8 edges across all CTU rows in parallel (strictly disjoint, zero waits).
    // Each CTU row cy reads vertically-filtered rows [cy*16-4 .. cy*16+19] (Y) and [cy*8-2 .. cy*8+9] (U/V)
    // read-only from unfilt, filters top (y=cy*16), mid (y=cy*16+8), and bottom (y=(cy+1)*16) edges,
    // and writes ONLY its own finalized rows [cy*16 .. cy*16+15] (Y) and [cy*8 .. cy*8+7] (U/V) to recon.
    uint8_t *cur_y = ds.band_y + 4 * sy;
    uint8_t *cur_u = ds.band_u + 2 * su;
    uint8_t *cur_v = ds.band_v + 2 * sv;

    for (unsigned cy = wid; cy < rows; cy += wcnt) {
        if (cy > 0) load_meta_row(dmeta, p, cy - 1, ds.meta_row[0], ds);
        load_meta_row(dmeta, p, cy, ds.meta_row[1], ds);
        if (cy + 1 < rows) load_meta_row(dmeta, p, cy + 1, ds.meta_row[2], ds);

        const unsigned y_first = cy > 0 ? (cy * 16 - 4) : 0u;
        const unsigned y_count = 16u + (cy > 0 ? 4u : 0u) + (cy + 1 < rows ? 4u : 0u);
        uint8_t *y_dst = cy > 0 ? ds.band_y : cur_y;
        read_plane_rows(unfilt, p, 0, y_first, y_count, y_dst);

        const unsigned uv_first = cy > 0 ? (cy * 8 - 2) : 0u;
        const unsigned uv_count = 8u + (cy > 0 ? 2u : 0u) + (cy + 1 < rows ? 2u : 0u);
        uint8_t *u_dst = cy > 0 ? ds.band_u : cur_u;
        uint8_t *v_dst = cy > 0 ? ds.band_v : cur_v;
        read_plane_rows(unfilt, p, 1, uv_first, uv_count, u_dst);
        read_plane_rows(unfilt, p, 2, uv_first, uv_count, v_dst);

        for (unsigned cx = 0; cx < cols; ++cx) {
            const DeblockMeta &cur = ds.meta_row[1][cx];
            if (cy > 0) {
                const DeblockMeta &above = ds.meta_row[0][cx];
                const unsigned bs_l = hevc_bs_edge(above, 2, cur, 0, true);
                const unsigned bs_r = hevc_bs_edge(above, 3, cur, 1, true);
                deblock_luma_4(cur_y + int(cx) * 16 + 0, sy, 1, qp, bs_l);
                deblock_luma_4(cur_y + int(cx) * 16 + 4, sy, 1, qp, bs_l);
                deblock_luma_4(cur_y + int(cx) * 16 + 8, sy, 1, qp, bs_r);
                deblock_luma_4(cur_y + int(cx) * 16 + 12, sy, 1, qp, bs_r);
                deblock_chroma_4(cur_u + int(cx) * 8 + 0, su, 1, qp, bs_l);
                deblock_chroma_4(cur_u + int(cx) * 8 + 4, su, 1, qp, bs_r);
                deblock_chroma_4(cur_v + int(cx) * 8 + 0, sv, 1, qp, bs_l);
                deblock_chroma_4(cur_v + int(cx) * 8 + 4, sv, 1, qp, bs_r);
            }
            {
                const unsigned bs_l = hevc_bs_edge(cur, 0, cur, 2, false);
                const unsigned bs_r = hevc_bs_edge(cur, 1, cur, 3, false);
                deblock_luma_4(cur_y + 8 * sy + int(cx) * 16 + 0, sy, 1, qp, bs_l);
                deblock_luma_4(cur_y + 8 * sy + int(cx) * 16 + 4, sy, 1, qp, bs_l);
                deblock_luma_4(cur_y + 8 * sy + int(cx) * 16 + 8, sy, 1, qp, bs_r);
                deblock_luma_4(cur_y + 8 * sy + int(cx) * 16 + 12, sy, 1, qp, bs_r);
            }
            if (cy + 1 < rows) {
                const DeblockMeta &below = ds.meta_row[2][cx];
                const unsigned bs_l = hevc_bs_edge(cur, 2, below, 0, true);
                const unsigned bs_r = hevc_bs_edge(cur, 3, below, 1, true);
                deblock_luma_4(cur_y + 16 * sy + int(cx) * 16 + 0, sy, 1, qp, bs_l);
                deblock_luma_4(cur_y + 16 * sy + int(cx) * 16 + 4, sy, 1, qp, bs_l);
                deblock_luma_4(cur_y + 16 * sy + int(cx) * 16 + 8, sy, 1, qp, bs_r);
                deblock_luma_4(cur_y + 16 * sy + int(cx) * 16 + 12, sy, 1, qp, bs_r);
                deblock_chroma_4(cur_u + 8 * su + int(cx) * 8 + 0, su, 1, qp, bs_l);
                deblock_chroma_4(cur_u + 8 * su + int(cx) * 8 + 4, su, 1, qp, bs_r);
                deblock_chroma_4(cur_v + 8 * sv + int(cx) * 8 + 0, sv, 1, qp, bs_l);
                deblock_chroma_4(cur_v + 8 * sv + int(cx) * 8 + 4, sv, 1, qp, bs_r);
            }
        }

        write_plane_rows(recon, p, 0, cy * 16, 16, cur_y);
        write_plane_rows(recon, p, 1, cy * 8, 8, cur_u);
        write_plane_rows(recon, p, 2, cy * 8, 8, cur_v);
    }
}

void kernel_main() { hevcenc_entry<hevcenc::reader_stack_cb>(hevcenc::reader_stack); }
