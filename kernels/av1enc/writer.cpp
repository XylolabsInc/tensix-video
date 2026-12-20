// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* AV1 Main 8-bit multi-core writer/Phase-B/EC kernel. */
#include <cstdint>
#include <cstddef>
#include <cstring>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

#ifdef AV1ENC_ROLE_EC
#define AV1ENC_NO_MC_ME
#define AV1ENC_NO_LF_FILTERS
#elif defined(AV1ENC_ROLE_PHASEB)
#define AV1ENC_NO_MC_ME
#define AV1ENC_NO_EC
#else
#define AV1ENC_BRISC_WRITER
#define AV1ENC_NO_EC
#define AV1ENC_NO_LF_FILTERS
#endif

// AV1ENC_INCLUDE_TABLES
// AV1ENC_INCLUDE_V3_TABLES
// AV1ENC_INCLUDE_EC
// AV1ENC_INCLUDE_MATH
// AV1ENC_INCLUDE_LOOP
// AV1ENC_INCLUDE_V3_TILE
// AV1ENC_INCLUDE_COMMON

namespace {
using namespace av1enc;

#ifdef AV1ENC_ROLE_WORKER
struct alignas(64) WorkerWriterScratch {
    alignas(64) uint8_t prev_u[1024];
    alignas(64) uint8_t prev_v[1024];
    alignas(64) uint8_t strip_u[32][64];
    alignas(64) uint8_t strip_v[32][64];
    alignas(64) uint8_t sy[256];
};
static_assert(sizeof(WorkerWriterScratch) <= 32768u, "WorkerWriterScratch exceeds CB 10 (32 KiB)");

static __attribute__((noinline, optimize("O2"))) void run_brisc_pre_me(
    Av1MeHandoff *me, uint32_t sb_seq, WorkerWriterScratch *ws)
{
    if (me->cancel_seq == sb_seq) {
        me->ack_seq = sb_seq;
        fence_memory();
        return;
    }
    const auto *src_y = reinterpret_cast<const uint8_t *>(me->src_y_addr);
    const auto *ref_y = reinterpret_cast<const uint8_t *>(me->ref_y_addr);
    const int tr1 = me->tr1, tc1 = me->tc1, sby = me->sby, sbx = me->sbx;
    const uint32_t ac_q = me->ac_q, lambda = me->lambda;
    const int allow_hp = me->allow_hp, enable_subpel = me->enable_subpel;

    if (sby * 64 + 64 <= tr1 * 4 && sbx * 64 + 64 <= tc1 * 4 &&
        av1_sse_zero_rect(src_y, ref_y, 0, 0, 64) <= lambda * 200u) {
        for (unsigned i = 0u; i < 16u; ++i) me->blk_valid[i] = 0u;
        fence_memory();
        for (unsigned i = 0u; i < 16u; ++i) me->blk_tok[i] = sb_seq;
        fence_memory();
        me->ack_seq = sb_seq;
        fence_memory();
        return;
    }

    uint32_t valid_mask = 0u;
    for (int qy = 0; qy < 2; ++qy) {
        for (int qx = 0; qx < 2; ++qx) {
            int y32 = sby * 64 + qy * 32, x32 = sbx * 64 + qx * 32;
            bool skip32 = (y32 >= tr1 * 4 || x32 >= tc1 * 4) ||
                          (y32 + 32 <= tr1 * 4 && x32 + 32 <= tc1 * 4 &&
                           av1_sse_zero_rect(src_y, ref_y, qx * 32, qy * 32, 32) <= lambda * 60u);
            for (int hy = 0; hy < 2; ++hy) {
                for (int hx = 0; hx < 2; ++hx) {
                    int br = qy * 2 + hy, bc = qx * 2 + hx;
                    unsigned idx = static_cast<unsigned>(br * 4 + bc);
                    invalidate_l1_cache();
                    if (me->cancel_seq == sb_seq) {
                        fence_memory();
                        me->ack_seq = sb_seq;
                        fence_memory();
                        return;
                    }
                    if (skip32 || sby * 64 + br * 16 >= tr1 * 4 || sbx * 64 + bc * 16 >= tc1 * 4) {
                        me->blk_valid[idx] = 0u;
                        fence_memory();
                        me->blk_tok[idx] = sb_seq;
                        continue;
                    }
                    int lx0 = bc * 16, ly0 = br * 16;
                    if (av1_sse_zero_rect(src_y, ref_y, lx0, ly0, 16) <= lambda * 75u) {
                        me->blk_valid[idx] = 0u;
                        fence_memory();
                        me->blk_tok[idx] = sb_seq;
                        continue;
                    }
                    for (int r = 0; r < 16; ++r) memcpy(ws->sy + r * 16, src_y + (ly0 + r) * 64 + lx0, 16u);
                    Av1V3Mv seed = {0, 0};
                    if (bc > 0 && ((valid_mask >> (idx - 1u)) & 1u)) seed = me->mv[idx - 1u];
                    else if (br > 0 && ((valid_mask >> (idx - 4u)) & 1u)) seed = me->mv[idx - 4u];
                    me->mv[idx] = av1v3_search_mv_win(ws->sy, 16, ref_y, lx0, ly0, seed, ac_q,
                                                      allow_hp, enable_subpel, nullptr);
                    me->blk_valid[idx] = 1u;
                    valid_mask |= (1u << idx);
                    fence_memory();
                    me->blk_tok[idx] = sb_seq;
                }
            }
        }
    }
    fence_memory();
    me->ack_seq = sb_seq;
    fence_memory();
}

static __attribute__((noinline, optimize("O2"))) void run_worker_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t is_inter = get_arg_val<uint32_t>(ARG_IS_INTER);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);

    cb_reserve_back(10, 1);
    auto *ws = reinterpret_cast<WorkerWriterScratch *>(get_write_ptr(10));
    cb_wait_front(9, 1);
    invalidate_l1_cache();
    auto *me = reinterpret_cast<Av1MeHandoff *>(get_read_ptr(9));
    cb_pop_front(9, 1);

    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t t_rows = av1enc_tile_rows(sb_rows);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;
    const uint32_t th_sb = (sb_rows + t_rows - 1u) / t_rows;
    const uint32_t slope = is_inter ? 2u : 1u;
    const uint32_t max_d = (tw_sb - 1u) + slope * (th_sb - 1u);
    uint32_t wf_idx = 0u;

    for (uint32_t d = 0u; d <= max_d; ++d) {
        for (uint32_t tr = 0u; tr < t_rows; ++tr) {
            uint32_t sy0 = tr * th_sb;
            uint32_t sy1 = min_u32(sy0 + th_sb, sb_rows);
            uint32_t th = sy1 - sy0;
            for (uint32_t tc = 0u; tc < t_cols; ++tc) {
                uint32_t sx0 = tc * tw_sb;
                uint32_t sx1 = min_u32(sx0 + tw_sb, sb_cols);
                uint32_t tw = sx1 - sx0;
                uint32_t ly_lo, ly_hi;
                if (is_inter) {
                    ly_lo = (d >= tw) ? ((d - tw + 2u) >> 1) : 0u;
                    ly_hi = min_u32(d >> 1, th - 1u);
                } else {
                    ly_lo = (d >= tw) ? (d - tw + 1u) : 0u;
                    ly_hi = min_u32(d, th - 1u);
                }
                for (uint32_t ly = ly_lo; ly <= ly_hi; ++ly) {
                    uint32_t lx = d - slope * ly;
                    if (lx >= tw) continue;
                    uint32_t sby = sy0 + ly;
                    uint32_t sbx = sx0 + lx;
                    uint32_t my_wf = wf_idx++;
                    if ((my_wf % num_workers) != rank) continue;

                    const uint32_t sb_idx = sby * sb_cols + sbx;
                    if (is_inter) {
                        const uint32_t sb_seq = (tag << 12) | (sb_idx + 1u);
                        bool got_req = false;
                        for (;;) {
                            invalidate_l1_cache();
                            if (me->req_seq == sb_seq) { got_req = true; break; }
                            if (cb_pages_available_at_front(8, 1)) break;
                            asm volatile("nop");
                        }
                        if (got_req) {
                            invalidate_l1_cache();
                            run_brisc_pre_me(me, sb_seq, ws);
                        }
                    }

                    cb_wait_front(8, 1);
                    invalidate_l1_cache();
                    uint32_t src_addr = get_read_ptr(8);
                    auto *rec = reinterpret_cast<Av1V3SbRecord *>(src_addr);

                    if (rec->ready == STATUS_TIMEOUT) {
                        cb_pop_front(8, 1);
                        continue;
                    }

                    /* Publish SB record + ready tag IMMEDIATELY to unblock downstream wavefront SBs & EC! */
                    const uint32_t base_page = sb_idx * SB_SLOT_PAGES;
                    rec->ready = 0u;
                    fence_memory();
                    for (uint32_t p = 0u; p < SB_DATA_PAGES; ++p) {
                        noc_async_write_page(base_page + p, rec_acc, src_addr + p * PAGE_BYTES);
                    }
                    noc_async_write_barrier();

                    rec->ready = tag;
                    fence_memory();
                    write_dram_bytes(rec_acc, sb_idx * SB_SLOT_BYTES, rec, DMA_ALIGN);
                    noc_async_write_barrier();

                    /* Write unfiltered plane pixels overlapped with downstream SB execution (read only in Pass 2). */
                    for (uint32_t y = 0u; y < 64u && sby * 64u + y < height; ++y) {
                        uint32_t py = sby * 64u + y;
                        write_dram_bytes(unfilt_acc, py * y_stride + sbx * 64u, &rec->recon_y[y * 64u], DMA_ALIGN);
                    }

                    uint32_t half = sbx & 1u;
                    if (half == 1u && sbx > sx0) {
                        uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                        read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_u)),
                                        ws->prev_u, sizeof(ws->prev_u));
                        read_dram_bytes(rec_acc, left_off + static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_v)),
                                        ws->prev_v, sizeof(ws->prev_v));
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        uint32_t col_off = (sbx & ~1u) * 32u;
                        for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                            __builtin_memcpy(ws->strip_u[y], &ws->prev_u[y * 32u], 32u);
                            __builtin_memcpy(ws->strip_u[y] + 32u, &rec->recon_u[y * 32u], 32u);
                            __builtin_memcpy(ws->strip_v[y], &ws->prev_v[y * 32u], 32u);
                            __builtin_memcpy(ws->strip_v[y] + 32u, &rec->recon_v[y * 32u], 32u);
                            fence_memory();
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                            write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                        }
                    } else if (half == 0u && sbx + 1u == sb_cols) {
                        uint32_t col_off = sbx * 32u;
                        for (uint32_t y = 0u; y < 32u && sby * 32u + y < ch; ++y) {
                            __builtin_memcpy(ws->strip_u[y], &rec->recon_u[y * 32u], 32u);
                            __builtin_memset(ws->strip_u[y] + 32u, 0, 32u);
                            __builtin_memcpy(ws->strip_v[y], &rec->recon_v[y * 32u], 32u);
                            __builtin_memset(ws->strip_v[y] + 32u, 0, 32u);
                            fence_memory();
                            uint32_t py = sby * 32u + y;
                            write_dram_bytes(unfilt_acc, u_off + py * uv_stride + col_off, ws->strip_u[y], DMA_ALIGN);
                            write_dram_bytes(unfilt_acc, v_off + py * uv_stride + col_off, ws->strip_v[y], DMA_ALIGN);
                        }
                    }
                    noc_async_write_barrier();

                    cb_pop_front(8, 1);
                }
            }
        }
    }
}
#endif /* AV1ENC_ROLE_WORKER */

#ifdef AV1ENC_ROLE_PHASEB
/* Pass 2 Phase-B kernel: dual-RISC (NCRISC CB 9 + BRISC CB 10) across all cores at full -O2! */
struct alignas(64) LoopScratch {
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hs_line[16];
    alignas(64) uint8_t buf_a[PAGE_BYTES];
    alignas(64) uint8_t dma_row[64][64];
    alignas(64) uint8_t prev_bot[8][64];
    alignas(64) uint8_t next_top[8][64];
    alignas(64) Av1V3Mi8 mi_tmp[8][8];
    union {
        struct {
            uint8_t row_meta[256];
            alignas(64) uint8_t row_y[8][1920];
            alignas(64) uint8_t row_c[4][960];
        } lfv;
        struct {
            uint8_t col_meta[144][16];
            alignas(64) uint8_t blk_y[80][64];
            alignas(64) uint8_t blk_c[40][64];
        } lfh;
        struct {
            alignas(64) uint8_t sy[68][132];
            alignas(64) uint8_t dy[64][128];
            alignas(64) uint8_t su[36][68];
            alignas(64) uint8_t sv[36][68];
            alignas(64) uint8_t du[32][64];
            alignas(64) uint8_t dv[32][64];
            alignas(64) uint8_t strip_rd[68][256];
            uint8_t skip[2][64];
        } cdef;
    } p;
};
static_assert(sizeof(LoopScratch) <= 65536u, "LoopScratch exceeds CB 9 (64 KiB)");

static inline uint8_t pack_lf_meta(const Av1V3Mi8 &m) {
    uint8_t bs = static_cast<uint8_t>(av1v3_bsize_dec(m.bsize) & 3u);
    return static_cast<uint8_t>((bs << 5) | ((m.tx_size & 7u) << 2) | ((m.is_inter & 1u) << 1) | (m.skip & 1u));
}

template <class RecAcc>
static __attribute__((noinline, optimize("O2"))) bool barrier_workers(
    const RecAcc &rec_acc, uint32_t total_sbs, uint32_t btag, uint32_t bslot,
    uint32_t rank, uint32_t num_workers, uint32_t frame_start, uint32_t wait_unit, LoopScratch *ls)
{
    for (uint32_t i = 0u; i < 16u; ++i) ls->hs_line[i] = 0u;
    ls->hs_line[0] = btag;
    fence_memory();
    write_dram_bytes(rec_acc, (total_sbs + 8u + rank) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
    noc_async_write_barrier();
    if (rank == 0u) {
        for (uint32_t base = 1u; base < num_workers; base += 64u) {
            uint32_t n = min_u32(64u, num_workers - base);
            uint64_t pending = (n == 64u) ? ~0ULL : ((1ULL << n) - 1ULL);
            const uint32_t start = wall_units();
            uint32_t backoff = 64u;
            while (pending) {
                for (uint32_t k = 0u; k < n; ++k) {
                    if ((pending >> k) & 1ULL) {
                        read_dram_bytes(rec_acc, (total_sbs + 8u + base + k) * SB_SLOT_BYTES,
                                        ls->dma_row[k], DMA_ALIGN);
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t k = 0u; k < n; ++k) {
                    if ((pending >> k) & 1ULL) {
                        uint32_t v = *reinterpret_cast<const volatile uint32_t *>(ls->dma_row[k]);
                        if (v == btag) {
                            pending &= ~(1ULL << k);
                        } else if (v == STATUS_TIMEOUT) {
                            ls->hs_line[0] = STATUS_TIMEOUT;
                            fence_memory();
                            write_dram_bytes(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
                            noc_async_write_barrier();
                            return false;
                        }
                    }
                }
                if (pending) {
                    uint32_t now = wall_units();
                    if ((now - start) >= wait_unit || (now - frame_start) >= 4u * wait_unit) {
                        ls->hs_line[0] = STATUS_TIMEOUT;
                        fence_memory();
                        write_dram_bytes(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
                        noc_async_write_barrier();
                        return false;
                    }
                    for (uint32_t j = 0u; j < backoff; ++j) asm volatile("nop");
                    if (backoff < 4096u) backoff <<= 1;
                }
            }
        }
        ls->hs_line[0] = btag;
        fence_memory();
        write_dram_bytes(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, ls->hs_line, DMA_ALIGN);
        noc_async_write_barrier();
        return true;
    }
    return wait_dram_tag(rec_acc, (total_sbs + 4u + bslot) * SB_SLOT_BYTES, btag,
                         ls->ready_line, frame_start, wait_unit);
}

template <class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("O2"))) void copy_picture_slice_dram(
    const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t pic_pages, uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    for (uint32_t p = rank; p < pic_pages; p += num_workers) {
        noc_async_read_page(p, src_acc, l1_addr(ls->buf_a));
        noc_async_read_barrier();
        fence_memory();
        noc_async_write_page(p, dst_acc, l1_addr(ls->buf_a));
        noc_async_write_barrier();
    }
}

template <class RecAcc, class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("O2"))) void lf_pass_vertical(
    const RecAcc &rec_acc, const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t width, uint32_t height, uint32_t lf_level,
    uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t mi8_rows = height >> 3;
    const uint32_t mi8_cols = width >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;
    const int limit = static_cast<int>(lf_level);
    const int blimit = 2 * (limit + 2) + limit;
    const int thresh = static_cast<int>(lf_level >> 4);

    for (uint32_t r8 = rank; r8 < mi8_rows; r8 += num_workers) {
        uint32_t sby = r8 >> 3, lr = r8 & 7u;
        uint8_t *mi_pages = reinterpret_cast<uint8_t *>(ls->dma_row);
        for (uint32_t sbx = 0u; sbx < sb_cols; sbx += 4u) {
            uint32_t nb = min_u32(4u, sb_cols - sbx);
            for (uint32_t k = 0u; k < nb; ++k) {
                noc_async_read_page((sby * sb_cols + sbx + k) * SB_SLOT_PAGES, rec_acc,
                                    l1_addr(mi_pages + k * PAGE_BYTES));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t k = 0u; k < nb; ++k) {
                const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(mi_pages + k * PAGE_BYTES);
                for (uint32_t lc = 0u; lc < 8u && (sbx + k) * 8u + lc < mi8_cols; ++lc) {
                    ls->p.lfv.row_meta[(sbx + k) * 8u + lc] = pack_lf_meta(nr->mi[lr][lc]);
                }
            }
        }

        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t y = r8 * 8u + r;
            read_dram_bytes(src_acc, y * y_stride, ls->p.lfv.row_y[r], y_stride);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t x = 8u; x < width; x += 8u) {
            uint32_t c8 = x >> 3;
            uint8_t mp = ls->p.lfv.row_meta[c8 - 1u];
            uint8_t mq = ls->p.lfv.row_meta[c8];
            uint32_t bsz_q = av1v3_mi_dim(mq >> 5) * 4u;
            uint32_t tx_p = av1v3_tx_dim((mp >> 2) & 7u) * 4u;
            uint32_t tx_q = av1v3_tx_dim((mq >> 2) & 7u) * 4u;
            bool is_blk = ((x & (bsz_q - 1u)) == 0u);
            if (!is_blk && (x & (tx_q - 1u)) != 0u) continue;
            if (!is_blk && ((mp & 3u) == 3u) && ((mq & 3u) == 3u)) continue;
            uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
            if (min_tx >= 16u) {
                for (uint32_t r = 0u; r < 8u; ++r)
                    av1enc_lf_filter14_1d(&ls->p.lfv.row_y[r][x], 1, limit, blimit, thresh);
            } else {
                for (uint32_t r = 0u; r < 8u; ++r)
                    av1enc_lf_filter8_1d(&ls->p.lfv.row_y[r][x], 1, limit, blimit, thresh);
            }
        }
        fence_memory();
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t y = r8 * 8u + r;
            write_dram_bytes(dst_acc, y * y_stride, ls->p.lfv.row_y[r], y_stride);
        }
        noc_async_write_barrier();

        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            uint32_t p_off = pl ? v_off : u_off;
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t y = r8 * 4u + r;
                read_dram_bytes(src_acc, p_off + y * uv_stride, ls->p.lfv.row_c[r], uv_stride);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t x = 4u; x < cw; x += 4u) {
                uint32_t c8 = x >> 2;
                uint32_t bp = ls->p.lfv.row_meta[c8 - 1u] >> 5;
                uint32_t bq = ls->p.lfv.row_meta[c8] >> 5;
                uint32_t tx_p = 4u << bp;
                uint32_t tx_q = 4u << bq;
                if ((x & (tx_q - 1u)) != 0u) continue;
                uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
                if (min_tx <= 4u) {
                    for (uint32_t r = 0u; r < 4u; ++r)
                        av1v3_lf_filter4_1d(&ls->p.lfv.row_c[r][x], 1, limit, blimit, thresh);
                } else {
                    for (uint32_t r = 0u; r < 4u; ++r)
                        av1enc_lf_filter6_1d(&ls->p.lfv.row_c[r][x], 1, limit, blimit, thresh);
                }
            }
            fence_memory();
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t y = r8 * 4u + r;
                write_dram_bytes(dst_acc, p_off + y * uv_stride, ls->p.lfv.row_c[r], uv_stride);
            }
            noc_async_write_barrier();
        }
    }
}

template <class RecAcc, class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("O2"))) void lf_pass_horizontal(
    const RecAcc &rec_acc, const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t width, uint32_t height, uint32_t lf_level,
    uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t mi8_rows = height >> 3;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;
    const int limit = static_cast<int>(lf_level);
    const int blimit = 2 * (limit + 2) + limit;
    const int thresh = static_cast<int>(lf_level >> 4);

    const uint32_t pair_cols = (sb_cols + 1u) >> 1;
    const uint32_t total_tasks = sb_cols + 2u * pair_cols;
    for (uint32_t task = rank; task < total_tasks; task += num_workers) {
        if (task < sb_cols) {
            uint32_t sbx = task;
            uint32_t col_off = sbx * 64u;
            uint32_t vis_w = min_u32(64u, width - col_off);
            uint8_t *mi_pages = reinterpret_cast<uint8_t *>(ls->dma_row);
            for (uint32_t sby = 0u; sby < sb_rows; sby += 4u) {
                uint32_t nb = min_u32(4u, sb_rows - sby);
                for (uint32_t k = 0u; k < nb; ++k) {
                    noc_async_read_page(((sby + k) * sb_cols + sbx) * SB_SLOT_PAGES, rec_acc,
                                        l1_addr(mi_pages + k * PAGE_BYTES));
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t k = 0u; k < nb; ++k) {
                    const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(mi_pages + k * PAGE_BYTES);
                    for (uint32_t lr = 0u; lr < 8u && (sby + k) * 8u + lr < mi8_rows; ++lr)
                        for (uint32_t lc = 0u; lc < 8u; ++lc)
                            ls->p.lfh.col_meta[(sby + k) * 8u + lr][lc] = pack_lf_meta(nr->mi[lr][lc]);
                }
            }

            for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
                uint32_t y0 = sby * 64u;
                uint32_t rows = min_u32(64u, height - y0);
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 8u; ++r) memcpy(ls->p.lfh.blk_y[r], ls->prev_bot[r], 64u);
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    read_dram_bytes(src_acc, (y0 + r) * y_stride + col_off, ls->p.lfh.blk_y[8u + r], DMA_ALIGN);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                uint32_t start_r = (sby == 0u) ? 8u : 0u;
                for (uint32_t r = start_r; r < rows; r += 8u) {
                    uint32_t y = y0 + r;
                    uint32_t r8 = y >> 3;
                    for (uint32_t x = 0u; x < vis_w; x += 8u) {
                        uint32_t lc = x >> 3;
                        uint8_t mp = ls->p.lfh.col_meta[r8 - 1u][lc];
                        uint8_t mq = ls->p.lfh.col_meta[r8][lc];
                        uint32_t bsz_q = av1v3_mi_dim(mq >> 5) * 4u;
                        uint32_t tx_p = av1v3_tx_dim((mp >> 2) & 7u) * 4u;
                        uint32_t tx_q = av1v3_tx_dim((mq >> 2) & 7u) * 4u;
                        bool is_blk = ((y & (bsz_q - 1u)) == 0u);
                        if (!is_blk && (y & (tx_q - 1u)) != 0u) continue;
                        if (!is_blk && ((mp & 3u) == 3u) && ((mq & 3u) == 3u)) continue;
                        uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
                        if (min_tx >= 16u) {
                            for (uint32_t c = 0u; c < 8u; ++c)
                                av1enc_lf_filter14_1d(&ls->p.lfh.blk_y[8u + r][x + c], 64, limit, blimit, thresh);
                        } else {
                            for (uint32_t c = 0u; c < 8u; ++c)
                                av1enc_lf_filter8_1d(&ls->p.lfh.blk_y[8u + r][x + c], 64, limit, blimit, thresh);
                        }
                    }
                }
                fence_memory();
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        write_dram_bytes(dst_acc, (y0 - 8u + r) * y_stride + col_off, ls->p.lfh.blk_y[r], DMA_ALIGN);
                    }
                }
                if (sby + 1u < sb_rows) {
                    for (uint32_t r = 0u; r < rows - 8u; ++r) {
                        write_dram_bytes(dst_acc, (y0 + r) * y_stride + col_off, ls->p.lfh.blk_y[8u + r], DMA_ALIGN);
                    }
                    for (uint32_t r = 0u; r < 8u; ++r) memcpy(ls->prev_bot[r], ls->p.lfh.blk_y[8u + rows - 8u + r], 64u);
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        write_dram_bytes(dst_acc, (y0 + r) * y_stride + col_off, ls->p.lfh.blk_y[8u + r], DMA_ALIGN);
                    }
                }
                noc_async_write_barrier();
            }
        } else {
            uint32_t ct = task - sb_cols;
            uint32_t pl = ct / pair_cols;
            uint32_t pc = ct % pair_cols;
            uint32_t sbx0 = pc * 2u;
            uint32_t col_off = sbx0 * 32u;
            uint32_t vis_w = min_u32(64u, cw - col_off);
            uint8_t *mi_pages = reinterpret_cast<uint8_t *>(ls->dma_row);
            for (uint32_t sby = 0u; sby < sb_rows; sby += 2u) {
                uint32_t nb = min_u32(2u, sb_rows - sby);
                uint32_t nh = (sbx0 + 1u < sb_cols) ? 2u : 1u;
                for (uint32_t k = 0u; k < nb; ++k) {
                    for (uint32_t h = 0u; h < nh; ++h) {
                        noc_async_read_page(((sby + k) * sb_cols + sbx0 + h) * SB_SLOT_PAGES, rec_acc,
                                            l1_addr(mi_pages + (k * 2u + h) * PAGE_BYTES));
                    }
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t k = 0u; k < nb; ++k) {
                    for (uint32_t h = 0u; h < nh; ++h) {
                        const auto *nr = reinterpret_cast<const Av1V3SbRecord *>(mi_pages + (k * 2u + h) * PAGE_BYTES);
                        for (uint32_t lr = 0u; lr < 8u && (sby + k) * 8u + lr < mi8_rows; ++lr)
                            for (uint32_t lc = 0u; lc < 8u; ++lc)
                                ls->p.lfh.col_meta[(sby + k) * 8u + lr][h * 8u + lc] = pack_lf_meta(nr->mi[lr][lc]);
                    }
                }
            }
            uint32_t p_off = pl ? v_off : u_off;
            for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
                uint32_t y0 = sby * 32u;
                uint32_t rows = min_u32(32u, ch - y0);
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 4u; ++r) memcpy(ls->p.lfh.blk_c[r], ls->prev_bot[r], 64u);
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    read_dram_bytes(src_acc, p_off + (y0 + r) * uv_stride + col_off, ls->p.lfh.blk_c[4u + r], DMA_ALIGN);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();

                uint32_t start_r = (sby == 0u) ? 4u : 0u;
                for (uint32_t r = start_r; r < rows; r += 4u) {
                    uint32_t y = y0 + r;
                    uint32_t r8 = y >> 2;
                    for (uint32_t x = 0u; x < vis_w; x += 4u) {
                        uint32_t lc = x >> 2;
                        uint32_t bp = ls->p.lfh.col_meta[r8 - 1u][lc] >> 5;
                        uint32_t bq = ls->p.lfh.col_meta[r8][lc] >> 5;
                        uint32_t tx_p = 4u << bp;
                        uint32_t tx_q = 4u << bq;
                        if ((y & (tx_q - 1u)) != 0u) continue;
                        uint32_t min_tx = tx_p < tx_q ? tx_p : tx_q;
                        if (min_tx <= 4u) {
                            for (uint32_t c = 0u; c < 4u; ++c)
                                av1v3_lf_filter4_1d(&ls->p.lfh.blk_c[4u + r][x + c], 64, limit, blimit, thresh);
                        } else {
                            for (uint32_t c = 0u; c < 4u; ++c)
                                av1enc_lf_filter6_1d(&ls->p.lfh.blk_c[4u + r][x + c], 64, limit, blimit, thresh);
                        }
                    }
                }
                fence_memory();
                if (sby > 0u) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        write_dram_bytes(dst_acc, p_off + (y0 - 4u + r) * uv_stride + col_off, ls->p.lfh.blk_c[r], DMA_ALIGN);
                    }
                }
                if (sby + 1u < sb_rows) {
                    for (uint32_t r = 0u; r < rows - 4u; ++r) {
                        write_dram_bytes(dst_acc, p_off + (y0 + r) * uv_stride + col_off, ls->p.lfh.blk_c[4u + r], DMA_ALIGN);
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) memcpy(ls->prev_bot[r], ls->p.lfh.blk_c[4u + rows - 4u + r], 64u);
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        write_dram_bytes(dst_acc, p_off + (y0 + r) * uv_stride + col_off, ls->p.lfh.blk_c[4u + r], DMA_ALIGN);
                    }
                }
                noc_async_write_barrier();
            }
        }
    }
}

template <class RecAcc, class SrcAcc, class DstAcc>
static __attribute__((noinline, optimize("O2"))) void cdef_pass_parallel(
    const RecAcc &rec_acc, const SrcAcc &src_acc, const DstAcc &dst_acc,
    uint32_t width, uint32_t height, uint32_t yp, uint32_t ys, uint32_t uvp, uint32_t uvs,
    uint32_t rank, uint32_t num_workers, LoopScratch *ls)
{
    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t pair_cols = (sb_cols + 1u) >> 1;
    const uint32_t total_pairs = sb_rows * pair_cols;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    for (uint32_t idx = rank; idx < total_pairs; idx += num_workers) {
        uint32_t sby = idx / pair_cols;
        uint32_t pc = idx % pair_cols;
        uint32_t sbx0 = pc * 2u;
        uint32_t n_sb = (sbx0 + 1u < sb_cols) ? 2u : 1u;

        uint32_t x0 = sbx0 * 64u, y0 = sby * 64u;
        uint32_t pw = min_u32(n_sb * 64u, width - x0);
        uint32_t ph = min_u32(64u, height - y0);
        uint32_t cx0 = sbx0 * 32u, cy0 = sby * 32u;
        uint32_t cpw = pw >> 1, cph = ph >> 1;

        for (uint32_t h = 0u; h < n_sb; ++h) {
            uint32_t sb_off = (sby * sb_cols + sbx0 + h) * SB_SLOT_BYTES;
            void *dst_mi = (h == 0u) ? static_cast<void *>(ls->mi_tmp) : static_cast<void *>(ls->dma_row);
            read_dram_bytes(rec_acc, sb_off + static_cast<uint32_t>(offsetof(Av1V3SbRecord, mi)),
                            dst_mi, sizeof(ls->mi_tmp));
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t h = 0u; h < n_sb; ++h) {
            const auto *mi_src = reinterpret_cast<const Av1V3Mi8 (*)[8]>(
                (h == 0u) ? static_cast<const void *>(ls->mi_tmp) : static_cast<const void *>(ls->dma_row));
            for (uint32_t r = 0u; r < 8u; ++r)
                for (uint32_t c = 0u; c < 8u; ++c)
                    ls->p.cdef.skip[h][r * 8u + c] = mi_src[r][c].skip;
        }

        {
            int rx_lo = static_cast<int>(x0) - 2;
            int rx_hi = static_cast<int>(x0 + pw) + 1;
            uint32_t dma_x0 = (static_cast<uint32_t>(rx_lo < 0 ? 0 : rx_lo) / DMA_ALIGN) * DMA_ALIGN;
            uint32_t dma_x1 = min_u32(align_up(static_cast<uint32_t>(rx_hi >= static_cast<int>(width) ? static_cast<int>(width) - 1 : rx_hi) + 1u, DMA_ALIGN), y_stride);
            uint32_t dma_len = dma_x1 - dma_x0;
            for (uint32_t r = 0u; r < ph + 4u; ++r) {
                int py = static_cast<int>(y0) + static_cast<int>(r) - 2;
                if (py >= 0 && py < static_cast<int>(height)) {
                    read_dram_bytes(src_acc, static_cast<uint32_t>(py) * y_stride + dma_x0, ls->p.cdef.strip_rd[r], dma_len);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0u; r < ph + 4u; ++r) {
                int py = static_cast<int>(y0) + static_cast<int>(r) - 2;
                if (py < 0 || py >= static_cast<int>(height)) {
                    memset(ls->p.cdef.sy[r], 0, pw + 4u);
                } else {
                    const uint8_t *sr = ls->p.cdef.strip_rd[r];
                    for (uint32_t c = 0u; c < pw + 4u; ++c) {
                        int px = static_cast<int>(x0) + static_cast<int>(c) - 2;
                        ls->p.cdef.sy[r][c] = (px >= 0 && px < static_cast<int>(width)) ? sr[static_cast<uint32_t>(px) - dma_x0] : 0u;
                    }
                }
            }
            for (uint32_t r = 0u; r < ph; ++r) memcpy(ls->p.cdef.dy[r], &ls->p.cdef.sy[2u + r][2], pw);
        }

        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            uint32_t p_off = pl ? v_off : u_off;
            auto &sc = pl ? ls->p.cdef.sv : ls->p.cdef.su;
            auto &dc = pl ? ls->p.cdef.dv : ls->p.cdef.du;
            int rx_lo = static_cast<int>(cx0) - 2;
            int rx_hi = static_cast<int>(cx0 + cpw) + 1;
            uint32_t dma_x0 = (static_cast<uint32_t>(rx_lo < 0 ? 0 : rx_lo) / DMA_ALIGN) * DMA_ALIGN;
            uint32_t dma_x1 = min_u32(align_up(static_cast<uint32_t>(rx_hi >= static_cast<int>(cw) ? static_cast<int>(cw) - 1 : rx_hi) + 1u, DMA_ALIGN), uv_stride);
            uint32_t dma_len = dma_x1 - dma_x0;
            for (uint32_t r = 0u; r < cph + 4u; ++r) {
                int py = static_cast<int>(cy0) + static_cast<int>(r) - 2;
                if (py >= 0 && py < static_cast<int>(ch)) {
                    read_dram_bytes(src_acc, p_off + static_cast<uint32_t>(py) * uv_stride + dma_x0, ls->p.cdef.strip_rd[r], dma_len);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0u; r < cph + 4u; ++r) {
                int py = static_cast<int>(cy0) + static_cast<int>(r) - 2;
                if (py < 0 || py >= static_cast<int>(ch)) {
                    memset(sc[r], 0, cpw + 4u);
                } else {
                    const uint8_t *sr = ls->p.cdef.strip_rd[r];
                    for (uint32_t c = 0u; c < cpw + 4u; ++c) {
                        int px = static_cast<int>(cx0) + static_cast<int>(c) - 2;
                        sc[r][c] = (px >= 0 && px < static_cast<int>(cw)) ? sr[static_cast<uint32_t>(px) - dma_x0] : 0u;
                    }
                }
            }
            for (uint32_t r = 0u; r < cph; ++r) {
                memcpy(dc[r], &sc[2u + r][2], cpw);
                if (cpw < 64u) memset(dc[r] + cpw, 0, 64u - cpw);
            }
        }

        for (uint32_t by = 0u; by < ph; by += 8u) {
            uint32_t lr = by >> 3;
            for (uint32_t bx = 0u; bx < pw; bx += 8u) {
                uint32_t h = bx >> 6;
                uint32_t lc = (bx >> 3) & 7u;
                if (ls->p.cdef.skip[h][lr * 8u + lc]) continue;
                av1v3_cdef_filter_8x8(
                    &ls->p.cdef.sy[2u + by][2u + bx], 132, &ls->p.cdef.dy[by][bx], 128,
                    &ls->p.cdef.su[2u + (by >> 1)][2u + (bx >> 1)], 68, &ls->p.cdef.du[by >> 1][bx >> 1], 64,
                    &ls->p.cdef.sv[2u + (by >> 1)][2u + (bx >> 1)], 68, &ls->p.cdef.dv[by >> 1][bx >> 1], 64,
                    static_cast<int>(x0 + bx), static_cast<int>(y0 + by),
                    static_cast<int>(width), static_cast<int>(height),
                    yp, ys, uvp, uvs);
            }
        }

        fence_memory();
        uint32_t y_wr_len = align_up(pw, DMA_ALIGN);
        for (uint32_t r = 0u; r < ph; ++r) {
            if (pw < y_wr_len) memset(&ls->p.cdef.dy[r][pw], 0, y_wr_len - pw);
            write_dram_bytes(dst_acc, (y0 + r) * y_stride + x0, ls->p.cdef.dy[r], y_wr_len);
        }
        for (uint32_t r = 0u; r < cph; ++r) {
            write_dram_bytes(dst_acc, u_off + (cy0 + r) * uv_stride + cx0, ls->p.cdef.du[r], DMA_ALIGN);
            write_dram_bytes(dst_acc, v_off + (cy0 + r) * uv_stride + cx0, ls->p.cdef.dv[r], DMA_ALIGN);
        }
        noc_async_write_barrier();
    }
}

static __attribute__((noinline, optimize("O2"))) void run_phaseb() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const int enable_lf = (flags & FLAG_LOOP_FLT) ? 1 : 0;

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t y_stride = align_up(width, DMA_ALIGN);
    const uint32_t cw = width >> 1, ch = height >> 1;
    const uint32_t uv_stride = align_up(cw, DMA_ALIGN);
    const uint32_t u_off = y_stride * height;
    const uint32_t v_off = u_off + uv_stride * ch;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto recon_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECON_ARGS)>(),
                                          get_arg_val<uint32_t>(ARG_RECON_ADDR), PAGE_BYTES);
    const auto unfilt_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_UNFILT_ARGS)>(),
                                           get_arg_val<uint32_t>(ARG_UNFILT_ADDR), PAGE_BYTES);
    const auto done_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_COMPLETION_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_COMPLETION_ADDR), PAGE_BYTES);

#ifdef AV1ENC_PHASEB_CB10
    constexpr uint32_t PB_CB = 10u;
#else
    constexpr uint32_t PB_CB = 9u;
#endif
    cb_reserve_back(PB_CB, 1);
    auto *ls = reinterpret_cast<LoopScratch *>(get_write_ptr(PB_CB));

    read_dram_bytes(done_acc, 0u, ls->ready_line, DMA_ALIGN);
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (ls->ready_line[0] != STATUS_OK) return;
    const uint32_t base_q = ls->ready_line[5];

    const uint32_t frame_start = wall_units();
    bool timed_out = false;
    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;

    if (t_cols > 1u) {
        bool any_odd = false;
        for (uint32_t tc = 1u; tc < t_cols; ++tc) {
            uint32_t sx0 = tc * tw_sb;
            if ((sx0 & 1u) == 0u || sx0 >= sb_cols) continue;
            any_odd = true;
            for (uint32_t sby = rank; sby < sb_rows; sby += num_workers) {
                uint32_t sb_idx = sby * sb_cols + sx0;
                uint32_t left_off = (sb_idx - 1u) * SB_SLOT_BYTES;
                uint32_t right_off = sb_idx * SB_SLOT_BYTES;
                uint32_t col_off = (sx0 - 1u) * 32u;
                uint32_t c_rows = min_u32(32u, ch - sby * 32u);
                for (uint32_t pl = 0u; pl < 2u; ++pl) {
                    uint32_t p_off = pl ? v_off : u_off;
                    uint32_t rec_off = pl ? static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_v))
                                          : static_cast<uint32_t>(offsetof(Av1V3SbRecord, recon_u));
                    read_dram_bytes(rec_acc, left_off + rec_off, ls->dma_row[0], 1024u);
                    read_dram_bytes(rec_acc, right_off + rec_off, ls->buf_a, 1024u);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const auto *l_src = reinterpret_cast<const uint8_t *>(ls->dma_row[0]);
                    for (uint32_t y = 0u; y < c_rows; ++y) {
                        __builtin_memcpy(ls->dma_row[16u + y], l_src + y * 32u, 32u);
                        __builtin_memcpy(ls->dma_row[16u + y] + 32u, ls->buf_a + y * 32u, 32u);
                    }
                    fence_memory();
                    for (uint32_t y = 0u; y < c_rows; ++y) {
                        write_dram_bytes(unfilt_acc, p_off + (sby * 32u + y) * uv_stride + col_off,
                                         ls->dma_row[16u + y], DMA_ALIGN);
                    }
                    noc_async_write_barrier();
                }
            }
        }
        if (any_odd && !barrier_workers(rec_acc, total_sbs, (tag << 4) | 1u, 1u,
                                        rank, num_workers, frame_start, wait_unit, ls)) {
            timed_out = true;
        }
    }

    const uint32_t best_lf = enable_lf ? av1enc_lf_det_level(base_q) : 0u;
    uint32_t yp = (base_q * static_cast<uint32_t>(AV1V3_CDEF_NUM)) >> 8;
    if (yp > 15u) yp = 15u;
    uint32_t ys = (yp >= 4u) ? 1u : 0u;
    uint32_t uvp = yp >> 1;
    uint32_t uvs = (uvp >= 4u) ? 1u : 0u;
    const bool cdef_on = (yp | ys | uvp | uvs) != 0u;

    if (!timed_out) {
        if (best_lf > 0u) {
            lf_pass_vertical(rec_acc, unfilt_acc, recon_acc, width, height, best_lf, rank, num_workers, ls);
            if (!barrier_workers(rec_acc, total_sbs, (tag << 4) | 2u, 2u,
                                 rank, num_workers, frame_start, wait_unit, ls)) {
                timed_out = true;
            }
        }
        if (!timed_out && best_lf > 0u) {
            if (cdef_on) {
                lf_pass_horizontal(rec_acc, recon_acc, unfilt_acc, width, height, best_lf, rank, num_workers, ls);
            } else {
                lf_pass_horizontal(rec_acc, recon_acc, recon_acc, width, height, best_lf, rank, num_workers, ls);
            }
            if (cdef_on && !barrier_workers(rec_acc, total_sbs, (tag << 4) | 3u, 3u,
                                            rank, num_workers, frame_start, wait_unit, ls)) {
                timed_out = true;
            }
        }
        if (!timed_out) {
            if (cdef_on) {
                cdef_pass_parallel(rec_acc, unfilt_acc, recon_acc, width, height, yp, ys, uvp, uvs, rank, num_workers, ls);
            } else if (best_lf == 0u) {
                const uint32_t pic_pages = (y_stride * height + 2u * uv_stride * ch + PAGE_BYTES - 1u) / PAGE_BYTES;
                copy_picture_slice_dram(unfilt_acc, recon_acc, pic_pages, rank, num_workers, ls);
            }
        }
    }
}
#endif /* AV1ENC_ROLE_PHASEB */

#ifdef AV1ENC_ROLE_EC
struct alignas(64) EcWriterScratch {
    Av1V3TileCtx tctx;
    alignas(64) Av1V3CdfState cstate;
    alignas(64) Av1V3Cdf saved_cdf;
    alignas(64) uint32_t ready_line[16];
    alignas(64) uint32_t hdr_line[16];
    alignas(64) Av1RateControl rc;
    alignas(64) uint8_t out_page[PAGE_BYTES];
    alignas(64) uint8_t read_chunk[PAGE_BYTES];
    alignas(64) uint32_t completion[PAGE_BYTES / sizeof(uint32_t)];
    alignas(64) uint8_t fhdr[64];
    alignas(64) uint8_t prefix[64];
};
static_assert(sizeof(EcWriterScratch) <= 32768u, "EcWriterScratch exceeds CB 10 (32 KiB)");
static_assert(sizeof(Av1V3CdfState) == CDF_PAGES * PAGE_BYTES, "Av1V3CdfState must equal 6 pages");

template <class Access>
struct DramByteSink {
    const Access *acc;
    uint8_t *page;
    uint32_t cap;
    uint32_t bytes;
    bool overflow;
};

template <class Access>
static inline void dram_sink_put(DramByteSink<Access> *s, uint8_t b) {
    if (s->bytes >= s->cap) { s->overflow = true; return; }
    uint32_t off = s->bytes & (PAGE_BYTES - 1u);
    s->page[off] = b;
    s->bytes++;
    if ((s->bytes & (PAGE_BYTES - 1u)) == 0u) {
        fence_memory();
        noc_async_write_page((s->bytes - 1u) >> 10, *s->acc, l1_addr(s->page));
        noc_async_write_barrier();
    }
}

template <class Access>
static inline void dram_sink_put_buf(DramByteSink<Access> *s, const uint8_t *src, uint32_t n) {
    uint32_t pos = 0u;
    while (pos < n) {
        if (s->bytes >= s->cap) { s->overflow = true; return; }
        uint32_t off = s->bytes & (PAGE_BYTES - 1u);
        uint32_t chunk = PAGE_BYTES - off;
        if (chunk > n - pos) chunk = n - pos;
        if (chunk > s->cap - s->bytes) chunk = s->cap - s->bytes;
        __builtin_memcpy(s->page + off, src + pos, chunk);
        s->bytes += chunk;
        pos += chunk;
        if ((s->bytes & (PAGE_BYTES - 1u)) == 0u) {
            fence_memory();
            noc_async_write_page((s->bytes - 1u) >> 10, *s->acc, l1_addr(s->page));
            noc_async_write_barrier();
        }
    }
}

static void run_ec_writer() {
    const uint32_t width = get_arg_val<uint32_t>(ARG_WIDTH);
    const uint32_t height = get_arg_val<uint32_t>(ARG_HEIGHT);
    const uint32_t tag = get_arg_val<uint32_t>(ARG_TAG);
    const uint32_t is_inter = get_arg_val<uint32_t>(ARG_IS_INTER);
    const uint32_t rank = get_arg_val<uint32_t>(ARG_RANK);
    const uint32_t num_workers = get_arg_val<uint32_t>(ARG_NUM_WORKERS);
    const uint32_t num_ec = get_arg_val<uint32_t>(ARG_NUM_EC);
    const uint32_t output_pages = get_arg_val<uint32_t>(ARG_OUTPUT_PAGES);
    const uint32_t wait_unit = get_arg_val<uint32_t>(ARG_WAIT_UNIT);
    const uint32_t flags = get_arg_val<uint32_t>(ARG_FLAGS);
    const uint64_t target_bps = static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_LO))
                              | (static_cast<uint64_t>(get_arg_val<uint32_t>(ARG_TARGET_BPS_HI)) << 32);
    const uint32_t fps_num = get_arg_val<uint32_t>(ARG_FPS_NUM);
    const uint32_t fps_den = get_arg_val<uint32_t>(ARG_FPS_DEN);
    const uint32_t frame_tag = get_arg_val<uint32_t>(ARG_FRAME_TAG);
    const uint32_t allow_hp = (flags & FLAG_ALLOW_HP) ? 1u : 0u;
    const uint32_t enable_lf = (flags & FLAG_LOOP_FLT) ? 1u : 0u;
    const uint32_t ec_rank = rank - num_workers;

    const uint32_t sb_cols = ((width >> 4) + 3u) >> 2;
    const uint32_t sb_rows = ((height >> 4) + 3u) >> 2;
    const uint32_t total_sbs = sb_cols * sb_rows;
    const uint32_t t_cols = av1enc_tile_cols(sb_cols);
    const uint32_t t_rows = av1enc_tile_rows(sb_rows);
    const uint32_t tw_sb = (sb_cols + t_cols - 1u) / t_cols;
    const uint32_t th_sb = (sb_rows + t_rows - 1u) / t_rows;
    const uint32_t num_tiles = t_cols * t_rows;

    const auto rec_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RECORDS_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_RECORDS_ADDR), PAGE_BYTES);
    const auto out_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_OUTPUT_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_OUTPUT_ADDR), PAGE_BYTES);
    const auto done_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_COMPLETION_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_COMPLETION_ADDR), PAGE_BYTES);
    const auto rc_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_RC_ARGS)>(),
                                       get_arg_val<uint32_t>(ARG_RC_ADDR), PAGE_BYTES);
    const auto tile_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_TILE_STAGE_ARGS)>(),
                                         get_arg_val<uint32_t>(ARG_TILE_STAGE_ADDR), PAGE_BYTES);
    const auto cdf_acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(CT_CDF_ARGS)>(),
                                        get_arg_val<uint32_t>(ARG_CDF_ADDR), PAGE_BYTES);

    const uint32_t frame_start = wall_units();

    cb_reserve_back(10, 1);
    auto *bs = reinterpret_cast<EcWriterScratch *>(get_write_ptr(10));
    cb_reserve_back(11, 1);
    auto *tile_buf = reinterpret_cast<uint8_t *>(get_write_ptr(11));

    uint32_t base_q = get_arg_val<uint32_t>(ARG_BASE_Q);
    if (target_bps != 0ULL) {
        read_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Av1RateControl));
        noc_async_read_barrier();
        invalidate_l1_cache();
        base_q = bs->rc.cur_qindex;
    } else {
        av1enc_rc_init(&bs->rc, base_q);
    }

    /* Load previous frame's persisted CDFs (read-only during tile loop; EC0 updates after all tiles finish). */
    const Av1V3Cdf *init_cdf = nullptr;
    if (is_inter) {
        for (uint32_t p = 0u; p < CDF_PAGES; ++p) {
            noc_async_read_page(p, cdf_acc, l1_addr(&bs->cstate) + p * PAGE_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (bs->cstate.valid) init_cdf = &bs->cstate.cdf;
    }

    for (uint32_t tidx = ec_rank; tidx < num_tiles; tidx += num_ec) {
        uint32_t tr = tidx / t_cols;
        uint32_t tc = tidx % t_cols;
        uint32_t sy0 = tr * th_sb, sy1 = min_u32(sy0 + th_sb, sb_rows);
        uint32_t sx0 = tc * tw_sb, sx1 = min_u32(sx0 + tw_sb, sb_cols);

        av1v3_tile_init(&bs->tctx, tile_buf, EC_BODY_BYTES, width, height, base_q,
                        static_cast<int>(is_inter), static_cast<int>(allow_hp),
                        static_cast<int>(sy0), static_cast<int>(sy1),
                        static_cast<int>(sx0), static_cast<int>(sx1), init_cdf);

        uint32_t t_status = STATUS_OK;
        uint32_t t_site = SITE_NONE;
        for (uint32_t sby = sy0; sby < sy1; ++sby) {
            for (uint32_t sbx = sx0; sbx < sx1; ++sbx) {
                cb_wait_front(8, 1);
                invalidate_l1_cache();
                const auto *rec = reinterpret_cast<const Av1V3SbRecord *>(get_read_ptr(8));
                if (rec->ready == STATUS_TIMEOUT) {
                    if (t_status == STATUS_OK) { t_status = STATUS_TIMEOUT; t_site = rec->pad_hdr[0]; }
                } else if (t_status == STATUS_OK) {
                    av1v3_tile_write_sb(&bs->tctx, rec, static_cast<int>(sby), static_cast<int>(sbx));
                }
                cb_pop_front(8, 1);
            }
        }

        uint32_t tile_bytes = 0u;
        if (t_status == STATUS_OK) {
            tile_bytes = av1_ec_finish(&bs->tctx.enc);
            if (bs->tctx.enc.overflow || tile_bytes > (TILE_STAGE_BYTES - DMA_ALIGN)) {
                t_status = STATUS_NEED_CAPACITY;
            }
        }

        /* Context update tile (tid == 0) saves its post-tile CDFs in CB 10 (zero stack!). */
        if (tidx == 0u && t_status == STATUS_OK) {
            bs->saved_cdf = bs->tctx.cdf;
        }

        uint32_t slot_off = tidx * TILE_STAGE_BYTES;
        if (t_status == STATUS_OK && tile_bytes > 0u) {
            uint32_t wr_len = align_up(tile_bytes, DMA_ALIGN);
            fence_memory();
            write_dram_bytes(tile_acc, slot_off + DMA_ALIGN, tile_buf, wr_len);
            noc_async_write_barrier();
        }
        for (uint32_t i = 0u; i < 16u; ++i) bs->hdr_line[i] = 0u;
        bs->hdr_line[0] = (t_status == STATUS_OK) ? tag : STATUS_TIMEOUT;
        bs->hdr_line[1] = t_status;
        bs->hdr_line[2] = tile_bytes;
        bs->hdr_line[3] = t_site;
        fence_memory();
        write_dram_bytes(tile_acc, slot_off, bs->hdr_line, DMA_ALIGN);
        noc_async_write_barrier();
    }

    if (ec_rank != 0u) return;

    uint32_t status = STATUS_OK;
    uint32_t timeout_site = SITE_NONE;
    uint32_t tile_sizes[16];
    uint32_t tg_len = (num_tiles > 1u) ? 1u : 0u;

    for (uint32_t tidx = 0u; tidx < num_tiles; ++tidx) {
        WaitStatus ws_t = wait_dram_tag_status(tile_acc, tidx * TILE_STAGE_BYTES, tag,
                                               bs->ready_line, frame_start, wait_unit);
        if (ws_t != WAIT_OK) {
            if (status == STATUS_OK) {
                status = (ws_t == WAIT_PEER_TIMEOUT && bs->ready_line[1] != STATUS_OK)
                       ? bs->ready_line[1] : STATUS_TIMEOUT;
                timeout_site = (ws_t == WAIT_PEER_TIMEOUT && bs->ready_line[3] != SITE_NONE)
                             ? bs->ready_line[3] : SITE_EC_TILE;
            }
            tile_sizes[tidx] = 0u;
            continue;
        }
        if (bs->ready_line[1] != STATUS_OK) {
            if (status == STATUS_OK) { status = bs->ready_line[1]; timeout_site = bs->ready_line[3]; }
            tile_sizes[tidx] = 0u;
            continue;
        }
        tile_sizes[tidx] = bs->ready_line[2];
        tg_len += tile_sizes[tidx] + ((tidx + 1u < num_tiles) ? 4u : 0u);
    }

    /* All peer EC cores have finished reading previous cdf_state; safe to persist tid=0's CDFs now! */
    if (status == STATUS_OK) {
        memset(&bs->cstate, 0, sizeof(bs->cstate));
        bs->cstate.valid = 1u;
        bs->cstate.cdf = bs->saved_cdf;
        fence_memory();
        for (uint32_t p = 0u; p < CDF_PAGES; ++p) {
            noc_async_write_page(p, cdf_acc, l1_addr(&bs->cstate) + p * PAGE_BYTES);
        }
        noc_async_write_barrier();
    }

    uint32_t total_bytes = 0u;
    uint32_t hdr_len = 0u;
    uint32_t best_lf = enable_lf ? av1enc_lf_det_level(base_q) : 0u;
    if (status == STATUS_OK) {
        /* Compact OBU prefix, frame header, and all tile payloads immediately while Phase B finishes in parallel. */
        hdr_len = av1enc_write_frame_header(bs->fhdr, sizeof(bs->fhdr), width, height,
                                            base_q, is_inter, best_lf, allow_hp);
        uint32_t body_len = hdr_len + tg_len;
        uint32_t plen = 0u;
        plen += av1enc_write_td_obu(bs->prefix + plen);
        if (!is_inter) plen += av1enc_write_seq_obu(bs->prefix + plen, width, height);
        bs->prefix[plen++] = 0x32u; /* OBU_FRAME=6, has_size=1 */
        plen += av1_leb128_write(bs->prefix + plen, body_len);

        DramByteSink<decltype(out_acc)> sink{ &out_acc, bs->out_page, output_pages * PAGE_BYTES, 0u, false };
        dram_sink_put_buf(&sink, bs->prefix, plen);
        dram_sink_put_buf(&sink, bs->fhdr, hdr_len);
        if (num_tiles > 1u) dram_sink_put(&sink, 0x00u);

        for (uint32_t tidx = 0u; tidx < num_tiles && !sink.overflow; ++tidx) {
            uint32_t tb = tile_sizes[tidx];
            if (tidx + 1u < num_tiles) {
                uint32_t tm1 = tb - 1u;
                uint8_t sz4[4] = {
                    static_cast<uint8_t>(tm1 & 0xffu),
                    static_cast<uint8_t>((tm1 >> 8) & 0xffu),
                    static_cast<uint8_t>((tm1 >> 16) & 0xffu),
                    static_cast<uint8_t>((tm1 >> 24) & 0xffu),
                };
                dram_sink_put_buf(&sink, sz4, 4u);
            }
            uint32_t src_off = tidx * TILE_STAGE_BYTES + DMA_ALIGN;
            uint32_t rem = tb;
            while (rem > 0u && !sink.overflow) {
                uint32_t chunk = min_u32(rem, PAGE_BYTES);
                uint32_t rd_len = align_up(chunk, DMA_ALIGN);
                read_dram_bytes(tile_acc, src_off, bs->read_chunk, rd_len);
                noc_async_read_barrier();
                invalidate_l1_cache();
                dram_sink_put_buf(&sink, bs->read_chunk, chunk);
                src_off += chunk;
                rem -= chunk;
            }
        }

        if (sink.overflow) {
            status = STATUS_NEED_CAPACITY;
        } else {
            uint32_t rem = sink.bytes & (PAGE_BYTES - 1u);
            if (rem != 0u) {
                __builtin_memset(bs->out_page + rem, 0, PAGE_BYTES - rem);
                fence_memory();
                noc_async_write_page(sink.bytes >> 10, out_acc, l1_addr(bs->out_page));
                noc_async_write_barrier();
            }
            total_bytes = sink.bytes;
        }

        if (status == STATUS_OK && target_bps != 0ULL) {
            av1enc_rc_commit(&bs->rc, frame_tag, total_bytes, target_bps, fps_num, fps_den);
            fence_memory();
            write_dram_bytes(rc_acc, 0u, &bs->rc, sizeof(Av1RateControl));
            noc_async_write_barrier();
        }
    }

    for (uint32_t i = 0u; i < PAGE_BYTES / sizeof(uint32_t); ++i) bs->completion[i] = 0u;
    bs->completion[0] = status;
    bs->completion[1] = total_bytes;
    bs->completion[2] = hdr_len;
    bs->completion[3] = timeout_site;
    bs->completion[4] = tag;
    bs->completion[5] = base_q;
    bs->completion[6] = best_lf;
    bs->completion[7] = static_cast<uint32_t>(bs->rc.debt & 0xffffffffULL);
    bs->completion[8] = static_cast<uint32_t>(static_cast<uint64_t>(bs->rc.debt) >> 32);
    bs->completion[9] = static_cast<uint32_t>(bs->rc.rem & 0xffffffffULL);
    bs->completion[10] = static_cast<uint32_t>(static_cast<uint64_t>(bs->rc.rem) >> 32);
    bs->completion[11] = wall_units() - frame_start;
    fence_memory();
    noc_async_write_page(0u, done_acc, l1_addr(bs->completion));
    noc_async_write_barrier();
}
#endif /* AV1ENC_ROLE_EC */

}  // namespace

void kernel_main() {
#ifdef AV1ENC_ROLE_WORKER
    run_worker_writer();
#elif defined(AV1ENC_ROLE_PHASEB)
    run_phaseb();
#else
    run_ec_writer();
#endif
}
