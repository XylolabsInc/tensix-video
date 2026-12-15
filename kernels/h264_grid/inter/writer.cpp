// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("O2")
// H264_PARSER_SOURCE



static unsigned parser_chroma_qp(int value) {
    constexpr uint8_t high[] = {
        29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39
    };
    if (value < 0) return 0;
    if (value < 30) return value;
    return high[value > 51 ? 21 : value - 30];
}

static inline bool ensure_in_win(ParserWork& w, uint32_t base_page) {
    if (w.aborted) return false;
    if (w.in_win_page != base_page) {
        unsigned total = pages(w.input_bytes);
        unsigned count = base_page + IN_WIN_PAGES <= total ? IN_WIN_PAGES : total - base_page;
        unsigned dst = reinterpret_cast<uint32_t>(w.in_win);
        if (!parser_dram_read(w, get_arg_val<uint32_t>(P_Input), base_page, count, dst)) return false;
        w.in_win_page = base_page;
    }
    return true;
}

static inline uint8_t in_byte(ParserWork& w, uint32_t off) {
    uint32_t base_page = (off >> 10) & ~(IN_WIN_PAGES - 1u);
    if (!ensure_in_win(w, base_page)) return 0xff;
    return w.in_win[off - (base_page << 10)];
}

static uint8_t rbsp_byte(void* ctx, uint32_t off) {
    auto& w = *static_cast<ParserWork*>(ctx);
    if (w.aborted) return 0;
    uint32_t base_page = (off >> 10) & ~(RBSP_WIN_PAGES - 1u);
    if (w.rbsp_win_page != base_page) {
        unsigned total = pages(w.rbsp_bytes);
        unsigned count = base_page + RBSP_WIN_PAGES <= total ? RBSP_WIN_PAGES : total - base_page;
        unsigned dst = reinterpret_cast<uint32_t>(w.rbsp_win);
        if (!parser_dram_read(w, get_arg_val<uint32_t>(P_Rbsp), base_page, count, dst)) return 0;
        w.rbsp_win_page = base_page;
    }
    return w.rbsp_win[off - (base_page << 10)];
}

static uint32_t start_code_dram(ParserWork& w, uint32_t size, uint32_t pos, uint32_t* payload) {
    uint32_t zeros = 0;
    constexpr uint32_t win_bytes = IN_WIN_PAGES * PAGE;
    while (pos < size) {
        uint32_t base_page = (pos >> 10) & ~(IN_WIN_PAGES - 1u);
        if (!ensure_in_win(w, base_page)) return size;
        uint32_t base = base_page << 10;
        uint32_t end = base + win_bytes;
        if (end > size) end = size;
        const uint8_t* buf = w.in_win;
        while (pos < end) {
            if (zeros == 0u && ((pos - base) & 3u) == 0u) {
                while (pos + 4u <= end) {
                    uint32_t v = *reinterpret_cast<const uint32_t*>(buf + (pos - base));
                    if (((v - 0x01010101u) & ~v & 0x80808080u) != 0u) break;
                    pos += 4u;
                }
                if (pos >= end) break;
            }
            unsigned byte = buf[pos - base];
            if (byte == 1 && zeros >= 2) {
                *payload = pos + 1;
                return pos - zeros;
            }
            zeros = byte == 0 ? zeros + 1 : 0;
            ++pos;
        }
    }
    return size;
}

static H264Status next_nal_dram(ParserWork& w, uint32_t size, uint32_t* pos,
                                uint32_t* ebsp_off, H264Nal* nal) {
    uint32_t header, next, unused;
    unsigned byte;
    if (*pos >= size) return H264_END;
    if (start_code_dram(w, size, *pos, &header) == size) return H264_INVALID;
    if (header == size) return H264_INVALID;
    next = start_code_dram(w, size, header + 1, &unused);
    *pos = next;
    while (next > header + 1 && in_byte(w, next - 1) == 0) --next;
    byte = in_byte(w, header);
    if (w.aborted) return H264_INVALID;
    nal->ebsp = nullptr;
    *ebsp_off = header + 1;
    nal->size = next - header - 1;
    nal->type = byte & 31;
    nal->ref_idc = (byte >> 5) & 3;
    if (byte & 128) return H264_INVALID;
    return H264_OK;
}

static __attribute__((noinline)) H264Status rbsp_to_dram(ParserWork& w, uint32_t ebsp_off, uint32_t ebsp_size,
                               uint32_t* out_len) {
    constexpr unsigned win_bytes = RBSP_WIN_PAGES * PAGE;
    unsigned zeros = 0, buf_pos = 0, written_pages = 0;
    uint32_t out = 0;
    bool in_dram = false;
    unsigned src_addr = reinterpret_cast<uint32_t>(w.rbsp_win);
    uint32_t i = 0;
    constexpr uint32_t in_win_bytes = IN_WIN_PAGES * PAGE;
    while (i < ebsp_size) {
        uint32_t off = ebsp_off + i;
        uint32_t base_page = (off >> 10) & ~(IN_WIN_PAGES - 1u);
        if (!ensure_in_win(w, base_page)) return H264_INVALID;
        uint32_t base = base_page << 10;
        uint32_t chunk_end = base + in_win_bytes;
        uint32_t lim = ebsp_off + ebsp_size;
        if (chunk_end > lim) chunk_end = lim;
        const uint8_t* ibuf = w.in_win;
        while (off < chunk_end) {
            if (zeros == 0u && (((off - base) | buf_pos) & 3u) == 0u) {
                while (off + 4u <= chunk_end && buf_pos + 4u <= win_bytes) {
                    uint32_t v = *reinterpret_cast<const uint32_t*>(ibuf + (off - base));
                    if (((v - 0x01010101u) & ~v & 0x80808080u) != 0u) break;
                    *reinterpret_cast<uint32_t*>(w.rbsp_win + buf_pos) = v;
                    off += 4u; i += 4u; buf_pos += 4u; out += 4u;
                }
                if (off >= chunk_end) break;
            }
            unsigned byte = ibuf[off - base];
            ++off; ++i;
            if (zeros == 2 && byte <= 3) {
                if (byte != 3 || (i < ebsp_size && in_byte(w, off) > 3))
                    return H264_INVALID;
                zeros = 0;
                continue;
            }
            if (buf_pos == win_bytes) {
                if (!parser_dram_write(w, get_arg_val<uint32_t>(P_Rbsp), written_pages,
                                       RBSP_WIN_PAGES, src_addr)) return H264_INVALID;
                written_pages += RBSP_WIN_PAGES;
                in_dram = true;
                buf_pos = 0;
            }
            w.rbsp_win[buf_pos++] = uint8_t(byte);
            ++out;
            zeros = byte == 0 ? zeros + 1 : 0;
        }
    }
    if (in_dram && buf_pos) {
        unsigned rem = pages(buf_pos);
        if (!parser_dram_write(w, get_arg_val<uint32_t>(P_Rbsp), written_pages, rem, src_addr)) return H264_INVALID;
    }
    w.rbsp_bytes = out;
    w.rbsp_win_page = in_dram ? ~0u : 0u;
    *out_len = out;
    return H264_OK;
}

static bool wake_workers(ParserWork& w, unsigned active_count) {
    if (!w.grid_x) return true;
    mem_fence();
    uint32_t sync_base = reinterpret_cast<uint32_t>(w.sync);
    uint32_t go_off = uint32_t(offsetof(SyncPage, go));
    unsigned limit = w.num_workers < MAX_WORKERS_CAP ? w.num_workers : MAX_WORKERS_CAP;
    for (unsigned wid = 0; wid < limit; ++wid) {
        uint64_t s = peer_noc_addr(wid, sync_base, w.grid_x);
        w.worker_sync_noc[wid] = s;
        uint32_t mode = wid < active_count ? 1u : 0u;
        noc_inline_dw_write(s + go_off, (w.epoch << 16) | mode);
    }
    if (drain_writes()) return true;
    w.aborted = true;
    return false;
}

static inline unsigned emit_luma_raster(unsigned s) {
    return ((s & 1u) | ((s & 4u) >> 1)) + ((s & 2u) << 1) + (s & 8u);
}

static inline void copy_u32_words(void* dst, const void* src, unsigned words) {
    auto* d = static_cast<uint32_t*>(dst);
    const auto* s = static_cast<const uint32_t*>(src);
    while (words >= 8u) {
        d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
        d += 8; s += 8; words -= 8u;
    }
    while (words--) *d++ = *s++;
}

static inline bool flush_pending_mb(ParserWork& w) {
    if (w.aborted) return false;
    if (!w.has_pending) return true;
    if (!drain_writes()) {
        w.aborted = true;
        return false;
    }
    uint64_t flag_noc = w.worker_sync_noc[w.pending_wid] + uint32_t(offsetof(SyncPage, row_parsed)) + 4u * w.pending_slot;
    notify_word_posted(flag_noc, (w.epoch << 16) | w.pending_col);
    w.has_pending = false;
    return true;
}

static void emit(void* opaque, uint32_t addr, const H264Mb* mb, const H264Residual* coeff) {
    auto& w = *static_cast<ParserWork*>(opaque);
    if (w.aborted) {
        w.state.cabac.bits.error = H264_INVALID;
        return;
    }
    auto& stats = *w.result;
    ++stats.macroblocks;
    const auto& slice = w.slice;
    const auto& pps = *slice.pps;
    unsigned width = w.picture.width;
    unsigned mx = w.emit_mx;
    unsigned my = w.emit_my;
    unsigned wid = w.emit_wid;
    unsigned slot = w.emit_slot;

    auto& job = w.mb_job[w.mb_job_idx];
    job.addr = addr;
    job.slice_idx = uint16_t(w.cur_slice_idx);
    job.filter = {slice.first_mb, {}, slice.deblock, slice.alpha_offset, slice.beta_offset};
    if (mb->kind != H264_PCM) {
        job.filter.qp[0] = mb->qp;
        job.filter.qp[1] = uint8_t(parser_chroma_qp(mb->qp + pps.chroma_qp[0]));
        job.filter.qp[2] = uint8_t(parser_chroma_qp(mb->qp + pps.chroma_qp[1]));
    }
    copy_u32_words(&job.mb, mb, sizeof(H264Mb) / 4u);

    unsigned pages_used = 1u;
    if (mb->kind == H264_PCM) {
        job.res_mode = 2u;
        copy_u32_words(job.data.pcm, coeff->pcm, H264_PCM_SAMPLES / 4u);
    } else if (mb->cbp == 0u && mb->dc_mask == 0u) {
        job.res_mode = 0u;
    } else {
        job.res_mode = 1u;
        int16_t* dst = job.data.level;
        const int16_t* src = coeff->level;
        if (mb->dc_mask & 1u) { copy_u32_words(dst, src + 384, 8u); dst += 16; }
        if (mb->dc_mask & 2u) { copy_u32_words(dst, src + 400, 2u); dst += 4; }
        if (mb->dc_mask & 4u) { copy_u32_words(dst, src + 404, 2u); dst += 4; }
        if (mb->transform8) {
            for (unsigned q = 0; q < 4u; ++q) {
                if (mb->cbp & (1u << q)) { copy_u32_words(dst, src + 64u * q, 32u); dst += 64; }
            }
        } else if (mb->cbp & 15u) {
            for (unsigned i = 0; i < 16u; ++i) {
                if (mb->nz[emit_luma_raster(i)]) { copy_u32_words(dst, src + 16u * i, 8u); dst += 16; }
            }
        }
        if (mb->cbp & 32u) {
            for (unsigned i = 16u; i < 24u; ++i) {
                if (mb->nz[i]) { copy_u32_words(dst, src + 16u * i, 8u); dst += 16; }
            }
        }
        unsigned used_bytes = unsigned(offsetof(MbJob, data)) + unsigned(dst - job.data.level) * 2u;
        pages_used = used_bytes <= PAGE ? 1u : 2u;
    }
    job.pages_used = uint8_t(pages_used);

    // Wait for previous MB async write (overlapped with parsing this MB) and notify its worker
    if (!flush_pending_mb(w)) {
        w.state.cabac.bits.error = H264_INVALID;
        return;
    }

    unsigned job_src = reinterpret_cast<uint32_t>(&job);
    unsigned job_page = addr * JOB_PAGES;
    parser_dram_write_async(get_arg_val<uint32_t>(P_Jobs), job_page, pages_used, job_src);
    w.pending_wid = wid;
    w.pending_slot = slot;
    w.pending_col = mx + 1u;
    w.has_pending = true;
    w.mb_job_idx ^= 1u;

    if (mx + 1u == width) {
        if (!flush_pending_mb(w) || !parser_write_mb_row(w, w.dst_slot, my)) {
            w.state.cabac.bits.error = H264_INVALID;
            return;
        }
        if (my + 1u < w.picture.height) ensure_col_row(w, my + 1u);
        if (w.aborted) {
            w.state.cabac.bits.error = H264_INVALID;
            return;
        }
        w.emit_mx = 0u;
        ++w.emit_my;
        if (++w.emit_wid == w.active_workers) {
            w.emit_wid = 0u;
            ++w.emit_slot;
        }
    } else {
        ++w.emit_mx;
    }
}

static __attribute__((noinline)) bool write_slice_job(ParserWork& w) {
    if (w.cur_slice_idx >= MAX_SLICES) return false;
    auto& sj = w.slice_job;
    const auto& s = w.slice;
    const auto& pps = *s.pps;
    sj.first_mb = s.first_mb;
    sj.poc = w.picture.poc;
    sj.type = s.type;
    sj.deblock = s.deblock;
    sj.weighted_p = pps.weighted_p;
    sj.weighted_b = pps.weighted_b;
    sj.constrained_intra = pps.constrained_intra;
    sj.bypass = s.sps->bypass;
    sj.weight_denom[0] = s.weight_denom[0];
    sj.weight_denom[1] = s.weight_denom[1];
    sj.alpha_offset = s.alpha_offset;
    sj.beta_offset = s.beta_offset;
    sj.chroma_qp[0] = pps.chroma_qp[0];
    sj.chroma_qp[1] = pps.chroma_qp[1];
    for (unsigned l = 0; l < 2; ++l)
        for (unsigned i = 0; i < H264_LIST_REFS; ++i)
            sj.weight[l][i] = s.weight[l][i];
    sj.scaling = *h264_scaling(&s);

    unsigned src = reinterpret_cast<uint32_t>(&sj);
    unsigned base = w.cur_slice_idx * SLICE_PAGES;
    return parser_dram_write(w, get_arg_val<uint32_t>(P_Slices), base, SLICE_PAGES, src);
}

extern "C" __attribute__((used, noinline)) void decode(ParserWork* work, uint32_t bytes) {
    const uint32_t pic_start = wall_ticks();
    auto& w = *work;
    auto& out = *w.result;
    auto& state = *w.stream;
    w.input_bytes = bytes;
    w.in_win_page = ~0u;
    w.rbsp_win_page = ~0u;
    w.col_slot = -1;
    w.col_row = -1;
    w.picture_started = false;
    w.aborted = false;
    w.has_pending = false;
    w.mb_job_idx = 0u;
    w.active_workers = 0;
    w.cur_slice_idx = 0;
    if (!w.grid_x || !w.num_workers || w.num_workers > MAX_WORKERS_CAP ||
        !w.row_slots || w.row_slots > MAX_ROW_SLOTS) {
        out.status = wake_workers(w, 0) ? uint32_t(H264_SPACE) : H264_TIMEOUT;
        out.total_ticks = wall_ticks() - pic_start;
        return;
    }
    const auto sync_base = reinterpret_cast<uint32_t>(w.sync);
    const unsigned grid_cores = w.num_workers + 1u;
    if (get_arg_val<uint32_t>(P_Initialize)) {
        h264_params_init(&state.params);
        h264_dpb_init(&state.dpb);
        for (auto& slot : state.slot) slot = {};
        state.next_id = 1;
    }
    if (!bytes) {
        if (wake_workers(w, 0)) {
            drain(w, 0, 0);
        } else if (!broadcast_abort(sync_base, w.epoch, w.parser_rank, grid_cores, w.grid_x)) {
            out.status = H264_TIMEOUT;
            return;
        }
        if (w.aborted) out.status = H264_TIMEOUT;
        out.total_ticks = wall_ticks() - pic_start;
        return;
    }

    uint32_t pos = 0, expected = 0, ebsp_off = 0;
    H264Nal nal;
    H264Status status;
    bool reset = false;
    while ((status = next_nal_dram(w, bytes, &pos, &ebsp_off, &nal)) == H264_OK) {
        if (nal.type != 1 && nal.type != 5 && nal.type != 7 && nal.type != 8) {
            if (nal.type == 2 || nal.type == 3 || nal.type == 4 || nal.type >= 19) {
                status = H264_UNSUPPORTED;
                break;
            }
            continue;
        }
        if (expected && (nal.type == 7 || nal.type == 8)) {
            status = H264_INVALID;
            break;
        }
        uint32_t len;
        status = rbsp_to_dram(w, ebsp_off, nal.size, &len);
        if (status) break;
        if (nal.type == 7) {
            if (w.rbsp_win_page == ~0u) { status = H264_SPACE; break; }
            status = h264_sps(&state.params, w.rbsp_win, len);
        } else if (nal.type == 8) {
            if (w.rbsp_win_page == ~0u) { status = H264_SPACE; break; }
            status = h264_pps(&state.params, w.rbsp_win, len);
        } else {
            H264Bits bits;
            H264Bits slice_in = h264_bits_stream(w.rbsp_win, rbsp_byte, &w, len, 0,
                                                 w.rbsp_win_page == ~0u ? 0 : len);
            status = h264_slice_header_bits(&state.params, &nal, slice_in, &w.slice, &bits);
            if (status || w.aborted) break;
            status = h264_slice_order(expected, &w.slice);
            if (status) break;
            if (!expected) {
                w.first = w.slice;
                const auto& s = *w.first.sps;
                unsigned capacity = s.width_mbs * s.height_mbs;
                if (capacity > w.capacity || capacity > MAX_MBS ||
                    s.width_mbs > w.max_width || s.width_mbs > MAX_W ||
                    s.height_mbs > MAX_ROWS || state.next_id > INT32_MAX) {
                    status = H264_SPACE;
                    break;
                }
                unsigned active_workers = s.height_mbs < w.num_workers ? s.height_mbs : w.num_workers;
                if (s.height_mbs > 1 && active_workers < 2) {
                    status = H264_SPACE;
                    break;
                }
                unsigned need_slots = (s.height_mbs + active_workers - 1u) / active_workers;
                if (need_slots > w.row_slots) {
                    status = H264_SPACE;
                    break;
                }
                reset = mmco_reset(w.first);
                if (w.first.idr || reset) {
                    if (w.first.idr && w.first.no_output_prior) {
                        for (auto& slot : state.slot) slot.pending = false;
                    } else {
                        drain(w, 0, 0);
                        if (w.aborted) break;
                    }
                }
                status = h264_dpb_gaps(&state.dpb, &w.first);
                if (status) break;
                w.dst_slot = alloc_free_slot(state);
                if (w.dst_slot == DPB_SLOTS) {
                    status = H264_SPACE;
                    break;
                }
                w.y_row_pages = pages(256 * s.width_mbs);
                w.c_row_pages = pages(64 * s.width_mbs);
                w.row_motion_pages = pages(s.width_mbs * sizeof(H264Mb));
                if (s.height_mbs * (w.y_row_pages + 2 * w.c_row_pages) > w.pixel_pages ||
                    s.height_mbs * w.row_motion_pages > w.motion_pages) {
                    status = H264_SPACE;
                    break;
                }
                status = h264_picture_prepare(&state.dpb, &w.first, &w.picture, state.next_id,
                                              w.mb_rows[0], capacity);
                if (status) break;
                w.picture.mb_rows[0] = w.mb_rows[0];
                w.picture.mb_rows[1] = w.mb_rows[1];
                w.picture.mb_window_rows = 2;
                out.cabac = w.first.pps->cabac;
                out.profile = s.profile;
                out.picture_type = w.first.type;

                w.active_workers = active_workers;
                out.active_workers = w.active_workers;
                w.pic_hdr = {
                    w.epoch, s.width_mbs, s.height_mbs, capacity, w.dst_slot,
                    w.y_row_pages, w.c_row_pages, w.row_motion_pages,
                    w.pixel_pages, w.motion_pages, w.active_workers, w.picture.poc
                };
                if (!parser_dram_write(w, get_arg_val<uint32_t>(P_Slices), MAX_SLICES * SLICE_PAGES, 1,
                                       reinterpret_cast<uint32_t>(&w.pic_hdr))) break;
                w.picture_started = true;
                if (!wake_workers(w, w.active_workers)) break;
            } else if (!h264_same_picture(&w.first, &w.slice)) {
                status = H264_INVALID;
                break;
            }
            status = prepare_lists(w);
            if (status || w.aborted) break;
            if (!write_slice_job(w)) {
                status = H264_SPACE;
                break;
            }
            H264SliceStats stats;
            w.emit_my = w.slice.first_mb / w.picture.width;
            w.emit_mx = w.slice.first_mb - w.emit_my * w.picture.width;
            w.emit_wid = w.emit_my % w.active_workers;
            w.emit_slot = w.emit_my / w.active_workers;
            const uint32_t start = wall_ticks();
            status = h264_decode_slice(&w.slice, bits, &w.picture, w.picture.capacity, &w.lists,
                                       &w.state, emit, &w, &stats);
            const bool sent = flush_pending_mb(w) && drain_writes();
            out.ticks.slice_parse += wall_ticks() - start;
            if (!sent) {
                w.aborted = true;
                break;
            }
            if (status) break;
            expected += stats.macroblocks;
            ++out.slices;
            ++w.cur_slice_idx;
        }
        if (status) break;
    }

    if (!w.picture_started) {
        if (w.aborted || !wake_workers(w, 0)) {
            out.status = H264_TIMEOUT;
            if (!broadcast_abort(sync_base, w.epoch, w.parser_rank, grid_cores, w.grid_x)) return;
        } else if (status != H264_END) {
            out.status = status;
        }
        out.total_ticks = wall_ticks() - pic_start;
        return;
    }

    bool parse_ok = !w.aborted && status == H264_END && expected == w.picture.capacity;
    if (!parse_ok) {
        out.status = w.aborted ? H264_TIMEOUT : uint32_t(status != H264_END ? status : H264_INVALID);
        if (!broadcast_abort(sync_base, w.epoch, w.parser_rank, grid_cores, w.grid_x)) {
            out.status = H264_TIMEOUT;
            return;
        }
    }

    uint32_t wait_unused = 0;
    uint32_t worker_status = 0;
    for (unsigned wid = 0; wid < w.active_workers; ++wid) {
        bool ok = wait_eq(&w.sync->worker_done[wid], w.epoch, &w.sync->abort, w.epoch, wait_unused);
        if (!ok) {
            worker_status = H264_TIMEOUT;
            if (!broadcast_abort(sync_base, w.epoch, w.parser_rank, grid_cores, w.grid_x)) {
                out.status = H264_TIMEOUT;
                return;
            }
            break;
        }
    }

    if (!worker_status) {
        unsigned stage = reinterpret_cast<uint32_t>(w.row_stage);
        for (unsigned wid = 0; wid < w.active_workers; ++wid) {
            if (!parser_dram_read(w, get_arg_val<uint32_t>(P_Metadata), 1 + wid, 1, stage)) {
                worker_status = H264_TIMEOUT;
                break;
            }
            const auto& ws = *reinterpret_cast<const WorkerStats*>(stage);
            if (ws.status && !worker_status) worker_status = ws.status;
            out.batches += ws.batches;
            out.i4 += ws.i4;
            out.i8 += ws.i8;
            out.i16 += ws.i16;
            out.pcm += ws.pcm;
            out.bypass += ws.bypass;
            out.nonzero8 += ws.nonzero8;
            out.modes4 |= ws.modes4;
            out.modes8 |= ws.modes8;
            out.modes16 |= ws.modes16;
            out.modes_chroma |= ws.modes_chroma;
            out.inter += ws.inter;
            out.bipred += ws.bipred;
            out.weighted += ws.weighted;
            out.filtered_edges += ws.filtered_edges;
            out.ticks.intra_recon += ws.intra_ticks;
            out.ticks.inter_recon += ws.inter_ticks;
            out.ticks.deblock += ws.deblock_ticks;
            uint32_t active_t = ws.intra_ticks + ws.inter_ticks + ws.deblock_ticks;
            out.sum_worker_active_ticks += active_t;
            out.sum_worker_wait_ticks += ws.wait_ticks;
            if (ws.total_ticks > out.max_worker_ticks) out.max_worker_ticks = ws.total_ticks;
            if (ws.stack_used > out.stack_used) out.stack_used = ws.stack_used;
        }
    }

    if (!parse_ok) {
        out.total_ticks = wall_ticks() - pic_start;
        return;
    }
    if (worker_status) {
        out.status = worker_status;
        out.total_ticks = wall_ticks() - pic_start;
        return;
    }

    const uint32_t pub_start = wall_ticks();
    out.status = publish(w, reset);
    if (w.aborted) out.status = H264_TIMEOUT;
    out.ticks.publish = wall_ticks() - pub_start;
    out.total_ticks = wall_ticks() - pic_start;
}

__attribute__((naked, noinline, noipa)) static void on_stack(ParserWork*, uint32_t, uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a2\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, decode\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

void kernel_main() {
    unsigned bytes = get_arg_val<uint32_t>(P_InputBytes);

    cb_reserve_back(5, get_arg_val<uint32_t>(P_ArenaPages));
    unsigned base = get_write_ptr(5);
    unsigned in_win = base;
    unsigned rbsp_win = in_win + PAGE * IN_WIN_PAGES;
    unsigned out_page = rbsp_win + PAGE * RBSP_WIN_PAGES;
    unsigned stack = out_page + PAGE;
    unsigned work_base = stack + STACK_BYTES;
    unsigned output = work_base + PAGE * pages(sizeof(ParserWork));

    auto* w = reinterpret_cast<ParserWork*>(work_base);
    auto* result = reinterpret_cast<Result*>(output);
    w->stream = reinterpret_cast<Stream*>(get_arg_val<uint32_t>(P_State));
    w->sync = reinterpret_cast<SyncPage*>(get_arg_val<uint32_t>(P_Sync));
    w->capacity = get_arg_val<uint32_t>(P_Capacity);
    w->max_width = get_arg_val<uint32_t>(P_WidthMbs);
    w->pixel_pages = get_arg_val<uint32_t>(P_PixelPages);
    w->motion_pages = get_arg_val<uint32_t>(P_MotionPages);
    w->epoch = get_arg_val<uint32_t>(P_Epoch);
    w->grid_x = get_arg_val<uint32_t>(P_GridX);
    w->num_workers = get_arg_val<uint32_t>(P_NumWorkers);
    w->parser_rank = get_arg_val<uint32_t>(P_ParserRank);
    w->row_slots = get_arg_val<uint32_t>(P_RowSlots);

    unsigned row_mp = pages(w->max_width * sizeof(H264Mb));
    unsigned stage_p = pages(256 * w->max_width);
    unsigned mb0 = output + PAGE;
    unsigned mb1 = mb0 + PAGE * row_mp;
    unsigned col = mb1 + PAGE * row_mp;
    unsigned row_stage = col + PAGE * row_mp;

    w->in_win = reinterpret_cast<uint8_t*>(in_win);
    w->rbsp_win = reinterpret_cast<uint8_t*>(rbsp_win);
    w->out_page = reinterpret_cast<uint8_t*>(out_page);
    w->mb_rows[0] = reinterpret_cast<H264Mb*>(mb0);
    w->mb_rows[1] = reinterpret_cast<H264Mb*>(mb1);
    w->colocated = reinterpret_cast<H264Mb*>(col);
    w->row_stage = reinterpret_cast<uint8_t*>(row_stage);

    auto* header = reinterpret_cast<volatile uint32_t*>(result);
    for (unsigned i = 0; i < PAGE / 4; ++i) header[i] = 0;
    auto* watermark = reinterpret_cast<volatile uint32_t*>(stack);
    for (unsigned i = 0; i < STACK_BYTES / 4; ++i) watermark[i] = 0xfec0a75b;
    w->result = result;

    invalidate_l1_cache();
    on_stack(w, bytes, work_base);

    unsigned free_words = 0;
    while (free_words < STACK_BYTES / 4 && watermark[free_words] == 0xfec0a75b) ++free_words;
    unsigned parser_stack = STACK_BYTES - 4 * free_words;
    if (parser_stack > result->stack_used) result->stack_used = parser_stack;

    if (!parser_dram_write(*w, get_arg_val<uint32_t>(P_Metadata), 0, 1, output)) return;
}
