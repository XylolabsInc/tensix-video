// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
// HEVC_PARSER_SOURCE

static unsigned add_block(ParserWork& w, unsigned x, unsigned y, unsigned p, unsigned log2, unsigned flags) {
    unsigned id = w.record.block_count, n = 1u << log2;
    unsigned refs = flags & (Inter | Raw) ? 0 : 4 * n + 1;
    unsigned samples = flags & (Coded | Raw) ? n * n : 0;
    if (id >= MAX_BLOCKS || w.record.ref_count + refs > MAX_REFS || w.record.sample_count + samples > CTU_SAMPLES) {
        w.result->status = HEVC_SPACE;
        return MAX_BLOCKS;
    }
    auto& b = w.record.blocks[w.record.block_count++];
    b.x = x >> (p != 0);
    b.y = y >> (p != 0);
    b.log2 = log2;
    b.plane = p;
    b.flags = flags;
    b.filter = Unfiltered;
    b.sample = w.record.sample_count;
    b.refs = w.record.ref_count;
    w.record.ref_count += refs;
    w.record.sample_count += samples;
    return id;
}

static void on_tu(void* opaque, const HevcTu* tu) {
    auto& w = *static_cast<ParserWork*>(opaque);
    ++w.result->tus;
    unsigned n = 1u << tu->log2_size;
    mark_edges(w, tu->x, tu->y, n, n, TuLeft, TuTop, (tu->cbf & 1) ? YResidual : 0);
    for (unsigned p = 0; p < 3; ++p) {
        if (!(tu->components & (1u << p))) continue;
        unsigned x = tu->x, y = tu->y, log2 = tu->log2_size;
        if (p) {
            if (log2 == 2) {
                x &= ~7u;
                y &= ~7u;
            } else {
                --log2;
            }
        }
        unsigned flags = (tu->cbf & (1u << p)) ? Coded : 0;
        w.tb[p] = add_block(w, x, y, p, log2, flags | (tu->intra ? 0 : Inter));
    }
}

static void on_tb(void* opaque, const HevcTb* tb, const int16_t* values) {
    auto& w = *static_cast<ParserWork*>(opaque);
    unsigned i = w.tb[tb->component];
    if (i >= MAX_BLOCKS) return;
    auto& b = w.record.blocks[i];
    b.qp = tb->qp;
    if (tb->transform_skip) b.flags |= Skip;
    w.result->skip += tb->transform_skip;
    w.result->qp_changed += tb->component == 0 && tb->qp != w.slice.qp;
    for (unsigned k = 0; k < b.side() * b.side(); ++k) w.record.samples[b.sample + k] = values[k];
}

static void on_pcm(void* opaque, const HevcCu* cu, const uint8_t* values) {
    auto& w = *static_cast<ParserWork*>(opaque);
    for (unsigned p = 0; p < 3; ++p) {
        unsigned i = add_block(w, cu->x, cu->y, p, cu->log2_size - (p != 0), Raw);
        if (i >= MAX_BLOCKS) return;
        auto& b = w.record.blocks[i];
        unsigned count = b.side() * b.side();
        for (unsigned k = 0; k < count; ++k) w.record.samples[b.sample + k] = values[k];
        values += count;
    }
}

static void on_cu(void* opaque, const HevcCu* cu) {
    auto& w = *static_cast<ParserWork*>(opaque);
    auto& r = *w.result;
    ++r.cus;
    r.pcm += cu->pcm;
    r.bypass += cu->bypass;
    unsigned n = 1u << cu->log2_size;
    unsigned keep = (cu->bypass || (cu->pcm && w.slice.sps->pcm_no_filter)) ? KeepSample : 0;
    mark_edges(w, cu->x, cu->y, n, n, TuLeft, TuTop, keep);
    if (cu->pred != HEVC_INTRA) {
        if (!cu->root_cbf) {
            for (unsigned p = 0; p < 3; ++p)
                add_block(w, cu->x, cu->y, p, cu->log2_size - (p != 0), Inter);
        }
        if (w.record.pu_count + cu->pu_count > MAX_PUS) {
            r.status = HEVC_SPACE;
            return;
        }
        r.amp += cu->part >= HEVC_2NxnU;
        r.pus += cu->pu_count;
        for (unsigned i = 0; i < cu->pu_count; ++i) {
            const auto& pu = cu->pu[i];
            mark_edges(w, pu.x, pu.y, pu.width, pu.height, PuLeft, PuTop, 0);
            r.bi += pu.motion.used == 3;
            r.weighted += w.slice.type == HEVC_P ? w.slice.pps->weighted_p : w.slice.pps->weighted_b;
            r.merges += pu.merge;
            w.record.pus[w.record.pu_count++] = pu;
        }
    }
    for (unsigned i = w.cu_start; i < w.record.block_count; ++i) {
        auto& b = w.record.blocks[i];
        if (cu->bypass) b.flags |= Bypass;
        if (b.flags & Coded && !(b.flags & (Skip | Bypass))) ++r.coded[b.log2 - 2];
        if (b.flags & (Raw | Inter)) continue;
        unsigned pu = 0;
        if (!b.plane && cu->pu_count == 4) {
            unsigned half = 1u << (cu->log2_size - 1);
            pu = (b.x >= cu->x + half) + 2 * (b.y >= cu->y + half);
        }
        b.mode = b.plane ? cu->pu[0].chroma_mode : cu->pu[pu].luma_mode;
        if (b.plane) r.chroma_modes |= 1u << (b.mode & 31);
        else if (b.mode < 32) r.modes_lo |= 1u << b.mode;
        else r.modes_hi |= 1u << (b.mode - 32);
    }
    w.cu_start = w.record.block_count;
}

static HevcStatus init_picture(ParserWork& w) {
    auto& s = *w.slice.sps;
    auto& p = *w.slice.pps;
    auto& r = *w.result;
    if (s.width > MAX_WIDTH || s.width > w.limit_width || s.height > w.limit_height ||
        s.ctb < 4 || !s.cols || !s.rows) return HEVC_SPACE;
    r.width = s.width;
    r.height = s.height;
    r.ctb = 1u << s.ctb;
    r.cols = s.cols;
    r.rows = s.rows;
    r.output_rows = s.rows;
    for (unsigned i = 0; i < 4; ++i) r.crop[i] = s.crop[i];
    r.flags = (unsigned(s.scaling_enabled) << 0) | (unsigned(s.scaling_present) << 1) |
              (unsigned(p.scaling_present) << 2) | (unsigned(p.tiles) << 3) |
              (unsigned(p.wpp) << 4) | (unsigned(p.transform_skip) << 5) |
              (unsigned(p.constrained_intra) << 6) | (unsigned(p.qp_delta) << 7) |
              (unsigned(s.smooth) << 8);
    w.ctu_bytes = PAGE * pages(r.ctb * r.ctb * 3 / 2);
    if (s.cols * s.rows > w.max_ctus || s.cols * s.rows * (w.ctu_bytes / PAGE) > w.pixel_pages)
        return HEVC_SPACE;
    w.meta_ctu_pages = pages(offsetof(FilterMeta, cell) + (r.ctb / 4) * (r.ctb / 4) * sizeof(FilterCell));
    w.cell_stride = (s.width + 3) >> 2;
    unsigned cell_count = w.cell_stride * (r.ctb >> 1);
    unsigned ctu_count = 2 * s.cols;
    unsigned meta = ctu_count * sizeof(HevcCtu) + cell_count * sizeof(HevcCell);
    unsigned meta_pages = pages(meta);
    r.ring_bytes = meta_pages * PAGE;
    if (r.ring_bytes > w.ring_capacity) return HEVC_SPACE;
    auto* ctus = reinterpret_cast<HevcCtu*>(w.ring);
    auto* cells = reinterpret_cast<HevcCell*>(ctus + ctu_count);
    w.picture = {cells, ctus, cell_count, s.cols * s.rows};
    w.motion_key = UINT32_MAX;
    w.config.scaling_enabled = s.scaling_enabled;
    w.config.scaling = p.scaling_present ? p.scaling : s.scaling;
    w.config.smooth = s.smooth;
    w.config.pcm_depth[0] = s.pcm_depth[0];
    w.config.pcm_depth[1] = s.pcm_depth[1];
    return HEVC_OK;
}

static void fetch_ebsp(void* ctx, uint32_t offset, const uint8_t** ptr,
                       uint32_t* win_start, uint32_t* win_end) {
    auto& w = *static_cast<ParserWork*>(ctx);
    uint32_t aligned = offset & ~(CACHE_BYTES - 1);
    unsigned first_page = aligned / PAGE;
    unsigned total_pages = pages(w.input_size);
    unsigned count = total_pages > first_page ? smaller(CACHE_PAGES, total_pages - first_page) : 1;
    read_pages<Input>(w.input_address, first_page, count, w.ebsp_cache);
    finish_reads(w);
    *ptr = w.ebsp_cache;
    *win_start = aligned;
    *win_end = aligned + count * PAGE;
}

static void fetch_rbsp(void* ctx, uint32_t offset, const uint8_t** ptr,
                       uint32_t* win_start, uint32_t* win_end) {
    auto& w = *static_cast<ParserWork*>(ctx);
    uint32_t aligned = offset & ~(CACHE_BYTES - 1);
    unsigned first_page = aligned / PAGE;
    unsigned count = w.rbsp_pages > first_page ? smaller(CACHE_PAGES, w.rbsp_pages - first_page) : 1;
    read_pages<Scratch>(w.scratch_address, rbsp_base(w) + first_page, count, w.rbsp_cache);
    finish_reads(w);
    *ptr = w.rbsp_cache;
    *win_start = aligned;
    *win_end = aligned + count * PAGE;
}

static void flush_rbsp(void* ctx, uint32_t offset, uint32_t len) {
    auto& w = *static_cast<ParserWork*>(ctx);
    write_pages<Scratch>(w.scratch_address, rbsp_base(w) + offset / PAGE, pages(len), w.rbsp_cache);
    finish_writes(w);
}

static void launch_streamed(ParserWork& w) {
    auto& r = *w.result;
    r.pictures = 1;
    r.flags |= StreamedFlag;
    unsigned page = grid_base(w);
    write_pages<Scratch>(w.scratch_address, page, 1, &r);
    write_pages<Scratch>(w.scratch_address, page + 1, pages(sizeof(ReconConfig)), &w.config);
    if (!drain_writes(w.result)) return;
    w.launched = 1;
    for (unsigned worker = 1; worker <= WORKERS; ++worker) notify(worker, PictureReady);
    finish_atomics(w);
}

static void publish_ctu(ParserWork& w, unsigned rs) {
    write_metadata(w, rs);
    w.record.last_level = dependencies(w);
    write_ctu_record(w, rs);
    ++w.result->written;
    if (w.launched) notify(1 + ((rs / w.result->cols) % WORKERS), CtuReady);
}

static HevcStatus decode_slice(ParserWork& w, const HevcNal& nal, unsigned length) {
    auto& s = w.slice;
    auto& r = *w.result;
    HevcStatus st = hevc_slice_header(&w.stream.params, &nal, &w.rbsp_src, length,
                                      r.slices ? &w.previous : nullptr, &s);
    if (st) return st;
    if (s.first) {
        if (r.slices) return HEVC_ORDER;
        st = init_picture(w);
        if (st) return st;
        st = start_dpb(w);
        if (st) return st;
        r.type = s.type;
        r.poc = s.poc;
        r.slot = w.slot;
        if (!s.pps->tiles) launch_streamed(w);
        if (r.status) return static_cast<HevcStatus>(r.status);
    } else if (!r.slices || w.previous.pps != s.pps || w.previous.sps != s.sps) {
        return HEVC_ORDER;
    } else {
        s.poc = w.previous.poc;
        if (!s.dependent) {
            st = select_references(w);
            if (st) return st;
        }
    }
    r.filters |= (!s.deblock_off ? 1 : 0) | ((s.sao[0] || s.sao[1]) ? 2 : 0);
    w.record.weighted = s.type == HEVC_P ? s.pps->weighted_p : s.type == HEVC_B && s.pps->weighted_b;
    for (unsigned l = 0; l < 2; ++l) {
        w.record.denom[l] = s.denom[l];
        for (unsigned i = 0; i < s.refs[l]; ++i) w.record.weight[l][i] = s.weight[l][i];
    }
    ++r.slices;
    r.dependent += s.dependent;
    st = hevc_entries_init(&w.entries, &w.ebsp_src, &nal, &s, &w.rbsp_src, length);
    if (st) return st;
    HevcSink sink{&w, on_cu, on_tu, on_tb, on_pcm, nullptr, collocated_motion};
    HevcSubstream span;
    while ((st = hevc_entry_next(&w.entries, &span)) == HEVC_OK) {
        if (span.first_ts != w.next_ts) return HEVC_ORDER;
        unsigned source = hevc_wpp_source(&s, span.first_ts);
        if (source != HEVC_NO_CTU && source != w.wavefront_rs) return HEVC_ORDER;
        const auto* seed = source == HEVC_NO_CTU ? &w.dependent : &w.wavefront;
        st = hevc_job_start(&w.job, &s, &span, &w.rbsp_src, &w.picture, &w.parser_dpb, &sink, seed);
        while (st == HEVC_OK) {
            unsigned rs = hevc_ts_to_rs(&s, w.job.next_ts);
            unsigned cx = rs % r.cols;
            w.record.block_count = w.record.sample_count = w.record.ref_count = w.cu_start = 0;
            w.record.pu_count = 0;
            for (unsigned i = 0; i < (r.ctb >> 2) * (r.ctb >> 2); ++i) w.meta.cell[i].flags = 0;
            bool snapshot = s.pps->wpp && cx == w.job.row_start + 1;
            st = hevc_job_ctu(&w.job, snapshot ? &w.wavefront : nullptr);
            r.cabac_bit = w.job.cabac.bits.pos;
            if (st != HEVC_OK && st != HEVC_END) return st;
            if (r.status) return static_cast<HevcStatus>(r.status);
            ++r.ctus;
            if (snapshot) w.wavefront_rs = rs;
            publish_ctu(w, rs);
        }
        if (st != HEVC_END) return st;
        w.next_ts = w.job.next_ts;
        hevc_job_save(&w.job, &w.dependent);
    }
    w.previous = s;
    return st == HEVC_END ? HEVC_OK : st;
}

extern "C" __attribute__((used, noinline)) void decode(ParserWork* work, uint32_t size) {
    auto& w = *work;
    auto& r = *w.result;
    if (size == 0) {
        while (bump(w)) {}
        return;
    }
    w.next_ts = 0;
    w.wavefront_rs = HEVC_NO_CTU;
    uint32_t cursor = 0;
    HevcNal nal;
    HevcStatus st;
    while ((st = hevc_annex_b(&w.ebsp_src, size, &cursor, &nal)) == HEVC_OK) {
        if (nal.type == 36 || nal.type == 37) {
            w.stream.poc.after_eos = 1;
            continue;
        }
        if ((nal.type == 8 || nal.type == 9) && w.stream.poc.no_rasl_output) continue;
        if (nal.type > 34 || (nal.type > 21 && nal.type < 32)) continue;
        r.nal = nal.type;
        uint32_t length = 0;
        st = hevc_rbsp_paged(&w.ebsp_src, &nal, w.rbsp_cache, CACHE_BYTES, flush_rbsp, &w, size, &length);
        if (st) break;
        w.rbsp_pages = pages(length);
        w.rbsp_src.buf = w.rbsp_cache;
        if (length <= CACHE_BYTES) {
            w.rbsp_src.win_start = 0;
            w.rbsp_src.win_end = length;
        } else {
            w.rbsp_src.win_start = 0;
            w.rbsp_src.win_end = 0;
        }
        if (nal.type >= 32) {
            st = r.slices ? HEVC_ORDER : hevc_parameter_set(&w.stream.params, nal.type, &w.rbsp_src, length);
            w.saw_parameters = 1;
        } else {
            st = decode_slice(w, nal, length);
        }
        if (st) break;
    }
    if (st != HEVC_END) {
        r.status = st;
    } else if (r.slices) {
        if (w.next_ts != w.picture.ctu_count || r.written != r.cols * r.rows) {
            r.status = HEVC_ORDER;
        } else {
            r.pictures = 1;
        }
    }
}

__attribute__((naked, noinline, noipa)) static void on_stack(ParserWork*, uint32_t, uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a2\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, decode\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

void kernel_main() {
    uint32_t input_address = get_arg_val<uint32_t>(0);
    uint32_t output_address = get_arg_val<uint32_t>(3);
    unsigned size = get_arg_val<uint32_t>(6);
    cb_reserve_back(5, get_arg_val<uint32_t>(7));
    unsigned stack = aligned_arena(), work_base = stack + STACK_BYTES;
    unsigned header = work_base + PAGE * pages(sizeof(ParserWork));
    auto* w = reinterpret_cast<ParserWork*>(work_base);
    auto* result = reinterpret_cast<Result*>(header);
    clear_page(header);
    prepare_stack(stack);
    w->result = result;
    w->ring = reinterpret_cast<uint8_t*>(header + PAGE);
    w->input_address = input_address;
    w->input_size = size;
    w->rbsp_pages = 0;
    w->launched = 0;
    w->ebsp_src = {w->ebsp_cache, 0, 0, fetch_ebsp, w};
    w->rbsp_src = {w->rbsp_cache, 0, 0, fetch_rbsp, w};
    w->limit_width = get_arg_val<uint32_t>(8);
    w->limit_height = get_arg_val<uint32_t>(9);
    w->ring_capacity = get_arg_val<uint32_t>(10);
    configure_storage(*w);
    w->emitted = 0;
    bool reset = get_arg_val<uint32_t>(13);
    w->saw_parameters = reset;
    if (reset) {
        for (auto& v : w->stream.params.vps) v.valid = 0;
        for (auto& s : w->stream.params.sps) s.valid = 0;
        for (auto& p : w->stream.params.pps) p.valid = 0;
        for (auto& p : w->stream.dpb) p.pending = p.reference = 0;
        w->stream.poc = {};
    } else {
        read_pages<Scratch>(w->scratch_address, 0, RAW, &w->stream);
        finish_reads(*w);
    }
    uint64_t t_start = get_timestamp();
    on_stack(w, size, work_base);
    result->parse_ticks = get_timestamp() - t_start;
    result->stack_used = stack_peak(stack);
    result->work_bytes = sizeof(ParserWork);
    unsigned page = grid_base(*w);
    if (!result->status) {
        write_pages<Scratch>(w->scratch_address, final_result_page(*w), 1, result);
        if (!w->launched) {
            write_pages<Scratch>(w->scratch_address, page, 1, result);
            if (result->pictures)
                write_pages<Scratch>(w->scratch_address, page + 1, pages(sizeof(ReconConfig)), &w->config);
        }
        finish_writes(*w);
    }
    if (!w->launched && !result->status) {
        for (unsigned worker = 1; worker <= WORKERS; ++worker) notify(worker, PictureReady);
    }
    unsigned done_val = (!result->status && result->pictures) ? 1u : 2u;
    for (unsigned worker = 1; worker <= WORKERS; ++worker) notify_val(worker, ParseDone, done_val);
    finish_atomics(*w);
    if (!wait_signal(PictureDone, WORKERS, PICTURE_WAIT_TICKS)) result->status = HEVC_TIMEOUT;
    if (!result->status) {
        for (unsigned worker = 0; worker < WORKERS; ++worker) {
            read_pages<Scratch>(w->scratch_address, page + 1 + pages(sizeof(ReconConfig)) + worker,
                                1, w->counter_page);
            if (!drain_reads(result)) break;
            const auto& stats = *reinterpret_cast<const Result*>(w->counter_page);
            if (stats.status) {
                result->status = stats.status;
                break;
            }
            if (result->pictures) {
                result->batches += stats.batches;
                result->weak += stats.weak;
                result->strong += stats.strong;
                result->db_y += stats.db_y;
                result->db_c += stats.db_c;
                result->sao_band += stats.sao_band;
                result->sao_edge += stats.sao_edge;
                if (stats.ctus_done) ++result->active_workers;
                if (result->worker_ticks < stats.worker_ticks) result->worker_ticks = stats.worker_ticks;
                if (result->stack_used < stats.stack_used) result->stack_used = stats.stack_used;
            }
        }
        if (!result->status && result->pictures) finish_dpb(*w);
    }
    result->total_ticks = get_timestamp() - t_start;
    if (!result->status) {
        unsigned first = w->saw_parameters ? 0 : offsetof(StreamState, poc) / PAGE;
        write_pages<Scratch>(w->scratch_address, first, RAW - first,
                             reinterpret_cast<const uint8_t*>(&w->stream) + first * PAGE);
    }
    write_pages<Header>(output_address, 0, 1, result);
    finish_writes(*w);
}
