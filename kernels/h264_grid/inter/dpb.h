// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static __attribute__((noinline)) bool parser_dram_read(ParserWork& w, uint32_t base_addr, unsigned page,
                                                       unsigned count, uint32_t dst) {
    auto acc = TensorAccessor(TensorAccessorArgs<0>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_read_page(page + i, acc, dst + i * PAGE);
    if (drain_reads()) return true;
    w.aborted = true;
    return false;
}
static __attribute__((noinline)) bool parser_dram_write(ParserWork& w, uint32_t base_addr, unsigned page,
                                                        unsigned count, uint32_t src) {
    mem_fence();
    auto acc = TensorAccessor(TensorAccessorArgs<0>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(page + i, acc, src + i * PAGE);
    if (drain_writes()) return true;
    w.aborted = true;
    return false;
}
static inline void parser_dram_write_async(uint32_t base_addr, unsigned page, unsigned count, uint32_t src) {
    mem_fence();
    auto acc = TensorAccessor(TensorAccessorArgs<0>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(page + i, acc, src + i * PAGE);
}

static __attribute__((noinline)) bool parser_write_mb_row(ParserWork& w, unsigned slot, unsigned my) {
    return parser_dram_write(w, get_arg_val<uint32_t>(P_Motion), slot * w.motion_pages + my * w.row_motion_pages,
                             w.row_motion_pages, reinterpret_cast<uint32_t>(w.mb_rows[my & 1]));
}

static void ensure_col_row(ParserWork& w, unsigned my) {
    if (w.col_slot < 0 || w.col_row == int(my)) return;
    if (parser_dram_read(w, get_arg_val<uint32_t>(P_Motion),
                         unsigned(w.col_slot) * w.motion_pages + my * w.row_motion_pages,
                         w.row_motion_pages, reinterpret_cast<uint32_t>(w.colocated))) w.col_row = int(my);
}

static unsigned slot_for(const Stream& stream, int32_t id) {
    for (unsigned i = 0; i < DPB_SLOTS; ++i)
        if (stream.slot[i].id == uint32_t(id)) return i;
    return DPB_SLOTS;
}

static __attribute__((noinline)) H264Status prepare_lists(ParserWork& w) {
    auto& stream = *w.stream;
    auto status = h264_slice_lists(&stream.dpb, &w.picture, &w.slice, &w.lists);
    if (status) return status;
    for (unsigned l = 0; l < 2; ++l) {
        for (unsigned i = 0; i < H264_LIST_REFS; ++i) {
            w.reference_slot[l][i] = DPB_SLOTS;
            w.slice_job.reference_slot[l][i] = uint8_t(DPB_SLOTS);
            w.slice_job.ref_poc[l][i] = 0;
            w.slice_job.ref_long[l][i] = 0;
        }
        for (unsigned i = 0; i < w.slice.refs[l]; ++i) {
            const auto* ref = w.lists.ref[l][i];
            unsigned slot = DPB_SLOTS;
            if (ref && !ref->pic.non_existing) {
                slot = slot_for(stream, ref->pic.id);
                if (slot == DPB_SLOTS || ref->pic.width != w.picture.width ||
                    ref->pic.height != w.picture.height) return H264_MISSING;
            }
            w.reference_slot[l][i] = slot;
            w.slice_job.reference_slot[l][i] = uint8_t(slot);
            if (ref) {
                w.slice_job.ref_poc[l][i] = ref->pic.poc;
                w.slice_job.ref_long[l][i] = ref->long_index >= 0 ? 1 : 0;
            }
        }
    }
    if (w.slice.type != H264_B || !w.lists.ref[1][0] || w.reference_slot[1][0] == DPB_SLOTS) {
        w.col_slot = -1;
        w.col_row = -1;
        return H264_OK;
    }
    unsigned slot = w.reference_slot[1][0];
    if (int(slot) != w.col_slot) {
        for (unsigned i = 0; i < stream.dpb.count; ++i) {
            stream.dpb.ref[i].pic.mb = nullptr;
            stream.dpb.ref[i].pic.mb_window_rows = 0;
        }
        w.col_slot = int(slot);
        w.col_row = -1;
    }
    for (unsigned i = 0; i < stream.dpb.count; ++i) {
        auto& ref = stream.dpb.ref[i];
        if (&ref == w.lists.ref[1][0]) {
            ref.pic.mb = w.colocated;
            ref.pic.mb_window_rows = 1;
        }
    }
    ensure_col_row(w, w.slice.first_mb / w.picture.width);
    return H264_OK;
}

static unsigned reference_slots(const Stream& stream) {
    unsigned mask = 0;
    for (unsigned i = 0; i < stream.dpb.count; ++i) {
        const auto& pic = stream.dpb.ref[i].pic;
        if (pic.non_existing) continue;
        unsigned slot = slot_for(stream, pic.id);
        if (slot < DPB_SLOTS) mask |= 1u << slot;
    }
    return mask;
}

static unsigned alloc_free_slot(const Stream& stream) {
    unsigned keep = reference_slots(stream);
    for (unsigned i = 0; i < DPB_SLOTS; ++i)
        if (stream.slot[i].pending) keep |= 1u << i;
    unsigned slot = 0;
    while (slot < DPB_SLOTS && (keep & (1u << slot))) ++slot;
    return slot;
}

static unsigned max_dpb_mbs(const H264Sps& s) {
    if (s.level == 11 && (s.constraints & 0x10) && s.profile != 100) return 396;
    switch (s.level) {
    case 9: case 10: return 396;
    case 11: return 900;
    case 12: case 13: case 20: return 2376;
    case 21: return 4752;
    case 22: case 30: return 8100;
    case 31: return 18000;
    case 32: return 20480;
    case 40: case 41: return 32768;
    case 42: return 34816;
    case 50: return 110400;
    case 51: case 52: return 184320;
    default: return 696320;
    }
}

static void output_picture(ParserWork& w, unsigned i) {
    auto& r = *w.result;
    auto& s = w.stream->slot[i];
    unsigned y_rp = pages(256 * s.cols), c_rp = pages(64 * s.cols);
    unsigned width = 16 * s.cols - 2 * (s.crop[0] + s.crop[1]);
    unsigned height = 16 * s.rows - 2 * (s.crop[2] + s.crop[3]);
    uint32_t out_dram = get_arg_val<uint32_t>(P_Output0 + r.count);
    uint32_t pix_dram = get_arg_val<uint32_t>(P_Pixels);
    unsigned stage = reinterpret_cast<uint32_t>(w.row_stage);
    unsigned out_addr = reinterpret_cast<uint32_t>(w.out_page);
    unsigned out_pos = 0, out_page_idx = 0;

    auto emit_bytes = [&](const uint8_t* src, unsigned len) -> bool {
        while (len) {
            if (out_pos == 0u && len >= PAGE && (reinterpret_cast<uintptr_t>(src) & 63u) == 0u) {
                unsigned full_pages = len >> 10;
                if (!parser_dram_write(w, out_dram, out_page_idx, full_pages,
                                       static_cast<uint32_t>(reinterpret_cast<uintptr_t>(src)))) return false;
                out_page_idx += full_pages;
                unsigned bytes = full_pages << 10;
                src += bytes;
                len -= bytes;
                continue;
            }
            unsigned avail = PAGE - out_pos;
            unsigned take = len < avail ? len : avail;
            uint8_t* dst = w.out_page + out_pos;
            unsigned rem = take;
            if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3u) == 0u) && rem >= 4u) {
                auto* dw = reinterpret_cast<uint32_t*>(dst);
                const auto* sw = reinterpret_cast<const uint32_t*>(src);
                while (rem >= 16u) {
                    dw[0] = sw[0]; dw[1] = sw[1]; dw[2] = sw[2]; dw[3] = sw[3];
                    dw += 4; sw += 4; rem -= 16u;
                }
                while (rem >= 4u) { *dw++ = *sw++; rem -= 4u; }
                dst = reinterpret_cast<uint8_t*>(dw);
                src = reinterpret_cast<const uint8_t*>(sw);
            }
            while (rem--) *dst++ = *src++;
            out_pos += take;
            len -= take;
            if (out_pos == PAGE) {
                if (!parser_dram_write(w, out_dram, out_page_idx++, 1u, out_addr)) return false;
                out_pos = 0u;
            }
        }
        return true;
    };

    for (unsigned p = 0; p < 3; ++p) {
        unsigned sub = p != 0;
        unsigned stride = (16 * s.cols) >> sub;
        unsigned mb_h_px = 16 >> sub;
        unsigned rp = p ? c_rp : y_rp;
        unsigned plane_base = i * w.pixel_pages;
        if (p == 1) plane_base += s.rows * y_rp;
        else if (p == 2) plane_base += s.rows * (y_rp + c_rp);
        unsigned y0 = (2 * s.crop[2]) >> sub;
        unsigned x0 = (2 * s.crop[0]) >> sub;
        unsigned cols = width >> sub;
        unsigned rows = height >> sub;
        unsigned first_row = y0 / mb_h_px;
        unsigned last_row = (y0 + rows - 1) / mb_h_px;
        bool full_width = (x0 == 0u && cols == stride);
        for (unsigned my = first_row; my <= last_row; ++my) {
            if (!parser_dram_read(w, pix_dram, plane_base + my * rp, rp, stage)) return;
            unsigned r_start = (my == first_row) ? (y0 % mb_h_px) : 0;
            unsigned r_end = (my == last_row) ? ((y0 + rows - 1) % mb_h_px + 1) : mb_h_px;
            if (full_width) {
                if (!emit_bytes(w.row_stage + r_start * stride, (r_end - r_start) * stride)) return;
            } else {
                for (unsigned ry = r_start; ry < r_end; ++ry)
                    if (!emit_bytes(w.row_stage + ry * stride + x0, cols)) return;
            }
        }
    }
    if (out_pos) {
        for (unsigned k = out_pos; k < PAGE; ++k) w.out_page[k] = 0;
        if (!parser_dram_write(w, out_dram, out_page_idx++, 1, out_addr)) return;
    }
    r.display[r.count++] = {s.id, width, height, s.poc};
    s.pending = false;
}

static void drain(ParserWork& w, unsigned reorder, unsigned buffering) {
    const auto& stream = *w.stream;
    unsigned refs = reference_slots(stream), pending = 0, used = stream.dpb.count;
    for (unsigned i = 0; i < DPB_SLOTS; ++i) {
        if (!stream.slot[i].pending) continue;
        ++pending;
        if (!(refs & (1u << i))) ++used;
    }
    while (pending && (pending > reorder || used > buffering)) {
        unsigned first = DPB_SLOTS;
        for (unsigned i = 0; i < DPB_SLOTS; ++i) {
            const auto& p = stream.slot[i];
            if (p.pending && (first == DPB_SLOTS || p.poc < stream.slot[first].poc ||
                (p.poc == stream.slot[first].poc && p.id < stream.slot[first].id))) first = i;
        }
        output_picture(w, first);
        if (w.aborted) return;
        if (!(refs & (1u << first))) --used;
        --pending;
    }
}

static bool mmco_reset(const H264Slice& s) {
    for (unsigned i = 0; i < s.mmcos; ++i)
        if (s.mmco[i].op == 5) return true;
    return false;
}

static __attribute__((noinline)) H264Status publish(ParserWork& w, bool reset) {
    auto& stream = *w.stream;
    unsigned slot = w.dst_slot;
    for (unsigned i = 0; i < stream.dpb.count; ++i) {
        stream.dpb.ref[i].pic.mb = nullptr;
        stream.dpb.ref[i].pic.mb_window_rows = 0;
    }
    auto status = h264_picture_commit(&stream.dpb, &w.first, &w.picture);
    if (status) return status;
    for (unsigned i = 0; i < stream.dpb.count; ++i) {
        stream.dpb.ref[i].pic.mb = nullptr;
        stream.dpb.ref[i].pic.mb_window_rows = 0;
    }

    const auto& s = *w.first.sps;
    stream.slot[slot] = {uint32_t(w.picture.id), reset ? 0 : w.picture.poc,
                         s.width_mbs, s.height_mbs, {s.crop[0], s.crop[1], s.crop[2], s.crop[3]}, true};
    ++stream.next_id;
    unsigned buffering = unsigned(clamp(max_dpb_mbs(s) / w.picture.capacity, 1, H264_REFS));
    unsigned reorder = s.profile == 100 && (s.constraints & 0x10) ? 0 : buffering;
    if (s.restriction) {
        buffering = s.max_buffering;
        reorder = s.max_reorder;
    }
    w.result->reference_count = stream.dpb.count;
    drain(w, reorder, buffering);
    return H264_OK;
}
