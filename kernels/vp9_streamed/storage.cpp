// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

static void reset_ref_cache(FrameWork* w) {
    for (unsigned i = 0; i < REF_WIN_PAGES; ++i) w->ref_tag[i] = 0xffffffffu;
    w->ref_hand = 0;
}

static int reference_physical(FrameWork* w, unsigned slot) {
    const auto& f = w->active->frame;
    const auto& picture = w->active->refs[slot];
    unsigned phys = w->slots[slot];
    // VP9 §8.5.2.3 limits each axis independently.
    if (phys >= REF_PHYSICAL_SLOTS || !picture.width || !picture.height ||
        picture.width > 2 * f.picture.width || picture.height > 2 * f.picture.height ||
        f.picture.width > 16 * picture.width || f.picture.height > 16 * picture.height) {
        w->status = VP9_REFERENCE;
        return -1;
    }
    unsigned cols = (picture.width + 63) >> 6;
    unsigned rows = (picture.height + 63) >> 6;
    if (cols * rows * SB_TILE_PAGES > w->frame_pages) {
        w->status = VP9_CAPACITY;
        return -1;
    }
    return int(phys);
}

static __attribute__((noinline)) bool fetch_ref_pages(FrameWork* w, const uint32_t* need,
                                                      unsigned count, const uint8_t** ptrs) {
    if (timeout_site) return false;
    uint8_t pinned[REF_WIN_PAGES] = {};
    int8_t slot_of[REF_CHUNK_PAGES];
    unsigned misses = 0;
    for (unsigned i = 0; i < count; ++i) {
        slot_of[i] = -1;
        uint32_t tag = need[i];
        for (unsigned s = 0; s < REF_WIN_PAGES; ++s) {
            if (w->ref_tag[s] == tag) {
                slot_of[i] = int8_t(s);
                pinned[s] = 1;
                break;
            }
        }
        if (slot_of[i] < 0) ++misses;
    }
    if (misses) {
        const auto refs = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                         get_arg_val<uint32_t>(3), PAGE);
        for (unsigned i = 0; i < count; ++i) {
            if (slot_of[i] >= 0) continue;
            unsigned s = w->ref_hand;
            while (pinned[s]) s = (s + 1) & (REF_WIN_PAGES - 1);
            w->ref_hand = (s + 1) & (REF_WIN_PAGES - 1);
            pinned[s] = 1;
            w->ref_tag[s] = need[i];
            slot_of[i] = int8_t(s);
            noc_async_read_page(need[i], refs, addr(w->ref_win) + s * PAGE);
        }
        if (!wait_reads(w->rt.waits, NOC_READ_DRAIN)) {
            reset_ref_cache(w);
            return false;
        }
    }
    for (unsigned i = 0; i < count; ++i)
        ptrs[i] = w->ref_win + unsigned(slot_of[i]) * PAGE;
    return true;
}

static __attribute__((noinline)) void flush_sb_pages(FrameWork* w, unsigned sy, unsigned sx,
                                                     const uint8_t* src, unsigned first_sub,
                                                     unsigned count) {
    const auto refs = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                     get_arg_val<uint32_t>(3), PAGE);
    uint32_t base = w->cur_physical * w->frame_pages +
                    SB_TILE_PAGES * (sy * w->active->columns + sx);
    asm volatile("fence" ::: "memory");
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(base + first_sub + i, refs, addr(src) + i * PAGE);
}

// Post-fence output packer: reuses the 48 contiguous freed L1 arena pages
// [ref_win .. out_stage) as a 44-page DRAM cache (>30 SB cols at 1080p!)
// plus a 2-page double-buffered output stage with batched async reads and
// incremental raster coordinates (zero divides inside the page loop).
static __attribute__((noinline)) void pack_output(FrameWork* w, unsigned phys) {
    constexpr unsigned PACK_CACHE = 44;
    const auto& f = w->active->frame;
    const unsigned width = f.picture.width, height = f.picture.height;
    const unsigned cw = (width + 1) >> 1, ch = (height + 1) >> 1;
    const uint32_t y_bytes = width * height, uv_bytes = cw * ch;
    const uint32_t out_bytes = y_bytes + 2 * uv_bytes;
    const unsigned total_pages = pages(out_bytes);
    const unsigned sb_cols = w->active->columns;
    const uint32_t ref_base = phys * w->frame_pages;
    const auto refs = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                     get_arg_val<uint32_t>(3), PAGE);
    const auto out = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(3)>(),
                                    get_arg_val<uint32_t>(2), PAGE);
    uint8_t* cache_base = w->ref_win;
    uint8_t* out_bufs[2] = { cache_base + PACK_CACHE * PAGE, cache_base + (PACK_CACHE + 1) * PAGE };
    uint32_t tags[PACK_CACHE];
    for (unsigned i = 0; i < PACK_CACHE; ++i) tags[i] = 0xffffffffu;
    unsigned hand = 0;

    unsigned p_lo = (total_pages * w->rank) / w->workers;
    unsigned p_hi = (total_pages * (w->rank + 1)) / w->workers;
    w->profile_buf[30] = p_hi - p_lo;
    if (p_lo >= p_hi) return;

    // Initialize incremental (plane, row, col) once from p_lo * PAGE.
    uint32_t init_pos = p_lo * PAGE;
    unsigned plane, row, col, pitch, ph;
    if (init_pos < y_bytes) {
        plane = 0; row = init_pos / width; col = init_pos % width; pitch = width; ph = height;
    } else if (init_pos < y_bytes + uv_bytes) {
        uint32_t p = init_pos - y_bytes;
        plane = 1; row = p / cw; col = p % cw; pitch = cw; ph = ch;
    } else {
        uint32_t p = init_pos - y_bytes - uv_bytes;
        plane = 2; row = p / cw; col = p % cw; pitch = cw; ph = ch;
    }

    struct Seg { uint16_t dst_pos, src_off, take; uint8_t slot; };
    unsigned buf_idx = 0;
    bool pending_write = false;

    for (unsigned out_page = p_lo; out_page < p_hi; ++out_page) {
        uint32_t byte_off = out_page * PAGE;
        unsigned remain = smaller(PAGE, out_bytes - byte_off);
        Seg segs[36];
        uint8_t pinned[PACK_CACHE] = {};
        unsigned nseg = 0, dst_pos = 0;
        bool issued_read = false;
        uint8_t* dst = out_bufs[buf_idx];

        while (dst_pos < remain) {
            unsigned sub = plane != 0, side = 64u >> sub;
            unsigned sx = col >> (6 - sub), sy = row >> (6 - sub);
            unsigned in_x = col & (side - 1), in_y = row & (side - 1);
            uint32_t dram_page = ref_base + SB_TILE_PAGES * (sy * sb_cols + sx) +
                                 (plane ? (3u + plane) : (in_y >> 4));
            unsigned src_off = plane ? ((in_y << 5) | in_x) : (((in_y & 15) << 6) | in_x);
            unsigned take = smaller(remain - dst_pos, smaller(pitch - col, side - in_x));

            // Lookup or allocate cache slot (batching reads across the whole output page).
            unsigned slot = PACK_CACHE;
            for (unsigned s = 0; s < PACK_CACHE; ++s) {
                if (tags[s] == dram_page) { slot = s; break; }
            }
            if (slot == PACK_CACHE) {
                while (pinned[hand]) { if (++hand == PACK_CACHE) hand = 0; }
                slot = hand;
                if (++hand == PACK_CACHE) hand = 0;
                tags[slot] = dram_page;
                noc_async_read_page(dram_page, refs, addr(cache_base) + slot * PAGE);
                issued_read = true;
            }
            pinned[slot] = 1;
            segs[nseg++] = { uint16_t(dst_pos), uint16_t(src_off), uint16_t(take), uint8_t(slot) };
            dst_pos += take;
            col += take;
            if (col == pitch) {
                col = 0;
                if (++row == ph && plane < 2) {
                    ++plane; row = 0; pitch = cw; ph = ch;
                }
            }
            if (nseg == 36 || dst_pos == remain) {
                if (issued_read) {
                    received(w->rt.waits);
                    if (timeout_site) return;
                    issued_read = false;
                }
                for (unsigned i = 0; i < nseg; ++i)
                    copy_span(dst + segs[i].dst_pos, cache_base + unsigned(segs[i].slot) * PAGE + segs[i].src_off, segs[i].take);
                nseg = 0;
                for (unsigned s = 0; s < PACK_CACHE; ++s) pinned[s] = 0;
            }
        }
        for (unsigned i = remain; i < PAGE; ++i) dst[i] = 0;
        if (pending_write) {
            sent(w->rt.waits);
            if (timeout_site) return;
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_page(out_page, out, addr(dst));
        pending_write = true;
        buf_idx ^= 1u;
    }
    if (pending_write) sent(w->rt.waits);
}
