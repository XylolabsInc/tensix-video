static void reset_ref_cache(FrameWork* w) {
    for (unsigned i = 0; i < REF_WIN_PAGES; ++i) w->ref_tag[i] = 0xffffffffu;
    w->ref_hand = 0;
}

static int reference_physical(FrameWork* w, unsigned selector) {
    const auto& f = w->active->frame;
    unsigned slot = f.ref_slot[selector];
    const auto& picture = w->active->refs[slot];
    if (picture.width != f.picture.width || picture.height != f.picture.height) {
        w->status = VP9_REFERENCE;
        return -1;
    }
    return int(w->slots[slot]);
}

static __attribute__((noinline)) void fetch_ref_pages(FrameWork* w, const uint32_t* need,
                                                      unsigned count, const uint8_t** ptrs) {
    const auto refs = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                     get_arg_val<uint32_t>(3), PAGE);
    uint8_t pinned[REF_WIN_PAGES] = {};
    int8_t slot_of[6];
    for (unsigned i = 0; i < count; ++i) {
        slot_of[i] = -1;
        for (unsigned s = 0; s < REF_WIN_PAGES; ++s) {
            if (w->ref_tag[s] == need[i]) {
                slot_of[i] = int8_t(s);
                pinned[s] = 1;
                break;
            }
        }
    }
    bool issued = false;
    for (unsigned i = 0; i < count; ++i) {
        if (slot_of[i] >= 0) continue;
        unsigned s = w->ref_hand;
        while (pinned[s]) s = (s + 1) & (REF_WIN_PAGES - 1);
        w->ref_hand = (s + 1) & (REF_WIN_PAGES - 1);
        pinned[s] = 1;
        w->ref_tag[s] = need[i];
        slot_of[i] = int8_t(s);
        noc_async_read_page(need[i], refs, addr(w->ref_win) + s * PAGE);
        issued = true;
    }
    if (issued) received(w->rt.waits);
    for (unsigned i = 0; i < count; ++i)
        ptrs[i] = w->ref_win + unsigned(slot_of[i]) * PAGE;
}

static const uint8_t* ref_get_page(FrameWork* w, uint32_t page) {
    const uint8_t* ptr = nullptr;
    fetch_ref_pages(w, &page, 1, &ptr);
    return ptr;
}

static __attribute__((noinline)) void flush_sb_pages(FrameWork* w, unsigned sy, unsigned sx,
                                                     const uint8_t* src, unsigned first_sub,
                                                     unsigned count) {
    const auto refs = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(4)>(),
                                     get_arg_val<uint32_t>(3), PAGE);
    uint32_t base = w->cur_physical * w->frame_pages +
                    SB_TILE_PAGES * (sy * w->active->columns + sx);
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(base + first_sub + i, refs, addr(src) + i * PAGE);
}

static __attribute__((noinline)) void pack_output(FrameWork* w, unsigned phys) {
    const auto& f = w->active->frame;
    const unsigned width = f.picture.width, height = f.picture.height;
    const unsigned cw = (width + 1) >> 1, ch = (height + 1) >> 1;
    const uint32_t y_bytes = width * height, uv_bytes = cw * ch;
    const uint32_t out_bytes = y_bytes + 2 * uv_bytes;
    const unsigned total_pages = pages(out_bytes);
    const unsigned sb_cols = w->active->columns;
    const uint32_t ref_base = phys * w->frame_pages;
    const auto out = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(3)>(),
                                    get_arg_val<uint32_t>(2), PAGE);
    reset_ref_cache(w);
    unsigned p_lo = (total_pages * w->rank) / w->workers;
    unsigned p_hi = (total_pages * (w->rank + 1)) / w->workers;
    w->profile_buf[30] = p_hi - p_lo;
    for (unsigned out_page = p_lo; out_page < p_hi && !timeout_site; ++out_page) {
        uint32_t byte_off = out_page * PAGE;
        unsigned remain = smaller(PAGE, out_bytes - byte_off);
        unsigned dst_pos = 0;
        while (dst_pos < remain && !timeout_site) {
            uint32_t pos = byte_off + dst_pos;
            unsigned plane, row, col, pitch;
            if (pos < y_bytes) {
                plane = 0; row = pos / width; col = pos % width; pitch = width;
            } else if (pos < y_bytes + uv_bytes) {
                uint32_t p = pos - y_bytes;
                plane = 1; row = p / cw; col = p % cw; pitch = cw;
            } else {
                uint32_t p = pos - y_bytes - uv_bytes;
                plane = 2; row = p / cw; col = p % cw; pitch = cw;
            }
            unsigned sub = plane != 0, side = 64u >> sub;
            unsigned sx = col >> (6 - sub), sy = row >> (6 - sub);
            unsigned in_x = col & (side - 1), in_y = row & (side - 1);
            uint32_t dram_page = ref_base + SB_TILE_PAGES * (sy * sb_cols + sx) +
                                 (plane ? (3u + plane) : (in_y >> 4));
            unsigned src_off = plane ? ((in_y << 5) | in_x) : (((in_y & 15) << 6) | in_x);
            unsigned take = smaller(remain - dst_pos, smaller(pitch - col, side - in_x));
            const uint8_t* src_page = ref_get_page(w, dram_page);
            copy_span(w->out_stage + dst_pos, src_page + src_off, take);
            dst_pos += take;
        }
        for (unsigned i = remain; i < PAGE; ++i) w->out_stage[i] = 0;
        noc_async_write_page(out_page, out, addr(w->out_stage));
        sent(w->rt.waits);
    }
}
