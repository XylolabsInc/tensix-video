// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Shared by the four independent NCRISC dispatches. All tensors have 4 KiB pages.
namespace store {
constexpr unsigned page = 4096, lines = 64, stack_bytes = 32768;
enum Arg {
    packet_addr, rom_addr, arena_addr, status_addr, output_addr, frame_index,
    packet_bytes, max_width, max_height, arena_pages, work_pages, rom_pages,
    wait_budget, slot_bytes, max_sbs, max_cells, event_bytes,
    context, entropy, grid, segments, motion, projected, filter_cells,
    filter_blocks, restoration_units, recon_modes, sb_directory, tile_directory,
    references, current, directional, restored, events
};
inline unsigned arg(Arg a) { return get_arg_val<uint32_t>(a); }
inline unsigned addr(const void *p) { return reinterpret_cast<uint32_t>(p); }
inline unsigned align_page(unsigned n) { return (n + page - 1) & ~(page - 1); }
inline auto packet() { return TensorAccessor(TensorAccessorArgs<4>(), arg(packet_addr), page); }
inline auto rom() { return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(0)>(), arg(rom_addr), page); }
inline auto arena() { return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), arg(arena_addr), page); }
inline auto status() { return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(), arg(status_addr), page); }
inline auto output() { return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(3)>(), arg(output_addr), page); }

inline void stage_page(uint8_t *source) {
    // Pages contain arbitrary bytes. Preserve the first word and make it the last store.
    auto& word = *reinterpret_cast<volatile uint32_t*>(source);
    av1_wait::fence();
    uint32_t v = word;
    av1_wait::stage_for_noc(word, v);
}

struct Cache {
    uint32_t tag[lines], hand, input_tag, error, budget, pages;
    uint8_t dirty[lines];
    // One byte per allocated DRAM page follows this header. Zero means absent.
    uint8_t *map() { return reinterpret_cast<uint8_t*>(this + 1); }
    uint8_t *data(unsigned s) { return reinterpret_cast<uint8_t*>(get_write_ptr(3) + s * page); }
    void writeback(unsigned s) {
        if (!dirty[s] || error) return;
        stage_page(data(s));
        noc_async_write_page(tag[s], arena(), addr(data(s)));
        if (av1_wait::writes_done(budget)) dirty[s] = 0;
        else error = 5;
    }
    __attribute__((noinline)) unsigned miss(unsigned p, unsigned pin) {
        unsigned s = hand;
        if (s == pin) s = (s + 1) % lines;
        hand = (s + 1) % lines;
        if (tag[s] != UINT32_MAX) {
            writeback(s);
            if (error) return s;
            map()[tag[s]] = 0;
        }
        if (error) return s;
        noc_async_read_page(p, arena(), addr(data(s)));
        if (!av1_wait::reads_done(budget)) {
            error = 5;
            return s;
        }
        tag[s] = p;
        map()[p] = s + 1;
        return s;
    }
    inline uint8_t *at(unsigned offset, bool writing, unsigned pin = lines) {
        unsigned p = offset / page;
        if (p >= pages) { error = 4; return data(0) + (offset % page); }
        unsigned s = map()[p];
        s = s ? s - 1 : miss(p, pin);
        if (writing) dirty[s] = 1;
        return data(s) + offset % page;
    }
    void flush() {
        for (unsigned s = 0; s < lines; ++s) writeback(s);
    }
    void init() {
        hand = error = 0;
        budget = arg(wait_budget);
        pages = arg(arena_pages);
        input_tag = UINT32_MAX;
        for (unsigned i = 0; i < lines; ++i) { tag[i] = UINT32_MAX; dirty[i] = 0; }
        __builtin_memset(map(), 0, pages);
    }
};
static_assert(sizeof(Cache) == 4 * (lines + 5) + lines);
inline Cache& cache() { return *reinterpret_cast<Cache*>(get_write_ptr(4)); }

struct Input {
    unsigned offset;
    Input operator+(unsigned n) const { return {offset + n}; }
    uint8_t operator[](unsigned n) const {
        unsigned pos = offset + n, p = pos / page;
        Cache& c = cache();
        if (p != c.input_tag) {
            if (pos >= arg(packet_bytes) + 4) { c.error = 1; return 0; }
            noc_async_read_page(p, packet(), get_write_ptr(5));
            if (!av1_wait::reads_done(c.budget)) c.error = 5;
            c.input_tag = p;
        }
        return reinterpret_cast<const uint8_t*>(get_write_ptr(5))[pos % page];
    }
};

struct Samples {
    unsigned offset;
    Samples operator+(unsigned n) const { return {offset + n}; }
    void operator+=(unsigned n) { offset += n; }
    uint8_t operator[](unsigned n) const { return *cache().at(offset + n, false); }
};
struct Pixels {
    unsigned offset;
    operator Samples() const { return {offset}; }
    Pixels operator+(unsigned n) const { return {offset + n}; }
    void operator+=(unsigned n) { offset += n; }
    uint8_t& operator[](unsigned n) const { return *cache().at(offset + n, true); }
};

inline unsigned chunk(unsigned pos, unsigned n) {
    unsigned remaining = page - pos % page;
    return n < remaining ? n : remaining;
}
inline void load(void *dst, Samples src, unsigned n) {
    auto *out = static_cast<uint8_t*>(dst);
    while (n) {
        unsigned k = chunk(src.offset, n);
        __builtin_memcpy(out, cache().at(src.offset, false), k);
        out += k; src += k; n -= k;
    }
}
inline void save(Pixels dst, const void *src, unsigned n) {
    auto *in = static_cast<const uint8_t*>(src);
    while (n) {
        unsigned k = chunk(dst.offset, n);
        __builtin_memcpy(cache().at(dst.offset, true), in, k);
        in += k; dst += k; n -= k;
    }
}
inline void copy(Pixels dst, Samples src, unsigned n) {
    while (n) {
        unsigned k = chunk(src.offset, chunk(dst.offset, n));
        auto& c = cache();
        auto *in = c.at(src.offset, false);
        unsigned pin = (addr(in) - get_write_ptr(3)) / page;
        auto *out = c.at(dst.offset, true, pin);
        __builtin_memmove(out, in, k);
        src += k; dst += k; n -= k;
    }
}
inline void zero(Pixels dst, unsigned n) {
    while (n) {
        unsigned k = chunk(dst.offset, n);
        __builtin_memset(cache().at(dst.offset, true), 0, k);
        dst += k; n -= k;
    }
}
template<typename T, unsigned stride>
inline T& item(Arg base, unsigned i, bool writing) {
    static_assert(sizeof(T) <= stride && (stride & (stride - 1)) == 0 && stride <= page);
    return *reinterpret_cast<T*>(cache().at(arg(base) + i * stride, writing));
}
}
// Each stage calls its codec on a dedicated L1 stack. Collect a high-water mark.
extern "C" __attribute__((noinline,used)) unsigned av1_stage();
extern "C" __attribute__((naked,noinline)) unsigned av1_on_stack(unsigned) {
    asm volatile("mv t0, sp\n mv sp, a0\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "call av1_stage\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret");
}
using store::Samples;
using store::Pixels;
using store::Input;

