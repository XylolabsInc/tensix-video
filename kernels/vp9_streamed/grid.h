// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Compiled into both upstream data-movement kernels. */
static inline uint32_t tick() {
    asm volatile("" ::: "memory");
    return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
static inline uint32_t addr(const volatile void* p) { return reinterpret_cast<uint32_t>(p); }

static uint64_t peer_noc_xy[MAX_GRID_CORES];
static __attribute__((noinline)) void init_peer_noc(unsigned workers, unsigned nx) {
    for (unsigned r = 0; r < workers && r < MAX_GRID_CORES; ++r) {
        auto c = get_virtual_coord_from_worker_logical_coord(r % nx, r / nx);
        peer_noc_xy[r] = get_noc_addr(c.x, c.y, 0);
    }
}
static inline uint64_t remote(unsigned rank, const volatile void* p) {
    return peer_noc_xy[rank] | addr(p);
}
static inline void put(unsigned peer, const void* src, const void* dst, unsigned n) {
    if (n) {
        asm volatile("fence" ::: "memory");
        noc_async_write(addr(src), remote(peer, dst), n);
    }
}
#define VP9_CONTROL __attribute__((noinline))
static VP9_CONTROL void notify_word(unsigned peer, uint32_t* flag, uint32_t value) {
    asm volatile("fence" ::: "memory");
    noc_inline_dw_write(remote(peer, flag), value);
}
enum GridSite {
    TILE_LAUNCH=1, TILE_COLUMN, REC_CREDIT, REC_READY,
    FENCE_REACHED, FENCE_RELEASE, WAVE_LEFT, WAVE_ABOVE, ABOVE_FLUSH, PICTURE_READY,
    INPUT_HEADER, INPUT_TILE, INPUT_DRAIN, MOTION_READ,
    NOC_READ_DRAIN, NOC_WRITE_DRAIN, MOTION_FIR
};
enum : uint32_t { GRID_TIMEOUT_STATUS=0x47544f55u };
static uint32_t picture_start, picture_wait_unit, timeout_site;

static inline uint32_t wall_units() {
    const auto* high = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    uint32_t hi, lo;
    do { hi = *high; lo = tick(); } while (*high != hi);
    return (hi << 24) | (lo >> 8);
}
static inline void start_deadline() {
    picture_start = wall_units();
    picture_wait_unit = get_arg_val<uint32_t>(19);
    timeout_site = 0;
}
static __attribute__((noinline)) bool wait_word(uint32_t* flag, uint32_t expected,
                                                 uint32_t& waits, GridSite site) {
    if (timeout_site) return false;
    const auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag);
    invalidate_l1_cache();
    if (*word == expected) return true;
    const uint32_t unit = picture_wait_unit;
    const uint32_t budget = (site == FENCE_REACHED || site == FENCE_RELEASE) ? 4 * unit : (site >= REC_READY && site <= PICTURE_READY) ? 2 * unit : unit;
    const uint32_t begin = tick(), start = wall_units();
    uint32_t spin = 0;
    for (;;) {
        invalidate_l1_cache();
        if (*word == expected) {
            waits += tick() - begin;
            return true;
        }
        if ((++spin & 15u) == 0) {
            uint32_t now = wall_units();
            if (now - start >= budget || now - picture_start >= 4 * unit) {
                timeout_site = site;
                waits += tick() - begin;
                return false;
            }
        }
    }
}
static __attribute__((noinline)) bool wait_reads(uint32_t& waits, GridSite site) {
    if (timeout_site) return false;
    if (ncrisc_noc_reads_flushed(noc_index)) {
        asm volatile("" ::: "memory");
        invalidate_l1_cache();
        return true;
    }
    const uint32_t unit = picture_wait_unit;
    const uint32_t begin = tick(), start = wall_units();
    uint32_t spin = 0;
    for (;;) {
        if (ncrisc_noc_reads_flushed(noc_index)) {
            asm volatile("" ::: "memory");
            invalidate_l1_cache();
            waits += tick() - begin;
            return true;
        }
        if ((++spin & 15u) == 0) {
            uint32_t now = wall_units();
            if (now - start >= unit || now - picture_start >= 4 * unit) {
                timeout_site = site;
                waits += tick() - begin;
                return false;
            }
        }
    }
}
static __attribute__((noinline)) bool wait_writes(uint32_t& waits, GridSite site) {
    if (timeout_site) return false;
    if (ncrisc_noc_nonposted_writes_flushed(noc_index)) {
        asm volatile("" ::: "memory");
        return true;
    }
    const uint32_t unit = picture_wait_unit;
    const uint32_t begin = tick(), start = wall_units();
    uint32_t spin = 0;
    for (;;) {
        if (ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            asm volatile("" ::: "memory");
            waits += tick() - begin;
            return true;
        }
        if ((++spin & 15u) == 0) {
            uint32_t now = wall_units();
            if (now - start >= unit || now - picture_start >= 4 * unit) {
                timeout_site = site;
                waits += tick() - begin;
                return false;
            }
        }
    }
}
static __attribute__((noinline)) void drain_reads_preserving_timeout() {
    const uint32_t unit = picture_wait_unit;
    const uint32_t start = wall_units();
    for (;;) {
        if (ncrisc_noc_reads_flushed(noc_index)) {
            asm volatile("" ::: "memory");
            invalidate_l1_cache();
            return;
        }
        if (wall_units() - start >= unit) return;
    }
}
static VP9_CONTROL void sent(uint32_t& waits) {
    wait_writes(waits, NOC_WRITE_DRAIN);
}
static VP9_CONTROL void received(uint32_t& waits) {
    wait_reads(waits, NOC_READ_DRAIN);
}
#ifdef VP9_RECONSTRUCTION
static __attribute__((noinline)) void read_span(FrameWork* w, uint64_t src, uint8_t* dst, unsigned bytes) {
    constexpr unsigned line = sizeof(w->read_line);
    while (bytes) {
        unsigned skip = uint32_t(src) & (line - 1);
        if (!skip && !(addr(dst) & (line - 1)) && bytes >= line) {
            unsigned whole = bytes & ~(line - 1);
            noc_async_read(src, addr(dst), whole);
            src += whole;
            dst += whole;
            bytes -= whole;
            continue;
        }
        unsigned n = bytes < line - skip ? bytes : line - skip;
        noc_async_read(src - skip, addr(w->read_line), line);
        received(w->rt.waits);
        for (unsigned i = 0; i < n; ++i) dst[i] = w->read_line[skip + i];
        src += n;
        dst += n;
        bytes -= n;
    }
}
#endif
#undef VP9_CONTROL

static inline void col_group(unsigned col, unsigned tile_cols, unsigned workers,
                             unsigned& base, unsigned& count) {
    unsigned q = workers / tile_cols, rem = workers % tile_cols;
    count = q + (col < rem ? 1u : 0u);
    base = col * q + (col < rem ? col : rem);
}
static __attribute__((noinline)) unsigned sb_owner(unsigned y, unsigned col, unsigned tile_cols, unsigned workers) {
    unsigned base, count;
    col_group(col, tile_cols, workers, base, count);
    return base + (y % count);
}
static inline Record* ring_slot(FrameWork* w, unsigned idx) {
    return reinterpret_cast<Record*>(w + 1) + (idx & (REC_RING_SLOTS - 1));
}
