// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#pragma once

enum Buffer { Input, Program, Scratch, Header, Slot, Motion };
constexpr unsigned WORKERS = get_compile_time_arg_val(7);

template <Buffer buf>
static auto accessor(uint32_t address) {
    return TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1 + buf)>(),
                          address, buf == Program ? TILE_BYTES : PAGE);
}

template <Buffer buf>
static void read_pages(uint32_t address, unsigned first, unsigned count, void* data) {
    auto source = accessor<buf>(address);
    uint32_t dst = reinterpret_cast<uint32_t>(data);
    for (unsigned i = 0; i < count; ++i)
        noc_async_read_page(first + i, source, dst + i * PAGE);
}

template <Buffer buf>
static void write_pages(uint32_t address, unsigned first, unsigned count, const void* data) {
    asm volatile("fence" ::: "memory");
    auto target = accessor<buf>(address);
    uint32_t src = reinterpret_cast<uint32_t>(data);
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(first + i, target, src + i * PAGE);
}

static constexpr uint64_t NOC_WAIT_TICKS = 1ULL << 32;

static bool drain_reads(Result* r = nullptr) {
    const uint64_t start = get_timestamp();
    while (!ncrisc_noc_reads_flushed(noc_index)) {
        if (get_timestamp() - start >= NOC_WAIT_TICKS) {
            if (r && !r->status) r->status = HEVC_TIMEOUT;
            return false;
        }
    }
    invalidate_l1_cache();
    return true;
}

static bool drain_writes(Result* r = nullptr) {
    const uint64_t start = get_timestamp();
    while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
        if (get_timestamp() - start >= NOC_WAIT_TICKS) {
            if (r && !r->status) r->status = HEVC_TIMEOUT;
            return false;
        }
    }
    invalidate_l1_cache();
    return true;
}

static bool drain_atomics(Result* r = nullptr) {
    const uint64_t start = get_timestamp();
    while (!ncrisc_noc_nonposted_atomics_flushed(noc_index)) {
        if (get_timestamp() - start >= NOC_WAIT_TICKS) {
            if (r && !r->status) r->status = HEVC_TIMEOUT;
            return false;
        }
    }
    invalidate_l1_cache();
    return true;
}

static void finish_reads(Common& w) { drain_reads(w.result); }
static void finish_writes(Common& w) { drain_writes(w.result); }
static void finish_atomics(Common& w) { drain_atomics(w.result); }

static constexpr unsigned RAW = sizeof(StreamState) / PAGE;

static unsigned vertical_base(const Common& w) { return RAW + w.pixel_pages; }
static unsigned meta_base(const Common& w) { return RAW + 2 * w.pixel_pages; }
static unsigned grid_base(const Common& w) {
    return meta_base(w) + w.max_ctus * pages(sizeof(FilterMeta));
}
static unsigned final_result_page(const Common& w) {
    return grid_base(w) + 1 + pages(sizeof(ReconConfig)) + WORKERS;
}
static unsigned record_base(const Common& w) { return final_result_page(w) + 1; }
static unsigned rbsp_base(const Common& w) {
    return record_base(w) + w.max_ctus * pages(sizeof(CtuRecord));
}

static unsigned ctu_page(const Common& w, unsigned rs) {
    return rs * (w.ctu_bytes / PAGE);
}

static unsigned plane_offset(unsigned side, unsigned p) {
    return p ? side * side + (p - 1) * (side * side / 4) : 0;
}

static uint8_t* plane_sample(uint8_t* ctu, unsigned side, unsigned p, unsigned x, unsigned y) {
    const unsigned n = side >> (p != 0);
    return ctu + plane_offset(side, p) + (y & (n - 1)) * n + (x & (n - 1));
}

static unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }

static int clip3(int x, int low, int high) { return x < low ? low : x > high ? high : x; }

static void copy_pixels(uint8_t* dst, const uint8_t* src, unsigned bytes) {
    for (unsigned i = 0; i < bytes / 4; ++i)
        reinterpret_cast<uint32_t*>(dst)[i] = reinterpret_cast<const uint32_t*>(src)[i];
}

static void configure_storage(Common& w) {
    w.pixel_pages = get_arg_val<uint32_t>(11);
    w.max_ctus = get_arg_val<uint32_t>(12);
    w.scratch_address = get_arg_val<uint32_t>(2);
    w.motion_address = get_arg_val<uint32_t>(5);
    for (unsigned i = 0; i < DPB_SLOTS; ++i) w.slots[i] = get_arg_val<uint32_t>(14 + i);
}
