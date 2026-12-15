// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include <stdint.h>
#include <stddef.h>

namespace video {
#ifdef TENSIX_FIRMWARE
// L1 code and its tables move together. Keep each address as a PC-relative pair.
template<auto &Table>
__attribute__((always_inline)) inline auto &kernel_table() {
    decltype(&Table) address;
    asm("lla %0, %1" : "=r"(address) : "i"(&Table));
    return *address;
}
#define VIDEO_L1_TABLE(name) (::video::kernel_table<name>())
#else
#define VIDEO_L1_TABLE(name) (name)
#endif

constexpr unsigned page = 1024;
inline unsigned pages(unsigned n) { return (n + page - 1) / page; }
inline int smaller(int a, int b) { return a < b ? a : b; }
inline int larger(int a, int b) { return a > b ? a : b; }
inline int bound(int a, int lo, int hi) { return smaller(larger(lo, a), hi); }
inline int magnitude(int a) { return a < 0 ? -a : a; }
inline int round_shift(int a, int k) { return k ? (a + (1 << (k-1))) >> k : a; }
inline int avg(int a, int b) { return (a + b + 1) >> 1; }
inline unsigned lane_offset(int v, int j) { return 64*(v/2) + 2*j + (v&1); }
inline void fill_bytes(void *dst, unsigned n, uint8_t value = 0) {
    auto *out = static_cast<volatile uint8_t *>(dst);
    while (n--) *out++ = value;
}
inline void copy(void *dst, const void *src, unsigned n) {
    auto *out = static_cast<volatile uint8_t *>(dst);
    auto *in = static_cast<const uint8_t *>(src);
    while (n--) *out++ = *in++;
}

struct Plane {
    uint8_t *data;
    int pitch, w, h;
    uint8_t &at(int x, int y) const { return data[y*pitch+x]; }
    int sample(int x, int y) const { return at(bound(x,0,w-1),bound(y,0,h-1)); }
};
inline Plane plane(uint8_t *base, int p, int pitch, int rows, int w, int h) {
    if (!p) return {base,pitch,w,h};
    int ysize = pitch * rows;
    return {base + ysize + (p-1)*(ysize/4), pitch/2, (w+1)/2, (h+1)/2};
}

struct Output {
    int32_t identity, width, height, poc;
};
struct Completion {
    uint32_t status, count;
    Output display[17];
};
static_assert(sizeof(Completion) <= page);

struct Arena {
    uint8_t *next, *end;
    void *take(unsigned bytes) {
        bytes = pages(bytes)*page;
        if (bytes > unsigned(end-next)) { next=end; return nullptr; }
        auto *result = next;
        next += bytes;
        return result;
    }
};

struct Edges {
    int top[64], left[32], corner;
    bool has_top, has_left;
    int edge(int i, bool reverse) const {
        if (reverse) i = -i;
        return i == 0 ? corner : i > 0 ? top[i-1] : left[-i-1];
    }

};

template<class IO>
void compact(IO &io, uint8_t *pic, int pitch, int rows, int w, int h,
             int left, int top, uint8_t *scratch, unsigned output_page) {
    unsigned used = 0;
    for (int p=0; p<3; ++p) {
        Plane s = plane(pic,p,pitch,rows,w,h);
        int x0 = left >> (p != 0), y0 = top >> (p != 0);
        for (int y=0; y<s.h; ++y) {
            const uint8_t *in = &s.at(x0,y0+y);
            for (int x=0; x<s.w; ++x) {
                scratch[used++] = in[x];
                if (used == page) {
                    io.write_output(output_page++,scratch);
                    used = 0;
                }
            }
        }
    }
    if (used) {
        fill_bytes(scratch+used,page-used);
        io.write_output(output_page,scratch);
    }
}
}
