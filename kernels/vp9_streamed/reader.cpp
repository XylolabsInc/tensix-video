// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")
// VP9_FRAME_SOURCE
#define VP9_RECONSTRUCTION 1
// VP9_GRID_SOURCE

static inline unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned larger(unsigned a, unsigned b) { return a > b ? a : b; }
static inline unsigned pages(unsigned n) { return (n + PAGE - 1) / PAGE; }
static inline uint8_t clip_u8(int v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }

// The SFPU vectors span four 16x16 faces.
static inline unsigned word(unsigned v, unsigned lane) {
    return 64 * (v >> 1) + (v & 1) + 2 * lane;
}
static inline int32_t* produce(unsigned cb) {
    cb_reserve_back(cb, 1);
    return reinterpret_cast<int32_t*>(get_write_ptr(cb));
}
static inline void commit_cb(unsigned cb) {
    asm volatile("fence" ::: "memory");
    cb_push_back(cb, 1);
}
static inline const int32_t* consume(unsigned cb) {
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    return reinterpret_cast<const int32_t*>(get_read_ptr(cb));
}
static inline void command(unsigned value) {
    *reinterpret_cast<volatile int32_t*>(produce(4)) = value;
    commit_cb(4);
}

static inline void fill_u8(uint8_t* dst, uint8_t val, unsigned n) {
    if (!(addr(dst) & 3u)) {
        uint32_t w = uint32_t(val) * 0x01010101u;
        using AliasWord = uint32_t __attribute__((may_alias));
        auto* d = reinterpret_cast<AliasWord*>(dst);
        unsigned words = n >> 2;
        for (unsigned i = 0; i < words; ++i) d[i] = w;
        return;
    }
    for (unsigned i = 0; i < n; ++i) dst[i] = val;
}

static inline void copy_u8(uint8_t* dst, const uint8_t* src, unsigned n) {
    if (!((addr(dst) | addr(src)) & 3u)) {
        using AliasWord = uint32_t __attribute__((may_alias));
        auto* d = reinterpret_cast<AliasWord*>(dst);
        const auto* s = reinterpret_cast<const AliasWord*>(src);
        unsigned words = n >> 2;
        for (unsigned i = 0; i < words; ++i) d[i] = s[i];
        return;
    }
    for (unsigned i = 0; i < n; ++i) dst[i] = src[i];
}

// Active 8-px-halo SB tile in CB 5: Y 72x128, U/V 40x64.
// Pixel (0,0) of the current SB sits at (HALO_Y=8, HALO_X=16).
struct Planes {
    uint8_t *recon;
    unsigned stride, x0, y0, max_x, max_y;
    Planes(FrameWork* w, unsigned plane) {
        unsigned sub = plane != 0;
        unsigned offset = plane ? ACTIVE_Y_BYTES + (plane - 1) * ACTIVE_UV_BYTES : 0;
        stride = sub ? ACTIVE_UV_STRIDE : ACTIVE_Y_STRIDE;
        recon = w->active_tile + offset + HALO_Y * stride + HALO_X;
        x0 = w->sb_x << (6 - sub);
        y0 = w->sb_y << (6 - sub);
        max_x = (w->active->frame.mi_cols * (8 >> sub)) - 1;
        max_y = (w->active->frame.mi_rows * (8 >> sub)) - 1;
    }
    inline uint8_t* at(int x, int y) const {
        return recon + (y - int(y0)) * int(stride) + (x - int(x0));
    }
};

static __attribute__((noinline)) void get_edges(const Transform& t, const Planes& p, uint8_t* a) {
    unsigned n = 4u << t.tx;
    // a[0..2n-1] is the top, a[-1] the corner, a[-2-i] the left.
    const uint8_t* top_row = p.at(t.x, int(t.y) - 1);
    const uint8_t* left_col = p.at(int(t.x) - 1, t.y);
    if (t.edges & ABOVE) {
        if (t.x + n - 1 <= p.max_x) copy_u8(a, top_row, n);
        else for (unsigned k = 0; k < n; ++k) a[k] = *p.at(smaller(t.x + k, p.max_x), int(t.y) - 1);
    } else {
        fill_u8(a, 127, n);
    }
    if (t.edges & LEFT) {
        if (t.y + n - 1 <= p.max_y) {
            for (unsigned k = 0; k < n; ++k) a[-2 - int(k)] = left_col[k * p.stride];
        } else {
            for (unsigned k = 0; k < n; ++k) a[-2 - int(k)] = *p.at(int(t.x) - 1, smaller(t.y + k, p.max_y));
        }
    } else {
        for (unsigned k = 0; k < n; ++k) a[-2 - int(k)] = 129;
    }
    if (t.edges & ABOVE_RIGHT) {
        if (t.x + 2 * n - 1 <= p.max_x) copy_u8(a + n, top_row + n, n);
        else for (unsigned k = n; k < 2 * n; ++k) a[k] = *p.at(smaller(t.x + k, p.max_x), int(t.y) - 1);
    } else {
        fill_u8(a + n, a[n - 1], n);
    }
    a[-1] = !(t.edges & ABOVE) ? 127 : !(t.edges & LEFT) ? 129 : top_row[-1];
}

static inline unsigned transform_key(const Transform& t) {
    return (t.tx == 0 ? 0 : 1 + 4 * t.tx) + t.kind;
}

// Exact on-device (Tensix NCRISC) prediction for all 10 VP9 Intra modes (0..9).
static __attribute__((noinline)) void intra_pred(FrameWork* w, const Transform& t) {
    unsigned start = tick();
    Planes p(w, t.plane);
    unsigned n = 4u << t.tx;
    uint8_t refs[100] __attribute__((aligned(4)));
    auto* a = refs + 36;
    get_edges(t, p, a);
    uint8_t* dst = p.at(t.x, t.y);
    unsigned stride = p.stride;
    unsigned mode = t.mode;

    if (mode == 0) {
        uint8_t dc;
        unsigned sh = t.tx + 2;
        if ((t.edges & (ABOVE | LEFT)) == (ABOVE | LEFT)) {
            unsigned sum = n;
            for (unsigned k = 0; k < n; ++k) sum += a[k] + a[-2 - int(k)];
            dc = uint8_t(sum >> (sh + 1));
        } else if (t.edges & ABOVE) {
            unsigned sum = n >> 1;
            for (unsigned k = 0; k < n; ++k) sum += a[k];
            dc = uint8_t(sum >> sh);
        } else if (t.edges & LEFT) {
            unsigned sum = n >> 1;
            for (unsigned k = 0; k < n; ++k) sum += a[-2 - int(k)];
            dc = uint8_t(sum >> sh);
        } else {
            dc = 128;
        }
        for (unsigned y = 0; y < n; ++y) fill_u8(dst + y * stride, dc, n);
    } else if (mode == 1) {
        for (unsigned y = 0; y < n; ++y) copy_u8(dst + y * stride, a, n);
    } else if (mode == 2) {
        for (unsigned y = 0; y < n; ++y) fill_u8(dst + y * stride, a[-2 - int(y)], n);
    } else if (mode == 9) {
        int corner = a[-1];
        for (unsigned y = 0; y < n; ++y) {
            int base = int(a[-2 - int(y)]) - corner;
            uint8_t* row = dst + y * stride;
            for (unsigned x = 0; x < n; x += 4) {
                row[x]     = clip_u8(int(a[x])     + base);
                row[x + 1] = clip_u8(int(a[x + 1]) + base);
                row[x + 2] = clip_u8(int(a[x + 2]) + base);
                row[x + 3] = clip_u8(int(a[x + 3]) + base);
            }
        }
    } else if (mode == 3) {
        uint8_t d[64];
        unsigned lim = 2 * n - 2;
        for (unsigned k = 0; k < lim; ++k)
            d[k] = uint8_t((unsigned(a[k]) + 2u * a[k + 1] + a[k + 2] + 2u) >> 2);
        d[lim] = a[2 * n - 1];
        d[lim + 1] = a[2 * n - 1];
        for (unsigned y = 0; y < n; ++y) copy_u8(dst + y * stride, d + y, n);
    } else if (mode == 4) {
        uint8_t d[64];
        unsigned cnt = 2 * n - 1;
        for (unsigned j = 0; j < cnt; ++j) {
            int k = int(j) - int(n);
            d[j] = uint8_t((unsigned(a[k - 1]) + 2u * a[k] + a[k + 1] + 2u) >> 2);
        }
        for (unsigned y = 0; y < n; ++y) copy_u8(dst + y * stride, d + (n - 1 - y), n);
    } else if (mode == 8) {
        uint8_t e2[48], e3[48];
        unsigned cnt = n + (n >> 1);
        for (unsigned k = 0; k < cnt; ++k) {
            e2[k] = uint8_t((unsigned(a[k]) + a[k + 1] + 1u) >> 1);
            e3[k] = uint8_t((unsigned(a[k]) + 2u * a[k + 1] + a[k + 2] + 2u) >> 2);
        }
        for (unsigned y = 0; y < n; y += 2) {
            unsigned r = y >> 1;
            copy_u8(dst + y * stride, e2 + r, n);
            copy_u8(dst + (y + 1) * stride, e3 + r, n);
        }
    } else if (mode == 7) {
        uint8_t L[64], e2[48], e3[48];
        for (unsigned i = 0; i < n; ++i) L[i] = a[-2 - int(i)];
        uint8_t last = L[n - 1];
        for (unsigned i = n; i < n + (n >> 1) + 2; ++i) L[i] = last;
        unsigned cnt = n + (n >> 1);
        for (unsigned i = 0; i < cnt; ++i) {
            e2[i] = uint8_t((unsigned(L[i]) + L[i + 1] + 1u) >> 1);
            e3[i] = uint8_t((unsigned(L[i]) + 2u * L[i + 1] + L[i + 2] + 2u) >> 2);
        }
        for (unsigned y = 0; y < n; ++y) {
            uint8_t* row = dst + y * stride;
            for (unsigned j = 0; j < (n >> 1); ++j) {
                row[2 * j]     = e2[y + j];
                row[2 * j + 1] = e3[y + j];
            }
        }
    } else {
        // Modes 5 (D117) and 6 (D153)
        bool transpose = (mode == 6);
        auto ref = [&](int k) -> unsigned { return transpose ? a[-2 - k] : a[k]; };
        for (unsigned y0 = 0; y0 < n; ++y0) {
            uint8_t* row = dst + y0 * stride;
            for (unsigned x0 = 0; x0 < n; ++x0) {
                int x = int(transpose ? y0 : x0);
                int y = int(transpose ? x0 : y0);
                int steps = smaller(unsigned(x), unsigned(y >> 1));
                x -= steps;
                y -= 2 * steps;
                unsigned val;
                if (y == 0) val = (ref(x - 1) + ref(x) + 1u) >> 1;
                else if (y == 1) val = (ref(x - 2) + 2u * ref(x - 1) + ref(x) + 2u) >> 2;
                else val = (ref(1 - y) + 2u * ref(-y) + ref(-1 - y) + 2u) >> 2;
                row[x0] = uint8_t(val);
            }
        }
    }
    w->rt.intra += tick() - start;
}

static __attribute__((noinline)) void store_reconstruction(FrameWork* w, Transform* const* group, unsigned count, unsigned n) {
    const auto* pixels = consume(16);
    for (unsigned b = 0; b < count; ++b) {
        const auto& t = *group[b];
        Planes p(w, t.plane);
        uint8_t* dst = p.at(t.x, t.y);
        unsigned stride = p.stride;
        unsigned base_lane = b * n;
        for (unsigned y = 0; y < n; ++y) {
            const auto* row = pixels + word(y, base_lane);
            for (unsigned x = 0; x < n; x += 4) {
                dst[x] = uint8_t(row[2 * x]);
                dst[x + 1] = uint8_t(row[2 * x + 2]);
                dst[x + 2] = uint8_t(row[2 * x + 4]);
                dst[x + 3] = uint8_t(row[2 * x + 6]);
            }
            dst += stride;
        }
    }
    cb_pop_front(16, 1);
}

#pragma GCC push_options
#pragma GCC optimize("O2")
// Residual-only SFPU ITX batch (prediction is already in active_tile for both inter & intra).
static __attribute__((noinline)) void batch(FrameWork* w, Transform* const* group, unsigned count) {
    const Transform& first = *group[0];
    unsigned n = 4u << first.tx;
    bool nz = false, dc_only = first.kind == 0;
    for (unsigned b = 0; b < count; ++b) {
        nz |= group[b]->nonzero != 0;
        dc_only &= group[b]->nonzero <= 1;
    }
    if (!nz) return;
    unsigned stage_start = tick();
    command(transform_key(first) | (first.tx << 4) | (3u << 6) | (1u << 8) | (unsigned(dc_only) << 9));
    if (dc_only) {
        auto* dc = produce(0);
        auto* pred = produce(1);
        for (unsigned b = 0; b < count; ++b) {
            const auto& t = *group[b];
            Planes p(w, t.plane);
            int token = t.nonzero ? w->job->tokens[t.offset] : 0;
            unsigned base_lane = b * n;
            auto* d0 = dc + word(0, base_lane);
            auto* d1 = dc + word(1, base_lane);
            int32_t dcs = t.dc;
            for (unsigned x = 0; x < n; ++x) {
                d0[2 * x] = token;
                d1[2 * x] = dcs;
            }
            const uint8_t* src = p.at(t.x, t.y);
            unsigned stride = p.stride;
            for (unsigned y = 0; y < n; ++y) {
                auto* row = pred + word(y, base_lane);
                for (unsigned x = 0; x < n; x += 4) {
                    row[2 * x] = src[x];
                    row[2 * x + 2] = src[x + 1];
                    row[2 * x + 4] = src[x + 2];
                    row[2 * x + 6] = src[x + 3];
                }
                src += stride;
            }
        }
        commit_cb(0);
        commit_cb(1);
        store_reconstruction(w, group, count, n);
        w->rt.transform += tick() - stage_start;
        return;
    }

    auto* q = produce(0);
    auto* multipliers = produce(1);
    for (unsigned b = 0; b < count; ++b) {
        const auto& t = *group[b];
        const int16_t* raw = w->job->tokens + t.offset;
        unsigned base_lane = b * n;
        int32_t ac = t.ac;
        if (t.nonzero > 1) {
            for (unsigned y = 0; y < n; ++y) {
                const int16_t* rrow = raw + y * n;
                unsigned lane_off = 2 * (base_lane + y);
                auto* qp = q + lane_off;
                auto* mp = multipliers + lane_off;
                for (unsigned x = 0; x < n; x += 2) {
                    qp[0] = rrow[x];
                    qp[1] = rrow[x + 1];
                    mp[0] = ac;
                    mp[1] = ac;
                    qp += 64;
                    mp += 64;
                }
            }
        } else {
            for (unsigned y = 0; y < n; ++y) {
                unsigned lane_off = 2 * (base_lane + y);
                auto* qp = q + lane_off;
                auto* mp = multipliers + lane_off;
                for (unsigned x = 0; x < n; x += 2) {
                    qp[0] = 0;
                    qp[1] = 0;
                    mp[0] = ac;
                    mp[1] = ac;
                    qp += 64;
                    mp += 64;
                }
            }
            if (t.nonzero) q[2 * base_lane] = raw[0];
        }
        multipliers[2 * base_lane] = t.dc;
    }
    commit_cb(0);
    commit_cb(1);
    const auto* rows = consume(24);
    auto* columns = produce(0);
    auto* pred = produce(1);
    for (unsigned b = 0; b < count; ++b) {
        const auto& t = *group[b];
        Planes p(w, t.plane);
        const uint8_t* src = p.at(t.x, t.y);
        unsigned stride = p.stride;
        unsigned base_lane = b * n;
        for (unsigned y = 0; y < n; ++y) {
            unsigned base = word(y, base_lane);
            auto* col_row = columns + base;
            auto* pred_row = pred + base;
            const auto* rcol = rows + 2 * (base_lane + y);
            for (unsigned x = 0; x < n; x += 2) {
                col_row[2 * x] = rcol[0];
                col_row[2 * x + 2] = rcol[1];
                pred_row[2 * x] = src[x];
                pred_row[2 * x + 2] = src[x + 1];
                rcol += 64;
            }
            src += stride;
        }
    }
    cb_pop_front(24, 1);
    commit_cb(0);
    commit_cb(1);
    store_reconstruction(w, group, count, n);
    w->rt.transform += tick() - stage_start;
}
#pragma GCC pop_options

static __attribute__((noinline)) void dispatch_groups(FrameWork* w, uint16_t* groups) {
    constexpr uint16_t end = 0xffff;
    for (unsigned g = 0; g < 14; ++g) {
        uint16_t i = groups[g];
        while (i != end) {
            Transform* bundle[8];
            unsigned n = 0, capacity = 8u >> w->job->blocks[i].tx;
            do {
                bundle[n++] = &w->job->blocks[i];
                i = w->job->blocks[i].next;
            } while (n != capacity && i != end);
            batch(w, bundle, n);
        }
    }
}

static __attribute__((noinline)) void reconstruct_sb(FrameWork* w, bool inter) {
    unsigned used = w->job->used;
    if (!used) return;
    constexpr uint16_t end = 0xffff;
    unsigned pl = w->plane;
    if (inter) {
        uint16_t groups[14];
        bool any = false;
        for (auto& head : groups) head = end;
        for (unsigned i = 0; i < used; ++i) {
            auto& t = w->job->blocks[i];
            if (t.plane != pl || t.mode != INTER_PRED) continue;
            unsigned key = transform_key(t);
            t.next = groups[key];
            groups[key] = uint16_t(i);
            any = true;
        }
        if (any) dispatch_groups(w, groups);
        return;
    }

    unsigned side = pl ? 8u : 16u;
    auto& grid = w->level[pl];
    for (unsigned r = 0; r < side; ++r)
        for (unsigned c = 0; c < side; ++c)
            grid[r][c] = 0;
    unsigned max_level = 0;
    for (unsigned i = 0; i < used; ++i) {
        auto& t = w->job->blocks[i];
        if (t.plane != pl || t.mode == INTER_PRED) continue;
        unsigned x = (t.x >> 2) & (side - 1), y = (t.y >> 2) & (side - 1);
        unsigned width = 1u << t.tx, dep = 0;
        if (y && (t.edges & ABOVE)) {
            unsigned stop = smaller(side, x + width + ((t.edges & ABOVE_RIGHT) ? width : 0));
            for (unsigned k = x; k < stop; ++k) dep = larger(dep, grid[y - 1][k]);
            if (x && (t.edges & LEFT)) dep = larger(dep, grid[y - 1][x - 1]);
        }
        if (x && (t.edges & LEFT))
            for (unsigned k = y; k < y + width; ++k) dep = larger(dep, grid[k][x - 1]);
        unsigned level = dep + 1;
        for (unsigned r = y; r < y + width; ++r)
            for (unsigned c = x; c < x + width; ++c) grid[r][c] = uint16_t(level);
        while (max_level < level) w->heads[++max_level] = end;
        t.next = w->heads[level];
        w->heads[level] = uint16_t(i);
    }
    if (!max_level) return;
    for (unsigned level = 1; level <= max_level; ++level) {
        uint16_t groups[14];
        bool any = false;
        for (auto& head : groups) head = end;
        for (uint16_t i = w->heads[level]; i != end; ) {
            auto& t = w->job->blocks[i];
            uint16_t next = t.next;
            intra_pred(w, t);
            if (t.nonzero) {
                unsigned key = transform_key(t);
                t.next = groups[key];
                groups[key] = i;
                any = true;
            }
            i = next;
        }
        if (any) dispatch_groups(w, groups);
    }
}

// VP9_MOTION_SOURCE
// VP9_LOOP_SOURCE
// VP9_STORAGE_SOURCE
