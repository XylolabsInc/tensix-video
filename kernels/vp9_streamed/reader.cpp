#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")
// VP9_FRAME_SOURCE
#define VP9_RECONSTRUCTION 1
// VP9_GRID_SOURCE

static inline unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned larger(unsigned a, unsigned b) { return a > b ? a : b; }
static inline unsigned pages(unsigned n) { return (n + PAGE - 1) / PAGE; }

// The SFPU vectors span four 16x16 faces, in the same order as M1.
static inline unsigned word(unsigned v, unsigned lane) {
    return 64 * (v >> 1) + (v & 1) + 2 * lane;
}
static inline volatile int32_t* produce(unsigned cb) {
    cb_reserve_back(cb, 1);
    return reinterpret_cast<volatile int32_t*>(get_write_ptr(cb));
}
static inline const volatile int32_t* consume(unsigned cb) {
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    return reinterpret_cast<const volatile int32_t*>(get_read_ptr(cb));
}
static inline void command(unsigned value) {
    *produce(4) = value;
    cb_push_back(4, 1);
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
    for (unsigned k = 0; k < n; ++k) {
        a[k] = t.edges & ABOVE ? *p.at(smaller(t.x + k, p.max_x), int(t.y) - 1) : 127;
        a[-2 - int(k)] = t.edges & LEFT ? *p.at(int(t.x) - 1, smaller(t.y + k, p.max_y)) : 129;
    }
    for (unsigned k = n; k < 2*n; ++k)
        a[k] = t.edges & ABOVE_RIGHT ? *p.at(smaller(t.x + k, p.max_x), int(t.y) - 1) : a[n - 1];
    a[-1] = !(t.edges & ABOVE) ? 127 : !(t.edges & LEFT) ? 129 : *p.at(int(t.x) - 1, int(t.y) - 1);
}

struct Taps { uint8_t a, b, c; };
static inline Taps pair(uint8_t a, uint8_t b) { return {a, b, a}; }
static inline Taps flat(uint8_t a) { return {a, a, a}; }

static inline Taps angular(unsigned mode, const uint8_t* a, unsigned n, int x, int y) {
    if (mode == 1) return flat(a[x]);
    if (mode == 2) return flat(a[-2-y]);
    if (mode == 3) {
        unsigned k = x + y;
        return k + 2 < 2*n ? Taps{a[k], a[k+1], a[k+2]} : flat(a[2*n-1]);
    }
    if (mode == 4) {
        int k = x - y - 1;
        return {a[k-1], a[k], a[k+1]};
    }
    if (mode == 7) {
        unsigned k = y + x / 2;
        auto left = [&](unsigned i) { return a[-2 - int(smaller(i, n-1))]; };
        return x & 1 ? Taps{left(k), left(k+1), left(k+2)} : pair(left(k), left(k+1));
    }
    if (mode == 8) {
        unsigned k = x + y / 2;
        return y & 1 ? Taps{a[k], a[k+1], a[k+2]} : pair(a[k], a[k+1]);
    }
    bool transpose = mode == 6;
    if (transpose) { int tmp = x; x = y; y = tmp; }
    auto ref = [&](int k) { return transpose ? a[-2-k] : a[k]; };
    int steps = smaller(x, y / 2);
    x -= steps;
    y -= 2 * steps;
    if (y == 0) return pair(ref(x-1), ref(x));
    if (y == 1) return {ref(x-2), ref(x-1), ref(x)};
    return {ref(1-y), ref(-y), ref(-1-y)};
}

static unsigned family(unsigned mode) { return mode == INTER_PRED ? 3 : !mode ? 0 : mode == 9 ? 2 : 1; }
static unsigned transform_key(const Transform& t) {
    return (t.tx == 0 ? 0 : 1 + 4 * t.tx) + t.kind;
}

static void store_reconstruction(FrameWork* w, Transform* const* group, unsigned count, unsigned n) {
    const auto* pixels = consume(16);
    for (unsigned b = 0; b < count; ++b) {
        const auto& t = *group[b];
        Planes p(w, t.plane);
        for (unsigned y = 0; y < n; ++y) {
            auto* dst = p.at(t.x, t.y + y);
            const auto* row = pixels + word(y,b*n);
            for (unsigned x = 0; x < n; ++x) dst[x] = row[2*x];
        }
    }
    cb_pop_front(16, 1);
}

static __attribute__((noinline)) void batch(FrameWork* w, Transform* const* group, unsigned count) {
    const Transform& first = *group[0];
    unsigned n = 4u << first.tx, f = family(first.mode);
    bool nz = false, dc_only = first.kind == 0;
    for (unsigned b = 0; b < count; ++b) {
        nz |= group[b]->nonzero != 0;
        dc_only &= group[b]->nonzero <= 1;
    }
    dc_only &= nz;
    if (f == 3 && !nz) return;
    unsigned stage_start = tick();
    command(transform_key(first) | (first.tx << 4) | (f << 6) | (unsigned(nz) << 8) | (unsigned(dc_only) << 9));
    if (f != 3) {
        auto* a_tile = produce(0);
        auto* b_tile = produce(1);
        auto* c_tile = f ? produce(7) : nullptr;
        for (unsigned b = 0; b < count; ++b) {
            const auto& t = *group[b];
            Planes p(w, t.plane);
            uint8_t refs[97];
            auto* a = refs + 33;
            get_edges(t, p, a);
            for (unsigned y = 0; y < n; ++y) {
                for (unsigned x = 0; x < n; ++x) {
                    unsigned i = word(y, b*n+x);
                    if (!f) {
                        uint8_t top = a[y], left = a[-2-int(y)];
                        a_tile[i] = t.edges & ABOVE ? top : t.edges & LEFT ? left : 128;
                        b_tile[i] = t.edges & LEFT ? left : t.edges & ABOVE ? top : 128;
                    } else if (f == 2) {
                        a_tile[i] = a[x];
                        b_tile[i] = a[-2-int(y)];
                        c_tile[i] = a[-1];
                    } else {
                        Taps taps = angular(t.mode, a, n, x, y);
                        a_tile[i] = taps.a;
                        b_tile[i] = taps.b;
                        c_tile[i] = taps.c;
                    }
                }
            }
        }
        cb_push_back(0, 1);
        cb_push_back(1, 1);
        if (f) cb_push_back(7, 1);
        const auto* predicted = consume(25);
        for (unsigned b = 0; b < count; ++b) {
            const auto& t = *group[b];
            Planes p(w, t.plane);
            for (unsigned y = 0; y < n; ++y) {
                auto* dst = p.at(t.x, t.y + y);
                for (unsigned x = 0; x < n; ++x)
                    dst[x] = predicted[word(y, b*n+x)];
            }
        }
        cb_pop_front(25, 1);
        w->rt.intra += tick()-stage_start;
        stage_start=tick();
    }
    if (!nz) return;
    if (dc_only) {
        auto* dc = produce(0);
        auto* pred = produce(1);
        for (unsigned b = 0; b < count; ++b) {
            const auto& t = *group[b];
            Planes p(w, t.plane);
            int token = t.nonzero ? w->job->tokens[t.offset] : 0;
            for (unsigned x = 0; x < n; ++x) {
                dc[word(0,b*n+x)] = token;
                dc[word(1,b*n+x)] = t.dc;
            }
            for (unsigned y = 0; y < n; ++y) {
                const auto* src = p.at(t.x, t.y + y);
                auto* row = pred + word(y,b*n);
                for (unsigned x = 0; x < n; ++x) row[2*x] = src[x];
            }
        }
        cb_push_back(0, 1);
        cb_push_back(1, 1);
        store_reconstruction(w, group, count, n);
        w->rt.transform += tick()-stage_start;
        return;
    }

    auto* q = produce(0);
    auto* multipliers = produce(1);
    for (unsigned b = 0; b < count; ++b) {
        const auto& t = *group[b];
        const int16_t* raw = w->job->tokens + t.offset;
        for (unsigned y = 0; y < n; ++y)
            for (unsigned x = 0; x < n; ++x) {
                unsigned i = word(x, b*n+y);
                q[i] = t.nonzero > 1 || (t.nonzero && !x && !y) ? raw[y*n+x] : 0;
                multipliers[i] = (x || y) ? t.ac : t.dc;
            }
    }
    cb_push_back(0, 1);
    cb_push_back(1, 1);
    const auto* rows = consume(24);
    auto* columns = produce(0);
    auto* pred = produce(1);
    for (unsigned b = 0; b < count; ++b) {
        const auto& t = *group[b];
        Planes p(w, t.plane);
        for (unsigned y = 0; y < n; ++y)
            for (unsigned x = 0; x < n; ++x) {
                unsigned i = word(y, b*n+x);
                columns[i] = rows[word(x, b*n+y)];
                pred[i] = *p.at(t.x + x, t.y + y);
            }
    }
    cb_pop_front(24, 1);
    cb_push_back(0, 1);
    cb_push_back(1, 1);
    store_reconstruction(w, group, count, n);
    w->rt.transform += tick()-stage_start;
}

static void reconstruct_sb(FrameWork* w, bool inter) {
    constexpr uint16_t end = 0xffff;
    unsigned max_level = 0;
    for (auto& plane : w->level)
        for (auto& row : plane)
            for (auto& v : row) v = 0;
    for (unsigned i = 0; i <= w->job->used; ++i) w->heads[i] = end;
    for (unsigned i = 0; i < w->job->used; ++i) {
        auto& t = w->job->blocks[i];
        if (t.plane != w->plane || (t.mode == INTER_PRED) != inter) continue;
        unsigned side = t.plane ? 8 : 16, x = (t.x/4) % side, y = (t.y/4) % side;
        unsigned width = 1u << t.tx, dep = 0;
        auto& grid = w->level[t.plane];
        if (y && (t.edges & ABOVE)) {
            unsigned stop = smaller(side, x + width + ((t.edges & ABOVE_RIGHT) ? width : 0));
            for (unsigned k = x; k < stop; ++k) dep = larger(dep, grid[y-1][k]);
            if (x && (t.edges & LEFT)) dep = larger(dep, grid[y-1][x-1]);
        }
        if (x && (t.edges & LEFT))
            for (unsigned k = y; k < y+width; ++k) dep = larger(dep, grid[k][x-1]);
        unsigned level = dep + 1;
        for (unsigned r = y; r < y+width; ++r)
            for (unsigned c = x; c < x+width; ++c) grid[r][c] = level;
        t.next = w->heads[level];
        w->heads[level] = i;
        max_level = larger(max_level, level);
    }
    for (unsigned level = 1; level <= max_level; ++level) {
        uint16_t groups[14*4];
        for (auto& head : groups) head = end;
        for (uint16_t i = w->heads[level]; i != end; ) {
            auto& t = w->job->blocks[i];
            unsigned key = 4 * transform_key(t) + family(t.mode);
            uint16_t next = t.next;
            t.next = groups[key];
            groups[key] = i;
            i = next;
        }
        for (auto i : groups) {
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
}

// VP9_MOTION_SOURCE
// VP9_LOOP_SOURCE
// VP9_STORAGE_SOURCE
