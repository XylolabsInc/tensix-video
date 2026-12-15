// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

struct Block {
    unsigned plane, x, y, size, scan, mode;
};

struct Edges {
    int top[16], left[16], corner;
    bool above, beside, diagonal;
};

struct MbAvail {
    bool left, top, tl, tr;
};

static inline MbAvail compute_mb_avail(const Work& w) {
    unsigned width = w.picture.width, mx = w.mx, my = w.my;
    unsigned addr = w.address, first = w.slice.first_mb;
    bool ci = w.slice.constrained_intra != 0;
    bool left = (mx > 0 && addr > first) &&
                (!ci || w.mb_rows[my & 1u][mx - 1u].kind <= H264_PCM);
    bool top = (my > 0 && addr >= first + width) &&
               (!ci || w.mb_rows[(my - 1u) & 1u][mx].kind <= H264_PCM);
    bool tl = (mx > 0 && my > 0 && addr > first + width) &&
              (!ci || w.mb_rows[(my - 1u) & 1u][mx - 1u].kind <= H264_PCM);
    bool tr = (mx + 1u < width && my > 0 && addr + 1u >= first + width) &&
              (!ci || w.mb_rows[(my - 1u) & 1u][mx + 1u].kind <= H264_PCM);
    return {left, top, tl, tr};
}

struct PlaneView {
    uint8_t* mb;
    int32_t* residual;
    unsigned stride, row;

    PlaneView(Work& w, const Block& block) {
        row = block.plane ? 8u : 16u;
        stride = w.picture.width * row;
        unsigned x = w.mx * row;
        mb = w.plane[block.plane] + 4u * stride + x;
        residual = w.residue + plane_offset(block.plane) + block.y * row + block.x;
    }
};

static Edges gather(const MbAvail& av, const Block& b, const PlaneView& plane) {
    int x = int(b.x), y = int(b.y), n = int(b.size), stride = int(plane.stride);
    const auto* src = plane.mb + y * stride + x;
    Edges edge;
    edge.above = y > 0 ? true : av.top;
    edge.beside = x > 0 ? true : av.left;
    edge.diagonal = (x > 0 && y > 0) ? true :
                    (x == 0 && y == 0) ? av.tl :
                    (y == 0) ? av.top : av.left;
    edge.corner = edge.diagonal ? src[-stride - 1] : 128;
    if (edge.above) {
        const uint8_t* tr = src - stride;
        for (int k = 0; k < n; ++k) edge.top[k] = tr[k];
    } else {
        for (int k = 0; k < n; ++k) edge.top[k] = 128;
    }
    if (edge.beside) {
        const uint8_t* lc = src - 1;
        for (int k = 0; k < n; ++k) edge.left[k] = lc[k * stride];
    } else {
        for (int k = 0; k < n; ++k) edge.left[k] = 128;
    }
    if (!b.plane && n < 16) {
        bool above_right;
        if (y == 0) {
            above_right = (x + n < 16) ? av.top : av.tr;
        } else if (x + n >= 16) {
            above_right = false;
        } else {
            above_right = (n == 8) || (x != 4 || (y & 4) == 0);
        }
        if (above_right) {
            const uint8_t* tr = src - stride;
            for (int k = n; k < 2 * n; ++k) edge.top[k] = tr[k];
        } else {
            int last = edge.top[n - 1];
            for (int k = n; k < 2 * n; ++k) edge.top[k] = last;
        }
    }
    return edge;
}

struct Taps {
    int a, b, c;
};

static inline Taps same(int a) { return {a, a, a}; }
static inline Taps half(int a, int b) { return {a, b, a}; }
static inline unsigned edge_index(unsigned k, unsigned n) { return k < n ? k : n - 1u; }

static void filter_edges(Work& w, Edges* edges, unsigned count) {
    Tiles tiles(7u);
    int32_t* in0 = tiles.input[0];
    int32_t* in1 = tiles.input[1];
    int32_t* in2 = tiles.input[2];
    for (unsigned b = 0; b < count; ++b) {
        const auto& e = edges[b];
        unsigned vector = b >> 1, lane = (b & 1u) << 4;
        unsigned v0 = tile_vec_off(vector << 1);
        unsigned v1 = tile_vec_off((vector << 1) + 1u);
        for (unsigned k = 0; k < 16u; ++k) {
            unsigned off = v0 + ((lane + k) << 1);
            in0[off] = k ? e.top[k - 1u] : (e.diagonal ? e.corner : e.top[0]);
            in1[off] = e.top[k];
            in2[off] = e.top[edge_index(k + 1u, 16u)];
        }
        unsigned off_c = v1 + (lane << 1);
        in0[off_c] = e.above ? e.top[0] : e.corner;
        in1[off_c] = e.corner;
        in2[off_c] = e.beside ? e.left[0] : e.corner;
        for (unsigned k = 0; k < 8u; ++k) {
            unsigned off = v1 + ((lane + k + 1u) << 1);
            in0[off] = k ? e.left[k - 1u] : (e.diagonal ? e.corner : e.left[0]);
            in1[off] = e.left[k];
            in2[off] = e.left[edge_index(k + 1u, 8u)];
        }
    }
    const int32_t* out = tiles.run(w, Filter8);
    for (unsigned b = 0; b < count; ++b) {
        auto& e = edges[b];
        unsigned vector = b >> 1, lane = (b & 1u) << 4;
        const int32_t* p0 = out + tile_vec_off(vector << 1) + (lane << 1);
        const int32_t* p1 = out + tile_vec_off((vector << 1) + 1u) + (lane << 1);
        for (unsigned k = 0; k < 16u; ++k) e.top[k] = p0[k << 1];
        e.corner = p1[0];
        for (unsigned k = 0; k < 8u; ++k) e.left[k] = p1[(k + 1u) << 1];
    }
    Tiles::release();
}

static inline int diagonal(const Edges& e, int k) {
    return k == 0 ? e.corner : k > 0 ? e.top[k - 1] : e.left[-k - 1];
}

static inline Taps angular_taps(const Edges& e, unsigned mode, int x, int y, unsigned n) {
    switch (mode) {
    case 0:
        return same(e.top[x]);
    case 1:
        return same(e.left[y]);
    case 3: {
        unsigned i = unsigned(x + y);
        return {e.top[i], e.top[i + 1u], e.top[edge_index(i + 2u, 2u * n)]};
    }
    case 4: {
        int i = x - y;
        return {diagonal(e, i - 1), diagonal(e, i), diagonal(e, i + 1)};
    }
    case 5:
    case 6: {
        bool transpose = mode == 6;
        int z = transpose ? 2 * y - x : 2 * x - y;
        auto ref = [&](int i) { return diagonal(e, transpose ? -i : i); };
        if (z >= 0 && (z & 1) == 0) return half(ref(z >> 1), ref((z >> 1) + 1));
        int center = z < 0 ? z + 1 : ((z + 1) >> 1);
        return {ref(center - 1), ref(center), ref(center + 1)};
    }
    default: {
        bool horizontal = mode == 8;
        unsigned step = unsigned(horizontal ? x : y);
        unsigned i = unsigned(horizontal ? y : x) + (step >> 1);
        unsigned edge_len = horizontal ? n : 2u * n;
        const int* edge = horizontal ? e.left : e.top;
        int a = edge[edge_index(i, edge_len)], b = edge[edge_index(i + 1u, edge_len)];
        return (step & 1u) ? Taps{a, b, edge[edge_index(i + 2u, edge_len)]} : half(a, b);
    }
    }
}

static void inverse_dpcm(Work& w, const Block* blocks, unsigned count) {
    unsigned n = blocks[0].size;
    bool any = false;
    for (unsigned b = 0; b < count; ++b) any |= blocks[b].mode <= 1u;
    if (!any) return;
    Tiles tiles(1u);
    int32_t* in0 = tiles.input[0];
    for (unsigned b = 0; b < count; ++b) {
        if (blocks[b].mode > 1u) continue;
        PlaneView plane(w, blocks[b]);
        unsigned di = blocks[b].mode == 1u ? 1u : plane.row;
        unsigned dk = blocks[b].mode == 1u ? plane.row : 1u;
        unsigned bn = b * n;
        for (unsigned i = 0; i < n; ++i) {
            int32_t* d = in0 + tile_vec_off(i) + (bn << 1);
            const int32_t* sr = plane.residual + i * di;
            for (unsigned k = 0; k < n; ++k) d[k << 1] = sr[k * dk];
        }
    }
    const int32_t* out = tiles.run(w, Bypass4 + size_op(n));
    for (unsigned b = 0; b < count; ++b) {
        if (blocks[b].mode > 1u) continue;
        PlaneView plane(w, blocks[b]);
        unsigned di = blocks[b].mode == 1u ? 1u : plane.row;
        unsigned dk = blocks[b].mode == 1u ? plane.row : 1u;
        unsigned bn = b * n;
        for (unsigned i = 1u; i < n; ++i) {
            const int32_t* s = out + tile_vec_off(i) + (bn << 1);
            int32_t* dr = plane.residual + i * di;
            for (unsigned k = 0; k < n; ++k) dr[k * dk] = s[k << 1];
        }
    }
    Tiles::release();
}

static void load_dc_edges(int32_t* in0, int32_t* in1, const Edges& edges, unsigned n, unsigned lane, bool chroma) {
    unsigned span = chroma ? 4u : n;
    for (unsigned y = 0; y < n; ++y) {
        unsigned vo = tile_vec_off(y) + (lane << 1);
        int32_t *d0 = in0 + vo, *d1 = in1 + vo;
        int left = edges.left[y];
        unsigned y_mod = y & (span - 1u);
        for (unsigned x = 0; x < n; ++x) {
            bool above = edges.above, beside = edges.beside;
            if (chroma && above && beside) {
                above = x >= 4u || y < 4u;
                beside = y >= 4u || x < 4u;
            }
            int top = edges.top[(x & ~(span - 1u)) + y_mod];
            d0[x << 1] = above ? top : beside ? left : 128;
            d1[x << 1] = beside ? left : above ? top : 128;
        }
    }
}

static void load_plane_edges(int32_t* in0, int32_t* in1, int32_t* in2, const Edges& edges, unsigned n, unsigned lane) {
    unsigned half = n >> 1;
    int32_t* d2 = in2 + tile_vec_off(0u) + (lane << 1);
    for (unsigned x = 0; x < n; ++x) d2[x << 1] = int32_t(x);
    for (unsigned k = 1u; k <= half; ++k) {
        int32_t t0 = edges.top[half + k - 1u];
        int32_t l0 = edges.left[half + k - 1u];
        int32_t t1 = k == half ? edges.corner : edges.top[half - 1u - k];
        int32_t l1 = k == half ? edges.corner : edges.left[half - 1u - k];
        int32_t* p0 = in0 + tile_vec_off(k - 1u) + (lane << 1);
        int32_t* p8 = in0 + tile_vec_off(8u + k - 1u) + (lane << 1);
        int32_t* q0 = in1 + tile_vec_off(k - 1u) + (lane << 1);
        int32_t* q8 = in1 + tile_vec_off(8u + k - 1u) + (lane << 1);
        for (unsigned x = 0; x < n; ++x) {
            unsigned x2 = x << 1;
            p0[x2] = t0; p8[x2] = l0;
            q0[x2] = t1; q8[x2] = l1;
        }
    }
}

static void predict(Work& w, const MbAvail& av, const Block* blocks, unsigned count, bool bypass, bool has_res) {
    if (!count) return;
    unsigned n = blocks[0].size;
    if (bypass && has_res) inverse_dpcm(w, blocks, count);
    Edges edges[8];
    for (unsigned b = 0; b < count; ++b)
        edges[b] = gather(av, blocks[b], PlaneView(w, blocks[b]));
    bool chroma = blocks[0].plane != 0;
    if (n == 8u && !chroma) filter_edges(w, edges, count);
    bool dc = blocks[0].mode == 2u;
    bool plane = blocks[0].mode == 3u && (chroma || n == 16u);
    unsigned op = dc ? (chroma ? ChromaDc : PredictDc4 + size_op(n)) :
                  plane ? (n == 8u ? Plane8 : Plane16) : Angular4 + size_op(n);
    Tiles tiles(dc ? 11u : 15u);
    int32_t* in0 = tiles.input[0];
    int32_t* in1 = tiles.input[1];
    int32_t* in2 = dc ? nullptr : tiles.input[2];
    int32_t* in3 = tiles.input[3];
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        PlaneView picture(w, block);
        unsigned lane = n * b;
        if (dc) load_dc_edges(in0, in1, edges[b], n, lane, chroma);
        if (plane) load_plane_edges(in0, in1, in2, edges[b], n, lane);
        for (unsigned y = 0; y < n; ++y) {
            unsigned vo = tile_vec_off(y) + (lane << 1);
            int32_t* d3 = in3 + vo;
            const int32_t* res_r = picture.residual + y * picture.row;
            if (dc || plane) {
                if (has_res) {
                    for (unsigned x = 0; x < n; ++x) d3[x << 1] = res_r[x];
                } else {
                    for (unsigned x = 0; x < n; ++x) d3[x << 1] = 0;
                }
            } else {
                int32_t *d0 = in0 + vo, *d1 = in1 + vo, *d2 = in2 + vo;
                const auto& eb = edges[b];
                unsigned mode = block.mode;
                for (unsigned x = 0; x < n; ++x) {
                    unsigned x2 = x << 1;
                    d3[x2] = has_res ? res_r[x] : 0;
                    Taps t = angular_taps(eb, mode, int(x), int(y), n);
                    d0[x2] = t.a; d1[x2] = t.b; d2[x2] = t.c;
                }
            }
        }
    }
    const int32_t* out = tiles.run(w, op);
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        PlaneView picture(w, block);
        uint8_t* dst = picture.mb + block.y * picture.stride + block.x;
        unsigned lane2 = (n * b) << 1;
        for (unsigned y = 0; y < n; ++y) {
            const int32_t* sr = out + tile_vec_off(y) + lane2;
            uint8_t* dr = dst + y * picture.stride;
            for (unsigned x = 0; x < n; ++x) dr[x] = uint8_t(sr[x << 1]);
        }
    }
    Tiles::release();
}

static __attribute__((noinline)) void predict_luma(Work& w, const MbAvail& av, const H264Mb& mb,
                                                   bool bypass, bool has_res) {
    if (mb.kind == H264_I16) {
        const Block block{0, 0, 0, 16, 0, unsigned(mb.intra16)};
        w.result->modes16 |= 1u << block.mode;
        predict(w, av, &block, 1u, bypass, has_res);
        return;
    }
    constexpr uint8_t LEVELS4[16] = {0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9};
    constexpr uint8_t LEVELS8[4] = {0, 1, 2, 3};
    unsigned n = mb.transform8 ? 8u : 4u;
    unsigned count = mb.transform8 ? 4u : 16u;
    unsigned total = mb.transform8 ? 4u : 10u;
    const uint8_t* levels = mb.transform8 ? LEVELS8 : LEVELS4;
    Block blocks[16];
    for (unsigned i = 0; i < count; ++i) {
        unsigned r = luma_raster(mb.transform8 ? (i << 2) : i);
        unsigned mode = unsigned(mb.intra_mode[r]);
        blocks[i] = {0, (r & 3u) << 2, r & ~3u, n, i, mode};
        (mb.transform8 ? w.result->modes8 : w.result->modes4) |= 1u << mode;
    }
    for (unsigned level = 0; level < total; ++level) {
        Block angular[8], dc[8];
        unsigned na = 0, nd = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (levels[i] != level) continue;
            if (blocks[i].mode == 2u) dc[nd++] = blocks[i];
            else angular[na++] = blocks[i];
        }
        if (na) predict(w, av, angular, na, bypass, has_res);
        if (nd) predict(w, av, dc, nd, bypass, has_res);
    }
}
