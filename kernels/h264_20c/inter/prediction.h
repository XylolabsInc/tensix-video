#pragma once

struct Block {
    unsigned plane, x, y, size, scan, mode;
};

struct Edges {
    int top[16], left[16], corner;
    bool above, beside, diagonal;
};

enum : int { Unavailable = -2, PreviousMb = -1 };

static int owner(const Work& w, const Block& b, int x, int y) {
    int n = b.plane ? 8 : 16;
    int width = w.picture.width;
    x += int(w.address % width) * n;
    y += int(w.address / width) * n;
    if (x < 0 || y < 0 || x >= width * n || y >= w.picture.height * n) {
        return Unavailable;
    }
    unsigned addr = unsigned(y / n * width + x / n);
    if (addr < w.slice.first_mb || addr > w.address) return Unavailable;
    if (addr != w.address) {
        if (w.slice.constrained_intra && pic_mb(w, addr)->kind > H264_PCM) {
            return Unavailable;
        }
        return PreviousMb;
    }
    if (b.plane || b.size == 16) return Unavailable;
    unsigned bx = (x % n) / b.size, by = (y % n) / b.size;
    unsigned scan = b.size == 8 ? 2 * by + bx :
        8 * (by / 2) + 4 * (bx / 2) + 2 * (by % 2) + bx % 2;
    return scan < b.scan ? int(scan) : Unavailable;
}

struct PlaneView {
    uint8_t* mb;
    int32_t* residual;
    unsigned stride, row;

    PlaneView(Work& w, const Block& block) {
        row = block.plane ? 8 : 16;
        stride = w.picture.width * row;
        unsigned x = (w.address % w.picture.width) * row;
        mb = w.plane[block.plane] + 4 * stride + x;
        residual = w.residue + plane_offset(block.plane) + block.y * row + block.x;
    }
};

static Edges gather(const Work& w, const Block& b, const PlaneView& plane) {
    int x = int(b.x), y = int(b.y), n = int(b.size), stride = int(plane.stride);
    const auto* src = plane.mb + y * stride + x;
    Edges edge;
    edge.above = owner(w, b, x, y - 1) != Unavailable;
    edge.beside = owner(w, b, x - 1, y) != Unavailable;
    edge.diagonal = owner(w, b, x - 1, y - 1) != Unavailable;
    edge.corner = edge.diagonal ? src[-stride - 1] : 128;
    for (int k = 0; k < n; ++k) {
        edge.top[k] = edge.above ? src[k - stride] : 128;
        edge.left[k] = edge.beside ? src[k * stride - 1] : 128;
    }
    if (!b.plane && n < 16) {
        bool above_right = owner(w, b, x + n, y - 1) != Unavailable;
        for (int k = n; k < 2 * n; ++k) {
            edge.top[k] = above_right ? src[k - stride] : edge.top[n - 1];
        }
    }
    return edge;
}

struct Taps {
    int a, b, c;
};

static Taps same(int a) { return {a, a, a}; }
static Taps half(int a, int b) { return {a, b, a}; }

static void put_taps(Tiles& tiles, unsigned vector, unsigned lane, Taps taps) {
    tiles.at(0, vector, lane) = taps.a;
    tiles.at(1, vector, lane) = taps.b;
    tiles.at(2, vector, lane) = taps.c;
}

static unsigned edge_index(unsigned k, unsigned n) { return k < n ? k : n - 1; }

static void filter_edges(Work& w, Edges* edges, unsigned count) {
    Tiles tiles(7);
    for (unsigned b = 0; b < count; ++b) {
        const auto& e = edges[b];
        unsigned vector = b / 2, lane = (b % 2) * 16;
        // A block needs 25 filtered references. Use separate vector/lane
        // partitions for the 16 top and nine corner/left values.
        for (unsigned k = 0; k < 16; ++k) {
            put_taps(tiles, 2 * vector, lane + k,
                     {k ? e.top[k - 1] : e.diagonal ? e.corner : e.top[0],
                      e.top[k], e.top[edge_index(k + 1, 16)]});
        }
        put_taps(tiles, 2 * vector + 1, lane, {e.above ? e.top[0] : e.corner, e.corner,
                                              e.beside ? e.left[0] : e.corner});
        for (unsigned k = 0; k < 8; ++k) {
            put_taps(tiles, 2 * vector + 1, lane + k + 1,
                     {k ? e.left[k - 1] : e.diagonal ? e.corner : e.left[0],
                      e.left[k], e.left[edge_index(k + 1, 8)]});
        }
    }
    const auto* out = tiles.run(w, Filter8);
    for (unsigned b = 0; b < count; ++b) {
        auto& e = edges[b];
        unsigned vector = b / 2, lane = (b % 2) * 16;
        for (unsigned k = 0; k < 16; ++k) e.top[k] = out[tile_word(2 * vector, lane + k)];
        e.corner = out[tile_word(2 * vector + 1, lane)];
        for (unsigned k = 0; k < 8; ++k) e.left[k] = out[tile_word(2 * vector + 1, lane + k + 1)];
    }
    Tiles::release();
}

static int diagonal(const Edges& e, int k) {
    return k == 0 ? e.corner : k > 0 ? e.top[k - 1] : e.left[-k - 1];
}

static Taps angular_taps(const Edges& e, unsigned mode, int x, int y, unsigned n) {
    switch (mode) {
    case 0:
        return same(e.top[x]);
    case 1:
        return same(e.left[y]);
    case 3: {
        unsigned i = x + y;
        return {e.top[i], e.top[i + 1], e.top[edge_index(i + 2, 2 * n)]};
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
        if (z >= 0 && z % 2 == 0) return half(ref(z / 2), ref(z / 2 + 1));
        int center = z < 0 ? z + 1 : (z + 1) / 2;
        return {ref(center - 1), ref(center), ref(center + 1)};
    }
    default: {
        bool horizontal = mode == 8;
        unsigned step = horizontal ? x : y, i = (horizontal ? y : x) + step / 2;
        unsigned edge_len = horizontal ? n : 2 * n;
        const int* edge = horizontal ? e.left : e.top;
        int a = edge[edge_index(i, edge_len)], b = edge[edge_index(i + 1, edge_len)];
        return step & 1 ? Taps{a, b, edge[edge_index(i + 2, edge_len)]} : half(a, b);
    }
    }
}

static void inverse_dpcm(Work& w, const Block* blocks, unsigned count) {
    unsigned n = blocks[0].size;
    bool any = false;
    for (unsigned b = 0; b < count; ++b) any |= blocks[b].mode <= 1;
    if (!any) return;
    Tiles tiles(1);
    for (unsigned b = 0; b < count; ++b) {
        if (blocks[b].mode > 1) continue;
        PlaneView plane(w, blocks[b]);
        unsigned di = blocks[b].mode == 1 ? 1 : plane.row;
        unsigned dk = blocks[b].mode == 1 ? plane.row : 1;
        for (unsigned i = 0; i < n; ++i) {
            for (unsigned k = 0; k < n; ++k) {
                tiles.at(0, i, b * n + k) = plane.residual[i * di + k * dk];
            }
        }
    }
    const auto* out = tiles.run(w, Bypass4 + size_op(n));
    for (unsigned b = 0; b < count; ++b) {
        if (blocks[b].mode > 1) continue;
        PlaneView plane(w, blocks[b]);
        unsigned di = blocks[b].mode == 1 ? 1 : plane.row;
        unsigned dk = blocks[b].mode == 1 ? plane.row : 1;
        for (unsigned i = 1; i < n; ++i) {
            for (unsigned k = 0; k < n; ++k) {
                plane.residual[i * di + k * dk] = out[tile_word(i, b * n + k)];
            }
        }
    }
    Tiles::release();
}

static void load_dc_edges(Tiles& tiles, const Edges& edges, unsigned n, unsigned lane, bool chroma) {
    unsigned span = chroma ? 4 : n;
    for (unsigned y = 0; y < n; ++y) {
        for (unsigned x = 0; x < n; ++x) {
            bool above = edges.above, beside = edges.beside;
            if (chroma && above && beside) {
                above = x >= 4 || y < 4;
                beside = y >= 4 || x < 4;
            }
            int top = edges.top[(x / span) * span + y % span];
            int left = edges.left[y];
            tiles.at(0, y, lane + x) = above ? top : beside ? left : 128;
            tiles.at(1, y, lane + x) = beside ? left : above ? top : 128;
        }
    }
}

static void load_plane_edges(Tiles& tiles, const Edges& edges, unsigned n, unsigned lane) {
    unsigned half = n / 2;
    for (unsigned x = 0; x < n; ++x) {
        tiles.at(2, 0, lane + x) = x;
        for (unsigned k = 1; k <= half; ++k) {
            tiles.at(0, k - 1, lane + x) = edges.top[half + k - 1];
            tiles.at(0, 8 + k - 1, lane + x) = edges.left[half + k - 1];
            tiles.at(1, k - 1, lane + x) = k == half ? edges.corner : edges.top[half - 1 - k];
            tiles.at(1, 8 + k - 1, lane + x) = k == half ? edges.corner : edges.left[half - 1 - k];
        }
    }
}

static void predict(Work& w, const Block* blocks, unsigned count, bool bypass) {
    if (!count) return;
    unsigned n = blocks[0].size;
    if (bypass) inverse_dpcm(w, blocks, count);
    Edges edges[8];
    for (unsigned b = 0; b < count; ++b) {
        edges[b] = gather(w, blocks[b], PlaneView(w, blocks[b]));
    }
    bool chroma = blocks[0].plane != 0;
    if (n == 8 && !chroma) filter_edges(w, edges, count);
    bool dc = blocks[0].mode == 2, plane = blocks[0].mode == 3 && (chroma || n == 16);
    unsigned op = dc ? (chroma ? ChromaDc : PredictDc4 + size_op(n)) :
                  plane ? (n == 8 ? Plane8 : Plane16) : Angular4 + size_op(n);
    Tiles tiles(dc ? 11 : 15);
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        PlaneView picture(w, block);
        unsigned lane = n * b;
        if (dc) load_dc_edges(tiles, edges[b], n, lane, chroma);
        if (plane) load_plane_edges(tiles, edges[b], n, lane);
        for (unsigned y = 0; y < n; ++y) {
            for (unsigned x = 0; x < n; ++x) {
                tiles.at(3, y, lane + x) = picture.residual[y * picture.row + x];
                if (!dc && !plane) {
                    put_taps(tiles, y, lane + x, angular_taps(edges[b], block.mode, x, y, n));
                }
            }
        }
    }
    const auto* out = tiles.run(w, op);
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        PlaneView picture(w, block);
        auto* dst = picture.mb + block.y * picture.stride + block.x;
        for (unsigned y = 0; y < n; ++y) {
            for (unsigned x = 0; x < n; ++x) {
                dst[y * picture.stride + x] = uint8_t(out[tile_word(y, n * b + x)]);
            }
        }
    }
    Tiles::release();
}

static __attribute__((noinline)) void predict_luma(Work& w, const H264Mb& mb, bool bypass) {
    if (mb.kind == H264_I16) {
        const Block block{0, 0, 0, 16, 0, unsigned(mb.intra16)};
        w.result->modes16 |= 1u << block.mode;
        predict(w, &block, 1, bypass);
        return;
    }
    unsigned n = mb.transform8 ? 8 : 4, count = mb.transform8 ? 4 : 16;
    Block blocks[16];
    unsigned levels[16], total = 0;
    for (unsigned i = 0; i < count; ++i) {
        unsigned r = luma_raster(i * (mb.transform8 ? 4 : 1));
        auto& b = blocks[i];
        b = {0, (r % 4) * 4, (r / 4) * 4, n, i, unsigned(mb.intra_mode[r])};
        (mb.transform8 ? w.result->modes8 : w.result->modes4) |= 1u << b.mode;
        int x = int(b.x), y = int(b.y);
        int providers[] = {owner(w, b, x - 1, y), owner(w, b, x, y - 1),
                           owner(w, b, x - 1, y - 1), owner(w, b, x + int(n), y - 1)};
        levels[i] = 0;
        for (int p : providers) {
            if (p >= 0 && levels[i] <= levels[p]) levels[i] = levels[p] + 1;
        }
        if (total <= levels[i]) total = levels[i] + 1;
    }
    for (unsigned level = 0; level < total; ++level) {
        Block angular[8], dc[8];
        unsigned na = 0, nd = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (levels[i] != level) continue;
            if (blocks[i].mode == 2) dc[nd++] = blocks[i];
            else angular[na++] = blocks[i];
        }
        predict(w, angular, na, bypass);
        predict(w, dc, nd, bypass);
    }
}
