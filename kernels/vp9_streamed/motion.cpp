// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

static int reference_physical(FrameWork* w, unsigned selector);
static void fetch_ref_pages(FrameWork* w, const uint32_t* need, unsigned count, const uint8_t** ptrs);
static inline int bounded(int n, int lo, int hi) { return n < lo ? lo : n > hi ? hi : n; }

static int split_mean(int sum) {
    return sum < 0 ? -((-sum + 2) >> 2) : (sum + 2) >> 2;
}

static int motion_q4(int mv, unsigned pos, unsigned width, unsigned limit, unsigned sub) {
    const int mi = 8 >> sub;
    const int origin = int(pos) & -mi;
    const int end = (int(limit) + mi - 1) & -mi;
    return bounded(mv * (2 >> sub), -16 * (origin + int(larger(width, mi)) + 4),
                   16 * (end - origin + 3));
}

static unsigned fir_command(unsigned n, unsigned phase, unsigned filter, bool average) {
    return 0x2000 | (unsigned(average) << 11) | ((16*filter + phase) << 5) | n;
}

static void copy_span(uint8_t* dest, const uint8_t* source, unsigned count) {
    typedef uint32_t AliasWord __attribute__((may_alias));
    if (!((reinterpret_cast<uint32_t>(dest) | reinterpret_cast<uint32_t>(source)) & 3)) {
        while (count >= 4) {
            *reinterpret_cast<AliasWord*>(dest) = *reinterpret_cast<const AliasWord*>(source);
            dest += 4;
            source += 4;
            count -= 4;
        }
    }
    while (count--) *dest++ = *source++;
}

// SB-tiled DRAM reference window backed by the 16-page L1 ref_win cache.
// One predict_chunk (<=31x31 pixels) spans at most 2 SBs x 3 page-rows = 6 pages.
struct Window {
    const uint8_t* tile_ptrs[6];
    unsigned plane, side, row_shift, cols, lo, hi;
    unsigned sx0, sx_cnt, py0, x_in0;
    int x, y, width, height;
    bool fast;

    __attribute__((noinline)) void init(FrameWork* w, unsigned phys, unsigned pl, unsigned n,
                                        unsigned nrows, int left, int top, int pw, int ph) {
        plane = pl; side = pl ? 32u : 64u; row_shift = pl ? 5u : 4u;
        cols = n; lo = bounded(-left, 0, int(n)); hi = bounded(pw - left, 0, int(n));
        x = left; y = top; width = pw; height = ph;
        unsigned shift_s = pl ? 5u : 6u;
        int x_lo = bounded(left, 0, pw - 1);
        int x_hi = bounded(left + int(n) - 1, 0, pw - 1);
        int y_lo = bounded(top, 0, ph - 1);
        int y_hi = bounded(top + int(nrows) - 1, 0, ph - 1);
        sx0 = unsigned(x_lo) >> shift_s;
        unsigned sx1 = unsigned(x_hi) >> shift_s;
        sx_cnt = sx1 - sx0 + 1;
        py0 = unsigned(y_lo) >> row_shift;
        unsigned py1 = unsigned(y_hi) >> row_shift;
        unsigned sb_cols = w->active->columns;
        uint32_t base = phys * w->frame_pages;
        uint32_t need[6];
        unsigned cnt = 0;
        for (unsigned py = py0; py <= py1; ++py) {
            unsigned sy = pl ? py : (py >> 2);
            unsigned sub_p = pl ? (3u + pl) : (py & 3u);
            for (unsigned sx = sx0; sx <= sx1; ++sx)
                need[cnt++] = base + SB_TILE_PAGES * (sy * sb_cols + sx) + sub_p;
        }
        fetch_ref_pages(w, need, cnt, tile_ptrs);
        x_in0 = unsigned(bounded(left + int(lo), 0, pw - 1)) & (side - 1u);
        fast = (!lo && hi == cols && sx_cnt == 1 && top >= 0 && top + int(nrows) <= ph);
    }

    inline const uint8_t* fast_line(unsigned row) const {
        unsigned cy = unsigned(y) + row;
        unsigned py = cy >> row_shift;
        unsigned in_y = cy & ((1u << row_shift) - 1u);
        return tile_ptrs[py - py0] + in_y * side + x_in0;
    }

    __attribute__((noinline)) const uint8_t* line(unsigned row, uint8_t* border) const {
        unsigned cy = unsigned(bounded(y + int(row), 0, height - 1));
        unsigned py = cy >> row_shift;
        unsigned in_y = cy & ((1u << row_shift) - 1u);
        unsigned row_off = in_y * side;
        unsigned base_idx = (py - py0) * sx_cnt;
        const uint8_t* p0 = tile_ptrs[base_idx] + row_off;
        unsigned x_in0 = unsigned(bounded(x + int(lo), 0, width - 1)) & (side - 1u);
        if (!lo && hi == cols && sx_cnt == 1)
            return p0 + x_in0;
        if (lo) {
            uint8_t left_val = p0[0];
            for (unsigned i = 0; i < lo; ++i) border[i] = left_val;
        }
        if (hi > lo) {
            unsigned span = hi - lo;
            unsigned first = smaller(span, side - x_in0);
            copy_span(border + lo, p0 + x_in0, first);
            if (first < span) {
                const uint8_t* p1 = tile_ptrs[base_idx + 1] + row_off;
                copy_span(border + lo + first, p1, span - first);
            }
        }
        if (hi < cols) {
            const uint8_t* pr = tile_ptrs[base_idx + sx_cnt - 1] + row_off;
            uint8_t right_val = pr[(width - 1) & (side - 1u)];
            for (unsigned i = hi; i < cols; ++i) border[i] = right_val;
        }
        return border;
    }
};

#pragma GCC push_options
#pragma GCC optimize("O2")
static void input_row(int32_t* tile, unsigned y, const uint8_t* src,
                      unsigned cols, bool vertical) {
    if (vertical) {
        auto* out = tile + word(y, 0);
        unsigned x = 0;
        for (; x + 4 <= cols; x += 4) {
            out[2 * x] = src[x];
            out[2 * x + 2] = src[x + 1];
            out[2 * x + 4] = src[x + 2];
            out[2 * x + 6] = src[x + 3];
        }
        for (; x < cols; ++x) out[2 * x] = src[x];
    } else {
        auto* out = tile + word(0, y);
        unsigned pairs = cols >> 1;
        for (unsigned i = 0; i < pairs; ++i) {
            out[0] = src[0];
            out[1] = src[1];
            src += 2;
            out += 64;
        }
        if (cols & 1) *out = *src;
    }
}

static void output_row(uint8_t* dst, unsigned y, const int32_t* tile,
                       unsigned cols, bool vertical) {
    if (vertical) {
        const auto* in = tile + word(y, 0);
        unsigned x = 0;
        for (; x + 4 <= cols; x += 4) {
            dst[x] = uint8_t(in[2 * x]);
            dst[x + 1] = uint8_t(in[2 * x + 2]);
            dst[x + 2] = uint8_t(in[2 * x + 4]);
            dst[x + 3] = uint8_t(in[2 * x + 6]);
        }
        for (; x < cols; ++x) dst[x] = uint8_t(in[2 * x]);
    } else {
        const auto* in = tile + word(0, y);
        unsigned pairs = cols >> 1;
        for (unsigned i = 0; i < pairs; ++i) {
            dst[0] = uint8_t(in[0]);
            dst[1] = uint8_t(in[1]);
            dst += 2;
            in += 64;
        }
        if (cols & 1) *dst = uint8_t(*in);
    }
}

#pragma GCC pop_options
static void gather(int32_t* tile, const Window& window, unsigned rows, bool vertical) {
    if (window.fast) {
        for (unsigned y = 0; y < rows; ++y)
            input_row(tile, y, window.fast_line(y), window.cols, vertical);
    } else {
        uint8_t border[32];
        for (unsigned y = 0; y < rows; ++y)
            input_row(tile, y, window.line(y, border), window.cols, vertical);
    }
}

static __attribute__((noinline)) void predict_chunk(FrameWork* w, unsigned phys, unsigned plane, uint8_t* dst, unsigned stride,
                          int width, int height, int src_x, int src_y, unsigned cols,
                          unsigned rows, unsigned px, unsigned py, unsigned filter, bool average) {
    Window window;
    if (!px && !py && !average) {
        window.init(w, phys, plane, cols, rows, src_x, src_y, width, height);
        if (window.fast) {
            for (unsigned y = 0; y < rows; ++y)
                copy_span(dst + y * stride, window.fast_line(y), cols);
        } else {
            uint8_t border[32];
            for (unsigned y = 0; y < rows; ++y)
                copy_span(dst + y * stride, window.line(y, border), cols);
        }
        return;
    }
    window.init(w, phys, plane, cols+(px ? 7 : 0), rows+(py ? 7 : 0),
                src_x-(px ? 3 : 0), src_y-(py ? 3 : 0), width, height);
    bool vertical = py || !px;
    if (px && py) {
        command(fir_command(cols, px, filter, false));
        gather(produce(0), window, rows+7, false);
        commit_cb(0);
        unsigned start=tick();
        const auto* horizontal = consume(25);
        w->rt.fir+=tick()-start;
        auto* tile = produce(0);
        for (unsigned y = 0; y < rows + 7; ++y) {
            auto* out = tile + word(y, 0);
            const auto* in = horizontal + word(0, y);
            unsigned pairs = cols >> 1;
            for (unsigned i = 0; i < pairs; ++i) {
                out[0] = in[0];
                out[2] = in[1];
                out += 4;
                in += 64;
            }
            if (cols & 1) *out = *in;
        }
        cb_pop_front(25, 1);
    } else {
        gather(produce(0), window, rows+(py ? 7 : 0), vertical);
    }
    command(fir_command(vertical ? rows : cols, vertical ? py : px, filter, average));
    if (average) {
        auto* other = produce(1);
        for (unsigned y = 0; y < rows; ++y) input_row(other, y, dst+y*stride, cols, vertical);
        commit_cb(1);
    }
    commit_cb(0);
    unsigned start=tick();
    const auto* result = consume(25);
    w->rt.fir+=tick()-start;
    for (unsigned y = 0; y < rows; ++y) output_row(dst+y*stride, y, result, cols, vertical);
    cb_pop_front(25, 1);
}

extern "C" __attribute__((used, externally_visible)) void inter_predict(FrameWork* w, const Vp9Block* b) {
    if (w->status) return;
    const auto& frame = w->active->frame;
    bool split = b->width < 8 || b->height < 8;
    for (unsigned r = 0; r < (b->ref[1] ? 2u : 1u); ++r) {
        int phys = reference_physical(w, b->ref[r]-1);
        if (phys < 0) return;
        unsigned plane=w->plane;
        Planes p(w, plane);
        unsigned sub = plane != 0;
        unsigned width = (frame.picture.width + sub) >> sub;
        unsigned height = (frame.picture.height + sub) >> sub;
        unsigned block_w = larger(8, b->width) >> sub;
        unsigned block_h = larger(8, b->height) >> sub;
        unsigned step_x = split && !sub ? 4 : block_w;
        unsigned step_y = split && !sub ? 4 : block_h;
        for (unsigned by = 0; by < block_h; by += step_y)
            for (unsigned bx = 0; bx < block_w; bx += step_x) {
                unsigned x0 = (b->mi_col * 8 >> sub) + bx;
                unsigned y0 = (b->mi_row * 8 >> sub) + by;
                auto mv = b->mv[split && !sub ? (by/4)*2+bx/4 : 3][r];
                if (split && sub) {
                    int sx = 0, sy = 0;
                    for (unsigned i = 0; i < 4; ++i) {
                        sx += b->mv[i][r].col;
                        sy += b->mv[i][r].row;
                    }
                    mv.col = split_mean(sx);
                    mv.row = split_mean(sy);
                }
                int mx = motion_q4(mv.col, x0, step_x, width, sub);
                int my = motion_q4(mv.row, y0, step_y, height, sub);
                for (unsigned cy = 0; cy < step_y; cy += 24)
                    for (unsigned cx = 0; cx < step_x; cx += 24) {
                        unsigned x = x0+cx, y = y0+cy;
                        predict_chunk(w, unsigned(phys), plane, p.at(x, y), p.stride, width, height,
                                      int(x)+(mx>>4), int(y)+(my>>4), smaller(24, step_x-cx),
                                      smaller(24, step_y-cy), mx&15, my&15, b->filter, r!=0);
                    }
            }
    }
}
