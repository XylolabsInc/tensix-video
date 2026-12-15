// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

static int reference_physical(FrameWork* w, unsigned slot);
static bool fetch_ref_pages(FrameWork* w, const uint32_t* need, unsigned count, const uint8_t** ptrs);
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

// A 24x12 chunk covers at most 54x30 reference samples at 2x scale.
// Luma spans up to two SB columns by three page rows, chroma up to three by two.
constexpr unsigned SCALED_COLS = 24, SCALED_ROWS = 12;
static_assert(REF_CHUNK_PAGES <= REF_WIN_PAGES);

struct Window {
    const uint8_t* tile_ptrs[REF_CHUNK_PAGES];
    unsigned plane, side, row_shift, cols, lo, hi;
    unsigned sx0, sx_cnt, py0, x_in0;
    int y, width, height;
    bool fast;

    __attribute__((noinline)) bool init(FrameWork* w, unsigned phys, unsigned pl, unsigned n,
                                        unsigned nrows, int left, int top, int pw, int ph,
                                        unsigned sb_cols) {
        plane = pl; side = pl ? 32u : 64u; row_shift = pl ? 5u : 4u;
        cols = n; lo = bounded(-left, 0, int(n)); hi = bounded(pw - left, 0, int(n));
        y = top; width = pw; height = ph;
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
        if (sx_cnt * (py1 - py0 + 1) > REF_CHUNK_PAGES) {
            w->status = VP9_CAPACITY;
            return false;
        }
        uint32_t base = phys * w->frame_pages;
        uint32_t need[REF_CHUNK_PAGES];
        unsigned cnt = 0;
        for (unsigned py = py0; py <= py1; ++py) {
            unsigned sy = pl ? py : (py >> 2);
            unsigned sub_p = pl ? (3u + pl) : (py & 3u);
            for (unsigned sx = sx0; sx <= sx1; ++sx)
                need[cnt++] = base + SB_TILE_PAGES * (sy * sb_cols + sx) + sub_p;
        }
        if (!fetch_ref_pages(w, need, cnt, tile_ptrs)) return false;
        x_in0 = unsigned(bounded(left + int(lo), 0, pw - 1)) & (side - 1u);
        fast = (!lo && hi == cols && sx_cnt == 1 && top >= 0 && top + int(nrows) <= ph);
        return true;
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
        if (!lo && hi == cols && sx_cnt == 1)
            return p0 + x_in0;
        if (lo) {
            uint8_t left_val = p0[0];
            for (unsigned i = 0; i < lo; ++i) border[i] = left_val;
        }
        unsigned in_x = x_in0;
        for (unsigned pos = lo, i = base_idx; pos < hi; ++i) {
            unsigned take = smaller(hi - pos, side - in_x);
            copy_span(border + pos, tile_ptrs[i] + row_off + in_x, take);
            pos += take;
            in_x = 0;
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
        if (!window.init(w, phys, plane, cols, rows, src_x, src_y, width, height,
                         w->active->columns)) return;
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
    if (!window.init(w, phys, plane, cols+(px ? 7 : 0), rows+(py ? 7 : 0),
                     src_x-(px ? 3 : 0), src_y-(py ? 3 : 0), width, height, w->active->columns)) return;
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

static __attribute__((noinline)) bool wait_fir_cb(unsigned cb, bool front, bool drain = false) {
    const uint32_t unit = picture_wait_unit;
    const uint32_t start = wall_units();
    for (;;) {
        invalidate_l1_cache();
        bool ready = front ? cb_pages_available_at_front(cb, 1) : cb_pages_reservable_at_back(cb, 1);
        if (ready) return true;
        uint32_t now = wall_units();
        if (now - start >= unit || (!drain && now - picture_start >= 4 * unit)) {
            timeout_site = MOTION_FIR;
            return false;
        }
    }
}

static bool reserve_scaled_fir(bool average) {
    return wait_fir_cb(0, false) && (!average || wait_fir_cb(1, false)) && wait_fir_cb(4, false);
}

// Each output vector occupies the first of eight input slots, leaving room for its taps.
struct FirBatch {
    unsigned offset[3];
    unsigned phases = 0;
    FirBatch(int q4, unsigned step, int origin, unsigned count) {
        for (unsigned k = 0; k < count; ++k, q4 += int(step)) {
            offset[k] = unsigned((q4 >> 4) - origin);
            phases |= unsigned(q4 & 15) << (4 * k);
        }
    }
    unsigned phase(unsigned k) const { return (phases >> (4 * k)) & 15; }
};

static __attribute__((noinline)) const int32_t* scaled_fir(
    FrameWork* w, const FirBatch& batch, unsigned count, unsigned filter, bool average) {
    // Publish the input pages before making the command visible to compute.
    commit_cb(0);
    if (average) commit_cb(1);
    command(0x4000 | (batch.phases << 16) | (unsigned(average) << 11) | (filter << 9) | count);
    unsigned start = tick();
    bool ready = wait_fir_cb(25, true);
    w->rt.fir += tick() - start;
    return ready ? consume(25) : nullptr;
}

static __attribute__((noinline)) void predict_scaled_chunk(
    FrameWork* w, unsigned phys, unsigned plane, unsigned ref_sb_cols, int ref_w, int ref_h,
    uint8_t* dst, unsigned stride, int x_q4, int y_q4, unsigned dx, unsigned dy,
    unsigned cols, unsigned rows, unsigned filter, bool average) {
    const bool copy_x = !((x_q4 | dx) & 15), copy_y = !((y_q4 | dy) & 15);
    const int x = x_q4 >> 4, y = y_q4 >> 4;
    const unsigned ref_cols = ((x_q4 + int((cols - 1) * dx)) >> 4) - x + (copy_x ? 1 : 8);
    const unsigned ref_rows = ((y_q4 + int((rows - 1) * dy)) >> 4) - y + (copy_y ? 1 : 8);
    Window window;
    if (!window.init(w, phys, plane, ref_cols, ref_rows, x - (copy_x ? 0 : 3),
                     y - (copy_y ? 0 : 3), ref_w, ref_h, ref_sb_cols)) return;

    uint8_t border[2 * (SCALED_COLS - 1) + 8];
    uint8_t horizontal[2 * (SCALED_ROWS - 1) + 8][SCALED_COLS];
    if (copy_x) {
        for (unsigned r = 0; r < ref_rows; ++r) {
            const auto* line = window.line(r, border);
            for (unsigned c = 0; c < cols; ++c) horizontal[r][c] = line[c * (dx >> 4)];
        }
    } else {
        for (unsigned c = 0; c < cols; c += 3) {
            const unsigned n = smaller(3, cols - c);
            const FirBatch batch(x_q4 + int(c * dx), dx, x, n);
            if (!reserve_scaled_fir(false)) return;
            auto* input = produce(0);
            for (unsigned r = 0; r < ref_rows; ++r) {
                const auto* line = window.line(r, border);
                for (unsigned k = 0; k < n; ++k) {
                    const auto* taps = line + batch.offset[k];
                    unsigned vector = 8 * k;
                    if (batch.phase(k)) {
                        for (unsigned t = 0; t < 8; ++t) input[word(vector + t, r)] = taps[t];
                    } else {
                        input[word(vector, r)] = taps[3];
                    }
                }
            }
            const auto* output = scaled_fir(w, batch, n, filter, false);
            if (!output) return;
            for (unsigned r = 0; r < ref_rows; ++r)
                for (unsigned k = 0; k < n; ++k) horizontal[r][c + k] = output[word(8 * k, r)];
            cb_pop_front(25, 1);
        }
    }
    if (copy_y) {
        for (unsigned r = 0; r < rows; ++r) {
            const auto* src = horizontal[r * (dy >> 4)];
            auto* out = dst + r * stride;
            if (average) {
                for (unsigned c = 0; c < cols; ++c) out[c] = (out[c] + src[c] + 1) >> 1;
            } else {
                copy_span(out, src, cols);
            }
        }
        return;
    }
    for (unsigned r = 0; r < rows; r += 3) {
        const unsigned n = smaller(3, rows - r);
        const FirBatch batch(y_q4 + int(r * dy), dy, y, n);
        if (!reserve_scaled_fir(average)) return;
        auto* input = produce(0);
        auto* first_ref = average ? produce(1) : nullptr;
        for (unsigned k = 0; k < n; ++k) {
            unsigned vector = 8 * k, off = batch.offset[k];
            if (batch.phase(k)) {
                for (unsigned t = 0; t < 8; ++t) input_row(input, vector + t, horizontal[off + t], cols, true);
            } else {
                input_row(input, vector, horizontal[off + 3], cols, true);
            }
            if (average) input_row(first_ref, vector, dst + (r + k) * stride, cols, true);
        }
        const auto* output = scaled_fir(w, batch, n, filter, average);
        if (!output) return;
        for (unsigned k = 0; k < n; ++k) output_row(dst + (r + k) * stride, 8 * k, output, cols, true);
        cb_pop_front(25, 1);
    }
}

static int scaled_start(unsigned pos, unsigned sub, int mv, int scale) {
    const unsigned base = (pos * scale) >> 14;
    // VP9 §8.5.2.3 uses the luma position for the fractional part on every plane.
    const unsigned phase = (((pos << sub) * scale) >> 10) & 15;
    return int(16 * base + phase) + ((mv * scale) >> 14);
}

extern "C" __attribute__((used, externally_visible)) void inter_predict(FrameWork* w, const Vp9Block* b) {
    if (w->status || timeout_site) return;
    const auto& frame = w->active->frame;
    bool split = b->width < 8 || b->height < 8;
    for (unsigned r = 0; r < (b->ref[1] ? 2u : 1u); ++r) {
        unsigned slot = frame.ref_slot[b->ref[r] - 1];
        int phys = reference_physical(w, slot);
        if (phys < 0) return;
        const auto& ref = w->active->refs[slot];
        bool scaled = ref.width != frame.picture.width || ref.height != frame.picture.height;
        unsigned plane=w->plane;
        Planes p(w, plane);
        unsigned sub = plane != 0;
        unsigned width = (frame.picture.width + sub) >> sub;
        unsigned height = (frame.picture.height + sub) >> sub;
        unsigned block_w = larger(8, b->width) >> sub;
        unsigned block_h = larger(8, b->height) >> sub;
        unsigned step_x = split && !sub ? 4 : block_w;
        unsigned step_y = split && !sub ? 4 : block_h;
        int scale_x = scaled ? (ref.width << 14) / frame.picture.width : (1 << 14);
        int scale_y = scaled ? (ref.height << 14) / frame.picture.height : (1 << 14);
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
                if (scaled) {
                    unsigned dx = scale_x >> 10, dy = scale_y >> 10;
                    int x = scaled_start(x0, sub, mx, scale_x);
                    int y = scaled_start(y0, sub, my, scale_y);
                    unsigned ref_sb_cols = (ref.width + 63) >> 6;
                    int ref_w = (ref.width + sub) >> sub, ref_h = (ref.height + sub) >> sub;
                    for (unsigned cy = 0; cy < step_y; cy += SCALED_ROWS)
                        for (unsigned cx = 0; cx < step_x; cx += SCALED_COLS) {
                            predict_scaled_chunk(w, phys, plane, ref_sb_cols, ref_w, ref_h,
                                                 p.at(x0 + cx, y0 + cy), p.stride,
                                                 x + int(cx * dx), y + int(cy * dy), dx, dy,
                                                 smaller(SCALED_COLS, step_x - cx),
                                                 smaller(SCALED_ROWS, step_y - cy), b->filter, r != 0);
                            if (w->status || timeout_site) return;
                        }
                    continue;
                }
                for (unsigned cy = 0; cy < step_y; cy += 24)
                    for (unsigned cx = 0; cx < step_x; cx += 24) {
                        unsigned x = x0+cx, y = y0+cy;
                        predict_chunk(w, unsigned(phys), plane, p.at(x, y), p.stride, width, height,
                                      int(x)+(mx>>4), int(y)+(my>>4), smaller(24, step_x-cx),
                                      smaller(24, step_y-cy), mx&15, my&15, b->filter, r!=0);
                        if (w->status || timeout_site) return;
                    }
            }
    }
}
