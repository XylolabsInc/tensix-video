// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static __attribute__((noinline)) bool worker_dram_read(uint32_t base_addr, unsigned page, unsigned count, uint32_t dst) {
    auto acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_read_page(page + i, acc, dst + i * PAGE);
    return drain_reads();
}
static __attribute__((noinline)) bool worker_dram_write(uint32_t base_addr, unsigned page, unsigned count, uint32_t src) {
    mem_fence();
    auto acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(page + i, acc, src + i * PAGE);
    return drain_writes();
}

struct ReferencePlane {
    Work& w;
    unsigned plane_base_page, row_pages, row_shift, width, height;

    ReferencePlane(Work& work, unsigned slot, unsigned plane) : w(work) {
        width = w.picture.width * (plane ? 8u : 16u);
        height = w.picture.height * (plane ? 8u : 16u);
        unsigned h_mbs = w.picture.height;
        row_pages = plane ? w.c_row_pages : w.y_row_pages;
        row_shift = plane ? 3u : 4u;
        plane_base_page = slot * w.pixel_pages;
        if (plane == 1) plane_base_page += h_mbs * w.y_row_pages;
        else if (plane == 2) plane_base_page += h_mbs * (w.y_row_pages + w.c_row_pages);
    }

    const uint8_t* cached_page(unsigned page) const {
        unsigned line = (page ^ (page >> 5)) & (REF_CACHE_PAGES - 1u);
        unsigned cache_address = reinterpret_cast<uint32_t>(w.cache) + (line << 10);
        if (w.cache_page[line] != page) {
            if (!worker_dram_read(get_arg_val<uint32_t>(W_Pixels), page, 1, cache_address)) {
                w.result->status = H264_TIMEOUT;
                return nullptr;
            }
            w.cache_page[line] = page;
        }
        return reinterpret_cast<const uint8_t*>(cache_address);
    }

    static inline void copy_bytes(uint8_t* dst, const uint8_t* src, unsigned n) {
        if ((((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) && n >= 4u) {
            auto* d = reinterpret_cast<uint32_t*>(dst);
            const auto* s = reinterpret_cast<const uint32_t*>(src);
            while (n >= 4u) { *d++ = *s++; n -= 4u; }
            dst = reinterpret_cast<uint8_t*>(d);
            src = reinterpret_cast<const uint8_t*>(s);
        }
        while (n--) *dst++ = *src++;
    }

    inline bool row_unclipped(unsigned ux, unsigned uy, unsigned count, uint8_t* dst) const {
        unsigned mb_row = uy >> row_shift;
        unsigned in_row = uy & ((1u << row_shift) - 1u);
        unsigned at = ((plane_base_page + mb_row * row_pages) << 10) + in_row * width + ux;
        unsigned page = at >> 10;
        unsigned offset = at & 1023u;
        unsigned available = PAGE - offset;
        unsigned first = count < available ? count : available;
        const uint8_t* src = cached_page(page);
        if (!src) return false;
        copy_bytes(dst, src + offset, first);
        if (first < count) {
            src = cached_page(page + 1u);
            if (!src) return false;
            copy_bytes(dst + first, src, count - first);
        }
        return true;
    }

    bool row(int x, int y, unsigned count, uint8_t* dst) const {
        unsigned cy = unsigned(clamp(y, 0, int(height) - 1));
        if (x >= 0 && x + int(count) <= int(width)) {
            return row_unclipped(unsigned(x), cy, count, dst);
        }
        unsigned mb_row = cy >> row_shift;
        unsigned in_row = cy & ((1u << row_shift) - 1u);
        unsigned row_base = ((plane_base_page + mb_row * row_pages) << 10) + in_row * width;
        for (unsigned k = 0; k < count; ++k) {
            unsigned at = row_base + unsigned(clamp(x + int(k), 0, int(width) - 1));
            const uint8_t* src = cached_page(at >> 10);
            if (!src) return false;
            dst[k] = src[at & 1023u];
        }
        return true;
    }

    bool window_rect(uint8_t* dst, unsigned dst_stride, int x, int y, unsigned w_px, unsigned h_px) const {
        if (x >= 0 && x + int(w_px) <= int(width) && y >= 0 && y + int(h_px) <= int(height)) {
            unsigned ux = unsigned(x), uy = unsigned(y);
            for (unsigned j = 0; j < h_px; ++j)
                if (!row_unclipped(ux, uy + j, w_px, dst + j * dst_stride)) return false;
            return true;
        }
        for (unsigned j = 0; j < h_px; ++j)
            if (!row(x, y + int(j), w_px, dst + j * dst_stride)) return false;
        return true;
    }
};

static inline unsigned vector_count_op(unsigned count) {
    if (count <= 32u) return 0u;
    if (count <= 64u) return 1u;
    if (count <= 128u) return 2u;
    if (count <= 256u) return 3u;
    return 4u;
}

template <bool Diag>
struct LumaFilter {
    static constexpr unsigned Limit = 512;
    Tiles tiles;
    int32_t *in0 = nullptr, *in1 = nullptr, *in2 = nullptr, *in3 = nullptr;
    int32_t* dst[Limit];
    unsigned count = 0;

    inline void add6(int32_t* target, bool round, int s0, int s1, int s2, int s3, int s4, int s5) {
        if (!count) {
            tiles = Tiles(Diag ? 7u : 15u);
            in0 = tiles.input[0];
            in1 = tiles.input[1];
            in2 = tiles.input[2];
            if constexpr (!Diag) in3 = tiles.input[3];
        }
        unsigned off0 = tile_word(count >> 5, count & 31u);
        unsigned off1 = off0 + 512u;
        in0[off0] = s0; in0[off1] = s1;
        in1[off0] = s2; in1[off1] = s3;
        in2[off0] = s4; in2[off1] = s5;
        if constexpr (!Diag) in3[off0] = round ? -1 : 0;
        dst[count++] = target;
    }

    void run(Work& w) {
        if (!count) return;
        unsigned op = (Diag ? Diagonal1 : Fir1) + vector_count_op(count);
        const int32_t* out = tiles.run(w, op);
        unsigned i = 0;
        for (unsigned v = 0; i + 32u <= count; ++v, i += 32u) {
            const int32_t* p = out + tile_vec_off(v);
            int32_t** d = dst + i;
            for (unsigned lane = 0; lane < 32u; ++lane) *d[lane] = p[lane << 1];
        }
        if (i < count) {
            const int32_t* p = out + tile_vec_off(i >> 5);
            for (unsigned lane = 0; i < count; ++lane, ++i) *dst[i] = p[lane << 1];
        }
        Tiles::release();
        count = 0;
    }

    inline void full(Work& w) {
        if (count == Limit) run(w);
    }
};

struct ChromaFilter {
    Tiles tiles;
    int32_t *in0 = nullptr, *in1 = nullptr, *in2 = nullptr, *in3 = nullptr;
    int32_t* dst[256];
    unsigned count = 0;

    inline void add4(int32_t* target, int t0, int t1, int b0, int b1, int w0, int w1, int w2, int w3) {
        if (!count) {
            tiles = Tiles(15u);
            in0 = tiles.input[0];
            in1 = tiles.input[1];
            in2 = tiles.input[2];
            in3 = tiles.input[3];
        }
        unsigned off0 = tile_word(count >> 5, count & 31u);
        unsigned off1 = off0 + 512u;
        in0[off0] = t0; in0[off1] = w0;
        in1[off0] = t1; in1[off1] = w1;
        in2[off0] = b0; in2[off1] = w2;
        in3[off0] = b1; in3[off1] = w3;
        dst[count++] = target;
    }

    void run(Work& w) {
        if (!count) return;
        const int32_t* out = tiles.run(w, Chroma1 + vector_count_op(count));
        unsigned i = 0;
        for (unsigned v = 0; i + 32u <= count; ++v, i += 32u) {
            const int32_t* p = out + tile_vec_off(v);
            int32_t** d = dst + i;
            for (unsigned lane = 0; lane < 32u; ++lane) *d[lane] = p[lane << 1];
        }
        if (i < count) {
            const int32_t* p = out + tile_vec_off(i >> 5);
            for (unsigned lane = 0; i < count; ++lane, ++i) *dst[i] = p[lane << 1];
        }
        Tiles::release();
        count = 0;
    }
};

static inline bool list_uniform16(const H264Mb& mb, unsigned l) {
    int r0 = mb.ref[l][0];
    H264Mv m0 = mb.mv[l][0];
    for (unsigned b = 1; b < 16u; ++b) {
        if (mb.ref[l][b] != r0) return false;
        if (r0 >= 0 && (mb.mv[l][b].x != m0.x || mb.mv[l][b].y != m0.y)) return false;
    }
    return true;
}

static inline bool quad_uniform8(const H264Mb& mb, unsigned l, unsigned q) {
    unsigned b0 = ((q & 2u) << 2) | ((q & 1u) << 1);
    int r0 = mb.ref[l][b0];
    H264Mv m0 = mb.mv[l][b0];
    constexpr unsigned offs[3] = {1u, 4u, 5u};
    for (unsigned k = 0; k < 3u; ++k) {
        unsigned b = b0 + offs[k];
        if (mb.ref[l][b] != r0) return false;
        if (r0 >= 0 && (mb.mv[l][b].x != m0.x || mb.mv[l][b].y != m0.y)) return false;
    }
    return true;
}

// These positions follow Table 8-12. Intermediate diagonal rows retain all
// six-tap precision until the vertical pass. Axial half samples round first.
static void luma_motion(Work& w, const H264Mb& mb, int mx, int my, bool diagonal,
                        const bool uniform16[2]) {
    LumaFilter<false> fir;
    bool quad_u[2][4] = {};

    for (unsigned l = 0; l < 2u; ++l) {
        if (uniform16[l]) {
            int index = mb.ref[l][0];
            if (index < 0) continue;
            ReferencePlane ref(w, w.slice.reference_slot[l][index], 0);
            const H264Mv mv = mb.mv[l][0];
            unsigned fx = unsigned(mv.x) & 3u, fy = unsigned(mv.y) & 3u;
            int x0 = mx + (mv.x >> 2), y0 = my + (mv.y >> 2);
            if (!fx && !fy) {
                uint8_t win[16][16];
                if (!ref.window_rect(&win[0][0], 16u, x0, y0, 16u, 16u)) return;
                int32_t* dst = w.prediction[l][0];
                const uint8_t* src = &win[0][0];
                for (unsigned i = 0; i < 256u; ++i) dst[i] = src[i];
                continue;
            }
            uint8_t win[21][21];
            if (!ref.window_rect(&win[0][0], 21u, x0 - 2, y0 - 2, 21u, 21u)) return;
            bool j = fx && fy && (fx == 2u || fy == 2u);
            bool h = fx && fy != 2u;
            bool v = fy && fx != 2u;
            if (j) {
                int32_t* diag = &w.diagonal[l][0][0];
                for (unsigned y = 0; y < 21u; ++y) {
                    const uint8_t* wr = win[y];
                    for (unsigned x = 0; x < 16u; ++x) {
                        fir.add6(&diag[y * 16u + x], false, wr[x], wr[x + 1], wr[x + 2], wr[x + 3], wr[x + 4], wr[x + 5]);
                        fir.full(w);
                    }
                }
            }
            int32_t* main0 = w.prediction[l][0];
            int32_t* side0 = w.prediction[l][1];
            if (h) {
                unsigned dy = 2u + (fy == 3u);
                int32_t* tgt = j ? side0 : main0;
                for (unsigned y = 0; y < 16u; ++y) {
                    const uint8_t* wr = win[y + dy];
                    for (unsigned x = 0; x < 16u; ++x) {
                        fir.add6(&tgt[y * 16u + x], true, wr[x], wr[x + 1], wr[x + 2], wr[x + 3], wr[x + 4], wr[x + 5]);
                        fir.full(w);
                    }
                }
            }
            if (v) {
                unsigned dx = 2u + (fx == 3u);
                int32_t* tgt = (h || j) ? side0 : main0;
                for (unsigned y = 0; y < 16u; ++y) {
                    for (unsigned x = 0; x < 16u; ++x) {
                        unsigned cx = x + dx;
                        fir.add6(&tgt[y * 16u + x], true, win[y][cx], win[y + 1][cx], win[y + 2][cx],
                                 win[y + 3][cx], win[y + 4][cx], win[y + 5][cx]);
                        fir.full(w);
                    }
                }
            }
            if ((!fx && (fy & 1u)) || (!fy && (fx & 1u))) {
                unsigned dy = 2u + (fy == 3u), dx = 2u + (fx == 3u);
                for (unsigned y = 0; y < 16u; ++y) {
                    const uint8_t* wr = win[y + dy] + dx;
                    int32_t* dst = side0 + y * 16u;
                    for (unsigned x = 0; x < 16u; ++x) dst[x] = wr[x];
                }
            }
            continue;
        }

        for (unsigned q = 0; q < 4u; ++q) {
            unsigned b0 = ((q & 2u) << 2) | ((q & 1u) << 1);
            if (quad_uniform8(mb, l, q)) {
                quad_u[l][q] = true;
                int index = mb.ref[l][b0];
                if (index < 0) continue;
                ReferencePlane ref(w, w.slice.reference_slot[l][index], 0);
                const H264Mv mv = mb.mv[l][b0];
                unsigned fx = unsigned(mv.x) & 3u, fy = unsigned(mv.y) & 3u;
                unsigned qx = (q & 1u) << 3, qy = (q & 2u) << 2;
                int x0 = mx + int(qx) + (mv.x >> 2), y0 = my + int(qy) + (mv.y >> 2);
                if (!fx && !fy) {
                    uint8_t win[8][8];
                    if (!ref.window_rect(&win[0][0], 8u, x0, y0, 8u, 8u)) return;
                    for (unsigned y = 0; y < 8u; ++y) {
                        int32_t* dst = &w.prediction[l][0][(qy + y) * 16u + qx];
                        for (unsigned x = 0; x < 8u; ++x) dst[x] = win[y][x];
                    }
                    continue;
                }
                uint8_t win[13][13];
                if (!ref.window_rect(&win[0][0], 13u, x0 - 2, y0 - 2, 13u, 13u)) return;
                bool j = fx && fy && (fx == 2u || fy == 2u);
                bool h = fx && fy != 2u;
                bool v = fy && fx != 2u;
                if (j) {
                    int32_t* diag = &w.diagonal[l][q * 4u][0];
                    for (unsigned y = 0; y < 13u; ++y) {
                        const uint8_t* wr = win[y];
                        for (unsigned x = 0; x < 8u; ++x) {
                            fir.add6(&diag[y * 8u + x], false, wr[x], wr[x + 1], wr[x + 2], wr[x + 3], wr[x + 4], wr[x + 5]);
                            fir.full(w);
                        }
                    }
                }
                if (h) {
                    unsigned dy = 2u + (fy == 3u);
                    int32_t* tgt = j ? w.prediction[l][1] : w.prediction[l][0];
                    for (unsigned y = 0; y < 8u; ++y) {
                        const uint8_t* wr = win[y + dy];
                        for (unsigned x = 0; x < 8u; ++x) {
                            fir.add6(&tgt[(qy + y) * 16u + qx + x], true, wr[x], wr[x + 1], wr[x + 2], wr[x + 3], wr[x + 4], wr[x + 5]);
                            fir.full(w);
                        }
                    }
                }
                if (v) {
                    unsigned dx = 2u + (fx == 3u);
                    int32_t* tgt = (h || j) ? w.prediction[l][1] : w.prediction[l][0];
                    for (unsigned y = 0; y < 8u; ++y) {
                        for (unsigned x = 0; x < 8u; ++x) {
                            unsigned cx = x + dx;
                            fir.add6(&tgt[(qy + y) * 16u + qx + x], true, win[y][cx], win[y + 1][cx], win[y + 2][cx],
                                     win[y + 3][cx], win[y + 4][cx], win[y + 5][cx]);
                            fir.full(w);
                        }
                    }
                }
                if ((!fx && (fy & 1u)) || (!fy && (fx & 1u))) {
                    unsigned dy = 2u + (fy == 3u), dx = 2u + (fx == 3u);
                    for (unsigned y = 0; y < 8u; ++y) {
                        int32_t* dst = &w.prediction[l][1][(qy + y) * 16u + qx];
                        const uint8_t* wr = win[y + dy] + dx;
                        for (unsigned x = 0; x < 8u; ++x) dst[x] = wr[x];
                    }
                }
                continue;
            }

            constexpr unsigned offs[4] = {0u, 1u, 4u, 5u};
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned b = b0 + offs[k];
                int index = mb.ref[l][b];
                if (index < 0) continue;
                ReferencePlane ref(w, w.slice.reference_slot[l][index], 0);
                const H264Mv mv = mb.mv[l][b];
                unsigned fx = unsigned(mv.x) & 3u, fy = unsigned(mv.y) & 3u;
                unsigned bx = (b & 3u) << 2, by = b & ~3u;
                int x0 = mx + int(bx) + (mv.x >> 2), y0 = my + int(by) + (mv.y >> 2);
                bool j = fx && fy && (fx == 2u || fy == 2u);
                bool h = fx && fy != 2u;
                bool v = fy && fx != 2u;
                uint8_t sample[9][9];
                bool fetched = fx || fy ? ref.window_rect(&sample[0][0], 9u, x0 - 2, y0 - 2, 9u, 9u)
                                        : ref.window_rect(&sample[0][0], 9u, x0, y0, 4u, 4u);
                if (!fetched) return;
                if (j) {
                    int32_t* diag = w.diagonal[l][q * 4u + k];
                    for (unsigned y = 0; y < 9u; ++y) {
                        const uint8_t* sr = sample[y];
                        for (unsigned x = 0; x < 4u; ++x) {
                            fir.add6(&diag[4u * y + x], false, sr[x], sr[x + 1], sr[x + 2], sr[x + 3], sr[x + 4], sr[x + 5]);
                            fir.full(w);
                        }
                    }
                }
                for (unsigned y = 0; y < 4u; ++y) {
                    for (unsigned x = 0; x < 4u; ++x) {
                        unsigned pos = (by + y) * 16u + bx + x;
                        int32_t* main = &w.prediction[l][0][pos];
                        int32_t* side = &w.prediction[l][1][pos];
                        if (h) {
                            const uint8_t* sr = sample[y + 2u + (fy == 3u)] + x;
                            fir.add6(j ? side : main, true, sr[0], sr[1], sr[2], sr[3], sr[4], sr[5]);
                            fir.full(w);
                        }
                        if (v) {
                            unsigned cx = x + 2u + (fx == 3u);
                            fir.add6((h || j) ? side : main, true, sample[y][cx], sample[y + 1][cx], sample[y + 2][cx],
                                     sample[y + 3][cx], sample[y + 4][cx], sample[y + 5][cx]);
                            fir.full(w);
                        }
                        if (!fx && !fy) *main = sample[y][x];
                        else if ((!fx && (fy & 1u)) || (!fy && (fx & 1u)))
                            *side = sample[y + 2u + (fy == 3u)][x + 2u + (fx == 3u)];
                    }
                }
            }
        }
    }
    fir.run(w);

    if (!diagonal) return;
    LumaFilter<true> second;
    for (unsigned l = 0; l < 2u; ++l) {
        if (uniform16[l]) {
            if (mb.ref[l][0] < 0) continue;
            const H264Mv mv = mb.mv[l][0];
            unsigned fx = unsigned(mv.x) & 3u, fy = unsigned(mv.y) & 3u;
            if (!(fx && fy && (fx == 2u || fy == 2u))) continue;
            const int32_t* diag = &w.diagonal[l][0][0];
            for (unsigned y = 0; y < 16u; ++y) {
                for (unsigned x = 0; x < 16u; ++x) {
                    unsigned p = y * 16u + x;
                    second.add6(&w.prediction[l][0][p], true, diag[p], diag[p + 16u], diag[p + 32u],
                                diag[p + 48u], diag[p + 64u], diag[p + 80u]);
                    second.full(w);
                }
            }
            continue;
        }
        for (unsigned q = 0; q < 4u; ++q) {
            unsigned b0 = ((q & 2u) << 2) | ((q & 1u) << 1);
            if (quad_u[l][q]) {
                if (mb.ref[l][b0] < 0) continue;
                const H264Mv mv = mb.mv[l][b0];
                unsigned fx = unsigned(mv.x) & 3u, fy = unsigned(mv.y) & 3u;
                if (!(fx && fy && (fx == 2u || fy == 2u))) continue;
                unsigned qx = (q & 1u) << 3, qy = (q & 2u) << 2;
                const int32_t* diag = &w.diagonal[l][q * 4u][0];
                for (unsigned y = 0; y < 8u; ++y) {
                    for (unsigned x = 0; x < 8u; ++x) {
                        unsigned p = y * 8u + x;
                        second.add6(&w.prediction[l][0][(qy + y) * 16u + qx + x], true, diag[p], diag[p + 8u],
                                    diag[p + 16u], diag[p + 24u], diag[p + 32u], diag[p + 40u]);
                        second.full(w);
                    }
                }
                continue;
            }
            constexpr unsigned offs[4] = {0u, 1u, 4u, 5u};
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned b = b0 + offs[k];
                if (mb.ref[l][b] < 0) continue;
                const H264Mv mv = mb.mv[l][b];
                unsigned fx = unsigned(mv.x) & 3u, fy = unsigned(mv.y) & 3u;
                if (!(fx && fy && (fx == 2u || fy == 2u))) continue;
                unsigned bx = (b & 3u) << 2, by = b & ~3u;
                const int32_t* diag = w.diagonal[l][q * 4u + k];
                for (unsigned y = 0; y < 4u; ++y) {
                    for (unsigned x = 0; x < 4u; ++x) {
                        unsigned p = 4u * y + x;
                        second.add6(&w.prediction[l][0][(by + y) * 16u + bx + x], true, diag[p], diag[p + 4u],
                                    diag[p + 8u], diag[p + 12u], diag[p + 16u], diag[p + 20u]);
                        second.full(w);
                    }
                }
            }
        }
    }
    second.run(w);
}

static void chroma_motion(Work& w, const H264Mb& mb, int mx, int my, const bool uniform16[2]) {
    ChromaFilter bilinear;
    for (unsigned l = 0; l < 2u; ++l) {
        if (uniform16[l]) {
            int index = mb.ref[l][0];
            if (index < 0) continue;
            const H264Mv mv = mb.mv[l][0];
            unsigned fx = unsigned(mv.x) & 7u, fy = unsigned(mv.y) & 7u;
            int x0 = mx + (mv.x >> 3), y0 = my + (mv.y >> 3);
            int w0 = int((8u - fx) * (8u - fy));
            int w1 = int(fx * (8u - fy));
            int w2 = int((8u - fx) * fy);
            int w3 = int(fx * fy);
            for (unsigned p = 1u; p < 3u; ++p) {
                ReferencePlane ref(w, w.slice.reference_slot[l][index], p);
                int32_t* dst = w.prediction[l][0] + plane_offset(p);
                if (!fx && !fy) {
                    uint8_t win[8][8];
                    if (!ref.window_rect(&win[0][0], 8u, x0, y0, 8u, 8u)) return;
                    const uint8_t* src = &win[0][0];
                    for (unsigned i = 0; i < 64u; ++i) dst[i] = src[i];
                } else {
                    uint8_t win[9][9];
                    if (!ref.window_rect(&win[0][0], 9u, x0, y0, 9u, 9u)) return;
                    for (unsigned y = 0; y < 8u; ++y) {
                        const uint8_t* r0 = win[y];
                        const uint8_t* r1 = win[y + 1u];
                        for (unsigned x = 0; x < 8u; ++x)
                            bilinear.add4(&dst[y * 8u + x], r0[x], r0[x + 1u], r1[x], r1[x + 1u], w0, w1, w2, w3);
                    }
                }
            }
            continue;
        }

        for (unsigned q = 0; q < 4u; ++q) {
            unsigned b0 = ((q & 2u) << 2) | ((q & 1u) << 1);
            if (quad_uniform8(mb, l, q)) {
                int index = mb.ref[l][b0];
                if (index < 0) continue;
                const H264Mv mv = mb.mv[l][b0];
                unsigned fx = unsigned(mv.x) & 7u, fy = unsigned(mv.y) & 7u;
                unsigned qx = (q & 1u) << 2, qy = (q & 2u) << 1;
                int x0 = mx + int(qx) + (mv.x >> 3), y0 = my + int(qy) + (mv.y >> 3);
                int w0 = int((8u - fx) * (8u - fy));
                int w1 = int(fx * (8u - fy));
                int w2 = int((8u - fx) * fy);
                int w3 = int(fx * fy);
                for (unsigned p = 1u; p < 3u; ++p) {
                    ReferencePlane ref(w, w.slice.reference_slot[l][index], p);
                    int32_t* base = w.prediction[l][0] + plane_offset(p);
                    if (!fx && !fy) {
                        uint8_t win[4][4];
                        if (!ref.window_rect(&win[0][0], 4u, x0, y0, 4u, 4u)) return;
                        for (unsigned y = 0; y < 4u; ++y)
                            for (unsigned x = 0; x < 4u; ++x)
                                base[(qy + y) * 8u + qx + x] = win[y][x];
                    } else {
                        uint8_t win[5][5];
                        if (!ref.window_rect(&win[0][0], 5u, x0, y0, 5u, 5u)) return;
                        for (unsigned y = 0; y < 4u; ++y) {
                            const uint8_t* r0 = win[y];
                            const uint8_t* r1 = win[y + 1u];
                            for (unsigned x = 0; x < 4u; ++x)
                                bilinear.add4(&base[(qy + y) * 8u + qx + x], r0[x], r0[x + 1u], r1[x], r1[x + 1u], w0, w1, w2, w3);
                        }
                    }
                }
                continue;
            }
            constexpr unsigned offs[4] = {0u, 1u, 4u, 5u};
            for (unsigned p = 1u; p < 3u; ++p) {
                for (unsigned k = 0; k < 4u; ++k) {
                    unsigned b = b0 + offs[k];
                    int index = mb.ref[l][b];
                    if (index < 0) continue;
                    const H264Mv mv = mb.mv[l][b];
                    ReferencePlane ref(w, w.slice.reference_slot[l][index], p);
                    unsigned fx = unsigned(mv.x) & 7u, fy = unsigned(mv.y) & 7u;
                    unsigned bx = (b & 3u) << 1, by = (b >> 2) << 1;
                    int x0 = mx + int(bx) + (mv.x >> 3), y0 = my + int(by) + (mv.y >> 3);
                    uint8_t sample[3][3];
                    const unsigned side = fx || fy ? 3u : 2u;
                    if (!ref.window_rect(&sample[0][0], 3u, x0, y0, side, side)) return;
                    int w0 = int((8u - fx) * (8u - fy));
                    int w1 = int(fx * (8u - fy));
                    int w2 = int((8u - fx) * fy);
                    int w3 = int(fx * fy);
                    for (unsigned y = 0; y < 2u; ++y) {
                        for (unsigned x = 0; x < 2u; ++x) {
                            unsigned pos = plane_offset(p) + (by + y) * 8u + bx + x;
                            auto* dst = &w.prediction[l][0][pos];
                            if (fx || fy) bilinear.add4(dst, sample[y][x], sample[y][x + 1u], sample[y + 1u][x], sample[y + 1u][x + 1u], w0, w1, w2, w3);
                            else *dst = sample[y][x];
                        }
                    }
                }
            }
        }
    }
    bilinear.run(w);
}

struct Weight {
    int a, b, offset;
};

static int poc_delta(int32_t a, int32_t b) {
    int64_t diff = int64_t(a) - b;
    return diff < -128 ? -128 : diff > 127 ? 127 : int(diff);
}

static Weight prediction_weight(const Work& w, int a, int b, unsigned plane) {
    const auto& s = w.slice;
    bool both = a >= 0 && b >= 0;
    if (s.type == H264_B && s.weighted_b == 2 && both) {
        int td = poc_delta(s.ref_poc[1][b], s.ref_poc[0][a]);
        if (s.ref_long[0][a] || s.ref_long[1][b] || !td) return {128, 128, 0};
        int tb = poc_delta(s.poc, s.ref_poc[0][a]);
        int abs_half = td < 0 ? -(td / 2) : td / 2;
        int tx = (16384 + abs_half) / td;
        int scale = clamp((tb * tx + 32) >> 6, -1024, 1023) >> 2;
        if (scale < -64 || scale > 128) return {128, 128, 0};
        return {4 * (64 - scale), 4 * scale, 0};
    }
    bool explicit_weights = s.type == H264_P ? s.weighted_p : s.weighted_b == 1;
    if (!explicit_weights) return both ? Weight{128, 128, 0} : Weight{256, 0, 0};
    int factor = 1 << (8 - s.weight_denom[plane != 0] - both);
    if (!both) {
        const auto& weight = a >= 0 ? s.weight[0][a] : s.weight[1][b];
        return {factor * weight.weight[plane], 0, weight.offset[plane]};
    }
    const auto& wa = s.weight[0][a];
    const auto& wb = s.weight[1][b];
    return {factor * wa.weight[plane], factor * wb.weight[plane],
            (wa.offset[plane] + wb.offset[plane] + 1) >> 1};
}

static __attribute__((noinline)) void interpolate_inter(Work& w, const H264Mb& mb, bool has_res) {
    unsigned mx = w.mx, my = w.my;
    bool uniform16[2] = {list_uniform16(mb, 0), list_uniform16(mb, 1)};

    // Fast direct-to-plane copy for any uniform integer-pel uni-pred MB with no residual and no explicit weighting.
    if (uniform16[0] && uniform16[1] && !has_res) {
        int r0 = mb.ref[0][0], r1 = mb.ref[1][0];
        bool uni = (r0 >= 0) != (r1 >= 0);
        bool explicit_w = w.slice.type == H264_P ? w.slice.weighted_p : w.slice.weighted_b == 1;
        if (uni && !explicit_w) {
            unsigned l = r0 < 0 ? 1u : 0u;
            const H264Mv mv = mb.mv[l][0];
            if (!((mv.x | mv.y) & 7)) {
                unsigned slot = w.slice.reference_slot[l][mb.ref[l][0]];
                for (unsigned p = 0; p < 3u; ++p) {
                    unsigned n = p ? 8u : 16u, stride = n * w.picture.width;
                    int x = int(n * mx) + (mv.x >> (p ? 3 : 2));
                    int y = int(n * my) + (mv.y >> (p ? 3 : 2));
                    auto* dst = w.plane[p] + 4u * stride + n * mx;
                    const ReferencePlane ref(w, slot, p);
                    if (!ref.window_rect(dst, stride, x, y, n, n)) return;
                }
                return;
            }
        }
    }

    bool diagonal = false, quarter = false, bipred = false;
    if (uniform16[0] && uniform16[1]) {
        bipred = mb.ref[0][0] >= 0 && mb.ref[1][0] >= 0;
        for (unsigned l = 0; l < 2u; ++l) {
            if (mb.ref[l][0] < 0) continue;
            const auto mv = mb.mv[l][0];
            unsigned x = unsigned(mv.x) & 3u, y = unsigned(mv.y) & 3u;
            diagonal |= x && y && (x == 2u || y == 2u);
            quarter |= (x | y) & 1u;
        }
    } else {
        for (unsigned b = 0; b < 16u; ++b) {
            bipred |= mb.ref[0][b] >= 0 && mb.ref[1][b] >= 0;
            for (unsigned l = 0; l < 2u; ++l) {
                if (mb.ref[l][b] < 0) continue;
                const auto mv = mb.mv[l][b];
                unsigned x = unsigned(mv.x) & 3u, y = unsigned(mv.y) & 3u;
                diagonal |= x && y && (x == 2u || y == 2u);
                quarter |= (x | y) & 1u;
            }
        }
    }
    const bool weighted = w.slice.type == H264_P ? w.slice.weighted_p :
        w.slice.weighted_b == 1 || (bipred && w.slice.weighted_b == 2);
    w.result->bipred += bipred;
    w.result->weighted += weighted;
    luma_motion(w, mb, int(16u * mx), int(16u * my), diagonal, uniform16);
    if (w.result->status) return;
    chroma_motion(w, mb, int(8u * mx), int(8u * my), uniform16);
    if (w.result->status) return;

    bool copy = !weighted && !bipred && !quarter && !has_res;
    if (copy) {
        if (uniform16[0] && uniform16[1]) {
            unsigned l = mb.ref[0][0] < 0 ? 1u : 0u;
            for (unsigned p = 0; p < 3u; ++p) {
                unsigned n = p ? 8u : 16u, stride = n * w.picture.width;
                auto* dst = w.plane[p] + 4u * stride + n * mx;
                const int32_t* src = w.prediction[l][0] + plane_offset(p);
                for (unsigned y = 0; y < n; ++y) {
                    uint8_t* dr = dst + y * stride;
                    const int32_t* sr = src + y * n;
                    for (unsigned x = 0; x < n; ++x) dr[x] = uint8_t(sr[x]);
                }
            }
            return;
        }
        for (unsigned p = 0; p < 3u; ++p) {
            unsigned n = p ? 8u : 16u, step = n >> 2;
            unsigned stride = n * w.picture.width;
            auto* dst = w.plane[p] + 4u * stride + n * mx;
            for (unsigned y = 0; y < n; ++y) {
                uint8_t* dr = dst + y * stride;
                unsigned by = (y / step) << 2;
                unsigned po = plane_offset(p) + n * y;
                for (unsigned x = 0; x < n; ++x) {
                    unsigned l = mb.ref[0][by + (x / step)] < 0 ? 1u : 0u;
                    dr[x] = uint8_t(w.prediction[l][0][po + x]);
                }
            }
        }
        return;
    }

    Tiles tiles(weighted ? 15u : 7u);
    int32_t* in0 = tiles.input[0];
    int32_t* in1 = tiles.input[1];
    int32_t* in2 = tiles.input[2];
    int32_t* in3 = weighted ? tiles.input[3] : nullptr;

    if (uniform16[0] && uniform16[1]) {
        int a = mb.ref[0][0], c = mb.ref[1][0];
        unsigned l0 = a < 0 ? 1u : 0u, l1 = c < 0 ? 0u : 1u;
        bool alt0_y = ((mb.mv[l0][0].x | mb.mv[l0][0].y) & 1) != 0;
        bool alt1_y = ((mb.mv[l1][0].x | mb.mv[l1][0].y) & 1) != 0;
        const int32_t* p0_0 = w.prediction[l0][0];
        const int32_t* p0_1y = w.prediction[l0][alt0_y];
        const int32_t* p1_0 = w.prediction[l1][0];
        const int32_t* p1_1y = w.prediction[l1][alt1_y];
        for (unsigned p = 0; p < 3u; ++p) {
            unsigned start_v = p == 0 ? 0u : p == 1 ? 8u : 10u;
            unsigned end_v = p == 0 ? 8u : p == 1 ? 10u : 12u;
            const int32_t* q0_1 = p == 0 ? p0_1y : p0_0;
            const int32_t* q1_1 = p == 0 ? p1_1y : p1_0;
            Weight wt = weighted ? prediction_weight(w, a, c, p) : Weight{};
            for (unsigned v = start_v; v < end_v; ++v) {
                unsigned vo = tile_vec_off(v);
                unsigned vo12 = tile_vec_off(v + 12u);
                unsigned base_i = v << 5;
                int32_t *d0 = in0 + vo, *d0b = in0 + vo12;
                int32_t *d1 = in1 + vo, *d1b = in1 + vo12;
                int32_t *d2 = in2 + vo;
                const int32_t* res_v = w.residue + base_i;
                for (unsigned lane = 0; lane < 32u; ++lane) {
                    unsigned idx = base_i + lane;
                    unsigned l2 = lane << 1;
                    d0[l2] = p0_0[idx];
                    d0b[l2] = q0_1[idx];
                    d1[l2] = p1_0[idx];
                    d1b[l2] = q1_1[idx];
                    d2[l2] = has_res ? res_v[lane] : 0;
                }
                if (weighted) {
                    int32_t *d2b = in2 + vo12, *d3 = in3 + vo, *d3b = in3 + vo12;
                    for (unsigned lane = 0; lane < 32u; ++lane) {
                        unsigned l2 = lane << 1;
                        d2b[l2] = wt.offset;
                        d3[l2] = wt.a;
                        d3b[l2] = wt.b;
                    }
                }
            }
        }
    } else {
        for (unsigned p = 0; p < 3u; ++p) {
            unsigned n = p ? 8u : 16u, step = n >> 2;
            for (unsigned b = 0; b < 16u; ++b) {
                int a = mb.ref[0][b], c = mb.ref[1][b];
                unsigned l0 = a < 0 ? 1u : 0u, l1 = c < 0 ? 0u : 1u;
                bool alt0 = !p && ((mb.mv[l0][b].x | mb.mv[l0][b].y) & 1);
                bool alt1 = !p && ((mb.mv[l1][b].x | mb.mv[l1][b].y) & 1);
                Weight weight = weighted ? prediction_weight(w, a, c, p) : Weight{};
                unsigned origin = plane_offset(p) + step * (n * (b >> 2) + (b & 3u));
                const int32_t* s00 = w.prediction[l0][0];
                const int32_t* s01 = w.prediction[l0][alt0];
                const int32_t* s10 = w.prediction[l1][0];
                const int32_t* s11 = w.prediction[l1][alt1];
                for (unsigned y = 0; y < step; ++y) {
                    for (unsigned x = 0; x < step; ++x) {
                        unsigned i = origin + y * n + x, v = i >> 5, lane = i & 31u;
                        unsigned o0 = tile_word(v, lane);
                        unsigned o12 = tile_word(v + 12u, lane);
                        in0[o0] = s00[i];
                        in0[o12] = s01[i];
                        in1[o0] = s10[i];
                        in1[o12] = s11[i];
                        in2[o0] = has_res ? w.residue[i] : 0;
                        if (weighted) {
                            in2[o12] = weight.offset;
                            in3[o0] = weight.a;
                            in3[o12] = weight.b;
                        }
                    }
                }
            }
        }
    }

    const int32_t* out = tiles.run(w, weighted ? InterWeighted : InterDefault);
    // Unpack Y (v=0..7, 2 rows per vector)
    {
        unsigned stride = 16u * w.picture.width;
        uint8_t* dst = w.plane[0] + 4u * stride + 16u * mx;
        for (unsigned v = 0; v < 8u; ++v) {
            const int32_t* p = out + tile_vec_off(v);
            uint8_t* r0 = dst + (v << 1) * stride;
            uint8_t* r1 = r0 + stride;
            for (unsigned x = 0; x < 16u; ++x) r0[x] = uint8_t(p[x << 1]);
            for (unsigned x = 0; x < 16u; ++x) r1[x] = uint8_t(p[(16u + x) << 1]);
        }
    }
    // Unpack U (v=8..9) and V (v=10..11), 4 rows per vector
    for (unsigned pl = 1u; pl < 3u; ++pl) {
        unsigned stride = 8u * w.picture.width;
        uint8_t* dst = w.plane[pl] + 4u * stride + 8u * mx;
        unsigned base_v = pl == 1u ? 8u : 10u;
        for (unsigned dv = 0; dv < 2u; ++dv) {
            const int32_t* p = out + tile_vec_off(base_v + dv);
            for (unsigned r = 0; r < 4u; ++r) {
                uint8_t* dr = dst + ((dv << 2) + r) * stride;
                const int32_t* pr = p + (r << 4);
                for (unsigned x = 0; x < 8u; ++x) dr[x] = uint8_t(pr[x << 1]);
            }
        }
    }
    Tiles::release();
}
