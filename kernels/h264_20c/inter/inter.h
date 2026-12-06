#pragma once

static __attribute__((noinline)) void worker_dram_read(uint32_t base_addr, unsigned page, unsigned count, uint32_t dst) {
    auto acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_read_page(page + i, acc, dst + i * PAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();
}
static __attribute__((noinline)) void worker_dram_write(uint32_t base_addr, unsigned page, unsigned count, uint32_t src) {
    auto acc = TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(), base_addr, PAGE);
    for (unsigned i = 0; i < count; ++i)
        noc_async_write_page(page + i, acc, src + i * PAGE);
    noc_async_write_barrier();
}

struct ReferencePlane {
    Work& w;
    unsigned plane_base_page, row_pages, row_shift, width, height;

    ReferencePlane(Work& work, unsigned slot, unsigned plane) : w(work) {
        width = w.picture.width * (plane ? 8 : 16);
        height = w.picture.height * (plane ? 8 : 16);
        unsigned h_mbs = w.picture.height;
        row_pages = plane ? w.c_row_pages : w.y_row_pages;
        row_shift = plane ? 3 : 4;
        plane_base_page = slot * w.pixel_pages;
        if (plane == 1) plane_base_page += h_mbs * w.y_row_pages;
        else if (plane == 2) plane_base_page += h_mbs * (w.y_row_pages + w.c_row_pages);
    }

    const uint8_t* cached_page(unsigned page) const {
        unsigned line = (page ^ (page >> 5)) % REF_CACHE_PAGES;
        unsigned cache_address = reinterpret_cast<uint32_t>(w.cache) + PAGE * line;
        if (w.cache_page[line] != page) {
            worker_dram_read(get_arg_val<uint32_t>(W_Pixels), page, 1, cache_address);
            w.cache_page[line] = page;
        }
        return reinterpret_cast<const uint8_t*>(cache_address);
    }

    void row(int x, int y, unsigned count, uint8_t* dst) const {
        unsigned cy = unsigned(clamp(y, 0, int(height) - 1));
        unsigned mb_row = cy >> row_shift;
        unsigned in_row = cy & ((1u << row_shift) - 1);
        unsigned row_base = (plane_base_page + mb_row * row_pages) * PAGE + in_row * width;
        if (x < 0 || x + int(count) > int(width)) {
            for (unsigned k = 0; k < count; ++k) {
                unsigned at = row_base + clamp(x + int(k), 0, width - 1);
                dst[k] = cached_page(at / PAGE)[at % PAGE];
            }
            return;
        }
        unsigned at = row_base + x;
        unsigned offset = at % PAGE, available = PAGE - offset;
        unsigned first = count < available ? count : available;
        const auto* src = cached_page(at / PAGE) + offset;
        for (unsigned k = 0; k < first; ++k) dst[k] = src[k];
        if (first < count) {
            src = cached_page(at / PAGE + 1);
            for (unsigned k = first; k < count; ++k) dst[k] = src[k - first];
        }
    }

    template <unsigned N>
    void window(uint8_t (&samples)[N][N], int x, int y, unsigned size) const {
        for (unsigned j = 0; j < size; ++j) row(x, y + int(j), size, samples[j]);
    }
};

static unsigned vector_count_op(unsigned count) {
    unsigned op = 0, vectors = 1;
    while (vectors * 32 < count) {
        vectors *= 2;
        ++op;
    }
    return op;
}

template <bool Diag>
struct LumaFilter {
    static constexpr unsigned Limit = 512;
    Tiles tiles;
    int32_t* dst[Limit];
    unsigned count = 0;

    template <typename Sample>
    void add(int32_t* target, bool round, Sample sample) {
        if (!count) tiles = Tiles(Diag ? 7u : 15u);
        unsigned vector = count / 32, lane = count % 32;
        for (unsigned t = 0; t < 6; ++t)
            tiles.at(t / 2, vector + 16 * (t % 2), lane) = sample(t);
        if constexpr (!Diag) tiles.at(3, vector, lane) = round ? -1 : 0;
        dst[count++] = target;
    }

    void run(Work& w) {
        if (!count) return;
        unsigned op = (Diag ? Diagonal1 : Fir1) + vector_count_op(count);
        const auto* out = tiles.run(w, op);
        for (unsigned i = 0; i < count; ++i) *dst[i] = out[tile_word(i / 32, i % 32)];
        Tiles::release();
        count = 0;
    }

    void full(Work& w) {
        if (count != Limit) return;
        run(w);
    }
};

struct ChromaFilter {
    Tiles tiles;
    int32_t* dst[256];
    unsigned count = 0;

    void add(int32_t* target, const uint8_t* top, const uint8_t* bottom, unsigned fx, unsigned fy) {
        if (!count) tiles = Tiles(15);
        unsigned v = count / 32, lane = count % 32;
        for (unsigned t = 0; t < 4; ++t) {
            tiles.at(t, v, lane) = (t & 2 ? bottom : top)[t & 1];
            tiles.at(t, v + 16, lane) = ((t & 1) ? fx : 8 - fx) * ((t & 2) ? fy : 8 - fy);
        }
        dst[count++] = target;
    }

    void run(Work& w) {
        if (!count) return;
        const auto* out = tiles.run(w, Chroma1 + vector_count_op(count));
        for (unsigned i = 0; i < count; ++i) *dst[i] = out[tile_word(i / 32, i % 32)];
        Tiles::release();
    }
};

// These positions follow Table 8-12. Intermediate diagonal rows retain all
// six-tap precision until the vertical pass. Axial half samples round first.
static void luma_motion(Work& w, const H264Mb& mb, int mx, int my, bool diagonal) {
    LumaFilter<false> fir;
    for (unsigned l = 0; l < 2; ++l) {
        for (unsigned b = 0; b < 16; ++b) {
            int index = mb.ref[l][b];
            if (index < 0) continue;
            ReferencePlane ref(w, w.slice.reference_slot[l][index], 0);
            const H264Mv mv = mb.mv[l][b];
            unsigned fx = unsigned(mv.x) & 3, fy = unsigned(mv.y) & 3;
            unsigned bx = 4 * (b % 4), by = 4 * (b / 4);
            int x0 = mx + int(bx) + (mv.x >> 2), y0 = my + int(by) + (mv.y >> 2);
            bool j = fx && fy && (fx == 2 || fy == 2);
            bool h = fx && fy != 2;
            bool v = fy && fx != 2;
            uint8_t sample[9][9];
            if (fx || fy) ref.window(sample, x0 - 2, y0 - 2, 9);
            else ref.window(sample, x0, y0, 4);
            if (j) {
                for (unsigned y = 0; y < 9; ++y) {
                    for (unsigned x = 0; x < 4; ++x) {
                        fir.add(&w.diagonal[l][b][4 * y + x], false,
                                [&](unsigned t) { return sample[y][x + t]; });
                        fir.full(w);
                    }
                }
            }
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    unsigned pos = (by + y) * 16 + bx + x;
                    int32_t* main = &w.prediction[l][0][pos];
                    int32_t* side = &w.prediction[l][1][pos];
                    if (h) {
                        fir.add(j ? side : main, true,
                                [&](unsigned t) { return sample[y + 2 + (fy == 3)][x + t]; });
                        fir.full(w);
                    }
                    if (v) {
                        fir.add(h || j ? side : main, true,
                                [&](unsigned t) { return sample[y + t][x + 2 + (fx == 3)]; });
                        fir.full(w);
                    }
                    if (!fx && !fy) *main = sample[y][x];
                    else if ((!fx && (fy & 1)) || (!fy && (fx & 1)))
                        *side = sample[y + 2 + (fy == 3)][x + 2 + (fx == 3)];
                }
            }
        }
    }
    fir.run(w);

    if (!diagonal) return;
    LumaFilter<true> second;
    for (unsigned l = 0; l < 2; ++l) {
        for (unsigned b = 0; b < 16; ++b) {
            if (mb.ref[l][b] < 0) continue;
            const H264Mv mv = mb.mv[l][b];
            unsigned fx = unsigned(mv.x) & 3, fy = unsigned(mv.y) & 3;
            if (!(fx && fy && (fx == 2 || fy == 2))) continue;
            for (unsigned y = 0; y < 4; ++y) {
                for (unsigned x = 0; x < 4; ++x) {
                    unsigned pos = (4 * (b / 4) + y) * 16 + 4 * (b % 4) + x;
                    second.add(&w.prediction[l][0][pos], true,
                               [&](unsigned t) { return w.diagonal[l][b][4 * (y + t) + x]; });
                }
            }
        }
    }
    second.run(w);
}

static void chroma_motion(Work& w, const H264Mb& mb, int mx, int my) {
    ChromaFilter bilinear;
    for (unsigned l = 0; l < 2; ++l) {
        for (unsigned p = 1; p < 3; ++p) {
            for (unsigned b = 0; b < 16; ++b) {
                int index = mb.ref[l][b];
                if (index < 0) continue;
                const H264Mv mv = mb.mv[l][b];
                ReferencePlane ref(w, w.slice.reference_slot[l][index], p);
                unsigned fx = unsigned(mv.x) & 7, fy = unsigned(mv.y) & 7;
                unsigned bx = 2 * (b % 4), by = 2 * (b / 4);
                int x0 = mx + int(bx) + (mv.x >> 3), y0 = my + int(by) + (mv.y >> 3);
                uint8_t sample[3][3];
                ref.window(sample, x0, y0, fx || fy ? 3 : 2);
                for (int y = 0; y < 2; ++y) {
                    for (int x = 0; x < 2; ++x) {
                        unsigned pos = plane_offset(p) + (by + y) * 8 + bx + x;
                        auto* dst = &w.prediction[l][0][pos];
                        if (fx || fy) bilinear.add(dst, sample[y] + x, sample[y + 1] + x, fx, fy);
                        else *dst = sample[y][x];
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

static __attribute__((noinline)) void interpolate_inter(Work& w, const H264Mb& mb) {
    unsigned mx = w.address % w.picture.width, my = w.address / w.picture.width;
    // A P_Skip macroblock has one 16x16 predictor and no residual.
    const H264Mv skip = mb.mv[0][0];
    if (mb.kind == H264_P_SKIP && !w.slice.weighted_p && !((skip.x | skip.y) & 7)) {
        unsigned slot = w.slice.reference_slot[0][mb.ref[0][0]];
        for (unsigned p = 0; p < 3; ++p) {
            unsigned n = p ? 8 : 16, stride = n * w.picture.width;
            int x = int(n * mx) + (skip.x >> (p ? 3 : 2));
            int y = int(n * my) + (skip.y >> (p ? 3 : 2));
            auto* dst = w.plane[p] + 4 * stride + n * mx;
            const ReferencePlane ref(w, slot, p);
            for (unsigned row = 0; row < n; ++row)
                ref.row(x, y + int(row), n, dst + row * stride);
        }
        return;
    }
    bool diagonal = false, quarter = false, bipred = false;
    for (unsigned b = 0; b < 16; ++b) {
        bipred |= mb.ref[0][b] >= 0 && mb.ref[1][b] >= 0;
        for (unsigned l = 0; l < 2; ++l) {
            if (mb.ref[l][b] < 0) continue;
            const auto mv = mb.mv[l][b];
            unsigned x = unsigned(mv.x) & 3, y = unsigned(mv.y) & 3;
            diagonal |= x && y && (x == 2 || y == 2);
            quarter |= (x | y) & 1;
        }
    }
    const bool weighted = w.slice.type == H264_P ? w.slice.weighted_p :
        w.slice.weighted_b == 1 || (bipred && w.slice.weighted_b == 2);
    w.result->bipred += bipred;
    w.result->weighted += weighted;
    luma_motion(w, mb, 16 * mx, 16 * my, diagonal);
    chroma_motion(w, mb, 8 * mx, 8 * my);

    bool copy = !weighted && !bipred && !quarter && !mb.cbp && !mb.dc_mask;
    if (copy) {
        for (unsigned p = 0; p < 3; ++p) {
            unsigned n = p ? 8 : 16, step = n / 4;
            unsigned stride = n * w.picture.width;
            auto* dst = w.plane[p] + 4 * stride + n * mx;
            for (unsigned y = 0; y < n; ++y) {
                for (unsigned x = 0; x < n; ++x) {
                    unsigned b = (y / step) * 4 + x / step;
                    unsigned l = mb.ref[0][b] < 0;
                    dst[y * stride + x] = w.prediction[l][0][plane_offset(p) + n * y + x];
                }
            }
        }
        return;
    }

    Tiles tiles(weighted ? 15 : 7);
    for (unsigned p = 0; p < 3; ++p) {
        unsigned n = p ? 8 : 16, step = n / 4;
        for (unsigned b = 0; b < 16; ++b) {
            int a = mb.ref[0][b], c = mb.ref[1][b];
            unsigned l0 = a < 0, l1 = c < 0 ? 0 : 1;
            bool alt0 = !p && ((mb.mv[l0][b].x | mb.mv[l0][b].y) & 1);
            bool alt1 = !p && ((mb.mv[l1][b].x | mb.mv[l1][b].y) & 1);
            Weight weight = weighted ? prediction_weight(w, a, c, p) : Weight{};
            unsigned origin = plane_offset(p) + step * (n * (b / 4) + b % 4);
            for (unsigned y = 0; y < step; ++y) {
                for (unsigned x = 0; x < step; ++x) {
                    unsigned i = origin + y * n + x, v = i / 32, lane = i % 32;
                    tiles.at(0, v, lane) = w.prediction[l0][0][i];
                    tiles.at(0, v + 12, lane) = w.prediction[l0][alt0][i];
                    tiles.at(1, v, lane) = w.prediction[l1][0][i];
                    tiles.at(1, v + 12, lane) = w.prediction[l1][alt1][i];
                    tiles.at(2, v, lane) = w.residue[i];
                    if (weighted) {
                        tiles.at(2, v + 12, lane) = weight.offset;
                        tiles.at(3, v, lane) = weight.a;
                        tiles.at(3, v + 12, lane) = weight.b;
                    }
                }
            }
        }
    }
    const auto* out = tiles.run(w, weighted ? InterWeighted : InterDefault);
    for (unsigned p = 0; p < 3; ++p) {
        unsigned n = p ? 8 : 16, stride = n * w.picture.width;
        auto* dst = w.plane[p] + 4 * stride + n * mx;
        for (unsigned y = 0; y < n; ++y) {
            for (unsigned x = 0; x < n; ++x) {
                unsigned i = plane_offset(p) + y * n + x;
                dst[y * stride + x] = out[tile_word(i / 32, i % 32)];
            }
        }
    }
    Tiles::release();
}
