// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

// H.265 8.5.3.3.3. Tap origins are -3 for luma and -1 for 4:2:0 chroma.
static constexpr int8_t LUMA_TAPS[4][8] = {
    {0, 0, 0, 64, 0, 0, 0, 0},
    {-1, 4, -10, 58, 17, -5, 1, 0},
    {-1, 4, -11, 40, 40, -11, 4, -1},
    {0, 1, -5, 17, 58, -10, 4, -1},
};
static constexpr int8_t CHROMA_TAPS[8][8] = {
    {0, 64, 0, 0}, {-2, 58, 10, -2}, {-4, 54, 16, -2}, {-6, 46, 28, -4},
    {-4, 36, 36, -4}, {-4, 28, 46, -6}, {-2, 16, 54, -4}, {-2, 10, 58, -2},
};

static const uint8_t* reference_row(Work& w, unsigned slot, unsigned plane, unsigned x, unsigned y) {
    const auto& r = *w.result;
    unsigned shift = __builtin_ctz(r.ctb) - (plane != 0), cx = x >> shift, cy = y >> shift;
    unsigned rs = cy * r.cols + cx;
    unsigned bank = (cx & 1) + 2 * (cy & 1), key = slot * w.max_ctus + rs;
    auto* pixels = w.loop[4 + bank].pixels;
    if (w.ref_key[bank] != key) {
        read_pages<Slot>(w.slots[slot], ctu_page(w, rs), w.ctu_bytes / PAGE, pixels);
        finish_reads(w);
        w.ref_key[bank] = key;
    }
    return plane_sample(pixels, w.result->ctb, plane, x, y);
}

static void reference_window(Work& w, unsigned slot, unsigned plane, int x0, int y0,
                             unsigned width, unsigned height, uint8_t* out_buf = nullptr,
                             unsigned out_stride = 0) {
    const auto& r = *w.result;
    unsigned n = r.ctb >> (plane != 0);
    int right = int(r.width >> (plane != 0)) - 1;
    int bottom = int(r.height >> (plane != 0)) - 1;
    uint8_t* base = out_buf ? out_buf : w.input_samples;
    unsigned stride = out_buf ? out_stride : width;
    for (unsigned y = 0; y < height; ++y) {
        unsigned sy = clip3(y0 + int(y), 0, bottom);
        auto* row = base + stride * y;
        unsigned i = 0;
        while (i < width) {
            int sx = x0 + int(i);
            const auto* ptr = reference_row(w, slot, plane, clip3(sx, 0, right), sy);
            if (sx < 0) {
                unsigned count = smaller(width - i, unsigned(-sx));
                uint8_t v = *ptr;
                for (unsigned k = 0; k < count; ++k) row[i++] = v;
            } else if (sx > right) {
                uint8_t v = *ptr;
                while (i < width) row[i++] = v;
            } else {
                unsigned count = smaller(width - i, smaller(n - (sx & (n - 1)), unsigned(right - sx + 1)));
                auto* dst = row + i;
                unsigned k = 0;
                if ((((uintptr_t)dst | (uintptr_t)ptr) & 3u) == 0) {
                    auto* dw = reinterpret_cast<uint32_t*>(dst);
                    const auto* sw = reinterpret_cast<const uint32_t*>(ptr);
                    unsigned words = count >> 2;
                    for (unsigned widx = 0; widx < words; ++widx) dw[widx] = sw[widx];
                    k = words << 2;
                }
                for (; k < count; ++k) dst[k] = ptr[k];
                i += count;
            }
        }
    }
}

template <class Source, class Target>
static void fir_pass(Work& w, const Source* source, unsigned stride, unsigned step,
                     unsigned width, unsigned height, unsigned taps, const int8_t* coeff,
                     Target* target, bool second) {
    const bool is4 = taps == 4;
    const unsigned mask = is4 ? 5u : 7u;
    const unsigned op_base = (is4 ? Fir4 : Fir) + (second ? 4u : 0u);
    const unsigned s1 = step, s2 = 2 * step, s3 = 3 * step;
    const unsigned s4 = 4 * step, s5 = 5 * step, s6 = 6 * step, s7 = 7 * step;
    unsigned row = 0, col = 0;
    const unsigned total = width * height;
    for (unsigned first = 0; first < total; first += 256) {
        unsigned used = smaller(256, total - first), b = bucket(used);
        unsigned vectors = 1u << b;
        const unsigned o1 = vectors == 1 ? 1u : (vectors << 5);
        const unsigned o2 = vectors == 1 ? 64u : (vectors << 6);
        const unsigned o3 = vectors == 1 ? 65u : (3u * (vectors << 5));
        Tiles packet(mask);
        int32_t* in0 = packet.input[0];
        int32_t* in2 = packet.input[2];
        for (unsigned t = 0; t < taps; ++t) {
            int32_t cv = coeff[t];
            int32_t* cptr = in2 + ((t & ~1u) << 5) + (t & 1u);
            for (unsigned lane = 0; lane < 32; ++lane) cptr[lane << 1] = cv;
        }
        if (is4) {
            for (unsigned j = 0; j < used; ++j) {
                unsigned base = tile_word(j >> 5, j & 31);
                const Source* origin = source + row * stride + col;
                if (++col == width) { col = 0; ++row; }
                in0[base] = origin[0];
                in0[base + o1] = origin[s1];
                in0[base + o2] = origin[s2];
                in0[base + o3] = origin[s3];
            }
        } else {
            int32_t* in1 = packet.input[1];
            for (unsigned j = 0; j < used; ++j) {
                unsigned base = tile_word(j >> 5, j & 31);
                const Source* origin = source + row * stride + col;
                if (++col == width) { col = 0; ++row; }
                in0[base] = origin[0];
                in0[base + o1] = origin[s1];
                in0[base + o2] = origin[s2];
                in0[base + o3] = origin[s3];
                in1[base] = origin[s4];
                in1[base + o1] = origin[s5];
                in1[base + o2] = origin[s6];
                in1[base + o3] = origin[s7];
            }
        }
        const int32_t* out = packet.run(w, op_base + b);
        Target* dst = target + first;
        for (unsigned v = 0; v < vectors; ++v) {
            unsigned rem = used - (v << 5);
            unsigned lanes = rem < 32 ? rem : 32;
            const int32_t* optr = out + ((v & ~1u) << 5) + (v & 1u);
            Target* dptr = dst + (v << 5);
            for (unsigned lane = 0; lane < lanes; ++lane) dptr[lane] = optr[lane << 1];
            if (rem <= 32) break;
        }
        Tiles::release();
    }
}

static void interpolate_ref(Work& w, const HevcPu& pu, unsigned p, unsigned list,
                            unsigned width, unsigned height) {
    unsigned decim = p != 0, frac_bits = 2 + decim, mask = (1u << frac_bits) - 1;
    int mx = pu.motion.x[list], my = pu.motion.y[list];
    unsigned dx = mx & mask, dy = my & mask;
    unsigned taps = p ? 4 : 8, before = p ? 1 : 3;
    unsigned sw = width + (dx ? taps - 1 : 0), sh = height + (dy ? taps - 1 : 0);
    int x = int(pu.x >> decim) + (mx >> frac_bits) - (dx ? int(before) : 0);
    int y = int(pu.y >> decim) + (my >> frac_bits) - (dy ? int(before) : 0);
    reference_window(w, w.record.ref_slot[list][pu.ref[list]], p, x, y, sw, sh);
    const auto* coeff = p ? CHROMA_TAPS : LUMA_TAPS;
    auto* out = w.pred[list];
    if (dx && dy) {
        fir_pass(w, w.input_samples, sw, 1, width, sh, taps, coeff[dx], w.intermediate, false);
        fir_pass(w, w.intermediate, width, width, width, height, taps, coeff[dy], out, true);
    } else if (dx || dy) {
        fir_pass(w, w.input_samples, sw, dx ? 1 : sw, width, height, taps, coeff[dx | dy], out, false);
    } else {
        const unsigned count = width * height;
        const uint8_t* src = w.input_samples;
        for (unsigned i = 0; i < count; ++i) out[i] = src[i];
    }
}

static void predict_pu(Work& w, const HevcPu& pu, bool weighted) {
    bool bi = pu.motion.used == 3;
    unsigned first_list = pu.motion.used == 2;
    const auto& s = w.record;
    for (unsigned p = 0; p < 3; ++p) {
        unsigned sub = p != 0, width = pu.width >> sub, height = pu.height >> sub;
        unsigned stride = w.result->ctb >> sub, mask = (4u << sub) - 1;
        unsigned x = pu.x >> sub, y = pu.y >> sub;
        auto* dst = plane_sample(w.current, w.result->ctb, p, x, y);
        unsigned shift[2];
        for (unsigned l = first_list; l < (bi ? 2u : first_list + 1); ++l)
            shift[l] = ((pu.motion.x[l] | pu.motion.y[l]) & mask) ? 0 : 6;
        if (!bi && !weighted && shift[first_list]) {
            unsigned slot = w.record.ref_slot[first_list][pu.ref[first_list]];
            reference_window(w, slot, p, int(x) + (pu.motion.x[first_list] >> (2 + sub)),
                             int(y) + (pu.motion.y[first_list] >> (2 + sub)), width, height, dst, stride);
            continue;
        }
        for (unsigned l = first_list; l < (bi ? 2u : first_list + 1); ++l)
            interpolate_ref(w, pu, p, l, width, height);
        const auto& a = s.weight[first_list][pu.ref[first_list]];
        const auto& b = s.weight[1][bi ? pu.ref[1] : 0];
        unsigned denom = 6 + (weighted ? s.denom[sub] : 0), round = denom + bi;
        int bias = 1 << (denom - 1), offset = 0;
        if (bi) bias = weighted ? (a.offset[p] + b.offset[p] + 1) * (1 << denom) : 1 << denom;
        else if (weighted) offset = a.offset[p];
        unsigned out_row = 0, out_col = 0;
        const int32_t* p0 = w.pred[first_list];
        const int32_t* p1 = w.pred[1];
        for (unsigned base = 0; base < width * height; base += 1024) {
            unsigned count = smaller(1024, width * height - base);
            Tiles packet(7);
            int32_t* in0 = packet.input[0];
            int32_t* in1 = packet.input[1];
            int32_t* in2 = packet.input[2];
            int32_t c0 = shift[first_list], c1 = bi ? shift[1] : 0;
            int32_t c5 = weighted ? a.weight[p] : 0, c6 = (weighted && bi) ? b.weight[p] : 0;
            for (unsigned lane = 0; lane < 32; ++lane) {
                unsigned l2 = lane << 1;
                in2[0 + l2] = c0;
                in2[1 + l2] = c1;
                in2[64 + l2] = bias;
                in2[65 + l2] = -int(round);
                in2[128 + l2] = offset;
                if (weighted) {
                    in2[129 + l2] = c5;
                    in2[192 + l2] = c6;
                }
            }
            unsigned vecs = (count + 31) >> 5;
            for (unsigned v = 0; v < vecs; ++v) {
                unsigned rem = count - (v << 5);
                unsigned lanes = rem < 32 ? rem : 32;
                unsigned off = ((v & ~1u) << 5) + (v & 1u);
                int32_t* d0 = in0 + off;
                int32_t* d1 = in1 + off;
                const int32_t* s0 = p0 + base + (v << 5);
                if (bi) {
                    const int32_t* s1 = p1 + base + (v << 5);
                    for (unsigned lane = 0; lane < lanes; ++lane) {
                        d0[lane << 1] = s0[lane];
                        d1[lane << 1] = s1[lane];
                    }
                } else {
                    for (unsigned lane = 0; lane < lanes; ++lane) {
                        d0[lane << 1] = s0[lane];
                        d1[lane << 1] = 0;
                    }
                }
            }
            const int32_t* out = packet.run(w, (weighted ? Weight : Average) + bucket(count));
            for (unsigned v = 0; v < vecs; ++v) {
                unsigned rem = count - (v << 5);
                unsigned lanes = rem < 32 ? rem : 32;
                const int32_t* optr = out + ((v & ~1u) << 5) + (v & 1u);
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    dst[out_row * stride + out_col] = optr[lane << 1];
                    if (++out_col == width) {
                        out_col = 0;
                        ++out_row;
                    }
                }
            }
            Tiles::release();
        }
    }
}

static void inter(Work& w) {
    if (!w.record.pu_count) return;
    const auto& s = w.record;
    bool weighted = s.weighted;
    for (unsigned i = 0; i < w.record.pu_count; ++i) predict_pu(w, w.record.pus[i], weighted);
    if (!w.record.sample_count) return;
    unsigned count = select_blocks(w, [](const Block& b) {
        return (b.flags & (Inter | Coded)) == (Inter | Coded);
    });
    for (unsigned i = 0; i < count;) {
        unsigned first = i, used = 0;
        Tiles packet(3);
        for (; i < count; ++i) {
            const auto& b = w.record.blocks[w.batch[i]];
            unsigned n = b.side(), stride = w.result->ctb >> (b.plane != 0);
            if (used + n * n > 1024) break;
            const auto* dst = block_pixels(w, b);
            for (unsigned y = 0; y < n; ++y) {
                for (unsigned x = 0; x < n; ++x, ++used) {
                    packet.at(0, used >> 5, used & 31) = dst[y * stride + x];
                    packet.at(1, used >> 5, used & 31) = w.record.samples[b.sample + y * n + x];
                }
            }
        }
        const auto* out = packet.run(w, AddResidual + bucket(used));
        used = 0;
        for (unsigned j = first; j < i; ++j) {
            const auto& b = w.record.blocks[w.batch[j]];
            unsigned n = b.side(), stride = w.result->ctb >> (b.plane != 0);
            auto* dst = block_pixels(w, b);
            for (unsigned y = 0; y < n; ++y)
                for (unsigned x = 0; x < n; ++x) dst[y * stride + x] = take(out, used++);
        }
        Tiles::release();
    }
}
