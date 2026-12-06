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
                             unsigned width, unsigned height) {
    const auto& r = *w.result;
    unsigned n = w.result->ctb >> (plane != 0);
    int right = (r.width >> (plane != 0)) - 1;
    int bottom = (r.height >> (plane != 0)) - 1;
    for (unsigned y = 0; y < height; ++y) {
        unsigned sy = clip3(y0 + int(y), 0, bottom);
        auto* row = w.input_samples + width * y;
        unsigned i = 0;
        while (i < width) {
            int sx = x0 + int(i);
            const auto* ptr = reference_row(w, slot, plane, clip3(sx, 0, right), sy);
            if (sx < 0) {
                unsigned count = smaller(width - i, -sx);
                for (unsigned k = 0; k < count; ++k) row[i++] = *ptr;
            } else if (sx > right) {
                while (i < width) row[i++] = *ptr;
            } else {
                unsigned count = smaller(width - i, smaller(n - (sx & (n - 1)), right - sx + 1));
                for (unsigned k = 0; k < count; ++k) row[i++] = ptr[k];
            }
        }
    }
}

template <class Source, class Target>
static void fir_pass(Work& w, const Source* source, unsigned stride, unsigned step,
                     unsigned width, unsigned height, unsigned taps, const int8_t* coeff,
                     Target* target, bool second) {
    unsigned row = 0, col = 0;
    for (unsigned first = 0; first < width * height; first += 256) {
        unsigned used = smaller(256, width * height - first), b = bucket(used);
        unsigned vectors = 1u << b;
        Tiles packet(7);
        for (unsigned t = 0; t < 8; ++t) {
            for (unsigned lane = 0; lane < 32; ++lane) packet.at(2, t, lane) = coeff[t];
        }
        for (unsigned j = 0; j < used; ++j) {
            unsigned v = j >> 5, lane = j & 31;
            const auto* origin = source + row * stride + col;
            if (++col == width) {
                col = 0;
                ++row;
            }
            for (unsigned t = 0; t < taps; ++t)
                packet.at(t >> 2, (t & 3) * vectors + v, lane) = origin[t * step];
            for (unsigned t = taps; t < 8; ++t)
                packet.at(t >> 2, (t & 3) * vectors + v, lane) = 0;
        }
        const auto* out = packet.run(w, Fir + 4 * second + b);
        for (unsigned j = 0; j < used; ++j) target[first + j] = take(out, j);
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
        for (unsigned i = 0; i < width * height; ++i) out[i] = w.input_samples[i];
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
                             int(y) + (pu.motion.y[first_list] >> (2 + sub)), width, height);
            for (unsigned row = 0; row < height; ++row)
                for (unsigned col = 0; col < width; ++col)
                    dst[row * stride + col] = w.input_samples[row * width + col];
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
        for (unsigned base = 0; base < width * height; base += 1024) {
            unsigned count = smaller(1024, width * height - base);
            Tiles packet(7);
            for (unsigned lane = 0; lane < 32; ++lane) {
                packet.at(2, 0, lane) = shift[first_list];
                packet.at(2, 1, lane) = bi ? shift[1] : 0;
                packet.at(2, 2, lane) = bias;
                packet.at(2, 3, lane) = -int(round);
                packet.at(2, 4, lane) = offset;
                if (weighted) {
                    packet.at(2, 5, lane) = a.weight[p];
                    packet.at(2, 6, lane) = bi ? b.weight[p] : 0;
                }
            }
            for (unsigned j = 0; j < count; ++j) {
                unsigned word = tile_word(j >> 5, j & 31);
                packet.input[0][word] = w.pred[first_list][base + j];
                packet.input[1][word] = bi ? w.pred[1][base + j] : 0;
            }
            const auto* out = packet.run(w, (weighted ? Weight : Average) + bucket(count));
            for (unsigned j = 0; j < count; ++j) {
                dst[out_row * stride + out_col] = take(out, j);
                if (++out_col == width) {
                    out_col = 0;
                    ++out_row;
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
