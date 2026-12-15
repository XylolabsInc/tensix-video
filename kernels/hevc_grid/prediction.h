// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static const uint8_t* sample(Work& w, unsigned p, unsigned x, unsigned y) {
    const auto& r = *w.result;
    unsigned log2 = __builtin_ctz(r.ctb) - (p != 0);
    unsigned cx = x >> log2, cy = y >> log2, rs = cy * r.cols + cx;
    uint8_t* pixels = w.current;
    if (rs != w.rs) {
        unsigned bank = cy == w.rs / r.cols ? 0 : 2 + cx - (w.rs % r.cols);
        pixels = w.loop[bank].pixels;
        if (w.intra_key[bank] != rs) {
            read_pages<Scratch>(w.scratch_address, RAW + ctu_page(w, rs), w.ctu_bytes / PAGE, pixels);
            finish_reads(w);
            w.intra_key[bank] = rs;
        }
    }
    return plane_sample(pixels, r.ctb, p, x, y);
}

static uint8_t* block_pixels(Work& w, const Block& b) {
    unsigned n = w.result->ctb >> (b.plane != 0);
    return w.current + plane_offset(w.result->ctb, b.plane) +
           (b.y & (n - 1)) * n + (b.x & (n - 1));
}

static void gather(Work& w, Block& b) {
    auto* refs = w.refs + b.refs;
    const unsigned span = 2 * b.side(), stride = w.result->ctb >> (b.plane != 0);
    // Walk bottom-left to top-right. Prefix holes get the first present
    // sample, then each internal or trailing hole gets its predecessor.
    unsigned filled = 0;
    uint8_t previous = 128;
    auto append = [&](const uint8_t* src, int step, unsigned count) {
        for (unsigned k = 0; k < count; ++k) {
            if (src) previous = src[int(k) * step];
            refs[filled++] = previous;
        }
    };
    unsigned first = 4 * (span / 4 - 1);
    while (first && !(b.left & (1u << (first / 4)))) first -= 4;
    if (b.left & (1u << (first / 4))) {
        previous = *sample(w, b.plane, b.x - 1, b.y + first + 3);
    } else if (b.corner) {
        previous = *sample(w, b.plane, b.x - 1, b.y - 1);
    } else if (b.top) {
        first = 0;
        while (!(b.top & (1u << (first / 4)))) first += 4;
        previous = *sample(w, b.plane, b.x + first, b.y - 1);
    }
    for (unsigned i = span; i; i -= 4) {
        const auto* src = b.left & (1u << (i / 4 - 1)) ?
            sample(w, b.plane, b.x - 1, b.y + i - 1) : nullptr;
        append(src, -int(stride), 4);
    }
    append(b.corner ? sample(w, b.plane, b.x - 1, b.y - 1) : nullptr, 0, 1);
    for (unsigned i = 0; i < span; i += 4) {
        const auto* src = b.top & (1u << (i / 4)) ?
            sample(w, b.plane, b.x + i, b.y - 1) : nullptr;
        append(src, 1, 4);
    }
    int dh = int(b.mode) - 10, dv = int(b.mode) - 26;
    dh = dh < 0 ? -dh : dh;
    dv = dv < 0 ? -dv : dv;
    const int distance = dh < dv ? dh : dv;
    constexpr int threshold[] = {0, 7, 1, 0};
    if (!b.plane && b.mode != 1 && b.log2 > 2 && distance > threshold[b.log2 - 2]) {
        b.filter = Weak;
    }
}

static const uint8_t* reference_center(const Work& w, const Block& b) {
    return (b.filter ? w.filtered : w.refs) + b.refs + 2 * b.side();
}

static void choose_strong(Work& w, unsigned level) {
    if (!w.config.smooth) return;
    unsigned count = select_blocks(w, [&](const Block& b) {
        return b.level == level && b.log2 == 5 && b.filter == Weak;
    });
    for (unsigned i = 0; i < count; i += 32) {
        unsigned lanes = count - i < 32 ? count - i : 32;
        Tiles packet(7);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto* center = w.refs + w.record.blocks[w.batch[i + lane]].refs + 64;
            packet.at(0, 0, lane) = center[0];
            packet.at(1, 0, lane) = center[-64];
            packet.at(1, 1, lane) = center[-32];
            packet.at(2, 0, lane) = center[64];
            packet.at(2, 1, lane) = center[32];
        }
        const auto* out = packet.run(w, SmoothTest);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            if (out[tile_word(0, lane)]) w.record.blocks[w.batch[i + lane]].filter = Strong;
        }
        Tiles::release();
    }
}

static void filter_refs(Work& w, unsigned level, unsigned filter) {
    unsigned count = select_blocks(w, [&](const Block& b) { return b.level == level && b.filter == filter; });
    if (filter == Weak) w.result->weak += count;
    else w.result->strong += count;
    for (unsigned i = 0; i < count;) {
        const unsigned first = i;
        unsigned used = 0;
        Tiles packet(7);
        for (; i < count; ++i) {
            const auto& b = w.record.blocks[w.batch[i]];
            unsigned middle = 2 * b.side(), len = 2 * middle + 1;
            if (used + len > 1024) break;
            const auto* ref = w.refs + b.refs;
            for (unsigned k = 0; k < len; ++k) {
                unsigned word = tile_word(used >> 5, used & 31);
                if (filter == Strong) {
                    packet.input[0][word] = ref[middle];
                    packet.input[1][word] = ref[k < middle ? 0 : 2 * middle];
                    packet.input[2][word] = k < middle ? middle - k : k - middle;
                } else {
                    packet.input[0][word] = ref[k];
                    packet.input[1][word] = ref[k && k + 1 < len ? k - 1 : k];
                    packet.input[2][word] = ref[k && k + 1 < len ? k + 1 : k];
                }
                ++used;
            }
        }
        const auto* out = packet.run(w, (filter == Weak ? RefWeak : RefStrong) + bucket(used));
        used = 0;
        for (unsigned j = first; j < i; ++j) {
            const auto& b = w.record.blocks[w.batch[j]];
            for (unsigned k = 0; k < 4 * b.side() + 1; ++k) {
                w.filtered[b.refs + k] = take(out, used++);
            }
        }
        Tiles::release();
    }
}

static void dc_averages(Work& w, unsigned level, unsigned log2) {
    unsigned count = select_blocks(w, [&](const Block& b) {
        return b.level == level && b.log2 == log2 && !(b.flags & (Raw | Inter)) && b.mode == 1;
    });
    unsigned n = 1u << log2;
    for (unsigned i = 0; i < count; i += 32) {
        unsigned lanes = count - i < 32 ? count - i : 32;
        Tiles packet(3);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto* center = reference_center(w, w.record.blocks[w.batch[i + lane]]);
            for (unsigned v = 0; v < n; ++v) {
                packet.at(0, v, lane) = center[v + 1];
                packet.at(1, v, lane) = center[-int(v) - 1];
            }
        }
        const auto* out = packet.run(w, DcAverage + log2 - 2);
        for (unsigned lane = 0; lane < lanes; ++lane) w.record.blocks[w.batch[i + lane]].dc = out[tile_word(0, lane)];
        Tiles::release();
    }
}

static void planar_blocks(Work& w, unsigned level, unsigned log2) {
    unsigned n = 1u << log2, capacity = 32 / n;
    unsigned count = select_blocks(w, [&](const Block& b) {
        return b.level == level && b.log2 == log2 && !(b.flags & (Raw | Inter)) && b.mode == 0;
    });
    for (unsigned i = 0; i < count; i += capacity) {
        unsigned blocks = count - i < capacity ? count - i : capacity;
        Tiles packet(15);
        int32_t* in0 = packet.input[0];
        int32_t* in1 = packet.input[1];
        int32_t* in2 = packet.input[2];
        int32_t* in3 = packet.input[3];
        for (unsigned j = 0; j < blocks; ++j) {
            const auto& b = w.record.blocks[w.batch[i + j]];
            const auto* center = reference_center(w, b);
            const bool coded = (b.flags & Coded) != 0;
            const int16_t* smp = w.record.samples + b.sample;
            const int32_t tr = center[n + 1], bl = center[-int(n) - 1];
            for (unsigned x = 0; x < n; ++x) {
                unsigned l2 = (j * n + x) << 1;
                in0[l2] = center[x + 1];
                in2[0 + l2] = tr;
                in2[1 + l2] = bl;
                in2[64 + l2] = int32_t(x + 1);
                if (coded) {
                    for (unsigned y = 0; y < n; ++y) {
                        unsigned word = ((y & ~1u) << 5) | (y & 1u) | l2;
                        in1[word] = center[-int(y) - 1];
                        in3[word] = smp[y * n + x];
                    }
                } else {
                    for (unsigned y = 0; y < n; ++y) {
                        unsigned word = ((y & ~1u) << 5) | (y & 1u) | l2;
                        in1[word] = center[-int(y) - 1];
                        in3[word] = 0;
                    }
                }
            }
        }
        const int32_t* out = packet.run(w, Planar + log2 - 2);
        for (unsigned j = 0; j < blocks; ++j) {
            const auto& b = w.record.blocks[w.batch[i + j]];
            auto* pixels = block_pixels(w, b);
            unsigned stride = w.result->ctb >> (b.plane != 0);
            unsigned base_l2 = (j * n) << 1;
            for (unsigned y = 0; y < n; ++y) {
                const int32_t* s = out + ((y & ~1u) << 5) + (y & 1u) + base_l2;
                uint8_t* d = pixels + y * stride;
                for (unsigned x = 0; x < n; ++x) d[x] = s[x << 1];
            }
        }
        Tiles::release();
    }
}

static Op prediction_op(const Block& b) {
    if (b.flags & Raw) return Pcm;
    if (b.mode == 0) return Planar;
    if (b.mode == 1) return DcRecon;
    if (!b.plane && b.log2 < 5 && (b.mode == 10 || b.mode == 26)) return Axis;
    return Angular;
}

template <Op op>
static void stage_prediction(Work& w, const Block& b, Tiles& packet, unsigned start) {
    const unsigned n = b.side();
    const auto* values = w.record.samples + b.sample;
    if constexpr (op == Pcm) {
        unsigned shift = 8 - w.config.pcm_depth[b.plane != 0];
        for (unsigned k = 0; k < n * n; ++k) {
            unsigned i = start + k, word = tile_word(i >> 5, i & 31);
            packet.input[0][word] = values[k];
            packet.input[1][word] = shift;
        }
        return;
    }
    const auto* center = reference_center(w, b);
    const bool vertical = b.mode >= 18;
    const bool boundary = !b.plane && b.log2 < 5;
    uint8_t main_storage[97];
    auto* main = main_storage + 32;
    int angle = 0;
    if constexpr (op == Angular) {
        constexpr int angles[33] = {32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17,
                                    -21, -26, -32, -26, -21, -17, -13, -9, -5, -2, 0,
                                    2, 5, 9, 13, 17, 21, 26, 32};
        constexpr int inverse[15] = {-4096, -1638, -910, -630, -482, -390, -315, -256,
                                     -315, -390, -482, -630, -910, -1638, -4096};
        const int direction = vertical ? 1 : -1;
        for (unsigned i = 0; i <= 2 * n; ++i) main[i] = center[int(i) * direction];
        angle = angles[b.mode - 2];
        if (angle < 0) {
            const int inv = inverse[b.mode - 11];
            int low = (int(n) * angle) >> 5;
            for (int i = -1; i > low; --i) main[i] = center[-direction * ((i * inv + 128) >> 8)];
        }
    }
    int32_t* in0 = packet.input[0];
    int32_t* in1 = packet.input[1];
    int32_t* in2 = packet.input[2];
    int32_t* in3 = packet.input[3];
    const bool coded = (b.flags & Coded) != 0;
    unsigned idx = start;
    for (unsigned y = 0; y < n; ++y) {
        for (unsigned x = 0; x < n; ++x, ++idx) {
            unsigned k = y * n + x;
            int a, b_sample, c;
            if constexpr (op == Angular) {
                int delta = int((vertical ? y : x) + 1) * angle;
                int index = int(vertical ? x : y) + (delta >> 5) + 1;
                c = delta & 31;
                a = main[index];
                b_sample = c ? main[index + 1] : a;
            } else if constexpr (op == Axis) {
                a = vertical ? center[x + 1] : center[-int(y) - 1];
                bool edge = vertical ? x == 0 : y == 0;
                c = center[0];
                b_sample = edge ? (vertical ? center[-int(y) - 1] : center[x + 1]) : c;
            } else {
                a = b.dc;
                b_sample = boundary && x == 0 ? center[-int(y) - 1] : a;
                c = boundary && y == 0 ? center[x + 1] : a;
            }
            unsigned word = tile_word(idx >> 5, idx & 31);
            in0[word] = a;
            in1[word] = b_sample;
            in2[word] = c;
            in3[word] = coded ? values[k] : 0;
        }
    }
}

template <Op op>
static void flat_prediction(Work& w, unsigned level) {
    unsigned count = select_blocks(w, [&](const Block& b) {
        return b.level == level && !(b.flags & Inter) && prediction_op(b) == op;
    });
    for (unsigned i = 0; i < count;) {
        const unsigned first = i;
        unsigned used = 0;
        Tiles packet(op == Pcm ? 3 : 15);
        for (; i < count; ++i) {
            const auto& b = w.record.blocks[w.batch[i]];
            unsigned area = b.side() * b.side();
            if (used + area > 1024) break;
            stage_prediction<op>(w, b, packet, used);
            used += area;
        }
        const int32_t* out = packet.run(w, op + bucket(used));
        used = 0;
        for (unsigned j = first; j < i; ++j) {
            const auto& b = w.record.blocks[w.batch[j]];
            auto* pixels = block_pixels(w, b);
            unsigned n = b.side(), stride = w.result->ctb >> (b.plane != 0);
            for (unsigned y = 0; y < n; ++y) {
                uint8_t* d = pixels + y * stride;
                for (unsigned x = 0; x < n; ++x, ++used)
                    d[x] = out[tile_word(used >> 5, used & 31)];
            }
        }
        Tiles::release();
    }
}

static void predict(Work& w) {
    for (unsigned level = 0; level <= w.record.last_level; ++level) {
        unsigned lmask = 0;
        for (unsigned i = 0; i < w.record.block_count; ++i) {
            auto& b = w.record.blocks[i];
            if (b.level != level || (b.flags & Inter)) continue;
            if (b.flags & Raw) {
                lmask |= 1u << 15;
                continue;
            }
            gather(w, b);
            if (b.filter == Weak) {
                lmask |= 2u;
                if (b.log2 == 5) lmask |= 1u;
            }
            Op op = prediction_op(b);
            if (op == Planar) lmask |= 1u << (8 + b.log2 - 2);
            else if (op == DcRecon) lmask |= (1u << (4 + b.log2 - 2)) | (1u << 14);
            else if (op == Axis) lmask |= 1u << 13;
            else lmask |= 1u << 12;
        }
        if (!lmask) continue;
        if (lmask & 1u) choose_strong(w, level);
        if (lmask & 2u) {
            filter_refs(w, level, Weak);
            if (lmask & 1u) filter_refs(w, level, Strong);
        }
        for (unsigned log2 = 2; log2 <= 5; ++log2) {
            if (lmask & (1u << (4 + log2 - 2))) dc_averages(w, level, log2);
            if (lmask & (1u << (8 + log2 - 2))) planar_blocks(w, level, log2);
        }
        if (lmask & (1u << 12)) flat_prediction<Angular>(w, level);
        if (lmask & (1u << 13)) flat_prediction<Axis>(w, level);
        if (lmask & (1u << 14)) flat_prediction<DcRecon>(w, level);
        if (lmask & (1u << 15)) flat_prediction<Pcm>(w, level);
    }
}
