// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

template <class Predicate>
unsigned select_blocks(Work& w, Predicate include) {
    unsigned count = 0;
    for (unsigned i = 0; i < w.record.block_count; ++i) {
        if (include(w.record.blocks[i])) w.batch[count++] = i;
    }
    return count;
}

struct Scale {
    const uint8_t* matrix;
    unsigned dc, matrix_shift;
    int fields, shift, bias;

    Scale(const ReconConfig& config, const Block& b) {
        static constexpr unsigned level[6] = {40, 45, 51, 57, 64, 72};
        unsigned log2 = b.log2, p = b.plane + ((b.flags & Inter) ? 3 : 0);
        const auto& lists = config.scaling;
        matrix = config.scaling_enabled ? lists.coeff[log2 - 2][p] : nullptr;
        dc = matrix && log2 >= 4 ? lists.dc[log2 - 4][p] : 16;
        matrix_shift = log2 > 3 ? log2 - 3 : 0;
        fields = int(level[b.qp % 6] << 8);
        shift = int(b.qp / 6) - int(log2 + 3);
        bias = shift < 0 ? 1 << (-shift - 1) : 0;
    }

    int factor(unsigned x, unsigned y, unsigned n) const {
        if (!matrix) return fields | 16;
        if (!(x | y) && matrix_shift) return fields | dc;
        unsigned step = n < 8 ? 4 : 8;
        return fields | matrix[(y >> matrix_shift) * step + (x >> matrix_shift)];
    }
};

static void scale_blocks(Work& w, unsigned count, bool skip) {
    if (!count) return;
    for (unsigned i = 0; i < count;) {
        const unsigned first = i;
        unsigned used = 0;
        Tiles packet(15);
        int32_t* in0 = packet.input[0];
        int32_t* in1 = packet.input[1];
        int32_t* in2 = packet.input[2];
        int32_t* in3 = packet.input[3];
        for (; i < count; ++i) {
            const auto& b = w.record.blocks[w.batch[i]];
            unsigned n = b.side(), area = n * n;
            if (used + area > 1024) break;
            Scale scale(w.config, b);
            const int16_t* smp = w.record.samples + b.sample;
            const int32_t sh = scale.shift, bi = scale.bias;
            if (!scale.matrix) {
                const int32_t fac = scale.fields | 16;
                for (unsigned k = 0; k < area; ++k, ++used) {
                    unsigned word = tile_word(used >> 5, used & 31);
                    in0[word] = smp[k];
                    in1[word] = fac;
                    in2[word] = sh;
                    in3[word] = bi;
                }
            } else {
                for (unsigned y = 0; y < n; ++y) {
                    for (unsigned x = 0; x < n; ++x, ++used) {
                        unsigned word = tile_word(used >> 5, used & 31);
                        in0[word] = smp[y * n + x];
                        in1[word] = scale.factor(x, y, n);
                        in2[word] = sh;
                        in3[word] = bi;
                    }
                }
            }
        }
        const int32_t* out = packet.run(w, (skip ? DequantSkip : Dequant) + bucket(used));
        used = 0;
        for (unsigned j = first; j < i; ++j) {
            const auto& b = w.record.blocks[w.batch[j]];
            int16_t* smp = w.record.samples + b.sample;
            unsigned area = b.side() * b.side();
            for (unsigned k = 0; k < area; ++k, ++used) {
                smp[k] = out[tile_word(used >> 5, used & 31)];
            }
        }
        Tiles::release();
    }
}

static void inverse4(Work& w, unsigned count, bool dst) {
    if (!count) return;
    for (unsigned first = 0; first < count; first += 32) {
        const unsigned lanes = count - first < 32 ? count - first : 32;
        Tiles packet(15);
        int32_t* in0 = packet.input[0];
        int32_t* in1 = packet.input[1];
        int32_t* in2 = packet.input[2];
        int32_t* in3 = packet.input[3];
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& b = w.record.blocks[w.batch[first + lane]];
            Scale scale(w.config, b);
            const int16_t* smp = w.record.samples + b.sample;
            const int32_t sh = scale.shift, bi = scale.bias;
            const unsigned l2 = lane << 1;
            if (!scale.matrix) {
                const int32_t fac = scale.fields | 16;
                for (unsigned k = 0; k < 16; ++k) {
                    unsigned word = ((k & ~1u) << 5) | (k & 1u) | l2;
                    in0[word] = smp[k];
                    in1[word] = fac;
                    in2[word] = sh;
                    in3[word] = bi;
                }
            } else {
                for (unsigned k = 0; k < 16; ++k) {
                    unsigned word = ((k & ~1u) << 5) | (k & 1u) | l2;
                    in0[word] = smp[k];
                    in1[word] = scale.factor(k & 3, k >> 2, 4);
                    in2[word] = sh;
                    in3[word] = bi;
                }
            }
        }
        const int32_t* out = packet.run(w, dst ? Dst4 : Dct4);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& b = w.record.blocks[w.batch[first + lane]];
            int16_t* smp = w.record.samples + b.sample;
            const unsigned l2 = lane << 1;
            for (unsigned k = 0; k < 16; ++k)
                smp[k] = out[((k & ~1u) << 5) | (k & 1u) | l2];
        }
        Tiles::release();
    }
}

static void inverse_pass(Work& w, unsigned first, unsigned count, unsigned n, unsigned op, bool vertical) {
    Tiles packet(1);
    int32_t* in0 = packet.input[0];
    for (unsigned lane = 0; lane < 32; lane += n) {
        unsigned idx = lane / n;
        const int16_t* values = idx < count ? w.record.samples + w.record.blocks[w.batch[first + idx]].sample : nullptr;
        if (values) {
            for (unsigned v = 0; v < n; ++v) {
                int32_t* d = in0 + ((v & ~1u) << 5) + (v & 1u) + (lane << 1);
                if (vertical) {
                    const int16_t* s = values + v * n;
                    for (unsigned i = 0; i < n; ++i) d[i << 1] = s[i];
                } else {
                    for (unsigned i = 0; i < n; ++i) d[i << 1] = values[i * n + v];
                }
            }
        } else {
            for (unsigned v = 0; v < n; ++v) {
                int32_t* d = in0 + ((v & ~1u) << 5) + (v & 1u) + (lane << 1);
                for (unsigned i = 0; i < n; ++i) d[i << 1] = 0;
            }
        }
    }
    const int32_t* out = packet.run(w, op);
    for (unsigned j = 0; j < count; ++j) {
        int16_t* values = w.record.samples + w.record.blocks[w.batch[first + j]].sample;
        unsigned base_l2 = (j * n) << 1;
        for (unsigned v = 0; v < n; ++v) {
            const int32_t* s = out + ((v & ~1u) << 5) + (v & 1u) + base_l2;
            if (vertical) {
                int16_t* d = values + v * n;
                for (unsigned i = 0; i < n; ++i) d[i] = s[i << 1];
            } else {
                for (unsigned i = 0; i < n; ++i) values[i * n + v] = s[i << 1];
            }
        }
    }
    Tiles::release();
}

static void residual(Work& w) {
    if (!w.record.sample_count) return;
    unsigned mask = 0;
    for (unsigned i = 0; i < w.record.block_count; ++i) {
        const auto& b = w.record.blocks[i];
        if ((b.flags & (Coded | Bypass | Raw)) != Coded) continue;
        if (b.flags & Skip) mask |= 1u;
        else if (b.log2 == 2) mask |= (b.plane == 0 && !(b.flags & Inter)) ? 8u : 4u;
        else mask |= 2u | (1u << (b.log2 + 1));
    }
    if (!mask) return;
    auto needs_scale = [](const Block& b) { return (b.flags & (Coded | Bypass | Raw)) == Coded; };
    if (mask & 1u) {
        unsigned count = select_blocks(w, [&](const Block& b) { return needs_scale(b) && (b.flags & Skip); });
        scale_blocks(w, count, true);
    }
    auto needs_transform = [&](const Block& b) { return needs_scale(b) && !(b.flags & Skip); };
    if (mask & 2u) {
        unsigned count = select_blocks(w, [&](const Block& b) { return needs_transform(b) && b.log2 > 2; });
        scale_blocks(w, count, false);
    }
    for (unsigned dst = 0; dst < 2; ++dst) {
        if (!(mask & (dst ? 8u : 4u))) continue;
        unsigned count = select_blocks(w, [&](const Block& b) {
            return needs_transform(b) && b.log2 == 2 &&
                   bool(b.plane == 0 && !(b.flags & Inter)) == dst;
        });
        inverse4(w, count, dst);
    }
    for (unsigned log2 = 3; log2 <= 5; ++log2) {
        if (!(mask & (1u << (log2 + 1)))) continue;
        unsigned count = select_blocks(w, [&](const Block& b) { return needs_transform(b) && b.log2 == log2; });
        const unsigned n = 1u << log2, capacity = 32 / n, op = Dct8 + 2 * (log2 - 3);
        for (unsigned first = 0; first < count; first += capacity) {
            unsigned used = count - first < capacity ? count - first : capacity;
            inverse_pass(w, first, used, n, op, true);
            inverse_pass(w, first, used, n, op + 1, false);
        }
    }
}
