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
    for (unsigned i = 0; i < count;) {
        const unsigned first = i;
        unsigned used = 0;
        Tiles packet(15);
        for (; i < count; ++i) {
            const auto& b = w.record.blocks[w.batch[i]];
            unsigned n = b.side(), area = n * n;
            if (used + area > 1024) break;
            Scale scale(w.config, b);
            for (unsigned y = 0; y < n; ++y) {
                for (unsigned x = 0; x < n; ++x) {
                    packet.put(used, w.record.samples[b.sample + y * n + x], scale.factor(x, y, n),
                               scale.shift, scale.bias);
                    ++used;
                }
            }
        }
        const auto* out = packet.run(w, (skip ? DequantSkip : Dequant) + bucket(used));
        used = 0;
        for (unsigned j = first; j < i; ++j) {
            const auto& b = w.record.blocks[w.batch[j]];
            for (unsigned k = 0; k < b.side() * b.side(); ++k) {
                w.record.samples[b.sample + k] = take(out, used++);
            }
        }
        Tiles::release();
    }
}

static void inverse4(Work& w, unsigned count, bool dst) {
    for (unsigned first = 0; first < count; first += 32) {
        const unsigned lanes = count - first < 32 ? count - first : 32;
        Tiles packet(15);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& b = w.record.blocks[w.batch[first + lane]];
            Scale scale(w.config, b);
            for (unsigned k = 0; k < 16; ++k) {
                packet.put(k * 32 + lane, w.record.samples[b.sample + k], scale.factor(k % 4, k / 4, 4),
                           scale.shift, scale.bias);
            }
        }
        const auto* out = packet.run(w, dst ? Dst4 : Dct4);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& b = w.record.blocks[w.batch[first + lane]];
            for (unsigned k = 0; k < 16; ++k) w.record.samples[b.sample + k] = take(out, k * 32 + lane);
        }
        Tiles::release();
    }
}

static void inverse_pass(Work& w, unsigned first, unsigned count, unsigned n, unsigned op, bool vertical) {
    Tiles packet(1);
    for (unsigned lane = 0; lane < 32; lane += n) {
        const auto* values = lane / n < count ? w.record.samples + w.record.blocks[w.batch[first + lane / n]].sample : nullptr;
        for (unsigned v = 0; v < n; ++v) {
            for (unsigned i = 0; i < n; ++i) {
                packet.at(0, v, lane + i) = values ? values[vertical ? v * n + i : i * n + v] : 0;
            }
        }
    }
    const auto* out = packet.run(w, op);
    for (unsigned j = 0; j < count; ++j) {
        auto* values = w.record.samples + w.record.blocks[w.batch[first + j]].sample;
        for (unsigned v = 0; v < n; ++v) {
            for (unsigned i = 0; i < n; ++i) {
                values[vertical ? v * n + i : i * n + v] = out[tile_word(v, j * n + i)];
            }
        }
    }
    Tiles::release();
}

static void residual(Work& w) {
    if (!w.record.sample_count) return;
    auto needs_scale = [](const Block& b) { return (b.flags & (Coded | Bypass | Raw)) == Coded; };
    unsigned count = select_blocks(w, [&](const Block& b) { return needs_scale(b) && (b.flags & Skip); });
    scale_blocks(w, count, true);
    auto needs_transform = [&](const Block& b) { return needs_scale(b) && !(b.flags & Skip); };
    count = select_blocks(w, [&](const Block& b) { return needs_transform(b) && b.log2 > 2; });
    scale_blocks(w, count, false);
    for (unsigned dst = 0; dst < 2; ++dst) {
        count = select_blocks(w, [&](const Block& b) {
            return needs_transform(b) && b.log2 == 2 &&
                   bool(b.plane == 0 && !(b.flags & Inter)) == dst;
        });
        inverse4(w, count, dst);
    }
    for (unsigned log2 = 3; log2 <= 5; ++log2) {
        count = select_blocks(w, [&](const Block& b) { return needs_transform(b) && b.log2 == log2; });
        const unsigned n = 1u << log2, capacity = 32 / n, op = Dct8 + 2 * (log2 - 3);
        for (unsigned first = 0; first < count; first += capacity) {
            unsigned used = count - first < capacity ? count - first : capacity;
            inverse_pass(w, first, used, n, op, true);
            inverse_pass(w, first, used, n, op + 1, false);
        }
    }
}
