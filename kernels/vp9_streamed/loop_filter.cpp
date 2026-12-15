// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

struct EdgeLane {
    uint8_t *q;
    uint8_t limit, blimit, threshold;
};

#pragma GCC push_options
#pragma GCC optimize("O2")
static __attribute__((noinline)) void filter_lanes(const EdgeLane* lanes, unsigned count, int step, unsigned kind) {
    const int reach = kind == 2 ? 8 : 4;
    const int modified = kind == 2 ? 7 : kind == 1 ? 3 : 2;
    command(0x1000 | kind);
    auto* input = produce(0);
    unsigned base_in = word(8 - reach, 0);
    unsigned w16 = word(16, 0), w17 = word(17, 0), w18 = word(18, 0);
    for (unsigned i = 0; i < count; ++i) {
        const uint8_t* src = lanes[i].q - reach * step;
        auto* pair = input + base_in + 2 * i;
        for (int j = 0; j < reach; ++j) {
            pair[0] = src[0];
            pair[1] = src[step];
            src += 2 * step;
            pair += 64;
        }
        input[w16 + 2 * i] = lanes[i].limit;
        input[w17 + 2 * i] = lanes[i].blimit;
        input[w18 + 2 * i] = lanes[i].threshold;
    }
    commit_cb(0);
    const auto* filtered = consume(25);
    int v0 = 8 - modified;
    int v_end = 8 + modified;
    unsigned w_v0 = word(unsigned(v0), 0);
    unsigned w_pair = word(unsigned(v0 + (v0 & 1)), 0);
    int v_start = v0 + (v0 & 1);
    for (unsigned i = 0; i < count; ++i) {
        uint8_t* dst = lanes[i].q - modified * step;
        int v = v0;
        if (v0 & 1) {
            *dst = uint8_t(filtered[w_v0 + 2 * i]);
            dst += step;
            v = v_start;
        }
        const auto* pair = filtered + w_pair + 2 * i;
        for (; v + 1 < v_end; v += 2) {
            dst[0] = uint8_t(pair[0]);
            dst[step] = uint8_t(pair[1]);
            dst += 2 * step;
            pair += 64;
        }
        if (v < v_end) *dst = uint8_t(*pair);
    }
    cb_pop_front(25, 1);
}
#pragma GCC pop_options

// Unified loop filter: sub=0 filters Y; sub=1 batches independent U and V planes together!
static __attribute__((noinline)) void filter_sb(FrameWork* w, unsigned sr, unsigned sc, unsigned sub, bool horizontal) {
    const auto& f = w->active->frame;
    Planes p0(w, sub ? 1 : 0);
    Planes p1(w, sub ? 2 : 0);
    const unsigned size = 64 >> sub;
    const unsigned normal_mis = horizontal ? f.mi_rows : f.mi_cols;
    const unsigned along_mis = horizontal ? f.mi_cols : f.mi_rows;
    const unsigned normal_origin = 8 * (horizontal ? sr : sc);
    const unsigned along_origin = 8 * (horizontal ? sc : sr);
    const int step = horizontal ? int(p0.stride) : 1;
    const int along_step = horizontal ? 1 : int(p0.stride);
    const unsigned sharp = f.loop_sharpness;
    const unsigned sharp_shift = (sharp > 0) + (sharp > 4);
    const unsigned step_first = sub ? 4u : 8u;
    unsigned any_level = 0, any_odd = 0;
    for (unsigned r = 0; r < 8; ++r) {
        for (unsigned c = 0; c < 8; ++c) {
            const auto& cl = w->active_filter[r][c];
            if (cl.level) {
                any_level = 1;
                if (!sub && ((horizontal ? cl.height : cl.width) < 8 || (!cl.tx && !cl.skip_inter)))
                    any_odd = 1;
            }
        }
    }
    if (!any_level) return;
    for (unsigned edge = 0; edge < size / 4; ++edge) {
        if (!sub && (edge & 1) && !any_odd) continue;
        const unsigned normal = normal_origin + (edge * 4 << sub);
        if (!normal || normal >= normal_mis * 8) continue;
        EdgeLane lanes[3][32];
        unsigned used[3] = {};
        for (unsigned first = 0; first < size; first += step_first) {
            unsigned along = along_origin + (first << sub);
            if (along >= along_mis * 8) break;
            unsigned x = horizontal ? along : normal;
            unsigned y = horizontal ? normal : along;
            unsigned col = (x >> (3 + sub)) << sub;
            unsigned row = (y >> (3 + sub)) << sub;
            const auto& cell = w->active_filter[row & 7][col & 7];
            if (!cell.level) continue;
            unsigned tx = sub ? cell.uv_tx : cell.tx;
            unsigned prediction = larger(8u << sub, horizontal ? cell.height : cell.width);
            bool block_edge = (normal & (prediction - 1)) == 0;
            bool tx_edge = (edge & ((1u << tx) - 1)) == 0;
            if (horizontal && sub && (f.mi_cols & 1) && (edge & 1) && x + 8 >= f.mi_cols * 8)
                tx_edge = false;
            if (!block_edge && !(tx_edge && !cell.skip_inter)) continue;
            unsigned kind = smaller(2, tx);
            if (!(edge & 7) && !kind) kind = 1;
            if (sub && kind == 2 && (normal >> 3) == normal_mis - 1) kind = 1;
            unsigned limit = larger(1, cell.level >> sharp_shift);
            if (sharp) limit = smaller(limit, 9 - sharp);
            uint8_t lim8 = uint8_t(limit), blim8 = uint8_t(2 * (cell.level + 2) + limit), thr8 = uint8_t(cell.level >> 4);
            unsigned run = sub ? 4u : ((along + 4u < along_mis * 8) ? 8u : 4u);
            unsigned add_cnt = sub ? 8u : run;
            if (used[kind] + add_cnt > 32) {
                filter_lanes(lanes[kind], used[kind], step, kind);
                used[kind] = 0;
            }
            uint8_t* q0 = p0.at(int(x >> sub), int(y >> sub));
            EdgeLane* dst = lanes[kind] + used[kind];
            for (unsigned j = 0; j < run; ++j)
                dst[j] = {q0 + int(j) * along_step, lim8, blim8, thr8};
            if (sub) {
                uint8_t* q1 = p1.at(int(x >> 1), int(y >> 1));
                for (unsigned j = 0; j < 4; ++j)
                    dst[4 + j] = {q1 + int(j) * along_step, lim8, blim8, thr8};
            }
            used[kind] += add_cnt;
            if (used[kind] == 32) {
                filter_lanes(lanes[kind], 32, step, kind);
                used[kind] = 0;
            }
        }
        for (unsigned kind = 0; kind < 3; ++kind)
            if (used[kind]) filter_lanes(lanes[kind], used[kind], step, kind);
    }
}
