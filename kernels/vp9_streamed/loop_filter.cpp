struct EdgeLane {
    uint8_t *q;
    uint8_t limit, blimit, threshold;
};

static void filter_lanes(const EdgeLane* lanes, unsigned count, int step, unsigned kind) {
    const int reach = kind == 2 ? 8 : 4;
    const int modified = kind == 2 ? 7 : kind == 1 ? 3 : 2;
    command(0x1000 | kind);
    auto* input = produce(0);
    for (unsigned i = 0; i < count; ++i) {
        const uint8_t* src = lanes[i].q - reach*step;
        auto* pair = input + word(8-reach,i);
        for (int j = 0; j < reach; ++j) {
            pair[0] = src[0];
            pair[1] = src[step];
            src += 2*step;
            pair += 64;
        }
        input[word(16,i)] = lanes[i].limit;
        input[word(17,i)] = lanes[i].blimit;
        input[word(18,i)] = lanes[i].threshold;
    }
    cb_push_back(0, 1);
    const auto* filtered = consume(25);
    for (unsigned i = 0; i < count; ++i) {
        uint8_t* dst = lanes[i].q - modified*step;
        int v = 8-modified;
        if (v & 1) {
            *dst = filtered[word(v++,i)];
            dst += step;
        }
        const auto* pair = filtered + word(v,i);
        for (; v+1 < 8+modified; v += 2) {
            dst[0] = pair[0];
            dst[step] = pair[1];
            dst += 2*step;
            pair += 64;
        }
        if (v < 8+modified) *dst = *pair;
    }
    cb_pop_front(25, 1);
}

static void filter_sb(FrameWork* w, unsigned sr, unsigned sc, unsigned plane, bool horizontal) {
    const auto& f = w->active->frame;
    Planes p(w, plane);
    const unsigned sub = plane != 0, size = 64 >> sub;
    const unsigned normal_mis = horizontal ? f.mi_rows : f.mi_cols;
    const unsigned along_mis = horizontal ? f.mi_cols : f.mi_rows;
    const unsigned normal_origin = 8 * (horizontal ? sr : sc);
    const unsigned along_origin = 8 * (horizontal ? sc : sr);
    const int step = horizontal ? int(p.stride) : 1;
    const unsigned sharp = f.loop_sharpness;
    for (unsigned edge = 0; edge < size/4; ++edge) {
        const unsigned normal = normal_origin + (edge * 4 << sub);
        if (!normal || normal >= normal_mis*8) continue;
        EdgeLane lanes[3][32];
        unsigned used[3] = {};
        for (unsigned first = 0; first < size; first += 4) {
            unsigned along = along_origin + (first << sub);
            if (along >= along_mis*8) break;
            unsigned x = horizontal ? along : normal;
            unsigned y = horizontal ? normal : along;
            unsigned col = (x >> (3+sub)) << sub;
            unsigned row = (y >> (3+sub)) << sub;
            const auto& cell = w->active_filter[row&7][col&7];
            if (!cell.level) continue;
            unsigned tx = sub ? cell.uv_tx : cell.tx;
            unsigned prediction = larger(8u << sub, horizontal ? cell.height : cell.width);
            bool block_edge = (normal & (prediction-1)) == 0;
            bool tx_edge = (edge & ((1u<<tx)-1)) == 0;
            if (horizontal && sub && (f.mi_cols & 1) && (edge & 1) && x+8 >= f.mi_cols*8)
                tx_edge = false;
            if (!block_edge && !(tx_edge && !cell.skip_inter)) continue;
            unsigned kind = smaller(2, tx);
            if (!(edge & 7) && !kind) kind = 1;
            if (sub && kind == 2 && (normal >> 3) == normal_mis-1) kind = 1;
            unsigned limit = larger(1, cell.level >> ((sharp>0) + (sharp>4)));
            if (sharp) limit = smaller(limit, 9-sharp);
            for (unsigned j = 0; j < 4; ++j) {
                auto* q = p.at(int((x >> sub) + (horizontal ? j : 0)),
                               int((y >> sub) + (horizontal ? 0 : j)));
                lanes[kind][used[kind]++] = {q, uint8_t(limit),
                    uint8_t(2*(cell.level+2)+limit), uint8_t(cell.level>>4)};
            }
            if (used[kind] == 32) {
                filter_lanes(lanes[kind], 32, step, kind);
                used[kind] = 0;
            }
        }
        for (unsigned kind = 0; kind < 3; ++kind)
            if (used[kind]) filter_lanes(lanes[kind], used[kind], step, kind);
    }
}
