#pragma once

// H.264 Tables 8-16 and 8-17, with the zero prefix omitted.
constexpr uint8_t ALPHA[] = {
    4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,32,36,
    40,45,50,56,63,71,80,90,101,113,127,144,162,182,203,226,255,255
};
constexpr uint8_t BETA[] = {
    2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,9,9,
    10,10,11,11,12,12,13,13,14,14,15,15,16,16,17,17,18,18
};
constexpr uint8_t TC0[][26] = {
    {1,1,1,1,1,1,1,2,2,2,2,3,3,3,4,4,4,5,6,6,7,8,9,10,11,13},
    {1,1,1,1,1,2,2,2,2,3,3,3,4,4,5,5,6,7,8,8,10,11,12,13,15,17},
    {1,2,2,2,2,3,3,3,4,4,4,5,6,6,7,8,9,10,11,13,14,16,18,20,23,25},
};

static unsigned tc0(unsigned index, unsigned strength) {
    constexpr unsigned first[] = {23, 21, 17};
    if (strength == 4) return 0;
    if (index < 26) return index >= first[strength - 1];
    return TC0[strength - 1][index - 26];
}

static bool has_levels(const H264Mb& mb, unsigned block) {
    if (!mb.transform8) return mb.nz[block] != 0;
    unsigned i = block & ~5u;
    return mb.nz[i] || mb.nz[i + 1] || mb.nz[i + 4] || mb.nz[i + 5];
}

static bool same_motion(const H264Mb& a, const H264Mb& b, unsigned ap, unsigned bp, unsigned swap) {
    for (unsigned l = 0; l < 2; ++l) {
        unsigned other = l ^ swap;
        bool use_a = a.ref[l][ap] >= 0, use_b = b.ref[other][bp] >= 0;
        if (use_a != use_b) return false;
        if (!use_a) continue;
        int32_t ar = a.ref_id[l][quad(ap)], br = b.ref_id[other][quad(bp)];
        if (ar != br) return false;
        int dx = a.mv[l][ap].x - b.mv[other][bp].x;
        int dy = a.mv[l][ap].y - b.mv[other][bp].y;
        if (dx <= -4 || dx >= 4 || dy <= -4 || dy >= 4) return false;
    }
    return true;
}

static unsigned boundary_strength(const H264Mb& a, const H264Mb& b,
                                  unsigned ap, unsigned bp, bool external) {
    if (is_intra(a) || is_intra(b)) return external ? 4 : 3;
    if (has_levels(a, ap) || has_levels(b, bp)) return 2;
    return !(same_motion(a, b, ap, bp, 0) || same_motion(a, b, ap, bp, 1));
}

struct EdgeParameters {
    uint8_t alpha[3], beta[3], limit[3][4], strength[4];
};

static bool edge_parameters(const Work& w, unsigned mb, unsigned before, bool vertical,
                            unsigned edge, EdgeParameters& result) {
    const auto& p = *pic_mb(w, before);
    const auto& q = *pic_mb(w, mb);
    const auto& pf = pic_filter(w, before);
    const auto& qf = pic_filter(w, mb);
    if (!edge && qf.mode == 2 && pf.slice_start != qf.slice_start) return false;
    if ((edge & 1) && q.transform8) return false;

    bool any = false;
    for (unsigned line = 0; line < 4; ++line) {
        unsigned a = vertical ? 4 * line + (edge ? edge - 1 : 3) : 4 * (edge ? edge - 1 : 3) + line;
        unsigned b = vertical ? 4 * line + edge : 4 * edge + line;
        result.strength[line] = boundary_strength(p, q, a, b, edge == 0);
        any |= result.strength[line] != 0;
    }
    if (!any) return false;
    bool enabled = false;
    for (unsigned plane = 0; plane < 3; ++plane) {
        if (plane && (edge & 1)) break;
        int qp = (pf.qp[plane] + qf.qp[plane] + 1) >> 1;
        unsigned a = clamp(qp + qf.alpha, 0, 51), b = clamp(qp + qf.beta, 0, 51);
        if (a < 16 || b < 16) continue;
        result.alpha[plane] = ALPHA[a - 16];
        result.beta[plane] = BETA[b - 16];
        for (unsigned line = 0; line < 4; ++line) {
            unsigned strength = result.strength[line];
            if (strength) result.limit[plane][line] = tc0(a, strength);
        }
        enabled = true;
    }
    return enabled;
}

static unsigned sample_vector(unsigned plane, int across) {
    return across + (plane && across >= 4 ? 8 : 4);
}

static void filter_direction(Work& w, unsigned mb, bool vertical) {
    unsigned width = w.picture.width;
    bool outer = vertical ? mb % width != 0 : mb >= width;
    EdgeParameters edges[4] = {};
    unsigned mask = 0;
    for (unsigned edge = 0; edge < 4; ++edge) {
        if (!edge && !outer) continue;
        unsigned before = edge ? mb : mb - (vertical ? 1 : width);
        if (edge_parameters(w, mb, before, vertical, edge, edges[edge])) {
            mask |= 1u << edge;
            ++w.result->filtered_edges;
        }
    }
    if (!mask) return;
    bool strong = (mask & 1) && edges[0].strength[0] == 4;
    Tiles tiles(3);
    for (unsigned plane = 0; plane < 3; ++plane) {
        int n = plane ? 8 : 16, stride = n * width;
        unsigned x = n * (mb % width), y = n * (mb / width);
        int across = vertical ? 1 : stride, along = vertical ? stride : 1;
        auto* base = w.plane[plane] + 4 * stride + x;
        for (int k = 0; k < n; ++k) {
            unsigned lane = plane ? 8 * (plane + 1) + k : k;
            auto* row = base + along * k;
            for (int i = mask & 1 ? -4 : 0; i < n; ++i)
                tiles.at(0, sample_vector(plane, i), lane) = row[i * across];
            if (plane) {
                for (unsigned i = 0; i < 4; ++i) {
                    tiles.at(0, 8 + i, lane) = 0;
                    tiles.at(0, 16 + i, lane) = 0;
                }
            }
            for (unsigned e = 0; e < 4; ++e) {
                if (!(mask & (1u << e))) continue;
                const auto& param = edges[e];
                unsigned line = k / (n / 4);
                tiles.at(1, 3 * e, lane) = param.strength[line] ? param.alpha[plane] : 0;
                tiles.at(1, 3 * e + 1, lane) = param.beta[plane];
                tiles.at(1, 3 * e + 2, lane) = param.limit[plane][line];
            }
            tiles.at(1, 12, lane) = plane ? 0 : -1;
        }
    }
    const auto* out = tiles.run(w, DeblockAxis | (mask << 12) | (unsigned(strong) << 16));
    for (unsigned plane = 0; plane < 3; ++plane) {
        int n = plane ? 8 : 16, stride = n * width;
        unsigned x = n * (mb % width), y = n * (mb / width);
        int across = vertical ? 1 : stride, along = vertical ? stride : 1;
        auto* base = w.plane[plane] + 4 * stride + x;
        for (int k = 0; k < n; ++k) {
            unsigned lane = plane ? 8 * (plane + 1) + k : k;
            auto* row = base + along * k;
            for (int i = mask & 1 ? -3 : 0; i < n; ++i) {
                unsigned v = sample_vector(plane, i);
                if (plane && (mask & 4) && i >= 0 && i < 4) v += 4;
                row[i * across] = out[tile_word(v, lane)];
            }
        }
    }
    Tiles::release();
}

