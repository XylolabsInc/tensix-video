// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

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

static inline unsigned tc0(unsigned index, unsigned strength) {
    constexpr unsigned first[] = {23, 21, 17};
    if (strength == 4) return 0;
    if (index < 26) return index >= first[strength - 1];
    return TC0[strength - 1][index - 26];
}

static inline bool has_levels(const H264Mb& mb, unsigned block) {
    if (!mb.transform8) return mb.nz[block] != 0;
    unsigned i = block & ~5u;
    return mb.nz[i] || mb.nz[i + 1] || mb.nz[i + 4] || mb.nz[i + 5];
}

static inline bool same_motion(const H264Mb& a, const H264Mb& b, unsigned ap, unsigned bp, unsigned swap) {
    for (unsigned l = 0; l < 2; ++l) {
        unsigned other = l ^ swap;
        bool use_a = a.ref[l][ap] >= 0, use_b = b.ref[other][bp] >= 0;
        if (use_a != use_b) return false;
        if (!use_a) continue;
        int32_t ar = a.ref_id[l][quad(ap)], br = b.ref_id[other][quad(bp)];
        if (ar != br) return false;
        int dx = a.mv[l][ap].x - b.mv[other][bp].x;
        int dy = a.mv[l][ap].y - b.mv[other][bp].y;
        if (unsigned(dx + 3) >= 7u || unsigned(dy + 3) >= 7u) return false;
    }
    return true;
}

static inline unsigned boundary_strength(const H264Mb& a, const H264Mb& b,
                                         unsigned ap, unsigned bp, bool external) {
    if (is_intra(a) || is_intra(b)) return external ? 4u : 3u;
    if (has_levels(a, ap) || has_levels(b, bp)) return 2u;
    return !(same_motion(a, b, ap, bp, 0) || same_motion(a, b, ap, bp, 1));
}

struct EdgeParameters {
    uint8_t alpha[3], beta[3], limit[3][4], strength[4];
};

static bool edge_parameters(const H264Mb& p, const H264Mb& q,
                            const FilterMb& pf, const FilterMb& qf,
                            bool vertical, unsigned edge, EdgeParameters& result) {
    if (!edge && qf.mode == 2 && pf.slice_start != qf.slice_start) return false;
    if ((edge & 1u) && q.transform8) return false;

    if (is_intra(p) || is_intra(q)) {
        uint8_t s = edge == 0 ? 4 : 3;
        result.strength[0] = result.strength[1] = result.strength[2] = result.strength[3] = s;
    } else if (edge > 0 && (q.cbp & 15u) == 0 && (q.kind == H264_P_SKIP || q.kind == H264_INTER16)) {
        return false;
    } else {
        bool any = false;
        for (unsigned line = 0; line < 4u; ++line) {
            unsigned a = vertical ? (line << 2) + (edge ? edge - 1u : 3u) : ((edge ? edge - 1u : 3u) << 2) + line;
            unsigned b = vertical ? (line << 2) + edge : (edge << 2) + line;
            uint8_t s = uint8_t(boundary_strength(p, q, a, b, edge == 0));
            result.strength[line] = s;
            any |= s != 0;
        }
        if (!any) return false;
    }

    bool enabled = false;
    for (unsigned plane = 0; plane < 3u; ++plane) {
        if (plane && (edge & 1u)) break;
        int qp = edge ? int(qf.qp[plane]) : ((int(pf.qp[plane]) + int(qf.qp[plane]) + 1) >> 1);
        unsigned a = unsigned(clamp(qp + qf.alpha, 0, 51));
        unsigned b = unsigned(clamp(qp + qf.beta, 0, 51));
        if (a < 16u || b < 16u) continue;
        result.alpha[plane] = ALPHA[a - 16u];
        result.beta[plane] = BETA[b - 16u];
        for (unsigned line = 0; line < 4u; ++line) {
            unsigned strength = result.strength[line];
            if (strength) result.limit[plane][line] = uint8_t(tc0(a, strength));
        }
        enabled = true;
    }
    return enabled;
}

static inline unsigned sample_vector(unsigned plane, int across) {
    return unsigned(across + (plane && across >= 4 ? 8 : 4));
}

static void filter_direction(Work& w, unsigned mx, unsigned my, bool vertical) {
    unsigned width = w.picture.width;
    bool outer = vertical ? mx != 0 : my != 0;
    const auto& q_mb = w.mb_rows[my & 1u][mx];
    const auto& q_flt = w.filter_rows[my & 1u][mx];
    EdgeParameters edges[4] = {};
    unsigned mask = 0;
    if (outer) {
        const auto& p_mb = vertical ? w.mb_rows[my & 1u][mx - 1u] : w.mb_rows[(my - 1u) & 1u][mx];
        const auto& p_flt = vertical ? w.filter_rows[my & 1u][mx - 1u] : w.filter_rows[(my - 1u) & 1u][mx];
        if (edge_parameters(p_mb, q_mb, p_flt, q_flt, vertical, 0, edges[0])) {
            mask |= 1u;
            ++w.result->filtered_edges;
        }
    }
    if (is_intra(q_mb) || (q_mb.cbp & 15u) != 0 || (q_mb.kind != H264_P_SKIP && q_mb.kind != H264_INTER16)) {
        for (unsigned edge = 1u; edge < 4u; ++edge) {
            if (edge_parameters(q_mb, q_mb, q_flt, q_flt, vertical, edge, edges[edge])) {
                mask |= 1u << edge;
                ++w.result->filtered_edges;
            }
        }
    }
    if (!mask) return;
    bool strong = (mask & 1u) && edges[0].strength[0] == 4;
    bool do_chroma = (mask & 5u) != 0;
    Tiles tiles(3u);
    int32_t* in0 = tiles.input[0];
    int32_t* in1 = tiles.input[1];

    const int i_start = (mask & 1u) ? -4 : 0;
    const unsigned planes = do_chroma ? 3u : 1u;
    for (unsigned plane = 0; plane < planes; ++plane) {
        const int n = plane ? 8 : 16;
        const int stride = n * int(width);
        const unsigned lane_base = plane ? 8u * (plane + 1u) : 0u;
        const uint8_t* base = w.plane[plane] + 4 * stride + n * int(mx);

        if (vertical) {
            for (int k = 0; k < n; ++k) {
                unsigned lane2 = (lane_base + unsigned(k)) << 1;
                const uint8_t* row = base + k * stride;
                if (plane == 0) {
                    for (int i = i_start; i < 16; ++i)
                        in0[tile_vec_off(unsigned(i + 4)) + lane2] = row[i];
                } else {
                    for (int i = i_start; i < 4; ++i)
                        in0[tile_vec_off(unsigned(i + 4)) + lane2] = row[i];
                    for (int i = 4; i < 8; ++i)
                        in0[tile_vec_off(unsigned(i + 8)) + lane2] = row[i];
                    for (unsigned i = 0; i < 4u; ++i) {
                        in0[tile_vec_off(8u + i) + lane2] = 0;
                        in0[tile_vec_off(16u + i) + lane2] = 0;
                    }
                }
            }
        } else {
            if (plane == 0) {
                for (int i = i_start; i < 16; ++i) {
                    int32_t* dst = in0 + tile_vec_off(unsigned(i + 4));
                    const uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 16u; ++k) dst[k << 1] = row[k];
                }
            } else {
                for (int i = i_start; i < 4; ++i) {
                    int32_t* dst = in0 + tile_vec_off(unsigned(i + 4)) + (lane_base << 1);
                    const uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 8u; ++k) dst[k << 1] = row[k];
                }
                for (int i = 4; i < 8; ++i) {
                    int32_t* dst = in0 + tile_vec_off(unsigned(i + 8)) + (lane_base << 1);
                    const uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 8u; ++k) dst[k << 1] = row[k];
                }
                for (unsigned i = 0; i < 4u; ++i) {
                    int32_t* d8 = in0 + tile_vec_off(8u + i) + (lane_base << 1);
                    int32_t* d16 = in0 + tile_vec_off(16u + i) + (lane_base << 1);
                    for (unsigned k = 0; k < 8u; ++k) { d8[k << 1] = 0; d16[k << 1] = 0; }
                }
            }
        }

        const unsigned step = plane ? 2u : 4u;
        for (unsigned e = 0; e < 4u; ++e) {
            if (!(mask & (1u << e))) continue;
            const auto& param = edges[e];
            int32_t* da = in1 + tile_vec_off(3u * e) + (lane_base << 1);
            int32_t* db = in1 + tile_vec_off(3u * e + 1u) + (lane_base << 1);
            int32_t* dl = in1 + tile_vec_off(3u * e + 2u) + (lane_base << 1);
            int32_t bp = param.beta[plane];
            for (unsigned line = 0; line < 4u; ++line) {
                int32_t ap = param.strength[line] ? param.alpha[plane] : 0;
                int32_t lp = param.limit[plane][line];
                unsigned k0 = line * step;
                for (unsigned dk = 0; dk < step; ++dk) {
                    unsigned k2 = (k0 + dk) << 1;
                    da[k2] = ap;
                    db[k2] = bp;
                    dl[k2] = lp;
                }
            }
        }
        int32_t* d12 = in1 + tile_vec_off(12u) + (lane_base << 1);
        int32_t luma_flag = plane ? 0 : -1;
        for (unsigned k = 0; k < unsigned(n); ++k) d12[k << 1] = luma_flag;
    }

    const int32_t* out = tiles.run(w, DeblockAxis | (mask << 12) | (unsigned(strong) << 16));
    const int o_start = (mask & 1u) ? -3 : 0;
    const unsigned c_off0 = (mask & 4u) ? 8u : 4u;

    for (unsigned plane = 0; plane < planes; ++plane) {
        const int n = plane ? 8 : 16;
        const int stride = n * int(width);
        const unsigned lane_base = plane ? 8u * (plane + 1u) : 0u;
        uint8_t* base = w.plane[plane] + 4 * stride + n * int(mx);

        if (vertical) {
            for (int k = 0; k < n; ++k) {
                unsigned lane2 = (lane_base + unsigned(k)) << 1;
                uint8_t* row = base + k * stride;
                if (plane == 0) {
                    for (int i = o_start; i < 16; ++i)
                        row[i] = uint8_t(out[tile_vec_off(unsigned(i + 4)) + lane2]);
                } else {
                    for (int i = o_start; i < 0; ++i)
                        row[i] = uint8_t(out[tile_vec_off(unsigned(i + 4)) + lane2]);
                    for (int i = 0; i < 4; ++i)
                        row[i] = uint8_t(out[tile_vec_off(c_off0 + unsigned(i)) + lane2]);
                    for (int i = 4; i < 8; ++i)
                        row[i] = uint8_t(out[tile_vec_off(unsigned(i + 8)) + lane2]);
                }
            }
        } else {
            if (plane == 0) {
                for (int i = o_start; i < 16; ++i) {
                    const int32_t* src = out + tile_vec_off(unsigned(i + 4));
                    uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 16u; ++k) row[k] = uint8_t(src[k << 1]);
                }
            } else {
                for (int i = o_start; i < 0; ++i) {
                    const int32_t* src = out + tile_vec_off(unsigned(i + 4)) + (lane_base << 1);
                    uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 8u; ++k) row[k] = uint8_t(src[k << 1]);
                }
                for (int i = 0; i < 4; ++i) {
                    const int32_t* src = out + tile_vec_off(c_off0 + unsigned(i)) + (lane_base << 1);
                    uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 8u; ++k) row[k] = uint8_t(src[k << 1]);
                }
                for (int i = 4; i < 8; ++i) {
                    const int32_t* src = out + tile_vec_off(unsigned(i + 8)) + (lane_base << 1);
                    uint8_t* row = base + i * stride;
                    for (unsigned k = 0; k < 8u; ++k) row[k] = uint8_t(src[k << 1]);
                }
            }
        }
    }
    Tiles::release();
}
