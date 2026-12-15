// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static unsigned cell_index(unsigned n, unsigned x, unsigned y) {
    unsigned mask = n - 1;
    return ((y & mask) >> 2) * (n >> 2) + ((x & mask) >> 2);
}

static void mark_edges(ParserWork& w, unsigned x, unsigned y, unsigned width, unsigned height,
                       unsigned left, unsigned top, unsigned area) {
    unsigned n = w.result->ctb, mask = n - 1, nx = n >> 2;
    unsigned cx0 = (x & mask) >> 2, cy0 = (y & mask) >> 2;
    unsigned cw = width >> 2, ch = height >> 2;
    if (!area) {
        if (left) {
            for (unsigned j = 0; j < ch; ++j)
                w.meta.cell[(cy0 + j) * nx + cx0].flags |= left;
        }
        if (top) {
            auto* row = w.meta.cell + cy0 * nx + cx0;
            for (unsigned i = 0; i < cw; ++i) row[i].flags |= top;
        }
        return;
    }
    for (unsigned j = 0; j < ch; ++j) {
        auto* row = w.meta.cell + (cy0 + j) * nx + cx0;
        unsigned row_flag = area | (j ? 0 : top);
        row[0].flags |= row_flag | left;
        for (unsigned i = 1; i < cw; ++i) row[i].flags |= row_flag;
    }
}

static void write_metadata(ParserWork& w, unsigned rs) {
    auto& m = w.meta;
    const auto& s = w.slice;
    const unsigned n = w.result->ctb, nx = n >> 2, ny = n >> 4;
    unsigned x0 = w.job.x0, y0 = w.job.y0;
    auto& ctu = w.picture.ctu[rs % (2 * s.sps->cols)];
    m.sao = ctu.sao;
    m.slice = ctu.slice_tag;
    m.ts = w.job.next_ts - 1;
    m.tile = w.job.tile_top * s.sps->cols + w.job.row_start;
    m.beta = s.beta;
    m.tc = s.tc;
    m.chroma_offset[0] = s.pps->chroma_qp[0];
    m.chroma_offset[1] = s.pps->chroma_qp[1];
    m.deblock_off = s.deblock_off;
    m.across_slices = s.filter_slices;
    m.across_tiles = s.pps->filter_tiles;
    unsigned row_mask = (n >> 1) - 1;
    unsigned valid_x = x0 < s.sps->width ? smaller(nx, (s.sps->width - x0 + 3) >> 2) : 0;
    if (s.type == HEVC_I) {
        for (unsigned y = 0; y < nx; ++y) {
            unsigned row = ((y0 >> 2) + y) & row_mask;
            const auto* cells = w.picture.cell + row * w.cell_stride + (x0 >> 2);
            auto* dst = m.cell + y * nx;
            for (unsigned x = 0; x < valid_x; ++x) {
                dst[x].intra = 1;
                dst[x].qp = cells[x].qp;
            }
        }
        auto* mw32 = reinterpret_cast<uint32_t*>(&w.motion_write);
        for (unsigned i = 0; i < (ny * ny * sizeof(HevcMotion)) / 4; ++i) mw32[i] = 0;
    } else {
        for (unsigned y = 0; y < nx; ++y) {
            unsigned row = ((y0 >> 2) + y) & row_mask;
            const auto* cells = w.picture.cell + row * w.cell_stride + (x0 >> 2);
            auto* dst = m.cell + y * nx;
            for (unsigned x = 0; x < valid_x; ++x) {
                dst[x].intra = cells[x].intra;
                dst[x].qp = cells[x].qp;
                if (!cells[x].intra) dst[x].motion = cells[x].motion;
                else dst[x].motion.used = 0;
            }
        }
        for (unsigned y = 0; y < ny; ++y) {
            bool y_ok = y0 + (y << 4) < s.sps->height;
            for (unsigned x = 0; x < ny; ++x)
                w.motion_write.records[y * ny + x] =
                    (y_ok && x0 + (x << 4) < s.sps->width)
                        ? m.cell[4 * (y * nx + x)].motion : HevcMotion{};
        }
    }
    write_pages<Scratch>(w.scratch_address, meta_base(w) + rs * w.meta_ctu_pages,
                         w.meta_ctu_pages, &m);
    write_pages<Motion>(w.motion_address, w.slot * w.max_ctus + rs, 1, &w.motion_write);
}

static bool across(const FilterMeta& a, const FilterMeta& b) {
    return (a.tile == b.tile || a.across_tiles) &&
           (a.slice == b.slice || (a.ts < b.ts ? b.across_slices : a.across_slices));
}

struct FilterWindow {
    Work& work;
    unsigned rs, input, meta_loaded = 0, pixels_loaded = 0;

    FilterBank& bank(unsigned index) { return work.loop[index]; }

    void load(unsigned index, bool meta, bool pixels, bool full_meta = false) {
        unsigned flag = 1u << index;
        bool need_meta = meta && !(meta_loaded & flag), need_pixels = pixels && !(pixels_loaded & flag);
        if (!(need_meta || need_pixels)) return;
        unsigned cols = work.result->cols;
        unsigned neighbor = rs + (index / 3 - 1) * cols + index % 3 - 1;
        auto& b = bank(index);
        if (need_meta) {
            read_pages<Scratch>(work.scratch_address, meta_base(work) + neighbor * work.meta_ctu_pages,
                                full_meta ? work.meta_ctu_pages : 1, &b.meta);
            meta_loaded |= flag;
        }
        if (need_pixels) {
            read_pages<Scratch>(work.scratch_address, input + ctu_page(work, neighbor),
                                work.ctu_bytes / PAGE, b.pixels);
            pixels_loaded |= flag;
        }
        finish_reads(work);
    }
};

static unsigned strength(const FilterCell& p, const FilterCell& q, unsigned dir) {
    unsigned tu = dir ? TuTop : TuLeft, pu = dir ? PuTop : PuLeft;
    if (!(q.flags & (tu | pu))) return 0;
    if (p.intra || q.intra) return 2;
    if ((q.flags & tu) && ((p.flags | q.flags) & YResidual)) return 1;
    const auto& a = p.motion;
    const auto& b = q.motion;
    auto match = [&](unsigned i, unsigned j) {
        if (!(a.used & (1u << i))) return !(b.used & (1u << j));
        if (!(b.used & (1u << j)) || a.poc[i] != b.poc[j]) return false;
        int dx = int(a.x[i]) - b.x[j], dy = int(a.y[i]) - b.y[j];
        return -4 < dx && dx < 4 && -4 < dy && dy < 4;
    };
    return !((match(0, 0) && match(1, 1)) || (match(0, 1) && match(1, 0)));
}

static constexpr uint8_t BETA[52] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22,24,
    26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,64,
};
static constexpr uint8_t TC[54] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,2,2,2,2,3,
    3,3,3,4,4,4,5,5,6,6,7,8,9,10,11,13,14,16,18,20,22,24,
};

struct Edge {
    uint8_t across, along, beta, tc[3], keep_p, keep_q;
};

static unsigned find_edges(FilterWindow& window, unsigned dir, Edge* edges) {
    auto& w = window.work;
    const auto& r = *w.result;
    const unsigned n = r.ctb, cx = window.rs % r.cols, cy = window.rs / r.cols;
    const unsigned x0 = cx * n, y0 = cy * n;
    unsigned count = 0;
    unsigned across_origin = dir ? y0 : x0, along_origin = dir ? x0 : y0;
    unsigned across_size = dir ? r.height : r.width, along_size = dir ? r.width : r.height;
    unsigned delta = dir ? 3 : 1, along_end = smaller(n, along_size - along_origin);
    for (unsigned a = 0; a <= n; a += 8) {
        unsigned absolute = across_origin + a;
        if (!absolute || absolute + 3 >= across_size) continue;
        unsigned pi = a ? 4 : 4 - delta, qi = a == n ? 4 + delta : 4;
        window.load(qi, true, false, true);
        const auto& qmeta = window.bank(qi).meta;
        if (qmeta.deblock_off) continue;
        window.load(pi, true, false, true);
        const auto& pmeta = window.bank(pi).meta;
        if (pi != qi && !across(pmeta, qmeta)) continue;
        unsigned tu = dir ? TuTop : TuLeft, pu = dir ? PuTop : PuLeft;
        unsigned edge_mask = tu | pu;
        unsigned nx = n >> 2, cmask = n - 1;
        unsigned pa = ((a - 1) & cmask) >> 2, qa = (a & cmask) >> 2;
        for (unsigned b = 0; b + 3 < along_end; b += 4) {
            unsigned cb = (b & cmask) >> 2;
            const auto& q = qmeta.cell[dir ? (qa * nx + cb) : (cb * nx + qa)];
            if (!(q.flags & edge_mask)) continue;
            const auto& p = pmeta.cell[dir ? (pa * nx + cb) : (cb * nx + pa)];
            unsigned bs = strength(p, q, dir);
            if (!bs || ((p.flags & q.flags) & KeepSample)) continue;
            unsigned qp = (p.qp + q.qp + 1) >> 1;
            auto& e = edges[count];
            e.across = a;
            e.along = b;
            e.keep_p = !!(p.flags & KeepSample);
            e.keep_q = !!(q.flags & KeepSample);
            e.beta = BETA[clip3(qp + 2 * qmeta.beta, 0, 51)];
            e.tc[0] = TC[clip3(qp + 2 * (int(bs) - 1) + 2 * qmeta.tc, 0, 53)];
            e.tc[1] = e.tc[2] = 0;
            if (bs == 2 && !(absolute & 15) && !(b & 7) && b + 7 < along_end) {
                constexpr uint8_t map[] = {29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37};
                for (unsigned p = 0; p < 2; ++p) {
                    int qi = int(qp) + qmeta.chroma_offset[p];
                    int qc = qi < 30 ? qi : qi <= 43 ? map[qi - 30] : qi - 6;
                    e.tc[p + 1] = TC[clip3(qc + 2 + 2 * qmeta.tc, 0, 53)];
                }
            }
            if ((e.beta && e.tc[0]) || e.tc[1] || e.tc[2]) {
                window.load(pi, false, true);
                window.load(qi, false, true);
                ++count;
            }
        }
    }
    return count;
}

static uint8_t edge_input(FilterWindow& window, unsigned dir, unsigned p, int a, unsigned b) {
    unsigned n = window.work.result->ctb, side = n >> (p != 0);
    unsigned step = dir ? 3 : 1;
    unsigned index = a < 0 ? 4 - step : unsigned(a) >= side ? 4 + step : 4;
    return *plane_sample(window.bank(index).pixels, n, p, dir ? b : unsigned(a), dir ? unsigned(a) : b);
}

static void edge_output(Work& w, unsigned dir, unsigned p, unsigned a, unsigned b, int value) {
    unsigned n = w.result->ctb;
    if (a < (n >> (p != 0))) {
        *plane_sample(w.reconstructed.pixels, n, p, dir ? b : a, dir ? a : b) = value;
    }
}

static void deblock_luma(FilterWindow& window, unsigned dir, const Edge* edges, unsigned count) {
    auto& w = window.work;
    const unsigned n = w.result->ctb;
    const uint8_t* src4 = window.bank(4).pixels;
    uint8_t* dst4 = w.reconstructed.pixels;
    const int s_across = dir ? int(n) : 1;
    const int s_along = dir ? 1 : int(n);
    for (unsigned i = 0; i < count;) {
        const Edge* batch[32];
        unsigned used = 0;
        for (; i < count && used < 32; ++i)
            if (edges[i].beta && edges[i].tc[0]) batch[used++] = &edges[i];
        if (!used) continue;
        Tiles packet(3);
        int32_t* in0 = packet.input[0];
        int32_t* in1 = packet.input[1];
        for (unsigned lane = 0; lane < used; ++lane) {
            const auto& e = *batch[lane];
            const unsigned l2 = lane << 1;
            in1[0 + l2] = e.beta;
            in1[1 + l2] = e.tc[0];
            in1[64 + l2] = -int(!e.keep_p);
            in1[65 + l2] = -int(!e.keep_q);
            if (e.across > 0 && e.across < n) {
                const uint8_t* base = src4 + int(e.across) * s_across + int(e.along) * s_along;
                for (unsigned k = 0; k < 4; ++k) {
                    const uint8_t* ptr = base + int(k) * s_along;
                    unsigned ko = ((k & ~1u) << 5) + (k & 1u) + l2;
                    in0[ko] = ptr[-s_across];
                    in0[ko + 128] = ptr[-2 * s_across];
                    in0[ko + 256] = ptr[-3 * s_across];
                    in0[ko + 384] = ptr[-4 * s_across];
                    in0[ko + 512] = ptr[0];
                    in0[ko + 640] = ptr[s_across];
                    in0[ko + 768] = ptr[2 * s_across];
                    in0[ko + 896] = ptr[3 * s_across];
                }
            } else {
                for (unsigned k = 0; k < 4; ++k) {
                    for (int t = 0; t < 4; ++t) {
                        in0[tile_word(4 * t + k, lane)] =
                            edge_input(window, dir, 0, int(e.across) - 1 - t, e.along + k);
                        in0[tile_word(16 + 4 * t + k, lane)] =
                            edge_input(window, dir, 0, e.across + t, e.along + k);
                    }
                }
            }
        }
        const int32_t* out = packet.run(w, DeblockY);
        for (unsigned lane = 0; lane < used; ++lane) {
            const auto& e = *batch[lane];
            const unsigned l2 = lane << 1;
            if (e.across > 0 && e.across < n) {
                uint8_t* base = dst4 + int(e.across) * s_across + int(e.along) * s_along;
                for (unsigned k = 0; k < 4; ++k) {
                    uint8_t* ptr = base + int(k) * s_along;
                    unsigned ko = ((k & ~1u) << 5) + (k & 1u) + l2;
                    ptr[-s_across] = out[ko];
                    ptr[-2 * s_across] = out[ko + 128];
                    ptr[-3 * s_across] = out[ko + 256];
                    ptr[0] = out[ko + 384];
                    ptr[s_across] = out[ko + 512];
                    ptr[2 * s_across] = out[ko + 640];
                }
            } else {
                for (unsigned k = 0; k < 4; ++k) {
                    for (unsigned t = 0; t < 3; ++t) {
                        edge_output(w, dir, 0, e.across - 1u - t, e.along + k, out[tile_word(4 * t + k, lane)]);
                        edge_output(w, dir, 0, e.across + t, e.along + k, out[tile_word(12 + 4 * t + k, lane)]);
                    }
                }
            }
        }
        w.result->db_y += used;
        Tiles::release();
    }
}

static void deblock_chroma(FilterWindow& window, unsigned dir, unsigned p, const Edge* edges, unsigned count) {
    auto& w = window.work;
    const Edge* batch[144];
    unsigned used = 0;
    for (unsigned i = 0; i < count; ++i)
        if (edges[i].tc[p]) batch[used++] = &edges[i];
    if (!used) return;
    Tiles packet(15);
    for (unsigned i = 0; i < used; ++i) {
        const auto& e = *batch[i];
        int a = e.across >> 1;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned v = i >> 3, lane = 4 * (i & 7) + k, b = (e.along >> 1) + k;
            packet.at(0, v, lane) = edge_input(window, dir, p, a - 1, b);
            packet.at(0, 16 + v, lane) = edge_input(window, dir, p, a - 2, b);
            packet.at(1, v, lane) = edge_input(window, dir, p, a, b);
            packet.at(1, 16 + v, lane) = edge_input(window, dir, p, a + 1, b);
            packet.at(2, v, lane) = e.tc[p];
            packet.at(3, v, lane) = -int(!e.keep_p);
            packet.at(3, 16 + v, lane) = -int(!e.keep_q);
        }
    }
    const auto* out = packet.run(w, DeblockC + bucket(4 * used));
    for (unsigned i = 0; i < used; ++i) {
        const auto& e = *batch[i];
        unsigned a = e.across >> 1;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned v = i >> 3, lane = 4 * (i & 7) + k, b = (e.along >> 1) + k;
            edge_output(w, dir, p, a - 1, b, out[tile_word(v, lane)]);
            edge_output(w, dir, p, a, b, out[tile_word(16 + v, lane)]);
        }
    }
    w.result->db_c += used;
    Tiles::release();
}

static void deblock_ctu(Work& w, unsigned rs, unsigned dir) {
    FilterWindow window{w, rs, dir ? vertical_base(w) : RAW};
    window.load(4, true, true, true);
    copy_pixels(w.reconstructed.pixels, window.bank(4).pixels, w.ctu_bytes);
    Edge edges[144];
    unsigned count = find_edges(window, dir, edges);
    deblock_luma(window, dir, edges, count);
    deblock_chroma(window, dir, 1, edges, count);
    deblock_chroma(window, dir, 2, edges, count);
    unsigned target = dir ? RAW : vertical_base(w);
    write_pages<Scratch>(w.scratch_address, target + ctu_page(w, rs), w.ctu_bytes / PAGE,
                         &w.reconstructed);
    finish_writes(w);
}

static const uint8_t* sao_neighbor(FilterWindow& window, unsigned plane, int x, int y) {
    const auto& r = *window.work.result;
    unsigned sub = plane != 0, n = r.ctb >> sub;
    int ox = int((window.rs % r.cols) * n), oy = int((window.rs / r.cols) * n);
    if (x + ox < 0 || y + oy < 0 || x + ox >= int(r.width >> sub) || y + oy >= int(r.height >> sub))
        return nullptr;
    unsigned index = 4 + (x < 0 ? -1 : x >= int(n)) + 3 * (y < 0 ? -1 : y >= int(n));
    if (index != 4) {
        window.load(index, true, false);
        if (!across(window.bank(4).meta, window.bank(index).meta)) return nullptr;
        window.load(index, false, true);
    }
    return plane_sample(window.bank(index).pixels, r.ctb, plane, x, y);
}

static void sao_plane(FilterWindow& window, unsigned plane) {
    auto& w = window.work;
    const auto& r = *w.result;
    const auto& meta = window.bank(4).meta;
    const auto& sao = meta.sao;
    unsigned type = sao.type[plane], sub = plane != 0, n = r.ctb >> sub;
    if (!type) return;
    unsigned width = smaller(n, (r.width >> sub) - (window.rs % r.cols) * n);
    unsigned height = smaller(n, (r.height >> sub) - (window.rs / r.cols) * n);
    auto* dst = w.reconstructed.pixels + plane_offset(r.ctb, plane);
    const auto* src = window.bank(4).pixels + plane_offset(r.ctb, plane);
    constexpr int8_t axes[4][2] = {{-1, 0}, {0, -1}, {-1, -1}, {1, -1}};
    int dx = axes[sao.eo[plane]][0], dy = axes[sao.eo[plane]][1];
    unsigned cells = (r.ctb >> 2) * (r.ctb >> 2);
    bool has_keep = false;
    for (unsigned c = 0; c < cells; ++c) {
        if (meta.cell[c].flags & KeepSample) {
            has_keep = true;
            break;
        }
    }
    int step = dy * int(n) + dx;
    unsigned x = 0, y = 0, total = width * height;
    for (unsigned first = 0; first < total;) {
        uint16_t positions[1024];
        uint8_t first_neighbor[1024], second_neighbor[1024];
        unsigned used = 0;
        for (; first < total && used < 1024; ++first) {
            unsigned cx = x, cy = y;
            if (++x == width) {
                x = 0;
                ++y;
            }
            if (has_keep && (meta.cell[cell_index(r.ctb, cx << sub, cy << sub)].flags & KeepSample))
                continue;
            unsigned pos = cy * n + cx;
            if (type == 2) {
                if (cx > 0 && cx + 1 < width && cy > 0 && cy + 1 < height) {
                    first_neighbor[used] = src[int(pos) + step];
                    second_neighbor[used] = src[int(pos) - step];
                } else {
                    const uint8_t* a = sao_neighbor(window, plane, int(cx) + dx, int(cy) + dy);
                    const uint8_t* b = sao_neighbor(window, plane, int(cx) - dx, int(cy) - dy);
                    if (!a || !b) continue;
                    first_neighbor[used] = *a;
                    second_neighbor[used] = *b;
                }
            }
            positions[used++] = pos;
        }
        if (!used) continue;
        Tiles packet(type == 2 ? 15 : 3);
        int32_t* in0 = packet.input[0];
        if (type == 2) {
            int32_t* in1 = packet.input[1];
            int32_t* in2 = packet.input[2];
            int32_t* in3 = packet.input[3];
            int32_t o0 = sao.offset[plane][0], o1 = sao.offset[plane][1];
            int32_t o2 = sao.offset[plane][2], o3 = sao.offset[plane][3];
            for (unsigned lane = 0; lane < 32; ++lane) {
                unsigned l2 = lane << 1;
                in3[0 + l2] = o0;
                in3[1 + l2] = o1;
                in3[64 + l2] = o2;
                in3[65 + l2] = o3;
            }
            unsigned vecs = (used + 31) >> 5;
            for (unsigned v = 0; v < vecs; ++v) {
                unsigned rem = used - (v << 5);
                unsigned lanes = rem < 32 ? rem : 32;
                unsigned off = ((v & ~1u) << 5) + (v & 1u);
                int32_t* d0 = in0 + off;
                int32_t* d1 = in1 + off;
                int32_t* d2 = in2 + off;
                const uint16_t* ps = positions + (v << 5);
                const uint8_t* fn = first_neighbor + (v << 5);
                const uint8_t* sn = second_neighbor + (v << 5);
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    unsigned l2 = lane << 1;
                    d0[l2] = src[ps[lane]];
                    d1[l2] = fn[lane];
                    d2[l2] = sn[lane];
                }
            }
        } else {
            int32_t* in1 = packet.input[1];
            int32_t band = sao.band[plane];
            int32_t o0 = sao.offset[plane][0], o1 = sao.offset[plane][1];
            int32_t o2 = sao.offset[plane][2], o3 = sao.offset[plane][3];
            for (unsigned lane = 0; lane < 32; ++lane) {
                unsigned l2 = lane << 1;
                in1[0 + l2] = band;
                in1[1 + l2] = o0;
                in1[64 + l2] = o1;
                in1[65 + l2] = o2;
                in1[128 + l2] = o3;
            }
            unsigned vecs = (used + 31) >> 5;
            for (unsigned v = 0; v < vecs; ++v) {
                unsigned rem = used - (v << 5);
                unsigned lanes = rem < 32 ? rem : 32;
                int32_t* d0 = in0 + ((v & ~1u) << 5) + (v & 1u);
                const uint16_t* ps = positions + (v << 5);
                for (unsigned lane = 0; lane < lanes; ++lane) d0[lane << 1] = src[ps[lane]];
            }
        }
        const int32_t* out = packet.run(w, (type == 1 ? SaoBand : SaoEdge) + bucket(used));
        unsigned vecs = (used + 31) >> 5;
        for (unsigned v = 0; v < vecs; ++v) {
            unsigned rem = used - (v << 5);
            unsigned lanes = rem < 32 ? rem : 32;
            const int32_t* optr = out + ((v & ~1u) << 5) + (v & 1u);
            const uint16_t* ps = positions + (v << 5);
            for (unsigned lane = 0; lane < lanes; ++lane) dst[ps[lane]] = optr[lane << 1];
        }
        if (type == 1) w.result->sao_band += used;
        else w.result->sao_edge += used;
        Tiles::release();
    }
}

static void finish_ctu(Work& w, unsigned rs) {
    FilterWindow window{w, rs, RAW};
    bool use_sao = w.result->filters & 2;
    window.load(4, use_sao, true, true);
    const uint8_t* pixels = window.bank(4).pixels;
    if (use_sao) {
        const auto& st = window.bank(4).meta.sao.type;
        if (st[0] || st[1] || st[2]) {
            copy_pixels(w.reconstructed.pixels, pixels, w.ctu_bytes);
            for (unsigned p = 0; p < 3; ++p) sao_plane(window, p);
            pixels = w.reconstructed.pixels;
        }
    }
    write_pages<Slot>(w.slots[w.slot], ctu_page(w, rs), w.ctu_bytes / PAGE, pixels);
    finish_writes(w);
}

