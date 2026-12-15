// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

// Frame scans from sections 8.5.6 and 8.5.7. The parser's CAVLC
// 8x8 streams are already interleaved into this same scan.
constexpr uint8_t SCAN4[] = {
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15
};
constexpr uint8_t SCAN8[] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};
constexpr uint8_t NORM4[6][3] = {
    {10,16,13}, {11,18,14}, {13,20,16}, {14,23,18}, {16,25,20}, {18,29,23}
};
constexpr uint8_t NORM8[6][6] = {
    {20,18,32,19,25,24}, {22,19,35,21,28,26}, {26,23,42,24,33,31},
    {28,25,45,26,35,33}, {32,28,51,30,40,38}, {36,32,58,34,46,43}
};
constexpr uint8_t CLASS8[4][4] = {
    {0,3,4,3}, {3,1,5,1}, {4,5,2,5}, {3,1,5,1}
};
constexpr uint8_t QP_MOD6[52] = {
    0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5,
    0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3,4,5, 0,1,2,3
};
constexpr uint8_t QP_DIV6[52] = {
    0,0,0,0,0,0, 1,1,1,1,1,1, 2,2,2,2,2,2, 3,3,3,3,3,3,
    4,4,4,4,4,4, 5,5,5,5,5,5, 6,6,6,6,6,6, 7,7,7,7,7,7, 8,8,8,8
};
constexpr int16_t ZERO_COEFF16[16] = {};

static inline unsigned chroma_qp(int value) {
    constexpr uint8_t high[] = {
        29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39
    };
    if (value < 0) return 0;
    if (value < 30) return unsigned(value);
    return high[value > 51 ? 21 : value - 30];
}

static inline unsigned factor4_fast(unsigned pos, unsigned weight, unsigned qmod, unsigned qshift) {
    unsigned x = pos & 1u, y = (pos >> 2) & 1u;
    return (unsigned(NORM4[qmod][x == y ? x : 2u]) << qshift) | weight;
}

static inline unsigned factor8_fast(unsigned pos, unsigned weight, unsigned qmod, unsigned qshift) {
    unsigned x = pos & 3u, y = (pos >> 3) & 3u;
    return (unsigned(NORM8[qmod][CLASS8[y][x]]) << qshift) | weight;
}

static inline unsigned block_origin4(unsigned plane, unsigned raster) {
    if (plane == 0) return ((raster & ~3u) << 4) | ((raster & 3u) << 2);
    return plane_offset(plane) + (((raster & 2u) << 4) | ((raster & 1u) << 2));
}

static void restore_dc(Work& w, const H264Mb& mb, const int16_t*& cur,
                       const H264Scaling& scaling, const unsigned* qmod, const unsigned* qshift,
                       int32_t* dc, bool bypass) {
    if (!mb.dc_mask) return;
    const int16_t* y_dc = nullptr;
    const int16_t* c_dc[2] = {nullptr, nullptr};
    if (mb.dc_mask & 1u) { y_dc = cur; cur += 16; }
    if (mb.dc_mask & 2u) { c_dc[0] = cur; cur += 4; }
    if (mb.dc_mask & 4u) { c_dc[1] = cur; cur += 4; }
    if (bypass) {
        if (y_dc) for (unsigned i = 0; i < 16u; ++i) dc[SCAN4[i]] = y_dc[i];
        if (c_dc[0]) for (unsigned i = 0; i < 4u; ++i) dc[16u + i] = c_dc[0][i];
        if (c_dc[1]) for (unsigned i = 0; i < 4u; ++i) dc[20u + i] = c_dc[1][i];
        return;
    }
    unsigned base = is_intra(mb) ? 0u : 3u;
    Tiles tiles(3u);
    int32_t* in0 = tiles.input[0];
    int32_t* in1 = tiles.input[1];
    for (unsigned i = 0; i < 16u; ++i)
        in0[tile_vec_off(SCAN4[i])] = y_dc ? y_dc[i] : 0;
    in1[tile_vec_off(0u)] = int32_t(factor4_fast(0u, scaling.scale4[base][0], qmod[0], qshift[0]));
    for (unsigned p = 1u; p < 3u; ++p) {
        const int16_t* cp = c_dc[p - 1u];
        unsigned p2 = p << 1;
        for (unsigned i = 0; i < 4u; ++i)
            in0[tile_vec_off(16u + i) + p2] = cp ? cp[i] : 0;
        in1[tile_vec_off(16u) + p2] = int32_t(factor4_fast(0u, scaling.scale4[base + p][0], qmod[p], qshift[p]));
    }
    const int32_t* out = tiles.run(w, DcTransform);
    for (unsigned i = 0; i < 16u; ++i) dc[i] = out[tile_vec_off(i)];
    for (unsigned p = 1u; p < 3u; ++p) {
        unsigned p2 = p << 1;
        for (unsigned i = 0; i < 4u; ++i)
            dc[12u + 4u * p + i] = out[tile_vec_off(16u + i) + p2];
    }
    Tiles::release();
}

struct Block4 {
    const int16_t* coefficients;
    unsigned plane, origin;
    int32_t dc;
    bool replace_dc;
};

static void inverse4(Work& w, const H264Mb& mb, const int16_t*& cur,
                     const H264Scaling& scaling, const unsigned* qmod, const unsigned* qshift,
                     const int32_t* dc, bool bypass) {
    Block4 blocks[24];
    unsigned count = 0;
    for (unsigned i = mb.transform8 ? 16u : 0u; i < 24u; ++i) {
        unsigned plane = i < 16u ? 0u : 1u + ((i - 16u) >> 2);
        unsigned raster = plane ? (i & 3u) : luma_raster(i);
        bool replace_dc = plane || mb.kind == H264_I16;
        unsigned nz = plane ? i : raster;
        bool has_ac = plane == 0u ? ((mb.cbp & 15u) && mb.nz[nz]) : ((mb.cbp & 32u) && mb.nz[nz]);
        const int16_t* cptr = ZERO_COEFF16;
        if (has_ac) {
            cptr = cur;
            cur += 16;
        }
        if (mb.nz[nz] || (replace_dc && dc[nz])) {
            blocks[count++] = {cptr, plane, block_origin4(plane, raster), dc[nz], replace_dc};
        }
    }
    if (!count) return;
    if (bypass) {
        for (unsigned b = 0; b < count; ++b) {
            const auto& block = blocks[b];
            unsigned stride = block.plane ? 8u : 16u;
            for (unsigned i = 0; i < 16u; ++i) {
                unsigned pos = SCAN4[i];
                w.residue[block.origin + (pos >> 2) * stride + (pos & 3u)] =
                    i == 0 && block.replace_dc ? block.dc : block.coefficients[i];
            }
        }
        return;
    }
    unsigned base = is_intra(mb) ? 0u : 3u;
    Tiles tiles(3u);
    int32_t* in0 = tiles.input[0];
    int32_t* in1 = tiles.input[1];
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        unsigned b2 = b << 1;
        unsigned pl = block.plane;
        const uint8_t* sc = scaling.scale4[base + pl];
        unsigned qm = qmod[pl], qs = qshift[pl];
        const int16_t* cf = block.coefficients;
        if (block.replace_dc) {
            in0[tile_vec_off(0u) + b2] = block.dc;
            in1[tile_vec_off(0u) + b2] = (16 << 8) | 1;
        } else {
            in0[tile_vec_off(0u) + b2] = cf[0];
            in1[tile_vec_off(0u) + b2] = int32_t(factor4_fast(0u, sc[0], qm, qs));
        }
        for (unsigned i = 1u; i < 16u; ++i) {
            unsigned pos = SCAN4[i];
            unsigned off = tile_vec_off(pos) + b2;
            in0[off] = cf[i];
            in1[off] = int32_t(factor4_fast(pos, sc[i], qm, qs));
        }
    }
    const int32_t* out = tiles.run(w, Residual4);
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        unsigned stride = block.plane ? 8u : 16u;
        unsigned b2 = b << 1;
        int32_t* dst = w.residue + block.origin;
        for (unsigned r = 0; r < 4u; ++r) {
            int32_t* dr = dst + r * stride;
            unsigned base_p = r << 2;
            dr[0] = out[tile_vec_off(base_p) + b2];
            dr[1] = out[tile_vec_off(base_p + 1u) + b2];
            dr[2] = out[tile_vec_off(base_p + 2u) + b2];
            dr[3] = out[tile_vec_off(base_p + 3u) + b2];
        }
    }
    Tiles::release();
}

static void inverse8(Work& w, const H264Mb& mb, const int16_t*& cur,
                     const H264Scaling& scaling, unsigned qm, unsigned qs, bool bypass) {
    unsigned blocks[4], count = 0;
    const int16_t* ptrs[4];
    for (unsigned b = 0; b < 4u; ++b) {
        if (mb.cbp & (1u << b)) {
            blocks[count] = b;
            ptrs[count] = cur;
            cur += 64;
            ++count;
        }
    }
    if (!count) return;
    w.result->nonzero8 += count;
    if (bypass) {
        for (unsigned i = 0; i < count; ++i) {
            unsigned b = blocks[i], origin = (b >> 1) * 128u + (b & 1u) * 8u;
            const int16_t* lv = ptrs[i];
            for (unsigned k = 0; k < 64u; ++k) {
                unsigned pos = SCAN8[k];
                w.residue[origin + (pos >> 3) * 16u + (pos & 7u)] = lv[k];
            }
        }
        return;
    }
    const uint8_t* sc8 = scaling.scale8[!is_intra(mb)];
    Tiles rows(3u);
    int32_t* r0 = rows.input[0];
    int32_t* r1 = rows.input[1];
    for (unsigned b = 0; b < count; ++b) {
        const int16_t* lv = ptrs[b];
        unsigned b8 = b << 3;
        for (unsigned i = 0; i < 64u; ++i) {
            unsigned pos = SCAN8[i];
            unsigned off = tile_word(pos & 7u, b8 + (pos >> 3));
            r0[off] = lv[i];
            r1[off] = int32_t(factor8_fast(pos, sc8[i], qm, qs));
        }
    }
    const int32_t* row_out = rows.run(w, Residual8Rows);
    int32_t tmp[256];
    for (unsigned x = 0; x < 8u; ++x) {
        const int32_t* src = row_out + tile_vec_off(x);
        for (unsigned b = 0; b < count; ++b) {
            unsigned b8 = b << 3;
            int32_t* dst = tmp + (b << 6) + x;
            for (unsigned y = 0; y < 8u; ++y)
                dst[y << 3] = src[(b8 + y) << 1];
        }
    }
    Tiles::release();
    Tiles cols(1u);
    int32_t* c0 = cols.input[0];
    for (unsigned y = 0; y < 8u; ++y) {
        int32_t* dst = c0 + tile_vec_off(y);
        for (unsigned b = 0; b < count; ++b) {
            unsigned b8 = b << 3;
            const int32_t* src = tmp + (b << 6) + (y << 3);
            for (unsigned x = 0; x < 8u; ++x)
                dst[(b8 + x) << 1] = src[x];
        }
    }
    const int32_t* col_out = cols.run(w, Residual8Cols);
    for (unsigned y = 0; y < 8u; ++y) {
        const int32_t* src = col_out + tile_vec_off(y);
        for (unsigned b = 0; b < count; ++b) {
            unsigned block = blocks[b];
            unsigned origin = (block >> 1) * 128u + (block & 1u) * 8u;
            unsigned b8 = b << 3;
            int32_t* dr = w.residue + origin + (y << 4);
            for (unsigned x = 0; x < 8u; ++x)
                dr[x] = src[(b8 + x) << 1];
        }
    }
    Tiles::release();
}

static __attribute__((noinline)) void residual(Work& w, const H264Mb& mb, const int16_t* levels, bool bypass) {
    const auto& pps = w.slice;
    const unsigned qp0 = mb.qp;
    const unsigned qp1 = chroma_qp(int(qp0) + pps.chroma_qp[0]);
    const unsigned qp2 = chroma_qp(int(qp0) + pps.chroma_qp[1]);
    const unsigned qmod[3] = {QP_MOD6[qp0], QP_MOD6[qp1], QP_MOD6[qp2]};
    const unsigned qshift[3] = {8u + QP_DIV6[qp0], 8u + QP_DIV6[qp1], 8u + QP_DIV6[qp2]};
    const H264Scaling& scaling = w.slice.scaling;
    // Fast 8-way unrolled zero of w.residue (384 int32s)
    int32_t* rz = w.residue;
    for (unsigned i = 0; i < PCM_BYTES; i += 8u) {
        rz[i] = 0; rz[i + 1] = 0; rz[i + 2] = 0; rz[i + 3] = 0;
        rz[i + 4] = 0; rz[i + 5] = 0; rz[i + 6] = 0; rz[i + 7] = 0;
    }
    int32_t dc[24] = {};
    const int16_t* cur = levels;
    restore_dc(w, mb, cur, scaling, qmod, qshift, dc, bypass);
    if (mb.transform8) inverse8(w, mb, cur, scaling, qmod[0], qshift[0], bypass);
    inverse4(w, mb, cur, scaling, qmod, qshift, dc, bypass);
}
