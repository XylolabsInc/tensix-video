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
constexpr int16_t ZERO_COEFF16[16] = {};

static unsigned chroma_qp(int value) {
    constexpr uint8_t high[] = {
        29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39
    };
    if (value < 0) return 0;
    if (value < 30) return value;
    return high[value > 51 ? 21 : value - 30];
}

static unsigned factor4(unsigned pos, unsigned weight, unsigned qp) {
    unsigned x = pos & 1, y = (pos >> 2) & 1;
    return (unsigned(NORM4[qp % 6][x == y ? x : 2]) << (8 + qp / 6)) | weight;
}

static unsigned factor8(unsigned pos, unsigned weight, unsigned qp) {
    unsigned x = pos % 4, y = (pos / 8) % 4;
    return (unsigned(NORM8[qp % 6][CLASS8[y][x]]) << (8 + qp / 6)) | weight;
}

static unsigned block_origin4(unsigned plane, unsigned raster) {
    unsigned width = plane ? 2 : 4, stride = width * 4;
    return plane_offset(plane) + 4 * (raster % width + stride * (raster / width));
}

static void restore_dc(Work& w, const H264Mb& mb, const int16_t*& cur,
                       const H264Scaling& scaling, const unsigned* qp, int32_t* dc, bool bypass) {
    if (!mb.dc_mask) return;
    const int16_t* y_dc = nullptr;
    const int16_t* c_dc[2] = {nullptr, nullptr};
    if (mb.dc_mask & 1u) { y_dc = cur; cur += 16; }
    if (mb.dc_mask & 2u) { c_dc[0] = cur; cur += 4; }
    if (mb.dc_mask & 4u) { c_dc[1] = cur; cur += 4; }
    if (bypass) {
        if (y_dc) for (unsigned i = 0; i < 16; ++i) dc[SCAN4[i]] = y_dc[i];
        if (c_dc[0]) for (unsigned i = 0; i < 4; ++i) dc[16 + i] = c_dc[0][i];
        if (c_dc[1]) for (unsigned i = 0; i < 4; ++i) dc[20 + i] = c_dc[1][i];
        return;
    }
    unsigned base = is_intra(mb) ? 0 : 3;
    Tiles tiles(3);
    for (unsigned i = 0; i < 16; ++i) {
        tiles.at(0, SCAN4[i], 0) = y_dc ? y_dc[i] : 0;
    }
    tiles.at(1, 0, 0) = factor4(0, scaling.scale4[base][0], qp[0]);
    for (unsigned p = 1; p < 3; ++p) {
        const int16_t* cp = c_dc[p - 1];
        for (unsigned i = 0; i < 4; ++i) {
            tiles.at(0, 16 + i, p) = cp ? cp[i] : 0;
        }
        tiles.at(1, 16, p) = factor4(0, scaling.scale4[base + p][0], qp[p]);
    }
    const auto* out = tiles.run(w, DcTransform);
    for (unsigned i = 0; i < 16; ++i) dc[i] = out[tile_word(i, 0)];
    for (unsigned p = 1; p < 3; ++p) {
        for (unsigned i = 0; i < 4; ++i) {
            dc[12 + 4 * p + i] = out[tile_word(16 + i, p)];
        }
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
                     const H264Scaling& scaling, const unsigned* qp, const int32_t* dc,
                     bool bypass) {
    Block4 blocks[24];
    unsigned count = 0;
    for (unsigned i = mb.transform8 ? 16 : 0; i < 24; ++i) {
        unsigned plane = i < 16 ? 0 : 1 + (i - 16) / 4;
        unsigned raster = plane ? i % 4 : luma_raster(i);
        bool replace_dc = plane || mb.kind == H264_I16;
        unsigned nz = plane ? i : raster;
        bool has_ac = plane == 0 ? ((mb.cbp & 15u) && mb.nz[nz]) : ((mb.cbp & 32u) && mb.nz[nz]);
        const int16_t* cptr = ZERO_COEFF16;
        if (has_ac) {
            cptr = cur;
            cur += 16;
        }
        if (mb.nz[nz] || (replace_dc && dc[plane ? i : raster])) {
            blocks[count++] = {cptr, plane, block_origin4(plane, raster),
                               dc[plane ? i : raster], replace_dc};
        }
    }
    if (!count) return;
    if (bypass) {
        for (unsigned b = 0; b < count; ++b) {
            const auto& block = blocks[b];
            unsigned stride = block.plane ? 8 : 16;
            for (unsigned i = 0; i < 16; ++i) {
                unsigned pos = SCAN4[i];
                w.residue[block.origin + (pos / 4) * stride + pos % 4] =
                    i == 0 && block.replace_dc ? block.dc : block.coefficients[i];
            }
        }
        return;
    }
    unsigned base = is_intra(mb) ? 0 : 3;
    Tiles tiles(3);
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        for (unsigned i = 0; i < 16; ++i) {
            unsigned pos = SCAN4[i];
            bool dc_only = i == 0 && block.replace_dc;
            tiles.at(0, pos, b) = dc_only ? block.dc : block.coefficients[i];
            tiles.at(1, pos, b) = dc_only ? (16 << 8) | 1 :
                factor4(pos, scaling.scale4[base + block.plane][i], qp[block.plane]);
        }
    }
    const auto* out = tiles.run(w, Residual4);
    for (unsigned b = 0; b < count; ++b) {
        const auto& block = blocks[b];
        unsigned stride = block.plane ? 8 : 16;
        for (unsigned pos = 0; pos < 16; ++pos) {
            w.residue[block.origin + (pos / 4) * stride + pos % 4] = out[tile_word(pos, b)];
        }
    }
    Tiles::release();
}

static void inverse8(Work& w, const H264Mb& mb, const int16_t*& cur,
                     const H264Scaling& scaling, bool bypass) {
    unsigned blocks[4], count = 0;
    const int16_t* ptrs[4];
    for (unsigned b = 0; b < 4; ++b) {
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
            unsigned b = blocks[i], origin = (b / 2) * 128 + (b % 2) * 8;
            const int16_t* lv = ptrs[i];
            for (unsigned k = 0; k < 64; ++k) {
                unsigned pos = SCAN8[k];
                w.residue[origin + (pos / 8) * 16 + pos % 8] = lv[k];
            }
        }
        return;
    }
    Tiles rows(3);
    for (unsigned b = 0; b < count; ++b) {
        const int16_t* lv = ptrs[b];
        for (unsigned i = 0; i < 64; ++i) {
            unsigned pos = SCAN8[i], lane = 8 * b + pos / 8;
            rows.at(0, pos % 8, lane) = lv[i];
            rows.at(1, pos % 8, lane) = factor8(pos, scaling.scale8[!is_intra(mb)][i], mb.qp);
        }
    }
    const auto* row_out = rows.run(w, Residual8Rows);
    for (unsigned b = 0; b < count; ++b) {
        for (unsigned y = 0; y < 8; ++y) {
            for (unsigned x = 0; x < 8; ++x) {
                w.residue[64 * b + 8 * y + x] = row_out[tile_word(x, 8 * b + y)];
            }
        }
    }
    Tiles::release();
    Tiles cols(1);
    for (unsigned b = 0; b < count; ++b) {
        for (unsigned y = 0; y < 8; ++y) {
            for (unsigned x = 0; x < 8; ++x) {
                cols.at(0, y, 8 * b + x) = w.residue[64 * b + 8 * y + x];
            }
        }
    }
    for (unsigned i = 0; i < 256; ++i) w.residue[i] = 0;
    const auto* col_out = cols.run(w, Residual8Cols);
    for (unsigned b = 0; b < count; ++b) {
        unsigned block = blocks[b], origin = (block / 2) * 128 + (block % 2) * 8;
        for (unsigned y = 0; y < 8; ++y) {
            for (unsigned x = 0; x < 8; ++x) {
                w.residue[origin + 16 * y + x] = col_out[tile_word(y, 8 * b + x)];
            }
        }
    }
    Tiles::release();
}

static __attribute__((noinline)) void residual(Work& w, const H264Mb& mb, const int16_t* levels, bool bypass) {
    const auto& pps = w.slice;
    const unsigned qp[] = {mb.qp, chroma_qp(mb.qp + pps.chroma_qp[0]),
                           chroma_qp(mb.qp + pps.chroma_qp[1])};
    const H264Scaling& scaling = w.slice.scaling;
    for (auto& sample : w.residue) sample = 0;
    int32_t dc[24] = {};
    const int16_t* cur = levels;
    restore_dc(w, mb, cur, scaling, qp, dc, bypass);
    if (mb.transform8) inverse8(w, mb, cur, scaling, bypass);
    inverse4(w, mb, cur, scaling, qp, dc, bypass);
}
