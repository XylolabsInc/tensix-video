// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#pragma once
#include "annexb.hpp"

namespace h264enc {

#ifndef H264_LARGE_TABLE
#define H264_LARGE_TABLE
#include "../../parsers/h264/cavlc_tables.inc"
#undef H264_LARGE_TABLE
#else
#include "../../parsers/h264/cavlc_tables.inc"
#endif

inline constexpr uint8_t zigzag[16]{0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};

template<class Sink>
inline void write_level(AnnexB<Sink> &b, int value, unsigned suffix, bool first) {
    unsigned code = value > 0 ? unsigned(2 * value - 2) : unsigned(-2 * value - 1);
    if (first) code -= 2;
    if (!suffix && code < 14) {
        b.bits(0, code);
        b.bits(1, 1);
    } else if (!suffix && code < 30) {
        b.bits(1, 15);
        b.bits(code - 14, 4);
    } else if (suffix && code < (15u << suffix)) {
        b.bits(0, code >> suffix);
        b.bits(1, 1);
        b.bits(code, suffix);
    } else {
        b.bits(1, 16);
        b.bits(code - (15u << suffix) - (suffix ? 0 : 15), 12);
    }
}

template<class Sink>
inline void residual(AnnexB<Sink> &b, const int16_t *coefficients, unsigned length, unsigned nc) {
    int level[16];
    unsigned pos[16], count = 0, trailing = 0;
    for (unsigned i = length; i; --i) {
        const unsigned k = i - 1;
        const int v = coefficients[length == 4 ? k : zigzag[k + (length == 15)]];
        if (v) {
            if (count == trailing && trailing < 3 && (v == -1 || v == 1))
                ++trailing;
            level[count] = v;
            pos[count++] = k;
        }
    }
    const unsigned table = length == 4 ? 4 : (nc >= 2) + (nc >= 4) + (nc >= 8);
    b.vlc(coeff_token[table][4 * count + trailing]);
    if (!count)
        return;
    unsigned suffix = count > 10 && trailing < 3;
    for (unsigned i = 0; i < trailing; ++i)
        b.bits(level[i] < 0, 1);
    for (unsigned i = trailing; i < count; ++i) {
        const int value = level[i];
        write_level(b, value, suffix, i == trailing && trailing < 3);
        if (!suffix) suffix = 1;
        if (suffix < 6 && unsigned(value < 0 ? -value : value) > (3u << (suffix - 1)))
            ++suffix;
    }
    unsigned zeros = pos[0] + 1 - count;
    if (count < length)
        b.vlc(length == 4 ? chroma_zeros[count - 1][zeros] : total_zeros[count - 1][zeros]);
    for (unsigned i = 1; i < count && zeros; ++i) {
        const unsigned run = pos[i - 1] - pos[i] - 1;
        b.vlc(run_before[(zeros > 7 ? 7 : zeros) - 1][run]);
        zeros -= run;
    }
}

class Context {
    uint8_t top[max_cols][8], left[8];

    unsigned neighbors(const Record &m, unsigned p, unsigned mb_x, unsigned mb_y,
                       unsigned x, unsigned y) const {
        const unsigned span = p ? 2 : 4, block = block_offset(p);
        const unsigned edge = p ? 4 + 2 * (p - 1) : 0;
        const bool has_a = x || mb_x, has_b = y || mb_y;
        const unsigned a = x ? m.nz[block + y * span + x - 1] : has_a ? left[edge + y] : 0;
        const unsigned b = y ? m.nz[block + (y - 1) * span + x] : has_b ? top[mb_x][edge + x] : 0;
        return has_a && has_b ? (a + b + 1) / 2 : a + b;
    }

    void remember(const Record &m, unsigned x) {
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned span = p ? 2 : 4, block = block_offset(p);
            const unsigned edge = p ? 4 + 2 * (p - 1) : 0;
            for (unsigned i = 0; i < span; ++i) {
                top[x][edge + i] = m.nz[block + (span - 1) * span + i];
                left[edge + i] = m.nz[block + i * span + span - 1];
            }
        }
    }

public:
    template<class Sink>
    void macroblock(AnnexB<Sink> &b, const Record &m, unsigned x, unsigned y) {
        b.ue(1 + m.luma_mode + 4 * m.chroma_cbp + 12 * m.luma_ac);
        b.ue(m.chroma_mode);
        b.se(0);
        residual(b, m.dc[0], 16, neighbors(m, 0, x, y, 0, 0));
        if (m.luma_ac) {
            for (unsigned i = 0; i < 16; ++i) {
                const unsigned bx = 2 * ((i >> 2) & 1) + (i & 1);
                const unsigned by = 2 * (i >> 3) + ((i >> 1) & 1);
                residual(b, m.ac[4 * by + bx], 15, neighbors(m, 0, x, y, bx, by));
            }
        }
        if (m.chroma_cbp) {
            for (unsigned p = 1; p < 3; ++p)
                residual(b, m.dc[p], 4, 0);
        }
        if (m.chroma_cbp == 2) {
            for (unsigned p = 1; p < 3; ++p) {
                for (unsigned i = 0; i < 4; ++i) {
                    residual(b, m.ac[block_offset(p) + i], 15,
                             neighbors(m, p, x, y, i & 1, i >> 1));
                }
            }
        }
        remember(m, x);
    }
};

template<class Sink, class Records>
inline void write_access_unit(Sink &sink, Records &records, const Picture &p, unsigned level) {
    AnnexB<Sink> bits(sink);
    parameter_sets(bits, p, level);
    start_slice(bits, p);
    Context context;
    records.begin();
    for (unsigned y = 0; y < p.rows(); ++y) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            context.macroblock(bits, records.next(), x, y);
            records.release();
        }
    }
    bits.finish();
}

}  // namespace h264enc
