// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "annexb.hpp"
#include "pixels.hpp"

namespace h264enc {

#include "cabac_tables.inc"

inline constexpr uint8_t cabac_zigzag[16]{0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};

struct CabacLut {
    uint8_t next_mps[128];
    uint8_t next_lps[128];
    uint8_t renorm[256];
};

constexpr CabacLut make_cabac_lut() {
    CabacLut lut{};
    for (unsigned st = 0; st < 128; ++st) {
        const unsigned p = st >> 1;
        const unsigned m = st & 1u;
        lut.next_mps[st] = uint8_t((unsigned(transition_mps[p]) << 1) | m);
        lut.next_lps[st] = uint8_t((unsigned(transition_lps[p]) << 1) | (p == 0 ? (m ^ 1u) : m));
    }
    lut.renorm[0] = 8;
    for (unsigned r = 1; r < 256; ++r) {
        unsigned s = 0, v = r;
        while (v < 256) {
            v <<= 1;
            ++s;
        }
        lut.renorm[r] = uint8_t(s);
    }
    return lut;
}
inline constexpr CabacLut cabac_lut = make_cabac_lut();

template<class Sink>
class CabacCoder {
    AnnexB<Sink> &b;
    uint8_t ctx_st[460];  // packed: (state << 1) | mps
    uint32_t low = 0;
    uint32_t range = 510;
    int bits_left = 9;
    int buffered_byte = -1;
    uint32_t num_buffered = 0;
    uint32_t bins = 0;

    void write_byte() {
        const unsigned shift = unsigned(10 - bits_left);
        const uint32_t lead = low >> shift;
        low &= (1u << shift) - 1u;
        bits_left += 8;

        if (buffered_byte < 0) {
            // Very first byte: bit 8 is the dropped first_bit, bits 7..0 are byte 0.
            buffered_byte = int(lead & 0xffu);
            return;
        }
        if (lead == 0xffu) {
            ++num_buffered;
        } else if (lead >= 0x100u) {
            b.rbsp_byte(uint8_t((buffered_byte + 1) & 0xff));
            while (num_buffered) {
                b.rbsp_byte(0x00u);
                --num_buffered;
            }
            buffered_byte = int(lead & 0xffu);
        } else {
            b.rbsp_byte(uint8_t(buffered_byte));
            while (num_buffered) {
                b.rbsp_byte(0xffu);
                --num_buffered;
            }
            buffered_byte = int(lead);
        }
    }

    void flush_buffered() {
        if (buffered_byte >= 0) {
            b.rbsp_byte(uint8_t(buffered_byte));
            while (num_buffered) {
                b.rbsp_byte(0xffu);
                --num_buffered;
            }
            buffered_byte = -1;
        }
    }

    inline void renorm_multi() {
        if (range < 256) {
            const int s = int(cabac_lut.renorm[range]);
            range <<= s;
            low <<= s;
            bits_left -= s;
            if (bits_left <= 0)
                write_byte();
        }
    }

public:
    explicit CabacCoder(AnnexB<Sink> &annexb) : b(annexb) {}

    uint32_t bin_count() const { return bins; }

    void init(bool is_p, int slice_qp) {
        const unsigned col = is_p ? 2u : 0u;  // I slice or P slice cabac_init_idc=0
        const int qp = clamp_int(slice_qp, 0, 51);
        for (unsigned i = 0; i < 460; ++i) {
            const int m = cabac_init[i][col];
            const int n = cabac_init[i][col + 1];
            const int pre = clamp_int(floor_shift(m * qp, 4) + n, 1, 126);
            if (pre <= 63) {
                ctx_st[i] = uint8_t((63 - pre) << 1);
            } else {
                ctx_st[i] = uint8_t(((pre - 64) << 1) | 1);
            }
        }
        low = 0;
        range = 510;
        bits_left = 9;
        buffered_byte = -1;
        num_buffered = 0;
        bins = 0;
    }

    inline void decision(unsigned ctx, unsigned bin) {
        ++bins;
        const unsigned st = ctx_st[ctx];
        const unsigned r_lps = range_lps[st >> 1][(range >> 6) & 3u];
        range -= r_lps;
        if (bin != (st & 1u)) {
            low += range;
            range = r_lps;
            ctx_st[ctx] = cabac_lut.next_lps[st];
            const int s = int(cabac_lut.renorm[range]);
            range <<= s;
            low <<= s;
            bits_left -= s;
            if (bits_left <= 0)
                write_byte();
        } else {
            ctx_st[ctx] = cabac_lut.next_mps[st];
            if (range < 256) {
                range <<= 1;
                low <<= 1;
                if (--bits_left == 0)
                    write_byte();
            }
        }
    }

    inline void bypass(unsigned bin) {
        ++bins;
        low <<= 1;
        if (bin)
            low += range;
        if (--bits_left == 0)
            write_byte();
    }

    void terminate(unsigned bin) {
        ++bins;
        range -= 2;
        if (bin) {
            low += range;
            range = 2;
            renorm_multi();
            const unsigned total_rem = unsigned((buffered_byte < 0 ? 12 : 11) - bits_left);
            low = (low & ~0xffu) | 0x80u;
            low <<= bits_left;
            bits_left = 0;
            write_byte();
            if (total_rem > 8) {
                low <<= 8;
                bits_left = 0;
                write_byte();
            }
            flush_buffered();
        } else {
            if (range < 256) {
                range <<= 1;
                low <<= 1;
                if (--bits_left == 0)
                    write_byte();
            }
        }
    }

    void egk(unsigned val, unsigned k) {
        while (val >= (1u << k)) {
            bypass(1);
            val -= (1u << k);
            ++k;
        }
        bypass(0);
        while (k--)
            bypass((val >> k) & 1u);
    }

    // ITU-T H.264 9.3.4.6: emit cabac_zero_word (0x00 0x00 0x03 in Annex B) if required.
    void pad_zero_words(unsigned num_mbs) {
        const uint64_t lhs = 3ull * uint64_t(bins);
        const uint64_t rhs = 32ull * uint64_t(b.nal_bytes()) + 288ull * uint64_t(num_mbs);
        if (lhs > rhs) {
            const uint64_t extra = (lhs - rhs + 95ull) / 96ull;
            for (uint64_t i = 0; i < extra; ++i) {
                b.raw_byte(0x00);
                b.raw_byte(0x00);
                b.raw_byte(0x03);
            }
        }
    }
};

// Neighbor state retained per MB column (top row) and left MB for CABAC contexts.
struct CabacMbState {
    uint8_t is_skip;
    uint8_t is_intra;
    uint8_t chroma_mode;
    uint8_t luma_cbp;     // 4-bit quadrant mask (0 or 15 for I_16x16)
    uint8_t chroma_cbp;   // 0, 1, or 2
    uint8_t dc_mask;      // bit 0: luma DC nz, bit 1: U DC nz, bit 2: V DC nz
    uint8_t nz_bottom[8]; // bottom 4 luma + 2 U + 2 V 4x4 block nonzero flags
    uint8_t nz_right[8];  // right 4 luma + 2 U + 2 V 4x4 block nonzero flags
    uint16_t abs_mvd_x_bot[2];
    uint16_t abs_mvd_y_bot[2];
    uint16_t abs_mvd_x_rgt[2];
    uint16_t abs_mvd_y_rgt[2];
};

class CabacContext {
    CabacMbState top[max_cols]{};
    CabacMbState left{};

    static unsigned cbf_from_block(const Record &m, unsigned p, unsigned bx, unsigned by) {
        const unsigned span = p ? 2u : 4u;
        return m.nz[block_offset(p) + by * span + bx] != 0 ? 1u : 0u;
    }

    unsigned cbf_ctx(const Record &m, unsigned x, unsigned y,
                     unsigned p, unsigned bx, unsigned by, unsigned dc_bit) const {
        const unsigned is_intra = m.mb_kind == mb_i16 ? 1u : 0u;
        const unsigned edge = p ? 4u + 2u * (p - 1u) : 0u;
        unsigned ca = is_intra, cb = is_intra;
        if (dc_bit) {
            if (x) ca = (left.dc_mask & dc_bit) != 0 ? 1u : 0u;
            if (y) cb = (top[x].dc_mask & dc_bit) != 0 ? 1u : 0u;
        } else {
            if (bx) ca = cbf_from_block(m, p, bx - 1, by);
            else if (x) ca = left.nz_right[edge + by];
            if (by) cb = cbf_from_block(m, p, bx, by - 1);
            else if (y) cb = top[x].nz_bottom[edge + bx];
        }
        return ca + 2u * cb;
    }

    template<unsigned Cat, unsigned Count, class Sink>
    __attribute__((noinline))
    static bool encode_residual_block(CabacCoder<Sink> &c, unsigned cbf_inc,
                                      const int16_t *coeffs) {
        static constexpr uint16_t sig_base[5] = {105, 120, 134, 149, 152};
        static constexpr uint16_t last_base[5] = {166, 181, 195, 210, 213};
        static constexpr uint16_t level_base[5] = {227, 237, 247, 257, 266};

        int16_t nz_vals[16];
        unsigned nz_cnt = 0;
        unsigned sig_mask = 0;
        int last_pos = -1;
        if constexpr (Count == 4) {
            for (unsigned i = 0; i < 4; ++i) {
                const int16_t v = coeffs[i];
                if (v) {
                    sig_mask |= 1u << i;
                    nz_vals[nz_cnt++] = v;
                    last_pos = int(i);
                }
            }
        } else {
            const uint8_t *zz = cabac_zigzag + (Count == 15 ? 1u : 0u);
            for (unsigned i = 0; i < Count; ++i) {
                const int16_t v = coeffs[zz[i]];
                if (v) {
                    sig_mask |= 1u << i;
                    nz_vals[nz_cnt++] = v;
                    last_pos = int(i);
                }
            }
        }
        if (last_pos < 0) {
            c.decision(85 + 4 * Cat + cbf_inc, 0);
            return false;
        }
        c.decision(85 + 4 * Cat + cbf_inc, 1);

        // Significance map (positions 0 .. last_pos, stopping before Count - 1).
        constexpr unsigned sb = sig_base[Cat];
        constexpr unsigned lb = last_base[Cat];
        const unsigned ulast = unsigned(last_pos);
        const unsigned sig_end = (ulast + 1u < Count) ? ulast : (Count - 1u);
        for (unsigned i = 0; i < sig_end; ++i) {
            if ((sig_mask >> i) & 1u) {
                c.decision(sb + i, 1);
                c.decision(lb + i, 0);
            } else {
                c.decision(sb + i, 0);
            }
        }
        if (ulast + 1u < Count) {
            c.decision(sb + ulast, 1);
            c.decision(lb + ulast, 1);
        }

        // Nonzero levels in reverse scan order (visits only nonzero entries).
        unsigned eq1 = 0, gt1 = 0;
        constexpr unsigned lvb = level_base[Cat];
        constexpr unsigned gt1_limit = (Cat == 3) ? 3u : 4u;
        for (int k = int(nz_cnt) - 1; k >= 0; --k) {
            const int v = nz_vals[k];
            const unsigned mag = unsigned(v < 0 ? -v : v);
            const unsigned first_ctx = lvb + (gt1 ? 0u : (eq1 < 3u ? 1u + eq1 : 4u));
            if (mag == 1) {
                c.decision(first_ctx, 0);
                ++eq1;
            } else {
                c.decision(first_ctx, 1);
                const unsigned ctx2 = lvb + 5u + (gt1 < gt1_limit ? gt1 : gt1_limit);
                const unsigned rem = mag - 2;
                const unsigned prefix = rem < 13 ? rem : 13u;
                for (unsigned j = 0; j < prefix; ++j)
                    c.decision(ctx2, 1);
                if (rem < 13)
                    c.decision(ctx2, 0);
                else
                    c.egk(rem - 13u, 0);
                ++gt1;
            }
            c.bypass(v < 0 ? 1u : 0u);
        }
        return true;
    }

    template<class Sink>
    void encode_mvd(CabacCoder<Sink> &c, unsigned base_ctx, int mvd,
                    unsigned abs_a, unsigned abs_b) const {
        const unsigned sum = abs_a + abs_b;
        const unsigned ctx0 = base_ctx + (sum < 3 ? 0u : (sum > 32 ? 2u : 1u));
        const unsigned mag = unsigned(mvd < 0 ? -mvd : mvd);
        if (mag == 0) {
            c.decision(ctx0, 0);
            return;
        }
        c.decision(ctx0, 1);
        const unsigned prefix = mag < 9 ? mag : 9u;
        for (unsigned i = 1; i < prefix; ++i) {
            const unsigned inc = i < 4 ? i + 2u : 6u;
            c.decision(base_ctx + inc, 1);
        }
        if (mag < 9) {
            const unsigned inc = mag < 4 ? mag + 2u : 6u;
            c.decision(base_ctx + inc, 0);
        } else {
            c.egk(mag - 9u, 3);
        }
        c.bypass(mvd < 0 ? 1u : 0u);
    }

    template<class Sink>
    void encode_i16_type(CabacCoder<Sink> &c, const Record &m, unsigned base,
                         bool is_i_slice, unsigned x, unsigned y) const {
        const unsigned inc0 = is_i_slice ? (unsigned(x != 0) + unsigned(y != 0)) : 0u;
        c.decision(base + inc0, 1);              // not I_4x4
        c.terminate(0);                          // not I_PCM
        c.decision(base + (is_i_slice ? 3u : 1u), m.luma_cbp ? 1u : 0u);
        if (m.chroma_cbp == 0) {
            c.decision(base + (is_i_slice ? 4u : 2u), 0);
        } else {
            c.decision(base + (is_i_slice ? 4u : 2u), 1);
            c.decision(base + (is_i_slice ? 5u : 2u), m.chroma_cbp == 2 ? 1u : 0u);
        }
        c.decision(base + (is_i_slice ? 6u : 3u), (m.luma_mode >> 1) & 1u);
        c.decision(base + (is_i_slice ? 7u : 3u), m.luma_mode & 1u);
    }

    template<class Sink>
    void encode_chroma_mode(CabacCoder<Sink> &c, unsigned mode, unsigned x, unsigned y) const {
        const unsigned a = (x && left.is_intra && left.chroma_mode > 0) ? 1u : 0u;
        const unsigned b = (y && top[x].is_intra && top[x].chroma_mode > 0) ? 1u : 0u;
        if (mode == 0) {
            c.decision(64 + a + b, 0);
            return;
        }
        c.decision(64 + a + b, 1);
        for (unsigned i = 1; i < mode; ++i)
            c.decision(67, 1);
        if (mode < 3)
            c.decision(67, 0);
    }

    template<class Sink>
    void encode_inter_cbp(CabacCoder<Sink> &c, const Record &m, unsigned x, unsigned y) const {
        // 4 luma 8x8 quadrant bits (ctxIdxOffset = 73).
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned qx = q & 1u, qy = q >> 1u;
            unsigned ca = 0, cb = 0;
            if (qx) ca = ((m.luma_cbp >> (qy * 2)) & 1u) == 0 ? 1u : 0u;
            else if (x) ca = ((left.luma_cbp >> (qy * 2 + 1)) & 1u) == 0 ? 1u : 0u;
            if (qy) cb = ((m.luma_cbp >> qx) & 1u) == 0 ? 1u : 0u;
            else if (y) cb = ((top[x].luma_cbp >> (2 + qx)) & 1u) == 0 ? 1u : 0u;
            c.decision(73 + ca + 2u * cb, (m.luma_cbp >> q) & 1u);
        }
        // Chroma CBP (ctxIdxOffset = 77 and 81).
        const unsigned ca = x ? left.chroma_cbp : 0u;
        const unsigned cb = y ? top[x].chroma_cbp : 0u;
        const unsigned ctx0 = 77 + (ca != 0 ? 1u : 0u) + 2u * (cb != 0 ? 1u : 0u);
        if (m.chroma_cbp == 0) {
            c.decision(ctx0, 0);
        } else {
            c.decision(ctx0, 1);
            const unsigned ctx1 = 81 + (ca == 2 ? 1u : 0u) + 2u * (cb == 2 ? 1u : 0u);
            c.decision(ctx1, m.chroma_cbp == 2 ? 1u : 0u);
        }
    }

    void remember(const Record &m, unsigned x, uint8_t dc_mask) {
        CabacMbState st{};
        st.is_skip = m.mb_kind == mb_pskip ? 1u : 0u;
        st.is_intra = m.mb_kind == mb_i16 ? 1u : 0u;
        st.chroma_mode = st.is_intra ? m.chroma_mode : 0u;
        st.luma_cbp = st.is_intra ? (m.luma_cbp ? 15u : 0u) : (st.is_skip ? 0u : m.luma_cbp);
        st.chroma_cbp = st.is_skip ? 0u : m.chroma_cbp;
        st.dc_mask = st.is_skip ? 0u : dc_mask;
        if (m.mb_kind == mb_p16) {
            const uint16_t ax = uint16_t(magnitude(m.mvd_x));
            const uint16_t ay = uint16_t(magnitude(m.mvd_y));
            st.abs_mvd_x_bot[0] = st.abs_mvd_x_bot[1] = st.abs_mvd_x_rgt[0] = st.abs_mvd_x_rgt[1] = ax;
            st.abs_mvd_y_bot[0] = st.abs_mvd_y_bot[1] = st.abs_mvd_y_rgt[0] = st.abs_mvd_y_rgt[1] = ay;
        } else if (m.mb_kind == mb_p16x8) {
            const uint16_t ax0 = uint16_t(magnitude(m.mvd_x)), ay0 = uint16_t(magnitude(m.mvd_y));
            const uint16_t ax1 = uint16_t(magnitude(m.mvd2_x)), ay1 = uint16_t(magnitude(m.mvd2_y));
            st.abs_mvd_x_rgt[0] = ax0; st.abs_mvd_y_rgt[0] = ay0;
            st.abs_mvd_x_rgt[1] = ax1; st.abs_mvd_y_rgt[1] = ay1;
            st.abs_mvd_x_bot[0] = st.abs_mvd_x_bot[1] = ax1;
            st.abs_mvd_y_bot[0] = st.abs_mvd_y_bot[1] = ay1;
        } else if (m.mb_kind == mb_p8x16) {
            const uint16_t ax0 = uint16_t(magnitude(m.mvd_x)), ay0 = uint16_t(magnitude(m.mvd_y));
            const uint16_t ax1 = uint16_t(magnitude(m.mvd2_x)), ay1 = uint16_t(magnitude(m.mvd2_y));
            st.abs_mvd_x_bot[0] = ax0; st.abs_mvd_y_bot[0] = ay0;
            st.abs_mvd_x_bot[1] = ax1; st.abs_mvd_y_bot[1] = ay1;
            st.abs_mvd_x_rgt[0] = st.abs_mvd_x_rgt[1] = ax1;
            st.abs_mvd_y_rgt[0] = st.abs_mvd_y_rgt[1] = ay1;
        }
        if (!st.is_skip) {
            for (unsigned p = 0; p < 3; ++p) {
                const unsigned span = p ? 2u : 4u, blk = block_offset(p);
                const unsigned edge = p ? 4u + 2u * (p - 1u) : 0u;
                for (unsigned i = 0; i < span; ++i) {
                    st.nz_bottom[edge + i] = m.nz[blk + (span - 1u) * span + i] != 0 ? 1u : 0u;
                    st.nz_right[edge + i] = m.nz[blk + i * span + span - 1u] != 0 ? 1u : 0u;
                }
            }
        }
        top[x] = st;
        left = st;
    }

public:
    template<class Sink>
    void macroblock(CabacCoder<Sink> &c, const Record &m, unsigned x, unsigned y, bool is_p) {
        if (is_p) {
            const unsigned skip_ctx = 11 + (x && !left.is_skip ? 1u : 0u) + (y && !top[x].is_skip ? 1u : 0u);
            if (m.mb_kind == mb_pskip) {
                c.decision(skip_ctx, 1);
                remember(m, x, 0);
                return;
            }
            c.decision(skip_ctx, 0);
        }

        uint8_t dc_mask = 0;
        if (m.mb_kind == mb_i16) {
            if (is_p) {
                c.decision(14, 1);  // Intra prefix in P slice
                encode_i16_type(c, m, 17, false, x, y);
            } else {
                encode_i16_type(c, m, 3, true, x, y);
            }
            encode_chroma_mode(c, m.chroma_mode, x, y);
            c.decision(60, 0);  // mb_qp_delta = 0 (prev_mb_qp_delta always 0)

            if (encode_residual_block<0, 16>(c, cbf_ctx(m, x, y, 0, 0, 0, 1u), m.dc[0]))
                dc_mask |= 1u;
            if (m.luma_cbp) {
                for (unsigned i = 0; i < 16; ++i) {
                    const unsigned bx = 2 * ((i >> 2) & 1) + (i & 1);
                    const unsigned by = 2 * (i >> 3) + ((i >> 1) & 1);
                    const unsigned bidx = 4 * by + bx;
                    if (!m.nz[bidx])
                        c.decision(85 + 4 * 1 + cbf_ctx(m, x, y, 0, bx, by, 0), 0);
                    else
                        encode_residual_block<1, 15>(c, cbf_ctx(m, x, y, 0, bx, by, 0), m.ac[bidx]);
                }
            }
            if (m.chroma_cbp) {
                for (unsigned p = 1; p < 3; ++p) {
                    const unsigned bit = 1u << p;
                    if (encode_residual_block<3, 4>(c, cbf_ctx(m, x, y, p, 0, 0, bit), m.dc[p]))
                        dc_mask |= uint8_t(bit);
                }
            }
            if (m.chroma_cbp == 2) {
                for (unsigned p = 1; p < 3; ++p) {
                    for (unsigned i = 0; i < 4; ++i) {
                        const unsigned bidx = block_offset(p) + i;
                        if (!m.nz[bidx])
                            c.decision(85 + 4 * 4 + cbf_ctx(m, x, y, p, i & 1u, i >> 1u, 0), 0);
                        else
                            encode_residual_block<4, 15>(c, cbf_ctx(m, x, y, p, i & 1u, i >> 1u, 0),
                                                         m.ac[bidx]);
                    }
                }
            }
        } else {
            if (m.mb_kind == mb_p16) {
                c.decision(14, 0);
                c.decision(15, 0);
                c.decision(16, 0);
                encode_mvd(c, 40, m.mvd_x, x ? left.abs_mvd_x_rgt[0] : 0u, y ? top[x].abs_mvd_x_bot[0] : 0u);
                encode_mvd(c, 47, m.mvd_y, x ? left.abs_mvd_y_rgt[0] : 0u, y ? top[x].abs_mvd_y_bot[0] : 0u);
            } else if (m.mb_kind == mb_p16x8) {
                c.decision(14, 0);
                c.decision(15, 1);
                c.decision(17, 1);
                encode_mvd(c, 40, m.mvd_x, x ? left.abs_mvd_x_rgt[0] : 0u, y ? top[x].abs_mvd_x_bot[0] : 0u);
                encode_mvd(c, 47, m.mvd_y, x ? left.abs_mvd_y_rgt[0] : 0u, y ? top[x].abs_mvd_y_bot[0] : 0u);
                encode_mvd(c, 40, m.mvd2_x, x ? left.abs_mvd_x_rgt[1] : 0u, unsigned(magnitude(m.mvd_x)));
                encode_mvd(c, 47, m.mvd2_y, x ? left.abs_mvd_y_rgt[1] : 0u, unsigned(magnitude(m.mvd_y)));
            } else {
                c.decision(14, 0);
                c.decision(15, 1);
                c.decision(17, 0);
                encode_mvd(c, 40, m.mvd_x, x ? left.abs_mvd_x_rgt[0] : 0u, y ? top[x].abs_mvd_x_bot[0] : 0u);
                encode_mvd(c, 47, m.mvd_y, x ? left.abs_mvd_y_rgt[0] : 0u, y ? top[x].abs_mvd_y_bot[0] : 0u);
                encode_mvd(c, 40, m.mvd2_x, unsigned(magnitude(m.mvd_x)), y ? top[x].abs_mvd_x_bot[1] : 0u);
                encode_mvd(c, 47, m.mvd2_y, unsigned(magnitude(m.mvd_y)), y ? top[x].abs_mvd_y_bot[1] : 0u);
            }
            encode_inter_cbp(c, m, x, y);
            if (m.luma_cbp || m.chroma_cbp) {
                c.decision(60, 0);  // mb_qp_delta = 0
                for (unsigned q = 0; q < 4; ++q) {
                    if (!((m.luma_cbp >> q) & 1u)) continue;
                    const unsigned qx = (q & 1u) * 2u, qy = (q >> 1u) * 2u;
                    for (unsigned sb = 0; sb < 4; ++sb) {
                        const unsigned bx = qx + (sb & 1u), by = qy + (sb >> 1u);
                        const unsigned bidx = 4 * by + bx;
                        if (!m.nz[bidx])
                            c.decision(85 + 4 * 2 + cbf_ctx(m, x, y, 0, bx, by, 0), 0);
                        else
                            encode_residual_block<2, 16>(c, cbf_ctx(m, x, y, 0, bx, by, 0),
                                                         m.ac[bidx]);
                    }
                }
                if (m.chroma_cbp) {
                    for (unsigned p = 1; p < 3; ++p) {
                        const unsigned bit = 1u << p;
                        if (encode_residual_block<3, 4>(c, cbf_ctx(m, x, y, p, 0, 0, bit), m.dc[p]))
                            dc_mask |= uint8_t(bit);
                    }
                }
                if (m.chroma_cbp == 2) {
                    for (unsigned p = 1; p < 3; ++p) {
                        for (unsigned i = 0; i < 4; ++i) {
                            const unsigned bidx = block_offset(p) + i;
                            if (!m.nz[bidx])
                                c.decision(85 + 4 * 4 + cbf_ctx(m, x, y, p, i & 1u, i >> 1u, 0), 0);
                            else
                                encode_residual_block<4, 15>(c, cbf_ctx(m, x, y, p, i & 1u, i >> 1u, 0),
                                                             m.ac[bidx]);
                        }
                    }
                }
            }
        }
        remember(m, x, dc_mask);
    }
};

template<class Sink, class Records>
inline bool write_slice_cabac(Sink &sink, Records &records, const Picture &p, unsigned level,
                              unsigned y0, unsigned y1, bool emit_ps) {
    AnnexB<Sink> bits(sink);
    if (emit_ps && !p.is_p)
        parameter_sets(bits, p, level);
    const unsigned cols = p.cols();
    start_slice(bits, p, y0 * cols);
    bits.cabac_align();

    CabacCoder<Sink> coder(bits);
    coder.init(p.is_p != 0, int(p.qp));
    CabacContext ctx;
    const unsigned slice_rows = y1 - y0;
    const unsigned slice_mbs = slice_rows * cols;

    for (unsigned ry = 0, idx = 0; ry < slice_rows; ++ry) {
        for (unsigned x = 0; x < cols; ++x, ++idx) {
            const Record *m = records.next();
            if (!m)
                return false;
            ctx.macroblock(coder, *m, x, ry, p.is_p != 0);
            records.release();
            coder.terminate(idx + 1 == slice_mbs ? 1u : 0u);
        }
    }
    coder.pad_zero_words(slice_mbs);
    return true;
}

template<class Sink, class Records>
inline bool write_access_unit_cabac(Sink &sink, Records &records, const Picture &p, unsigned level,
                                    unsigned num_slices = 1) {
    const unsigned rows = p.rows();
    if (num_slices < 1) num_slices = 1;
    if (num_slices > rows) num_slices = rows;
    records.begin();
    for (unsigned s = 0; s < num_slices; ++s) {
        const unsigned y0 = (s * rows) / num_slices;
        const unsigned y1 = ((s + 1) * rows) / num_slices;
        if (!write_slice_cabac(sink, records, p, level, y0, y1, s == 0))
            return false;
    }
    return true;
}

}  // namespace h264enc
