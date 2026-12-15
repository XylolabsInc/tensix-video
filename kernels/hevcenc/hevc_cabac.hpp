// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_annexb.hpp"
#include "hevc_cabac_tables.inc"

namespace hevcenc {

struct HevcCabacLut {
    uint8_t next_mps[128];
    uint8_t next_lps[128];
    uint8_t renorm[256];
};

constexpr HevcCabacLut make_hevc_cabac_lut() {
    HevcCabacLut lut{};
    for (unsigned st = 0; st < 128; ++st) {
        const unsigned p = st >> 1;
        const unsigned m = st & 1u;
        lut.next_mps[st] = uint8_t((unsigned(trans_mps[p]) << 1) | m);
        lut.next_lps[st] = uint8_t((unsigned(trans_lps[p]) << 1) | (p == 0 ? (m ^ 1u) : m));
    }
    lut.renorm[0] = 8;
    for (unsigned r = 1; r < 256; ++r) {
        unsigned s = 0, v = r;
        while (v < 256) { v <<= 1; ++s; }
        lut.renorm[r] = uint8_t(s);
    }
    return lut;
}
inline constexpr HevcCabacLut hevc_cabac_lut = make_hevc_cabac_lut();

template<class Sink>
struct HevcCabac {
    NalWriter<Sink> &nal;
    uint8_t ctx_st[num_contexts]{};  // packed: (state << 1) | mps
    uint32_t low = 0;
    uint32_t range = 510;
    int bits_left = 9;
    int buffered_byte = -1;
    uint32_t num_buffered = 0;

    void init(bool is_p, int slice_qp) {
        const unsigned itype = is_p ? 1u : 0u;
        const int qp = clamp_int(slice_qp, 0, 51);
        for (unsigned i = 0; i < num_contexts; ++i) {
            const int iv = int(init_table[itype][i]);
            const int slope = (iv >> 4) * 5 - 45;
            const int offset = ((iv & 15) << 3) - 16;
            const int pre = clamp_int(((slope * qp) >> 4) + offset, 1, 126);
            if (pre >= 64) {
                ctx_st[i] = uint8_t(((pre - 64) << 1) | 1);
            } else {
                ctx_st[i] = uint8_t((63 - pre) << 1);
            }
        }
        low = 0;
        range = 510;
        bits_left = 9;
        buffered_byte = -1;
        num_buffered = 0;
    }

    void write_byte() {
        const unsigned shift = unsigned(10 - bits_left);
        const uint32_t lead = low >> shift;
        low &= (1u << shift) - 1u;
        bits_left += 8;

        if (buffered_byte < 0) {
            buffered_byte = int(lead & 0xffu);
            return;
        }
        if (lead == 0xffu) {
            ++num_buffered;
        } else if (lead >= 0x100u) {
            nal.put_rbsp_byte(uint8_t((buffered_byte + 1) & 0xff));
            while (num_buffered) {
                nal.put_rbsp_byte(0x00u);
                --num_buffered;
            }
            buffered_byte = int(lead & 0xffu);
        } else {
            nal.put_rbsp_byte(uint8_t(buffered_byte));
            while (num_buffered) {
                nal.put_rbsp_byte(0xffu);
                --num_buffered;
            }
            buffered_byte = int(lead);
        }
    }

    void flush_buffered() {
        if (buffered_byte >= 0) {
            nal.put_rbsp_byte(uint8_t(buffered_byte));
            while (num_buffered) {
                nal.put_rbsp_byte(0xffu);
                --num_buffered;
            }
            buffered_byte = -1;
        }
    }

    inline void encode_decision(unsigned ctx, unsigned bin) {
        const unsigned st = ctx_st[ctx];
        const uint32_t r_lps = range_lps[st >> 1][(range >> 6) & 3u];
        range -= r_lps;
        if (bin != (st & 1u)) {
            low += range;
            range = r_lps;
            ctx_st[ctx] = hevc_cabac_lut.next_lps[st];
            const int s = int(hevc_cabac_lut.renorm[range]);
            range <<= s;
            low <<= s;
            bits_left -= s;
            if (bits_left <= 0) write_byte();
        } else {
            ctx_st[ctx] = hevc_cabac_lut.next_mps[st];
            if (range < 256) {
                range <<= 1;
                low <<= 1;
                if (--bits_left == 0) write_byte();
            }
        }
    }

    inline void encode_bypass(unsigned bin) {
        low <<= 1;
        if (bin) low += range;
        if (--bits_left == 0) write_byte();
    }

    inline void encode_bypass_bits(uint32_t v, unsigned n) {
        for (int i = int(n) - 1; i >= 0; --i)
            encode_bypass((v >> i) & 1u);
    }

    void encode_terminate(unsigned bin) {
        range -= 2;
        if (bin) {
            low += range;
            range = 2;
            const int s = int(hevc_cabac_lut.renorm[range]);
            range <<= s;
            low <<= s;
            bits_left -= s;
            if (bits_left <= 0) write_byte();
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
                if (--bits_left == 0) write_byte();
            }
        }
    }
};

constexpr uint8_t diag_scan_2x2[4] = {0, 2, 1, 3};
constexpr uint8_t diag_scan_4x4[16] = {
    0, 4, 1, 8, 5, 2, 12, 9, 6, 3, 13, 10, 7, 14, 11, 15
};

inline unsigned hevc_scan_pos(unsigned side, unsigned scan, unsigned i) {
    if (scan == 0) return (side == 2) ? diag_scan_2x2[i] : diag_scan_4x4[i];
    if (scan == 2) return (i % side) * side + (i / side);
    return i;
}

constexpr uint8_t sig4_ctx[16] = {
    0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8
};

inline unsigned hevc_sig_ctx(unsigned log2, unsigned scan, unsigned chroma,
                             unsigned x, unsigned y, unsigned neighbors) {
    unsigned ctx = 0;
    if (log2 == 2) {
        ctx = sig4_ctx[4 * y + x];
    } else if (x || y) {
        const unsigned px = x & 3u, py = y & 3u;
        switch (neighbors) {
        case 0: ctx = (px + py == 0) ? 2u : (px + py < 3u ? 1u : 0u); break;
        case 1: ctx = py < 2u ? (2u - py) : 0u; break;
        case 2: ctx = px < 2u ? (2u - px) : 0u; break;
        default: ctx = 2u; break;
        }
        if (chroma) {
            ctx += (log2 == 3) ? 9u : 12u;
        } else {
            ctx += ((x | y) >= 4u) ? 3u : 0u;
            ctx += (log2 == 3) ? (scan == 0 ? 9u : 15u) : 21u;
        }
    }
    return ctx_sig + (chroma ? 27u : 0u) + ctx;
}

inline void split_last_pos(unsigned pos, unsigned &prefix, unsigned &suffix_bits, unsigned &suffix_val) {
    if (pos <= 3) {
        prefix = pos; suffix_bits = 0; suffix_val = 0; return;
    }
    unsigned n = 1;
    while (pos >= (4u << n)) ++n;
    prefix = 2 * n + 2 + ((pos >> n) & 1u);
    suffix_bits = n;
    suffix_val = pos & ((1u << n) - 1u);
}

template<class Sink>
void encode_last_prefix(HevcCabac<Sink> &c, unsigned base, unsigned log2,
                        unsigned chroma, unsigned prefix) {
    const unsigned offset = chroma ? 15u : (3u * (log2 - 2u) + ((log2 - 1u) >> 2));
    const unsigned shift = chroma ? (log2 - 2u) : ((log2 + 1u) >> 2);
    const unsigned stop = 2u * log2 - 1u;
    for (unsigned i = 0; i < prefix; ++i)
        c.encode_decision(base + offset + (i >> shift), 1u);
    if (prefix < stop)
        c.encode_decision(base + offset + (prefix >> shift), 0u);
}

template<class Sink>
void encode_eg_bypass(HevcCabac<Sink> &c, uint32_t v, unsigned k) {
    unsigned len = 0;
    while (v >= (1u << k)) {
        v -= (1u << k);
        ++k;
        ++len;
    }
    for (unsigned i = 0; i < len; ++i) c.encode_bypass(1u);
    c.encode_bypass(0u);
    c.encode_bypass_bits(v, k);
}

template<class Sink>
void encode_level_rem(HevcCabac<Sink> &c, uint32_t rem, unsigned rice) {
    const uint32_t threshold = 4u << rice;
    if (rem < threshold) {
        const uint32_t prefix = rem >> rice;
        for (uint32_t i = 0; i < prefix; ++i) c.encode_bypass(1u);
        c.encode_bypass(0u);
        if (rice) c.encode_bypass_bits(rem & ((1u << rice) - 1u), rice);
    } else {
        c.encode_bypass_bits(0xfu, 4);
        encode_eg_bypass(c, rem - threshold, rice + 1u);
    }
}

// ITU-T H.265 7.3.8.9 mvd_coding (EG1 bypass for abs_mvd_minus2).
template<class Sink>
void encode_mvd_hevc(HevcCabac<Sink> &c, int dx, int dy) {
    const int d[2] = {dx, dy};
    const uint32_t a[2] = {uint32_t(dx < 0 ? -dx : dx), uint32_t(dy < 0 ? -dy : dy)};
    for (int i = 0; i < 2; ++i) c.encode_decision(ctx_mvd0, a[i] > 0 ? 1u : 0u);
    for (int i = 0; i < 2; ++i)
        if (a[i] > 0) c.encode_decision(ctx_mvd1, a[i] > 1 ? 1u : 0u);
    for (int i = 0; i < 2; ++i) {
        if (a[i] > 1) encode_eg_bypass(c, a[i] - 2u, 1u);
        if (a[i] > 0) c.encode_bypass(d[i] < 0 ? 1u : 0u);
    }
}

// ITU-T H.265 7.3.8.11 residual_coding. For inter TUs, is_intra=false -> scan is always diagonal (0).
template<class Sink>
__attribute__((noinline))
void encode_residual_hevc(HevcCabac<Sink> &c, const int16_t *levels,
                          unsigned log2, unsigned chroma, bool is_intra, unsigned intra_mode) {
    const unsigned side = 1u << log2;
    const unsigned group_side = side / 4u;
    const unsigned num_groups = group_side * group_side;

    unsigned scan = 0;
    if (is_intra && (log2 == 2 || (log2 == 3 && !chroma))) {
        if (intra_mode >= 6 && intra_mode <= 14) scan = 2;
        else if (intra_mode >= 22 && intra_mode <= 30) scan = 1;
    }

    uint8_t groups[4], inner[16];
    for (unsigned i = 0; i < num_groups; ++i)
        groups[i] = uint8_t(hevc_scan_pos(group_side, scan, i));
    for (unsigned i = 0; i < 16; ++i)
        inner[i] = uint8_t(hevc_scan_pos(4, scan, i));

    int last_g = -1, last_n = -1;
    unsigned last_x = 0, last_y = 0;
    uint8_t group_nz[4]{};
    for (unsigned g = 0; g < num_groups; ++g) {
        const unsigned grp = groups[g];
        const unsigned gx = grp % group_side, gy = grp / group_side;
        for (unsigned n = 0; n < 16; ++n) {
            const unsigned sx = gx * 4 + (inner[n] & 3u);
            const unsigned sy = gy * 4 + (inner[n] >> 2);
            if (levels[sy * side + sx] != 0) {
                group_nz[grp] = 1;
                last_g = int(g); last_n = int(n);
                last_x = sx; last_y = sy;
            }
        }
    }

    unsigned sig_x = last_x, sig_y = last_y;
    if (scan == 2) { const unsigned tmp = sig_x; sig_x = sig_y; sig_y = tmp; }
    unsigned px, sbx, svx, py, sby, svy;
    split_last_pos(sig_x, px, sbx, svx);
    split_last_pos(sig_y, py, sby, svy);
    encode_last_prefix(c, ctx_last_x, log2, chroma, px);
    encode_last_prefix(c, ctx_last_y, log2, chroma, py);
    if (sbx) c.encode_bypass_bits(svx, sbx);
    if (sby) c.encode_bypass_bits(svy, sby);

    uint8_t coded[4]{};
    unsigned previous_c1 = 1;
    for (int g = last_g; g >= 0; --g) {
        const unsigned grp = groups[g];
        const unsigned gx = grp % group_side, gy = grp / group_side;
        const unsigned nearby = (gx + 1 < group_side ? coded[grp + 1] : 0u) |
                                (gy + 1 < group_side ? (coded[grp + group_side] << 1) : 0u);
        const bool infer_dc = (g != 0 && g != last_g);
        if (infer_dc) {
            const unsigned has_nz = group_nz[grp];
            c.encode_decision(ctx_coded_grp + 2u * chroma + (nearby != 0 ? 1u : 0u), has_nz);
            coded[grp] = uint8_t(has_nz);
            if (!has_nz) continue;
        } else {
            coded[grp] = 1;
        }

        int16_t nz_vals[16];
        unsigned count = 0;
        int n = 15;
        if (g == last_g) {
            const unsigned sx = gx * 4 + (inner[last_n] & 3u);
            const unsigned sy = gy * 4 + (inner[last_n] >> 2);
            nz_vals[count++] = levels[sy * side + sx];
            n = last_n - 1;
        }
        for (; n >= 0; --n) {
            const unsigned sx = gx * 4 + (inner[n] & 3u);
            const unsigned sy = gy * 4 + (inner[n] >> 2);
            const int16_t v = levels[sy * side + sx];
            const bool inferred_one = (n == 0 && infer_dc && count == 0);
            if (!inferred_one)
                c.encode_decision(hevc_sig_ctx(log2, scan, chroma, sx, sy, nearby), v != 0 ? 1u : 0u);
            if (v != 0) nz_vals[count++] = v;
        }

        if (count) {
            const unsigned set = (g != 0 && !chroma ? 2u : 0u) + (previous_c1 == 0 ? 1u : 0u);
            unsigned c1 = 1, first_gt1 = 16;
            for (unsigned i = 0; i < count; ++i) {
                const uint32_t absv = uint32_t(nz_vals[i] < 0 ? -nz_vals[i] : nz_vals[i]);
                if (i < 8) {
                    const unsigned gt1 = absv > 1 ? 1u : 0u;
                    c.encode_decision(ctx_greater1 + 4u * set + (chroma ? 16u : 0u) + c1, gt1);
                    if (gt1 && first_gt1 == 16) first_gt1 = i;
                    c1 = gt1 ? 0u : ((c1 > 0 && c1 < 3) ? c1 + 1u : c1);
                }
            }
            previous_c1 = c1;
            if (first_gt1 != 16) {
                const uint32_t absv = uint32_t(nz_vals[first_gt1] < 0 ? -nz_vals[first_gt1] : nz_vals[first_gt1]);
                c.encode_decision(ctx_greater2 + set + (chroma ? 4u : 0u), absv > 2 ? 1u : 0u);
            }
            for (unsigned i = 0; i < count; ++i)
                c.encode_bypass(nz_vals[i] < 0 ? 1u : 0u);
            unsigned rice = 0;
            for (unsigned i = 0; i < count; ++i) {
                const uint32_t absv = uint32_t(nz_vals[i] < 0 ? -nz_vals[i] : nz_vals[i]);
                const uint32_t base = (i >= 8) ? 1u : (i == first_gt1 ? 3u : 2u);
                if (absv >= base) {
                    encode_level_rem(c, absv - base, rice);
                    if (absv > (3u << rice) && rice < 4) ++rice;
                }
            }
        }
    }
}

inline void derive_mpm(uint8_t cand_a, uint8_t cand_b, uint8_t mpm[3]) {
    if (cand_a == cand_b) {
        if (cand_a < 2) { mpm[0] = 0; mpm[1] = 1; mpm[2] = 26; }
        else {
            mpm[0] = cand_a;
            mpm[1] = uint8_t(2 + ((cand_a + 29) % 32));
            mpm[2] = uint8_t(2 + ((cand_a - 2 + 1) % 32));
        }
    } else {
        mpm[0] = cand_a; mpm[1] = cand_b;
        if (cand_a != 0 && cand_b != 0) mpm[2] = 0;
        else if (cand_a != 1 && cand_b != 1) mpm[2] = 1;
        else mpm[2] = 26;
    }
}

template<class Sink>
void encode_luma_mode(HevcCabac<Sink> &c, uint8_t mode, uint8_t cand_a, uint8_t cand_b) {
    uint8_t mpm[3];
    derive_mpm(cand_a, cand_b, mpm);
    int idx = -1;
    for (int i = 0; i < 3; ++i) if (mpm[i] == mode) { idx = i; break; }
    if (idx >= 0) {
        c.encode_decision(ctx_intra_prev, 1u);
        if (idx == 0) c.encode_bypass(0u);
        else { c.encode_bypass(1u); c.encode_bypass(idx == 2 ? 1u : 0u); }
    } else {
        c.encode_decision(ctx_intra_prev, 0u);
        uint8_t s[3] = {mpm[0], mpm[1], mpm[2]};
        if (s[0] > s[1]) { uint8_t t = s[0]; s[0] = s[1]; s[1] = t; }
        if (s[1] > s[2]) { uint8_t t = s[1]; s[1] = s[2]; s[2] = t; }
        if (s[0] > s[1]) { uint8_t t = s[0]; s[0] = s[1]; s[1] = t; }
        unsigned rem = mode;
        if (rem > s[2]) --rem;
        if (rem > s[1]) --rem;
        if (rem > s[0]) --rem;
        c.encode_bypass_bits(rem, 5);
    }
}

template<class Sink>
void encode_chroma_mode(HevcCabac<Sink> &c, uint8_t chroma_sig) {
    if (chroma_sig == mode_dm) {
        c.encode_decision(ctx_chroma_mode, 0u);
    } else {
        c.encode_decision(ctx_chroma_mode, 1u);
        unsigned code = (chroma_sig == mode_planar) ? 0u :
                        (chroma_sig == mode_vert) ? 1u :
                        (chroma_sig == mode_horiz) ? 2u : 3u;
        c.encode_bypass_bits(code, 2);
    }
}

template<class Sink>
void encode_merge_idx(HevcCabac<Sink> &c, unsigned idx) {
    // max_num_merge_cand = 5: bin 0 context-coded (ctx_merge_idx), remaining TR bypass up to 4.
    if (idx == 0) {
        c.encode_decision(ctx_merge_idx, 0u);
    } else {
        c.encode_decision(ctx_merge_idx, 1u);
        for (unsigned i = 1; i < idx; ++i) c.encode_bypass(1u);
        if (idx < 4) c.encode_bypass(0u);
    }
}

struct HevcCabacState {
    uint8_t above_depth[max_cols]{};
    uint8_t above_skip[max_cols]{};
    uint8_t left_depth = 0;
    uint8_t left_skip = 0;
};

// Write one HEVC independent slice segment covering CTU rows [row0, row1).
template<class Sink, class Records>
bool write_hevc_slice(Sink &sink, Records &records, const Picture &p, unsigned level_idc,
                      unsigned row0, unsigned row1, bool write_headers) {
    if (write_headers && !p.is_p) {
        write_vps(sink, level_idc);
        write_sps(sink, p, level_idc);
        write_pps(sink, p);
    }

    const unsigned cols = p.cols();
    NalWriter<Sink> nal{sink};
    write_slice_header(nal, p, row0 * cols, row0 == 0);

    HevcCabac<Sink> cabac{nal};
    cabac.init(p.is_p != 0, int(p.qp));

    HevcCabacState st{};
    uint8_t left_luma_mode[2] = {mode_dc, mode_dc};

    records.begin();
    for (unsigned y = row0; y < row1; ++y) {
        st.left_depth = 0;
        st.left_skip = 0;
        left_luma_mode[0] = mode_dc;
        left_luma_mode[1] = mode_dc;
        for (unsigned x = 0; x < cols; ++x) {
            const CtuRecord *r = records.next();
            if (!r) return false;

            const unsigned ctx_s = (x > 0 && st.left_depth > 0 ? 1u : 0u) +
                                   (y > row0 && st.above_depth[x] > 0 ? 1u : 0u);
            cabac.encode_decision(ctx_split_cu + ctx_s, r->split_cu);

            if (!p.is_p) {
                // --- I-slice CTU ---
                if (r->split_cu == 0) {
                    const uint8_t cand_a = (x > 0) ? left_luma_mode[0] : mode_dc;
                    encode_luma_mode(cabac, r->luma_mode[0], cand_a, mode_dc);
                    encode_chroma_mode(cabac, r->chroma_mode[0]);

                    const unsigned cbf_cb0 = (r->cbf_u[0] | r->cbf_u[1] | r->cbf_u[2] | r->cbf_u[3]) ? 1u : 0u;
                    const unsigned cbf_cr0 = (r->cbf_v[0] | r->cbf_v[1] | r->cbf_v[2] | r->cbf_v[3]) ? 1u : 0u;
                    cabac.encode_decision(ctx_cbf_c + 0u, cbf_cb0);
                    cabac.encode_decision(ctx_cbf_c + 0u, cbf_cr0);

                    const uint8_t cm = (r->chroma_mode[0] == mode_dm) ? r->luma_mode[0] : r->chroma_mode[0];
                    for (unsigned q = 0; q < 4; ++q) {
                        if (cbf_cb0) cabac.encode_decision(ctx_cbf_c + 1u, r->cbf_u[q]);
                        if (cbf_cr0) cabac.encode_decision(ctx_cbf_c + 1u, r->cbf_v[q]);
                        cabac.encode_decision(ctx_cbf_y + 0u, r->cbf_y[q * 4]);
                        if (r->cbf_y[q * 4])
                            encode_residual_hevc(cabac, r->y_coeff + q * 64, 3, 0, true, r->luma_mode[0]);
                        if (cbf_cb0 && r->cbf_u[q])
                            encode_residual_hevc(cabac, r->u_coeff + q * 16, 2, 1, true, cm);
                        if (cbf_cr0 && r->cbf_v[q])
                            encode_residual_hevc(cabac, r->v_coeff + q * 16, 2, 1, true, cm);
                    }
                    left_luma_mode[0] = left_luma_mode[1] = r->luma_mode[0];
                } else {
                    uint8_t qmode[4];
                    for (unsigned q = 0; q < 4; ++q) {
                        cabac.encode_decision(ctx_part_mode, 1u);
                        uint8_t cand_a = mode_dc, cand_b = mode_dc;
                        if (q == 0) { cand_a = (x > 0) ? left_luma_mode[0] : mode_dc; }
                        else if (q == 1) { cand_a = qmode[0]; }
                        else if (q == 2) { cand_a = (x > 0) ? left_luma_mode[1] : mode_dc; cand_b = qmode[0]; }
                        else { cand_a = qmode[2]; cand_b = qmode[1]; }

                        qmode[q] = r->luma_mode[q];
                        encode_luma_mode(cabac, r->luma_mode[q], cand_a, cand_b);
                        encode_chroma_mode(cabac, r->chroma_mode[q]);

                        cabac.encode_decision(ctx_split_tu + 2u, r->split_tu[q]);
                        cabac.encode_decision(ctx_cbf_c + 0u, r->cbf_u[q]);
                        cabac.encode_decision(ctx_cbf_c + 0u, r->cbf_v[q]);

                        const uint8_t cm = (r->chroma_mode[q] == mode_dm) ? r->luma_mode[q] : r->chroma_mode[q];
                        if (r->split_tu[q] == 0) {
                            cabac.encode_decision(ctx_cbf_y + 1u, r->cbf_y[q * 4]);
                            if (r->cbf_y[q * 4])
                                encode_residual_hevc(cabac, r->y_coeff + q * 64, 3, 0, true, r->luma_mode[q]);
                            if (r->cbf_u[q])
                                encode_residual_hevc(cabac, r->u_coeff + q * 16, 2, 1, true, cm);
                            if (r->cbf_v[q])
                                encode_residual_hevc(cabac, r->v_coeff + q * 16, 2, 1, true, cm);
                        } else {
                            for (unsigned s = 0; s < 4; ++s) {
                                cabac.encode_decision(ctx_cbf_y + 0u, r->cbf_y[q * 4 + s]);
                                if (r->cbf_y[q * 4 + s])
                                    encode_residual_hevc(cabac, r->y_coeff + q * 64 + s * 16, 2, 0, true, r->luma_mode[q]);
                                if (s == 3) {
                                    if (r->cbf_u[q])
                                        encode_residual_hevc(cabac, r->u_coeff + q * 16, 2, 1, true, cm);
                                    if (r->cbf_v[q])
                                        encode_residual_hevc(cabac, r->v_coeff + q * 16, 2, 1, true, cm);
                                }
                            }
                        }
                    }
                    left_luma_mode[0] = qmode[1];
                    left_luma_mode[1] = qmode[3];
                }
                st.left_skip = 0;
                st.above_skip[x] = 0;
            } else {
                // --- P-slice 16x16 CU ---
                const unsigned ctx_sk = (x > 0 && st.left_skip ? 1u : 0u) +
                                        (y > row0 && st.above_skip[x] ? 1u : 0u);
                const bool is_skip = (r->cu_kind == cu_pskip);
                cabac.encode_decision(ctx_skip + ctx_sk, is_skip ? 1u : 0u);

                if (is_skip) {
                    encode_merge_idx(cabac, r->merge_idx);
                    left_luma_mode[0] = left_luma_mode[1] = mode_dc;
                } else if (r->cu_kind == cu_intra) {
                    cabac.encode_decision(ctx_pred_mode, 1u);  // MODE_INTRA
                    // 16x16 CU (> MinCbSizeY=8): part_mode NOT coded for Intra.
                    const uint8_t cand_a = (x > 0) ? left_luma_mode[0] : mode_dc;
                    encode_luma_mode(cabac, r->luma_mode[0], cand_a, mode_dc);
                    encode_chroma_mode(cabac, r->chroma_mode[0]);

                    const unsigned cbf_cb0 = (r->cbf_u[0] | r->cbf_u[1] | r->cbf_u[2] | r->cbf_u[3]) ? 1u : 0u;
                    const unsigned cbf_cr0 = (r->cbf_v[0] | r->cbf_v[1] | r->cbf_v[2] | r->cbf_v[3]) ? 1u : 0u;
                    cabac.encode_decision(ctx_cbf_c + 0u, cbf_cb0);
                    cabac.encode_decision(ctx_cbf_c + 0u, cbf_cr0);

                    const uint8_t cm = (r->chroma_mode[0] == mode_dm) ? r->luma_mode[0] : r->chroma_mode[0];
                    for (unsigned q = 0; q < 4; ++q) {
                        if (cbf_cb0) cabac.encode_decision(ctx_cbf_c + 1u, r->cbf_u[q]);
                        if (cbf_cr0) cabac.encode_decision(ctx_cbf_c + 1u, r->cbf_v[q]);
                        cabac.encode_decision(ctx_cbf_y + 0u, r->cbf_y[q * 4]);
                        if (r->cbf_y[q * 4])
                            encode_residual_hevc(cabac, r->y_coeff + q * 64, 3, 0, true, r->luma_mode[0]);
                        if (cbf_cb0 && r->cbf_u[q])
                            encode_residual_hevc(cabac, r->u_coeff + q * 16, 2, 1, true, cm);
                        if (cbf_cr0 && r->cbf_v[q])
                            encode_residual_hevc(cabac, r->v_coeff + q * 16, 2, 1, true, cm);
                    }
                    left_luma_mode[0] = left_luma_mode[1] = r->luma_mode[0];
                } else {
                    // Inter: PART_2Nx2N / PART_2NxN / PART_Nx2N
                    cabac.encode_decision(ctx_pred_mode, 0u);  // MODE_INTER
                    if (r->part_mode == 0u) {
                        cabac.encode_decision(ctx_part_mode, 1u);  // PART_2Nx2N
                        const bool is_merge = (r->cu_kind == cu_pmerge);
                        cabac.encode_decision(ctx_merge, is_merge ? 1u : 0u);
                        if (is_merge) {
                            encode_merge_idx(cabac, r->merge_idx);
                            // For PART_2Nx2N + merge_flag==1, rqt_root_cbf is inferred 1 (NOT coded).
                        } else {
                            encode_mvd_hevc(cabac, r->mvd_x, r->mvd_y);
                            cabac.encode_decision(ctx_mvp, r->mvp_flag);
                            cabac.encode_decision(ctx_root_cbf, r->root_cbf);
                        }
                    } else {
                        cabac.encode_decision(ctx_part_mode, 0u);
                        cabac.encode_decision(ctx_part_mode1, r->part_mode == 1u ? 1u : 0u);
                        // PU 0
                        const bool m0 = (r->merge_flag2 & 1u) != 0;
                        cabac.encode_decision(ctx_merge, m0 ? 1u : 0u);
                        if (m0) {
                            encode_merge_idx(cabac, r->merge_idx);
                        } else {
                            encode_mvd_hevc(cabac, r->mvd_x, r->mvd_y);
                            cabac.encode_decision(ctx_mvp, r->mvp_flag);
                        }
                        // PU 1
                        const bool m1 = (r->merge_flag2 & 2u) != 0;
                        cabac.encode_decision(ctx_merge, m1 ? 1u : 0u);
                        if (m1) {
                            encode_merge_idx(cabac, r->merge_idx2);
                        } else {
                            encode_mvd_hevc(cabac, r->mvd2_x, r->mvd2_y);
                            cabac.encode_decision(ctx_mvp, r->mvp_flag2);
                        }
                        // For PART_2NxN / PART_Nx2N, rqt_root_cbf is ALWAYS coded.
                        cabac.encode_decision(ctx_root_cbf, r->root_cbf);
                    }
                    if (r->root_cbf) {
                        // Transform tree at depth=0, log2=4 > MaxTbLog2SizeY=3 -> auto-split to 4x 8x8 TUs.
                        const unsigned cbf_cb0 = (r->cbf_u[0] | r->cbf_u[1] | r->cbf_u[2] | r->cbf_u[3]) ? 1u : 0u;
                        const unsigned cbf_cr0 = (r->cbf_v[0] | r->cbf_v[1] | r->cbf_v[2] | r->cbf_v[3]) ? 1u : 0u;
                        cabac.encode_decision(ctx_cbf_c + 0u, cbf_cb0);
                        cabac.encode_decision(ctx_cbf_c + 0u, cbf_cr0);
                        for (unsigned q = 0; q < 4; ++q) {
                            if (cbf_cb0) cabac.encode_decision(ctx_cbf_c + 1u, r->cbf_u[q]);
                            if (cbf_cr0) cabac.encode_decision(ctx_cbf_c + 1u, r->cbf_v[q]);
                            cabac.encode_decision(ctx_cbf_y + 0u, r->cbf_y[q * 4]);
                            if (r->cbf_y[q * 4])
                                encode_residual_hevc(cabac, r->y_coeff + q * 64, 3, 0, false, 0);
                            if (cbf_cb0 && r->cbf_u[q])
                                encode_residual_hevc(cabac, r->u_coeff + q * 16, 2, 1, false, 0);
                            if (cbf_cr0 && r->cbf_v[q])
                                encode_residual_hevc(cabac, r->v_coeff + q * 16, 2, 1, false, 0);
                        }
                    }
                    left_luma_mode[0] = left_luma_mode[1] = mode_dc;
                }
                st.left_skip = is_skip ? 1u : 0u;
                st.above_skip[x] = is_skip ? 1u : 0u;
            }

            st.left_depth = r->split_cu;
            st.above_depth[x] = r->split_cu;
            const bool last_ctu = (y + 1 == row1 && x + 1 == cols);
            cabac.encode_terminate(last_ctu ? 1u : 0u);
            records.release();
        }
    }
    return true;
}

template<class Sink, class Records>
bool write_hevc_access_unit(Sink &sink, Records &records, const Picture &p, unsigned level_idc) {
    return write_hevc_slice(sink, records, p, level_idc, 0, p.rows(), true);
}

}  // namespace hevcenc
