// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("O2")
#endif

typedef uint8_t VlcNode[2];

#include "cavlc_tables.inc"
#include "cabac_init.inc"
#include "cabac_range.inc"

static const uint8_t renorm_shift[256] = {
    0, 8, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};

static const uint8_t next_mps[128] = {
      2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
     18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
     34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
     50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
     66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
     82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97,
     98, 99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,
    114,115,116,117,118,119,120,121,122,123,124,125,124,125,126,127,
};

static const uint8_t next_lps_state[128] = {
      1,  0,  0,  1,  2,  3,  4,  5,  4,  5,  8,  9,  8,  9, 10, 11,
     12, 13, 14, 15, 16, 17, 18, 19, 18, 19, 22, 23, 22, 23, 24, 25,
     26, 27, 26, 27, 30, 31, 30, 31, 32, 33, 32, 33, 36, 37, 36, 37,
     38, 39, 38, 39, 42, 43, 42, 43, 44, 45, 44, 45, 46, 47, 48, 49,
     48, 49, 50, 51, 52, 53, 52, 53, 54, 55, 54, 55, 56, 57, 58, 59,
     58, 59, 60, 61, 60, 61, 60, 61, 62, 63, 64, 65, 64, 65, 66, 67,
     66, 67, 66, 67, 68, 69, 68, 69, 70, 71, 70, 71, 70, 71, 72, 73,
     72, 73, 72, 73, 74, 75, 74, 75, 74, 75, 76, 77, 76, 77,126,127,
};

static inline void zero_coeff_block(int16_t *out, unsigned count)
{
    uint32_t *w;
    unsigned words;
    if (count == 15u) {
        w = (uint32_t *)(out - 1);
        words = 8u;
    } else {
        w = (uint32_t *)out;
        words = count >> 1;
    }
    while (words >= 8u) {
        w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 0;
        w[4] = 0; w[5] = 0; w[6] = 0; w[7] = 0;
        w += 8;
        words -= 8u;
    }
    while (words--)
        *w++ = 0;
}

static inline int vlc(H264Bits *b, const VlcNode *tree)
{
    unsigned next = 0;
    uint32_t bit_buf = b->bit_buf;
    unsigned bits_left = b->bits_left;
    do {
        if (bits_left == 0u) {
            b->bit_buf = 0; b->bits_left = 0;
            h264_bits_refill_slow(b);
            bit_buf = b->bit_buf; bits_left = b->bits_left;
            if (__builtin_expect(bits_left == 0u, 0)) {
                b->error = H264_INVALID;
                return 0;
            }
        }
        unsigned bit = bit_buf >> 31;
        bit_buf <<= 1;
        --bits_left;
        next = tree[next][bit];
        if (__builtin_expect(next == 255u, 0)) {
            b->bit_buf = bit_buf; b->bits_left = (uint8_t)bits_left;
            b->error = H264_INVALID;
            return 0;
        }
    } while (next < 128u);
    b->bit_buf = bit_buf;
    b->bits_left = (uint8_t)bits_left;
    return (int)next - 128;
}

int h264_cavlc_residual(H264Bits *b, int nc, int max, int16_t *out,
                        unsigned stride)
{
    int16_t levels[16];
    unsigned prefix, suffix, code, abs_level;
    int table = nc < 0 ? 4 : nc < 2 ? 0 : nc < 4 ? 1 : nc < 8 ? 2 : 3;
    int token = vlc(b, coeff_token[table]);
    int total = token >> 2, trailing = token & 3, i, zeros, pos;
    unsigned suffix_len = total > 10 && trailing < 3;
    if (__builtin_expect(b->error != H264_OK || total > max, 0)) {
        b->error = H264_INVALID;
        return 0;
    }
    if (!total)
        return 0;
    if (stride == 1u)
        zero_coeff_block(out, (unsigned)max);
    if (trailing) {
        uint32_t signs = h264_u(b, (unsigned)trailing);
        for (i = 0; i < trailing; ++i)
            levels[i] = ((signs >> (trailing - 1 - i)) & 1u) ? -1 : 1;
    } else {
        i = 0;
    }
    for (; i < total; ++i) {
        h264_bits_refill(b);
        if (__builtin_expect(b->bit_buf != 0u, 1)) {
            prefix = (unsigned)__builtin_clz(b->bit_buf);
            if (__builtin_expect(prefix < b->bits_left && prefix <= 19u, 1)) {
                unsigned consume = prefix + 1u;
                b->bit_buf = consume == 32u ? 0u : (b->bit_buf << consume);
                b->bits_left = (uint8_t)(b->bits_left - consume);
            } else {
                goto slow_prefix;
            }
        } else {
        slow_prefix:
            prefix = 0;
            while (!h264_bit(b)) {
                if (b->error || ++prefix > 19) {
                    b->error = H264_INVALID;
                    return 0;
                }
            }
        }
        suffix = prefix >= 15 ? prefix - 3 :
                 prefix == 14 && !suffix_len ? 4 : suffix_len;
        code = ((prefix > 15 ? 15 : prefix) << suffix_len) + (suffix ? h264_u(b, suffix) : 0u);
        if (prefix >= 15 && !suffix_len)
            code += 15;
        if (prefix >= 16)
            code += (1u << (prefix - 3)) - 4096;
        if (i == trailing && trailing < 3)
            code += 2;
        abs_level = (code >> 1) + 1;
        if (abs_level > 32767u + (code & 1)) {
            b->error = H264_INVALID;
            return 0;
        }
        levels[i] = (int16_t)((code & 1) ? -(int)abs_level : (int)abs_level);
        if (!suffix_len)
            suffix_len = 1;
        if (suffix_len < 6 && abs_level > (3u << (suffix_len - 1)))
            ++suffix_len;
    }
    zeros = total == max ? 0 : vlc(b, max == 4 ? chroma_zero[total - 1] :
                                                total_zero[total - 1]);
    if (__builtin_expect(b->error != H264_OK || zeros > max - total, 0)) {
        b->error = H264_INVALID;
        return 0;
    }
    pos = total + zeros - 1;
    for (i = 0; i < total; ++i) {
        int run = i + 1 < total && zeros ? vlc(b, run_before[zeros > 6 ? 6 : zeros - 1]) : 0;
        out[(unsigned)pos * stride] = levels[i];
        if (__builtin_expect(b->error != H264_OK || run > zeros, 0)) {
            b->error = H264_INVALID;
            return 0;
        }
        pos -= run + 1;
        zeros -= run;
    }
    return total;
}

void h264_cabac_restart(H264Cabac *c)
{
    c->range = 510;
    c->offset = h264_u(&c->bits, 9);
    if (c->offset >= c->range)
        c->bits.error = H264_INVALID;
}

void h264_cabac_init(H264Cabac *c, const H264Slice *s)
{
    const int8_t (*init)[2] = context_init[s->type == H264_I ? 0 : s->cabac_init + 1];
    unsigned i;
    for (i = 0; i < 460; ++i) {
        int pre = h264_clip(h264_asr(init[i][0] * s->qp, 4) + init[i][1], 1, 126);
        c->context[i] = (uint8_t)(pre < 64 ? 2 * (63 - pre) : 2 * (pre - 64) + 1);
    }
    c->bins = 0;
    h264_cabac_restart(c);
}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
static unsigned cabac_renorm_n(H264Cabac *c, unsigned range, unsigned offset, unsigned bin)
{
    unsigned sh = renorm_shift[range];
    h264_bits_refill(&c->bits);
    if (__builtin_expect(c->bits.bits_left < sh, 0)) {
        c->bits.error = H264_INVALID;
        c->bits.bit_buf = 0;
        c->bits.bits_left = 0;
        c->range = range;
        c->offset = offset;
        return bin;
    }
    c->range = range << sh;
    c->offset = (offset << sh) | (c->bits.bit_buf >> (32u - sh));
    c->bits.bit_buf <<= sh;
    c->bits.bits_left = (uint8_t)(c->bits.bits_left - sh);
    return bin;
}

/* Leaf fast path for single-bin syntax calls (inlines 1-bit MPS renorm!). */
unsigned h264_cabac_decision(H264Cabac *c, unsigned idx)
{
    unsigned st = c->context[idx];
    unsigned range = c->range;
    unsigned offset = c->offset;
    unsigned lps = range_lps[st >> 1][(range >> 6) & 3u];
    range -= lps;
    ++c->bins;
    if (__builtin_expect(offset < range, 1)) {
        unsigned bin = st & 1u;
        c->context[idx] = next_mps[st];
        if (__builtin_expect(range >= 256u, 1)) {
            c->range = range;
            return bin;
        }
        if (__builtin_expect(c->bits.bits_left != 0u, 1)) {
            c->range = range << 1;
            c->offset = (offset << 1) | (c->bits.bit_buf >> 31);
            c->bits.bit_buf <<= 1;
            --c->bits.bits_left;
            return bin;
        }
        return cabac_renorm_n(c, range, offset, bin);
    }
    c->context[idx] = next_lps_state[st];
    return cabac_renorm_n(c, lps, offset - range, (st & 1u) ^ 1u);
}

unsigned h264_cabac_bypass(H264Cabac *c)
{
    if (__builtin_expect(c->bits.bits_left == 0u, 0))
        h264_bits_refill_slow(&c->bits);
    ++c->bins;
    if (__builtin_expect(c->bits.bits_left == 0u, 0)) {
        c->bits.error = H264_INVALID;
        return 0;
    }
    unsigned offset = (c->offset << 1) | (c->bits.bit_buf >> 31);
    c->bits.bit_buf <<= 1;
    --c->bits.bits_left;
    unsigned range = c->range;
    unsigned bin = offset >= range;
    c->offset = bin ? offset - range : offset;
    return bin;
}

unsigned h264_cabac_terminate(H264Cabac *c)
{
    unsigned range = c->range - 2u;
    ++c->bins;
    if (c->offset >= range)
        return 1u;
    if (__builtin_expect(range >= 256u, 1)) {
        c->range = range;
        return 0u;
    }
    return cabac_renorm_n(c, range, c->offset, 0u);
}

unsigned h264_cabac_egk(H264Cabac *c, unsigned k)
{
    unsigned value = 0;
    while (h264_cabac_bypass(c)) {
        if (k == 16u || c->bits.error) {
            c->bits.error = H264_INVALID;
            return 0;
        }
        value += 1u << k++;
    }
    while (k--)
        value += h264_cabac_bypass(c) << k;
    return value;
}

/* Compact register-resident CABAC refill helper for h264_cabac_residual. */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static void res_refill(H264Bits *b, uint32_t *bit_buf, unsigned *bits_left)
{
    b->bit_buf = *bit_buf;
    b->bits_left = (uint8_t)*bits_left;
    h264_bits_refill(b);
    *bit_buf = b->bit_buf;
    *bits_left = b->bits_left;
}

static inline unsigned res_dec(H264Cabac *c, uint8_t *ctx, unsigned idx,
                               unsigned *prange, unsigned *poffset,
                               uint32_t *pbuf, unsigned *pleft, uint32_t *pbins)
{
    unsigned st = ctx[idx];
    unsigned range = *prange;
    unsigned offset = *poffset;
    unsigned lps = range_lps[st >> 1][(range >> 6) & 3u];
    range -= lps;
    ++(*pbins);
    if (__builtin_expect(offset < range, 1)) {
        unsigned bin = st & 1u;
        ctx[idx] = next_mps[st];
        if (range < 256u) {
            if (__builtin_expect(*pleft == 0u, 0))
                res_refill(&c->bits, pbuf, pleft);
            if (__builtin_expect(*pleft == 0u, 0)) {
                c->bits.error = H264_INVALID;
            } else {
                range <<= 1;
                offset = (offset << 1) | (*pbuf >> 31);
                *pbuf <<= 1;
                --(*pleft);
            }
        }
        *prange = range;
        *poffset = offset;
        return bin;
    }
    ctx[idx] = next_lps_state[st];
    offset -= range;
    range = lps;
    unsigned sh = renorm_shift[range];
    if (__builtin_expect(*pleft < sh, 0))
        res_refill(&c->bits, pbuf, pleft);
    if (__builtin_expect(*pleft < sh, 0)) {
        c->bits.error = H264_INVALID;
        *pbuf = 0;
        *pleft = 0;
    } else {
        range <<= sh;
        offset = (offset << sh) | (*pbuf >> (32u - sh));
        *pbuf <<= sh;
        *pleft -= sh;
    }
    *prange = range;
    *poffset = offset;
    return (st & 1u) ^ 1u;
}

static inline unsigned res_bypass(H264Cabac *c, unsigned range, unsigned *poffset,
                                  uint32_t *pbuf, unsigned *pleft, uint32_t *pbins)
{
    if (__builtin_expect(*pleft == 0u, 0))
        res_refill(&c->bits, pbuf, pleft);
    ++(*pbins);
    if (__builtin_expect(*pleft == 0u, 0)) {
        c->bits.error = H264_INVALID;
        return 0u;
    }
    unsigned offset = (*poffset << 1) | (*pbuf >> 31);
    *pbuf <<= 1;
    --(*pleft);
    if (offset >= range) {
        *poffset = offset - range;
        return 1u;
    }
    *poffset = offset;
    return 0u;
}

int h264_cabac_residual(H264Cabac *c, unsigned cat, unsigned cbf_context,
                        unsigned count, int16_t *out)
{
    static const uint16_t sig_base[] = {105,120,134,149,152,402};
    static const uint16_t last_base[] = {166,181,195,210,213,417};
    static const uint16_t level_base[] = {227,237,247,257,266,426};
    uint8_t pos[64];
    uint8_t *ctx = c->context;
    unsigned range = c->range;
    unsigned offset = c->offset;
    uint32_t bit_buf = c->bits.bit_buf;
    unsigned bits_left = c->bits.bits_left;
    uint32_t bins = c->bins;
    unsigned i, num = 0, eq1 = 0, gt1 = 0;
    int n;
    if (cat != 5u && !res_dec(c, ctx, 85u + 4u * cat + cbf_context,
                              &range, &offset, &bit_buf, &bits_left, &bins)) {
        c->range = range; c->offset = offset; c->bins = bins;
        c->bits.bit_buf = bit_buf; c->bits.bits_left = (uint8_t)bits_left;
        return 0;
    }
    zero_coeff_block(out, count);
    {
        unsigned sb = sig_base[cat];
        unsigned lb = last_base[cat];
        if (cat == 5u) {
            for (i = 0; i + 1u < count; ++i) {
                if (res_dec(c, ctx, sb + sig8[i][0], &range, &offset, &bit_buf, &bits_left, &bins)) {
                    if (res_dec(c, ctx, lb + sig8[i][1], &range, &offset, &bit_buf, &bits_left, &bins))
                        break;
                    pos[num++] = (uint8_t)i;
                }
            }
        } else {
            for (i = 0; i + 1u < count; ++i) {
                if (res_dec(c, ctx, sb + i, &range, &offset, &bit_buf, &bits_left, &bins)) {
                    if (res_dec(c, ctx, lb + i, &range, &offset, &bit_buf, &bits_left, &bins))
                        break;
                    pos[num++] = (uint8_t)i;
                }
            }
        }
    }
    pos[num++] = (uint8_t)i;
    {
        unsigned lbase = level_base[cat];
        unsigned limit = cat == 3u ? 3u : 4u;
        for (n = (int)num - 1; n >= 0; --n) {
            unsigned first = gt1 ? 0u : eq1 < 3u ? 1u + eq1 : 4u;
            unsigned abs_level = 1u;
            unsigned sign;
            if (res_dec(c, ctx, lbase + first, &range, &offset, &bit_buf, &bits_left, &bins)) {
                unsigned lctx = lbase + 5u + (gt1 < limit ? gt1 : limit);
                abs_level = 2u;
                while (abs_level < 15u &&
                       res_dec(c, ctx, lctx, &range, &offset, &bit_buf, &bits_left, &bins))
                    ++abs_level;
                if (abs_level == 15u) {
                    unsigned k = 0u, val = 0u;
                    while (res_bypass(c, range, &offset, &bit_buf, &bits_left, &bins)) {
                        if (k == 16u || c->bits.error) {
                            c->bits.error = H264_INVALID;
                            c->range = range; c->offset = offset; c->bins = bins;
                            c->bits.bit_buf = bit_buf; c->bits.bits_left = (uint8_t)bits_left;
                            return 0;
                        }
                        val += 1u << k++;
                    }
                    while (k--)
                        val += res_bypass(c, range, &offset, &bit_buf, &bits_left, &bins) << k;
                    abs_level += val;
                }
                ++gt1;
            } else {
                ++eq1;
            }
            sign = res_bypass(c, range, &offset, &bit_buf, &bits_left, &bins);
            if (__builtin_expect(abs_level > 32767u + sign, 0)) {
                c->bits.error = H264_INVALID;
                c->range = range; c->offset = offset; c->bins = bins;
                c->bits.bit_buf = bit_buf; c->bits.bits_left = (uint8_t)bits_left;
                return 0;
            }
            out[pos[n]] = (int16_t)(sign ? -(int)abs_level : (int)abs_level);
        }
    }
    c->range = range;
    c->offset = offset;
    c->bins = bins;
    c->bits.bit_buf = bit_buf;
    c->bits.bits_left = (uint8_t)bits_left;
    return (int)num;
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
