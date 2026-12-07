// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

/* VP9 sections 9.2 and 9.3. Split EOB=0 fast path + 100% register-resident tokens_nonzero. */
static __attribute__((noinline)) void zero_i16_fast(int16_t *dst, unsigned count)
{
    uint8_t *p = (uint8_t *)dst;
    unsigned bytes = count << 1;
    if ((uintptr_t)p & 2u) {
        *(uint16_t *)p = 0;
        p += 2;
        bytes -= 2;
    }
    uint32_t *w = (uint32_t *)p;
    unsigned words = bytes >> 2;
    while (words >= 8) {
        w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 0;
        w[4] = 0; w[5] = 0; w[6] = 0; w[7] = 0;
        w += 8;
        words -= 8;
    }
    while (words--) *w++ = 0;
    if (bytes & 2u) *(uint16_t *)w = 0;
}

/* Compact out-of-line refill (only runs ~1 in 18 bools!) keeps tokens_nonzero small & 100% register-resident. */
static __attribute__((noinline)) int32_t bool_refill_fast(Vp9Bool *b, uint32_t *p_val,
                                                          int32_t buffered, const uint8_t **p_next,
                                                          const uint8_t **p_end)
{
    const uint8_t *next = *p_next;
    const uint8_t *end = *p_end;
    if (__builtin_expect((unsigned)(end - next) >= 3u, 1)) {
        uint32_t w = ((uint32_t)next[0] << 16) | ((uint32_t)next[1] << 8) | next[2];
        *p_val |= w << -buffered;
        *p_next = next + 3;
        return buffered + 24;
    }
    b->value = *p_val;
    b->buffered = buffered;
    b->next = next;
    vp9_bool_refill_slow(b);
    *p_val = b->value;
    *p_next = b->next;
    *p_end = b->end;
    return b->buffered;
}

#define FAST_BOOL(prob_expr, out_bit) do { \
    uint32_t _prob = (prob_expr); \
    uint32_t _split = 1u + (((range - 1u) * _prob) >> 8); \
    uint32_t _thresh = _split << 24; \
    uint32_t _bit = value >= _thresh; \
    if (_bit) { range -= _split; value -= _thresh; } else { range = _split; } \
    unsigned _shift = (unsigned)__builtin_clz(range) - 24u; \
    range <<= _shift; \
    value <<= _shift; \
    buffered -= (int32_t)_shift; \
    if (__builtin_expect(buffered < 0, 0)) { \
        buffered = bool_refill_fast(&w->bits, &value, buffered, &next, &end); \
        if (__builtin_expect(w->bits.status != VP9_OK, 0)) goto done_tokens; \
    } \
    (out_bit) = _bit; \
} while (0)

#pragma GCC push_options
#pragma GCC optimize("O2")

static __attribute__((noinline)) unsigned tokens_nonzero(
    TileWork *w, unsigned tx, unsigned type, const uint8_t *model,
    uint32_t (*counts)[2], unsigned ctx)
{
    static const uint8_t energy_class[] = {0,1,2,3,3,4,4,5,5,5,5};
    static const uint8_t base[] = {0,1,2,3,4,5,7,11,19,35,67};
    static const uint8_t lengths[] = {1,2,3,4,5,14};
    static const uint8_t suffix[6][14] = {
        {159}, {165,145}, {173,148,140}, {176,155,140,135},
        {180,157,141,134,130}, {254,254,254,252,249,243,230,196,177,153,140,133,130,129}
    };
    Record *record = &((FrameWork *)w->user)->entropy.outgoing;
    int16_t *dst = record->tokens + record->samples;
    const StaticTables *tables = rom;
    const ScanStep *scan = tables->scan + tables->scan_offset[tx][type == ADST_ADST ? DCT_DCT : type];
    const unsigned size = 16u << (2 * tx);
    unsigned c = 0, check_eob = 0, nonzero = 0, cleared = 0;
    uint8_t energy[1024];

    uint32_t range = w->bits.range;
    uint32_t value = w->bits.value;
    int32_t buffered = w->bits.buffered;
    const uint8_t *next = w->bits.next;
    const uint8_t *end = w->bits.end;

    for (;;) {
        const ScanStep *step = scan + c;
        unsigned off = step->band_offset + 3 * ctx;
        const uint8_t *p = model + off;
        uint32_t (*cnt)[2] = counts ? counts + off : 0;
        if (check_eob) {
            unsigned more;
            FAST_BOOL(p[0], more);
            if (cnt) ++cnt[0][more];
            if (!more) break;
        }
        if (c == 1 && !cleared) {
            int16_t dc0 = dst[0];
            zero_i16_fast(dst, size);
            dst[0] = dc0;
            cleared = 1;
        }
        unsigned token;
        FAST_BOOL(p[1], token);
        if (cnt) ++cnt[1][token];
        if (token) {
            unsigned pivot = p[2];
            unsigned large;
            FAST_BOOL(pivot, large);
            if (cnt) ++cnt[2][large];
            if (large) {
                const uint8_t *row = tables->pareto[pivot];
                int node = 0;
                do {
                    unsigned bit;
                    FAST_BOOL(row[node >> 1], bit);
                    node = token_suffix_tree[node + bit];
                } while (node > 0);
                token = (unsigned)-node;
            }
            unsigned extra = 0;
            if (token >= 5) {
                const uint8_t *prob = suffix[token - 5], *pend = prob + lengths[token - 5];
                do {
                    unsigned bit;
                    FAST_BOOL(*prob++, bit);
                    extra = (extra << 1) | bit;
                } while (prob != pend);
            }
            unsigned sign;
            FAST_BOOL(128u, sign);
            int magnitude = (int)(base[token] + extra);
            dst[step->raster] = (int16_t)(sign ? -magnitude : magnitude);
            ++nonzero;
        } else if (!cleared) {
            dst[step->raster] = 0;
        }
        energy[step->raster] = energy_class[token];
        check_eob = token != 0;
        if (++c == size) break;
        ctx = (1u + energy[step[1].neighbor0] + energy[step[1].neighbor1]) >> 1;
    }

done_tokens:
    w->bits.range = range;
    w->bits.value = value;
    w->bits.buffered = buffered;
    w->bits.next = next;
    w->bits.end = end;
    w->tile->nonzero_tokens += nonzero;
    return c;
}

static __attribute__((noinline)) unsigned tokens(TileWork *w, const Vp9Block *b, unsigned plane, unsigned x4,
                                                 unsigned y4, unsigned tx, unsigned type)
{
    if (__builtin_expect(w->bits.status != VP9_OK, 0)) return 0;
    unsigned ctx = dc_context(w, plane, x4, y4, 1u << tx);
    const uint8_t *model = &w->s->probs.coef[tx][plane != 0][b->inter][0][0][0];
    uint32_t (*counts)[2] = w->counts ? w->counts->branch +
        ((uintptr_t)model - (uintptr_t)&w->s->probs) : 0;
    unsigned off = 3u * ctx;
    unsigned more = vp9_bool_step(&w->bits, model[off]);
    if (counts) ++counts[off][more];
    if (!more) return 0;
    return tokens_nonzero(w, tx, type, model, counts, ctx);
}
#pragma GCC pop_options
#undef FAST_BOOL
