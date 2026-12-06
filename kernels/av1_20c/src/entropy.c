#include "bits.h"

/* AV1 specification section 8.2. The window holds complemented input bits. */
void av1_entropy_init(Av1Entropy *r, const uint8_t *data, size_t size, unsigned adapt) {
    av1_zero(r, sizeof(*r));
    r->bits.data = data;
    r->bits.size = size;
    r->adapt = adapt;
    if (!size || size > INT32_MAX / 8) {
        r->bits.status = size ? AV1_CAPACITY : AV1_TRUNCATED;
        return;
    }
    unsigned take = size == 1 ? 8 : 15;
    r->remaining = (int32_t)(size * 8) - 15;
    r->value = 32767u ^ (av1_bits(&r->bits, take) << (15 - take));
    r->range = 32768;
}

static unsigned decode(Av1Entropy *r, const uint16_t *cdf, unsigned n) {
    if (r->bits.status != AV1_OK) return 0;
    uint32_t high = r->range, low = 0;
    unsigned k;
    for (k = 0; k < n; ++k) {
        low = (((r->range >> 8) * ((32768u - cdf[k]) >> 6)) >> 1) + 4 * (n - 1 - k);
        if (r->value >= low) break;
        high = low;
    }
    if (k == n || high <= low || r->value >= high) {
        r->bits.status = AV1_INVALID;
        return 0;
    }
    unsigned bits = 15 - av1_log2(high - low);
    unsigned take = r->remaining > 0 ? av1_min(bits, (unsigned)r->remaining) : 0;
    uint32_t input = av1_bits(&r->bits, take) << (bits - take);
    r->range = (high - low) << bits;
    r->value = input ^ (((r->value - low + 1) << bits) - 1);
    r->remaining -= (int32_t)bits;
    ++r->symbols;
    if (r->remaining < -14) r->bits.status = AV1_INVALID;
    return k;
}

unsigned av1_symbol(Av1Entropy *r, uint16_t *cdf, unsigned n) {
    if (n < 2 || n > 16 || cdf[n - 1] != 32768 || cdf[n] > 32) {
        r->bits.status = AV1_INVALID;
        return 0;
    }
    unsigned symbol = decode(r, cdf, n);
    if (r->adapt && r->bits.status == AV1_OK) {
        unsigned rate = 3 + (cdf[n] > 15) + (cdf[n] > 31) + av1_min(av1_log2(n), 2);
        for (unsigned i = 0; i < n - 1; ++i) {
            unsigned p = cdf[i];
            cdf[i] = (uint16_t)(i < symbol ? p - (p >> rate) : p + ((32768u - p) >> rate));
        }
        if (cdf[n] < 32) ++cdf[n];
    }
    return symbol;
}

uint32_t av1_literal(Av1Entropy *r, unsigned width) {
    static const uint16_t half[2] = {16384, 32768};
    uint32_t value = 0;
    if (width > 32) {
        r->bits.status = AV1_INVALID;
        return 0;
    }
    for (unsigned i = 0; i < width; ++i) value = (value << 1) | decode(r, half, 2);
    return value;
}

enum Av1Status av1_entropy_finish(const Av1Entropy *r) {
    if (r->bits.status != AV1_OK) return r->bits.status;
    size_t position = r->bits.byte * 8 + r->bits.bit;
    unsigned rewind = av1_min(15, (unsigned)(r->remaining + 15));
    if (position < rewind) return AV1_INVALID;
    position -= rewind;
    uint8_t mask = (uint8_t)(128u >> (position & 7));
    size_t byte = position / 8;
    if (byte >= r->bits.size || (r->bits.data[byte++] & ((mask << 1) - 1)) != mask)
        return AV1_INVALID;
    for (; byte < r->bits.size; ++byte)
        if (r->bits.data[byte]) return AV1_INVALID;
    return AV1_OK;
}
