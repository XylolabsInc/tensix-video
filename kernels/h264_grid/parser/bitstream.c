// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("O2")
#endif

void h264_zero(void *data, size_t size)
{
    uint8_t *p = (uint8_t *)data;
    while (size && ((uintptr_t)p & 3u)) {
        *p++ = 0;
        --size;
    }
    uint32_t *w = (uint32_t *)p;
    while (size >= 16u) {
        w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 0;
        w += 4;
        size -= 16u;
    }
    while (size >= 4u) {
        *w++ = 0;
        size -= 4u;
    }
    p = (uint8_t *)w;
    while (size--)
        *p++ = 0;
}

int h264_clip(int value, int low, int high)
{
    if (value < low)
        return low;
    return value > high ? high : value;
}

int32_t h264_asr(int32_t value, unsigned shift)
{
    return value >= 0 ? value >> shift : -1 - ((-1 - value) >> shift);
}

const char *h264_status(H264Status status)
{
    static const char *const names[] = {
        "ok", "end", "invalid bitstream", "insufficient caller storage",
        "missing parameter set or reference", "unsupported profile or format",
        "PAFF/MBAFF", "FMO", "ASO or slice overlap", "redundant picture",
        "unsupported NAL or slice syntax",
        "unsupported chroma format (requires 4:2:0)", "unsupported bit depth (requires 8-bit)",
        "auxiliary coded picture (NAL unit type 19)"
    };
    return (unsigned)status < sizeof(names) / sizeof(names[0]) ?
        names[status] : "unknown parser error";
}

static uint32_t start_code(const uint8_t *data, uint32_t size, uint32_t pos,
                           uint32_t *payload)
{
    uint32_t zeros = 0;
    for (; pos < size; ++pos) {
        unsigned byte = data[pos];
        if (byte == 1 && zeros >= 2) {
            *payload = pos + 1;
            return pos - zeros;
        }
        zeros = byte ? 0 : zeros + 1;
    }
    return size;
}

H264Status h264_next_nal(const uint8_t *data, uint32_t size, uint32_t *pos,
                         H264Nal *nal)
{
    uint32_t header, next, unused;
    unsigned byte;
    if (*pos >= size)
        return H264_END;
    if (start_code(data, size, *pos, &header) == size)
        return H264_INVALID;
    if (header == size)
        return H264_INVALID;
    next = start_code(data, size, header + 1, &unused);
    *pos = next;
    while (next > header + 1 && data[next - 1] == 0)
        --next;
    byte = data[header];
    nal->ebsp = data + header + 1;
    nal->size = next - header - 1;
    nal->type = byte & 31;
    nal->ref_idc = (byte >> 5) & 3;
    if (byte & 128)
        return H264_INVALID;
    return H264_OK;
}

H264Status h264_rbsp(const H264Nal *nal, uint8_t *dst, uint32_t capacity,
                     uint32_t *size)
{
    uint32_t i, out = 0;
    unsigned zeros = 0;
    for (i = 0; i < nal->size; ++i) {
        unsigned byte = nal->ebsp[i];
        if (zeros == 2 && byte <= 3) {
            if (byte != 3 || (i + 1 < nal->size && nal->ebsp[i + 1] > 3))
                return H264_INVALID;
            zeros = 0;
            continue;
        }
        if (out == capacity)
            return H264_SPACE;
        dst[out++] = (uint8_t)byte;
        zeros = byte ? 0 : zeros + 1;
    }
    *size = out;
    return H264_OK;
}

static inline uint8_t bits_byte_const(const H264Bits *b, uint32_t idx)
{
    if (idx >= b->win_base && idx < b->win_end)
        return b->data[idx - b->win_base];
    return b->fetch(b->ctx, idx);
}

void h264_bits_refill_slow(H264Bits *b)
{
    while (b->bits_left <= 24u && b->byte_pos < b->size) {
        uint32_t idx = b->byte_pos;
        uint8_t byte;
        if (idx >= b->win_base && idx < b->win_end) {
            byte = b->data[idx - b->win_base];
        } else {
            byte = b->fetch(b->ctx, idx);
            uint32_t base = idx & ~(H264_RBSP_WIN_BYTES - 1u);
            uint32_t end = base + H264_RBSP_WIN_BYTES;
            b->win_base = base;
            b->win_end = end < b->size ? end : b->size;
        }
        b->bit_buf |= (uint32_t)byte << (24u - b->bits_left);
        b->bits_left = (uint8_t)(b->bits_left + 8u);
        b->byte_pos = idx + 1u;
    }
}

H264Bits h264_bits(const uint8_t *data, uint32_t size)
{
    H264Bits b = { data, size, 0, H264_OK, 0, 0, 0, size, 0, 0, 0, {0, 0, 0} };
    if (size > UINT32_MAX / 8)
        b.error = H264_SPACE;
    return b;
}

H264Bits h264_bits_stream(const uint8_t *win, H264ByteFn fetch, void *ctx,
                          uint32_t size, uint32_t win_base, uint32_t win_end)
{
    H264Bits b = { win, size, 0, H264_OK, fetch, ctx, win_base, win_end, 0, 0, 0, {0, 0, 0} };
    if (size > UINT32_MAX / 8)
        b.error = H264_SPACE;
    return b;
}

unsigned h264_bit(H264Bits *b)
{
    h264_bits_refill(b);
    if (__builtin_expect(b->bits_left == 0u, 0)) {
        b->error = H264_INVALID;
        return 0;
    }
    unsigned bit = b->bit_buf >> 31;
    b->bit_buf <<= 1;
    --b->bits_left;
    return bit;
}

uint8_t h264_read_byte_aligned(H264Bits *b)
{
    h264_bits_refill(b);
    if (__builtin_expect(b->bits_left < 8u, 0)) {
        b->error = H264_INVALID;
        return 0;
    }
    uint8_t v = (uint8_t)(b->bit_buf >> 24);
    b->bit_buf <<= 8;
    b->bits_left = (uint8_t)(b->bits_left - 8u);
    return v;
}

void h264_read_bytes_aligned(H264Bits *b, uint8_t *dst, unsigned n)
{
    while (b->bits_left >= 8u && n) {
        *dst++ = (uint8_t)(b->bit_buf >> 24);
        b->bit_buf <<= 8;
        b->bits_left = (uint8_t)(b->bits_left - 8u);
        --n;
    }
    if (!n)
        return;
    if (__builtin_expect(b->byte_pos + n > b->size, 0)) {
        b->error = H264_INVALID;
        return;
    }
    while (n) {
        if (b->byte_pos < b->win_base || b->byte_pos >= b->win_end) {
            (void)b->fetch(b->ctx, b->byte_pos);
            uint32_t base = b->byte_pos & ~(H264_RBSP_WIN_BYTES - 1u);
            uint32_t end = base + H264_RBSP_WIN_BYTES;
            b->win_base = base;
            b->win_end = end < b->size ? end : b->size;
        }
        uint32_t avail = b->win_end - b->byte_pos;
        unsigned chunk = n < avail ? n : (unsigned)avail;
        const uint8_t *src = b->data + (b->byte_pos - b->win_base);
        unsigned rem = chunk;
        if ((((uintptr_t)src | (uintptr_t)dst) & 3u) == 0u) {
            const uint32_t *sw = (const uint32_t *)src;
            uint32_t *dw = (uint32_t *)dst;
            while (rem >= 16u) {
                dw[0] = sw[0]; dw[1] = sw[1]; dw[2] = sw[2]; dw[3] = sw[3];
                dw += 4; sw += 4; rem -= 16u;
            }
            while (rem >= 4u) {
                *dw++ = *sw++;
                rem -= 4u;
            }
            src = (const uint8_t *)sw;
            dst = (uint8_t *)dw;
        }
        while (rem--)
            *dst++ = *src++;
        b->byte_pos += chunk;
        n -= chunk;
    }
}

uint32_t h264_u(H264Bits *b, unsigned n)
{
    if (!n)
        return 0;
    if (__builtin_expect(n > 24u, 0)) {
        uint32_t hi = h264_u(b, 16u);
        return (hi << (n - 16u)) | h264_u(b, n - 16u);
    }
    if (b->bits_left < n)
        h264_bits_refill_slow(b);
    if (__builtin_expect(b->bits_left < n, 0)) {
        b->error = H264_INVALID;
        b->bit_buf = 0;
        b->bits_left = 0;
        return 0;
    }
    uint32_t v = b->bit_buf >> (32u - n);
    b->bit_buf <<= n;
    b->bits_left = (uint8_t)(b->bits_left - n);
    return v;
}

uint32_t h264_ue(H264Bits *b)
{
    h264_bits_refill(b);
    if (__builtin_expect(b->bit_buf != 0u, 1)) {
        unsigned zeros = (unsigned)__builtin_clz(b->bit_buf);
        if (__builtin_expect(zeros < b->bits_left, 1)) {
            unsigned consume = zeros + 1u;
            b->bit_buf = consume == 32u ? 0u : (b->bit_buf << consume);
            b->bits_left = (uint8_t)(b->bits_left - consume);
            if (!zeros)
                return 0;
            return ((uint32_t)1 << zeros) - 1u + h264_u(b, zeros);
        }
    }
    unsigned zeros = 0;
    while (!h264_bit(b)) {
        if (b->error || ++zeros >= 32) {
            b->error = H264_INVALID;
            return 0;
        }
    }
    return ((uint32_t)1 << zeros) - 1u + h264_u(b, zeros);
}

unsigned h264_ue_max(H264Bits *b, unsigned max)
{
    uint32_t value = h264_ue(b);
    if (value > max) {
        b->error = H264_INVALID;
        return 0;
    }
    return value;
}

int32_t h264_se(H264Bits *b)
{
    uint32_t value = h264_ue(b);
    return value & 1 ? (int32_t)((value >> 1) + 1) : -(int32_t)(value >> 1);
}

int h264_se_range(H264Bits *b, int low, int high)
{
    int32_t value = h264_se(b);
    if (value < low || value > high) {
        b->error = H264_INVALID;
        return 0;
    }
    return (int)value;
}

int h264_more(const H264Bits *b)
{
    uint32_t pos = h264_bits_pos(b);
    uint32_t byte = pos >> 3;
    unsigned tail = 8u - (pos & 7u);
    if (b->error || byte >= b->size)
        return 0;
    if (byte < b->size - 1u)
        return 1;
    return (bits_byte_const(b, byte) & ((1u << tail) - 1u)) != (1u << (tail - 1u));
}

H264Status h264_trailing(H264Bits *b)
{
    if (h264_bit(b) != 1u)
        return H264_INVALID;
    while (h264_bits_pos(b) & 7u) {
        if (h264_bit(b))
            return H264_INVALID;
    }
    return h264_bits_pos(b) / 8u == b->size ? b->error : H264_INVALID;
}

H264Mb *h264_pic_mb(const H264Picture *p, uint32_t addr)
{
    if (p->mb_window_rows == 1)
        return &p->mb[addr % p->width];
    if (p->mb_window_rows == 2)
        return &p->mb_rows[(addr / p->width) & 1][addr % p->width];
    return &p->mb[addr];
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
