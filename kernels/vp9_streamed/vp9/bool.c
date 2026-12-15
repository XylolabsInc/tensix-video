// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

/* The scalar Blackhole ISA includes Zbb. A byte-range lookup is sufficient
 * for the same decoder when built for a core without CLZ. */
#if !defined(__riscv_zbb)
static const uint8_t normalize[256] = {
    0, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};
#endif

static int vp9_bool_fetch(Vp9Bool *b)
{
    if (b->status != VP9_OK || b->cursor >= b->limit || !b->input)
        return 0;
    const uint8_t *ptr = 0;
    uint32_t avail = b->input->fetch(b->input->user, b->cursor, b->limit, &ptr);
    if (!avail || !ptr) {
        b->status = VP9_BOOL_OVERRUN;
        return 0;
    }
    if (avail > b->limit - b->cursor)
        avail = b->limit - b->cursor;
    b->next = ptr;
    b->end = ptr + avail;
    b->cursor += avail;
    return 1;
}

static __attribute__((noinline)) void vp9_bool_refill_slow(Vp9Bool *b)
{
    if (b->status != VP9_OK)
        return;
    int32_t buffered = b->buffered;
    uint32_t value = b->value;
    const uint8_t *next = b->next;
    unsigned available = (unsigned)(b->end - next);

    if (available == 0 && b->cursor < b->limit) {
        if (!vp9_bool_fetch(b))
            return;
        next = b->next;
        available = (unsigned)(b->end - next);
    }

    if (available >= 3) {
        uint32_t word = ((uint32_t)next[0] << 16) | ((uint32_t)next[1] << 8) | next[2];
        value |= word << -buffered;
        b->next = next + 3;
        buffered += 24;
    } else if (available) {
        value |= (uint32_t)*next << (16 - buffered);
        b->next = next + 1;
        buffered += 8;
    } else if (buffered < -8) {
        b->status = VP9_BOOL_OVERRUN;
    }
    b->buffered = buffered;
    b->value = value;
}

static inline __attribute__((always_inline)) uint32_t vp9_bool_step(Vp9Bool *b, uint32_t probability)
{
    uint32_t range = b->range;
    uint32_t value = b->value;
    uint32_t split = 1 + (((range - 1) * probability) >> 8);
    uint32_t threshold = split << 24;
    uint32_t bit = value >= threshold;

    b->calls++;
    if (bit) {
        range -= split;
        value -= threshold;
    } else {
        range = split;
    }

#if defined(__riscv_zbb)
    unsigned shift = (unsigned)__builtin_clz(range) - 24;
#else
    unsigned shift = normalize[range];
#endif
    range <<= shift;
    value <<= shift;
    int32_t buffered = b->buffered - (int32_t)shift;
    b->buffered = buffered;
    b->range = range;
    b->value = value;
    if (__builtin_expect(buffered < 0, 0)) {
        const uint8_t *next = b->next;
        unsigned available = (unsigned)(b->end - next);
        if (__builtin_expect(available >= 3, 1)) {
            uint32_t word = ((uint32_t)next[0] << 16) | ((uint32_t)next[1] << 8) | next[2];
            b->value = value | (word << -buffered);
            b->next = next + 3;
            b->buffered = buffered + 24;
        } else {
            vp9_bool_refill_slow(b);
        }
    }
    return bit;
}

__attribute__((noinline)) uint32_t vp9_read_bool(Vp9Bool *b, uint32_t probability)
{
    return vp9_bool_step(b, probability);
}

static Vp9Status bool_prime(Vp9Bool *b)
{
    if (b->next == b->end && !vp9_bool_fetch(b))
        return b->status = VP9_BOOL_OVERRUN;

    /* The high byte is the code value. The low bytes hold unread bits. */
    b->value = (uint32_t)*b->next++ << 24;
    while (b->buffered < 24) {
        if (b->next == b->end && !vp9_bool_fetch(b))
            break;
        b->buffered += 8;
        b->value |= (uint32_t)*b->next++ << (24 - b->buffered);
    }
    if (b->status != VP9_OK)
        return b->status;
    if (vp9_read_bool(b, 128))
        b->status = VP9_BOOL_MARKER;
    return b->status;
}

Vp9Status vp9_bool_init(Vp9Bool *b, const uint8_t *buf, uint32_t len)
{
    b->next = buf;
    b->end = buf;
    b->range = 255;
    b->value = 0;
    b->calls = 0;
    b->buffered = 0;
    b->status = VP9_OK;
    b->nonzero_padding_bits = 0;
    b->cursor = len;
    b->limit = len;
    b->input = 0;
    if (!buf || len == 0)
        return b->status = VP9_BOOL_OVERRUN;
    b->end = buf + len;
    return bool_prime(b);
}

Vp9Status vp9_bool_init_stream(Vp9Bool *b, const Vp9Input *input,
                               uint32_t offset, uint32_t len)
{
    b->next = 0;
    b->end = 0;
    b->range = 255;
    b->value = 0;
    b->calls = 0;
    b->buffered = 0;
    b->status = VP9_OK;
    b->nonzero_padding_bits = 0;
    b->cursor = offset;
    b->limit = offset + len;
    b->input = input;
    if (!input || !input->fetch || len == 0 || b->limit < offset)
        return b->status = VP9_BOOL_OVERRUN;
    return bool_prime(b);
}

uint32_t vp9_read_literal(Vp9Bool *b, unsigned bits)
{
    uint32_t value = 0;
    while (bits--)
        value = (value << 1) | vp9_read_bool(b, 128);
    return value;
}

Vp9Status vp9_bool_exit(Vp9Bool *b, uint64_t *padding_bits)
{
    *padding_bits = 0;
    if (b->status != VP9_OK)
        return b->status;
    *padding_bits = b->buffered > 0 ? (uint32_t)b->buffered : 0;
    b->nonzero_padding_bits = vp9_ones(b->value & 0xffffffu);
    for (;;) {
        while (b->next != b->end) {
            b->nonzero_padding_bits += vp9_ones(*b->next++);
            *padding_bits += 8;
        }
        if (b->cursor >= b->limit)
            break;
        if (!vp9_bool_fetch(b))
            return b->status;
    }
    return VP9_OK;
}
