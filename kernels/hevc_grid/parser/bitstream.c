// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

__attribute__((optimize("O2")))
void hevc_clear(void *out, size_t n)
{
    uint8_t *p = out;
    if ((((uintptr_t)p | n) & 3u) == 0) {
        uint32_t *w = out;
        size_t words = n >> 2;
        while (words--)
            *w++ = 0;
        return;
    }
    while (n-- != 0)
        *p++ = 0;
}

__attribute__((optimize("O2")))
void hevc_copy(void *out, const void *in, size_t n)
{
    uint8_t *p = out;
    const uint8_t *q = in;
    if ((((uintptr_t)p | (uintptr_t)q | n) & 3u) == 0) {
        uint32_t *dw = out;
        const uint32_t *sw = in;
        size_t words = n >> 2;
        while (words--)
            *dw++ = *sw++;
        return;
    }
    while (n-- != 0)
        *p++ = *q++;
}

static uint32_t start_code(HevcSource *ebsp, uint32_t size, uint32_t i)
{
    unsigned zeros = 0;
    while (i < size) {
        if (i < ebsp->win_start || i >= ebsp->win_end)
            ebsp->fetch(ebsp->ctx, i, &ebsp->buf, &ebsp->win_start, &ebsp->win_end);
        uint32_t limit = ebsp->win_end < size ? ebsp->win_end : size;
        const uint8_t *p = ebsp->buf + (i - ebsp->win_start);
        uint32_t count = limit - i;
        for (uint32_t k = 0; k < count; ++k) {
            uint8_t b = p[k];
            if (zeros >= 2 && b == 1)
                return i + k - 2;
            zeros = b == 0 ? zeros + 1 : 0;
        }
        i = limit;
    }
    return size;
}

HevcStatus hevc_annex_b(HevcSource *ebsp, uint32_t size, uint32_t *cursor, HevcNal *nal)
{
    if (*cursor > size)
        return HEVC_INVALID;
    uint32_t begin = start_code(ebsp, size, *cursor);
    if (begin == size)
        return *cursor == size ? HEVC_END : HEVC_INVALID;
    for (uint32_t i = *cursor; i < begin; ++i)
        if (hevc_src_byte(ebsp, i) != 0)
            return HEVC_INVALID;
    begin += 3;
    uint32_t end = start_code(ebsp, size, begin);
    *cursor = end;
    while (end > begin && hevc_src_byte(ebsp, end - 1) == 0)
        --end;
    if (end - begin < 2)
        return HEVC_INVALID;
    unsigned a = hevc_src_byte(ebsp, begin), b = hevc_src_byte(ebsp, begin + 1);
    if ((a & 128) || (b & 7) == 0)
        return HEVC_INVALID;
    if ((a & 1) || (b >> 3))
        return HEVC_MULTILAYER;
    nal->type = (a >> 1) & 63;
    nal->temporal_id = (b & 7) - 1;
    nal->ebsp_off = begin + 2;
    nal->size = end - begin - 2;
    return HEVC_OK;
}

static int escape(unsigned zeros, uint8_t value)
{
    return zeros == 2 && value == 3;
}

HevcStatus hevc_rbsp_paged(HevcSource *ebsp, const HevcNal *nal, uint8_t *stage,
                           uint32_t stage_cap, void (*flush)(void *, uint32_t, uint32_t),
                           void *wctx, uint32_t capacity, uint32_t *size)
{
    unsigned zeros = 0;
    uint32_t written = 0, block_off = 0, filled = 0;
    for (uint32_t i = 0; i < nal->size; ++i) {
        uint8_t value = hevc_src_byte(ebsp, nal->ebsp_off + i);
        if (escape(zeros, value)) {
            if (i + 1 < nal->size && hevc_src_byte(ebsp, nal->ebsp_off + i + 1) > 3)
                return HEVC_INVALID;
            /* Annex B can strip zero bytes following the last cabac_zero_word. */
            zeros = 0;
            continue;
        }
        if (zeros == 2 && value < 3)
            return HEVC_INVALID;
        if (written == capacity)
            return HEVC_SPACE;
        stage[filled++] = value;
        ++written;
        if (filled == stage_cap) {
            if (flush)
                flush(wctx, block_off, filled);
            block_off += filled;
            filled = 0;
        }
        zeros = value == 0 ? zeros + 1 : 0;
    }
    if (filled && block_off > 0 && flush)
        flush(wctx, block_off, filled);
    *size = written;
    return HEVC_OK;
}

uint32_t hevc_bits(HevcBits *b, unsigned n)
{
    if (b->error != HEVC_OK)
        return 0;
    if (n > 32 || b->size > UINT32_MAX / 8 || n > b->size * 8 - b->pos) {
        b->error = HEVC_INVALID;
        return 0;
    }
    uint32_t value = 0;
    while (n != 0) {
        unsigned left = 8 - (b->pos & 7);
        unsigned take = n < left ? n : left;
        value = (value << take) |
            ((hevc_src_byte(b->src, b->base + (b->pos >> 3)) >> (left - take)) & ((1u << take) - 1));
        b->pos += take;
        n -= take;
    }
    return value;
}

uint32_t hevc_ue(HevcBits *b)
{
    unsigned zeros = 0;
    while (hevc_flag(b) == 0) {
        if (b->error || ++zeros == 32) {
            b->error = HEVC_INVALID;
            return 0;
        }
    }
    return ((1u << zeros) - 1) + hevc_bits(b, zeros);
}

uint32_t hevc_ue_max(HevcBits *b, uint32_t max)
{
    uint32_t v = hevc_ue(b);
    if (v <= max)
        return v;
    b->error = HEVC_INVALID;
    return 0;
}

int32_t hevc_se(HevcBits *b)
{
    uint32_t v = hevc_ue(b);
    return v & 1 ? (int32_t)(v / 2 + 1) : -(int32_t)(v / 2);
}

int32_t hevc_se_range(HevcBits *b, int32_t lo, int32_t hi)
{
    int32_t v = hevc_se(b);
    if (v >= lo && v <= hi)
        return v;
    b->error = HEVC_INVALID;
    return 0;
}

unsigned hevc_log2_ceil(uint32_t n)
{
    unsigned width = 0;
    for (uint32_t v = n ? n - 1 : 0; v != 0; v >>= 1)
        ++width;
    return width;
}

void hevc_align(HevcBits *b)
{
    unsigned one = hevc_flag(b);
    unsigned zero = hevc_bits(b, (0u - b->pos) & 7);
    if (one != 1 || zero != 0)
        b->error = HEVC_INVALID;
}

void hevc_tail(HevcBits *b)
{
    hevc_align(b);
    if (b->pos / 8 != b->size)
        b->error = HEVC_INVALID;
}

unsigned hevc_diagonal(unsigned side, unsigned index)
{
    for (unsigned sum = 0; ; ++sum) {
        unsigned lo = sum < side ? 0 : sum - side + 1;
        unsigned hi = sum < side ? sum : side - 1;
        unsigned count = hi - lo + 1;
        if (index < count) {
            unsigned x = lo + index;
            return (sum - x) * side + x;
        }
        index -= count;
    }
}

/* Advance both byte coordinates without treating an emulation prevention
 * byte at the boundary as part of the preceding substream.
 */
static void advance(HevcEntries *e)
{
    uint8_t value = hevc_src_byte(e->ebsp, e->nal->ebsp_off + e->ebsp_pos++);
    if (escape(e->zeros, value)) {
        e->zeros = 0;
    } else {
        ++e->rbsp_pos;
        e->zeros = value == 0 ? e->zeros + 1 : 0;
    }
}

HevcStatus hevc_entries_init(HevcEntries *e, HevcSource *ebsp, const HevcNal *nal,
                             const HevcSlice *s, HevcSource *rbsp, uint32_t size)
{
    hevc_clear(e, sizeof(*e));
    e->ebsp = ebsp;
    e->nal = nal;
    e->slice = s;
    e->offsets.src = rbsp;
    e->offsets.base = 0;
    e->offsets.size = size;
    e->offsets.pos = s->entry_bit;
    e->rbsp_size = size;
    e->next_ts = hevc_rs_to_ts(s, s->address);
    while (e->rbsp_pos < s->data_byte && e->ebsp_pos < nal->size)
        advance(e);
    return e->rbsp_pos == s->data_byte && s->data_byte < size ? HEVC_OK : HEVC_INVALID;
}

HevcStatus hevc_entry_next(HevcEntries *e, HevcSubstream *out)
{
    const HevcSlice *s = e->slice;
    if (e->index > s->entry_count)
        return HEVC_END;
    uint32_t begin = e->rbsp_pos;
    uint32_t ebsp_end = e->nal->size;
    out->last = e->index == s->entry_count;
    if (!out->last) {
        uint32_t offset = hevc_bits(&e->offsets, s->offset_bits);
        if (e->offsets.error || offset >= ebsp_end - e->ebsp_pos)
            return HEVC_INVALID;
        ebsp_end = e->ebsp_pos + offset + 1;
    }
    while (e->ebsp_pos < ebsp_end)
        advance(e);
    if (e->rbsp_pos <= begin || e->rbsp_pos > e->rbsp_size)
        return HEVC_INVALID;
    out->data_off = begin;
    out->size = e->rbsp_pos - begin;
    out->first_ts = e->next_ts;

    uint32_t rs = hevc_ts_to_rs(s, e->next_ts), b[4];
    hevc_tile_bounds(s, rs, b);
    uint32_t width = b[1] - b[0], x = rs % s->sps->cols, y = rs / s->sps->cols;
    uint32_t remaining = b[1] - x;
    if (!s->pps->wpp)
        remaining += (b[3] - y - 1) * width;
    out->limit_ts = e->next_ts + remaining;
    e->next_ts = out->limit_ts;
    ++e->index;
    if (!out->last && e->next_ts >= s->sps->cols * s->sps->rows)
        return HEVC_INVALID;
    return HEVC_OK;
}
