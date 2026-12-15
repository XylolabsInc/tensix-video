// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "bits.h"

enum {
    OBU_SEQUENCE = 1, OBU_DELIMITER = 2, OBU_HEADER = 3,
    OBU_TILES = 4, OBU_FRAME = 6, OBU_REDUNDANT_HEADER = 7,
    OBU_TILE_LIST = 8
};

typedef struct {
    Av1Parser *parser;
    Av1TileFn tile;
    void *context;
    Av1Result *result;
    unsigned annex_b;
} ParseUnit;

void av1_parser_init(Av1Parser *parser) {
    av1_zero(parser, sizeof(*parser));
}

static void flush_frame(ParseUnit *unit, Av1Bits *b) {
    Av1Parser *p = unit->parser;
    Av1Frame *f = &p->frame;
    Av1Result *result = unit->result;
    if (result->frames >= result->capacity) {
        b->status = AV1_CAPACITY;
        return;
    }
    if (p->finish_frame) {
        b->status = p->finish_frame(unit->context, p);
        if (b->status != AV1_OK) return;
    }
    p->pending.number = p->frame_number++;
    result->frame[result->frames++] = p->pending;
    if (f->existing) {
        if (f->refresh) {
            p->ref[f->existing_index].showable = 0;
            for (unsigned i = 0; i < 8; ++i) p->ref[i] = p->ref[f->existing_index];
        }
    } else {
        for (unsigned i = 0; i < 8; ++i) {
            if (!(f->refresh & (1u << i))) continue;
            Av1Ref *r = &p->ref[i];
            r->valid = 1;
            r->type = f->type;
            r->showable = f->showable;
            r->id = f->id;
            r->order_hint = f->order_hint;
            r->upscaled_width = f->upscaled_width;
            r->height = f->height;
            r->render_width = f->render_width;
            r->render_height = f->render_height;
            r->segments = f->segments;
            r->lf = f->lf;
            r->grain = f->grain;
            for (unsigned ref = 0; ref < 7; ++ref)
                for (unsigned k = 0; k < 6; ++k) r->gm[ref][k] = f->gm[ref][k];
        }
    }
    p->have_frame = 0;
}

static void align(Av1Bits *b) {
    if (b->bit && av1_bits(b, 8 - b->bit)) b->status = AV1_INVALID;
}

static void trailing(Av1Bits *b) {
    if (b->status != AV1_OK) return;
    if (av1_bits(b, 1) != 1) {
        if (b->status == AV1_OK) b->status = AV1_INVALID;
        return;
    }
    align(b);
    while (b->byte < b->size && b->status == AV1_OK)
        if (av1_bits(b, 8)) b->status = AV1_INVALID;
}

static void tile_group(ParseUnit *unit, Av1Bits *b) {
    Av1Parser *p = unit->parser;
    Av1Frame *f = &p->frame;
    if (!p->have_frame) {
        b->status = AV1_INVALID;
        return;
    }
    unsigned count = f->tile_cols * f->tile_rows;
    unsigned start = 0, end = count - 1;
    if (count > 1 && av1_bits(b, 1)) {
        unsigned width = f->log_cols + f->log_rows;
        start = av1_bits(b, width);
        end = av1_bits(b, width);
    }
    align(b);
    if (start != p->next_tile || start > end || end >= count) {
        b->status = AV1_INVALID;
        return;
    }
    for (unsigned i = start; i <= end && b->status == AV1_OK; ++i) {
        size_t length;
        if (i < end) {
            uint32_t encoded = 0;
            for (unsigned byte = 0; byte < f->tile_size_bytes; ++byte)
                encoded |= av1_bits(b, 8) << (byte * 8);
            if (encoded >= b->size - b->byte) {
                b->status = AV1_TRUNCATED;
                return;
            }
            length = (size_t)encoded + 1;
        } else {
            length = b->size - b->byte;
        }
        if (!length) {
            b->status = AV1_TRUNCATED;
            return;
        }
        if (unit->tile) {
            b->status = unit->tile(unit->context, p, i, b->data + b->byte, length, &p->pending);
            if (b->status != AV1_OK) return;
        }
        b->byte += length;
        ++unit->result->tiles;
        ++p->pending.tiles;
        ++p->next_tile;
    }
    if (b->status == AV1_OK && end + 1 == count) flush_frame(unit, b);
}

static void begin_frame(ParseUnit *unit, Av1Bits *b, unsigned temporal, unsigned spatial) {
    Av1Parser *p = unit->parser;
    if (!p->have_seq || p->have_frame) {
        b->status = AV1_INVALID;
        return;
    }
    p->spatial_id = spatial;
    av1_read_frame_header(b, p, temporal, spatial);
    if (b->status != AV1_OK) return;
    av1_zero(&p->pending, sizeof(p->pending));
    p->pending.width = p->frame.width;
    p->pending.height = p->frame.height;
    p->pending.type = p->frame.type;
    p->pending.show = p->frame.show;
    p->pending.existing = p->frame.existing;
    p->pending.coefficient_checksum = UINT32_C(2166136261);
    p->next_tile = 0;
    p->have_frame = !p->frame.existing;
}

static void obu(ParseUnit *unit, Av1Bits *stream) {
    Av1Parser *p = unit->parser;
    unsigned first = av1_bits(stream, 8);
    unsigned type = (first >> 3) & 15;
    unsigned temporal = 0, spatial = 0;
    if (first & 0x81) {
        stream->status = AV1_INVALID;
        return;
    }
    if (first & 4) {
        unsigned ext = av1_bits(stream, 8);
        temporal = ext >> 5;
        spatial = (ext >> 3) & 3;
        if (ext & 7) stream->status = AV1_INVALID;
    }
    size_t length = first & 2 ? av1_leb(stream) : stream->size - stream->byte;
    if (stream->status != AV1_OK) return;
    if (length > stream->size - stream->byte) {
        stream->status = AV1_TRUNCATED;
        return;
    }
    Av1Bits body = {stream->data + stream->byte, length, 0, 0, AV1_OK};
    stream->byte += length;
    ++unit->result->obus;
    unsigned idc = p->seq.op_idc[0];
    if (type != OBU_SEQUENCE && type != OBU_DELIMITER && (first & 4) && idc &&
        !((idc >> temporal) & (idc >> (spatial + 8)) & 1)) return;

    switch (type) {
    case OBU_SEQUENCE:
        av1_read_sequence(&body, &p->seq);
        trailing(&body);
        p->have_seq = body.status == AV1_OK;
        break;
    case OBU_DELIMITER:
        if (length || p->have_frame) body.status = AV1_INVALID;
        if (!unit->annex_b) ++unit->result->temporal_units;
        break;
    case OBU_HEADER:
    case OBU_REDUNDANT_HEADER:
    case OBU_FRAME:
        if (type == OBU_REDUNDANT_HEADER && p->have_frame) break;
        begin_frame(unit, &body, temporal, spatial);
        if (body.status != AV1_OK) break;
        if (type == OBU_FRAME) {
            if (!p->have_frame) {
                body.status = AV1_INVALID;
                break;
            }
            align(&body);
            if (body.status == AV1_OK) tile_group(unit, &body);
        } else {
            trailing(&body);
            if (body.status == AV1_OK && p->frame.existing) flush_frame(unit, &body);
        }
        break;
    case OBU_TILES:
        tile_group(unit, &body);
        break;
    case OBU_TILE_LIST:
        body.status = AV1_UNSUPPORTED;
        break;
    default:
        break;
    }
    stream->status = body.status;
}

static void result_init(Av1Result *r) {
    r->obus = r->temporal_units = r->frames = r->tiles = r->consumed = r->status = 0;
}

static enum Av1Status result_status(Av1Result *r, const Av1Bits *bits) {
    r->consumed = bits->byte > UINT32_MAX ? UINT32_MAX : (uint32_t)bits->byte;
    r->status = bits->status;
    return bits->status;
}

enum Av1Status av1_parse(Av1Parser *p, Input data, size_t length,
                         Av1TileFn tile, void *context, Av1Result *r) {
    result_init(r);
    ParseUnit unit = {p, tile, context, r, 0};
    Av1Bits bits = {data, length, 0, 0, AV1_OK};
    while (bits.byte < bits.size && bits.status == AV1_OK) obu(&unit, &bits);
    return result_status(r, &bits);
}

static Av1Bits sized_unit(Av1Bits *parent) {
    size_t length = av1_leb(parent);
    Av1Bits result = {parent->data + parent->byte, 0, 0, 0, parent->status};
    if (parent->status != AV1_OK) return result;
    if (!length || length > parent->size - parent->byte) {
        result.status = length ? AV1_TRUNCATED : AV1_INVALID;
        return result;
    }
    result.size = length;
    parent->byte += length;
    return result;
}

enum Av1Status av1_parse_annex_b(Av1Parser *p, Input data, size_t length,
                                 Av1TileFn tile, void *context, Av1Result *r) {
    result_init(r);
    ParseUnit unit = {p, tile, context, r, 1};
    Av1Bits stream = {data, length, 0, 0, AV1_OK};
    while (stream.byte < stream.size && stream.status == AV1_OK) {
        Av1Bits temporal = sized_unit(&stream);
        ++r->temporal_units;
        while (temporal.byte < temporal.size && temporal.status == AV1_OK) {
            Av1Bits frame = sized_unit(&temporal);
            while (frame.byte < frame.size && frame.status == AV1_OK) {
                Av1Bits block = sized_unit(&frame);
                if (block.status == AV1_OK) {
                    obu(&unit, &block);
                    if (block.status == AV1_OK && block.byte != block.size)
                        block.status = AV1_INVALID;
                }
                frame.status = block.status;
            }
            temporal.status = frame.status;
        }
        stream.status = temporal.status;
    }
    return result_status(r, &stream);
}
