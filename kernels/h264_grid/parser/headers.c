// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "internal.h"

/* Tables 7-3 and 7-4. */
static const uint8_t default4[2][16] = {
    {6,13,13,20,20,20,28,28,28,28,32,32,32,37,37,42},
    {10,14,14,20,20,20,24,24,24,24,27,27,27,30,30,34}
};
static const uint8_t default8[2][64] = {
    {6,10,10,13,11,13,16,16,16,16,18,18,18,18,18,23,
     23,23,23,23,23,25,25,25,25,25,25,25,27,27,27,27,
     27,27,27,27,29,29,29,29,29,29,29,31,31,31,31,31,
     31,33,33,33,33,33,36,36,36,36,38,38,38,40,40,42},
    {9,13,13,15,13,15,17,17,17,17,19,19,19,19,19,21,
     21,21,21,21,21,22,22,22,22,22,22,22,24,24,24,24,
     24,24,24,24,25,25,25,25,25,25,25,27,27,27,27,27,
     27,28,28,28,28,28,30,30,30,30,32,32,32,33,33,35}
};

static void scaling_list(H264Bits *b, uint8_t *out, unsigned count,
                         const uint8_t *fallback, const uint8_t *def)
{
    unsigned i;
    int last = 8, next = 8;
    if (h264_bit(b)) {
        for (i = 0; i < count; ++i) {
            if (next)
                next = (last + h264_se_range(b, -128, 127) + 256) & 255;
            if (!i && !next) {
                fallback = def;
                break;
            }
            last = next ? next : last;
            out[i] = (uint8_t)last;
        }
        if (i == count)
            return;
    }
    for (i = 0; i < count; ++i)
        out[i] = fallback[i];
}

static void scaling(H264Bits *b, H264Scaling *dst, int transform8,
                    const H264Scaling *seq)
{
    unsigned i;
    for (i = 0; i < 6; ++i) {
        const uint8_t *def = default4[i / 3];
        const uint8_t *fallback = i % 3 ? dst->scale4[i - 1] :
                                 (seq ? seq->scale4[i] : def);
        scaling_list(b, dst->scale4[i], 16, fallback, def);
    }
    if (transform8) {
        for (i = 0; i < 2; ++i)
            scaling_list(b, dst->scale8[i], 64,
                         seq ? seq->scale8[i] : default8[i], default8[i]);
    }
}

static void flat_scaling(H264Scaling *dst)
{
    unsigned i, j;
    for (i = 0; i < 6; ++i)
        for (j = 0; j < 16; ++j)
            dst->scale4[i][j] = 16;
    for (i = 0; i < 2; ++i)
        for (j = 0; j < 64; ++j)
            dst->scale8[i][j] = 16;
}

static void skip_hrd(H264Bits *b)
{
    unsigned count = h264_ue_max(b, 31) + 1;
    h264_u(b, 8);
    while (count--) {
        h264_ue(b);
        h264_ue(b);
        h264_bit(b);
    }
    h264_u(b, 20);
}

static void read_vui(H264Bits *b, H264Sps *s)
{
    unsigned nal_hrd, vcl_hrd;
    if (h264_bit(b) && h264_u(b, 8) == 255)
        h264_u(b, 32);
    if (h264_bit(b))
        h264_bit(b);
    if (h264_bit(b)) {
        h264_u(b, 4);
        if (h264_bit(b))
            h264_u(b, 24);
    }
    if (h264_bit(b)) {
        h264_ue(b);
        h264_ue(b);
    }
    if (h264_bit(b)) {
        h264_u(b, 32);
        h264_u(b, 32);
        h264_bit(b);
    }
    nal_hrd = h264_bit(b);
    if (nal_hrd)
        skip_hrd(b);
    vcl_hrd = h264_bit(b);
    if (vcl_hrd)
        skip_hrd(b);
    if (nal_hrd || vcl_hrd)
        h264_bit(b);
    h264_bit(b);
    s->restriction = (uint8_t)h264_bit(b);
    if (s->restriction) {
        unsigned i;
        h264_bit(b);
        for (i = 0; i < 4; ++i)
            h264_ue(b);
        s->max_reorder = (uint8_t)h264_ue_max(b, H264_REFS);
        s->max_buffering = (uint8_t)h264_ue_max(b, H264_REFS);
        if (s->max_reorder > s->max_buffering || s->refs > s->max_buffering)
            b->error = H264_INVALID;
    }
}

void h264_params_init(H264Params *params)
{
    h264_zero(params, sizeof(*params));
}

H264Status h264_sps(H264Params *params, const uint8_t *data, uint32_t size)
{
    H264Bits b = h264_bits(data, size);
    H264Sps s;
    unsigned i;
    int64_t delta = 0;
    h264_zero(&s, sizeof(s));
    s.profile = (uint8_t)h264_u(&b, 8);
    s.constraints = (uint8_t)h264_u(&b, 8);
    s.level = (uint8_t)h264_u(&b, 8);
    s.id = (uint8_t)h264_ue_max(&b, 31);
    if (b.error || (s.constraints & 3))
        return H264_INVALID;
    if (s.profile != 66 && s.profile != 77 && s.profile != 100)
        return H264_PROFILE;
    flat_scaling(&s.scaling);
    if (s.profile == 100) {
        unsigned chroma = h264_ue_max(&b, 3);
        unsigned luma_bits, chroma_bits;
        if (b.error || chroma != 1)
            return b.error ? b.error : H264_CHROMA;
        luma_bits = h264_ue(&b);
        chroma_bits = h264_ue(&b);
        if (b.error || luma_bits || chroma_bits)
            return b.error ? b.error : H264_BIT_DEPTH;
        s.bypass = (uint8_t)h264_bit(&b);
        s.scaling_present = (uint8_t)h264_bit(&b);
        if (s.scaling_present)
            scaling(&b, &s.scaling, 1, 0);
    }
    s.frame_num_bits = (uint8_t)(h264_ue_max(&b, 12) + 4);
    s.poc_type = (uint8_t)h264_ue_max(&b, 2);
    if (s.poc_type == 0) {
        s.poc_lsb_bits = (uint8_t)(h264_ue_max(&b, 12) + 4);
    } else if (s.poc_type == 1) {
        s.delta_always_zero = (uint8_t)h264_bit(&b);
        s.offset_nonref = h264_se(&b);
        s.offset_top_bottom = h264_se(&b);
        s.cycle = (uint8_t)h264_ue_max(&b, 255);
        for (i = 0; i < s.cycle; ++i) {
            s.offset[i] = h264_se(&b);
            delta += s.offset[i];
        }
        s.cycle_delta = delta;
    }
    s.refs = (uint8_t)h264_ue_max(&b, H264_REFS);
    s.gaps = (uint8_t)h264_bit(&b);
    s.width_mbs = (uint16_t)(h264_ue_max(&b, 1054) + 1);
    s.height_mbs = (uint16_t)(h264_ue_max(&b, 1054) + 1);
    if ((uint32_t)s.width_mbs * s.height_mbs > H264_MAX_MBS || b.error)
        return H264_INVALID;
    if (!h264_bit(&b))
        return b.error ? b.error : H264_INTERLACE;
    s.direct8 = (uint8_t)h264_bit(&b);
    if (h264_bit(&b)) {
        for (i = 0; i < 4; ++i)
            s.crop[i] = (uint16_t)h264_ue_max(&b, 8u * (i < 2 ? s.width_mbs : s.height_mbs) - 1);
        if ((unsigned)s.crop[0] + s.crop[1] >= 8u * s.width_mbs ||
            (unsigned)s.crop[2] + s.crop[3] >= 8u * s.height_mbs)
            return H264_INVALID;
    }
    if (h264_bit(&b))
        read_vui(&b, &s);
    if (h264_trailing(&b))
        return H264_INVALID;
    s.valid = 1;
    params->sps[s.id] = s;
    return H264_OK;
}

H264Status h264_pps(H264Params *params, const uint8_t *data, uint32_t size)
{
    H264Bits b = h264_bits(data, size);
    H264Pps p;
    unsigned id = h264_ue_max(&b, 255);
    const H264Sps *sps;
    h264_zero(&p, sizeof(p));
    p.sps_id = (uint8_t)h264_ue_max(&b, 31);
    sps = &params->sps[p.sps_id];
    if (b.error || !sps->valid)
        return b.error ? b.error : H264_MISSING;
    p.cabac = (uint8_t)h264_bit(&b);
    p.bottom_poc = (uint8_t)h264_bit(&b);
    if (h264_ue(&b))
        return H264_FMO;
    p.refs[0] = (uint8_t)(h264_ue_max(&b, H264_LIST_REFS - 1) + 1);
    p.refs[1] = (uint8_t)(h264_ue_max(&b, H264_LIST_REFS - 1) + 1);
    p.weighted_p = (uint8_t)h264_bit(&b);
    p.weighted_b = (uint8_t)h264_u(&b, 2);
    if (p.weighted_b > 2)
        return H264_INVALID;
    p.initial_qp = (int8_t)(26 + h264_se_range(&b, -26, 25));
    h264_se_range(&b, -26, 25);
    p.chroma_qp[0] = (int8_t)h264_se_range(&b, -12, 12);
    p.deblock = (uint8_t)h264_bit(&b);
    p.constrained_intra = (uint8_t)h264_bit(&b);
    p.redundant = (uint8_t)h264_bit(&b);
    p.chroma_qp[1] = p.chroma_qp[0];
    if (h264_more(&b)) {
        p.transform8 = (uint8_t)h264_bit(&b);
        p.scaling_present = (uint8_t)h264_bit(&b);
        if (p.scaling_present)
            scaling(&b, &p.scaling, p.transform8, sps->scaling_present ? &sps->scaling : 0);
        p.chroma_qp[1] = (int8_t)h264_se_range(&b, -12, 12);
    }
    if (h264_trailing(&b))
        return H264_INVALID;
    p.valid = 1;
    params->pps[id] = p;
    return H264_OK;
}

const H264Scaling *h264_scaling(const H264Slice *s)
{
    return s->pps->scaling_present ? &s->pps->scaling : &s->sps->scaling;
}

static void list_modifications(H264Bits *b, H264Slice *s, unsigned list)
{
    unsigned i;
    if (!h264_bit(b))
        return;
    for (i = 0; i <= s->refs[list]; ++i) {
        unsigned op = h264_ue_max(b, 3);
        if (op == 3 || b->error)
            return;
        if (i == s->refs[list])
            break;
        s->modify[list][i].op = (uint8_t)op;
        s->modify[list][i].a = h264_ue(b);
        s->mods[list]++;
    }
    b->error = H264_INVALID;
}

static void weight_table(H264Bits *b, H264Slice *s)
{
    unsigned list, i, c;
    s->weight_denom[0] = (uint8_t)h264_ue_max(b, 7);
    s->weight_denom[1] = (uint8_t)h264_ue_max(b, 7);
    for (list = 0; list < 2; ++list) {
        for (i = 0; i < s->refs[list]; ++i) {
            H264Weight *w = &s->weight[list][i];
            w->weight[0] = (int16_t)(1 << s->weight_denom[0]);
            w->weight[1] = w->weight[2] = (int16_t)(1 << s->weight_denom[1]);
            if (h264_bit(b)) {
                w->weight[0] = (int16_t)h264_se_range(b, -128, 127);
                w->offset[0] = (int16_t)h264_se_range(b, -128, 127);
            }
            if (h264_bit(b)) {
                for (c = 1; c < 3; ++c) {
                    w->weight[c] = (int16_t)h264_se_range(b, -128, 127);
                    w->offset[c] = (int16_t)h264_se_range(b, -128, 127);
                }
            }
        }
    }
}

static void reference_marking(H264Bits *b, H264Slice *s)
{
    unsigned i;
    if (s->idr) {
        s->no_output_prior = (uint8_t)h264_bit(b);
        s->long_term = (uint8_t)h264_bit(b);
        return;
    }
    s->adaptive = (uint8_t)h264_bit(b);
    if (!s->adaptive)
        return;
    for (i = 0; i <= H264_LIST_REFS; ++i) {
        unsigned op = h264_ue_max(b, 6);
        H264Command *cmd;
        if (!op || b->error)
            return;
        if (i == H264_LIST_REFS)
            break;
        cmd = &s->mmco[i];
        cmd->op = (uint8_t)op;
        if (op == 1 || op == 3)
            cmd->a = h264_ue_max(b, (1u << s->sps->frame_num_bits) - 1);
        if (op == 2 || op == 3 || op == 6)
            cmd->b = h264_ue_max(b, H264_REFS - 1);
        if (op == 4)
            cmd->b = h264_ue_max(b, H264_REFS);
        s->mmcos++;
    }
    b->error = H264_INVALID;
}

H264Status h264_slice_header_bits(const H264Params *params, const H264Nal *nal,
                                  H264Bits b, H264Slice *s, H264Bits *bits)
{
    const H264Pps *p;
    const H264Sps *seq;
    unsigned type;
    int qp;
    if (nal->type == 19)
        return H264_AUXILIARY;
    if (nal->type != 1 && nal->type != 5)
        return H264_UNSUPPORTED;
    h264_zero(s, sizeof(*s));
    s->ref_idc = nal->ref_idc;
    s->idr = nal->type == 5;
    s->first_mb = h264_ue(&b);
    type = h264_ue_max(&b, 9) % 5;
    if (type > H264_I)
        return H264_UNSUPPORTED;
    s->type = (uint8_t)type;
    s->pps_id = h264_ue_max(&b, 255);
    p = s->pps = &params->pps[s->pps_id];
    seq = s->sps = &params->sps[p->sps_id];
    if (b.error || !p->valid || !seq->valid)
        return b.error ? b.error : H264_MISSING;
    if (s->first_mb >= (uint32_t)seq->width_mbs * seq->height_mbs)
        return H264_INVALID;
    s->frame_num = h264_u(&b, seq->frame_num_bits);
    if (s->idr) {
        if (!s->ref_idc || s->frame_num || s->type != H264_I)
            return H264_INVALID;
        s->idr_id = h264_ue_max(&b, 65535);
    }
    if (!seq->poc_type) {
        s->poc_lsb = h264_u(&b, seq->poc_lsb_bits);
        if (p->bottom_poc)
            s->delta_poc[1] = h264_se(&b);
    } else if (seq->poc_type == 1 && !seq->delta_always_zero) {
        s->delta_poc[0] = h264_se(&b);
        if (p->bottom_poc)
            s->delta_poc[1] = h264_se(&b);
    }
    if (p->redundant && h264_ue(&b))
        return H264_REDUNDANT;
    if (type == H264_B)
        s->spatial_direct = (uint8_t)h264_bit(&b);
    if (type != H264_I) {
        unsigned override = h264_bit(&b);
        s->refs[0] = override ? (uint8_t)(h264_ue_max(&b, H264_LIST_REFS - 1) + 1) : p->refs[0];
        if (type == H264_B)
            s->refs[1] = override ? (uint8_t)(h264_ue_max(&b, H264_LIST_REFS - 1) + 1) : p->refs[1];
        list_modifications(&b, s, 0);
        if (type == H264_B)
            list_modifications(&b, s, 1);
    }
    if ((type == H264_P && p->weighted_p) || (type == H264_B && p->weighted_b == 1))
        weight_table(&b, s);
    if (s->ref_idc)
        reference_marking(&b, s);
    if (p->cabac && type != H264_I)
        s->cabac_init = (uint8_t)h264_ue_max(&b, 2);
    qp = p->initial_qp + h264_se_range(&b, -51, 51);
    if (qp < 0 || qp > 51)
        return H264_INVALID;
    s->qp = (uint8_t)qp;
    if (p->deblock) {
        s->deblock = (uint8_t)h264_ue_max(&b, 2);
        if (s->deblock != 1) {
            s->alpha_offset = (int8_t)(2 * h264_se_range(&b, -6, 6));
            s->beta_offset = (int8_t)(2 * h264_se_range(&b, -6, 6));
        }
    }
    *bits = b;
    return b.error;
}

H264Status h264_slice_header(const H264Params *params, const H264Nal *nal,
                             const uint8_t *data, uint32_t size,
                             H264Slice *s, H264Bits *bits)
{
    return h264_slice_header_bits(params, nal, h264_bits(data, size), s, bits);
}

int h264_same_picture(const H264Slice *a, const H264Slice *b)
{
    return a->pps_id == b->pps_id && a->frame_num == b->frame_num &&
           !!a->ref_idc == !!b->ref_idc && a->idr == b->idr &&
           (!a->idr || a->idr_id == b->idr_id) &&
           a->poc_lsb == b->poc_lsb && a->delta_poc[0] == b->delta_poc[0] &&
           a->delta_poc[1] == b->delta_poc[1];
}

H264Status h264_slice_order(uint32_t expected, const H264Slice *s)
{
    return s->first_mb == expected ? H264_OK : H264_ASO;
}
