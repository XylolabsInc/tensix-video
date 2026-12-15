// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef H264_INTERNAL_H
#define H264_INTERNAL_H

#include "h264.h"

void h264_zero(void *, size_t);
H264Bits h264_bits(const uint8_t *, uint32_t);
void h264_bits_refill_slow(H264Bits *);
unsigned h264_bit(H264Bits *);
uint32_t h264_u(H264Bits *, unsigned);
uint32_t h264_ue(H264Bits *);
unsigned h264_ue_max(H264Bits *, unsigned);
int32_t h264_se(H264Bits *);
int h264_se_range(H264Bits *, int, int);
int h264_more(const H264Bits *);
H264Status h264_trailing(H264Bits *);
int h264_clip(int, int, int);
int32_t h264_asr(int32_t, unsigned);

static inline uint32_t h264_bits_pos(const H264Bits *b)
{
    return (b->byte_pos << 3) - (uint32_t)b->bits_left;
}

static inline void h264_bits_refill(H264Bits *b)
{
    if (b->bits_left <= 8) {
        uint32_t bp = b->byte_pos;
        if (__builtin_expect(bp >= b->win_base && bp + 3u <= b->win_end, 1)) {
            const uint8_t *p = b->data + (bp - b->win_base);
            uint32_t w = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | (uint32_t)p[2];
            b->bit_buf |= w << (8u - b->bits_left);
            b->bits_left = (uint8_t)(b->bits_left + 24u);
            b->byte_pos = bp + 3u;
        } else {
            h264_bits_refill_slow(b);
        }
    }
}

void h264_cabac_init(H264Cabac *, const H264Slice *);
void h264_cabac_restart(H264Cabac *);
unsigned h264_cabac_decision(H264Cabac *, unsigned);
unsigned h264_cabac_bypass(H264Cabac *);
unsigned h264_cabac_terminate(H264Cabac *);
unsigned h264_cabac_egk(H264Cabac *, unsigned);
int h264_cavlc_residual(H264Bits *, int, int, int16_t *, unsigned);
int h264_cabac_residual(H264Cabac *, unsigned, unsigned, unsigned, int16_t *);

typedef struct {
    const H264Slice *slice;
    const H264Picture *picture;
    const H264Lists *lists;
    H264SliceState *state;
    H264Mb *mb;
    const H264Mb *mb_left;
    const H264Mb *mb_top;
    const H264Mb *mb_topleft;
    const H264Mb *mb_topright;
    uint32_t addr;
    unsigned x_mbs;
    unsigned y_mbs;
} H264MbJob;

typedef struct {
    const H264Mb *mb;
    unsigned block;
} H264Neighbour;

H264Neighbour h264_neighbour(const H264MbJob *, int, int, unsigned);
unsigned h264_luma_raster(unsigned);
unsigned h264_quad(unsigned);
void h264_motion(H264MbJob *, unsigned, unsigned *);
void h264_skip_motion(H264MbJob *);

#endif
