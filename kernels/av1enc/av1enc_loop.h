// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1ENC_LOOP_H
#define AV1ENC_LOOP_H
#include <stdint.h>

/* Freestanding AV1 Spec v1.0.0 Section 7.14 normative in-loop deblocking filter
 * (BLOCK_16X16, TX_8X8 luma filter8, TX_16X16 skipped inter filter14, chroma filter6)
 * and 64-bit integer debt rate control (idempotent per frame_tag). */

#ifndef AV1ENC_NO_LF_FILTERS
#define AV1_LF_OPT optimize("O2")
static inline int av1enc_lf_abs(int v) { return v < 0 ? -v : v; }

static inline int av1enc_lf_clip_s8(int v) {
    return v < -128 ? -128 : v > 127 ? 127 : v;
}

static inline uint8_t av1enc_lf_clip_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

/* Inline AV1 Section 7.14.6.3 narrow 4-tap filters (vertical step=1 & horizontal hoisted row ptrs). */
static inline void av1enc_lf_narrow4_v(uint8_t *q, int p1, int p0, int q0, int q1, int thresh) {
    int hev = (av1enc_lf_abs(p1 - p0) > thresh || av1enc_lf_abs(q1 - q0) > thresh);
    int f = av1enc_lf_clip_s8((hev ? av1enc_lf_clip_s8(p1 - q1) : 0) + 3 * (q0 - p0));
    int f1 = av1enc_lf_clip_s8(f + 4) >> 3;
    int f2 = av1enc_lf_clip_s8(f + 3) >> 3;
    q[-1] = av1enc_lf_clip_u8(p0 + f2);
    q[ 0] = av1enc_lf_clip_u8(q0 - f1);
    if (!hev) {
        int f3 = (f1 + 1) >> 1;
        q[-2] = av1enc_lf_clip_u8(p1 + f3);
        q[ 1] = av1enc_lf_clip_u8(q1 - f3);
    }
}

static inline void av1enc_lf_narrow4_h(uint8_t *rp1, uint8_t *rp0, uint8_t *rq0, uint8_t *rq1,
                                       unsigned j, int p1, int p0, int q0, int q1, int thresh) {
    int hev = (av1enc_lf_abs(p1 - p0) > thresh || av1enc_lf_abs(q1 - q0) > thresh);
    int f = av1enc_lf_clip_s8((hev ? av1enc_lf_clip_s8(p1 - q1) : 0) + 3 * (q0 - p0));
    int f1 = av1enc_lf_clip_s8(f + 4) >> 3;
    int f2 = av1enc_lf_clip_s8(f + 3) >> 3;
    rp0[j] = av1enc_lf_clip_u8(p0 + f2);
    rq0[j] = av1enc_lf_clip_u8(q0 - f1);
    if (!hev) {
        int f3 = (f1 + 1) >> 1;
        rp1[j] = av1enc_lf_clip_u8(p1 + f3);
        rq1[j] = av1enc_lf_clip_u8(q1 - f3);
    }
}

/* AV1 Section 7.14 Luma TX_8X8 8-sample deblock spans (vertical & horizontal). */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span8_v(
    uint8_t *q, int stride, unsigned count, int limit, int blimit, int thresh)
{
    for (unsigned j = 0u; j < count; ++j, q += stride) {
        int p0 = q[-1], q0 = q[0];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = q[-2], q1 = q[1];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        int p3 = q[-4], p2 = q[-3], q2 = q[2], q3 = q[3];
        if (av1enc_lf_abs(p3 - p2) > limit || av1enc_lf_abs(p2 - p1) > limit ||
            av1enc_lf_abs(q2 - q1) > limit || av1enc_lf_abs(q3 - q2) > limit) continue;
        if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 && av1enc_lf_abs(p3 - p0) <= 1 &&
            av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1 && av1enc_lf_abs(q3 - q0) <= 1) {
            q[-3] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            q[-2] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            q[-1] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            q[ 0] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            q[ 1] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
            q[ 2] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
            continue;
        }
        av1enc_lf_narrow4_v(q, p1, p0, q0, q1, thresh);
    }
}

static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span8_h(
    uint8_t *rq0, int stride, unsigned count, int limit, int blimit, int thresh)
{
    uint8_t *rp0 = rq0 - stride, *rp1 = rp0 - stride, *rq1 = rq0 + stride;
    for (unsigned j = 0u; j < count; ++j) {
        int p0 = rp0[j], q0 = rq0[j];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = rp1[j], q1 = rq1[j];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        uint8_t *rp2 = rp1 - stride, *rp3 = rp2 - stride, *rq2 = rq1 + stride, *rq3 = rq2 + stride;
        int p3 = rp3[j], p2 = rp2[j], q2 = rq2[j], q3 = rq3[j];
        if (av1enc_lf_abs(p3 - p2) > limit || av1enc_lf_abs(p2 - p1) > limit ||
            av1enc_lf_abs(q2 - q1) > limit || av1enc_lf_abs(q3 - q2) > limit) continue;
        if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 && av1enc_lf_abs(p3 - p0) <= 1 &&
            av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1 && av1enc_lf_abs(q3 - q0) <= 1) {
            rp2[j] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            rp1[j] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            rp0[j] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            rq0[j] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            rq1[j] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
            rq2[j] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
            continue;
        }
        av1enc_lf_narrow4_h(rp1, rp0, rq0, rq1, j, p1, p0, q0, q1, thresh);
    }
}

/* AV1 Section 7.14 Luma TX_16X16 14-sample deblock spans (vertical & horizontal). */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span14_v(
    uint8_t *q, int stride, unsigned count, int limit, int blimit, int thresh)
{
    for (unsigned j = 0u; j < count; ++j, q += stride) {
        int p0 = q[-1], q0 = q[0];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = q[-2], q1 = q[1];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        int p3 = q[-4], p2 = q[-3], q2 = q[2], q3 = q[3];
        if (av1enc_lf_abs(p3 - p2) > limit || av1enc_lf_abs(p2 - p1) > limit ||
            av1enc_lf_abs(q2 - q1) > limit || av1enc_lf_abs(q3 - q2) > limit) continue;
        if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 && av1enc_lf_abs(p3 - p0) <= 1 &&
            av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1 && av1enc_lf_abs(q3 - q0) <= 1) {
            int p6 = q[-7], p5 = q[-6], p4 = q[-5];
            int q4 = q[ 4], q5 = q[ 5], q6 = q[ 6];
            if (av1enc_lf_abs(p4 - p0) <= 1 && av1enc_lf_abs(p5 - p0) <= 1 && av1enc_lf_abs(p6 - p0) <= 1 &&
                av1enc_lf_abs(q4 - q0) <= 1 && av1enc_lf_abs(q5 - q0) <= 1 && av1enc_lf_abs(q6 - q0) <= 1) {
                int s[14] = { p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6 };
                int box = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
                for (int k = -6; k < 6; ++k) {
                    int idx = k + 7;
                    int sum = box + s[idx] + s[idx - 1] + s[idx + 1];
                    q[k] = (uint8_t)((sum + 8) >> 4);
                    int add_i = idx + 7; if (add_i > 13) add_i = 13;
                    int sub_i = idx - 6; if (sub_i < 0) sub_i = 0;
                    box += s[add_i] - s[sub_i];
                }
                continue;
            }
            q[-3] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            q[-2] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            q[-1] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            q[ 0] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            q[ 1] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
            q[ 2] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
            continue;
        }
        av1enc_lf_narrow4_v(q, p1, p0, q0, q1, thresh);
    }
}

static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span14_h(
    uint8_t *rq0, int stride, unsigned count, int limit, int blimit, int thresh)
{
    uint8_t *rp0 = rq0 - stride, *rp1 = rp0 - stride, *rq1 = rq0 + stride;
    for (unsigned j = 0u; j < count; ++j) {
        int p0 = rp0[j], q0 = rq0[j];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = rp1[j], q1 = rq1[j];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        uint8_t *rp2 = rp1 - stride, *rp3 = rp2 - stride, *rq2 = rq1 + stride, *rq3 = rq2 + stride;
        int p3 = rp3[j], p2 = rp2[j], q2 = rq2[j], q3 = rq3[j];
        if (av1enc_lf_abs(p3 - p2) > limit || av1enc_lf_abs(p2 - p1) > limit ||
            av1enc_lf_abs(q2 - q1) > limit || av1enc_lf_abs(q3 - q2) > limit) continue;
        if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 && av1enc_lf_abs(p3 - p0) <= 1 &&
            av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1 && av1enc_lf_abs(q3 - q0) <= 1) {
            uint8_t *rp4 = rp3 - stride, *rp5 = rp4 - stride, *rp6 = rp5 - stride;
            uint8_t *rq4 = rq3 + stride, *rq5 = rq4 + stride, *rq6 = rq5 + stride;
            int p6 = rp6[j], p5 = rp5[j], p4 = rp4[j];
            int q4 = rq4[j], q5 = rq5[j], q6 = rq6[j];
            if (av1enc_lf_abs(p4 - p0) <= 1 && av1enc_lf_abs(p5 - p0) <= 1 && av1enc_lf_abs(p6 - p0) <= 1 &&
                av1enc_lf_abs(q4 - q0) <= 1 && av1enc_lf_abs(q5 - q0) <= 1 && av1enc_lf_abs(q6 - q0) <= 1) {
                int s[14] = { p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6 };
                uint8_t *dst[12] = { rp5, rp4, rp3, rp2, rp1, rp0, rq0, rq1, rq2, rq3, rq4, rq5 };
                int box = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
                for (int k = 0; k < 12; ++k) {
                    int idx = k + 1;
                    int sum = box + s[idx] + s[idx - 1] + s[idx + 1];
                    dst[k][j] = (uint8_t)((sum + 8) >> 4);
                    int add_i = idx + 7; if (add_i > 13) add_i = 13;
                    int sub_i = idx - 6; if (sub_i < 0) sub_i = 0;
                    box += s[add_i] - s[sub_i];
                }
                continue;
            }
            rp2[j] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            rp1[j] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            rp0[j] = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            rq0[j] = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            rq1[j] = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
            rq2[j] = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
            continue;
        }
        av1enc_lf_narrow4_h(rp1, rp0, rq0, rq1, j, p1, p0, q0, q1, thresh);
    }
}

/* AV1 Section 7.14 Chroma TX_8X8 6-sample & TX_4X4 4-sample deblock spans. */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span6_v(
    uint8_t *q, int stride, unsigned count, int limit, int blimit, int thresh)
{
    for (unsigned j = 0u; j < count; ++j, q += stride) {
        int p0 = q[-1], q0 = q[0];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = q[-2], q1 = q[1];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        int p2 = q[-3], q2 = q[2];
        if (av1enc_lf_abs(p2 - p1) > limit || av1enc_lf_abs(q2 - q1) > limit) continue;
        if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 &&
            av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1) {
            q[-2] = (uint8_t)((3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3);
            q[-1] = (uint8_t)((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            q[ 0] = (uint8_t)((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            q[ 1] = (uint8_t)((p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3);
            continue;
        }
        av1enc_lf_narrow4_v(q, p1, p0, q0, q1, thresh);
    }
}

static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span6_h(
    uint8_t *rq0, int stride, unsigned count, int limit, int blimit, int thresh)
{
    uint8_t *rp0 = rq0 - stride, *rp1 = rp0 - stride, *rp2 = rp1 - stride;
    uint8_t *rq1 = rq0 + stride, *rq2 = rq1 + stride;
    for (unsigned j = 0u; j < count; ++j) {
        int p0 = rp0[j], q0 = rq0[j];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = rp1[j], q1 = rq1[j];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        int p2 = rp2[j], q2 = rq2[j];
        if (av1enc_lf_abs(p2 - p1) > limit || av1enc_lf_abs(q2 - q1) > limit) continue;
        if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 &&
            av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1) {
            rp1[j] = (uint8_t)((3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3);
            rp0[j] = (uint8_t)((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            rq0[j] = (uint8_t)((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            rq1[j] = (uint8_t)((p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3);
            continue;
        }
        av1enc_lf_narrow4_h(rp1, rp0, rq0, rq1, j, p1, p0, q0, q1, thresh);
    }
}

static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span4_v(
    uint8_t *q, int stride, unsigned count, int limit, int blimit, int thresh)
{
    for (unsigned j = 0u; j < count; ++j, q += stride) {
        int p0 = q[-1], q0 = q[0];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = q[-2], q1 = q[1];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        av1enc_lf_narrow4_v(q, p1, p0, q0, q1, thresh);
    }
}

static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_span4_h(
    uint8_t *rq0, int stride, unsigned count, int limit, int blimit, int thresh)
{
    uint8_t *rp0 = rq0 - stride, *rp1 = rp0 - stride, *rq1 = rq0 + stride;
    for (unsigned j = 0u; j < count; ++j) {
        int p0 = rp0[j], q0 = rq0[j];
        int d0 = av1enc_lf_abs(p0 - q0);
        if ((d0 << 1) > blimit) continue;
        int p1 = rp1[j], q1 = rq1[j];
        if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
            (d0 << 1) + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) continue;
        av1enc_lf_narrow4_h(rp1, rp0, rq0, rq1, j, p1, p0, q0, q1, thresh);
    }
}

static inline void av1enc_lf_filter8_1d(uint8_t *q, int step, int limit, int blimit, int thresh) {
    if (step == 1) av1enc_lf_span8_v(q, 1, 1u, limit, blimit, thresh);
    else av1enc_lf_span8_h(q, step, 1u, limit, blimit, thresh);
}

static inline void av1enc_lf_filter14_1d(uint8_t *q, int step, int limit, int blimit, int thresh) {
    if (step == 1) av1enc_lf_span14_v(q, 1, 1u, limit, blimit, thresh);
    else av1enc_lf_span14_h(q, step, 1u, limit, blimit, thresh);
}

static inline void av1enc_lf_filter6_1d(uint8_t *q, int step, int limit, int blimit, int thresh) {
    if (step == 1) av1enc_lf_span6_v(q, 1, 1u, limit, blimit, thresh);
    else av1enc_lf_span6_h(q, step, 1u, limit, blimit, thresh);
}
#endif /* AV1ENC_NO_LF_FILTERS */

/* Loop filter level selection from base_q_idx: L = min(63, base_q_idx >> 2). */
static inline unsigned av1enc_lf_det_level(unsigned base_q_idx)
{
    unsigned L = base_q_idx >> 2;
    return L > 63u ? 63u : L;
}

/* 64-bit integer debt rate control state (64 B aligned for wide DRAM DMA). */
typedef struct __attribute__((aligned(64))) {
    int64_t debt;
    int64_t rem;
    uint32_t cur_qindex;
    uint32_t last_frame_tag;
    uint32_t pad[10];
} Av1RateControl;

static inline void av1enc_rc_init(Av1RateControl *rc, uint32_t init_q)
{
    rc->debt = 0;
    rc->rem = 0;
    rc->cur_qindex = init_q < 4u ? 4u : init_q > 255u ? 255u : init_q;
    rc->last_frame_tag = 0u;
    for (unsigned i = 0u; i < 10u; ++i) rc->pad[i] = 0u;
}

static inline void av1enc_rc_commit(Av1RateControl *rc, uint32_t frame_tag,
                                    uint32_t actual_bytes, uint64_t target_bps,
                                    uint32_t fps_num, uint32_t fps_den)
{
    if (target_bps == 0ULL || fps_num == 0u || frame_tag == rc->last_frame_tag) return;
    uint64_t num = target_bps * (uint64_t)fps_den + (uint64_t)rc->rem;
    int64_t target_bits = (int64_t)(num / (uint64_t)fps_num);
    rc->rem = (int64_t)(num % (uint64_t)fps_num);
    int64_t actual_bits = (int64_t)actual_bytes * 8LL;
    int64_t d = rc->debt + actual_bits - target_bits;
    int64_t cap = 8LL * target_bits;
    if (d > cap) d = cap;
    if (d < -cap) d = -cap;
    rc->debt = d;

    int q = (int)rc->cur_qindex;
    if (d > target_bits / 4LL) {
        q += (d > 2LL * target_bits) ? 8 : 4;
    } else if (d < -(target_bits / 4LL)) {
        q -= (d < -2LL * target_bits) ? 8 : 4;
    }
    if (q < 4) q = 4;
    if (q > 255) q = 255;
    rc->cur_qindex = (uint32_t)q;
    rc->last_frame_tag = frame_tag;
}

#endif /* AV1ENC_LOOP_H */
