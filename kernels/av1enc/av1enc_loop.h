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

/* AV1 Section 7.14.6.3 narrow 4-tap filter (modifies p1..q1). */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_narrow4(
    uint8_t *q, int step, int p1, int p0, int q0, int q1, int thresh)
{
    int hev = (av1enc_lf_abs(p1 - p0) > thresh || av1enc_lf_abs(q1 - q0) > thresh);
    int f = av1enc_lf_clip_s8((hev ? av1enc_lf_clip_s8(p1 - q1) : 0) + 3 * (q0 - p0));
    int f1 = av1enc_lf_clip_s8(f + 4) >> 3;
    int f2 = av1enc_lf_clip_s8(f + 3) >> 3;
    q[-step] = av1enc_lf_clip_u8(p0 + f2);
    q[0]     = av1enc_lf_clip_u8(q0 - f1);
    if (!hev) {
        int f3 = (f1 + 1) >> 1;
        q[-2 * step] = av1enc_lf_clip_u8(p1 + f3);
        q[step]      = av1enc_lf_clip_u8(q1 - f3);
    }
}

/* AV1 Section 7.14 Luma TX_8X8 8-sample deblock filter (filterSize=8: flat8 or narrow4). */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_filter8_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh)
{
    int p0 = q[-step], q0 = q[0];
    int d0 = av1enc_lf_abs(p0 - q0);
    if (2 * d0 > blimit) return;
    int p1 = q[-2 * step], q1 = q[step];
    if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
        2 * d0 + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) {
        return;
    }
    int p3 = q[-4 * step], p2 = q[-3 * step], q2 = q[2 * step], q3 = q[3 * step];
    if (av1enc_lf_abs(p3 - p2) > limit || av1enc_lf_abs(p2 - p1) > limit ||
        av1enc_lf_abs(q2 - q1) > limit || av1enc_lf_abs(q3 - q2) > limit) {
        return;
    }
    if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 && av1enc_lf_abs(p3 - p0) <= 1 &&
        av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1 && av1enc_lf_abs(q3 - q0) <= 1) {
        q[-3 * step] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
        q[-2 * step] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
        q[-step]     = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
        q[0]         = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
        q[step]      = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
        q[2 * step]  = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
        return;
    }
    av1enc_lf_narrow4(q, step, p1, p0, q0, q1, thresh);
}

/* AV1 Section 7.14 Luma TX_16X16 14-sample deblock filter (filterSize=14: flat14, flat8, or narrow4). */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_filter14_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh)
{
    int p0 = q[-step], q0 = q[0];
    int d0 = av1enc_lf_abs(p0 - q0);
    if (2 * d0 > blimit) return;
    int p1 = q[-2 * step], q1 = q[step];
    if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
        2 * d0 + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) {
        return;
    }
    int p3 = q[-4 * step], p2 = q[-3 * step], q2 = q[2 * step], q3 = q[3 * step];
    if (av1enc_lf_abs(p3 - p2) > limit || av1enc_lf_abs(p2 - p1) > limit ||
        av1enc_lf_abs(q2 - q1) > limit || av1enc_lf_abs(q3 - q2) > limit) {
        return;
    }
    if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 && av1enc_lf_abs(p3 - p0) <= 1 &&
        av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1 && av1enc_lf_abs(q3 - q0) <= 1) {
        int p6 = q[-7 * step], p5 = q[-6 * step], p4 = q[-5 * step];
        int q4 = q[4 * step], q5 = q[5 * step], q6 = q[6 * step];
        if (av1enc_lf_abs(p4 - p0) <= 1 && av1enc_lf_abs(p5 - p0) <= 1 && av1enc_lf_abs(p6 - p0) <= 1 &&
            av1enc_lf_abs(q4 - q0) <= 1 && av1enc_lf_abs(q5 - q0) <= 1 && av1enc_lf_abs(q6 - q0) <= 1) {
            int s[14] = { p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6 };
            int box = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
            for (int k = -6; k < 6; ++k) {
                int idx = k + 7;
                int sum = box + s[idx] + s[idx - 1] + s[idx + 1];
                q[k * step] = (uint8_t)((sum + 8) >> 4);
                int add_i = idx + 7; if (add_i > 13) add_i = 13;
                int sub_i = idx - 6; if (sub_i < 0) sub_i = 0;
                box += s[add_i] - s[sub_i];
            }
            return;
        }
        q[-3 * step] = (uint8_t)((3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
        q[-2 * step] = (uint8_t)((2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
        q[-step]     = (uint8_t)((p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
        q[0]         = (uint8_t)((p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
        q[step]      = (uint8_t)((p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
        q[2 * step]  = (uint8_t)((p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
        return;
    }
    av1enc_lf_narrow4(q, step, p1, p0, q0, q1, thresh);
}

/* AV1 Section 7.14 Chroma TX_8X8 6-sample deblock filter (filterSize=6: flat6 or narrow4). */
static __attribute__((noinline, unused, AV1_LF_OPT)) void av1enc_lf_filter6_1d(
    uint8_t *q, int step, int limit, int blimit, int thresh)
{
    int p0 = q[-step], q0 = q[0];
    int d0 = av1enc_lf_abs(p0 - q0);
    if (2 * d0 > blimit) return;
    int p1 = q[-2 * step], q1 = q[step];
    if (av1enc_lf_abs(p1 - p0) > limit || av1enc_lf_abs(q1 - q0) > limit ||
        2 * d0 + (av1enc_lf_abs(p1 - q1) >> 1) > blimit) {
        return;
    }
    int p2 = q[-3 * step], q2 = q[2 * step];
    if (av1enc_lf_abs(p2 - p1) > limit || av1enc_lf_abs(q2 - q1) > limit) {
        return;
    }
    if (av1enc_lf_abs(p1 - p0) <= 1 && av1enc_lf_abs(p2 - p0) <= 1 &&
        av1enc_lf_abs(q1 - q0) <= 1 && av1enc_lf_abs(q2 - q0) <= 1) {
        q[-2 * step] = (uint8_t)((3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3);
        q[-step]     = (uint8_t)((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
        q[0]         = (uint8_t)((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
        q[step]      = (uint8_t)((p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3);
        return;
    }
    av1enc_lf_narrow4(q, step, p1, p0, q0, q1, thresh);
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
