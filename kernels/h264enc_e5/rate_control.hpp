// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "encoder.hpp"

namespace h264enc {

inline void rc_init(RateControlState &rc, uint32_t qp, uint32_t target_bps) {
    rc.debt = 0;
    rc.remainder = 0;
    rc.next_qp = target_bps ? 26u : qp;
    rc.target_bps = target_bps;
    rc.last_bytes = 0;
    rc.last_qp = rc.next_qp;
}

// 64-bit integer frame-level rate controller.
// Called ONLY after a complete access unit has been committed.
inline void rc_commit(RateControlState &rc, uint32_t actual_bytes,
                      uint32_t fps_num, uint32_t fps_den) {
    rc.last_bytes = actual_bytes;
    rc.last_qp = rc.next_qp;
    if (!rc.target_bps)
        return;
    const uint64_t num = rc.remainder + uint64_t(rc.target_bps) * uint64_t(fps_den);
    const int64_t budget = int64_t(num / uint64_t(fps_num));
    rc.remainder = num % uint64_t(fps_num);
    const int64_t actual_bits = int64_t(actual_bytes) * 8ll;
    int64_t debt = rc.debt + (actual_bits - budget);
    const int64_t limit = 8ll * budget;
    if (debt > limit) debt = limit;
    else if (debt < -limit) debt = -limit;
    rc.debt = debt;
    int qp = int(rc.next_qp);
    if (debt > 2ll * budget) ++qp;
    else if (debt < -2ll * budget) --qp;
    if (qp < 1) qp = 1;
    else if (qp > 51) qp = 51;
    rc.next_qp = uint32_t(qp);
}

}  // namespace h264enc
