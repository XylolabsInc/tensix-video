// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "pixels.hpp"

namespace h264enc {

#ifndef H264_LARGE_TABLE
#define H264_LARGE_TABLE
#include "../h264/constants.inc"
#undef H264_LARGE_TABLE
#else
#include "../h264/constants.inc"
#endif

struct DeblockPlanes {
    uint8_t *base[3];
    unsigned stride[3];
};

inline void deblock_edge_scalar(int line[20], unsigned start, int active,
                                int p_ref, int q_ref, int p_nz, int q_nz,
                                int dmv_x, int dmv_y, int a, int b,
                                int c1, int c2, int c3, int chroma) {
    if (active < 1)
        return;
    int bs = 0;
    if (p_ref < 0 || q_ref < 0)
        bs = active > 1 ? 4 : 3;
    else if (p_nz + q_nz > 0)
        bs = 2;
    else if (p_ref != q_ref || magnitude(dmv_x) > 3 || magnitude(dmv_y) > 3)
        bs = 1;
    if (!bs)
        return;

    const int p3 = line[start + 0], p2 = line[start + 1], p1 = line[start + 2], p0 = line[start + 3];
    const int q0 = line[start + 4], q1 = line[start + 5], q2 = line[start + 6], q3 = line[start + 7];
    const int d0 = magnitude(p0 - q0);
    if (d0 >= a || magnitude(p1 - p0) >= b || magnitude(q1 - q0) >= b)
        return;

    const bool ap = !chroma && magnitude(p2 - p0) < b;
    const bool aq = !chroma && magnitude(q2 - q0) < b;
    if (bs < 4) {
        const int tc0 = bs == 1 ? c1 : bs == 2 ? c2 : c3;
        const int tc = tc0 + int(ap) + int(aq) + chroma;
        const int delta = clamp_int(round_shift(4 * (q0 - p0) + p1 - q1, 3), -tc, tc);
        line[start + 3] = clamp_int(p0 + delta, 0, 255);
        line[start + 4] = clamp_int(q0 - delta, 0, 255);
        const int mean = (p0 + q0 + 1) >> 1;
        if (ap)
            line[start + 2] = p1 + clamp_int(floor_shift(p2 + mean - 2 * p1, 1), -tc0, tc0);
        if (aq)
            line[start + 5] = q1 + clamp_int(floor_shift(q2 + mean - 2 * q1, 1), -tc0, tc0);
        return;
    }

    const bool close = d0 < (a >> 2) + 2;
    if (close && ap) {
        line[start + 3] = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
        line[start + 2] = (p2 + p1 + p0 + q0 + 2) >> 2;
        line[start + 1] = (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3;
    } else {
        line[start + 3] = (2 * p1 + p0 + q1 + 2) >> 2;
    }
    if (close && aq) {
        line[start + 4] = (q2 + 2 * q1 + 2 * q0 + 2 * p0 + p1 + 4) >> 3;
        line[start + 5] = (q2 + q1 + q0 + p0 + 2) >> 2;
        line[start + 6] = (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3;
    } else {
        line[start + 4] = (2 * q1 + q0 + p1 + 2) >> 2;
    }
}

struct ScalarDeblock {
    void deblock_mb(const DeblockPlanes &planes, const Neighbor &cur, const Neighbor *prior,
                    unsigned dir, int luma_qp, int uv_qp) {
        const bool has_prior = prior != nullptr;
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned p = j < 16 ? 0u : j < 24 ? 1u : 2u;
            const unsigned along = j < 16 ? j : j < 24 ? j - 16 : j - 24;
            const unsigned side = p ? 8u : 16u;
            const int qp = p ? uv_qp : luma_qp;
            const int step = dir ? int(planes.stride[p]) : 1;
            uint8_t *center = planes.base[p] + along * (dir ? 1u : planes.stride[p]);
            int line[20]{};
            for (int i = -4; i < int(side); ++i)
                if (has_prior || i >= 0)
                    line[i + 4] = center[i * step];
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned edge = p ? 2 * e : e;
                if (edge >= 4 || (!edge && !has_prior))
                    continue;
                const Neighbor &pm = edge ? cur : *prior;
                const unsigned seg = along / (p ? 2u : 4u);
                const unsigned qcell = dir ? edge * 4 + seg : 4 * seg + edge;
                const unsigned pcell = dir ? (edge ? edge - 1 : 3) * 4 + seg
                                           : 4 * seg + (edge ? edge - 1 : 3);
                deblock_edge_scalar(line, 4 * e, edge ? 1 : 2, pm.motion.ref, cur.motion.ref,
                                    pm.nz[pcell], cur.nz[qcell],
                                    int(pm.motion.mv_x) - int(cur.motion.mv_x),
                                    int(pm.motion.mv_y) - int(cur.motion.mv_y),
                                    alpha[qp], beta[qp], tc1[qp], tc2[qp], tc3[qp], p != 0);
            }
            const int first = has_prior ? -3 : 0;
            const int limit = p ? 8 : 15;
            for (int i = first; i < limit; ++i)
                center[i * step] = uint8_t(line[i + 4]);
        }
    }
};

template<class Deblocker>
inline void deblock_picture_host(const Picture &p, uint8_t *coded, const Record *records,
                                 Deblocker &deblocker) {
    const unsigned cols = p.cols(), rows = p.rows();
    const unsigned y_w = 16 * cols, y_h = 16 * rows, c_w = 8 * cols, c_h = 8 * rows;
    const unsigned y_size = y_w * y_h, c_size = c_w * c_h;
    const int luma_qp = int(p.qp), uv_qp = chroma_qp(luma_qp);
    for (unsigned my = 0; my < rows; ++my) {
        for (unsigned mx = 0; mx < cols; ++mx) {
            const unsigned idx = my * cols + mx;
            const DeblockPlanes planes{
                {coded + (16 * my) * y_w + 16 * mx,
                 coded + y_size + (8 * my) * c_w + 8 * mx,
                 coded + y_size + c_size + (8 * my) * c_w + 8 * mx},
                {y_w, c_w, c_w}
            };
            const Neighbor &cur = records[idx].info;
            deblocker.deblock_mb(planes, cur, mx ? &records[idx - 1].info : nullptr, 0, luma_qp, uv_qp);
            deblocker.deblock_mb(planes, cur, my ? &records[idx - cols].info : nullptr, 1, luma_qp, uv_qp);
        }
    }
}

}  // namespace h264enc
