// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static inline unsigned owner_index(unsigned side, unsigned p, unsigned x, unsigned y) {
    unsigned n = side >> (p != 0);
    unsigned offset = plane_offset(side, p) >> 4;
    return offset + ((y & (n - 1)) >> 2) * (n >> 2) + ((x & (n - 1)) >> 2);
}

static unsigned dependencies(ParserWork& w) {
    const unsigned bcount = w.record.block_count;
    bool has_intra = false, has_raw = false;
    for (unsigned i = 0; i < bcount; ++i) {
        unsigned fl = w.record.blocks[i].flags;
        if (!(fl & (Raw | Inter))) {
            has_intra = true;
            break;
        }
        if (fl & Raw) has_raw = true;
    }
    w.record.has_intra = has_intra || has_raw;
    w.record.needs_above = 0;
    if (!has_intra) {
        for (unsigned i = 0; i < bcount; ++i) w.record.blocks[i].level = 0;
        return 0;
    }
    auto* owner32 = reinterpret_cast<uint32_t*>(w.owner);
    for (unsigned i = 0; i < MAX_BLOCKS / 2; ++i) owner32[i] = 0xffffffffu;

    const auto& s = *w.slice.sps;
    const unsigned ctb_log2 = s.ctb, side = 1u << ctb_log2;
    const unsigned px = w.job.x0 >> ctb_log2, py = w.job.y0 >> ctb_log2;
    const unsigned row_start = w.job.row_start, row_end = w.job.row_end;
    const unsigned tile_top = w.job.tile_top, tile_w = row_end - row_start;
    const unsigned max_dist = (w.job.next_ts - 1) - w.job.independent_ts;
    const bool cip = w.slice.pps->constrained_intra != 0;
    const unsigned cell_mask = (1u << (ctb_log2 - 1)) - 1;
    const unsigned cell_stride = w.cell_stride;
    const HevcCell* cells = w.picture.cell;
    bool needs_above = false;

    auto neighbor_fast = [&](unsigned p, int x, int y) -> int {
        if (x < 0 || y < 0) return -1;
        unsigned sub = p != 0;
        unsigned lx = unsigned(x) << sub, ly = unsigned(y) << sub;
        if (lx >= s.width || ly >= s.height) return -1;
        unsigned cx = lx >> ctb_log2, cy = ly >> ctb_log2;
        if (cx == px && cy == py) {
            if (cip && !cells[((ly >> 2) & cell_mask) * cell_stride + (lx >> 2)].intra) return -1;
            return w.owner[owner_index(side, p, unsigned(x), unsigned(y))];
        }
        if (cx < row_start || cx >= row_end || cy < tile_top ||
            cy > py || (cy == py && cx > px)) return -1;
        unsigned distance = (py - cy) * tile_w + px - cx;
        if (distance > max_dist) return -1;
        if (cip && !cells[((ly >> 2) & cell_mask) * cell_stride + (lx >> 2)].intra) return -1;
        if (cy < py) needs_above = true;
        return -2;
    };

    unsigned last = 0;
    for (unsigned i = 0; i < bcount; ++i) {
        auto& b = w.record.blocks[i];
        unsigned n = b.side(), level = 0;
        if (!(b.flags & (Raw | Inter))) {
            auto available = [&](int x, int y) {
                int src = neighbor_fast(b.plane, x, y);
                if (src >= 0 && level <= w.record.blocks[src].level) level = w.record.blocks[src].level + 1;
                return src != -1;
            };
            b.corner = available(int(b.x) - 1, int(b.y) - 1);
            unsigned left_mask = 0, top_mask = 0;
            unsigned chunks = n >> 1;
            int bx = int(b.x), by = int(b.y);
            for (unsigned k = 0; k < chunks; ++k) {
                left_mask |= unsigned(available(bx - 1, by + int(k << 2))) << k;
                top_mask |= unsigned(available(bx + int(k << 2), by - 1)) << k;
            }
            b.left = left_mask;
            b.top = top_mask;
        }
        b.level = level;
        if (last < level) last = level;
        int16_t tag = (b.flags & Inter) ? -2 : int16_t(i);
        unsigned p = b.plane, pn = side >> (p != 0);
        unsigned p_stride = pn >> 2;
        unsigned base = (plane_offset(side, p) >> 4) + ((b.y & (pn - 1)) >> 2) * p_stride + ((b.x & (pn - 1)) >> 2);
        unsigned cells_n = n >> 2;
        for (unsigned cy = 0; cy < cells_n; ++cy) {
            int16_t* row = w.owner + base + cy * p_stride;
            for (unsigned cx = 0; cx < cells_n; ++cx) row[cx] = tag;
        }
    }
    w.record.needs_above = needs_above;
    return last;
}

