#pragma once

static unsigned owner_index(unsigned side, unsigned p, unsigned x, unsigned y) {
    unsigned n = side >> (p != 0);
    unsigned offset = plane_offset(side, p) / 16;
    return offset + ((y & (n - 1)) >> 2) * (n >> 2) + ((x & (n - 1)) >> 2);
}

// Earlier minimum transform blocks in the same CTU are already in the
// owner map. Earlier CTUs must belong to the same tile and independent slice.
static int neighbor(ParserWork& w, unsigned p, int x, int y) {
    const auto& s = *w.slice.sps;
    unsigned lx = unsigned(x) << (p != 0), ly = unsigned(y) << (p != 0);
    if (x < 0 || y < 0 || lx >= s.width || ly >= s.height) return -1;
    unsigned cx = lx >> s.ctb, cy = ly >> s.ctb;
    unsigned px = w.job.x0 >> s.ctb, py = w.job.y0 >> s.ctb;
    if (cx < w.job.row_start || cx >= w.job.row_end || cy < w.job.tile_top ||
        cy > py || (cy == py && cx > px)) return -1;
    unsigned distance = (py - cy) * (w.job.row_end - w.job.row_start) + px - cx;
    if (w.job.next_ts - 1 - distance < w.job.independent_ts) return -1;
    if (w.slice.pps->constrained_intra) {
        unsigned row = (ly >> 2) & ((1u << (s.ctb - 1)) - 1);
        if (!w.picture.cell[row * w.cell_stride + (lx >> 2)].intra) return -1;
    }
    if (distance) return -2;
    return w.owner[owner_index(1u << s.ctb, p, x, y)];
}

static unsigned dependencies(ParserWork& w) {
    unsigned last = 0;
    for (unsigned i = 0; i < MAX_BLOCKS; ++i) w.owner[i] = -1;
    for (unsigned i = 0; i < w.record.block_count; ++i) {
        auto& b = w.record.blocks[i];
        unsigned n = b.side(), level = 0;
        if (!(b.flags & (Raw | Inter))) {
            auto available = [&](int x, int y) {
                int src = neighbor(w, b.plane, x, y);
                if (src >= 0 && level <= w.record.blocks[src].level) level = w.record.blocks[src].level + 1;
                return src != -1;
            };
            b.corner = available(int(b.x) - 1, int(b.y) - 1);
            b.left = b.top = 0;
            for (unsigned i = 0; i < n / 2; ++i) {
                b.left |= unsigned(available(int(b.x) - 1, b.y + 4 * i)) << i;
                b.top |= unsigned(available(b.x + 4 * i, int(b.y) - 1)) << i;
            }
        }
        b.level = level;
        if (last < level) last = level;
        for (unsigned y = 0; y < n; y += 4) {
            for (unsigned x = 0; x < n; x += 4) {
                w.owner[owner_index(w.result->ctb, b.plane, b.x + x, b.y + y)] =
                    (b.flags & Inter) ? -2 : int(i);
            }
        }
    }
    return last;
}

