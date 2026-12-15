// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

static void parser_references(ParserWork& w) {
    w.parser_dpb.count = 0;
    for (auto& p : w.stream.dpb) {
        if (p.reference) {
            w.parser_dpb.picture[w.parser_dpb.count++] = {nullptr, p.width, p.height, p.poc, p.slot};
        }
    }
}

static bool bump(ParserWork& w) {
    PictureInfo* next = nullptr;
    for (auto& p : w.stream.dpb) {
        if (p.pending && (!next || p.poc < next->poc)) next = &p;
    }
    if (!next) return false;
    w.result->output[w.result->out_count++] = *next;
    next->pending = 0;
    // The reader transfers these pixels after the dispatch returns.
    w.emitted |= 1u << next->slot;
    return true;
}

static bool wants_bump(const ParserWork& w, bool before_decode) {
    const auto& s = *w.slice.sps;
    unsigned layer = s.sublayers - 1;
    unsigned full = 0, pending = 0;
    for (const auto& p : w.stream.dpb) {
        full += p.reference || p.pending;
        if (!p.pending) continue;
        ++pending;
        if (s.latency[layer] && p.latency >= s.reorder[layer] + s.latency[layer] - 1u)
            return true;
    }
    return pending > s.reorder[layer] || (before_decode && full >= s.buffering[layer]);
}

static HevcStatus select_references(ParserWork& w) {
    auto& s = w.slice;
    auto st = hevc_lists(&w.parser_dpb, &s);
    if (st) return st;
    for (unsigned l = 0; l < 2; ++l) {
        for (unsigned i = 0; i < s.refs[l]; ++i) {
            unsigned r = 0;
            while (r < w.parser_dpb.count && w.parser_dpb.picture[r].poc != s.list[l][i].poc) ++r;
            if (r == w.parser_dpb.count) return HEVC_REFERENCE;
            unsigned slot = w.parser_dpb.picture[r].slot;
            const auto& p = w.stream.dpb[slot];
            if (p.width != s.sps->width || p.height != s.sps->height || p.ctb != s.sps->ctb)
                return HEVC_REFERENCE;
            w.record.ref_slot[l][i] = slot;
        }
    }
    return HEVC_OK;
}

static HevcStatus start_dpb(ParserWork& w) {
    auto& s = w.slice;
    auto st = hevc_poc(&w.stream.poc, &s);
    if (st) return st;
    if (s.nal_type >= 16 && s.no_rasl_output) {
        if (!s.no_output_prior && s.nal_type != 21) {
            while (bump(w)) {}
        }
        for (auto& p : w.stream.dpb) p.pending = p.reference = 0;
    }
    parser_references(w);
    st = select_references(w);
    if (st) return st;
    for (auto& p : w.stream.dpb) {
        if (!p.reference) continue;
        p.reference = Unused;
        for (unsigned i = 0; i < s.keep_count; ++i) {
            if (p.poc == s.keep[i].poc)
                p.reference = s.keep[i].long_term ? LongTerm : ShortTerm;
        }
    }
    parser_references(w);
    while (wants_bump(w, true)) {
        if (!bump(w)) return HEVC_SPACE;
    }
    for (unsigned i = 0; i < DPB_SLOTS; ++i) {
        const auto& p = w.stream.dpb[i];
        if (!p.reference && !p.pending && !(w.emitted & (1u << i))) {
            w.slot = i;
            return HEVC_OK;
        }
    }
    return HEVC_SPACE;
}

static void finish_dpb(ParserWork& w) {
    const auto& s = w.slice;
    if (s.output) {
        for (auto& p : w.stream.dpb)
            if (p.pending && p.poc > s.poc) ++p.latency;
    }
    auto& p = w.stream.dpb[w.slot];
    p.width = s.sps->width;
    p.height = s.sps->height;
    for (unsigned i = 0; i < 4; ++i) p.crop[i] = s.sps->crop[i];
    p.ctb = s.sps->ctb;
    p.slot = w.slot;
    p.poc = s.poc;
    p.reference = ShortTerm;
    p.pending = s.output;
    p.latency = 0;
    while (wants_bump(w, false) && bump(w)) {}
}

static const HevcMotion* collocated_motion(void* opaque, const HevcRefPic* p, unsigned x, unsigned y) {
    auto& w = *static_cast<ParserWork*>(opaque);
    unsigned ctb = w.slice.sps->ctb, n = (1u << ctb) - 1;
    unsigned rs = (y >> ctb) * w.slice.sps->cols + (x >> ctb);
    unsigned key = p->slot * w.max_ctus + rs;
    if (key != w.motion_key) {
        read_pages<Motion>(w.motion_address, key, 1, &w.motion_read);
        finish_reads(w);
        w.motion_key = key;
    }
    unsigned offset = (((y & n) >> 4) << (ctb - 4)) + ((x & n) >> 4);
    w.result->tmvp_hits += w.motion_read.records[offset].used != 0;
    return &w.motion_read.records[offset];
}
