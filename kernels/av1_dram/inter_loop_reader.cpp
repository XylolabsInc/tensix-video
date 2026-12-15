// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

extern "C" unsigned av1_stage() {
    using namespace store;
    auto& f = frame_state();
    auto& frame = f.picture.frame;
    Av1FilterFrame info;
    info.frame = frame;
    info.monochrome = f.picture.seq.monochrome;
    info.cdef = f.picture.seq.cdef && !frame.coded_lossless && !frame.intrabc;
    info.identity_matrix = f.picture.seq.identity_matrix;
    Av1PictureLayout layout{f.stride, f.rows};
    unsigned bytes = filter_picture_bytes(layout, info.monochrome);
    if (!bytes || bytes > arg(slot_bytes)) return AV1_CAPACITY;
    Pixels raw{arg(current)}, cdef{arg(directional)}, reference{arg(restored)};
    PictureSlot slot = {};
    if (frame.existing) {
        slot = f.slots[frame.existing_index];
        reference = {arg(references) + slot.physical * arg(slot_bytes)};
    } else {
        Av1LoopCounts counts = {};
        av1_deblock(&info, raw, layout, &counts);
        av1_cdef(&info, raw, cdef, layout, &counts);
        av1_restore(&info, raw, cdef, reference, layout, &counts);
        if (frame.refresh) {
            unsigned keep = 0;
            for (unsigned i = 0; i < 8; ++i)
                if (!(frame.refresh & (1u << i)) && f.slots[i].width && f.picture.ref[i].valid)
                    keep |= 1u << f.slots[i].physical;
            unsigned physical = 0;
            while (keep & (1u << physical)) ++physical;
            slot = {frame.upscaled_width, frame.height, f.stride, f.rows, physical};
            copy(Pixels{arg(references) + physical * arg(slot_bytes)}, reference, bytes);
        }
    }
    for (unsigned i = 0; i < 8; ++i) {
        if (frame.refresh & (1u << i)) f.slots[i] = slot;
        else if (!f.live.ref[i].valid) f.slots[i] = {};
    }
    if (frame.show) {
        Samples display = reference;
        if (frame.grain.apply) {
            static_assert(sizeof(Av1GrainScratch) <= 8 * page);
            auto *scratch = reinterpret_cast<Av1GrainScratch*>(get_write_ptr(0));
            av1_synthesize_grain(&info, reference, raw, layout, scratch);
            display = raw;
        }
        // All picture bases are page aligned. The allocation includes the padded last page.
        for (unsigned pos = 0; pos < bytes; pos += page) {
            auto *in = cache().at(display.offset + pos, false);
            if (cache().error) return cache().error;
            stage_page(in);
            noc_async_write_page(pos / page, output(), addr(in));
            if (!av1_wait::writes_done(arg(wait_budget))) return AV1_TIMEOUT;
        }
    }
    return AV1_OK;
}

