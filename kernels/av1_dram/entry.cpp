// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

void kernel_main() {
    using namespace store;
    auto& state = frame_state();
    auto *receipt = reinterpret_cast<uint32_t*>(get_write_ptr(6));
    auto *stack = reinterpret_cast<volatile uint32_t*>(
        get_write_ptr(0) + arg(work_pages) * page - stack_bytes);
    constexpr uint32_t pattern = 0x846feedb;
    cache().init();
    if (stage_id == 1 && !arg(frame_index)) av1_zero(&state, sizeof(state));
    else load(&state, Samples{arg(context)}, sizeof(state));
    for (unsigned i = 0; i < stack_bytes / 4; ++i) stack[i] = pattern;
    unsigned start = av1_wait::cycles();
    unsigned result = cache().error;
    if (!result && (stage_id == 1 || !state.skipped))
        result = av1_on_stack(addr((const void*)stack) + stack_bytes);
    unsigned cycles = av1_wait::cycles() - start;
    if (!result && !cache().error) save(Pixels{arg(context)}, &state, sizeof(state));
    cache().flush();
    if (cache().error) result = cache().error;
    unsigned untouched = 0;
    while (untouched < stack_bytes / 4 && stack[untouched] == pattern) ++untouched;
    if (!untouched && !result) result = AV1_CAPACITY;
    av1_zero(receipt, page);
    receipt[0] = 0x49315641; receipt[1] = result;
    receipt[3] = (arg(work_pages) + 8 + arg(rom_pages) + lines +
                  align_page(sizeof(Cache) + arg(arena_pages)) / page + 2) * page;
    receipt[4] = stack_bytes - 4 * untouched; receipt[5] = cycles;
    receipt[6] = state.picture.frame.upscaled_width; receipt[7] = state.picture.frame.height;
    receipt[8] = state.stride; receipt[9] = state.rows; receipt[10] = state.picture.seq.monochrome;
    receipt[11] = state.selected; receipt[12] = state.picture.frame.type;
    receipt[13] = state.picture.frame.existing; receipt[14] = state.picture.frame.refresh;
    receipt[15] = state.coded_spatial; receipt[16] = state.superblocks;
    receipt[17] = state.result.blocks;
    receipt[18] = arg(frame_index);
    av1_wait::publish_record(status().get_noc_addr(0), addr(receipt), page,
                             receipt[2], stage_id, arg(wait_budget));
}

