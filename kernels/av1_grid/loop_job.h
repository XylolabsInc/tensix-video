// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

namespace av1_loop_job {
constexpr uint32_t page_bytes = 4096;
constexpr uint32_t stack_bytes = 16384;
constexpr uint32_t signature = 0x33564150;
constexpr uint32_t deblock_cb = 0, cdef_cb = 1, reference_cb = 2, display_cb = 3;
constexpr uint32_t metadata_cb = 4, control_cb = 5, scratch_cb = 6;
constexpr uint32_t ref_meta_cb = 7, sync_cb = 8;

#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_MATH)
constexpr uint32_t picture_pages = (AV1_FILTER_PICTURE_BYTES + page_bytes - 1) / page_bytes;
constexpr uint32_t metadata_pages = (sizeof(Av1FilterFrame) + page_bytes - 1) / page_bytes;
constexpr uint32_t scratch_pages = (sizeof(Av1GrainScratch) + stack_bytes + page_bytes - 1) / page_bytes;

struct Control {
    volatile uint32_t go_stage, done_stage, cancelled, status;
    uint32_t deblocked, cdef, reference, display, metadata, scratch, stack_top, budget;
    uint32_t rank, n_loop;
    Av1PictureLayout layout;
    Av1LoopCounts counts;
};
#endif
}
