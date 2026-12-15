// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/common.h"

#ifdef TRISC_MATH
#include "internal/tt-1xx/cache.h"
#include "internal/tt-1xx/blackhole/stream_io_map.h"
#pragma GCC push_options
#pragma GCC optimize ("O2")
// AV1_FILTER_TYPES
// AV1_FILTER_SOURCE
#pragma GCC pop_options
#endif
// AV1_FILTER_JOB
#ifdef TRISC_MATH
// AV1_DEVICE_WAIT
#endif

using namespace av1_loop_job;

#ifdef TRISC_MATH
extern "C" __attribute__((noinline, used)) void av1_filter_picture(Control* job) {
    const auto* metadata = reinterpret_cast<const Av1FilterFrame*>(job->metadata);
    auto* deblocked = reinterpret_cast<uint8_t*>(job->deblocked);
    auto* cdef = reinterpret_cast<uint8_t*>(job->cdef);
    auto* reference = reinterpret_cast<uint8_t*>(job->reference);
    const uint32_t rank = job->rank;
    const uint32_t n_loop = job->n_loop;

    const auto wait_go = [&](uint32_t target) -> bool {
        if (!av1_wait::until(av1_wait::cycles64(), job->budget, [&] {
                return job->go_stage >= target || job->cancelled;
            })) {
            job->status = AV1_TIMEOUT;
            return false;
        }
        return !job->cancelled;
    };

    if (!wait_go(1)) return;
    if (job->go_stage == 1) {
        if (n_loop == 1) av1_deblock(metadata, deblocked, job->layout, &job->counts);
        else av1_deblock_pass_slice(metadata, deblocked, job->layout, 0, rank, n_loop, &job->counts);
        av1_wait::publish(job->done_stage, 1);
    }
    if (n_loop > 1) {
        if (!wait_go(2)) return;
        if (job->go_stage == 2) {
            av1_deblock_pass_slice(metadata, deblocked, job->layout, 1, rank, n_loop, &job->counts);
            av1_wait::publish(job->done_stage, 2);
        }
    }
    if (!wait_go(3)) return;
    av1_cdef_slice(metadata, deblocked, cdef, job->layout, rank, n_loop, &job->counts);
    av1_wait::publish(job->done_stage, 3);

    if (!wait_go(4)) return;
    av1_restore_slice(metadata, deblocked, cdef, reference, job->layout, rank, n_loop, &job->counts);
    av1_wait::publish(job->done_stage, 4);

    if (!wait_go(5)) return;
    if (rank == 0 && metadata->frame.show && metadata->frame.grain.apply) {
        av1_synthesize_grain(metadata, reference, reinterpret_cast<uint8_t*>(job->display),
                             job->layout, reinterpret_cast<Av1GrainScratch*>(job->scratch));
    }
    av1_wait::publish(job->done_stage, 5);
}

extern "C" __attribute__((naked, noinline)) void av1_filter_on_stack(Control*, uint32_t) {
    asm volatile(
        "mv t0, sp\n"
        "mv sp, a1\n"
        "addi sp, sp, -16\n"
        "sw t0, 0(sp)\n"
        "sw ra, 4(sp)\n"
        "call av1_filter_picture\n"
        "lw ra, 4(sp)\n"
        "lw sp, 0(sp)\n"
        "ret\n");
}
#endif

void kernel_main() {
#ifdef TRISC_MATH
    const uint32_t budget = get_arg_val<uint32_t>(0);
    if (!av1_wait::until(av1_wait::cycles64(), budget, [] {
            return av1_wait::front_ready(control_cb, 1);
        })) return;
    invalidate_l1_cache();
    const uint32_t address = av1_wait::control_address();
    if (address == av1_wait::aborted) return;
    auto* job = reinterpret_cast<Control*>(address);
    av1_filter_on_stack(job, job->stack_top);
#endif
}
