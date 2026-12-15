// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/common.h"

#ifdef TRISC_MATH
#include "internal/tt-1xx/cache.h"
#include "internal/tt-1xx/blackhole/stream_io_map.h"
#pragma GCC push_options
#pragma GCC optimize ("O2")
// AV1_C99_SOURCE
#pragma GCC pop_options
#endif
// AV1_MAILBOX_SOURCE
#ifdef TRISC_MATH
// AV1_DEVICE_WAIT
#endif

using namespace av1_inter_mailbox;

#ifdef TRISC_MATH
extern "C" __attribute__((noinline, used)) void av1_inter_reconstruct_picture(Mailbox* box) {
    auto* state = reinterpret_cast<Av1IntraState*>(box->state);
    auto* picture = reinterpret_cast<uint8_t*>(box->picture);
    av1_zero(&state->counts, sizeof(state->counts));
    av1_zero(&state->inter_counts, sizeof(state->inter_counts));
    av1_zero(&state->tile, sizeof(state->tile));
    state->refs = box->refs;
    for (uint32_t i = 1; i != 0; ++i) {
        if (!av1_wait::until(av1_wait::cycles64(), box->budget, [&] {
                return box->ready >= i || box->producer_status;
            })) {
            av1_wait::publish(box->consumer_status, AV1_TIMEOUT);
            return;
        }
        if (box->producer_status) return;
        const auto& record = box->records[(i - 1) % queue_size];
        const Av1ReconEvent event = record.event;
        if (event == AV1_RECON_END) {
            box->width = state->tile.width;
            box->height = state->tile.height;
            box->monochrome = state->tile.monochrome;
            if (box->width && box->height) {
                box->stride = state->stride;
                box->rows = state->height;
                uint32_t luma = state->stride * state->height;
                box->picture_bytes = box->monochrome ? luma : luma + luma / 2;
            }
            box->counts = state->counts;
            box->inter_counts = state->inter_counts;
            av1_wait::publish(box->completed, i);
            return;
        }
        switch (event) {
            case AV1_RECON_TILE:
                av1_intra_tile(state, &record.header.tile, picture);
                break;
            case AV1_RECON_BLOCK:
                av1_intra_block(state, &record.header.block);
                break;
            case AV1_RECON_PALETTE:
                av1_intra_palette(state, &record.header.palette,
                                  reinterpret_cast<const uint8_t*>(record.payload));
                break;
            case AV1_RECON_INTER:
                if (!av1_inter_reconstruct(state, &record.header.inter)) {
                    av1_wait::publish(box->consumer_status, AV1_INVALID);
                    return;
                }
                break;
            case AV1_RECON_TX:
                if (!av1_intra_reconstruct(state, &record.header.transform,
                                           record.has_payload ? record.payload : nullptr)) {
                    av1_wait::publish(box->consumer_status, AV1_INVALID);
                    return;
                }
                break;
            default:
                av1_wait::publish(box->consumer_status, AV1_INVALID);
                return;
        }
        av1_wait::publish(box->completed, i);
    }
}

extern "C" __attribute__((naked, noinline)) void av1_inter_math_on_stack(Mailbox*, uint32_t) {
    asm volatile(
        "mv t0, sp\n"
        "mv sp, a1\n"
        "addi sp, sp, -16\n"
        "sw t0, 0(sp)\n"
        "sw ra, 4(sp)\n"
        "call av1_inter_reconstruct_picture\n"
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
    auto* box = reinterpret_cast<Mailbox*>(address);
    av1_inter_math_on_stack(box, box->stack_top);
#endif
}
