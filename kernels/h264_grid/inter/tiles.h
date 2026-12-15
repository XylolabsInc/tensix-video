// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

// Four 16x16 faces carry the 32-lane SFPU vectors.
static inline unsigned tile_vec_off(unsigned v) {
    return ((v & ~1u) << 5) | (v & 1u);
}

static inline unsigned tile_word(unsigned v, unsigned lane) {
    return ((v & ~1u) << 5) | (v & 1u) | (lane << 1);
}

struct Tiles {
    unsigned mask;
    int32_t* input[4];

    // The fourth operand uses CB 7. CB 3 supplies the BF16 exit format.
    static unsigned input_cb(unsigned i) { return i == 3 ? 7 : i; }

    explicit Tiles(unsigned used = 0) : mask(used) {
        for (unsigned i = 0; i < 4; ++i) {
            if (mask & (1u << i)) {
                cb_reserve_back(input_cb(i), 1);
                input[i] = reinterpret_cast<int32_t*>(get_write_ptr(input_cb(i)));
            }
        }
    }

    int32_t& at(unsigned cb, unsigned vector, unsigned lane) {
        return input[cb][tile_word(vector, lane)];
    }

    static void signal(unsigned value) {
        cb_reserve_back(4, 1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(4)) = value;
        mem_fence();
        cb_push_back(4, 1);
    }

    const int32_t* run(Work& w, unsigned op) const {
        mem_fence();
        for (unsigned i = 0; i < 4; ++i) {
            if (mask & (1u << i)) cb_push_back(input_cb(i), 1);
        }
        signal(op | (mask << 8));
        ++w.result->batches;
        cb_wait_front(16, 1);
        invalidate_l1_cache();
        mem_fence();
        return reinterpret_cast<const int32_t*>(get_read_ptr(16));
    }

    static void release() { cb_pop_front(16, 1); }
};
