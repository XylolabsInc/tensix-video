// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

// Four 16x16 faces carry the 32-lane SFPU vectors.
static inline unsigned tile_word(unsigned v, unsigned lane) {
    return ((v & ~1u) << 5) | (v & 1u) | (lane << 1);
}

struct Tiles {
    unsigned mask;
    int32_t* input[4];

    explicit Tiles(unsigned used) : mask(used) {
        for (unsigned i = 0; i < 4; ++i) {
            if (mask & (1u << i)) {
                unsigned cb = buffer(i);
                cb_reserve_back(cb, 1);
                input[i] = reinterpret_cast<int32_t*>(get_write_ptr(cb));
            }
        }
    }

    int32_t& at(unsigned cb, unsigned vector, unsigned lane) {
        return input[cb][tile_word(vector, lane)];
    }

    static void signal(unsigned value) {
        cb_reserve_back(4, 1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(4)) = value;
        asm volatile("fence" ::: "memory");
        cb_push_back(4, 1);
    }

    void put(unsigned i, int32_t a, int32_t b, int32_t c, int32_t d) {
        unsigned word = tile_word(i >> 5, i & 31);
        input[0][word] = a;
        input[1][word] = b;
        input[2][word] = c;
        input[3][word] = d;
    }

    const int32_t* run(Work& w, unsigned op) const {
        asm volatile("fence" ::: "memory");
        for (unsigned i = 0; i < 4; ++i) {
            if (mask & (1u << i)) cb_push_back(buffer(i), 1);
        }
        signal(op | (mask << 8));
        ++w.result->batches;
        cb_wait_front(16, 1);
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        return reinterpret_cast<const int32_t*>(get_read_ptr(16));
    }

    static void release() { cb_pop_front(16, 1); }

private:
    // CB 3 is reserved for the BF16 completion handshake.
    static unsigned buffer(unsigned input) { return input == 3 ? 7 : input; }
};

inline unsigned bucket(unsigned count) {
    unsigned vectors = (count + 31) >> 5, code = 0;
    while ((1u << code) < vectors) ++code;
    return code;
}

inline int32_t take(const int32_t* result, unsigned i) {
    return result[tile_word(i >> 5, i & 31)];
}
