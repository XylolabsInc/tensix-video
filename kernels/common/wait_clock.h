// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef TENSIX_VIDEO_WAIT_CLOCK_H
#define TENSIX_VIDEO_WAIT_CLOCK_H

#include <stdint.h>

namespace codec {

class WaitClock {
public:
    WaitClock() : WaitClock(low_word()) {}
    constexpr explicit WaitClock(uint32_t start) : previous_(start), phase_(start & 255u) {}

    bool sample() { return sample_with(low_word); }

    bool expired(uint64_t ticks) {
        return !sample() || elapsed_ >= ticks;
    }

    uint64_t elapsed_units() const { return (elapsed_ + phase_) >> 8; }

    bool expired_units(uint64_t units) {
        return !sample() || elapsed_units() >= units;
    }

private:
    static uint32_t low_word() {
        asm volatile("" ::: "memory");
        return *reinterpret_cast<const volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }

    template <typename Read>
    bool sample_with(Read read) {
        for (unsigned rejected = 0; rejected < 64; ++rejected) {
            const uint32_t now = read();
            const uint32_t delta = now - previous_;
            if (delta < (1u << 31)) {
                elapsed_ += delta;
                previous_ = now;
                return true;
            }
        }
        return false;
    }

    uint64_t elapsed_ = 0;
    uint32_t previous_;
    uint32_t phase_;
};

}  // namespace codec

#endif
