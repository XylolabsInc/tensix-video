// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "common/picture.hpp"
#include "decoder_lanes.hpp"

namespace video {
struct Transport {
    uint32_t state_pages = 208, frame_pages;
    uint8_t *persistent, *syntax;
    int32_t *operand, *second;
    std::vector<uint8_t> storage, output;
    std::array<int32_t, 1024> a{}, b{}, result{};

    void begin(bool two = false) {
        operand = a.data();
        second = two ? b.data() : nullptr;
        a.fill(0);
        b.fill(0);
    }
    const int32_t *run(unsigned op, unsigned = 16) {
        for (unsigned j = 0; j < 32; ++j) {
            lane_program(op, [&](unsigned pos) {
                return pos < 32 ? a[lane_offset(pos, j)] : b[lane_offset(pos - 32, j)];
            }, [&](unsigned pos, int32_t value) {
                result[lane_offset(pos, j)] = value;
            });
        }
        return result.data();
    }
    void release(unsigned = 16) {}

    void read(unsigned id, void *p, unsigned n) {
        std::memcpy(p, storage.data() + page * id, page * n);
    }
    void write(unsigned id, const void *p, unsigned n) {
        std::memcpy(storage.data() + page * id, p, page * n);
    }
    void write_output(unsigned id, const uint8_t *p) {
        std::memcpy(output.data() + page * id, p, page);
    }
};
}  // namespace video

#include "h264/reconstruct.hpp"

int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::runtime_error("usage: repository_decoder ACCESS_UNITS OUTPUT");
        std::ifstream input(argv[1], std::ios::binary);
        std::ofstream result(argv[2], std::ios::binary);
        if (!input || !result)
            throw std::runtime_error("could not open input or output");
        const unsigned mbs = H264_MAX_MBS, f = video::pages(384 * mbs);
        const unsigned motion = video::pages(sizeof(h264::Record) * mbs);
        std::vector<uint8_t> persistent(208 * video::page), scratch((256 + f + 2 * motion) * video::page);
        std::vector<uint8_t> syntax(65536), unit(65536);
        video::Transport transport{};
        transport.frame_pages = f;
        transport.persistent = persistent.data();
        transport.syntax = syntax.data();
        transport.storage.resize(17 * (f + motion) * video::page);
        transport.output.resize(17 * f * video::page);
        bool first = true;
        for (;;) {
            uint32_t len = 0;
            if (!input.read(reinterpret_cast<char *>(&len), sizeof(len)) || len > unit.size() ||
                !input.read(reinterpret_cast<char *>(unit.data()), len))
                throw std::runtime_error("invalid length-prefixed access unit");
            video::Arena memory{scratch.data(), scratch.data() + scratch.size()};
            video::Completion done{};
            h264::Decoder::dispatch(transport, memory, done, unit.data(), len, first);
            if (done.status)
                throw std::runtime_error("repository decoder status " + std::to_string(done.status));
            for (unsigned i = 0; i < done.count; ++i) {
                const auto &frame = done.display[i];
                result.write(reinterpret_cast<const char *>(transport.output.data() + i * f * video::page),
                             frame.width * frame.height * 3 / 2);
            }
            if (!len) break;
            first = false;
        }
        if (!result)
            throw std::runtime_error("decoder output write failed");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
