// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "annexb.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <cassert>

int main() {
    using namespace h264enc;
    Pixels work{};
    Record record{};
    ScalarMath math;
    std::fill_n(work.source, 256, 128);
    std::fill_n(work.source + 256, 64, 0);
    std::fill_n(work.source + 320, 64, 255);
    analyze(work, record, nullptr, nullptr, 26, math);
    assert(record.luma_mode == 2 && record.chroma_mode == 0);
    assert(record.luma_ac == 0 && record.chroma_cbp == 1);
    assert(record.dc[1][0] < 0 && record.dc[2][0] > 0);
    assert(std::all_of(record.nz, record.nz + 24, [](unsigned n) { return n == 0; }));
    assert(work.prediction[0] == 128 && work.prediction[256] == 128);

    Edges above{};
    for (unsigned x = 0; x < 16; ++x) {
        above.bottom[x] = uint8_t(x * 16);
        for (unsigned y = 0; y < 16; ++y)
            work.source[16 * y + x] = above.bottom[x];
    }
    analyze(work, record, &above, nullptr, 26, math);
    assert(record.luma_mode == 0 && record.luma_ac == 0);
    assert(round_shift(-3, 1) == -1 && floor_shift(-3, 1) == -2);
    assert(quantize(-20, 13107, 15) == -8);
    assert(quantize(-7000, 13107, 15) == -2063);

    uint8_t bytes[2 * page_size]{};
    Buffer output{bytes, sizeof(bytes)};
    AnnexB<Buffer> writer(output);
    writer.nal(0x65);
    for (unsigned i = 5; i < page_size - 2; ++i)
        writer.rbsp_byte(0x77);
    writer.rbsp_byte(0);
    writer.rbsp_byte(0);
    writer.rbsp_byte(1);
    writer.finish();
    assert(bytes[page_size - 2] == 0 && bytes[page_size - 1] == 0);
    assert(bytes[page_size] == 3 && bytes[page_size + 1] == 1);
    assert(bytes[page_size + 2] == 0x80 && output.bytes == page_size + 3);
}
