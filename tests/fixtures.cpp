// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "annexb.hpp"
#include "deblock.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <cassert>

int main() {
    using namespace h264enc;
    Pixels work{};
    Record record{};
    Record alt{};
    ScalarMath math;

    // E1 intra prediction, DC-only chroma, negative level and level bound.
    std::fill_n(work.source, 256, 128);
    std::fill_n(work.source + 256, 64, 0);
    std::fill_n(work.source + 320, 64, 255);
    analyze(work, record, nullptr, nullptr, 26, math);
    assert(record.info.motion.kind == mb_intra && record.info.motion.ref == -1);
    assert(record.luma_mode == 2 && record.chroma_mode == 0);
    assert(record.luma_cbp == 0 && record.chroma_cbp == 1);
    assert(record.dc[1][0] < 0 && record.dc[2][0] > 0);
    assert(std::all_of(record.info.nz, record.info.nz + 24, [](unsigned n) { return n == 0; }));
    assert(work.prediction[0] == 128 && work.prediction[256] == 128);

    Edges above{};
    for (unsigned x = 0; x < 16; ++x) {
        above.bottom[x] = uint8_t(x * 16);
        for (unsigned y = 0; y < 16; ++y)
            work.source[16 * y + x] = above.bottom[x];
    }
    analyze(work, record, &above, nullptr, 26, math);
    assert(record.luma_mode == 0 && record.luma_cbp == 0);
    assert(round_shift(-3, 1) == -1 && floor_shift(-3, 1) == -2);
    assert(quantize(-20, 13107, 15) == -8);
    assert(quantize(-7000, 13107, 15) == -2063);

    // Annex B emulation prevention across a page boundary.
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

    // E2 MV prediction and P_Skip derivation.
    Neighbor na{}, nb{}, nc{};
    na.motion = {12, -8, 0, mb_inter};
    nb.motion = {4, 16, 0, mb_inter};
    nc.motion = {20, 4, 0, mb_inter};
    Vec mvp = predict_mv(&na, nullptr, nullptr);
    assert(mvp.x == 12 && mvp.y == -8);
    Vec smv = predict_skip_mv(&na, nullptr, mvp);
    assert(smv.x == 0 && smv.y == 0);
    mvp = predict_mv(&na, &nb, &nc);
    assert(mvp.x == 12 && mvp.y == 4);
    smv = predict_skip_mv(&na, &nb, mvp);
    assert(smv.x == 12 && smv.y == 4);

    // Single inter neighbor match bypasses median with zero.
    Neighbor intra_nb{};
    intra_nb.motion = {0, 0, -1, mb_intra};
    mvp = predict_mv(&intra_nb, &nb, &intra_nb);
    assert(mvp.x == 4 && mvp.y == 16);
    // Intra neighbor does not trigger P_Skip zero rule.
    smv = predict_skip_mv(&intra_nb, &nb, mvp);
    assert(smv.x == 4 && smv.y == 16);

    // Zero inter neighbor triggers P_Skip zero rule.
    Neighbor zero_nb{};
    zero_nb.motion = {0, 0, 0, mb_skip};
    mvp = predict_mv(&zero_nb, &nb, &nc);
    assert(mvp.x == 4 && mvp.y == 4);
    smv = predict_skip_mv(&zero_nb, &nb, mvp);
    assert(smv.x == 0 && smv.y == 0);

    // Eighth-pel bilinear chroma prediction at odd negative luma MV (-4, -12).
    RefWindow ref{};
    for (unsigned y = 0; y < ref_luma_span; ++y)
        for (unsigned x = 0; x < ref_luma_span; ++x)
            ref.y[y * ref_luma_span + x] =
                uint8_t(220 - 3 * magnitude(int(x) - 29) - 4 * magnitude(int(y) - 21));
    for (unsigned y = 0; y < ref_chroma_span; ++y) {
        for (unsigned x = 0; x < ref_chroma_span; ++x) {
            ref.u[y * ref_chroma_span + x] = uint8_t(4 * x);
            ref.v[y * ref_chroma_span + x] = uint8_t(8 * y);
        }
    }
    uint8_t pred[384]{};
    predict_inter(pred, ref, -4, -12);
    // At mvx=-4 -> ix=-1, fx=4 -> average of x=7 (28) and x=8 (32) = 30.
    // At mvy=-12 -> iy=-2, fy=4 -> average of y=6 (48) and y=7 (56) = 52.
    assert(pred[pixel_offset(1)] == 30);
    assert(pred[pixel_offset(2)] == 52);

    // Motion search and P_L0_16x16 on a translated block with residual.
    predict_inter(work.source, ref, 20, -12);
    for (unsigned y = 0; y < 4; ++y)
        for (unsigned x = 0; x < 4; ++x)
            work.source[16 * y + x] = uint8_t(minimum(255, int(work.source[16 * y + x]) + 24));
    analyze_p(work, ref, record, alt, nullptr, nullptr, nullptr, nullptr, 26, math);
    assert(record.info.motion.kind == mb_inter);
    assert(record.info.motion.mv_x == 20 && record.info.motion.mv_y == -12);
    assert(record.luma_cbp & 1);

    // Identical collocated block selects P_Skip.
    predict_inter(work.source, ref, 0, 0);
    analyze_p(work, ref, record, alt, nullptr, nullptr, nullptr, nullptr, 26, math);
    assert(record.info.motion.kind == mb_skip);
    assert(record.info.motion.mv_x == 0 && record.info.motion.mv_y == 0);
    assert(record.luma_cbp == 0 && record.chroma_cbp == 0);

    // Deblocking modifies a sharp Intra boundary at QP 26 and leaves bS=0 untouched.
    uint8_t pic[384 * 2]{};
    for (unsigned y = 0; y < 16; ++y) {
        for (unsigned x = 0; x < 16; ++x) {
            pic[y * 32 + x] = 100;
            pic[y * 32 + 16 + x] = 104;
        }
    }
    Record mbs[2]{};
    mbs[0].info.motion = {0, 0, -1, mb_intra};
    mbs[1].info.motion = {0, 0, -1, mb_intra};
    Picture dp{32, 16, 30, 1, 26, 32, 1};
    ScalarDeblock deblocker;
    deblock_picture_host(dp, pic, mbs, deblocker);
    assert(pic[15] == 102 && pic[16] == 103);

    // Inter same-MV zero-coeff boundary has bS = 0 and stays unmodified.
    for (unsigned y = 0; y < 16; ++y) {
        for (unsigned x = 0; x < 16; ++x) {
            pic[y * 32 + x] = 100;
            pic[y * 32 + 16 + x] = 104;
        }
    }
    mbs[0].info.motion = {4, 0, 0, mb_skip};
    mbs[1].info.motion = {4, 0, 0, mb_skip};
    deblock_picture_host(dp, pic, mbs, deblocker);
    assert(pic[15] == 100 && pic[16] == 104);
}
