// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

extern "C" {
#include "h264.h"
}

#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

namespace {
H264State state;

struct Inspection {
    std::ostream &records;
    int qp;
    unsigned pictures = 0, plane_modes = 0, intra16 = 0;
};

int record(void *opaque, char type, const int32_t *fields, uint32_t count) {
    auto &s = *static_cast<Inspection *>(opaque);
    if (type == 'F') {
        const auto &pps = state.pps[state.pic.pps];
        const auto &sps = state.sps[pps.sps];
        if (sps.profile != 66 || pps.cabac || !state.pic.idr || state.pic.number)
            return 1;
        ++s.pictures;
        std::cout << "IDR " << fields[0] << "  profile " << unsigned(sps.profile)
                  << "  level_idc " << unsigned(sps.level) << "  CAVLC"
                  << "  idr_pic_id " << state.pic.idr_id << '\n';
    } else if (type == 'B') {
        if (fields[3] != 2 || fields[5] || (fields[4] != 25 && fields[7] != s.qp))
            return 1;
        int mode = -1;
        if (fields[4] > 0 && fields[4] < 25) {
            ++s.intra16;
            mode = (fields[4] - 1) & 3;
            s.plane_modes += mode == 3;
        }
        s.records << "B " << fields[0] << ' ' << fields[1] << ' ' << fields[2] << ' '
                  << fields[7] << ' ' << mode << ' ' << fields[9] << ' ' << fields[8] << '\n';
    } else if (type == 'P') {
        if (fields[5] != -1 || fields[8] != -1 || fields[6] || fields[7] || fields[9] || fields[10])
            return 1;
    } else if (type == 'C') {
        s.records << 'C';
        for (unsigned i = 0; i < count; ++i)
            s.records << ' ' << fields[i];
        s.records << '\n';
    }
    return s.records ? 0 : 1;
}

size_t next_nal(const std::vector<uint8_t> &data, size_t i) {
    for (; i + 2 < data.size(); ++i) {
        if (data[i] == 0 && data[i + 1] == 0 &&
            (data[i + 2] == 1 || (i + 3 < data.size() && data[i + 2] == 0 && data[i + 3] == 1)))
            return i;
    }
    return data.size();
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: inspect STREAM RECORDS QP\n";
        return 1;
    }
    std::ifstream stream(argv[1], std::ios::binary);
    std::ofstream records(argv[2]);
    if (!stream || !records)
        return 1;
    const std::vector<uint8_t> data{std::istreambuf_iterator<char>{stream}, {}};
    Inspection inspection{records, std::stoi(argv[3])};
    h264_init(&state);
    for (size_t offset = next_nal(data, 0); offset < data.size();) {
        const auto end = next_nal(data, offset + 3 + (data[offset + 2] == 0));
        const int status = h264_parse(&state, data.data() + offset, end - offset, record, &inspection);
        if (status != H264_OK) {
            std::cerr << "h264_parse status " << status << " at byte " << offset << '\n';
            return 1;
        }
        offset = end;
    }
    const int status = h264_finish(&state);
    std::cout << "h264_finish " << status << "  pictures " << inspection.pictures
              << "  Intra16 macroblocks " << inspection.intra16
              << "  luma plane mode " << inspection.plane_modes << '\n';
    return status != H264_OK || !inspection.pictures;
}
