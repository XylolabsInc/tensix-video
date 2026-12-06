// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs

#include "annexb.hpp"
#include "entropy.hpp"
#include "pixels.hpp"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace h264enc;

struct Raster {
    const std::vector<Record> &records;
    unsigned index = 0;
    void begin() { index = 0; }
    const Record &next() { return records[index]; }
    void release() { ++index; }
};

unsigned number(std::string_view s) {
    unsigned value;
    const auto result = std::from_chars(s.begin(), s.end(), value);
    if (result.ec != std::errc{} || result.ptr != s.end())
        throw std::runtime_error("expected unsigned decimal argument");
    return value;
}

void analyze_picture(const Picture &p, const std::vector<uint8_t> &raw,
                     std::vector<uint8_t> &recon, std::vector<Record> &records) {
    Pixels pixels;
    ScalarMath math;
    for (unsigned y = 0; y < p.rows(); ++y) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            const unsigned index = y * p.cols() + x;
            for (unsigned plane = 0, base = 0; plane < 3; ++plane) {
                const unsigned span = p.span(plane), width = p.visible_width(plane);
                const unsigned height = p.visible_height(plane), off = pixel_offset(plane);
                for (unsigned iy = 0; iy < span; ++iy) {
                    for (unsigned ix = 0; ix < span; ++ix) {
                        const unsigned row = std::min(y * span + iy, height - 1);
                        const unsigned col = std::min(x * span + ix, width - 1);
                        pixels.source[off + iy * span + ix] = raw[base + row * width + col];
                    }
                }
                base += width * height;
            }
            const Edges *above = y ? &records[index - p.cols()].edge : nullptr;
            const Edges *left = x ? &records[index - 1].edge : nullptr;
            auto &record = records[index];
            analyze(pixels, record, above, left, int(p.qp), math);
            for (unsigned plane = 0, base = 0; plane < 3; ++plane) {
                const unsigned span = p.span(plane), width = p.visible_width(plane);
                const unsigned height = p.visible_height(plane), off = pixel_offset(plane);
                for (unsigned iy = 0; iy < span && y * span + iy < height; ++iy) {
                    for (unsigned ix = 0; ix < span && x * span + ix < width; ++ix) {
                        recon[base + (y * span + iy) * width + x * span + ix] =
                            record.pixels[off + iy * span + ix];
                    }
                }
                base += width * height;
            }
        }
    }
}

void write_file(std::ostream &out, const uint8_t *data, unsigned size) {
    if (!out.write(reinterpret_cast<const char *>(data), size))
        throw std::runtime_error("output write failed");
}

void write_records(std::ostream &out, const Picture &p, const std::vector<Record> &records) {
    for (unsigned y = 0; y < p.rows(); ++y) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            const auto &m = records[y * p.cols() + x];
            out << "B " << p.tag - 1 << ' ' << y << ' ' << x << ' ' << p.qp << ' '
                << unsigned(m.luma_mode) << ' ' << unsigned(m.chroma_mode) << ' '
                << 15 * m.luma_ac + 16 * m.chroma_cbp << '\n';
            for (unsigned plane = 0; plane < 3; ++plane) {
                const unsigned span = plane ? 2 : 4;
                auto coefficient = [&](unsigned bx, unsigned by, unsigned kind, unsigned i, int level) {
                    if (level)
                        out << "C " << p.tag - 1 << ' ' << y << ' ' << x << ' ' << plane << ' '
                            << 4 * by << ' ' << 4 * bx << ' ' << kind << ' ' << i << ' ' << level << '\n';
                };
                for (unsigned i = 0; i < span * span; ++i)
                    coefficient(0, 0, 0, i, m.dc[plane][i]);
                for (unsigned by = 0; by < span; ++by)
                    for (unsigned bx = 0; bx < span; ++bx)
                        for (unsigned i = 1; i < 16; ++i)
                            coefficient(bx, by, 2, i, m.ac[block_offset(plane) + by * span + bx][i]);
            }
        }
    }
    if (!out)
        throw std::runtime_error("record write failed");
}
}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 10 && argc != 11)
            throw std::runtime_error("usage: model WIDTH HEIGHT FPS_NUM FPS_DEN QP FRAMES RAW STREAM RECON [RECORDS]");
        Picture p{number(argv[1]), number(argv[2]), number(argv[3]), number(argv[4]), number(argv[5]), 1};
        const unsigned frames = number(argv[6]);
        if (!p.valid() || !frames || frames == 0xffffffffu)
            throw std::runtime_error("unsupported picture parameters");
        std::ifstream source(argv[7], std::ios::binary);
        std::ofstream output(argv[8], std::ios::binary), decoded(argv[9], std::ios::binary), syntax;
        if (argc == 11) syntax.open(argv[10]);
        if (!source || !output || !decoded || !syntax)
            throw std::runtime_error("could not open a file");
        const unsigned picture_bytes = 3 * p.width * p.height / 2;
        std::vector<uint8_t> raw(picture_bytes), recon(picture_bytes);
        std::vector<Record> records(p.cols() * p.rows());
        std::vector<uint8_t> coded(slot_size * records.size() + page_size);
        Raster raster{records};
        for (; p.tag <= frames; ++p.tag) {
            if (!source.read(reinterpret_cast<char *>(raw.data()), raw.size()))
                throw std::runtime_error("truncated raw input");
            analyze_picture(p, raw, recon, records);
            Buffer bytes{coded.data(), unsigned(coded.size())};
            write_access_unit(bytes, raster, p, placeholder_level);
            const unsigned level = select_level(p, bytes.bytes);
            if (!level || bytes.bytes > bytes.capacity)
                throw std::runtime_error("picture exceeds the supported Baseline levels or output capacity");
            coded[sps_level_offset] = uint8_t(level);
            write_file(output, coded.data(), bytes.bytes);
            write_file(decoded, recon.data(), recon.size());
            if (argc == 11) write_records(syntax, p, records);
            std::cout << "picture " << p.tag - 1 << "  QP " << p.qp
                      << "  level_idc " << level << "  bytes " << bytes.bytes << '\n';
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
