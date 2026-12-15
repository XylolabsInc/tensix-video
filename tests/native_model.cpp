// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "annexb.hpp"
#include "deblock.hpp"
#include "entropy.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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

void gather_ref_window(const Picture &p, const std::vector<uint8_t> &ref_coded,
                       unsigned mb_x, unsigned mb_y, RefWindow &win) {
    const unsigned cols = p.cols(), rows = p.rows();
    const unsigned y_w = 16 * cols, y_h = 16 * rows;
    const unsigned c_w = 8 * cols, c_h = 8 * rows;
    const unsigned y_size = y_w * y_h, c_size = c_w * c_h;
    for (unsigned r = 0; r < ref_luma_span; ++r) {
        const unsigned ry = unsigned(clamp_int(int(16 * mb_y) - search_range + int(r), 0, int(y_h) - 1));
        for (unsigned c = 0; c < ref_luma_span; ++c) {
            const unsigned rx = unsigned(clamp_int(int(16 * mb_x) - search_range + int(c), 0, int(y_w) - 1));
            win.y[r * ref_luma_span + c] = ref_coded[ry * y_w + rx];
        }
    }
    uint8_t *dsts[2]{win.u, win.v};
    const unsigned offsets[2]{y_size, y_size + c_size};
    for (unsigned plane = 0; plane < 2; ++plane) {
        for (unsigned r = 0; r < ref_chroma_span; ++r) {
            const unsigned ry = unsigned(clamp_int(int(8 * mb_y) - 8 + int(r), 0, int(c_h) - 1));
            for (unsigned c = 0; c < ref_chroma_span; ++c) {
                const unsigned rx = unsigned(clamp_int(int(8 * mb_x) - 8 + int(c), 0, int(c_w) - 1));
                dsts[plane][r * ref_chroma_span + c] = ref_coded[offsets[plane] + ry * c_w + rx];
            }
        }
    }
}

void extract_visible(const Picture &p, const std::vector<uint8_t> &coded, std::vector<uint8_t> &visible) {
    const unsigned cols = p.cols(), rows = p.rows();
    const unsigned y_w = 16 * cols, y_h = 16 * rows, c_w = 8 * cols, c_h = 8 * rows;
    const unsigned src_offsets[3]{0, y_w * y_h, y_w * y_h + c_w * c_h};
    const unsigned src_strides[3]{y_w, c_w, c_w};
    unsigned dst_base = 0;
    for (unsigned plane = 0; plane < 3; ++plane) {
        const unsigned w = p.visible_width(plane), h = p.visible_height(plane);
        for (unsigned row = 0; row < h; ++row) {
            for (unsigned col = 0; col < w; ++col)
                visible[dst_base + row * w + col] = coded[src_offsets[plane] + row * src_strides[plane] + col];
        }
        dst_base += w * h;
    }
}

void analyze_picture(const Picture &p, const std::vector<uint8_t> &raw,
                     const std::vector<uint8_t> &ref_coded,
                     std::vector<uint8_t> &recon_coded,
                     std::vector<uint8_t> &recon, std::vector<Record> &records) {
    Pixels pixels;
    RefWindow ref_win;
    Record alt;
    ScalarMath math;
    ScalarDeblock deblocker;
    const bool p_slice = !p.is_idr();
    const unsigned cols = p.cols(), rows = p.rows();
    const unsigned y_w = 16 * cols, y_h = 16 * rows, c_w = 8 * cols, c_h = 8 * rows;
    const unsigned dst_offsets[3]{0, y_w * y_h, y_w * y_h + c_w * c_h};
    const unsigned dst_strides[3]{y_w, c_w, c_w};
    for (unsigned y = 0; y < rows; ++y) {
        for (unsigned x = 0; x < cols; ++x) {
            const unsigned index = y * cols + x;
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
            const Neighbor *above = y ? &records[index - cols].info : nullptr;
            const Neighbor *left = x ? &records[index - 1].info : nullptr;
            const Neighbor *above_right = (y && x + 1 < cols) ? &records[index - cols + 1].info : nullptr;
            const Neighbor *above_left = (y && x) ? &records[index - cols - 1].info : nullptr;
            auto &record = records[index];
            if (p_slice) {
                gather_ref_window(p, ref_coded, x, y, ref_win);
                analyze_p(pixels, ref_win, record, alt, above, left, above_right, above_left, int(p.qp), math);
            } else {
                analyze(pixels, record, above ? &above->edge : nullptr, left ? &left->edge : nullptr, int(p.qp), math);
            }
            for (unsigned plane = 0; plane < 3; ++plane) {
                const unsigned span = p.span(plane), off = pixel_offset(plane);
                const unsigned stride = dst_strides[plane], base = dst_offsets[plane];
                for (unsigned iy = 0; iy < span; ++iy) {
                    for (unsigned ix = 0; ix < span; ++ix) {
                        recon_coded[base + (y * span + iy) * stride + x * span + ix] =
                            record.pixels[off + iy * span + ix];
                    }
                }
            }
        }
    }
    deblock_picture_host(p, recon_coded.data(), records.data(), deblocker);
    extract_visible(p, recon_coded, recon);
}

void write_file(std::ostream &out, const uint8_t *data, unsigned size) {
    if (!out.write(reinterpret_cast<const char *>(data), size))
        throw std::runtime_error("output write failed");
}

void write_records(std::ostream &out, const Picture &p, const std::vector<Record> &records) {
    const unsigned slice_type = p.is_idr() ? 2u : 0u;
    for (unsigned y = 0; y < p.rows(); ++y) {
        for (unsigned x = 0; x < p.cols(); ++x) {
            const auto &m = records[y * p.cols() + x];
            const bool intra = m.info.motion.kind == mb_intra;
            const bool skip = m.info.motion.kind == mb_skip;
            const int luma_mode = intra ? int(m.luma_mode) : -1;
            const int chroma_mode = intra ? int(m.chroma_mode) : -1;
            const unsigned cbp = skip ? 0u : unsigned(m.luma_cbp) + 16u * unsigned(m.chroma_cbp);
            out << "B " << p.tag - 1 << ' ' << y << ' ' << x << ' ' << slice_type << ' '
                << unsigned(m.info.motion.kind) << ' ' << p.qp << ' '
                << luma_mode << ' ' << chroma_mode << ' ' << cbp << '\n';
            for (unsigned cell = 0; cell < 16; ++cell) {
                out << "P " << p.tag - 1 << ' ' << y << ' ' << x << ' ' << cell << ' '
                    << int(m.info.motion.ref) << ' ' << int(m.info.motion.mv_x) << ' '
                    << int(m.info.motion.mv_y) << '\n';
            }
            if (skip)
                continue;
            for (unsigned plane = 0; plane < 3; ++plane) {
                const unsigned span = plane ? 2 : 4;
                auto coefficient = [&](unsigned bx, unsigned by, unsigned kind, unsigned i, int level) {
                    if (level)
                        out << "C " << p.tag - 1 << ' ' << y << ' ' << x << ' ' << plane << ' '
                            << 4 * by << ' ' << 4 * bx << ' ' << kind << ' ' << i << ' ' << level << '\n';
                };
                if (intra || plane) {
                    for (unsigned i = 0; i < span * span; ++i)
                        coefficient(0, 0, 0, i, m.dc[plane][i]);
                }
                const unsigned first = (!intra && !plane) ? 0u : 1u;
                for (unsigned by = 0; by < span; ++by)
                    for (unsigned bx = 0; bx < span; ++bx)
                        for (unsigned i = first; i < 16; ++i)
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
        unsigned gop = 32;
        std::vector<std::string_view> pos;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--gop") {
                if (++i >= argc)
                    throw std::runtime_error("expected GOP length after --gop");
                gop = number(argv[i]);
            } else {
                pos.push_back(arg);
            }
        }
        if (pos.size() != 9 && pos.size() != 10)
            throw std::runtime_error("usage: model [--gop GOP] WIDTH HEIGHT FPS_NUM FPS_DEN QP FRAMES RAW STREAM RECON [RECORDS]");
        Picture p{number(pos[0]), number(pos[1]), number(pos[2]), number(pos[3]), number(pos[4]), gop, 1};
        const unsigned frames = number(pos[5]);
        if (!p.valid() || !frames || frames == 0xffffffffu)
            throw std::runtime_error("unsupported picture parameters");
        std::ifstream source(std::string(pos[6]), std::ios::binary);
        std::ofstream output(std::string(pos[7]), std::ios::binary);
        std::ofstream decoded(std::string(pos[8]), std::ios::binary);
        std::ofstream syntax;
        if (pos.size() == 10) syntax.open(std::string(pos[9]));
        if (!source || !output || !decoded || (pos.size() == 10 && !syntax))
            throw std::runtime_error("could not open a file");
        const unsigned picture_bytes = 3 * p.width * p.height / 2;
        const unsigned coded_bytes = 384 * p.cols() * p.rows();
        std::vector<uint8_t> raw(picture_bytes), recon(picture_bytes);
        std::vector<uint8_t> recon_coded(coded_bytes), ref_coded(coded_bytes);
        std::vector<Record> records(p.cols() * p.rows());
        std::vector<uint8_t> coded(slot_size * records.size() + page_size);
        Raster raster{records};
        for (; p.tag <= frames; ++p.tag) {
            if (!source.read(reinterpret_cast<char *>(raw.data()), raw.size()))
                throw std::runtime_error("truncated raw input");
            analyze_picture(p, raw, ref_coded, recon_coded, recon, records);
            Buffer bytes{coded.data(), unsigned(coded.size())};
            write_access_unit(bytes, raster, p, placeholder_level);
            const unsigned level = select_level(p, bytes.bytes);
            if (!level || bytes.bytes > bytes.capacity)
                throw std::runtime_error("picture exceeds the supported Baseline levels or output capacity");
            if (p.is_idr())
                coded[sps_level_offset] = uint8_t(level);
            write_file(output, coded.data(), bytes.bytes);
            write_file(decoded, recon.data(), recon.size());
            if (pos.size() == 10) write_records(syntax, p, records);
            recon_coded.swap(ref_coded);
            std::cout << "picture " << p.tag - 1 << (p.is_idr() ? "  IDR" : "  P  ")
                      << "  QP " << p.qp << "  level_idc " << level
                      << "  bytes " << bytes.bytes << '\n';
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
