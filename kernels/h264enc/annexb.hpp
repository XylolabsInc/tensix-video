// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "encoder.hpp"

namespace h264enc {

// Start code, NAL header, profile_idc and constraint flags precede level_idc.
// Each legal level is above the emulation-prevention range.
inline constexpr unsigned sps_level_offset = 7;
inline constexpr unsigned placeholder_level = 10;

struct Buffer {
    uint8_t *data;
    uint32_t capacity, bytes = 0;

    void put(uint8_t byte) {
        if (bytes < capacity)
            data[bytes] = byte;
        ++bytes;
    }
};

template<class Sink>
class AnnexB {
    Sink &sink;
    unsigned consecutive_zeros = 0, filled = 0;
    uint8_t pending = 0;

public:
    explicit AnnexB(Sink &output) : sink(output) {}

    void nal(uint8_t header) {
        sink.put(0);
        sink.put(0);
        sink.put(0);
        sink.put(1);
        sink.put(header);
        consecutive_zeros = 0;
    }

    void rbsp_byte(uint8_t byte) {
        if (consecutive_zeros == 2 && byte <= 3) {
            sink.put(3);
            consecutive_zeros = 0;
        }
        sink.put(byte);
        consecutive_zeros = byte ? 0 : consecutive_zeros + 1;
    }

    void bits(uint32_t value, unsigned count) {
        while (count) {
            const unsigned space = 8 - filled;
            const unsigned take = count < space ? count : space;
            count -= take;
            pending = uint8_t((unsigned(pending) << take) | ((value >> count) & ((1u << take) - 1)));
            filled += take;
            if (filled == 8) {
                rbsp_byte(pending);
                filled = pending = 0;
            }
        }
    }

    void ue(unsigned value) {
        const unsigned code = value + 1;
        const unsigned width = 32 - unsigned(__builtin_clz(code));
        bits(0, width - 1);
        bits(code, width);
    }

    void se(int value) {
        ue(value > 0 ? unsigned(2 * value - 1) : unsigned(-2 * value));
    }

    void vlc(unsigned code) {
        // ITU-T tables in parsers/h264/cavlc_tables.inc use a one-bit length marker.
        bits(code, 31 - unsigned(__builtin_clz(code)));
    }

    void finish() {
        bits(1, 1);
        if (filled)
            bits(0, 8 - filled);
    }
};

template<class Sink>
inline void parameter_sets(AnnexB<Sink> &b, const Picture &p, unsigned level) {
    b.nal(0x67);
    b.bits(66, 8);                  // Baseline
    b.bits(0xc0, 8);                // Constrained Baseline
    b.bits(level, 8);
    b.ue(0);                       // seq_parameter_set_id
    b.ue(0);                       // log2_max_frame_num_minus4
    b.ue(2);                       // pic_order_cnt_type
    b.ue(1);                       // max_num_ref_frames
    b.bits(0, 1);                  // gaps_in_frame_num_value_allowed_flag
    b.ue(p.cols() - 1);
    b.ue(p.rows() - 1);
    b.bits(3, 2);                  // frame_mbs_only_flag, direct_8x8_inference_flag
    const unsigned crop_right = (16 * p.cols() - p.width) / 2;
    const unsigned crop_bottom = (16 * p.rows() - p.height) / 2;
    b.bits(crop_right || crop_bottom, 1);
    if (crop_right || crop_bottom) {
        b.ue(0);
        b.ue(crop_right);
        b.ue(0);
        b.ue(crop_bottom);
    }
    b.bits(1, 1);                  // vui_parameters_present_flag
    b.bits(1, 5);                  // Cadence present
    b.bits(p.fps_den, 32);
    b.bits(2 * p.fps_num, 32);
    b.bits(1, 1);                  // fixed_frame_rate_flag
    b.bits(0, 4);                  // No HRD, pic_struct or bitstream restriction
    b.finish();

    b.nal(0x68);
    b.ue(0);                       // pic_parameter_set_id
    b.ue(0);                       // seq_parameter_set_id
    b.bits(0, 2);                  // CAVLC, bottom_field_pic_order_in_frame_present_flag
    b.ue(0);                       // num_slice_groups_minus1
    b.ue(0);                       // num_ref_idx_l0_default_active_minus1
    b.ue(0);                       // num_ref_idx_l1_default_active_minus1
    b.bits(0, 3);                  // No weighted prediction
    b.se(int(p.qp) - 26);
    b.se(0);                       // pic_init_qs_minus26
    b.se(0);                       // chroma_qp_index_offset
    b.bits(4, 3);                  // Deblocking controls present
    b.finish();
}

template<class Sink>
inline void start_slice(AnnexB<Sink> &b, const Picture &p) {
    if (p.is_idr()) {
        b.nal(0x65);
        b.ue(0);                   // first_mb_in_slice
        b.ue(7);                   // I slice, same type for entire picture
        b.ue(0);                   // pic_parameter_set_id
        b.bits(0, 4);              // frame_num
        b.ue(p.idr_id());          // idr_pic_id
        b.bits(0, 2);              // IDR reference marking
    } else {
        b.nal(0x41);               // Coded slice of a non-IDR reference picture
        b.ue(0);                   // first_mb_in_slice
        b.ue(5);                   // P slice, same type for entire picture
        b.ue(0);                   // pic_parameter_set_id
        b.bits(p.frame_num(), 4);  // frame_num
        b.bits(0, 1);              // num_ref_idx_active_override_flag
        b.bits(0, 1);              // ref_pic_list_modification_flag_l0
        b.bits(0, 1);              // adaptive_ref_pic_marking_mode_flag
    }
    b.se(0);                       // slice_qp_delta
    b.ue(0);                       // disable_deblocking_filter_idc
    b.se(0);                       // slice_alpha_c0_offset_div2
    b.se(0);                       // slice_beta_offset_div2
}

inline unsigned select_level(const Picture &p, unsigned bytes) {
    // ITU-T H.264, Annex A, Baseline frame size, processing rate and MaxBR.
    struct Limit { unsigned level, fs, mbps, kilobits; };
    constexpr Limit limits[]{
        {10,99,1485,64}, {11,396,3000,192}, {12,396,6000,384}, {13,396,11880,768},
        {20,396,11880,2000}, {21,792,19800,4000}, {22,1620,20250,4000},
        {30,1620,40500,10000}, {31,3600,108000,14000}, {32,5120,216000,20000},
        {40,8192,245760,20000}, {41,8192,245760,50000}, {42,8704,522240,50000},
        {50,22080,589824,135000}, {51,36864,983040,240000}, {52,36864,2073600,240000},
        {60,139264,4177920,240000}, {61,139264,8355840,480000}, {62,139264,16711680,800000},
    };
    const unsigned cols = p.cols(), rows = p.rows(), mbs = cols * rows;
    for (const auto &lim : limits) {
        if (mbs <= lim.fs && cols * cols <= 8 * lim.fs && rows * rows <= 8 * lim.fs &&
            uint64_t(mbs) * p.fps_num <= uint64_t(lim.mbps) * p.fps_den &&
            uint64_t(bytes) * 8 * p.fps_num <= uint64_t(lim.kilobits) * 1000 * p.fps_den)
            return lim.level;
    }
    return 0;
}

}  // namespace h264enc
