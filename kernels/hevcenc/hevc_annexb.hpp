// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "hevc_encoder.hpp"

namespace hevcenc {

template<class Sink>
struct NalWriter {
    Sink &sink;
    unsigned zeros = 0;
    uint32_t acc = 0;
    unsigned bits = 0;

    __attribute__((noinline)) void start_nal(uint8_t nal_unit_type) {
        zeros = 0;
        acc = 0;
        bits = 0;
        sink.put(0);
        sink.put(0);
        sink.put(0);
        sink.put(1);
        put_rbsp_byte(uint8_t((nal_unit_type & 0x3fu) << 1));
        put_rbsp_byte(0x01u);
    }

    __attribute__((noinline)) void put_rbsp_byte(uint8_t b) {
        if (zeros == 2 && b <= 3) {
            sink.put(3);
            zeros = 0;
        }
        sink.put(b);
        zeros = (b == 0) ? (zeros + 1) : 0;
    }

    __attribute__((noinline)) void put_bits(uint32_t v, unsigned n) {
        for (int i = int(n) - 1; i >= 0; --i) {
            acc = (acc << 1) | ((v >> i) & 1u);
            if (++bits == 8) {
                put_rbsp_byte(uint8_t(acc));
                acc = 0;
                bits = 0;
            }
        }
    }

    __attribute__((noinline)) void put_bit(unsigned b) { put_bits(b & 1u, 1); }

    __attribute__((noinline)) void put_ue(uint32_t v) {
        const uint32_t code = v + 1;
        unsigned len = 0;
        for (uint32_t t = code; t > 1; t >>= 1) ++len;
        put_bits(0, len);
        put_bits(code, len + 1);
    }

    __attribute__((noinline)) void put_se(int v) {
        put_ue(v > 0 ? uint32_t(2 * v - 1) : uint32_t(-2 * v));
    }

    void rbsp_trailing_bits() {
        put_bit(1);
        if (bits) put_bits(0, 8 - bits);
    }

    void byte_alignment() {
        put_bit(1);
        if (bits) put_bits(0, 8 - bits);
    }
};

template<class Sink>
void write_profile_tier_level(NalWriter<Sink> &w, unsigned level_idc) {
    w.put_bits(0, 2);
    w.put_bit(0);
    w.put_bits(1, 5);
    w.put_bits(0x40000000u, 32);
    w.put_bit(1);
    w.put_bit(0);
    w.put_bit(1);
    w.put_bit(1);
    w.put_bits(0, 22);
    w.put_bits(0, 22);
    w.put_bits(level_idc & 0xffu, 8);
}

// ITU-T H.265 7.3.2.1 VPS (nal_unit_type = 32), DPB >= 2 for P-slices.
template<class Sink>
void write_vps(Sink &sink, unsigned level_idc) {
    NalWriter<Sink> w{sink};
    w.start_nal(32);
    w.put_bits(0, 4);
    w.put_bit(1);
    w.put_bit(1);
    w.put_bits(0, 6);
    w.put_bits(0, 3);
    w.put_bit(1);
    w.put_bits(0xffffu, 16);
    write_profile_tier_level(w, level_idc);
    w.put_bit(0);
    w.put_ue(1);   // vps_max_dec_pic_buffering_minus1[0] = 1 (2 frames in DPB)
    w.put_ue(0);   // vps_max_num_reorder_pics[0] = 0
    w.put_ue(0);   // vps_max_latency_increase_plus1[0] = 0
    w.put_bits(0, 6);
    w.put_ue(0);
    w.put_bit(0);
    w.put_bit(0);
    w.rbsp_trailing_bits();
}

// ITU-T H.265 7.3.2.2.1 SPS (nal_unit_type = 33) with 1 short-term RPS (delta_poc_s0 = -1).
template<class Sink>
void write_sps(Sink &sink, const Picture &p, unsigned level_idc) {
    NalWriter<Sink> w{sink};
    w.start_nal(33);
    w.put_bits(0, 4);
    w.put_bits(0, 3);
    w.put_bit(1);
    write_profile_tier_level(w, level_idc);
    w.put_ue(0);
    w.put_ue(1);   // chroma_format_idc = 1 (4:2:0)
    w.put_ue(p.pic_width());
    w.put_ue(p.pic_height());
    const bool crop = (p.width != p.pic_width() || p.height != p.pic_height());
    w.put_bit(crop ? 1u : 0u);
    if (crop) {
        w.put_ue(0);
        w.put_ue((p.pic_width() - p.width) / 2);
        w.put_ue(0);
        w.put_ue((p.pic_height() - p.height) / 2);
    }
    w.put_ue(0);   // bit_depth_luma_minus8
    w.put_ue(0);   // bit_depth_chroma_minus8
    w.put_ue(4);   // log2_max_pic_order_cnt_lsb_minus4 = 4 (MaxPicOrderCntLsb = 256)
    w.put_bit(0);  // sps_sub_layer_ordering_info_present_flag
    w.put_ue(1);   // sps_max_dec_pic_buffering_minus1[0] = 1
    w.put_ue(0);   // sps_max_num_reorder_pics[0] = 0
    w.put_ue(0);   // sps_max_latency_increase_plus1[0] = 0
    w.put_ue(0);   // log2_min_luma_coding_block_size_minus3 (MinCbSizeY = 8)
    w.put_ue(1);   // log2_diff_max_min_luma_coding_block_size (CtbSizeY = 16)
    w.put_ue(0);   // log2_min_luma_transform_block_size_minus2 (MinTbSizeY = 4)
    w.put_ue(1);   // log2_diff_max_min_luma_transform_block_size (MaxTbSizeY = 8)
    w.put_ue(1);   // max_transform_hierarchy_depth_inter = 1
    w.put_ue(1);   // max_transform_hierarchy_depth_intra = 1
    w.put_bit(0);  // scaling_list_enabled_flag
    w.put_bit(0);  // amp_enabled_flag
    w.put_bit(0);  // sample_adaptive_offset_enabled_flag (off)
    w.put_bit(0);  // pcm_enabled_flag
    // num_short_term_ref_pic_sets = 1: st_ref_pic_set(0) -> 1 negative ref at delta_poc = -1
    w.put_ue(1);   // num_short_term_ref_pic_sets
    w.put_ue(1);   // num_negative_pics
    w.put_ue(0);   // num_positive_pics
    w.put_ue(0);   // delta_poc_s0_minus1[0] = 0 -> delta_poc = -1
    w.put_bit(1);  // used_by_curr_pic_s0_flag[0] = 1
    w.put_bit(0);  // long_term_ref_pics_present_flag
    w.put_bit(0);  // sps_temporal_mvp_enabled_flag
    w.put_bit(0);  // strong_intra_smoothing_enabled_flag
    w.put_bit(0);  // vui_parameters_present_flag
    w.put_bit(0);  // sps_extension_present_flag
    w.rbsp_trailing_bits();
}

// ITU-T H.265 7.3.2.3.1 PPS (nal_unit_type = 34) with in-loop deblocking ENABLED.
template<class Sink>
void write_pps(Sink &sink, const Picture &p) {
    NalWriter<Sink> w{sink};
    w.start_nal(34);
    w.put_ue(0);
    w.put_ue(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_bits(0, 3);
    w.put_bit(0);                    // sign_data_hiding_enabled_flag
    w.put_bit(0);                    // cabac_init_present_flag
    w.put_ue(0);                     // num_ref_idx_l0_default_active_minus1 (1 ref)
    w.put_ue(0);                     // num_ref_idx_l1_default_active_minus1
    w.put_se(int(p.init_qp) - 26);   // init_qp_minus26 (fixed per sequence; per-frame delta in slice header)
    w.put_bit(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_se(0);
    w.put_se(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_bit(0);
    w.put_bit(1);                    // pps_loop_filter_across_slices_enabled_flag = 1
    w.put_bit(1);                    // deblocking_filter_control_present_flag
    w.put_bit(0);                    // deblocking_filter_override_enabled_flag
    w.put_bit(0);                    // pps_deblocking_filter_disabled_flag = 0 (ENABLED)
    w.put_se(0);                     // pps_beta_offset_div2 = 0
    w.put_se(0);                     // pps_tc_offset_div2 = 0
    w.put_bit(0);
    w.put_bit(0);
    w.put_ue(0);
    w.put_bit(0);
    w.put_bit(0);
    w.rbsp_trailing_bits();
}

inline unsigned ctu_addr_bits(unsigned total_ctus) {
    unsigned bits = 0;
    while ((1u << bits) < total_ctus) ++bits;
    return bits;
}

// ITU-T H.265 7.3.6.1 Slice segment header for IDR_W_RADL (19) or TRAIL_R P-slice (1).
template<class Sink>
void write_slice_header(NalWriter<Sink> &w, const Picture &p,
                        unsigned first_ctu = 0, bool is_first_slice = true) {
    if (!p.is_p) {
        w.start_nal(19);  // IDR_W_RADL
        w.put_bit(is_first_slice ? 1u : 0u);  // first_slice_segment_in_pic_flag
        w.put_bit(0);     // no_output_of_prior_pics_flag
        w.put_ue(0);      // slice_pic_parameter_set_id
        if (!is_first_slice) {
            const unsigned ab = ctu_addr_bits(p.cols() * p.rows());
            if (ab) w.put_bits(first_ctu, ab);
        }
        w.put_ue(2);      // slice_type = 2 (I)
        w.put_se(int(p.qp) - int(p.init_qp));  // slice_qp_delta
        w.put_bit(1);     // slice_loop_filter_across_slices_enabled_flag
        w.byte_alignment();
    } else {
        w.start_nal(1);              // TRAIL_R
        w.put_bit(is_first_slice ? 1u : 0u);  // first_slice_segment_in_pic_flag
        w.put_ue(0);                 // slice_pic_parameter_set_id
        if (!is_first_slice) {
            const unsigned ab = ctu_addr_bits(p.cols() * p.rows());
            if (ab) w.put_bits(first_ctu, ab);
        }
        w.put_ue(1);                 // slice_type = 1 (P)
        w.put_bits(p.poc & 0xffu, 8);// slice_pic_order_cnt_lsb (8 bits)
        w.put_bit(1);                // short_term_ref_pic_set_sps_flag = 1 (SPS RPS #0)
        w.put_bit(0);                // num_ref_idx_active_override_flag = 0 (1 L0 ref)
        w.put_ue(0);                 // five_minus_max_num_merge_cand = 0 -> max_num_merge_cand = 5
        w.put_se(int(p.qp) - int(p.init_qp));  // slice_qp_delta
        w.put_bit(1);                // slice_loop_filter_across_slices_enabled_flag
        w.byte_alignment();
    }
}

inline unsigned select_hevc_level(const Picture &p) {
    const unsigned samples = p.pic_width() * p.pic_height();
    if (samples <= 36864) return 30;
    if (samples <= 122880) return 60;
    if (samples <= 245760) return 63;
    if (samples <= 552960) return 90;
    if (samples <= 983040) return 93;
    if (samples <= 2228224) return 120;
    return 0;
}

}  // namespace hevcenc
