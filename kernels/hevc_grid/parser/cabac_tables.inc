// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* initValue of ITU-T H.265, Tables 9-5 through 9-31, and rangeTabLps, Table 9-40, taken from the text
 * of JCTVC-L1003 v34 (draft of version 1). The fifth cbf_cb and cbf_cr context, for trafoDepth 4,
 * which only 4:4:4 video reaches, is from JCTVC-R1013 v6 (draft of version 2).
 * First index: initType. Entries marked unused have no value in the standard, because no bin of an
 * I slice (initType 0) is decoded with these contexts. They hold 154, the initValue
 * of the state with equal probabilities (pStateIdx 0). */
static const uint8_t init_value[3][HEVC_CONTEXTS] = {
    {
        /* sao_merge_left_flag and sao_merge_up_flag */
        153,
        /* sao_type_idx_luma and sao_type_idx_chroma */
        200,
        /* split_cu_flag */
        139, 141, 157,
        /* cu_transquant_bypass_flag */
        154,
        /* cu_skip_flag, unused */
        154, 154, 154,
        /* pred_mode_flag, unused */
        154,
        /* part_mode, last three unused */
        184, 154, 154, 154,
        /* prev_intra_luma_pred_flag */
        184,
        /* intra_chroma_pred_mode */
        63,
        /* rqt_root_cbf, unused */
        154,
        /* merge_flag, unused */
        154,
        /* merge_idx, unused */
        154,
        /* inter_pred_idc, unused */
        154, 154, 154, 154, 154,
        /* ref_idx_l0 and ref_idx_l1, unused */
        154, 154,
        /* mvp_l0_flag and mvp_l1_flag, unused */
        154,
        /* split_transform_flag */
        153, 138, 138,
        /* cbf_luma */
        111, 141,
        /* cbf_cb and cbf_cr */
        94, 138, 182, 154, 154,
        /* abs_mvd_greater0_flag and abs_mvd_greater1_flag, unused */
        154, 154,
        /* cu_qp_delta_abs */
        154, 154,
        /* transform_skip_flag */
        139, 139,
        /* last_sig_coeff_x_prefix */
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        /* last_sig_coeff_y_prefix */
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        /* coded_sub_block_flag */
        91, 171, 134, 141,
        /* sig_coeff_flag */
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141,
        179, 153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153,
        136, 139, 111, 136, 139, 111,
        /* coeff_abs_level_greater1_flag */
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166,
        182, 140, 227, 122, 197,
        /* coeff_abs_level_greater2_flag */
        138, 153, 136, 167, 152, 152,
    },
    {
        /* sao_merge_left_flag and sao_merge_up_flag */
        153,
        /* sao_type_idx_luma and sao_type_idx_chroma */
        185,
        /* split_cu_flag */
        107, 139, 126,
        /* cu_transquant_bypass_flag */
        154,
        /* cu_skip_flag */
        197, 185, 201,
        /* pred_mode_flag */
        149,
        /* part_mode */
        154, 139, 154, 154,
        /* prev_intra_luma_pred_flag */
        154,
        /* intra_chroma_pred_mode */
        152,
        /* rqt_root_cbf */
        79,
        /* merge_flag */
        110,
        /* merge_idx */
        122,
        /* inter_pred_idc */
        95, 79, 63, 31, 31,
        /* ref_idx_l0 and ref_idx_l1 */
        153, 153,
        /* mvp_l0_flag and mvp_l1_flag */
        168,
        /* split_transform_flag */
        124, 138, 94,
        /* cbf_luma */
        153, 111,
        /* cbf_cb and cbf_cr */
        149, 107, 167, 154, 154,
        /* abs_mvd_greater0_flag and abs_mvd_greater1_flag */
        140, 198,
        /* cu_qp_delta_abs */
        154, 154,
        /* transform_skip_flag */
        139, 139,
        /* last_sig_coeff_x_prefix */
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        /* last_sig_coeff_y_prefix */
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        /* coded_sub_block_flag */
        121, 140, 61, 154,
        /* sig_coeff_flag */
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167,
        151, 183, 140, 151, 183, 140,
        /* coeff_abs_level_greater1_flag */
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194,
        166, 167, 154, 167, 137, 182,
        /* coeff_abs_level_greater2_flag */
        107, 167, 91, 122, 107, 167,
    },
    {
        /* sao_merge_left_flag and sao_merge_up_flag */
        153,
        /* sao_type_idx_luma and sao_type_idx_chroma */
        160,
        /* split_cu_flag */
        107, 139, 126,
        /* cu_transquant_bypass_flag */
        154,
        /* cu_skip_flag */
        197, 185, 201,
        /* pred_mode_flag */
        134,
        /* part_mode */
        154, 139, 154, 154,
        /* prev_intra_luma_pred_flag */
        183,
        /* intra_chroma_pred_mode */
        152,
        /* rqt_root_cbf */
        79,
        /* merge_flag */
        154,
        /* merge_idx */
        137,
        /* inter_pred_idc */
        95, 79, 63, 31, 31,
        /* ref_idx_l0 and ref_idx_l1 */
        153, 153,
        /* mvp_l0_flag and mvp_l1_flag */
        168,
        /* split_transform_flag */
        224, 167, 122,
        /* cbf_luma */
        153, 111,
        /* cbf_cb and cbf_cr */
        149, 92, 167, 154, 154,
        /* abs_mvd_greater0_flag and abs_mvd_greater1_flag */
        169, 198,
        /* cu_qp_delta_abs */
        154, 154,
        /* transform_skip_flag */
        139, 139,
        /* last_sig_coeff_x_prefix */
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        /* last_sig_coeff_y_prefix */
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        /* coded_sub_block_flag */
        121, 140, 61, 154,
        /* sig_coeff_flag */
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167,
        151, 183, 140, 151, 183, 140,
        /* coeff_abs_level_greater1_flag */
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208,
        166, 167, 154, 152, 167, 182,
        /* coeff_abs_level_greater2_flag */
        107, 167, 91, 107, 107, 167,
    },
};

static const uint8_t range_lps[64][4] = {
    { 128, 176, 208, 240 },
    { 128, 167, 197, 227 },
    { 128, 158, 187, 216 },
    { 123, 150, 178, 205 },
    { 116, 142, 169, 195 },
    { 111, 135, 160, 185 },
    { 105, 128, 152, 175 },
    { 100, 122, 144, 166 },
    { 95, 116, 137, 158 },
    { 90, 110, 130, 150 },
    { 85, 104, 123, 142 },
    { 81, 99, 117, 135 },
    { 77, 94, 111, 128 },
    { 73, 89, 105, 122 },
    { 69, 85, 100, 116 },
    { 66, 80, 95, 110 },
    { 62, 76, 90, 104 },
    { 59, 72, 86, 99 },
    { 56, 69, 81, 94 },
    { 53, 65, 77, 89 },
    { 51, 62, 73, 85 },
    { 48, 59, 69, 80 },
    { 46, 56, 66, 76 },
    { 43, 53, 63, 72 },
    { 41, 50, 59, 69 },
    { 39, 48, 56, 65 },
    { 37, 45, 54, 62 },
    { 35, 43, 51, 59 },
    { 33, 41, 48, 56 },
    { 32, 39, 46, 53 },
    { 30, 37, 43, 50 },
    { 29, 35, 41, 48 },
    { 27, 33, 39, 45 },
    { 26, 31, 37, 43 },
    { 24, 30, 35, 41 },
    { 23, 28, 33, 39 },
    { 22, 27, 32, 37 },
    { 21, 26, 30, 35 },
    { 20, 24, 29, 33 },
    { 19, 23, 27, 31 },
    { 18, 22, 26, 30 },
    { 17, 21, 25, 28 },
    { 16, 20, 23, 27 },
    { 15, 19, 22, 25 },
    { 14, 18, 21, 24 },
    { 14, 17, 20, 23 },
    { 13, 16, 19, 22 },
    { 12, 15, 18, 21 },
    { 12, 14, 17, 20 },
    { 11, 14, 16, 19 },
    { 11, 13, 15, 18 },
    { 10, 12, 15, 17 },
    { 10, 12, 14, 16 },
    { 9, 11, 13, 15 },
    { 9, 11, 12, 14 },
    { 8, 10, 12, 14 },
    { 8, 9, 11, 13 },
    { 7, 9, 11, 12 },
    { 7, 9, 10, 12 },
    { 7, 8, 10, 11 },
    { 6, 8, 9, 11 },
    { 6, 7, 9, 10 },
    { 6, 7, 8, 9 },
    { 2, 2, 2, 2 },
};
