// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Numerical tables from the AOMedia AV1 specification, extracted by spec_tables.py. */
#ifndef AV1_TABLES_H
#define AV1_TABLES_H
#include <stdint.h>

enum { BLOCK_4X4, BLOCK_4X8, BLOCK_8X4, BLOCK_8X8, BLOCK_8X16, BLOCK_16X8, BLOCK_16X16, BLOCK_16X32, BLOCK_32X16, BLOCK_32X32, BLOCK_32X64, BLOCK_64X32, BLOCK_64X64, BLOCK_64X128, BLOCK_128X64, BLOCK_128X128, BLOCK_4X16, BLOCK_16X4, BLOCK_8X32, BLOCK_32X8, BLOCK_16X64, BLOCK_64X16, BLOCK_INVALID };
enum { TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4, TX_8X32, TX_32X8, TX_16X64, TX_64X16 };

typedef struct {
    uint16_t Intra_Frame_Y_Mode[5][5][14];
    uint16_t Y_Mode[4][14];
    uint16_t Uv_Mode_Cfl_Not_Allowed[13][14];
    uint16_t Uv_Mode_Cfl_Allowed[13][15];
    uint16_t Angle_Delta[8][8];
    uint16_t Intrabc[3];
    uint16_t Partition_W8[4][5];
    uint16_t Partition_W16[4][11];
    uint16_t Partition_W32[4][11];
    uint16_t Partition_W64[4][11];
    uint16_t Partition_W128[4][9];
    uint16_t Tx_8x8[3][3];
    uint16_t Tx_16x16[3][4];
    uint16_t Tx_32x32[3][4];
    uint16_t Tx_64x64[3][4];
    uint16_t Txfm_Split[21][3];
    uint16_t Filter_Intra_Mode[6];
    uint16_t Filter_Intra[22][3];
    uint16_t Segment_Id[3][9];
    uint16_t Segment_Id_Predicted[3][3];
    uint16_t Mv_Class0_Hp[3];
    uint16_t Mv_Hp[3];
    uint16_t Mv_Sign[3];
    uint16_t Mv_Bit[10][3];
    uint16_t Mv_Class0_Bit[3];
    uint16_t New_Mv[6][3];
    uint16_t Zero_Mv[2][3];
    uint16_t Ref_Mv[6][3];
    uint16_t Drl_Mode[3][3];
    uint16_t Is_Inter[4][3];
    uint16_t Comp_Mode[5][3];
    uint16_t Skip_Mode[3][3];
    uint16_t Skip[3][3];
    uint16_t Comp_Ref[3][3][3];
    uint16_t Comp_Bwd_Ref[3][2][3];
    uint16_t Single_Ref[3][6][3];
    uint16_t Compound_Mode[8][9];
    uint16_t Interp_Filter[16][4];
    uint16_t Motion_Mode[22][4];
    uint16_t Mv_Joint[5];
    uint16_t Mv_Class[2][12];
    uint16_t Mv_Class0_Fr[2][2][5];
    uint16_t Mv_Fr[2][5];
    uint16_t Palette_Y_Size[7][8];
    uint16_t Palette_Uv_Size[7][8];
    uint16_t Palette_Size_2_Y_Color[5][3];
    uint16_t Palette_Size_3_Y_Color[5][4];
    uint16_t Palette_Size_4_Y_Color[5][5];
    uint16_t Palette_Size_5_Y_Color[5][6];
    uint16_t Palette_Size_6_Y_Color[5][7];
    uint16_t Palette_Size_7_Y_Color[5][8];
    uint16_t Palette_Size_8_Y_Color[5][9];
    uint16_t Palette_Size_2_Uv_Color[5][3];
    uint16_t Palette_Size_3_Uv_Color[5][4];
    uint16_t Palette_Size_4_Uv_Color[5][5];
    uint16_t Palette_Size_5_Uv_Color[5][6];
    uint16_t Palette_Size_6_Uv_Color[5][7];
    uint16_t Palette_Size_7_Uv_Color[5][8];
    uint16_t Palette_Size_8_Uv_Color[5][9];
    uint16_t Palette_Y_Mode[7][3][3];
    uint16_t Palette_Uv_Mode[2][3];
    uint16_t Delta_Q[5];
    uint16_t Delta_Lf[5];
    uint16_t Intra_Tx_Type_Set1[2][13][8];
    uint16_t Intra_Tx_Type_Set2[3][13][6];
    uint16_t Inter_Tx_Type_Set1[2][17];
    uint16_t Inter_Tx_Type_Set2[13];
    uint16_t Inter_Tx_Type_Set3[4][3];
    uint16_t Compound_Idx[6][3];
    uint16_t Comp_Group_Idx[6][3];
    uint16_t Compound_Type[22][3];
    uint16_t Inter_Intra[3][3];
    uint16_t Inter_Intra_Mode[3][5];
    uint16_t Wedge_Index[22][17];
    uint16_t Wedge_Inter_Intra[22][3];
    uint16_t Use_Obmc[22][3];
    uint16_t Comp_Ref_Type[5][3];
    uint16_t Uni_Comp_Ref[3][3][3];
    uint16_t Cfl_Sign[9];
    uint16_t Cfl_Alpha[6][17];
    uint16_t Use_Wiener[3];
    uint16_t Use_Sgrproj[3];
    uint16_t Restoration_Type[4];
} Av1ModeCdf;

typedef struct {
    uint16_t Txb_Skip[4][5][13][3];
    uint16_t Eob_Pt_16[4][2][2][6];
    uint16_t Eob_Pt_32[4][2][2][7];
    uint16_t Eob_Pt_64[4][2][2][8];
    uint16_t Eob_Pt_128[4][2][2][9];
    uint16_t Eob_Pt_256[4][2][2][10];
    uint16_t Eob_Pt_512[4][2][11];
    uint16_t Eob_Pt_1024[4][2][12];
    uint16_t Eob_Extra[4][5][2][9][3];
    uint16_t Dc_Sign[4][2][3][3];
    uint16_t Coeff_Base_Eob[4][5][2][4][4];
    uint16_t Coeff_Base[4][5][2][42][5];
    uint16_t Coeff_Br[4][5][2][21][5];
} Av1CoeffDefaults;

typedef struct {
    int8_t Wiener_Taps_Mid[3];
    int8_t Sgrproj_Xqd_Mid[2];
    uint8_t Max_Tx_Depth[22];
    uint8_t Subsampled_Size[22][2][2];
    uint8_t Tx_Type_In_Set_Intra[3][16];
    uint8_t Tx_Type_In_Set_Inter[4][16];
    uint8_t Tx_Type_Intra_Inv_Set1[7];
    uint8_t Tx_Type_Intra_Inv_Set2[5];
    uint8_t Tx_Type_Inter_Inv_Set1[16];
    uint8_t Tx_Type_Inter_Inv_Set2[12];
    uint8_t Tx_Type_Inter_Inv_Set3[2];
    int8_t Wiener_Taps_Min[3];
    int8_t Wiener_Taps_Max[3];
    int8_t Wiener_Taps_K[3];
    int8_t Sgrproj_Xqd_Min[2];
    int8_t Sgrproj_Xqd_Max[2];
    uint16_t Dc_Qlookup[256];
    uint16_t Ac_Qlookup[256];
    int16_t Sgr_Params[16][4];
    uint8_t Intra_Mode_Context[13];
    uint8_t Compound_Mode_Ctx_Map[3][5];
    uint8_t Coeff_Base_Ctx_Offset[19][5][5];
    uint8_t Mag_Ref_Offset_With_Tx_Class[3][3][2];
    uint8_t Filter_Intra_Mode_To_Intra_Dir[5];
    uint16_t Default_Scan_4x4[16];
    uint16_t Default_Scan_4x8[32];
    uint16_t Default_Scan_8x4[32];
    uint16_t Default_Scan_8x8[64];
    uint16_t Default_Scan_8x16[128];
    uint16_t Default_Scan_16x8[128];
    uint16_t Default_Scan_16x16[256];
    uint16_t Default_Scan_16x32[512];
    uint16_t Default_Scan_32x16[512];
    uint16_t Default_Scan_32x32[1024];
    uint16_t Default_Scan_4x16[64];
    uint16_t Default_Scan_16x4[64];
    uint16_t Default_Scan_8x32[256];
    uint16_t Default_Scan_32x8[256];
    uint8_t Mi_Width_Log2[22];
    uint8_t Mi_Height_Log2[22];
    uint8_t Size_Group[22];
    uint8_t Max_Tx_Size_Rect[22];
    uint8_t Partition_Subsize[10][22];
    uint8_t Split_Tx_Size[19];
    uint8_t Mode_To_Txfm[14];
    int8_t Palette_Color_Context[9];
    uint8_t Tx_Size_Sqr[19];
    uint8_t Tx_Size_Sqr_Up[19];
    uint8_t Tx_Width[19];
    uint8_t Tx_Height[19];
    uint8_t Wedge_Bits[22];
    uint8_t Sig_Ref_Diff_Offset[3][5][2];
    uint8_t Adjusted_Tx_Size[19];
    uint16_t Qm_Offset[19];
    uint8_t Quantizer_Matrix[15][2][3344];
} Av1Tables;

typedef struct {
    uint16_t Txb_Skip[5][13][3];
    uint16_t Eob_Pt_16[2][2][6];
    uint16_t Eob_Pt_32[2][2][7];
    uint16_t Eob_Pt_64[2][2][8];
    uint16_t Eob_Pt_128[2][2][9];
    uint16_t Eob_Pt_256[2][2][10];
    uint16_t Eob_Pt_512[2][11];
    uint16_t Eob_Pt_1024[2][12];
    uint16_t Eob_Extra[5][2][9][3];
    uint16_t Dc_Sign[2][3][3];
    uint16_t Coeff_Base_Eob[5][2][4][4];
    uint16_t Coeff_Base[5][2][42][5];
    uint16_t Coeff_Br[5][2][21][5];
} Av1CoeffCdf;

extern const Av1ModeCdf av1_mode_defaults;
extern const Av1CoeffDefaults av1_coeff_defaults;
extern const Av1Tables av1_tables;

#endif
