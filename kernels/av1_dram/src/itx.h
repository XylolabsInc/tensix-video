// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef AV1_ITX_H
#define AV1_ITX_H

#include <stdint.h>

/* Numeric order from section 6.10.13. Each pair is vertical, horizontal. */
enum Av1TxType {
    AV1_DCT_DCT, AV1_ADST_DCT, AV1_DCT_ADST, AV1_ADST_ADST,
    AV1_FLIPADST_DCT, AV1_DCT_FLIPADST, AV1_FLIPADST_FLIPADST,
    AV1_ADST_FLIPADST, AV1_FLIPADST_ADST, AV1_IDTX,
    AV1_V_DCT, AV1_H_DCT, AV1_V_ADST, AV1_H_ADST, AV1_V_FLIPADST, AV1_H_FLIPADST
};

#ifdef __cplusplus
extern "C" {
#endif

/* All arrays are row-major width by height. Prediction and pixels may both be null. */
int av1_itx(unsigned width, unsigned height, unsigned type, unsigned lossless,
            const int32_t *coeff, const uint8_t *prediction, int32_t *residual, uint8_t *pixels);

/* Sparse entry: sparse[i] = ((uint32_t)pos << 16) | (uint16_t)(int16_t)val, pos = y*width + x. */
int av1_itx_sparse(unsigned width, unsigned height, unsigned type, unsigned lossless,
                   const uint32_t *sparse, unsigned nnz,
                   const uint8_t *prediction, int32_t *residual, uint8_t *pixels);

#ifdef __cplusplus
}
#endif
#endif
