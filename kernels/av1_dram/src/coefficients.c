// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "tile_internal.h"

/* Sections 5.11.38, 8.3.2, and 7.12. */
static unsigned transform_set(const Tile *s, const Block *b, unsigned tx) {
    unsigned large = s->t->Tx_Size_Sqr_Up[tx], small = s->t->Tx_Size_Sqr[tx];
    if (large > TX_32X32) return 0;
    if (b->mode.inter) {
        if (s->f->reduced_tx || large == TX_32X32) return 3;
        return small == TX_16X16 ? 2 : 1;
    }
    if (large == TX_32X32) return 0;
    return s->f->reduced_tx || small == TX_16X16 ? 2 : 1;
}

static __attribute__((noinline)) unsigned tx_type(Tile *s, const Block *b, unsigned p, unsigned x, unsigned y, unsigned tx) {
    unsigned set = transform_set(s, b, tx);
    if (b->lossless || !set) return AV1_DCT_DCT;
    if (p) {
        if (b->mode.inter) {
            unsigned type = cell(s, av1_max(b->row, y * 2), av1_max(b->col, x * 2))->tx_type;
            return s->t->Tx_Type_In_Set_Inter[set][type] ? type : AV1_DCT_DCT;
        }
        unsigned type = s->t->Mode_To_Txfm[b->mode.uv];
        return s->t->Tx_Type_In_Set_Intra[set][type] ? type : AV1_DCT_DCT;
    }
    if (!block_q(s, b, s->f->q)) return AV1_DCT_DCT;

    unsigned square = s->t->Tx_Size_Sqr[tx];
    Av1ModeCdf *cdf = &s->cdf->mode;
    if (b->mode.inter) {
        if (set == 1) return s->t->Tx_Type_Inter_Inv_Set1[symbol(s, cdf->Inter_Tx_Type_Set1[square], 16)];
        if (set == 2) return s->t->Tx_Type_Inter_Inv_Set2[symbol(s, cdf->Inter_Tx_Type_Set2, 12)];
        return s->t->Tx_Type_Inter_Inv_Set3[symbol(s, cdf->Inter_Tx_Type_Set3[square], 2)];
    }
    unsigned dir = b->filter_intra >= 0 ? s->t->Filter_Intra_Mode_To_Intra_Dir[b->filter_intra] : b->mode.mode;
    if (set == 1) return s->t->Tx_Type_Intra_Inv_Set1[symbol(s, cdf->Intra_Tx_Type_Set1[square][dir], 7)];
    return s->t->Tx_Type_Intra_Inv_Set2[symbol(s, cdf->Intra_Tx_Type_Set2[square][dir], 5)];
}

static const uint16_t *default_scan(const Av1Tables *t, unsigned adjusted) {
    switch (adjusted) {
    case TX_4X4: return t->Default_Scan_4x4;
    case TX_8X8: return t->Default_Scan_8x8;
    case TX_16X16: return t->Default_Scan_16x16;
    case TX_4X8: return t->Default_Scan_4x8;
    case TX_8X4: return t->Default_Scan_8x4;
    case TX_8X16: return t->Default_Scan_8x16;
    case TX_16X8: return t->Default_Scan_16x8;
    case TX_16X32: return t->Default_Scan_16x32;
    case TX_32X16: return t->Default_Scan_32x16;
    case TX_4X16: return t->Default_Scan_4x16;
    case TX_16X4: return t->Default_Scan_16x4;
    case TX_8X32: return t->Default_Scan_8x32;
    case TX_32X8: return t->Default_Scan_32x8;
    default: return t->Default_Scan_32x32;
    }
}

static inline unsigned scan_position_fast(const uint16_t *scan, unsigned cls, unsigned index,
                                          unsigned w_log2, unsigned h_log2, unsigned h_mask) {
    if (!cls) return scan[index];
    if (cls == 2) return index;
    return ((index & h_mask) << w_log2) | (index >> h_log2);
}

static __attribute__((noinline)) unsigned eob_class(Tile *s, unsigned count, unsigned plane, unsigned cls) {
    unsigned offset = cls != 0;
    Av1CoeffCdf *cdf = &s->cdf->coeff;
    switch (count) {
    case 16: return symbol(s, cdf->Eob_Pt_16[plane][offset], 5) + 1;
    case 32: return symbol(s, cdf->Eob_Pt_32[plane][offset], 6) + 1;
    case 64: return symbol(s, cdf->Eob_Pt_64[plane][offset], 7) + 1;
    case 128: return symbol(s, cdf->Eob_Pt_128[plane][offset], 8) + 1;
    case 256: return symbol(s, cdf->Eob_Pt_256[plane][offset], 9) + 1;
    case 512: return symbol(s, cdf->Eob_Pt_512[plane], 10) + 1;
    default: return symbol(s, cdf->Eob_Pt_1024[plane], 11) + 1;
    }
}

static inline unsigned base_context(const Tile *s, unsigned tx, unsigned cls, unsigned pos,
                                    unsigned width, unsigned height, unsigned w_log2, unsigned w_mask) {
    if (!pos && !cls) return 0;
    unsigned row = pos >> w_log2, col = pos & w_mask, mag = 0;
    const int32_t *q = s->state->quant;
    const uint8_t (*offs)[2] = s->t->Sig_Ref_Diff_Offset[cls];
    for (unsigned i = 0; i < 5; ++i) {
        unsigned r = row + offs[i][0], c = col + offs[i][1];
        if (r < height && c < width) {
            unsigned v = (unsigned)q[(r << w_log2) | c];
            mag += v < 3u ? v : 3u;
        }
    }
    unsigned ctx = (mag + 1u) >> 1;
    if (ctx > 4u) ctx = 4u;
    if (!cls) return ctx + s->t->Coeff_Base_Ctx_Offset[tx][row < 4u ? row : 4u][col < 4u ? col : 4u];
    unsigned d = cls == 2 ? row : col;
    return ctx + 26u + 5u * (d < 2u ? d : 2u);
}

static inline unsigned br_context(const Tile *s, unsigned cls, unsigned pos,
                                  unsigned width, unsigned height, unsigned w_log2, unsigned w_mask) {
    unsigned row = pos >> w_log2, col = pos & w_mask, mag = 0;
    const int32_t *q = s->state->quant;
    const uint8_t (*offs)[2] = s->t->Mag_Ref_Offset_With_Tx_Class[cls];
    for (unsigned i = 0; i < 3; ++i) {
        unsigned r = row + offs[i][0], c = col + offs[i][1];
        if (r < height && c < width) {
            unsigned v = (unsigned)q[(r << w_log2) | c];
            mag += v < 15u ? v : 15u;
        }
    }
    unsigned ctx = (mag + 1u) >> 1;
    if (ctx > 6u) ctx = 6u;
    if (!pos) return ctx;
    unsigned nearby = cls == 0 ? (row < 2u && col < 2u) : (cls == 1 ? col == 0u : row == 0u);
    return ctx + (nearby ? 7u : 14u);
}

static __attribute__((noinline)) unsigned golomb(Tile *s) {
    unsigned zeros = 0;
    while (!literal(s, 1) && s->e.bits.status == AV1_OK) {
        if (++zeros == 31) {
            fail(s, AV1_INVALID);
            return 0;
        }
    }
    return (1u << zeros) + literal(s, zeros);
}

static __attribute__((noinline)) unsigned dequantize_sparse(Tile *s, const Block *b, unsigned p, unsigned x4, unsigned y4,
                                  unsigned tx, unsigned type,
                                  const uint16_t *scan, unsigned cls, unsigned eob,
                                  unsigned w_log2, unsigned w_mask, unsigned h_log2, unsigned h_mask) {
    unsigned w = s->t->Tx_Width[tx], h = s->t->Tx_Height[tx];
    unsigned area = w * h;
    unsigned shift = (area > 256) + (area > 1024);
    int qindex = block_q(s, b, s->q);
    uint32_t dc = s->t->Dc_Qlookup[av1_clip(qindex + s->f->dc[p], 0, 255)];
    uint32_t ac = s->t->Ac_Qlookup[av1_clip(qindex + s->f->ac[p], 0, 255)];
    unsigned qm = s->f->using_qmatrix && type < AV1_IDTX && !b->lossless ? s->f->qm[p] : 15;
    unsigned qm_off = qm < 15 ? s->t->Qm_Offset[tx] : 0;
    const int32_t *q_buf = s->state->quant;
    uint32_t *sparse = s->state->sparse_tx;
    unsigned nnz = 0;

#if !defined(AV1_NO_COEFF_CHECKSUM)
    const unsigned need_dense = 1u;
#else
    const unsigned need_dense = s->state->observe_tx != NULL;
#endif
    if (need_dense) av1_zero(s->state->dequant, area * sizeof(s->state->dequant[0]));

    for (unsigned c = 0; c < eob; ++c) {
        unsigned pos = scan_position_fast(scan, cls, c, w_log2, h_log2, h_mask);
        int32_t quant = q_buf[pos];
        if (!quant) continue;
        uint32_t q = pos ? ac : dc;
        if (qm < 15) {
            uint32_t weight = s->t->Quantizer_Matrix[qm][p != 0][qm_off + pos];
            q = (q * weight + 16u) >> 5;
        }
        uint32_t magnitude = (uint32_t)(quant < 0 ? -quant : quant);
        int32_t value = (int32_t)(((magnitude * q) & 0xffffffu) >> shift);
        int32_t dq = av1_clip(quant < 0 ? -value : value, -32768, 32767);
        unsigned y = pos >> w_log2, x = pos & w_mask;
        unsigned full_pos = y * w + x;
        if (need_dense) s->state->dequant[full_pos] = dq;
        if (dq) sparse[nnz++] = (full_pos << 16) | (uint16_t)(int16_t)dq;
    }

#if !defined(AV1_NO_COEFF_CHECKSUM)
    uint32_t hash = s->result->coefficient_checksum;
    for (unsigned i = 0; i < area; ++i) {
        uint32_t value = (uint32_t)s->state->dequant[i];
        for (unsigned n = 0; n < 4; ++n) {
            hash = (hash ^ (value & 255)) * UINT32_C(16777619);
            value >>= 8;
        }
    }
    s->result->coefficient_checksum = hash;
#endif
    ++s->result->transforms;
    if (s->state->observe_tx)
        s->state->observe_tx(s->state->observer, p, x4 * 4, y4 * 4, w, h, type,
                             b->lossless, s->state->dequant);
    return nnz;
}

void av1_read_coeffs(Tile *s, const Block *b, unsigned plane, unsigned x, unsigned y, unsigned tx) {
    unsigned uv = plane != 0;
    unsigned max_x = s->f->mi_cols >> uv, max_y = s->f->mi_rows >> uv;
    unsigned w4 = txwidth(s, tx), h4 = txheight(s, tx);
    unsigned nx = av1_min(w4, max_x - x), ny = av1_min(h4, max_y - y);
    unsigned top = 0, left = 0;
    int dc_sum = 0;
    const uint8_t *al = s->state->above_level[plane] + x;
    const int8_t *ad = s->state->above_dc[plane] + x;
    for (unsigned k = 0; k < nx; ++k) {
        if (al[k] > top) top = al[k];
        dc_sum += ad[k];
    }
    const uint8_t *ll = s->state->left_level[plane] + y;
    const int8_t *ld = s->state->left_dc[plane] + y;
    for (unsigned k = 0; k < ny; ++k) {
        if (ll[k] > left) left = ll[k];
        dc_sum += ld[k];
    }
    unsigned psize = plane_block(s, b->size, plane), ctx;
    if (psize == BLOCK_INVALID) {
        fail(s, AV1_INVALID);
        return;
    }
    if (uv) {
        ctx = 7 + (top != 0) + (left != 0);
        if (bwidth(s, psize) * bheight(s, psize) > w4 * h4) ctx += 3;
    } else if (bwidth(s, psize) == w4 && bheight(s, psize) == h4) {
        ctx = 0;
    } else if (!top && !left) {
        ctx = 1;
    } else if (!top || !left) {
        ctx = 2 + (av1_max(top, left) > 3);
    } else {
        ctx = av1_max(top, left) <= 3 ? 4 : av1_min(top, left) <= 3 ? 5 : 6;
    }
    unsigned tx_ctx = (s->t->Tx_Size_Sqr[tx] + s->t->Tx_Size_Sqr_Up[tx] + 1) >> 1;
    Av1CoeffCdf *cdf = &s->cdf->coeff;
    unsigned empty = symbol(s, cdf->Txb_Skip[tx_ctx][ctx], 2);
    unsigned type = empty ? AV1_DCT_DCT : tx_type(s, b, plane, x, y, tx);
    if (!plane) {
        for (unsigned r = 0; r < ny; ++r)
            for (unsigned c = 0; c < nx; ++c) cell(s, y + r, x + c)->tx_type = (uint8_t)type;
    }
    unsigned total = 0, nnz = 0;
    int dc = 0;
    if (!empty && s->e.bits.status == AV1_OK) {
        unsigned cls = type < AV1_V_DCT ? 0 : (type & 1 ? 1 : 2);
        unsigned adjusted = s->t->Adjusted_Tx_Size[tx];
        unsigned width = s->t->Tx_Width[adjusted], height = s->t->Tx_Height[adjusted];
        unsigned w_log2 = av1_log2(width), h_log2 = av1_log2(height);
        unsigned w_mask = width - 1u, h_mask = height - 1u;
        const uint16_t *scan = default_scan(s->t, adjusted);
        unsigned area = width * height;
        unsigned eob_pt = eob_class(s, area, uv, cls);
        unsigned eob = eob_pt <= 2 ? eob_pt : (1u << (eob_pt - 2)) + 1;
        if (eob_pt > 2) {
            unsigned n = eob_pt - 3;
            eob += symbol(s, cdf->Eob_Extra[tx_ctx][uv][n], 2) << n;
            eob += literal(s, n);
        }
        if (eob > area) {
            fail(s, AV1_INVALID);
            return;
        }
        unsigned br_tx = tx_ctx < TX_32X32 ? tx_ctx : TX_32X32;
        if (eob == 1) {
            /* Fast path: single EOB coefficient (no neighbor lookups, no quant zeroing needed). */
            unsigned pos = scan_position_fast(scan, cls, 0, w_log2, h_log2, h_mask);
            unsigned value = 1u + symbol(s, cdf->Coeff_Base_Eob[tx_ctx][uv][0], 3);
            if (value > 2u) {
                unsigned row = pos >> w_log2, col = pos & w_mask;
                unsigned bctx = !pos ? 0u : ((cls == 0 ? (row < 2u && col < 2u) : (cls == 1 ? col == 0u : row == 0u)) ? 7u : 14u);
                for (unsigned k = 0; k < 4; ++k) {
                    unsigned more = symbol(s, cdf->Coeff_Br[br_tx][uv][bctx], 4);
                    value += more;
                    if (more < 3u) break;
                }
            }
            unsigned sign = symbol(s, cdf->Dc_Sign[uv][dc_sum < 0 ? 1 : dc_sum > 0 ? 2 : 0], 2);
            if (value > 14u) value = (14u + golomb(s)) & 0xfffffu;
            total = value;
            if (!pos && value) dc = sign ? -1 : 1;
            s->state->quant[pos] = sign ? -(int32_t)value : (int32_t)value;
            if (s->e.bits.status == AV1_OK)
                nnz = dequantize_sparse(s, b, plane, x, y, tx, type, scan, cls, 1,
                                        w_log2, w_mask, h_log2, h_mask);
        } else {
            av1_zero(s->state->quant, area * sizeof(s->state->quant[0]));
            int32_t *q_buf = s->state->quant;
            unsigned area_div8 = area >> 3, area_div4 = area >> 2;
            for (unsigned i = eob; i > 0 && s->e.bits.status == AV1_OK; --i) {
                unsigned c = i - 1u;
                unsigned pos = scan_position_fast(scan, cls, c, w_log2, h_log2, h_mask);
                unsigned value;
                if (i == eob) {
                    unsigned context = c == 0u ? 0u : c <= area_div8 ? 1u : c <= area_div4 ? 2u : 3u;
                    value = 1u + symbol(s, cdf->Coeff_Base_Eob[tx_ctx][uv][context], 3);
                } else {
                    unsigned context = base_context(s, tx, cls, pos, width, height, w_log2, w_mask);
                    value = symbol(s, cdf->Coeff_Base[tx_ctx][uv][context], 4);
                }
                if (value > 2u) {
                    unsigned context = br_context(s, cls, pos, width, height, w_log2, w_mask);
                    for (unsigned k = 0; k < 4; ++k) {
                        unsigned more = symbol(s, cdf->Coeff_Br[br_tx][uv][context], 4);
                        value += more;
                        if (more < 3u) break;
                    }
                }
                q_buf[pos] = (int32_t)value;
            }
            for (unsigned c = 0; c < eob && s->e.bits.status == AV1_OK; ++c) {
                unsigned pos = scan_position_fast(scan, cls, c, w_log2, h_log2, h_mask);
                unsigned value = (unsigned)q_buf[pos];
                if (!value) continue;
                unsigned sign = c ? literal(s, 1) : symbol(s, cdf->Dc_Sign[uv][dc_sum < 0 ? 1 : dc_sum > 0 ? 2 : 0], 2);
                if (value > 14u) value = (14u + golomb(s)) & 0xfffffu;
                total += value;
                if (!pos && value) dc = sign ? -1 : 1;
                q_buf[pos] = sign ? -(int32_t)value : (int32_t)value;
            }
            if (s->e.bits.status == AV1_OK)
                nnz = dequantize_sparse(s, b, plane, x, y, tx, type, scan, cls, eob,
                                        w_log2, w_mask, h_log2, h_mask);
        }
    }
    total = av1_min(total, 63);
    for (unsigned i = 0; i < nx; ++i) {
        s->state->above_level[plane][x + i] = (uint8_t)total;
        s->state->above_dc[plane][x + i] = (int8_t)dc;
    }
    for (unsigned i = 0; i < ny; ++i) {
        s->state->left_level[plane][y + i] = (uint8_t)total;
        s->state->left_dc[plane][y + i] = (int8_t)dc;
    }
    if (s->e.bits.status == AV1_OK)
        emit_intra_tx(s, b, plane, x, y, tx, type, nnz ? s->state->sparse_tx : NULL, nnz);
}
