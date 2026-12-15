// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Included after the compute API. CB 3 has one BF16 page and carries only a
// final pack-to-unpack notification. The following program may use narrow Dst.
#ifdef TRISC_MATH
inline void codec_vector_init() {
    // Both the SFPI loads/stores and the ITX instructions use stationary AM7.
    // dst_reg++ advances explicitly. Matmul can still use AM6 for fidelity.
    ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7);
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
}
#endif

#ifdef TRISC_UNPACK
#include "dev_mem_map.h"
#endif

// Refresh the format latched by each source bank. The UNPACK configuration
// words alone do not publish a new format. Two matched face handoffs keep
// the incoming bank phase and leave both banks available to the unpackers.
inline void codec_restore_source_banks() {
#ifdef TRISC_UNPACK
    // CB 3 selected ordinary BF16 sources, context zero and zero Z counters.
    // UNPACR uses a 16-byte base unit and skips one tile-header unit.
    static_assert(MEM_ZEROS_SIZE >= ckernel::FACE_R_DIM * ckernel::FACE_C_DIM * sizeof(uint16_t));
    static_assert(MEM_ZEROS_BASE % 16 == 0);
    constexpr uint32_t zero_face = MEM_ZEROS_BASE / 16 - 1;
    ckernel::tensix_sync();
    auto* cfg = ckernel::get_cfg_pointer();
    const uint32_t base_a = cfg[THCON_SEC0_REG3_Base_address_ADDR32];
    const uint32_t base_b = cfg[THCON_SEC1_REG3_Base_address_ADDR32];
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = zero_face;
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = zero_face;
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#endif
    for (unsigned bank = 0; bank < 2; ++bank) {
        UNPACK({
            // One ordinary face per source, set DVALID, keep the address fixed.
            TTI_UNPACR(ckernel::SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_UNPACR(ckernel::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        })
        MATH({
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB);
        })
    }
#ifdef TRISC_UNPACK
    ckernel::tensix_sync();
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = base_a;
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = base_b;
#endif
    MATH((ckernel::tensix_sync()));
}

inline void codec_finish() {
    constexpr uint32_t bf16 = 3;
    // The pack thread reaches this point after the last tile_regs_release().
    cb_reserve_back(bf16, 1);
    PACK((ckernel::tensix_sync()));
    cb_push_back(bf16, 1);
    cb_wait_front(bf16, 1);
    // The math-side LLK drains MATH_PACK before changing the shared Dst mode.
    MATH((llk_math_pack_sync_init<false>()));
    MATH((ckernel::math::clear_dst_reg_addr()));
    MATH((ckernel::math::reset_counters(p_setrwc::SET_ABD_F)));
    MATH((llk_math_hw_configure<false>(bf16, bf16)));
    UNPACK((llk_unpack_hw_configure<false>(bf16, bf16)));
    PACK((llk_pack_hw_configure<false>(bf16)));
    PACK((llk_pack_dest_init<false>(bf16)));
    UNPACK((ckernel::tensix_sync()));
    UNPACK((ckernel::reg_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 0)));
    codec_restore_source_banks();
    cb_pop_front(bf16, 1);
}
