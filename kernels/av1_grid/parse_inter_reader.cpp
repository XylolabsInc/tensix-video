// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#define AV1_NO_COEFF_CHECKSUM 1
#pragma GCC push_options
#pragma GCC optimize ("Os", "no-inline-functions")
// AV1_C99_SOURCE
#pragma GCC pop_options
// AV1_DEVICE_WAIT

namespace {
constexpr uint32_t page_bytes = 4096;
constexpr uint32_t page_words = page_bytes / 4;
constexpr uint32_t stack_bytes = 16384;
constexpr uint32_t signature = 0x34564150;

constexpr uint32_t packet_cb = 0, tables_cb = 1, parser_cb = 2;
constexpr uint32_t filters_cb = 3, event_cb = 4, dir_cb = 5;

constexpr uint32_t rom_arg = get_compile_time_arg_val(0);
constexpr uint32_t state_arg = get_compile_time_arg_val(1);
constexpr uint32_t filters_arg = get_compile_time_arg_val(2);
constexpr uint32_t events_arg = get_compile_time_arg_val(3);
constexpr uint32_t sb_dir_arg = get_compile_time_arg_val(4);
constexpr uint32_t header_arg = get_compile_time_arg_val(5);

constexpr uint32_t state_data_bytes = sizeof(Av1Parser) + sizeof(Av1TileState);
constexpr uint32_t state_data_pages = (state_data_bytes + page_bytes - 1) / page_bytes;
constexpr uint32_t parser_pages = (state_data_bytes + stack_bytes + page_bytes - 1) / page_bytes;
constexpr uint32_t filter_pages = (sizeof(Av1FilterFrame) + page_bytes - 1) / page_bytes;
constexpr uint32_t rom_bytes = sizeof(Av1Tables) + sizeof(Av1ModeCdf) + sizeof(Av1CoeffDefaults);
constexpr uint32_t rom_pages = (rom_bytes + page_bytes - 1) / page_bytes;
constexpr uint32_t stack_pattern = 0x846feedb;

using EventsAccessor = decltype(TensorAccessor(TensorAccessorArgs<events_arg>(), 0u, page_bytes));

struct EventStream {
    uint32_t dram_addr, buf_addr, max_pages, budget;
    uint32_t page_idx, word_idx, total_words, ref_used_mask;
    Av1SbDirPage0* dir0;
    Av1SbDirEntry* dir1;
    int32_t cur_sb;
    EventsAccessor accessor;

    Av1Status write_words(const uint32_t* src, uint32_t count) {
        auto* dst = reinterpret_cast<uint32_t*>(buf_addr);
        while (count) {
            uint32_t space = page_words - word_idx;
            uint32_t chunk = count < space ? count : space;
            for (uint32_t i = 0; i < chunk; ++i) dst[word_idx + i] = src[i];
            word_idx += chunk;
            src += chunk;
            count -= chunk;
            total_words += chunk;
            if (word_idx == page_words) {
                if (page_idx >= max_pages) return AV1_CAPACITY;
                av1_wait::fence();
                noc_async_write_page(page_idx++, accessor, buf_addr);
                if (!av1_wait::writes_done(budget)) return AV1_TIMEOUT;
                word_idx = 0;
            }
        }
        return AV1_OK;
    }

    Av1Status flush() {
        if (word_idx) {
            auto* dst = reinterpret_cast<uint32_t*>(buf_addr);
            for (uint32_t i = word_idx; i < page_words; ++i) dst[i] = 0;
            if (page_idx >= max_pages) return AV1_CAPACITY;
            av1_wait::fence();
            noc_async_write_page(page_idx++, accessor, buf_addr);
            if (!av1_wait::writes_done(budget)) return AV1_TIMEOUT;
            word_idx = 0;
        }
        return AV1_OK;
    }
};

struct Work {
    Av1Parser* parser;
    Av1TileState* tiles;
    const uint8_t* packet;
    uint32_t length, status, frames, cycles;
    Av1FrameResult frame;
};

Av1Status submit(void* context, Av1ReconEvent event, const void* header, const void* data) {
    auto& st = *static_cast<EventStream*>(context);
    if (event == AV1_RECON_TILE) {
        if (st.cur_sb >= 0) {
            st.dir1[st.cur_sb].word_count = st.total_words - st.dir1[st.cur_sb].start_word;
            st.cur_sb = -1;
        }
        if (st.dir0->num_tiles >= AV1_MAX_TILES) return AV1_CAPACITY;
        const auto& tile = *static_cast<const Av1ReconTile*>(header);
        st.dir0->tiles[st.dir0->num_tiles++] = tile;
        st.dir0->sb_mi = tile.sb_size;
        st.dir0->sb_cols = (tile.mi_cols + tile.sb_size - 1) / tile.sb_size;
        st.dir0->sb_rows = (tile.mi_rows + tile.sb_size - 1) / tile.sb_size;
        return AV1_OK;
    }
    if (event == AV1_RECON_SB) {
        if (st.cur_sb >= 0) {
            st.dir1[st.cur_sb].word_count = st.total_words - st.dir1[st.cur_sb].start_word;
        }
        const auto& sb = *static_cast<const Av1ReconSb*>(header);
        const uint32_t idx = static_cast<uint32_t>(sb.sb_row) * st.dir0->sb_cols + sb.sb_col;
        if (idx >= AV1_MAX_SBS) return AV1_CAPACITY;
        st.dir1[idx].start_word = st.total_words;
        st.dir1[idx].word_count = 0;
        st.dir1[idx].tile_idx = sb.tile_idx;
        st.cur_sb = static_cast<int32_t>(idx);
        return AV1_OK;
    }
    if (event == AV1_RECON_END) {
        if (st.cur_sb >= 0) {
            st.dir1[st.cur_sb].word_count = st.total_words - st.dir1[st.cur_sb].start_word;
            st.cur_sb = -1;
        }
        return AV1_OK;
    }
    uint32_t header_bytes = 0, payload_words = 0;
    switch (event) {
    case AV1_RECON_BLOCK:
        if (st.cur_sb >= 0) st.dir1[st.cur_sb].tile_idx |= AV1_SB_FLAG_NEEDS_ABOVE;
        header_bytes = sizeof(Av1ReconBlock);
        break;
    case AV1_RECON_PALETTE: {
        header_bytes = sizeof(Av1ReconPalette);
        const auto& pal = *static_cast<const Av1ReconPalette*>(header);
        payload_words = (pal.width * pal.height + 3) / 4;
        break;
    }
    case AV1_RECON_INTER: {
        const auto& ir = *static_cast<const Av1ReconInter*>(header);
        if (ir.interintra && st.cur_sb >= 0) st.dir1[st.cur_sb].tile_idx |= AV1_SB_FLAG_NEEDS_ABOVE;
        if (!ir.use_warp[0] && !ir.use_warp[1] && !ir.sub_chroma && !ir.obmc_above_n && !ir.obmc_left_n) {
            header_bytes = offsetof(Av1ReconInter, warp_params);
        } else {
            header_bytes = sizeof(Av1ReconInter);
        }
        if (ir.ref_slot[0] < 8) st.ref_used_mask |= (1u << ir.ref_slot[0]);
        if (ir.is_compound && !ir.interintra && ir.ref_slot[1] < 8)
            st.ref_used_mask |= (1u << ir.ref_slot[1]);
        if (ir.sub_chroma) {
            for (uint32_t k = 0; k < 4; ++k) {
                if (ir.sub_mv[k].ref_slot[0] < 8) st.ref_used_mask |= (1u << ir.sub_mv[k].ref_slot[0]);
                if (ir.sub_mv[k].is_compound && ir.sub_mv[k].ref_slot[1] < 8)
                    st.ref_used_mask |= (1u << ir.sub_mv[k].ref_slot[1]);
            }
        }
        for (uint32_t k = 0; k < ir.obmc_above_n && k < 4; ++k)
            if (ir.obmc_above[k].ref_slot < 8) st.ref_used_mask |= (1u << ir.obmc_above[k].ref_slot);
        for (uint32_t k = 0; k < ir.obmc_left_n && k < 4; ++k)
            if (ir.obmc_left[k].ref_slot < 8) st.ref_used_mask |= (1u << ir.obmc_left[k].ref_slot);
        break;
    }
    case AV1_RECON_TX: {
        header_bytes = sizeof(Av1ReconTx);
        const auto& tx = *static_cast<const Av1ReconTx*>(header);
        payload_words = data ? tx.nnz : 0;
        break;
    }
    default:
        return AV1_INVALID;
    }
    uint32_t header_words = (header_bytes + 3) / 4;
    uint32_t meta[3] = {static_cast<uint32_t>(event), header_words, payload_words};
    Av1Status err = st.write_words(meta, 3);
    if (err != AV1_OK) return err;
    if (header_words) {
        err = st.write_words(static_cast<const uint32_t*>(header), header_words);
        if (err != AV1_OK) return err;
    }
    if (payload_words) {
        err = st.write_words(static_cast<const uint32_t*>(data), payload_words);
        if (err != AV1_OK) return err;
    }
    return AV1_OK;
}
}

extern "C" __attribute__((noinline, used)) void av1_inter_packet(Work* work) {
    Av1Result result;
    result.frame = &work->frame;
    result.capacity = 1;
    uint32_t start = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    work->status = av1_parse(work->parser, work->packet, work->length,
                             av1_decode_tile, work->tiles, &result);
    work->cycles = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - start;
    work->frames = result.frames;
}

extern "C" __attribute__((naked, noinline)) void av1_inter_parse_on_stack(Work*, uint32_t) {
    asm volatile(
        "mv t0, sp\n"
        "mv sp, a1\n"
        "addi sp, sp, -16\n"
        "sw t0, 0(sp)\n"
        "sw ra, 4(sp)\n"
        "call av1_inter_packet\n"
        "lw ra, 4(sp)\n"
        "lw sp, 0(sp)\n"
        "ret\n");
}

void kernel_main() {
    const auto packet = TensorAccessor(TensorAccessorArgs<6>(), get_arg_val<uint32_t>(0), page_bytes);
    const auto rom = TensorAccessor(TensorAccessorArgs<rom_arg>(), get_arg_val<uint32_t>(1), page_bytes);
    const auto state_dram = TensorAccessor(TensorAccessorArgs<state_arg>(), get_arg_val<uint32_t>(2), page_bytes);
    const auto filters_dram = TensorAccessor(TensorAccessorArgs<filters_arg>(), get_arg_val<uint32_t>(3), page_bytes);
    const uint32_t events_addr = get_arg_val<uint32_t>(4);
    const auto sb_dir_dram = TensorAccessor(TensorAccessorArgs<sb_dir_arg>(), get_arg_val<uint32_t>(5), page_bytes);
    const auto header_dram = TensorAccessor(TensorAccessorArgs<header_arg>(), get_arg_val<uint32_t>(6), page_bytes);

    const uint32_t input_pages = get_arg_val<uint32_t>(7);
    const uint32_t state_pages = get_arg_val<uint32_t>(8);
    const uint32_t event_max_pages = get_arg_val<uint32_t>(9);
    const uint32_t frame_index = get_arg_val<uint32_t>(10);
    const uint32_t budget = get_arg_val<uint32_t>(11);

    const auto fail_out = [&](Av1Status status) {
        av1_wait::report_status(header_dram, signature, status, budget);
    };
    if (!input_pages || state_pages < parser_pages || !event_max_pages) return fail_out(AV1_CAPACITY);
    if (!av1_wait::reserve(packet_cb, input_pages, budget) ||
        !av1_wait::reserve(tables_cb, rom_pages, budget) ||
        !av1_wait::reserve(parser_cb, state_pages, budget) ||
        !av1_wait::reserve(filters_cb, filter_pages, budget) ||
        !av1_wait::reserve(event_cb, 1, budget) ||
        !av1_wait::reserve(dir_cb, 2, budget)) return fail_out(AV1_TIMEOUT);

    const uint32_t input = get_write_ptr(packet_cb);
    const uint32_t tables = get_write_ptr(tables_cb);
    const uint32_t scratch = get_write_ptr(parser_cb);
    const uint32_t filters = get_write_ptr(filters_cb);
    const uint32_t ev_buf = get_write_ptr(event_cb);
    const uint32_t dir_buf = get_write_ptr(dir_cb);

    for (uint32_t i = 0; i < input_pages; ++i)
        noc_async_read_page(i, packet, input + i * page_bytes);
    for (uint32_t i = 0; i < rom_pages; ++i)
        noc_async_read_page(i, rom, tables + i * page_bytes);
    if (frame_index > 0) {
        for (uint32_t i = 0; i < state_data_pages; ++i)
            noc_async_read_page(i, state_dram, scratch + i * page_bytes);
    }
    if (!av1_wait::reads_done(budget)) return fail_out(AV1_TIMEOUT);

    auto* parser = reinterpret_cast<Av1Parser*>(scratch);
    auto* tile = reinterpret_cast<Av1TileState*>(scratch + sizeof(Av1Parser));
    if (frame_index == 0) {
        av1_parser_init(parser);
        av1_zero(tile->reference_valid, sizeof(tile->reference_valid));
        av1_zero(tile->ref_rows, sizeof(tile->ref_rows));
        av1_zero(tile->ref_cols, sizeof(tile->ref_cols));
        av1_zero(tile->ref_hints, sizeof(tile->ref_hints));
    }
    parser->finish_frame = av1_finish_tiles;
    tile->tables = reinterpret_cast<const Av1Tables*>(tables);
    tile->mode_defaults = reinterpret_cast<const Av1ModeCdf*>(tables + sizeof(Av1Tables));
    tile->coeff_defaults = reinterpret_cast<const Av1CoeffDefaults*>(
        tables + sizeof(Av1Tables) + sizeof(Av1ModeCdf));
    tile->observe_mode = nullptr;
    tile->observe_tx = nullptr;
    tile->filters = reinterpret_cast<Av1FilterFrame*>(filters);
    av1_zero(tile->filters, filter_pages * page_bytes);
    av1_zero(reinterpret_cast<void*>(dir_buf), 2 * page_bytes);

    auto* dir0 = reinterpret_cast<Av1SbDirPage0*>(dir_buf);
    auto* dir1 = reinterpret_cast<Av1SbDirEntry*>(dir_buf + page_bytes);

    EventStream ev = {
        events_addr, ev_buf, event_max_pages, budget, 0, 0, 0, 0, dir0, dir1, -1,
        TensorAccessor(TensorAccessorArgs<events_arg>(), events_addr, page_bytes)
    };
    tile->recon_context = &ev;
    tile->reconstruct = submit;

    const uint32_t stack_top = scratch + state_pages * page_bytes;
    auto* stack = reinterpret_cast<volatile uint32_t*>(stack_top - stack_bytes);
    for (uint32_t i = 0; i < stack_bytes / 4; ++i) stack[i] = stack_pattern;

    uint32_t length = *reinterpret_cast<const uint32_t*>(input);
    Work work = {parser, tile, reinterpret_cast<const uint8_t*>(input + 4), length, AV1_TRUNCATED,
                 0, 0, {}};
    if (length <= input_pages * page_bytes - 4) av1_inter_parse_on_stack(&work, stack_top);
    uint32_t status = work.status;
    if (status == AV1_OK) status = submit(&ev, AV1_RECON_END, nullptr, nullptr);
    if (status == AV1_OK) status = ev.flush();
    uint32_t untouched = 0;
    while (untouched < stack_bytes / 4 && stack[untouched] == stack_pattern) ++untouched;
    if (status == AV1_OK && !untouched) status = AV1_CAPACITY;

    const Av1Frame& f = parser->frame;
    if (status == AV1_OK) {
        dir0->magic = signature;
        dir0->total_sbs = dir0->sb_rows * dir0->sb_cols;
        dir0->intrabc = f.intrabc;
        av1_wait::fence();
        noc_async_write_page(0, sb_dir_dram, dir_buf);
        noc_async_write_page(1, sb_dir_dram, dir_buf + page_bytes);
        if (!f.existing) {
            tile->filters->frame = f;
            tile->filters->monochrome = parser->seq.monochrome;
            tile->filters->cdef = parser->seq.cdef && !f.coded_lossless && !f.intrabc;
            tile->filters->identity_matrix = parser->seq.identity_matrix;
            av1_wait::fence();
            for (uint32_t i = 0; i < filter_pages; ++i)
                noc_async_write_page(i, filters_dram, filters + i * page_bytes);
        }
        for (uint32_t i = 0; i < state_data_pages; ++i)
            noc_async_write_page(i, state_dram, scratch + i * page_bytes);
        if (!av1_wait::writes_done(budget)) return fail_out(AV1_TIMEOUT);
    }

    auto* out = reinterpret_cast<uint32_t*>(ev_buf);
    for (uint32_t i = 0; i < page_words; ++i) out[i] = 0;
    out[0] = signature;
    out[1] = status;
    out[2] = work.frames;
    out[3] = f.upscaled_width;
    out[4] = f.height;
    out[5] = f.existing;
    out[6] = f.existing_index;
    out[7] = f.refresh;
    out[8] = f.show;
    out[9] = work.frame.type;
    out[10] = work.cycles;
    out[11] = (input_pages + rom_pages + state_pages + filter_pages + 4) * page_bytes;
    out[12] = stack_bytes - 4 * untouched;
    out[13] = ev.total_words;
    out[14] = ev.page_idx;
    out[15] = parser->seq.monochrome;
    out[16] = work.frame.transforms;
    out[17] = work.frame.symbols;
    out[18] = dir0->sb_rows;
    out[19] = dir0->sb_cols;
    out[20] = f.intrabc;
    out[21] = dir0->num_tiles;
    out[22] = ev.ref_used_mask | (f.existing ? (1u << f.existing_index) : 0u);
    av1_wait::fence();
    noc_async_write_page(0, header_dram, ev_buf);
    if (!av1_wait::writes_done(budget)) fail_out(AV1_TIMEOUT);
}
