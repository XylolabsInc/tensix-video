// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

struct EventWriter {
    FrameState& frame;
    unsigned tile;
    Av1Status append(const void *p, unsigned n) {
        unsigned limit = store::arg(store::event_bytes);
        unsigned padded = (n + 3) & ~3u;
        if (frame.bytes > limit || padded > limit - frame.bytes) return AV1_CAPACITY;
        store::save(Pixels{store::arg(store::events) + frame.bytes}, p, n);
        frame.bytes += padded;
        return AV1_OK;
    }
};
static Av1Status emit_record(void *context, Av1ReconEvent kind, const void *header, const void *data) {
    auto& writer = *static_cast<EventWriter*>(context);
    auto& f = writer.frame;
    if (kind == AV1_RECON_TILE) {
        store::item<Av1ReconTile,64>(store::tile_directory, writer.tile, true) =
            *static_cast<const Av1ReconTile*>(header);
        return AV1_OK;
    }
    if (kind == AV1_RECON_SB || kind == AV1_RECON_END) {
        if (f.superblocks) store::item<Superblock,16>(store::sb_directory, f.superblocks - 1, true).end = f.bytes;
        if (kind == AV1_RECON_END) return AV1_OK;
        if (f.superblocks == store::arg(store::max_sbs)) return AV1_CAPACITY;
        store::item<Superblock,16>(store::sb_directory, f.superblocks++, true) = {f.bytes, f.bytes, writer.tile};
        return AV1_OK;
    }
    unsigned size, payload = 0;
    switch (kind) {
    case AV1_RECON_BLOCK: size = sizeof(Av1ReconBlock); break;
    case AV1_RECON_INTER: {
        const auto& r = *static_cast<const Av1ReconInter*>(header);
        size = r.sub_chroma || r.obmc_above_n || r.obmc_left_n || r.use_warp[0] || r.use_warp[1]
             ? sizeof(r) : offsetof(Av1ReconInter, warp_params);
        break;
    }
    case AV1_RECON_PALETTE: {
        const auto& r = *static_cast<const Av1ReconPalette*>(header);
        size = sizeof(r); payload = r.width * r.height;
        break;
    }
    case AV1_RECON_TX:
        size = sizeof(Av1ReconTx);
        payload = data ? 4 * static_cast<const Av1ReconTx*>(header)->nnz : 0;
        break;
    default: return AV1_INVALID;
    }
    unsigned length[3] = {unsigned(kind), size, payload};
    auto status = writer.append(length, sizeof(length));
    if (!status) status = writer.append(header, size);
    if (!status && payload) status = writer.append(data, payload);
    return status;
}

extern "C" unsigned av1_stage() {
    using namespace store;
    static_assert(sizeof(Av1TileState) <= 96 * page);
    auto& state = frame_state();
    auto *tiles = reinterpret_cast<Av1TileState*>(get_write_ptr(0));
    if (!arg(frame_index)) av1_zero(tiles, sizeof(*tiles));
    else load(tiles, Samples{arg(entropy)}, sizeof(*tiles));
    const unsigned table_addr = get_write_ptr(2);
    for (unsigned p = 0; p < arg(rom_pages); ++p)
        noc_async_read_page(p, rom(), table_addr + p * page);
    if (!av1_wait::reads_done(arg(wait_budget))) return AV1_TIMEOUT;
    tiles->tables = reinterpret_cast<const Av1Tables*>(table_addr);
    tiles->mode_defaults = reinterpret_cast<const Av1ModeCdf*>(tiles->tables + 1);
    tiles->coeff_defaults = reinterpret_cast<const Av1CoeffDefaults*>(tiles->mode_defaults + 1);
    Av1FilterFrame filters;
    tiles->filters = &filters;
    EventWriter writer{state, 0};
    tiles->reconstruct = emit_record;
    tiles->recon_context = &writer;
    state.result.blocks = state.result.transforms = state.result.symbols = 0;
    for (unsigned i = 0; i < state.tiles; ++i) {
        TileSpan span = item<TileSpan,64>(tile_directory, i, false);
        writer.tile = i;
        auto result = av1_decode_tile(tiles, &state.picture, i, Input{span.offset}, span.bytes, &state.result);
        if (result) return result;
        if (cache().error) return cache().error;
    }
    auto result = emit_record(&writer, AV1_RECON_END, nullptr, nullptr);
    if (!result) result = av1_finish_tiles(tiles, &state.picture);
    if (!result) save(Pixels{arg(entropy)}, tiles, sizeof(*tiles));
    return result;
}

