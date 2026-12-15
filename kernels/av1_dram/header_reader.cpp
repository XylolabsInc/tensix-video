// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

static Av1Status remember_tile(void*, const Av1Parser*, unsigned index, Input data,
                               size_t bytes, Av1FrameResult*) {
    auto& f = frame_state();
    if (index != f.tiles || index >= store::arg(store::max_sbs)) return AV1_CAPACITY;
    store::item<TileSpan,64>(store::tile_directory, index, true) = {data.offset, bytes};
    ++f.tiles;
    return AV1_OK;
}

static Av1Status snapshot(void*, const Av1Parser *p) {
    auto& state = frame_state();
    const auto& f = p->frame;
    if (!f.width || !f.height || f.upscaled_width > store::arg(store::max_width) ||
        f.width > store::arg(store::max_width) || f.height > store::arg(store::max_height))
        return AV1_CAPACITY;
    if (f.width != f.upscaled_width) return AV1_UNSUPPORTED;
    state.picture = *p; // Tile syntax sees the reference map before refresh_frame_flags.
    state.coded_spatial = p->spatial_id;
    state.selected = f.show;
    return AV1_OK;
}

extern "C" unsigned av1_stage() {
    auto& state = frame_state();
    state.tiles = state.superblocks = state.bytes = 0;
    state.live.finish_frame = snapshot;
    Av1Result result = {};
    result.frame = &state.result;
    result.capacity = 1;
    Av1Status s = av1_parse(&state.live, Input{4}, store::arg(store::packet_bytes),
                            remember_tile, nullptr, &result);
    state.skipped = !result.frames;
    if (state.skipped) { state.selected = 0; state.stride = state.rows = 0; }
    return s;
}

