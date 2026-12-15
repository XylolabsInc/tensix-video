// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

union EventHeader { Av1ReconBlock block; Av1ReconInter inter; Av1ReconPalette palette; Av1ReconTx tx; };
struct Reconstruction {
    Av1IntraState codec;
    Av1RefPic refs[8];
    EventHeader header;
    uint32_t payload[1024];
};
static Av1Status replay(Reconstruction& work, const Superblock& sb) {
    unsigned pos = sb.first;
    Samples stream{store::arg(store::events)};
    while (pos < sb.end) {
        uint32_t meta[3];
        if (sb.end - pos < sizeof(meta)) return AV1_INVALID;
        store::load(meta, stream + pos, sizeof(meta)); pos += sizeof(meta);
        if (store::cache().error) return Av1Status(store::cache().error);
        unsigned h = meta[1], n = meta[2];
        unsigned header_bytes = (h + 3) & ~3u, payload_bytes = (n + 3) & ~3u;
        if (h > sizeof(work.header) || n > sizeof(work.payload) ||
            header_bytes + payload_bytes > sb.end - pos) return AV1_INVALID;
        av1_zero(&work.header, sizeof(work.header));
        store::load(&work.header, stream + pos, h);
        pos += header_bytes;
        if (n) store::load(work.payload, stream + pos, n);
        pos += payload_bytes;
        if (store::cache().error) return Av1Status(store::cache().error);
        switch (meta[0]) {
        case AV1_RECON_BLOCK: av1_intra_block(&work.codec, &work.header.block); break;
        case AV1_RECON_INTER:
            if (!av1_inter_reconstruct(&work.codec, &work.header.inter)) return AV1_INVALID;
            break;
        case AV1_RECON_PALETTE: {
            const auto& palette = work.header.palette;
            if (palette.chroma >= 2 || uint64_t(palette.width) * palette.height > n) return AV1_INVALID;
            av1_intra_palette(&work.codec, &palette, reinterpret_cast<uint8_t*>(work.payload));
            break;
        }
        case AV1_RECON_TX:
            if (!av1_intra_reconstruct(&work.codec, &work.header.tx, n ? work.payload : nullptr)) return AV1_INVALID;
            break;
        default: return AV1_INVALID;
        }
        if (store::cache().error) return Av1Status(store::cache().error);
    }
    return AV1_OK;
}

extern "C" unsigned av1_stage() {
    using namespace store;
    static_assert(sizeof(Reconstruction) <= 24 * page);
    auto& f = frame_state();
    if (f.picture.frame.existing) {
        const auto& slot = f.slots[f.picture.frame.existing_index];
        if (!slot.width) return AV1_INVALID;
        f.stride = slot.stride; f.rows = slot.rows;
        return AV1_OK;
    }
    auto& w = *reinterpret_cast<Reconstruction*>(get_write_ptr(0));
    av1_zero(&w, sizeof(w));
    w.codec.refs = w.refs;
    for (unsigned i = 0; i < 8; ++i) {
        const PictureSlot& slot = f.slots[i];
        if (!slot.width || !f.picture.ref[i].valid) continue;
        unsigned luma = slot.stride * slot.rows;
        Samples base{arg(references) + slot.physical * arg(slot_bytes)};
        w.refs[i] = {{base, base + luma, base + luma + luma / 4},
                     slot.width, slot.height, slot.stride, 1};
    }
    unsigned cells = arg(max_cells);
    w.codec.modes[0] = {arg(recon_modes)};
    w.codec.modes[1] = {arg(recon_modes) + cells};
    auto& frame = f.picture.frame;
    f.stride = (frame.mi_cols * 4u + 63) & ~63u;
    f.rows = (frame.mi_rows * 4u + 63) & ~63u;
    unsigned bytes = f.stride * f.rows * (f.picture.seq.monochrome ? 2 : 3) / 2;
    if (bytes > arg(slot_bytes)) return AV1_CAPACITY;
    Pixels picture{arg(current)};
    zero(picture, bytes);
    zero(w.codec.modes[0], frame.mi_cols * frame.mi_rows);
    zero(w.codec.modes[1], frame.mi_cols * frame.mi_rows);
    unsigned last = UINT32_MAX;
    for (unsigned i = 0; i < f.superblocks; ++i) {
        Superblock sb = item<Superblock,16>(sb_directory, i, false);
        if (sb.tile >= f.tiles || sb.first > sb.end || sb.end > f.bytes) return AV1_INVALID;
        if (sb.tile != last) {
            Av1ReconTile t = item<Av1ReconTile,64>(tile_directory, sb.tile, false);
            if (t.sb_size != 16 && t.sb_size != 32) return AV1_INVALID;
            av1_intra_tile(&w.codec, &t, picture);
            last = sb.tile;
        }
        auto result = replay(w, sb);
        if (result) return result;
    }
    return AV1_OK;
}

