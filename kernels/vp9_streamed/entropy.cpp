// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"
#pragma GCC optimize("Os")
// VP9_PARSER_SOURCE
// VP9_GRID_SOURCE

static_assert(INPUT_RING_PAGES == 2 * INPUT_SLOT_PAGES);
static_assert(sizeof(Vp9Tile) == 64);

extern "C" __attribute__((used,externally_visible)) void send_record(FrameWork* w) {
    if (timeout_site) return;
    Entropy& e=w->entropy;
    Record& r=e.outgoing;
    auto& t=w->et;
    unsigned begin=tick(), waits=t.waits;
    unsigned workers=get_arg_val<uint32_t>(12);
    unsigned cols=w->entropy_cols;
    unsigned owner=sb_owner(e.sb_y,e.col,cols,workers);
    uint32_t seq=++e.sent_seq[owner];
    unsigned k=(seq-1)&(REC_RING_SLOTS-1);
    uint32_t tag=(e.epoch<<12)|seq;
    if (seq>REC_RING_SLOTS) {
        uint32_t need=(e.epoch<<12)|(seq-REC_RING_SLOTS);
        if (!wait_word(&w->rec_free[owner][k],need,t.waits,REC_CREDIT)) return;
    }
    Record* dst=ring_slot(w,k);
    put(owner,&r,dst,offsetof(Record,motion)+r.motions*sizeof(Vp9Block));
    put(owner,r.blocks,dst->blocks,r.used*sizeof(Transform));
    put(owner,r.tokens,dst->tokens,r.samples*sizeof(int16_t));
    if (!wait_writes(t.waits,NOC_WRITE_DRAIN)) return;
    notify_word(owner,&w->rec_ready[k],tag);
    t.transfer+=tick()-begin-(t.waits-waits);
}

extern "C" __attribute__((used,externally_visible))
uint32_t vp9_input_fetch(void* user, uint32_t offset, uint32_t limit, const uint8_t** ptr);

// Double-buffered 2x4 KiB L1 ring over one coded frame in DRAM.
struct InputStream {
    Vp9Input api;
    uint8_t* ring;
    uint32_t dram_addr, frame_pages;
    uint32_t* waits;
    GridSite site;
    uint32_t slot_lo[2], slot_hi[2];
    uint32_t pending, prefetch_slot;

    void init(uint8_t* base, uint32_t frame_bytes, uint32_t* wait_ticks, GridSite read_site) {
        api={vp9_input_fetch,this};
        ring=base;
        dram_addr=get_arg_val<uint32_t>(0);
        frame_pages=(frame_bytes+uint32_t(PAGE)-1)/uint32_t(PAGE);
        waits=wait_ticks;
        site=read_site;
        slot_lo[0]=slot_hi[0]=0;
        slot_lo[1]=slot_hi[1]=0;
        pending=0;
        prefetch_slot=0;
    }

    void issue(unsigned s, uint32_t first_page, uint32_t count) {
        const auto in=TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(1)>(),dram_addr,PAGE);
        uint32_t dst=addr(ring+s*uint32_t(INPUT_SLOT_PAGES*PAGE));
        for (uint32_t i=0; i<count; ++i)
            noc_async_read_page(first_page+i,in,dst+i*uint32_t(PAGE));
        slot_lo[s]=first_page;
        slot_hi[s]=first_page+count;
    }

    bool drain(GridSite drain_site) {
        if (!pending) return !timeout_site;
        pending=0;
        if (!wait_reads(*waits,drain_site)) {
            slot_lo[prefetch_slot]=slot_hi[prefetch_slot]=0;
            return false;
        }
        return true;
    }

    void maybe_prefetch(unsigned active, uint32_t next_page, uint32_t end_page) {
        if (pending || next_page>=end_page || next_page>=frame_pages) return;
        unsigned other=active^1u;
        if (next_page>=slot_lo[other] && next_page<slot_hi[other]) return;
        uint32_t last=end_page<frame_pages ? end_page : frame_pages;
        uint32_t count=last-next_page;
        if (count>uint32_t(INPUT_SLOT_PAGES)) count=INPUT_SLOT_PAGES;
        issue(other,next_page,count);
        pending=1;
        prefetch_slot=other;
    }

    uint32_t fetch(uint32_t offset, uint32_t limit, const uint8_t** ptr) {
        if (timeout_site || offset>=limit) return 0;
        uint32_t page=offset/uint32_t(PAGE);
        if (page>=frame_pages) return 0;
        uint32_t end_page=(limit+uint32_t(PAGE)-1)/uint32_t(PAGE);
        if (end_page>frame_pages) end_page=frame_pages;

        for (unsigned s=0; s<2; ++s) {
            if (pending && s==prefetch_slot) continue;
            if (page>=slot_lo[s] && page<slot_hi[s]) {
                uint32_t avail=slot_hi[s]*uint32_t(PAGE)-offset;
                if (avail>limit-offset) avail=limit-offset;
                *ptr=ring+s*uint32_t(INPUT_SLOT_PAGES*PAGE)+(offset-slot_lo[s]*uint32_t(PAGE));
                maybe_prefetch(s,slot_hi[s],end_page);
                return avail;
            }
        }

        if (pending) {
            unsigned s=prefetch_slot;
            if (!drain(site)) return 0;
            if (page>=slot_lo[s] && page<slot_hi[s]) {
                uint32_t avail=slot_hi[s]*uint32_t(PAGE)-offset;
                if (avail>limit-offset) avail=limit-offset;
                *ptr=ring+s*uint32_t(INPUT_SLOT_PAGES*PAGE)+(offset-slot_lo[s]*uint32_t(PAGE));
                maybe_prefetch(s,slot_hi[s],end_page);
                return avail;
            }
        }

        unsigned s=(slot_lo[0]<slot_hi[0] && page>=slot_hi[0]) ? 1u : 0u;
        uint32_t count=end_page-page;
        if (count>uint32_t(INPUT_SLOT_PAGES)) count=INPUT_SLOT_PAGES;
        issue(s,page,count);
        if (!wait_reads(*waits,site)) {
            slot_lo[s]=slot_hi[s]=0;
            return 0;
        }
        uint32_t avail=slot_hi[s]*uint32_t(PAGE)-offset;
        if (avail>limit-offset) avail=limit-offset;
        *ptr=ring+s*uint32_t(INPUT_SLOT_PAGES*PAGE)+(offset-slot_lo[s]*uint32_t(PAGE));
        maybe_prefetch(s,slot_hi[s],end_page);
        return avail;
    }
};

extern "C" __attribute__((used,externally_visible))
uint32_t vp9_input_fetch(void* user, uint32_t offset, uint32_t limit, const uint8_t** ptr) {
    return reinterpret_cast<InputStream*>(user)->fetch(offset,limit,ptr);
}

extern "C" __attribute__((used,externally_visible))
void vp9_motion_load(void* user, Vp9* s, uint32_t sb_id);
extern "C" __attribute__((used,externally_visible))
void vp9_motion_store(void* user, Vp9* s, uint32_t sb_id);

static __attribute__((noinline)) void put_words(uint32_t* dst, const uint32_t* src, unsigned n) {
    for (unsigned i=0; i<n; ++i) dst[i]=src[i];
}

struct MotionStream {
    Vp9MotionIO api;
    InputStream* input;
    uint8_t* stage;
    uint32_t dram_addr, sb_count;
    uint32_t* waits;

    void init(InputStream* in, uint8_t* stage_page, uint32_t* wait_ticks) {
        api={vp9_motion_load,vp9_motion_store,this};
        input=in;
        stage=stage_page;
        dram_addr=get_arg_val<uint32_t>(6);
        sb_count=get_arg_val<uint32_t>(10);
        waits=wait_ticks;
    }

    __attribute__((noinline)) bool read_page(uint32_t page, void* dst, unsigned bytes) {
        const auto ms=TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(6)>(),dram_addr,PAGE);
        noc_async_read_page(page,ms,addr(stage));
        if (!wait_reads(*waits,MOTION_READ)) return false;
        put_words(reinterpret_cast<uint32_t*>(dst),reinterpret_cast<const uint32_t*>(stage),bytes/4);
        return true;
    }

    __attribute__((noinline)) void write_page(uint32_t page, const void* src, unsigned bytes) {
        const auto ms=TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(6)>(),dram_addr,PAGE);
        put_words(reinterpret_cast<uint32_t*>(stage),reinterpret_cast<const uint32_t*>(src),bytes/4);
        asm volatile("fence" ::: "memory");
        noc_async_write_page(page,ms,addr(stage));
        sent(*waits);
    }

    void load(Vp9* s, uint32_t sb_id) {
        if (timeout_site) return;
        const auto& f=s->frame;
        bool need_mv=f.use_prev_mvs!=0;
        bool need_seg=f.seg_enabled && !f.intra && !(f.seg_update_map && !f.seg_temporal) &&
                      !s->reset_segment && !s->seg_cleared;
        if (!need_mv && !need_seg) return;
        if (!input->drain(INPUT_DRAIN)) return;
        if (need_mv && !read_page(s->motion_bank*sb_count+sb_id,s->prev_motion_sb,sizeof(s->prev_motion_sb))) return;
        if (need_seg) read_page((2u+s->seg_bank)*sb_count+sb_id,s->prev_seg_sb,sizeof(s->prev_seg_sb));
    }

    void store(Vp9* s, uint32_t sb_id) {
        if (timeout_site) return;
        const auto& f=s->frame;
        if (!f.intra && f.show)
            write_page((s->motion_bank^1u)*sb_count+sb_id,s->cur_motion_sb,sizeof(s->cur_motion_sb));
        if (f.seg_enabled && f.seg_update_map)
            write_page((2u+(s->seg_bank^1u))*sb_count+sb_id,s->cur_seg_sb,sizeof(s->cur_seg_sb));
    }
};

extern "C" __attribute__((used,externally_visible))
void vp9_motion_load(void* user, Vp9* s, uint32_t sb_id) {
    reinterpret_cast<MotionStream*>(user)->load(s,sb_id);
}
extern "C" __attribute__((used,externally_visible))
void vp9_motion_store(void* user, Vp9* s, uint32_t sb_id) {
    reinterpret_cast<MotionStream*>(user)->store(s,sb_id);
}

static void pack_share(HeaderShare& dst, const Vp9& s) {
    dst.frame=s.frame;
    dst.probs=s.probs;
    dst.pending_params=s.pending_params;
    dst.tile_count=s.tile_count;
    for (unsigned i=0; i<s.tile_count; ++i) dst.tiles[i]=s.tiles[i];
    dst.prev_width=s.prev_width;
    dst.prev_height=s.prev_height;
    dst.prev_key=s.prev_key;
    dst.prev_intra=s.prev_intra;
    dst.prev_show=s.prev_show;
    dst.motion_bank=s.motion_bank;
    dst.seg_bank=s.seg_bank;
    dst.reset_segment=s.reset_segment;
    dst.seg_cleared=s.seg_cleared;
}

static void unpack_share(Vp9& s, const HeaderShare& src, unsigned col) {
    s.active=1;
    s.frame=src.frame;
    s.probs=src.probs;
    s.pending_params=src.pending_params;
    s.tile_count=src.tile_count;
    for (unsigned i=0; i<src.tile_count; ++i) s.tiles[i]=src.tiles[i];
    s.prev_width=src.prev_width;
    s.prev_height=src.prev_height;
    s.prev_key=src.prev_key;
    s.prev_intra=src.prev_intra;
    s.prev_show=src.prev_show;
    s.motion_bank=src.motion_bank;
    s.seg_bank=src.seg_bank;
    s.reset_segment=src.reset_segment;
    s.seg_cleared=src.seg_cleared;
    auto* cwords=reinterpret_cast<uint32_t*>(&s.counts);
    for (unsigned i=0; i<sizeof(s.counts)/4; ++i) cwords[i]=0;
    unsigned pad=(s.tiles[col].col_end-s.tiles[col].col_start+7u)&~7u;
    for (unsigned i=0; i<pad; ++i) { s.above_partition[i]=0; s.above_seg[i]=0; }
    for (unsigned p=0; p<3; ++p) {
        unsigned scale=p ? 1u : 2u;
        for (unsigned i=0; i<pad*scale; ++i) s.above_nonzero[p][i]=0;
    }
}

static void merge_counts(FrameWork* w, uint8_t* scratch, unsigned peer, uint32_t& waits) {
    constexpr unsigned total=sizeof(Vp9Counts);
    constexpr unsigned chunk=INPUT_SLOT_PAGES*PAGE;
    uint64_t src_base=remote(peer,&w->entropy.parser.counts);
    auto* dst=reinterpret_cast<uint32_t*>(&w->entropy.parser.counts);
    for (unsigned off=0; off<total; off+=chunk) {
        unsigned n=total-off<chunk ? total-off : chunk;
        noc_async_read(src_base+off,addr(scratch),n);
        if (!wait_reads(waits,INPUT_DRAIN)) return;
        const auto* src=reinterpret_cast<const uint32_t*>(scratch);
        unsigned base_w=off/4, nw=n/4;
        for (unsigned i=0; i<nw; ++i) dst[base_w+i]+=src[i];
    }
}

static uint32_t frame_wait_unit(const Picture& picture, uint32_t base) {
    const auto& f = picture.frame;
    if (picture.status || f.intra || f.existing) return base;
    const auto& current = f.picture;
    for (unsigned slot : f.ref_slot) {
        const auto& ref = picture.refs[slot];
        // A fractional Q4 step can require a different filter phase at each sample.
        if ((ref.width != current.width && ((16 * ref.width / current.width) & 15)) ||
            (ref.height != current.height && ((16 * ref.height / current.height) & 15)))
            return base > UINT32_MAX / 16 ? UINT32_MAX / 4 : 4 * base;
    }
    return base;
}

static uint32_t parse_frame(FrameWork* w, uint8_t* input, unsigned epoch, unsigned bytes) {
    unsigned rank=get_arg_val<uint32_t>(13);
    unsigned parsers=get_arg_val<uint32_t>(16);
    unsigned workers=get_arg_val<uint32_t>(12);
    auto& e=w->entropy;
    auto& s=e.parser;
    auto& t=w->et;
    auto& meta=w->picture;
    t={};
    t.begin=tick();
    if (!workers || workers>MAX_GRID_CORES || parsers>workers) {
        meta.status=VP9_CAPACITY;
        return VP9_CAPACITY;
    }
    e.epoch=epoch;
    e.col=rank;
    for (unsigned i=0; i<workers; ++i) e.sent_seq[i]=0;
    uint8_t* motion_stage=input+INPUT_RING_PAGES*PAGE;
    InputStream stream={};
    MotionStream mstream={};
    unsigned count=0, cols=0;

    if (!rank) {
        if (epoch==1) vp9_init(&s);
        stream.init(input,bytes,&t.waits,INPUT_HEADER);
        s.input=&stream.api;
        unsigned start=tick(), waits=t.waits;
        meta.status=vp9_begin_frame(&s,nullptr,bytes,nullptr,nullptr);
        bool drained=stream.drain(INPUT_DRAIN);
        s.input=nullptr;
        if (!drained) return 0;
        meta.frame=s.frame;
        for (unsigned i=0; i<8; ++i) meta.refs[i]=s.refs[i];
        meta.columns=(s.frame.picture.width+63)>>6;
        meta.rows=(s.frame.picture.height+63)>>6;
        cols=1u<<s.frame.tile_cols_log2;
        count=meta.status ? 0 : s.tile_count;
        unsigned out_w=s.frame.picture.width, out_h=s.frame.picture.height;
        unsigned packed_bytes=out_w*out_h+2u*((out_w+1u)>>1)*((out_h+1u)>>1);
        unsigned packed_pages=(packed_bytes+PAGE-1u)/PAGE;
        if (cols>parsers || cols>workers ||
            meta.columns>get_arg_val<uint32_t>(17) ||
            meta.columns*meta.rows*SB_TILE_PAGES>get_arg_val<uint32_t>(9) ||
            packed_pages>get_arg_val<uint32_t>(15)) {
            meta.status=VP9_CAPACITY;
            count=0;
        }
        meta.tile_cols=cols;
        meta.wait_unit=frame_wait_unit(meta,picture_wait_unit);
        picture_wait_unit=meta.wait_unit;
        for (unsigned c=0; c<cols && c<count; ++c) {
            meta.tc_lo[c]=s.tiles[c].col_start>>3;
            meta.tc_hi[c]=(s.tiles[c].col_end+7)>>3;
            unsigned base, group;
            col_group(c,cols,workers,base,group);
            if ((meta.tc_hi[c]-meta.tc_lo[c])*(group==1 ? 2u : 1u)>get_arg_val<uint32_t>(11))
                meta.status=VP9_CAPACITY;
        }
        if (meta.status) count=0;
        w->tile_count=count;
        w->entropy_cols=cols;
        t.bools=s.header_bools;
        t.header=tick()-start-(t.waits-waits);
        // Publish Picture early so workers begin consuming streamed Records immediately.
        for (unsigned i=1; i<workers; ++i) put(i,&meta,&meta,sizeof(meta));
        if (count>0 && cols>1) pack_share(w->share,s);
        for (unsigned i=1; i<parsers; ++i) {
            put(i,&w->tile_count,&w->tile_count,4);
            put(i,&w->entropy_cols,&w->entropy_cols,4);
            if (count>0 && i<cols) put(i,&w->share,&w->share,sizeof(HeaderShare));
        }
        if (!wait_writes(t.waits,NOC_WRITE_DRAIN)) return 0;
        for (unsigned i=0; i<workers; ++i) notify_word(i,&w->ready,epoch);
        for (unsigned i=1; i<parsers; ++i) notify_word(i,&w->launch,epoch);
        sent(t.waits);
    } else {
        uint32_t admission=0;
        if (!wait_word(&w->launch,epoch,admission,TILE_LAUNCH)) return 0;
        picture_wait_unit=meta.wait_unit;
        count=w->tile_count;
        cols=w->entropy_cols;
        if (!count || rank>=cols) return 0;
        t.begin=tick();
        unpack_share(s,w->share,rank);
        stream.init(input,bytes,&t.waits,INPUT_TILE);
    }

    if (count>0 && rank<cols) {
        stream.site=INPUT_TILE;
        mstream.init(&stream,motion_stage,&t.waits);
        s.input=&stream.api;
        s.motion_io=&mstream.api;
        unsigned before_wait=t.waits, before_transfer=t.transfer;
        unsigned begin=tick();
        for (unsigned idx=rank; idx<count && !timeout_site; idx+=cols) {
            record_tile(w,idx);
            t.bools+=s.tiles[idx].bools;
            ++t.tiles;
        }
        stream.drain(INPUT_DRAIN);
        s.input=nullptr;
        s.motion_io=nullptr;
        if (timeout_site) return 0;
        t.tile=tick()-begin-(t.waits-before_wait)-(t.transfer-before_transfer);
        if (rank) {
            for (unsigned idx=rank; idx<count; idx+=cols)
                put(0,&s.tiles[idx],&s.tiles[idx],sizeof(Vp9Tile));
            if (!wait_writes(t.waits,NOC_WRITE_DRAIN)) return 0;
            t.end=tick();
            asm volatile("fence" ::: "memory");
            notify_word(0,&w->column_done[rank],epoch);
            sent(t.waits);
        }
    }

    uint32_t end_status=meta.status;
    if (!rank) {
        for (unsigned col=1; col<cols && count>0; ++col) {
            if (!wait_word(&w->column_done[col],epoch,t.waits,TILE_COLUMN)) return 0;
            if (!s.frame.parallel && !s.frame.error_resilient)
                merge_counts(w,input,col,t.waits);
            if (timeout_site) return 0;
        }
        unsigned begin=tick();
        if (!end_status) end_status=vp9_end_frame(&s);
        t.adapt=tick()-begin;
        t.end=tick();
    }
    return end_status;
}

static uint32_t writer_status;

extern "C" __attribute__((used,noinline)) void entropy_stream(FrameWork* w, uint8_t* input) {
    attach_tables(w);
    unsigned rank=get_arg_val<uint32_t>(13), parsers=get_arg_val<uint32_t>(16);
    if (rank>=parsers) return;
    writer_status=parse_frame(w,input,get_arg_val<uint32_t>(7),get_arg_val<uint32_t>(8));
}

__attribute__((naked,noinline)) static void on_stack(FrameWork*,uint8_t*,uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a2\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, entropy_stream\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

void kernel_main() {
    start_deadline();
    init_peer_noc(get_arg_val<uint32_t>(12), get_arg_val<uint32_t>(14));
    writer_status=0;
    constexpr unsigned data_pages=INPUT_RING_PAGES+INPUT_STAGE_PAGES;
    cb_reserve_back(6,data_pages+STACK_BYTES/PAGE);
    auto base=get_write_ptr(6);
    on_stack(reinterpret_cast<FrameWork*>(get_arg_val<uint32_t>(4)),
             reinterpret_cast<uint8_t*>(base),base+data_pages*PAGE+STACK_BYTES);
    uint32_t drain_waits=0;
    if (!timeout_site) wait_reads(drain_waits,INPUT_DRAIN);
    else if (timeout_site<INPUT_HEADER) drain_reads_preserving_timeout();
    wait_writes(drain_waits,NOC_WRITE_DRAIN);
    unsigned rank=get_arg_val<uint32_t>(13);
    uint32_t report_addr=base+data_pages*PAGE;
    auto* report=reinterpret_cast<volatile uint32_t*>(report_addr);
    report[0]=timeout_site ? GRID_TIMEOUT_STATUS : writer_status;
    report[1]=rank;
    report[2]=get_arg_val<uint32_t>(7);
    report[3]=timeout_site;
    const auto profile=TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(5)>(),
                                      get_arg_val<uint32_t>(5),PAGE);
    asm volatile("fence" ::: "memory");
    noc_async_write_page(get_arg_val<uint32_t>(12)+rank,profile,report_addr,4*sizeof(uint32_t));
    noc_async_write_barrier();
}
