// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

static bool fence_grid(FrameWork* w, unsigned phase, unsigned epoch) {
    notify_word(0,&w->reached[phase][w->rank],epoch);
    sent(w->rt.waits);
    if (!w->rank) {
        for (unsigned i=0;i<w->workers;++i)
            if (!wait_word(&w->reached[phase][i],epoch,w->rt.waits,FENCE_REACHED)) return false;
        for (unsigned i=0;i<w->workers;++i) notify_word(i,&w->release[phase],epoch);
        sent(w->rt.waits);
    }
    return wait_word(&w->release[phase],epoch,w->rt.waits,FENCE_RELEASE);
}

static inline uint8_t* right_sb_ptr(FrameWork* w, unsigned y, unsigned g_c) {
    return w->right_edge_sb + (g_c==1 ? (y&1)*SB_TILE_PAGES*PAGE : 0);
}
static inline uint8_t* row_sb_ptr(FrameWork* w, unsigned y, unsigned x_rel,
                                  unsigned col_sbs, unsigned g_c) {
    unsigned idx=(g_c==1 ? (y&1)*col_sbs : 0)+x_rel;
    return w->row_buf + idx*ROW_SB_PAGES*PAGE;
}
static inline uint8_t* bot3_ptr(FrameWork* w, unsigned y, unsigned x,
                                unsigned x_lo, unsigned x_hi, unsigned my_col,
                                unsigned tile_cols, unsigned g_c) {
    if (x+1==x_hi && my_col+1<tile_cols)
        return right_sb_ptr(w,y,g_c)+3*PAGE;
    return row_sb_ptr(w,y,x-x_lo,x_hi-x_lo,g_c);
}

static void copy_active_to_sb6(uint8_t* dst6, FrameWork* w) {
    for (unsigned plane=0; plane<3; ++plane) {
        Planes p(w,plane);
        unsigned side=plane ? 32 : 64;
        uint8_t* out=dst6+(plane ? 4*PAGE+(plane-1)*PAGE : 0);
        for (unsigned r=0; r<side; ++r)
            copy_span(out+r*side, p.recon+r*p.stride, side);
    }
}

static __attribute__((noinline)) void load_intra_edges(FrameWork* w, unsigned y, unsigned x, unsigned x_lo, unsigned x_hi) {
    if (y) {
        const uint8_t* base=w->intra_above+((y-1)&1)*smaller(w->max_sb_cols,64u)*INTRA_ROW_BYTES;
        for (unsigned plane=0; plane<3; ++plane) {
            Planes p(w,plane);
            unsigned side=plane ? 32 : 64;
            unsigned off=plane ? 64+(plane-1)*32 : 0;
            uint8_t* top_row=p.recon-p.stride;
            const uint8_t* cur=base+(x-x_lo)*INTRA_ROW_BYTES+off;
            copy_span(top_row,cur,side);
            if (x>x_lo) top_row[-1]=base[(x-x_lo-1)*INTRA_ROW_BYTES+off+side-1];
            if (x+1<x_hi) copy_span(top_row+side,base+(x-x_lo+1)*INTRA_ROW_BYTES+off,4);
        }
    }
    if (x>x_lo) {
        for (unsigned plane=0; plane<3; ++plane) {
            Planes p(w,plane);
            unsigned side=plane ? 32 : 64;
            for (unsigned r=0; r<side; ++r)
                p.recon[r*p.stride-1]=w->intra_left[plane][r];
        }
    }
}

static __attribute__((noinline)) void save_intra_edges(FrameWork* w, unsigned y, unsigned x, unsigned x_lo, unsigned rows,
                             unsigned my_col, unsigned tile_cols) {
    uint8_t bottom[INTRA_ROW_BYTES] __attribute__((aligned(16)));
    for (unsigned plane=0; plane<3; ++plane) {
        Planes p(w,plane);
        unsigned side=plane ? 32 : 64;
        unsigned off=plane ? 64+(plane-1)*32 : 0;
        for (unsigned r=0; r<side; ++r)
            w->intra_left[plane][r]=p.recon[r*p.stride+side-1];
        copy_span(bottom+off,p.recon+(side-1)*p.stride,side);
    }
    if (y+1<rows) {
        unsigned dst_rank=sb_owner(y+1,my_col,tile_cols,w->workers);
        uint8_t* dst=w->intra_above+((y&1)*smaller(w->max_sb_cols,64u)+x-x_lo)*INTRA_ROW_BYTES;
        if (dst_rank==w->rank) copy_span(dst,bottom,INTRA_ROW_BYTES);
        else { put(dst_rank,bottom,dst,INTRA_ROW_BYTES); sent(w->rt.waits); }
    }
}

static __attribute__((noinline)) void save_interior_sb(FrameWork* w, unsigned y, unsigned x,
                                                        unsigned x_lo, unsigned col_sbs,
                                                        unsigned g_c, unsigned rows) {
    if (y+1==rows) {
        flush_sb_pages(w,y,x,w->prev_sb,0,SB_TILE_PAGES);
    } else {
        flush_sb_pages(w,y,x,w->prev_sb,0,3);
        copy_span(row_sb_ptr(w,y,x-x_lo,col_sbs,g_c),w->prev_sb+3*PAGE,ROW_SB_PAGES*PAGE);
    }
    sent(w->rt.waits);
}

static __attribute__((noinline)) void lf_left_halo(FrameWork* w, unsigned y, unsigned x, unsigned x_lo,
                         unsigned my_col, unsigned tile_cols, bool writeback) {
    if (!x) return;
    if (x>x_lo) {
        for (unsigned plane=0; plane<3; ++plane) {
            Planes p(w,plane);
            unsigned side=plane ? 32 : 64;
            uint8_t* sb=w->prev_sb+(plane ? 4*PAGE+(plane-1)*PAGE : 0);
            for (unsigned r=0; r<side; ++r) {
                uint8_t* h=p.recon+r*p.stride-8;
                uint8_t* s=sb+r*side+(side-8);
                if (writeback) copy_span(s,h,8); else copy_span(h,s,8);
            }
        }
        return;
    }
    unsigned left_base, g_left;
    col_group(my_col-1,tile_cols,w->workers,left_base,g_left);
    unsigned peer=left_base+(y%g_left);
    uint8_t* peer_sb=right_sb_ptr(w,y,g_left);
    uint64_t base=remote(peer,peer_sb);
    if (writeback) asm volatile("fence" ::: "memory");
    for (unsigned plane=0; plane<3; ++plane) {
        Planes p(w,plane);
        unsigned side=plane ? 32 : 64;
        unsigned sb_off=plane ? 4*PAGE+(plane-1)*PAGE : 0;
        for (unsigned r=0; r<side; ++r) {
            uint8_t* h=p.recon+r*p.stride-8;
            unsigned off=sb_off+r*side+(side-8);
            if (writeback) noc_async_write(addr(h),base+off,8);
            else read_span(w,base+off,h,8);
        }
    }
    if (writeback) sent(w->rt.waits); else received(w->rt.waits);
}

static __attribute__((noinline)) void lf_above_halo(FrameWork* w, unsigned y, unsigned x, unsigned x_lo, unsigned x_hi,
                          unsigned my_col, unsigned tile_cols, unsigned g_c, bool writeback) {
    if (!y) return;
    unsigned up_owner=sb_owner(y-1,my_col,tile_cols,w->workers);
    uint8_t* up_b3=bot3_ptr(w,y-1,x,x_lo,x_hi,my_col,tile_cols,g_c);
    static const unsigned bot_off[3]={512, PAGE+768, 2*PAGE+768};
    if (up_owner==w->rank) {
        for (unsigned plane=0; plane<3; ++plane) {
            Planes p(w,plane);
            unsigned side=plane ? 32 : 64;
            uint8_t* s=up_b3+bot_off[plane];
            for (unsigned r=0; r<8; ++r) {
                uint8_t* h=p.recon+(int(r)-8)*int(p.stride);
                if (writeback) copy_span(s+r*side,h,side); else copy_span(h,s+r*side,side);
            }
        }
        return;
    }
    uint64_t base=remote(up_owner,up_b3);
    if (writeback) asm volatile("fence" ::: "memory");
    for (unsigned plane=0; plane<3; ++plane) {
        Planes p(w,plane);
        unsigned side=plane ? 32 : 64;
        unsigned off=bot_off[plane];
        for (unsigned r=0; r<8; ++r) {
            uint8_t* h=p.recon+(int(r)-8)*int(p.stride);
            if (writeback) noc_async_write(addr(h),base+off+r*side,side);
            else read_span(w,base+off+r*side,h,side);
        }
    }
    if (writeback) sent(w->rt.waits); else received(w->rt.waits);
}

static bool flush_row_deferred(FrameWork* w, unsigned py, unsigned epoch,
                               unsigned x_lo, unsigned x_hi, unsigned my_col,
                               unsigned tile_cols, unsigned g_c, unsigned rows) {
    uint32_t need=(epoch<<12)|(py+1);
    for (unsigned x=x_lo; x<x_hi; ++x) {
        bool is_cross_right=(x+1==x_hi && my_col+1<tile_cols);
        if (py+1<rows) {
            if (!wait_word(&w->above_lf_done[x],need,w->rt.waits,ABOVE_FLUSH)) return false;
            if (is_cross_right)
                flush_sb_pages(w,py,x,right_sb_ptr(w,py,g_c),0,SB_TILE_PAGES);
            else
                flush_sb_pages(w,py,x,row_sb_ptr(w,py,x-x_lo,x_hi-x_lo,g_c),3,ROW_SB_PAGES);
        } else if (is_cross_right) {
            if (!wait_word(&w->above_lf_done[x],need,w->rt.waits,ABOVE_FLUSH)) return false;
            flush_sb_pages(w,py,x,right_sb_ptr(w,py,g_c),0,SB_TILE_PAGES);
        }
    }
    sent(w->rt.waits);
    return true;
}

extern "C" __attribute__((used,noinline)) void reconstruct_picture(FrameWork* w) {
    unsigned epoch=get_arg_val<uint32_t>(7);
    w->rt={};
    w->rt.begin=tick();
    for (unsigned i=23; i<32; ++i) w->profile_buf[i]=0;
    w->active=&w->picture;
    if (!w->workers || w->workers>MAX_GRID_CORES || w->rank>=w->workers) {
        w->status=VP9_CAPACITY;
        return;
    }
    if (!wait_word(&w->ready,epoch,w->rt.waits,PICTURE_READY)) return;
    w->profile_buf[23]=tick();
    auto& meta=*w->active;
    picture_wait_unit=meta.wait_unit;
    const auto& f=meta.frame;
    w->status=static_cast<Vp9Status>(meta.status);
    if (epoch==1) for (auto& s:w->slots) s=255;
    unsigned cols=meta.columns, rows=meta.rows, tile_cols=meta.tile_cols;
    if (!w->status && cols*rows*SB_TILE_PAGES>w->frame_pages) w->status=VP9_CAPACITY;
    reset_ref_cache(w);

    if (!w->status && !f.existing) {
        unsigned keep=0;
        for (unsigned i=0; i<8; ++i)
            if (w->slots[i]<REF_PHYSICAL_SLOTS) keep|=1u<<w->slots[i];
        w->cur_physical=__builtin_ctz(~keep);

        unsigned my_col=0, base_c=0, g_c=1;
        for (unsigned c=0; c<tile_cols; ++c) {
            unsigned b, g;
            col_group(c,tile_cols,w->workers,b,g);
            if (w->rank>=b && w->rank<b+g) { my_col=c; base_c=b; g_c=g; break; }
        }
        unsigned my_local=w->rank-base_c;
        unsigned x_lo=meta.tc_lo[my_col], x_hi=meta.tc_hi[my_col], col_sbs=x_hi-x_lo;
        uint32_t rec_seq=0;
        int prev_owned_y=-1;

        for (unsigned y=my_local; y<rows; y+=g_c) {
            if (g_c>=2 && prev_owned_y>=0) {
                if (!flush_row_deferred(w,unsigned(prev_owned_y),epoch,x_lo,x_hi,my_col,tile_cols,g_c,rows))
                    return;
            }
            for (unsigned x=x_lo; x<x_hi; ++x) {
                uint32_t seq=++rec_seq;
                unsigned k=(seq-1)&(REC_RING_SLOTS-1);
                uint32_t rec_tag=(epoch<<12)|seq;
                if (!wait_word(&w->rec_ready[k],rec_tag,w->rt.waits,REC_READY)) return;
                w->job=ring_slot(w,k);
                w->sb_x=x; w->sb_y=y;

                // Wavefront synchronization before recon+LF.
                if (x==x_lo && x>0) {
                    if (!wait_word(&w->wave_done[x-1],(epoch<<12)|(y+1),w->rt.waits,WAVE_LEFT)) return;
                }
                if (y>0) {
                    unsigned up_x=(x+1<cols) ? (x+1) : x;
                    unsigned up_c=(up_x>=x_hi) ? (my_col+1) : my_col;
                    unsigned up_dep_owner=sb_owner(y-1,up_c,tile_cols,w->workers);
                    if (up_dep_owner!=w->rank) {
                        if (!wait_word(&w->wave_done[up_x],(epoch<<12)|y,w->rt.waits,WAVE_ABOVE)) return;
                    }
                }

                // Reconstruct all 3 planes in active_tile.
                load_intra_edges(w,y,x,x_lo,x_hi);
                for (unsigned p=0; p<3; ++p) {
                    w->plane=p;
                    unsigned start=tick(), waits=w->rt.waits;
                    for (unsigned i=0; i<w->job->motions; ++i) inter_predict(w,&w->job->motion[i]);
                    if (timeout_site) return;
                    w->rt.inter+=tick()-start-(w->rt.waits-waits);
                    reconstruct_sb(w,true);
                    reconstruct_sb(w,false);
                }
                save_intra_edges(w,y,x,x_lo,rows,my_col,tile_cols);

                // Copy 384 B FilterCell and return Record ring credit immediately.
                for (unsigned r=0; r<8; ++r)
                    for (unsigned c=0; c<8; ++c)
                        w->active_filter[r][c]=w->job->filter[r][c];
                notify_word(my_col,&w->rec_free[w->rank][k],rec_tag);
                ++w->rt.jobs;

                // Coupled loop filter on active_tile.
                if (f.loop_level) {
                    unsigned tstart=tick(), twaits=w->rt.waits;
                    lf_left_halo(w,y,x,x_lo,my_col,tile_cols,false);
                    lf_above_halo(w,y,x,x_lo,x_hi,my_col,tile_cols,g_c,false);
                    w->rt.transfer+=tick()-tstart-(w->rt.waits-twaits);

                    unsigned lstart=tick();
                    filter_sb(w,8*y,8*x,0,false);
                    filter_sb(w,8*y,8*x,0,true);
                    filter_sb(w,8*y,8*x,1,false);
                    filter_sb(w,8*y,8*x,1,true);
                    w->rt.loop+=tick()-lstart;

                    tstart=tick(); twaits=w->rt.waits;
                    lf_left_halo(w,y,x,x_lo,my_col,tile_cols,true);
                    lf_above_halo(w,y,x,x_lo,x_hi,my_col,tile_cols,g_c,true);
                    w->rt.transfer+=tick()-tstart-(w->rt.waits-twaits);
                }

                // Store/flush completed previous SB in this tile col (x-1).
                if (x>x_lo) save_interior_sb(w,y,x-1,x_lo,col_sbs,g_c,rows);

                // Save current SB (y,x) to prev_sb / right_edge_sb / row_buf / DRAM.
                if (x+1<x_hi) {
                    copy_active_to_sb6(w->prev_sb,w);
                } else if (my_col+1<tile_cols) {
                    copy_active_to_sb6(right_sb_ptr(w,y,g_c),w);
                } else {
                    copy_active_to_sb6(w->prev_sb,w);
                    save_interior_sb(w,y,x,x_lo,col_sbs,g_c,rows);
                }

                // Finalize (y-1,x) and cross-tile last-row (y,x-1).
                if (y>0) {
                    unsigned up_owner=sb_owner(y-1,my_col,tile_cols,w->workers);
                    if (up_owner==w->rank) {
                        bool is_cross_right=(x+1==x_hi && my_col+1<tile_cols);
                        if (is_cross_right)
                            flush_sb_pages(w,y-1,x,right_sb_ptr(w,y-1,g_c),0,SB_TILE_PAGES);
                        else
                            flush_sb_pages(w,y-1,x,row_sb_ptr(w,y-1,x-x_lo,col_sbs,g_c),3,ROW_SB_PAGES);
                        sent(w->rt.waits);
                    } else {
                        asm volatile("fence" ::: "memory");
                        notify_word(up_owner,&w->above_lf_done[x],(epoch<<12)|y);
                    }
                }
                if (y+1==rows && x==x_lo && x>0) {
                    unsigned lpeer=sb_owner(y,my_col-1,tile_cols,w->workers);
                    notify_word(lpeer,&w->above_lf_done[x-1],(epoch<<12)|(y+1));
                }

                // Notify wavefront dependents of (y,x).
                asm volatile("fence" ::: "memory");
                uint32_t tag_w=(epoch<<12)|(y+1);
                if (x+1==x_hi && my_col+1<tile_cols) {
                    unsigned rpeer=sb_owner(y,my_col+1,tile_cols,w->workers);
                    notify_word(rpeer,&w->wave_done[x],tag_w);
                }
                if (y+1<rows) {
                    if (x>0) {
                        unsigned c_bl=(x==x_lo) ? (my_col-1) : my_col;
                        unsigned bl=sb_owner(y+1,c_bl,tile_cols,w->workers);
                        if (bl!=w->rank) notify_word(bl,&w->wave_done[x],tag_w);
                    }
                    if (x+1==cols) {
                        unsigned dn=sb_owner(y+1,my_col,tile_cols,w->workers);
                        if (dn!=w->rank) notify_word(dn,&w->wave_done[x],tag_w);
                    }
                }
                if (timeout_site) return;
            }
            prev_owned_y=int(y);
        }

        if (prev_owned_y>=0) {
            if (!flush_row_deferred(w,unsigned(prev_owned_y),epoch,x_lo,x_hi,my_col,tile_cols,g_c,rows))
                return;
        }
        w->profile_buf[26]=tick();
        for (unsigned i=0; i<8; ++i)
            if (f.refresh_refs&(1u<<i)) w->slots[i]=w->cur_physical;
        if (!fence_grid(w,0,epoch)) return;
    }

    if (!w->status && f.show) {
        unsigned src_phys=f.existing ? w->slots[f.existing_slot] : w->cur_physical;
        pack_output(w,src_phys);
    }
    w->rt.end=tick();
}

__attribute__((naked,noinline)) static void recon_stack(FrameWork*,uint32_t) {
    asm volatile("mv t0, sp\n mv sp, a1\n addi sp, sp, -16\n sw t0, 0(sp)\n sw ra, 4(sp)\n"
                 "jal ra, reconstruct_picture\n lw ra, 4(sp)\n lw sp, 0(sp)\n ret\n");
}

void kernel_main() {
    start_deadline();
    constexpr unsigned cp=get_compile_time_arg_val(0);
    const auto code=TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(2)>(),
                                   get_arg_val<uint32_t>(1),4096);
    cb_reserve_back(2,cp);
    unsigned image=get_write_ptr(2);
    for (unsigned i=0;i<cp;++i) noc_async_read_page(i,code,image+4096*i);
    noc_async_read_barrier();
    cb_push_back(2,cp);
    auto* w=reinterpret_cast<FrameWork*>(get_arg_val<uint32_t>(4));
    unsigned max_sb_cols=get_arg_val<uint32_t>(17);
    unsigned row_slots=get_arg_val<uint32_t>(11);
    unsigned intra_pages=pages(2*smaller(max_sb_cols,64u)*INTRA_ROW_BYTES);
    unsigned fixed_pages=STACK_BYTES/PAGE+REF_WIN_PAGES+ACTIVE_TILE_PAGES+
                         SB_TILE_PAGES+2*SB_TILE_PAGES+2;
    unsigned arena_pages=fixed_pages+intra_pages+row_slots*ROW_SB_PAGES;
    cb_reserve_back(5,arena_pages);
    uint8_t* ptr=reinterpret_cast<uint8_t*>(get_write_ptr(5));
    uint32_t top=addr(ptr)+STACK_BYTES;
    ptr+=STACK_BYTES;
    w->ref_win=ptr;        ptr+=REF_WIN_PAGES*PAGE;
    w->active_tile=ptr;    ptr+=ACTIVE_TILE_PAGES*PAGE;
    w->prev_sb=ptr;        ptr+=SB_TILE_PAGES*PAGE;
    w->right_edge_sb=ptr;  ptr+=2*SB_TILE_PAGES*PAGE;
    w->out_stage=ptr;      ptr+=PAGE;
    w->profile_buf=reinterpret_cast<uint32_t*>(ptr); ptr+=PAGE;
    w->intra_above=ptr;    ptr+=intra_pages*PAGE;
    w->row_buf=ptr;
    w->rank=get_arg_val<uint32_t>(13);
    w->workers=get_arg_val<uint32_t>(12);
    init_peer_noc(w->workers, get_arg_val<uint32_t>(14));
    w->frame_pages=get_arg_val<uint32_t>(9);
    w->sb_count=get_arg_val<uint32_t>(10);
    w->row_slots=row_slots;
    w->max_sb_cols=max_sb_cols;
    recon_stack(w,top);
    if (timeout_site!=MOTION_FIR || wait_fir_cb(4, false, true)) command(0xffffffff);
    uint32_t end_waits=0;
    if (!wait_reads(end_waits, NOC_READ_DRAIN)) drain_reads_preserving_timeout();
    wait_writes(end_waits, NOC_WRITE_DRAIN);
    unsigned rank=w->rank;
    const auto& e=w->et;
    const auto& r=w->rt;
    uint32_t* result=w->profile_buf;
    result[0]=timeout_site ? GRID_TIMEOUT_STATUS : static_cast<uint32_t>(w->status);
    result[1]=rank;
    constexpr unsigned words=PAGE/sizeof(uint32_t);
    result[words-3]=get_arg_val<uint32_t>(7);
    result[words-2]=timeout_site;
    if (!timeout_site) {
        invalidate_l1_cache();
        uint32_t et_end=*reinterpret_cast<const volatile uint32_t*>(&w->et.end);
        uint32_t et_adapt=et_end ? *reinterpret_cast<const volatile uint32_t*>(&w->et.adapt) : 0u;
        result[2]=e.begin; result[3]=et_end; result[4]=e.header; result[5]=e.tile;
        result[6]=et_adapt; result[7]=e.waits; result[8]=e.transfer; result[9]=e.bools;
        result[10]=e.tiles; result[11]=r.begin; result[12]=r.end; result[13]=r.transform;
        result[14]=r.intra; result[15]=r.inter-r.fir; result[16]=r.fir; result[17]=r.loop;
        result[18]=r.waits; result[19]=r.transfer; result[20]=r.jobs;
        result[21]=1u<<w->active->frame.tile_cols_log2; result[22]=1u<<w->active->frame.tile_rows_log2;
        const auto& frame=w->active->frame;
        result[27]=frame.existing ? 3 : frame.key ? 0 : frame.intra ? 2 : 1;
        result[28]=frame.picture.width;
        result[29]=frame.picture.height;
        result[words-1]=w->status==VP9_OK && frame.show;
    } else {
        result[words-1]=0;
    }
    const auto profile=TensorAccessor(TensorAccessorArgs<get_compile_time_arg_val(5)>(),
                                      get_arg_val<uint32_t>(5),PAGE);
    asm volatile("fence" ::: "memory");
    noc_async_write_page(rank,profile,addr(result));
    noc_async_write_barrier();
}
