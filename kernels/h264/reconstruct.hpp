// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "../common/lanes.hpp"

namespace h264 {
#include "../../parsers/h264/h264.c"
#include "constants.inc"
using namespace video;
#include "scaling.hpp"
#include "filter.hpp"

struct Saved {
    int id,poc,w,h,left,top,display_w,display_h;
    bool pending,reference;
};
struct Persistent {
    H264State parser;
    Saved pictures[17];
};
inline int dpb_limit(const H264Sps &s) {
    int level=s.level;
    int allowance=level==9 || level==10 || (level==11 && s.profile!=100 && (s.constraints&16))
                    ?396:level==11?900:level<=20?2376:level==21?4752:level<=30?8100:
                    level==31?18000:level==32?20480:level<=41?32768:level==42?34816:
                    level==50?110400:level<=52?184320:696320;
    return smaller(16,allowance/int(s.width*s.height));
}

#include "contexts.hpp"

struct IntraBlock {
    enum Kind { axis, dc_mode, angular, plane_mode };
    int plane,bx,by,x,y,n,mode,level,params[4];
    Plane dest;
    Edges edges;
    int pitch() const { return plane?8:16; }
    bool vertical() const { return mode==(plane?2:0); }
    Kind kind() const {
        if(vertical() || mode==1) return axis;
        if(mode==(plane?0:2)) return dc_mode;
        return (plane || n==16)?plane_mode:angular;
    }
    int residual_index(int u,int v) const {
        return (plane?256+64*(plane-1):0)+(by+v)*pitch()+bx+u;
    }
    uint8_t &sample(int u,int v) { return dest.at(x+u,y+v); }
};

struct Scratch {
    Slice syntax_slice;
    H264Picture gap;
    PictureContext picture;
    SliceContext slice;
    int16_t levels[408];
    uint8_t pcm[384];
    int32_t residual[384],dc[24],predictors[2][384],diagonal[2][16][36];
};

struct Decoder {
    Transport &io;
    Completion &done;
    Persistent *state;
    Record *mb;
    Filter *filters;
    Record *col;
    H264Mb neighbors[5];
    int neighbor_tag[4]={-1,-1,-1,-1};
    H264Colocated col_value;
    uint8_t *pic,*cache,*page_buf;
    int tags[32], col_slot=-1;
#ifdef H264_COLOCATED_WINDOW
    unsigned col_first_page=0;
#endif
    int cols=0, rows=0, reorder=0, capacity=0, incoming=-1;
    unsigned motion_pages=pages(sizeof(Record)*H264_MAX_MBS);
    Scaling scaling;
    IntraBlock *intra_blocks;
    Scratch *scratch;
    int32_t *residual,*dc;
    int refs[2][32];
    static Completion *completion(Transport &,Arena arena) {
        arena.take(sizeof(Scratch));
        arena.take(18*sizeof(IntraBlock));
        arena.take(page);  // Visible-plane transfer page.
        return static_cast<Completion *>(arena.take(page));
    }
    static void dispatch(Transport &io, Arena arena, Completion &done, const uint8_t *unit,
                         unsigned len, bool reset) {
        Decoder d{io,done};
        unsigned size=pages(sizeof(Persistent));
        if(size>io.state_pages) { done.status=H264_LIMIT;return; }
        d.state=reinterpret_cast<Persistent *>(io.persistent);
        d.scratch=static_cast<Scratch *>(arena.take(sizeof(Scratch)));
        d.intra_blocks=static_cast<IntraBlock *>(arena.take(18*sizeof(IntraBlock)));
        d.page_buf=static_cast<uint8_t *>(arena.take(page));
        arena.take(page);  // The completion belongs to this dispatch until the final transfer.
        d.mb=static_cast<Record *>(arena.take(d.motion_pages*page));
#ifdef H264_COLOCATED_WINDOW
        d.col=static_cast<Record *>(arena.take(H264_COLOCATED_WINDOW*page));
#else
        d.col=static_cast<Record *>(arena.take(d.motion_pages*page));
#endif
        d.filters=static_cast<Filter *>(arena.take(sizeof(Filter)*H264_MAX_MBS));
        d.pic=static_cast<uint8_t *>(arena.take(io.frame_pages*page));
        d.cache=static_cast<uint8_t *>(arena.take(32*page));
        if(!d.cache) { done.status=H264_LIMIT;return; }
        d.residual=d.scratch->residual;d.dc=d.scratch->dc;
        fill_bytes(d.scratch->levels,sizeof(d.scratch->levels));
        if(reset) { fill_bytes(d.state,size*page);h264_init(&d.state->parser); }
        for(int &t:d.tags) t=-1;
        if(!len) {
            done.status=h264_finish(&d.state->parser);
            if(!done.status) d.drain();
        } else {
            done.status=h264_parse(&d.state->parser,unit,len,nullptr,&d);
            if(!done.status && d.state->parser.active) done.status=H264_INVALID;
            if(!done.status && d.incoming>=0) d.finish();
        }
    }
    unsigned picture_page(int i) const { return i*io.frame_pages; }
    unsigned mv_page(int i) const { return 17*io.frame_pages+i*motion_pages; }

    int oldest() const {
        int best=-1;
        for(int i=0;i<17;++i) {
            auto &p=state->pictures[i];
            if(!p.pending) continue;
            if(best<0 || p.poc<state->pictures[best].poc ||
               (p.poc==state->pictures[best].poc && p.id<state->pictures[best].id)) best=i;
        }
        return best;
    }
    void output(int i) {
        auto &p=state->pictures[i];
        if(done.count>=17) { done.status=H264_LIMIT;return; }
        io.read(picture_page(i),pic,pages(p.w*p.h*3/2));
        compact(io,pic,p.w,p.h,p.display_w,p.display_h,p.left,p.top,page_buf,done.count*io.frame_pages);
        done.display[done.count++]={p.id,p.display_w,p.display_h,p.poc};
        p.pending=false;
    }
    void drain() {
        for(int i;(i=oldest())>=0 && !done.status;) output(i);
    }
    void update_refs() {
        for(auto &p:state->pictures) {
            p.reference=false;
            if(!p.id) continue;
            for(const auto &r:state->parser.dpb)
                if(r.used && !r.missing && r.id==unsigned(p.id)) { p.reference=true;break; }
        }
    }
    void start(Slice &s) {
        if(incoming>=0) { s.s->status=H264_INVALID;return; }
        auto &ctx=scratch->picture;
        ctx.set(s);
        cols=ctx.cols;rows=ctx.rows;
        bool reset=ctx.marking_reset();
        if(ctx.idr || reset) {
            if(ctx.idr && ctx.discard_prior)
                for(auto &p:state->pictures) p.pending=false;
            else drain();
            if(done.status) { s.s->status=done.status;return; }
        }
        update_refs();
        for(int i=0;i<17;++i)
            if(!state->pictures[i].pending && !state->pictures[i].reference) { incoming=i;break; }
        if(incoming<0) { s.s->status=H264_LIMIT;return; }
        capacity=ctx.buffering;reorder=ctx.reorder;
        int w=16*cols,h=16*rows;
        state->pictures[incoming]={ctx.identity,reset?0:smaller(ctx.top,ctx.bottom),w,h,
                                  2*ctx.crop[0],2*ctx.crop[2],w-2*(ctx.crop[0]+ctx.crop[1]),
                                  h-2*(ctx.crop[2]+ctx.crop[3]),false,false};
    }
    void finish() {
        deblock(io,pic,cols,rows,mb,filters);
        io.write(picture_page(incoming),pic,pages(384*cols*rows));
        if(scratch->picture.priority) io.write(mv_page(incoming),mb,pages(sizeof(Record)*cols*rows));
        state->pictures[incoming].pending=true;
        update_refs();
        for(;;) {
            int held=0,pending=0;
            for(auto &p:state->pictures) { pending+=p.pending; held+=p.pending||p.reference; }
            for(auto &r:state->parser.dpb) held+=r.used && r.missing;
            if(pending<=reorder && held<=capacity) break;
            int i=oldest();
            if(i<0) { done.status=H264_REFERENCE;break; }
            output(i);
            if(done.status) break;
        }
    }
    void slice(Slice &s) {
        if(s.first==0) start(s);
        if(s.s->status) return;
        scaling.resolve(*s.sps,*s.pps);
        auto &ctx=scratch->slice;
        ctx.set(s,scaling);
        for(int l=0;l<2;++l) for(unsigned k=0;k<ctx.count[l];++k) {
            int identity=ctx.reference(l,k).id;
            refs[l][k]=-1;
            if(identity<=0) continue;
            for(int j=0;j<17;++j) {
                auto &p=state->pictures[j];
                if(p.id==identity && p.reference && p.w==16*cols && p.h==16*rows) {
                    refs[l][k]=j;break;
                }
            }
        }
    }
    static int coefficient_base(int p,int x,int y,int kind) {
        if(!kind) return p?400+4*(p-1):384;
        if(p) return 256+64*(p-1)+16*(2*y+x);
        int group=2*(y/2)+x/2;
        return 64*group+(kind==3?0:16*(2*(y&1)+(x&1)));
    }

    void unpack_levels(const H264Mb &m) {
        for(int p=0;p<3;++p) {
            int kind=(!p && m.tx8)?3:2,n=1<<kind,pitch=p?8:16;
            int origin=p?256+64*(p-1):0;
            auto *scan=n==8?scan8:scan4;
            for(int y=0;y<pitch;y+=n) for(int x=0;x<pitch;x+=n) {
                int base=coefficient_base(p,x/4,y/4,kind);
                for(int i=0;i<n*n;++i) {
                    int k=scan[i];
                    residual[origin+(y+k/n)*pitch+x+k%n]=scratch->levels[base+i];
                }
            }
            int base=coefficient_base(p,0,0,0);
            for(int i=0;i<(p?4:16);++i) dc[(p?16+4*(p-1):0)+(p?i:scan4[i])]=scratch->levels[base+i];
        }
    }
    static int kind(const Slice &s,const H264Mb &m) {
        if(m.pcm) return 3;
        if(m.intra) return m.intra==2?2:m.tx8?1:0;
        if(m.skipped) return s.type==B_SLICE?10:8;
        if(s.type==P_SLICE) return smaller(7,4+m.type);
        if(m.type==0) return 9;
        if(m.type<=3) return 4;
        if(m.type==22) return 7;
        return (m.type&1)?6:5;
    }
    void save_mb(const Slice &s,const H264Mb &m,int q[3]) {
        Record &r=mb[s.addr];
        r.kind=kind(s,m);r.qp=q[0];r.tx8=m.tx8;r.chroma=m.intra && !m.pcm?m.chroma:-1;
        r.mode16=m.intra==2?m.cell[0].mode:-1;
        r.pattern=m.cbp;
        r.dc=m.pcm?7:(!!m.dc[0])|((!!m.dc[1])<<1)|((!!m.dc[2])<<2);
        r.direct=0;
        for(int i=0;i<16;++i) {
            const auto &c=m.cell[i];
            int group=2*(i/8)+(i%4)/2;
            r.mode[i]=m.intra && m.intra!=2 && !m.pcm?c.mode:-1; r.nz[i]=m.nz[0][i];
            if(c.direct) r.direct|=1<<group;
            for(int l=0;l<2;++l) {
                r.mv[l][i][0]=c.mv[l].x;r.mv[l][i][1]=c.mv[l].y;
                r.ref[l][i]=c.ref[l];
                r.delta[l][i][0]=c.dx[l];r.delta[l][i][1]=c.dy[l];
                r.id[l][group]=c.ref[l]<0?-1:scratch->slice.reference(l,c.ref[l]).id;
            }
        }
        for(int p=1;p<3;++p) for(int i=0;i<4;++i) r.nz[16+4*(p-1)+i]=m.nz[p][i];
        const auto &ctx=scratch->slice;
        filters[s.addr]={ctx.first,{uint8_t(q[0]),uint8_t(q[1]),uint8_t(q[2])},
                         ctx.disable,ctx.alpha_offset,ctx.beta_offset,{0,0}};
    }

    void inverse_scale(int p,int qp,const H264Mb &m,bool bypass) {
        int n=!p&&m.tx8?8:4, pitch=p?8:16,off=p?256+(p-1)*64:0;
        int list=n==8?6+!m.intra:(!m.intra)*3+p;
        bool separate=p || m.intra==2;
        int32_t *ds=dc+(p?16+(p-1)*4:0);
        int side=p?2:4;
        if(separate && !bypass) {
            io.begin();
            for(int i=0;i<side*side;++i) put_lane(io.operand,i,0,ds[i]);
            put_lane(io.operand,16,0,scaling.factor(list,0,0,qp)<<(qp/6));
            auto *values=io.run(p?3:2);
            for(int i=0;i<side*side;++i) ds[i]=values[lane_offset(i,0)];
            io.release();
        }
        if(bypass) {
            if(separate) for(int j=0;j<side;++j) for(int i=0;i<side;++i)
                residual[off+4*j*pitch+4*i]=ds[j*side+i];
            return;
        }
        lanes(io,pitch*pitch,4,false,[&](int j,int k){
            int x=k%pitch,y=k/pitch,i=x%n,line=y%n;
            int value=residual[off+k];
            int factor=scaling.factor(list,i,line,qp) << (qp/6+(n==8?0:2));
            if(separate && !i && !line) { value=ds[(y/n)*side+x/n];factor=64; }
            put_lane(io.operand,0,j,value);put_lane(io.operand,1,j,factor);
        },[&](const int32_t *v,int j,int k){residual[off+k]=v[lane_offset(0,j)];});
    }

    void transform(const H264Mb &m,const int qp[3],bool bypass) {
        for(int p=0;p<3;++p) inverse_scale(p,qp[p],m,bypass);
        if(bypass) return;
        if(m.tx8) {
            io.begin();
            for(int b=0;b<4;++b) for(int j=0;j<8;++j) for(int i=0;i<8;++i)
                put_lane(io.operand,i,8*b+j,residual[(8*(b/2)+j)*16+8*(b%2)+i]);
            auto *row=io.run(1);
            io.begin();
            for(int b=0;b<4;++b) for(int j=0;j<8;++j) for(int i=0;i<8;++i)
                put_lane(io.operand,j,8*b+i,row[lane_offset(i,8*b+j)]);
            io.release();
            auto *column=io.run(1);
            for(int b=0;b<4;++b) for(int j=0;j<8;++j) for(int i=0;i<8;++i)
                residual[(8*(b/2)+j)*16+8*(b%2)+i]=column[lane_offset(j,8*b+i)];
            io.release();
            lanes(io,256,12,false,[&](int j,int k){put_lane(io.operand,0,j,residual[k]);},
                  [&](const int32_t *v,int j,int k){residual[k]=v[lane_offset(0,j)];});
        }
        // One complete 4x4 transform per lane, including both chroma planes.
        auto address=[](int block,int position) {
            int w=block<16?16:8,base=block<16?0:256+64*((block-16)/4);
            int b=block<16?block:(block-16)%4;
            return base+(4*(b/(w/4))+position/4)*w+4*(b%(w/4))+position%4;
        };
        int first=m.tx8?16:0;
        io.begin();
        for(int b=first;b<24;++b) for(int k=0;k<16;++k)
            put_lane(io.operand,k,b-first,residual[address(b,k)]);
        auto *result=io.run(0);
        for(int b=first;b<24;++b) for(int k=0;k<16;++k)
            residual[address(b,k)]=result[lane_offset(k,b-first)];
        io.release();
    }

#include "intra.hpp"

    int sample(int slot,int p,int x,int y) {
        const Saved &s=state->pictures[slot];
        int pitch=s.w>>(p!=0), h=s.h>>(p!=0);
        int offset=(p?s.w*s.h+(p-1)*(s.w*s.h/4):0)+bound(y,0,h-1)*pitch+bound(x,0,pitch-1);
        unsigned id=picture_page(slot)+offset/page, line=(id^(id/32))&31;
        if(tags[line]!=int(id)) {
            io.read(id,cache+line*page,1);
            tags[line]=id;
        }
        return cache[line*page+offset%page];
    }
    void half_patch(int slot,int x,int y,bool hx,bool hy,int32_t *out,int32_t *diag) {
        if(!hx && !hy) {
            for(int k=0;k<16;++k) out[k]=sample(slot,0,x+k%4,y+k/4);
            return;
        }
        bool diagonal=hx && hy;
        int count=diagonal?36:16;
        lanes(io,count,diagonal?13:14,false,[&](int j,int k) {
            for(int t=0;t<6;++t) put_lane(io.operand,t,j,
                sample(slot,0,x+k%4+(hx?t-2:0),y+k/4+(diagonal?-2:hy?t-2:0)));
        },[&](const int32_t *v,int j,int k){(diagonal?diag:out)[k]=v[lane_offset(0,j)];});
        if(diagonal) lanes(io,16,15,false,[&](int j,int k) {
            for(int t=0;t<6;++t) put_lane(io.operand,t,j,diag[k+4*t]);
        },[&](const int32_t *v,int j,int k){out[k]=v[lane_offset(0,j)];});
    }
    void predictor(int slot,int p,int x,int y,H264Vector mv,int32_t *out,int32_t *diag) {
        int div=p?3:2,fx=mv.x&((1<<div)-1),fy=mv.y&((1<<div)-1);
        x+=mv.x>>div;y+=mv.y>>div;
        if(p) {
            if(!fx && !fy) {
                for(int k=0;k<4;++k) out[k]=sample(slot,p,x+k%2,y+k/2);
                return;
            }
            lanes(io,4,16,false,[&](int j,int k) {
                for(int t=0;t<4;++t) {
                    int u=t%2,v=t/2;
                    put_lane(io.operand,t,j,sample(slot,p,x+k%2+u,y+k/2+v));
                    put_lane(io.operand,t+4,j,(u?fx:8-fx)*(v?fy:8-fy));
                }
            },[&](const int32_t *v,int j,int k){out[k]=v[lane_offset(0,j)];});
            return;
        }
        int32_t other[16];
        if((fx&1) && (fy&1)) {
            half_patch(slot,x,y+(fy==3),true,false,out,diag);
            half_patch(slot,x+(fx==3),y,false,true,other,diag);
        } else if(fx&1) {
            half_patch(slot,x,y,true,fy!=0,out,diag);
            half_patch(slot,x+(fx==3),y,false,fy!=0,other,diag);
        } else if(fy&1) {
            half_patch(slot,x,y,fx!=0,true,out,diag);
            half_patch(slot,x,y+(fy==3),fx!=0,false,other,diag);
        } else {
            half_patch(slot,x,y,fx!=0,fy!=0,out,diag);
            return;
        }
        lanes(io,16,11,false,[&](int j,int k){
            put_lane(io.operand,0,j,out[k]);put_lane(io.operand,1,j,other[k]);
        },[&](const int32_t *v,int j,int k){out[k]=v[lane_offset(0,j)];});
    }
    void weights(const H264Cell &c,int p,int w[2],int &offset) {
        bool both=c.ref[0]>=0 && c.ref[1]>=0;
        offset=0;
        const auto &ctx=scratch->slice;
        if(ctx.weight_mode==1) {
            int d=ctx.denom[p!=0];
            for(int l=0;l<2;++l) if(c.ref[l]>=0) {
                const auto &ref=ctx.reference(l,c.ref[l]);
                w[l]=ref.weight[p][0]*(1<<(8-d-int(both)));offset+=ref.weight[p][1];
            }
            offset=round_shift(offset,int(both));
            return;
        }
        for(int l=0;l<2;++l) w[l]=c.ref[l]<0?0:both?128:256;
        if(!both || ctx.weight_mode!=2) return;
        const auto &a=ctx.reference(0,c.ref[0]), &b=ctx.reference(1,c.ref[1]);
        int poc=smaller(scratch->picture.top,scratch->picture.bottom);
        int t=poc_difference(b.poc,a.poc),u=poc_difference(poc,a.poc);
        if(t && a.long_index<0 && b.long_index<0) {
            int k=(16384+magnitude(t)/2)/t;
            int v=bound(round_shift(u*k,6),-1024,1023)>>2;
            if(v>=-64 && v<=128) { w[0]=4*(64-v);w[1]=4*v; }
        }
    }
    void block(Slice &s,const H264Mb &m) {
        int q[3]={m.pcm?0:s.qp,0,0};
        for(int i=1;i<3;++i) q[i]=chroma_qp(q[0],scratch->slice.qp_offset[i-1]);
        save_mb(s,m,q);
        bool bypass=scratch->slice.bypass && !q[0];
        if(!m.pcm) { unpack_levels(m);transform(m,q,bypass); }
        if(m.intra && !m.pcm) predict_intra(s,m,bypass);
        for(int p=0;p<3;++p) {
            int n=p?8:16,offset=p?256+(p-1)*64:0;
            Plane d=plane(pic,p,16*cols,16*rows,16*cols,16*rows);
            int x0=(s.addr%cols)*n,y0=(s.addr/cols)*n;
            if(m.pcm) {
                for(int y=0;y<n;++y) video::copy(&d.at(x0,y0+y),scratch->pcm+offset+y*n,n);
                continue;
            }
            if(m.intra) continue;
            for(int cell=0;cell<16;++cell) {
                auto &c=m.cell[cell];
                int w[2]{},ofs=0,span=p?2:4;
                int pos=offset+cell*span*span;
                int32_t *pred[2]={scratch->predictors[0]+pos,scratch->predictors[1]+pos};
                int bx=span*(cell%4),by=span*(cell/4);
                weights(c,p,w,ofs);
                for(int l=0;l<2;++l) if(c.ref[l]>=0) {
                    int slot=refs[l][c.ref[l]];
                    if(slot<0) { s.s->status=H264_REFERENCE;return; }
                    predictor(slot,p,x0+bx,y0+by,c.mv[l],pred[l],scratch->diagonal[l][cell]);
                }
                lanes(io,span*span,10,false,[&](int j,int k) {
                    put_lane(io.operand,0,j,c.ref[0]>=0?pred[0][k]:0);put_lane(io.operand,1,j,w[0]);
                    put_lane(io.operand,2,j,c.ref[1]>=0?pred[1][k]:0);put_lane(io.operand,3,j,w[1]);
                    put_lane(io.operand,4,j,ofs);
                    put_lane(io.operand,5,j,residual[offset+(by+k/span)*n+bx+k%span]);
                },[&](const int32_t *v,int j,int k){d.at(x0+bx+k%span,y0+by+k/span)=v[lane_offset(0,j)];});
            }
        }
        fill_bytes(scratch->levels,sizeof(scratch->levels));
    }
};

static void recon_level(Slice *sl,int p,int x,int y,int kind,int index,int level) {
    auto &d=*static_cast<Decoder *>(sl->opaque);
    d.scratch->levels[d.coefficient_base(p,x,y,kind)+index]=int16_t(level);
}
static Slice *recon_slice_storage(void *opaque) { return &static_cast<Decoder *>(opaque)->scratch->syntax_slice; }
static H264Picture *recon_gap_storage(void *opaque) { return &static_cast<Decoder *>(opaque)->scratch->gap; }
static uint8_t *recon_syntax(void *opaque) { return static_cast<Decoder *>(opaque)->io.syntax; }
static void recon_slice(Slice *sl) { static_cast<Decoder *>(sl->opaque)->slice(*sl); }
static void recon_mb(Slice *sl,const H264Mb *m) { static_cast<Decoder *>(sl->opaque)->block(*sl,*m); }
static void recon_pcm(Slice *sl,unsigned i,unsigned v) { static_cast<Decoder *>(sl->opaque)->scratch->pcm[i]=v; }
static H264Mb *recon_neighbor(const Slice *sl,unsigned addr) {
    auto &d=*static_cast<Decoder *>(sl->opaque);
    if(addr==sl->addr) return &d.neighbors[4];
    int offset=int(sl->addr-addr);
    int slot=offset==1?0:offset==d.cols+1?1:offset==d.cols?2:3;
    H264Mb &m=d.neighbors[slot];
    if(d.neighbor_tag[slot]==int(addr)) return &m;
    d.neighbor_tag[slot]=addr;
    const Record &r=d.mb[addr];
    m.intra=r.kind<=1?1:r.kind==2?2:r.kind==3?3:0;
    m.pcm=r.kind==3; m.skipped=r.kind==8 || r.kind==10; m.tx8=r.tx8;
    m.chroma=r.chroma; m.cbp=r.pattern;
    // External CABAC neighbors only distinguish B_Direct_16x16 from other coded types.
    m.type=r.kind==9?0:1;
    for(int i=0;i<16;++i) {
        auto &c=m.cell[i];
        c.mode=r.kind==2?r.mode16:r.mode[i];
        c.direct=(r.direct>>(2*(i/8)+(i%4)/2))&1;
        m.nz[0][i]=r.nz[i];
        for(int l=0;l<2;++l) {
            c.ref[l]=r.ref[l][i];c.mv[l]={r.mv[l][i][0],r.mv[l][i][1]};
            c.dx[l]=r.delta[l][i][0];c.dy[l]=r.delta[l][i][1];
        }
    }
    for(int p=0;p<3;++p) m.dc[p]=(r.dc>>p)&1;
    for(int p=1;p<3;++p) for(int i=0;i<4;++i) m.nz[p][i]=r.nz[16+4*(p-1)+i];
    return &m;
}

static H264Colocated *colocated(Slice *sl,int,unsigned cell,int write) {
    auto &d=*static_cast<Decoder *>(sl->opaque);
    if(write) return &d.col_value;  // The complete per-list record is saved by recon_mb.
    int slot=d.refs[1][0];
    if(slot<0) { sl->s->status=H264_REFERENCE;return &d.col_value; }
#ifdef H264_COLOCATED_WINDOW
    // A macroblock can straddle two pages. The final read stops at the picture boundary.
    static_assert(H264_COLOCATED_WINDOW == 2 && sizeof(Record) <= page);
    unsigned offset = sl->addr * sizeof(Record);
    unsigned first = offset / page;
    if (d.col_slot != slot || d.col_first_page != first) {
        unsigned remaining = pages(sizeof(Record)*d.cols*d.rows) - first;
        d.io.read(d.mv_page(slot) + first, d.col, smaller(H264_COLOCATED_WINDOW, remaining));
        d.col_slot = slot;
        d.col_first_page = first;
    }
    auto *data = reinterpret_cast<const uint8_t *>(d.col);
    const Record &r = *reinterpret_cast<const Record *>(data + offset % page);
#else
    if(d.col_slot!=slot) {
        d.io.read(d.mv_page(slot),d.col,pages(sizeof(Record)*d.cols*d.rows));
        d.col_slot=slot;
    }
    const Record &r=d.col[sl->addr];
#endif
    int l=r.ref[0][cell]<0?1:0, ref=r.ref[l][cell];
    int id=r.id[l][2*(cell/8)+(cell%4)/2];
    d.col_value.identity=ref<0?0:(uint32_t(id)<<1)|(ref==0);
    d.col_value.mv={r.mv[l][cell][0],r.mv[l][cell][1]};
    return &d.col_value;
}
}
