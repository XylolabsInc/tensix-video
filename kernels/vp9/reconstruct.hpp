// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "../common/lanes.hpp"

namespace vp9 {
#include "../../parsers/vp9/vp9.c"
#include "constants.inc"
using namespace video;
#include "schedule.hpp"

struct __attribute__((packed)) PictureRecord {
    uint32_t width,height;
    uint8_t action,display,existing,refresh,reference[3],level,sharp,lossless;
};
struct TileRecord { uint32_t ordinal;uint16_t top,bottom,left,right; };
struct __attribute__((packed)) Prediction {
    uint32_t tile,row,col;
    uint8_t w,h,segment,coded_skip,tx,inter,mode[4],uv,ref[2],filter;
    int16_t mv[4][2][2];
    bool small() const { return w<8 || h<8; }
};
static_assert(sizeof(PictureRecord)==18 && sizeof(TileRecord)==12 && sizeof(Prediction)==58);

struct Slot {
    int16_t store, width, height;
};
struct State {
    Vp9State parser;
    Slot slot[8];
};
struct Cell {
    uint8_t w,h,tx,uv,level,skip;
};
static_assert(sizeof(Cell) == 6);

struct Decoder {
    Transport &io;
    Completion &done;
    State *state;
    uint8_t *pic, *cache[3], *output;
    int cache_id[3], width, height, pitch, rows, miw, mih;
    PictureRecord frame;
    TileRecord tile;
    bool tile_active=false;
    Superblock *work;
    Cell *cells;

    unsigned store_page(int store) const { return store*io.frame_pages; }
    static Completion *completion(Transport &io,Arena) {
        return reinterpret_cast<Completion *>(io.persistent+(io.state_pages-1)*page);
    }
    static void dispatch(Transport &io, Arena arena, Completion &done, const uint8_t *bytes,
                         unsigned length, bool reset) {
        Decoder d{io,done};
        unsigned state_size = pages(sizeof(State));
        if (state_size >= io.state_pages) { done.status = VP9_LIMIT; return; }
        d.state = reinterpret_cast<State *>(io.persistent);
        Arena local{io.persistent+state_size*page,io.persistent+(io.state_pages-1)*page};
        d.work = static_cast<Superblock *>(local.take(sizeof(Superblock)));
        d.cells = static_cast<Cell *>(local.take(VP9_COLS*VP9_ROWS*sizeof(Cell)));
        d.output = static_cast<uint8_t *>(local.take(page));
        if(!d.output) { done.status=VP9_LIMIT;return; }
        d.pic = static_cast<uint8_t *>(arena.take(io.frame_pages*page));
        for (int i=0; i<3; ++i) {
            d.cache[i] = static_cast<uint8_t *>(arena.take(io.frame_pages*page));
            d.cache_id[i] = -1;
        }
        if (!d.cache[2]) { done.status = VP9_LIMIT; return; }
        if (reset) {
            fill_bytes(d.state,state_size*page);
            vp9_init(&d.state->parser);
            for (auto &slot : d.state->slot) slot.store = -1;
        }
        done.status = vp9_parse(&d.state->parser,bytes,length,record,&d);
        if (done.status) return;
        if (d.frame.action==3) {
            const Slot &s = d.state->slot[d.frame.existing];
            if (s.store < 0) { done.status = VP9_REFERENCE; return; }
            io.read(d.store_page(s.store),d.pic,pages(3*d.pitch*d.rows/2));
        } else {
            if (d.frame.level) d.filter();
            if (d.frame.refresh) {
                int used = 0;
                for (int i=0; i<8; ++i)
                    if (!(d.frame.refresh & (1<<i)) && d.state->slot[i].store >= 0)
                        used |= 1 << d.state->slot[i].store;
                int store = 0;
                while (used & (1 << store)) ++store;
                io.write(d.store_page(store),d.pic,pages(3*d.pitch*d.rows/2));
                for (int i=0; i<8; ++i)
                    if (d.frame.refresh & (1<<i))
                        d.state->slot[i] = {int16_t(store),int16_t(d.width),int16_t(d.height)};
            }
        }
        if (d.frame.display) {
            compact(io,d.pic,d.pitch,d.rows,d.width,d.height,0,0,d.output,0);
            done.count = 1;
            done.display[0] = {int32_t(d.state->parser.frame),d.width,d.height,0};
        }
    }

    static int record(void *ctx, char type, const int32_t *v, uint32_t) {
        auto &d = *static_cast<Decoder *>(ctx);
        if (type == 'C') {
            int n=1<<v[6], start=d.work->allocation(v[3],v[5],v[4],n);
            if(start<0) return 1;
            d.work->levels[start+v[7]]=int16_t(v[8]);
        }
        return 0;
    }

    Plane destination(int p) { return plane(pic,p,pitch,rows,miw*8,mih*8); }

    uint8_t *reference(int which) {
        Slot s = state->slot[frame.reference[which-1]];
        if (s.store < 0 || s.width != width || s.height != height) {
            state->parser.status = VP9_REFERENCE;
            return nullptr;
        }
        for (int i=0; i<3; ++i)
            if (cache_id[i] == s.store) return cache[i];
        int cache_line = which-1;
        io.read(store_page(s.store),cache[cache_line],pages(3*pitch*rows/2));
        cache_id[cache_line] = s.store;
        return cache[cache_line];
    }

    enum Op { dequant=9, half_dequant, dc4, dc8, dc16, dc32, directional, true_motion,
              add_lossless, add4, add8, add16, interpolate, compound, filter_edge, cosine_dc };

    void motion(const Prediction &b, int p, int x0, int y0, int w, int h) {
        Plane dst=destination(p);
        const int subsize=b.small() && !p?4:larger(w,h);
        for(int by=0;by<h;by+=subsize) for(int bx=0;bx<w;bx+=subsize) {
            int x=x0+bx,y=y0+by, bw=smaller(subsize,smaller(w-bx,dst.w-x));
            int bh=smaller(subsize,smaller(h-by,dst.h-y));
            if(bw<=0 || bh<=0) continue;
            for(int r=0;r<(b.ref[1]>0?2:1);++r) {
                auto *bytes=reference(b.ref[r]);
                if(!bytes) return;
                Plane src=plane(bytes,p,pitch,rows,width,height);
                int sub=b.small() && !p?2*(by/4)+bx/4:3;
                int dx=b.mv[sub][r][1],dy=b.mv[sub][r][0];
                if(b.small() && p) {
                    dx=dy=0;
                    for(int k=0;k<4;++k) { dx+=b.mv[k][r][1];dy+=b.mv[k][r][0]; }
                    dx=dx<0?-((-dx+2)/4):(dx+2)/4;dy=dy<0?-((-dy+2)/4):(dy+2)/4;
                }
                dx=bound(dx*(p?1:2),-16*(x0+w+4),16*(dst.w-x0+3));
                dy=bound(dy*(p?1:2),-16*(y0+h+4),16*(dst.h-y0+3));
                int ix=dx>>4,iy=dy>>4,fx=dx&15,fy=dy&15;
                for(int cy=0;cy<bh;cy+=24) for(int cx=0;cx<bw;cx+=24) {
                    int cw=smaller(24,bw-cx),ch=smaller(24,bh-cy);
                    uint8_t intermediate[24*31], pred[24*24];
                    int extra=fy?7:0, xstart=x+cx+ix, ystart=y+cy+iy-(fy?3:0);
                    if(fx) {
                        lanes(io,cw*(ch+extra),interpolate,false,[&](int j,int k) {
                            for(int i=0;i<8;++i) {
                                put_lane(io.operand,i,j,src.sample(xstart+k%cw+i-3,ystart+k/cw));
                                put_lane(io.operand,i+8,j,VIDEO_L1_TABLE(taps)[b.filter][fx][i]);
                            }
                        },[&](const int32_t *a,int j,int k){ intermediate[k]=a[lane_offset(0,j)]; },25);
                    } else for(int k=0;k<cw*(ch+extra);++k)
                        intermediate[k]=src.sample(xstart+k%cw,ystart+k/cw);
                    if(fy) {
                        lanes(io,cw*ch,interpolate,false,[&](int j,int k) {
                            for(int i=0;i<8;++i) {
                                put_lane(io.operand,i,j,intermediate[k+i*cw]);
                                put_lane(io.operand,i+8,j,VIDEO_L1_TABLE(taps)[b.filter][fy][i]);
                            }
                        },[&](const int32_t *a,int j,int k){ pred[k]=a[lane_offset(0,j)]; },25);
                    } else video::copy(pred,intermediate,cw*ch);
                    if(r) {
                        lanes(io,cw*ch,compound,false,[&](int j,int k){
                            put_lane(io.operand,0,j,dst.at(x+cx+k%cw,y+cy+k/cw));
                            put_lane(io.operand,1,j,pred[k]);
                        },[&](const int32_t *a,int j,int k){dst.at(x+cx+k%cw,y+cy+k/cw)=a[lane_offset(0,j)];},25);
                    } else for(int line=0;line<ch;++line) video::copy(&dst.at(x+cx,y+cy+line),pred+cw*line,cw);
                }
            }
        }
    }

    void predict(const Transform &t) {
        int p=t.plane,x=t.x,y=t.y,n=t.side(),mode=t.predictor;
        if(mode==10) return;
        Plane dst=destination(p);
        Edges e;
        int dc_pred=0;
        e.has_top=t.edges&2; e.has_left=t.edges&1;
        e.corner=e.has_top ? (e.has_left ? dst.sample(x-1,y-1) : 129) : 127;
        for (int i=0; i<n; ++i) {
            e.top[i]=e.has_top?dst.sample(x+i,y-1):127;
            e.left[i]=e.has_left?dst.sample(x-1,y+i):129;
        }
        for (int i=n; i<2*n; ++i)
            e.top[i]=(t.edges&4) ? dst.sample(x+i,y-1) : e.top[n-1];
        if(!mode) {
            io.begin(true);
            for(int i=0;i<n;++i) {
                put_lane(io.operand,i,0,e.has_top?e.top[i]:e.has_left?e.left[i]:128);
                put_lane(io.second,i,0,e.has_left?e.left[i]:e.has_top?e.top[i]:128);
            }
            dc_pred=io.run(dc4+t.size,25)[0];io.release(25);
        }
        if(mode>=3) {
            lanes(io,n*n,mode==9?true_motion:directional,false,[&](int j,int k) {
                int v[3];
                if(mode==9) { v[0]=e.top[k%n];v[1]=e.left[k/n];v[2]=e.corner; }
                else direction(e,mode==7?8:mode==8?7:mode,k%n,k/n,n,true,v);
                for(int i=0;i<3;++i) put_lane(io.operand,i,j,v[i]);
            },[&](const int32_t *v,int j,int k){dst.at(x+k%n,y+k/n)=v[lane_offset(0,j)];},25);
        } else {
            for(int j=0;j<n;++j) for(int i=0;i<n;++i)
                dst.at(x+i,y+j)=mode==0?dc_pred:mode==1?e.top[i]:e.left[j];
        }
    }

    void reconstruct(const uint16_t *group,int count) {
        const Transform &first=work->records[group[0]];
        int n=first.side(), log=first.size, type=first.pair;
        const Transform *general[8],*single[8];
        int used=0, dc_count=0;
        for(int b=0;b<count;++b) {
            const auto &t=work->records[group[b]];
            predict(t);
            if(t.residual==1 && type==0) single[dc_count++]=&t;
            else if(t.residual) general[used++]=&t;
        }
        auto dequantize=[&](const Transform **list,int blocks,int area) {
            lanes(io,blocks*area,n==32?half_dequant:dequant,false,[&](int j,int k) {
                const auto &t=*list[k/area];
                put_lane(io.operand,0,j,work->levels[t.start+k%area]);
                put_lane(io.operand,1,j,(k%area)?t.ac:t.dc);
            },[&](const int32_t *v,int j,int k){
                work->levels[list[k/area]->start+k%area]=int16_t(v[lane_offset(0,j)]);
            },24);
        };
        if(dc_count) {
            dequantize(single,dc_count,1);
            lanes(io,dc_count,cosine_dc,false,[&](int j,int k){
                put_lane(io.operand,0,j,work->levels[single[k]->start]);
            },[&](const int32_t *v,int j,int k){work->levels[single[k]->start]=int16_t(v[lane_offset(0,j)]);},24);
        }
        if(used) {
            dequantize(general,used,n*n);
            io.begin();
            for(int b=0;b<used;++b) for(int j=0;j<n;++j) for(int i=0;i<n;++i)
                put_lane(io.operand,i,b*n+j,work->levels[general[b]->start+j*n+i]);
            const int32_t *row=io.run(type==4?7:(type&2)?4+log:log,24);
            io.begin();
            for(int b=0;b<used;++b) for(int j=0;j<n;++j) for(int i=0;i<n;++i)
                put_lane(io.operand,j,b*n+i,row[lane_offset(i,b*n+j)]);
            io.release(24);
            auto *col=io.run(type==4?8:(type&1)?4+log:log);
            for(int b=0;b<used;++b) for(int j=0;j<n;++j) for(int i=0;i<n;++i)
                work->levels[general[b]->start+j*n+i]=int16_t(col[lane_offset(j,b*n+i)]);
            io.release();
        }
        auto add=[&](const Transform **list,int blocks,bool dc_only) {
            lanes(io,blocks*n*n,type==4?add_lossless:add4+smaller(log,2),false,[&](int j,int k){
                const auto &t=*list[k/(n*n)]; int pos=k%(n*n);
                put_lane(io.operand,0,j,destination(t.plane).at(t.x+pos%n,t.y+pos/n));
                put_lane(io.operand,1,j,work->levels[t.start+(dc_only?0:pos)]);
            },[&](const int32_t *v,int j,int k){
                const auto &t=*list[k/(n*n)]; int pos=k%(n*n);
                destination(t.plane).at(t.x+pos%n,t.y+pos/n)=v[lane_offset(0,j)];
            });
        };
        add(single,dc_count,true);
        add(general,used,false);
    }

    void finish_superblock() {
        for(unsigned level=1;level<=work->last_level;++level) {
            auto &head=work->head[level];
            while(head!=Superblock::end) {
                uint16_t group[8]={head};
                const auto &first=work->records[head];
                head=first.link;
                int count=1;
                auto *link=&head;
                while(*link!=Superblock::end && count<32/first.side()) {
                    auto &t=work->records[*link];
                    if(t.size==first.size && t.pair==first.pair && t.prediction_group()==first.prediction_group()) {
                        group[count++]=*link;
                        *link=t.link;
                    } else link=&t.link;
                }
                reconstruct(group,count);
            }
        }
    }

    void block(const Prediction &b,int q,int level,bool skipped) {
        if(!tile_active || b.tile!=tile.ordinal || b.row<tile.top || b.row>=tile.bottom ||
           b.col<tile.left || b.col>=tile.right) { state->parser.status=VP9_INVALID;return; }
        int row=b.row,col=b.col,bw=b.w,bh=b.h;
        bool inter=b.inter;
        for (int p=0;p<3;++p) {
            int ss=p!=0, w=larger(bw,8)>>ss, h=larger(bh,8)>>ss;
            int x0=col*(8>>ss), y0=row*(8>>ss);
            int n=smaller(4<<b.tx,smaller(w,h));
            if (inter) motion(b,p,x0,y0,w,h);
            if (state->parser.status) return;
            for (int y=0;y<h && y0+y<(mih*(8>>ss));y+=n)
                for (int x=0;x<w && x0+x<(miw*(8>>ss));x+=n) {
                    int sub=b.small() && !p ? 2*(y/4)+x/4 : 3;
                    int mode=p?b.uv:b.mode[sub];
                    int type=frame.lossless?4:(p||inter||n==32)?0:mode_transform[mode];
                    int size=0;
                    while((4<<size)<n) ++size;
                    int edges=(x0+x>tile.left*(8>>ss)) | ((y0+y>0)<<1);
                    if((edges&2) && n==4 && x+n<w) edges|=4;
                    int dc=VIDEO_L1_TABLE(dc_step)[bound(q+state->parser.delta_q[p?1:0],0,255)];
                    int ac=VIDEO_L1_TABLE(ac_step)[bound(q+(p?state->parser.delta_q[2]:0),0,255)];
                    Transform t{uint16_t(x0+x),uint16_t(y0+y),0,uint16_t(dc),uint16_t(ac),
                                Superblock::end,uint8_t(p),uint8_t(size),uint8_t(type),
                                uint8_t(inter?10:mode),uint8_t(inter?0:edges),0};
                    if(!work->enqueue(t)) { state->parser.status=VP9_LIMIT;return; }
                }
        }
        int uv=0,side=smaller(4<<b.tx,smaller(larger(bw,8),larger(bh,8))/2);
        while((4<<uv)<side) ++uv;
        for(int y=row;y<smaller(mih,row+larger(bh/8,1));++y)
            for(int x=col;x<smaller(miw,col+larger(bw/8,1));++x)
                cells[y*miw+x]={uint8_t(bw),uint8_t(bh),b.tx,uint8_t(uv),uint8_t(level),uint8_t(skipped)};
    }

    void filter() {
        for(int sy=0;sy<mih;sy+=8) for(int sx=0;sx<miw;sx+=8)
            for(int p=0;p<3;++p) for(int dir=0;dir<2;++dir) {
                Plane d=destination(p);
                int cell=p?4:8;
                int ex=smaller(sx+8,miw)*cell, ey=smaller(sy+8,mih)*cell;
                for(int a=(dir?sy:sx)*cell;a<(dir?ey:ex);a+=4) {
                    if (!a) continue;
                    int along[32],widths[32],count=0;
                    auto flush=[&]() {
                        if(!count) return;
                        auto *result=io.run(filter_edge,25);
                        for(int j=0;j<count;++j) {
                            int z=along[j],w=widths[j];
                            int radius=w==4?2:w/2-1;
                            for(int i=-radius;i<radius;++i)
                                d.at(dir?z:a+i,dir?a+i:z)=result[lane_offset(8+i,j)];
                        }
                        io.release(25);count=0;
                    };
                    for(int z=(dir?sx:sy)*cell;z<(dir?ex:ey);++z) {
                        int x=dir?z:a,y=dir?a:z,cx=x/cell,cy=y/cell;
                        if(p) { cx&=~1;cy&=~1; }
                        const Cell &c=cells[cy*miw+cx];
                        int n=4<<(p?c.uv:c.tx);
                        int block=larger(dir?c.h:c.w,p?16:8);
                        bool boundary=(a*(p?2:1))%block==0;
                        if(!c.level || (!boundary && (c.skip || a%n))) continue;
                        if(!boundary && p && dir && (miw&1) && cx+1>=miw && ((a/4)&1)) continue;
                        int w=smaller(n,16);
                        if(w==4 && !(a%32)) w=8;
                        if(w==16 && p && a/cell==(dir?mih:miw)-1) w=8;
                        int sharp=frame.sharp;
                        int lim=larger(1,c.level>>(sharp?1+(sharp>4):0));
                        if(sharp) lim=smaller(lim,9-sharp);
                        if(!count) io.begin();
                        along[count]=z;widths[count]=w;
                        for(int i=-8;i<8;++i) put_lane(io.operand,8+i,count,d.sample(dir?z:a+i,dir?a+i:z));
                        put_lane(io.operand,16,count,lim);put_lane(io.operand,17,count,2*(c.level+2)+lim);
                        put_lane(io.operand,18,count,c.level>>4);put_lane(io.operand,19,count,w);
                        if(++count==32) flush();
                    }
                    flush();
                }
            }
    }
};

static void recon_superblock(Frame *f,int finish) {
    auto &d=*static_cast<Decoder *>(f->opaque);
    if(finish) d.finish_superblock();
    else d.work->begin();
}
static void recon_header(Frame *f,int existing) {
    auto &d=*static_cast<Decoder *>(f->opaque);
    const auto &sz=existing>=0?f->s->reference[existing]:f->s->size;
    PictureRecord r{};
    r.width=sz.width;r.height=sz.height;r.action=existing>=0?3:f->key?0:f->intra?1:2;
    r.display=existing>=0 || f->show;
    if(existing>=0) r.existing=existing;
    else {
        r.refresh=f->refresh_mask;r.level=f->s->lf_level;r.sharp=f->s->lf_sharpness;r.lossless=f->lossless;
        if(r.action==2) for(int i=0;i<3;++i) r.reference[i]=f->ref_index[i+1];
    }
    d.frame=r;d.width=r.width;d.height=r.height;
    d.pitch=(d.width+63)&~63;d.rows=(d.height+63)&~63;
    d.miw=(d.width+7)/8;d.mih=(d.height+7)/8;
    if(pages(3*d.pitch*d.rows/2)>d.io.frame_pages) f->s->status=VP9_LIMIT;
}
static void recon_tile(Frame *f,unsigned ordinal,int top,int bottom,int finish) {
    auto &d=*static_cast<Decoder *>(f->opaque);
    if(!finish) d.tile={ordinal,uint16_t(top),uint16_t(bottom),uint16_t(f->tile_left),uint16_t(f->tile_right)};
    d.tile_active=!finish;
}
static void recon_block(Frame *f,const Vp9Mi *m,int y,int x,int coded_skip,int q) {
    auto &d=*static_cast<Decoder *>(f->opaque);
    Prediction b{};
    b.tile=d.tile.ordinal;b.row=y;b.col=x;b.w=4<<log_w[m->size];b.h=4<<log_h[m->size];
    b.segment=m->segment;b.coded_skip=coded_skip;b.tx=m->tx;b.inter=m->ref[0]>0;
    b.uv=m->uv;b.ref[0]=larger(0,m->ref[0]);b.ref[1]=larger(0,m->ref[1]);b.filter=m->filter;
    for(int k=0;k<4;++k) {
        b.mode[k]=m->mode[k];
        for(int r=0;r<2;++r) if(b.ref[r]) {
            b.mv[k][r][0]=m->mv[r][k].y;b.mv[k][r][1]=m->mv[r][k].x;
        }
    }
    int level=f->s->lf_level;
    if(feature(f,m,ALT_LF)) level=bound((f->s->seg_absolute?0:level)+f->s->feature[b.segment][ALT_LF],0,63);
    if(f->s->lf_delta_enabled) {
        int delta=f->s->lf_ref[b.ref[0]];
        if(b.inter) delta+=f->s->lf_mode[b.mode[3]!=ZERO];
        level=bound(level+delta*(1<<(f->s->lf_level>>5)),0,63);
    }
    d.block(b,q,level,b.inter && m->skip);
}
}
