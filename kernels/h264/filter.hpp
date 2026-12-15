// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Included inside the codec namespace.
struct Record {
    int16_t mv[2][16][2];
    int32_t id[2][4];
    int8_t ref[2][16];
    uint8_t delta[2][16][2];
    int8_t mode[16], mode16, chroma;
    uint8_t nz[24], dc, pattern, direct, qp, tx8, kind;
};
struct Filter {
    uint32_t slice;
    uint8_t qp[3],disable;
    int8_t a,b;
    uint8_t pad[2];
};
static_assert(sizeof(Record)==304 && sizeof(Filter)==12);

inline int strength(const Record &a, int i, const Record &b, int j, bool boundary) {
    if(a.kind<=3 || b.kind<=3) return boundary?4:3;
    auto nz=[](const Record &m,int k) {
        if(!m.tx8) return int(m.nz[k]);
        int top=(k&8)|(k&2);
        return m.nz[top]|m.nz[top+1]|m.nz[top+4]|m.nz[top+5];
    };
    if(nz(a,i)||nz(b,j)) return 2;
    for(int swap=0;swap<2;++swap) {
        bool match=true;
        for(int l=0;l<2;++l) {
            int r=l^swap;
            int ai=a.id[l][(i/8)*2+(i%4)/2], bj=b.id[r][(j/8)*2+(j%4)/2];
            if(ai!=bj || (ai!=-1 && (magnitude(a.mv[l][i][0]-b.mv[r][j][0])>=4 ||
                                      magnitude(a.mv[l][i][1]-b.mv[r][j][1])>=4))) match=false;
        }
        if(match) return 0;
    }
    return 1;
}

inline void deblock(Transport &io,uint8_t *pic,int cols,int rows,const Record *mb,const Filter *filters) {
    int w=16*cols,h=16*rows;
    for(int my=0;my<rows;++my) for(int mx=0;mx<cols;++mx) {
        int current=my*cols+mx;
        auto &m=mb[current];
        auto &f=filters[current];
        if(f.disable==1) continue;
        for(int dir=0;dir<2;++dir) {
            io.begin(true);
            uint8_t *center[32];
            int steps[32],sides[32],prior_bytes[32];
            for(int j=0;j<32;++j) {
                int p=j<16?0:j<24?1:2;
                int along=j-(p?16+8*(p-1):0),side=p?8:16;
                int x=side*mx+(dir?along:0),y=side*my+(dir?0:along);
                Plane d=plane(pic,p,w,h,w,h);
                center[j]=&d.at(x,y);steps[j]=dir?d.pitch:1;sides[j]=side;
                prior_bytes[j]=(dir?my:mx)?3:0;
                for(int i=0;i<20;++i)
                    put_lane(io.operand,i,j,d.sample(x+(dir?0:i-4),y+(dir?i-4:0)));
                put_lane(io.second,16,j,p?-1:0);
                for(int line=0;line<4;++line) {
                    int edge=p?2*line:line;
                    int bs=0,ia=0,ib=0;
                    if(edge<4 && !(!edge && (dir?my:mx)==0) && !((edge&1) && m.tx8)) {
                        int prior=edge?current:current-(dir?cols:1);
                        auto &pf=filters[prior];
                        if(f.disable!=2 || f.slice==pf.slice) {
                            int seg=along/(p?2:4);
                            int qcell=dir?edge*4+seg:4*seg+edge;
                            int pcell=qcell+(edge?-1:3)*(dir?4:1);
                            bs=strength(mb[prior],pcell,m,qcell,edge==0);
                            int qmean=avg(pf.qp[p],f.qp[p]);
                            ia=bound(qmean+f.a,0,51);ib=bound(qmean+f.b,0,51);
                        }
                    }
                    put_lane(io.second,4*line,j,bs);put_lane(io.second,4*line+1,j,VIDEO_L1_TABLE(alpha)[ia]);
                    put_lane(io.second,4*line+2,j,VIDEO_L1_TABLE(beta)[ib]);
                    put_lane(io.second,4*line+3,j,(bs==1?VIDEO_L1_TABLE(tc1):bs==2?VIDEO_L1_TABLE(tc2):VIDEO_L1_TABLE(tc3))[ia]);
                }
            }
            auto *v=io.run(21);
            for(int j=0;j<32;++j) for(int i=-prior_bytes[j];i<smaller(sides[j],15);++i)
                center[j][i*steps[j]]=v[lane_offset(i+3,j)];
            io.release();
        }
    }
}
