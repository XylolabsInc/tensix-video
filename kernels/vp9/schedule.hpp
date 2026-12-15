// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Included inside the VP9 namespace.
struct Transform {
    uint16_t x, y, start, dc, ac, link;
    uint8_t plane, size, pair, predictor, edges, residual;
    int side() const { return 4 << size; }
    int prediction_group() const {
        return predictor==10?3:predictor==9?2:predictor!=0;
    }
};
static_assert(sizeof(Transform)==18);

struct Superblock {
    static constexpr uint16_t end=65535, pending=0x8000;
    Transform records[384];
    int16_t levels[6144];
    uint16_t owner[3][16][16], head[385];
    unsigned used, count, last_level;

    void begin() {
        used=count=last_level=0;
        fill_bytes(owner,sizeof(owner));
        fill_bytes(head,sizeof(head),255);
    }
    uint16_t &cell(int p,int x,int y) {
        int mask=p?7:15;
        return owner[p][(y/4)&mask][(x/4)&mask];
    }
    // A pending cell holds the coefficient allocation until its transform record arrives.
    int allocation(int p,int x,int y,unsigned n) {
        auto &tag=cell(p,x,y);
        if(tag&pending) return tag-pending;
        if(used+n*n>6144) return -1;
        int start=used;
        used+=n*n;
        fill_bytes(levels+start,n*n*sizeof(int16_t));
        tag=pending+start;
        return start;
    }
    int producer(int p,int x,int y,int origin_x,int origin_y) {
        int span=p?32:64;
        if(x<origin_x || y<origin_y || x>=origin_x+span || y>=origin_y+span) return 0;
        auto value=cell(p,x,y);
        return value&pending?0:value;
    }
    bool enqueue(Transform record) {
        int p=record.plane,x=record.x,y=record.y,n=record.side();
        int first=cell(p,x,y);
        if(record.predictor==10 && !(first&pending)) return true;
        if(count==384) return false;
        int start=allocation(p,x,y,n);
        if(start<0) return false;
        record.start=start;
        record.residual=levels[start]!=0;
        for(int i=1;i<n*n;++i) if(levels[start+i]) { record.residual=2;break; }
        int origin_x=x&-(p?32:64),origin_y=y&-(p?32:64),prior=0;
        auto include=[&](int px,int py){prior=larger(prior,producer(p,px,py,origin_x,origin_y));};
        if(record.predictor<10) {
            if(record.edges&1) for(int i=0;i<n;i+=4) include(x-1,y+i);
            if(record.edges&2) for(int i=0;i<n;i+=4) include(x+i,y-1);
            if((record.edges&3)==3) include(x-1,y-1);
            if(record.edges&4) include(x+n,y-1);
        }
        unsigned level=prior+1;
        for(int j=0;j<n;j+=4) for(int i=0;i<n;i+=4) cell(p,x+i,y+j)=level;
        if(last_level<level) last_level=level;
        record.link=head[level];
        head[level]=count;
        records[count++]=record;
        return true;
    }
};
