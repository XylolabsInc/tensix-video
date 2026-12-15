// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once
#include "picture.hpp"

namespace video {
inline void put_lane(int32_t *tile,int position,int lane,int value) {
    tile[lane_offset(position,lane)]=value;
}

template<class IO,class Gather,class Scatter>
void lanes(IO &io,int count,int op,bool two,Gather gather,Scatter scatter,int output=16) {
    for(int base=0;base<count;base+=32) {
        int active=smaller(32,count-base);
        io.begin(two);
        for(int j=0;j<active;++j) gather(j,base+j);
        const int32_t *tile=io.run(op,output);
        for(int j=0;j<active;++j) scatter(tile,j,base+j);
        io.release(output);
    }
}

inline void direction(const Edges &e,int mode,int x,int y,int n,bool vp9,int v[3]) {
    // Supply operands for (a+2b+c+2)>>2. Repeated operands also encode a copy or mean.
    int a,b,c;
    if(mode==3) {
        int i=x+y,cap=2*n-1;
        if(vp9 && i+2>cap) i=cap;
        a=e.top[i]; b=e.top[smaller(i+1,cap)];c=e.top[smaller(i+2,cap)];
    } else if(mode==4) {
        int i=x-y;
        a=e.edge(i-1,false);b=e.edge(i,false);c=e.edge(i+1,false);
    } else if(mode==5 || mode==6) {
        bool reverse=mode==6;
        int z=reverse?2*y-x:2*x-y;
        if(z>=0 && !(z&1)) {
            a=c=e.edge(z/2,reverse);b=e.edge(z/2+1,reverse);
        } else {
            int i=z<0?z+1:(z+1)/2;
            a=e.edge(i-1,reverse);b=e.edge(i,reverse);c=e.edge(i+1,reverse);
        }
    } else {
        bool horizontal=mode==8;
        int i=horizontal?y+x/2:x+y/2, cap=horizontal?n-1:2*n-1;
        const int *side=horizontal?e.left:e.top;
        a=side[smaller(i,cap)]; b=side[smaller(i+1,cap)];
        c=((horizontal?x:y)&1)?side[smaller(i+2,cap)]:a;
    }
    v[0]=a;v[1]=b;v[2]=c;
}
}
