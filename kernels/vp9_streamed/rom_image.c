// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

/* Format the specification tables for one upload to every L1 shard. */
#include <stdio.h>
#include <string.h>
#include "frame.h"
#include "vp9/tables.c"
#include "quant_tables.h"

int main(void) {
    StaticTables t={0};
    t.defaults=vp9_defaults;
    memcpy(t.inv_map,vp9_inv_map,sizeof(t.inv_map));
    memcpy(t.partition,vp9_intra_partition,sizeof(t.partition));
    memcpy(t.y,vp9_intra_y,sizeof(t.y));
    memcpy(t.uv,vp9_intra_uv,sizeof(t.uv));
    for (unsigned prob=1; prob<256; ++prob) {
        unsigned row=(prob-1)/2;
        for (unsigned k=0; k<8; ++k) {
            unsigned lo=vp9_pareto[row][k];
            t.pareto[prob][k]=prob&1 ? lo : (lo+vp9_pareto[row+1][k])/2;
        }
    }
    memcpy(t.dc,dc_step,sizeof(t.dc));
    memcpy(t.ac,ac_step,sizeof(t.ac));
    unsigned offset=0;
    for (unsigned tx=0;tx<4;++tx) {
        unsigned n=16u<<(2*tx);
        for (unsigned type=0;type<3;++type) {
            if (!vp9_scans[tx][type]) { t.scan_offset[tx][type]=UINT16_MAX; continue; }
            t.scan_offset[tx][type]=offset;
            unsigned side=4u<<tx;
            for (unsigned c=0; c<n; ++c) {
                unsigned pos=vp9_scans[tx][type][c], x=pos%side, y=pos/side;
                unsigned left=x ? pos-1 : pos, above=y ? pos-side : pos;
                unsigned a=!x ? above : !y || type==1 ? left : above;
                unsigned b=!y ? left : !x || type==2 ? above : left;
                unsigned band=c==0 ? 0 : c<3 ? 1 : c<6 ? 2 : c<10 ? 3 :
                              c<(tx ? 21u : 13u) ? 4 : 5;
                t.scan[offset+c]=(ScanStep){pos,a,b,band*6*3,0};
            }
            offset+=n;
        }
    }
    return fwrite(&t,sizeof(t),1,stdout)!=1;
}

