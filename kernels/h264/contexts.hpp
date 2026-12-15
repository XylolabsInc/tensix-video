// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Ordered parser records. Only the signaled command and list entry prefixes are live.
struct __attribute__((packed)) Marking {
    uint8_t operation;
    uint32_t difference,index;
};

struct __attribute__((packed)) PictureContext {
    uint16_t cols,rows,crop[4];
    int32_t identity;
    uint32_t number;
    int32_t top,bottom;
    uint32_t modulus;
    uint8_t gaps,poc_type,priority,idr,discard_prior,long_term,max_refs,reorder,buffering,adaptive,count;
    Marking commands[H264_MAX_MMCO];

    void set(const Slice &s) {
        const auto &ps=*s.sps;
        const auto &p=s.pic;
        cols=ps.width;rows=ps.height;
        for(int i=0;i<4;++i) crop[i]=ps.crop[i];
        identity=s.s->frame+1;number=p.number;top=p.top;bottom=p.bottom;
        modulus=1u<<ps.log_frame_num;gaps=ps.gaps;poc_type=ps.poc_type;
        priority=p.priority;idr=p.idr;discard_prior=p.discard_prior;long_term=p.long_term;
        int max=dpb_limit(ps);
        max_refs=ps.max_refs;buffering=ps.restriction?larger(ps.buffering,1):max;
        reorder=ps.restriction?ps.reorder:ps.profile==100 && (ps.constraints&16)?0:max;
        adaptive=p.adaptive;count=0;
        while(count<H264_MAX_MMCO && p.mark[count].op) {
            const auto &m=p.mark[count];
            uint32_t index=m.op==2 || m.op==4 || m.op==6?m.a:m.b;
            commands[count++]={uint8_t(m.op),m.op==1 || m.op==3?m.a:0,index};
        }
    }
    bool marking_reset() const {
        for(unsigned i=0;i<count;++i) if(commands[i].operation==5) return true;
        return false;
    }
};

struct __attribute__((packed)) ListEntry {
    int32_t id,poc,long_index;
    int16_t weight[3][2];
};

struct __attribute__((packed)) SliceContext {
    uint32_t first;
    uint8_t type,constrained,bypass,weight_mode;
    int8_t qp_offset[2];
    uint8_t disable;
    int8_t alpha_offset,beta_offset;
    uint8_t matrix4[6][16],matrix8[2][64],denom[2],count[2];
    ListEntry entries[2*H264_REF_LIST];
    const ListEntry &reference(int l,int i) const { return entries[(l?count[0]:0)+i]; }

    void set(const Slice &s,const Scaling &scaling) {
        first=s.first;type=s.type;constrained=s.pps->constrained;bypass=s.sps->transform_bypass;
        weight_mode=s.type==B_SLICE?s.pps->bipred:s.type==P_SLICE?s.pps->weighted:0;
        for(int i=0;i<2;++i) {
            qp_offset[i]=s.pps->chroma_qp[i];denom[i]=s.denom[i];count[i]=s.ref_count[i];
        }
        disable=s.disable;alpha_offset=s.alpha;beta_offset=s.beta;
        for(int i=0;i<6;++i) for(int k=0;k<16;++k) matrix4[i][k]=scaling.weight[i][scan4[k]];
        for(int i=0;i<2;++i) for(int k=0;k<64;++k) matrix8[i][k]=scaling.weight[6+i][scan8[k]];
        for(int l=0;l<2;++l) for(int i=0;i<count[l];++i) {
            auto &e=entries[(l?count[0]:0)+i];
            int idx=s.lists[l][i];
            e.id=-1;e.poc=0;e.long_index=-1;
            if(idx>=0) {
                const auto &r=s.s->dpb[idx];
                e.id=r.missing?-2-r.number:int32_t(r.id);e.poc=r.poc;e.long_index=r.long_index;
            }
            for(int p=0;p<3;++p) {
                e.weight[p][0]=weight_mode==1?s.weight[l][i][p][0]:1;
                e.weight[p][1]=weight_mode==1?s.weight[l][i][p][1]:0;
            }
        }
    }
};
static_assert(sizeof(Marking)==9 && offsetof(PictureContext,commands)==43);
static_assert(sizeof(ListEntry)==24 && offsetof(SliceContext,entries)==241);
