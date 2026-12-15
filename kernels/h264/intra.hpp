// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Intra prediction methods of Decoder. Block coordinates are relative to the macroblock.
static int order(int x,int y) { return 8*(y/2)+4*(x/2)+2*(y&1)+(x&1); }

bool available(const Slice &s,int p,int x,int y,int cur_order) const {
    int side=p?8:16;
    if(x<0 || y<0 || x>=cols*side || y>=rows*side) return false;
    unsigned addr=(y/side)*cols+x/side;
    if(addr==s.addr) return !p && order(x%16/4,y%16/4)<cur_order;
    return addr>=scratch->slice.first && addr<s.addr && (!scratch->slice.constrained || mb[addr].kind<=3);
}

void gather(const Slice &s,IntraBlock &job) {
    int p=job.plane,n=job.n,x=job.x,y=job.y;
    Plane &d=job.dest;
    Edges &e=job.edges;
    int scan=order(job.bx/4,job.by/4);
    e.has_top=available(s,p,x,y-1,scan);e.has_left=available(s,p,x-1,y,scan);
    bool corner=available(s,p,x-1,y-1,scan);
    e.corner=corner?d.at(x-1,y-1):128;
    for(int i=0;i<n;++i) {
        e.top[i]=e.has_top?d.at(x+i,y-1):128;
        e.left[i]=e.has_left?d.at(x-1,y+i):128;
    }
    bool right=e.has_top && available(s,p,x+n,y-1,scan);
    for(int i=n;i<2*n;++i) e.top[i]=right?d.at(x+i,y-1):e.top[n-1];
    if(n!=8 || p) return;
    Edges raw=e;
    lanes(io,25,6,false,[&](int j,int k) {
        int v[3];
        if(k==24) {
            v[0]=raw.has_left?raw.left[0]:raw.corner;v[1]=raw.corner;
            v[2]=raw.has_top?raw.top[0]:raw.corner;
        } else {
            int i=k<16?k:k-16,cap=k<16?15:7;
            auto *side=k<16?raw.top:raw.left;
            v[0]=i?side[i-1]:corner?raw.corner:side[0];v[1]=side[i];v[2]=side[smaller(i+1,cap)];
        }
        for(int i=0;i<3;++i) put_lane(io.operand,i,j,v[i]);
    },[&](const int32_t *v,int j,int k){
        int value=v[lane_offset(0,j)];
        if(k==24) e.corner=value;else if(k<16) e.top[k]=value;else e.left[k-16]=value;
    });
}

void predict_group(const Slice &s,IntraBlock **jobs,int count,bool bypass) {
    int n=jobs[0]->n,kind=jobs[0]->kind(),area=n*n;
    bool chroma=jobs[0]->plane!=0;
    for(int b=0;b<count;++b) gather(s,*jobs[b]);
    if(kind==IntraBlock::dc_mode) {
        int span=chroma?4:n,groups=chroma?4:1;
        lanes(io,count*groups,span==4?7:span==8?8:9,true,[&](int j,int k){
            auto &e=jobs[k/groups]->edges;
            int u=(k%groups)%2,v=(k%groups)/2;
            bool top=e.has_top && (!chroma || !e.has_left || !v || u);
            bool left=e.has_left && (!chroma || !e.has_top || !u || v);
            for(int i=0;i<span;++i) {
                int t=e.top[4*u+i],l=e.left[4*v+i];
                put_lane(io.operand,i,j,top?t:left?l:128);
                put_lane(io.second,i,j,left?l:top?t:128);
            }
        },[&](const int32_t *v,int j,int k){jobs[k/groups]->params[k%groups]=v[lane_offset(0,j)];});
    } else if(kind==IntraBlock::plane_mode) {
        lanes(io,count,n==8?17:18,true,[&](int j,int k){
            auto &e=jobs[k]->edges;
            for(int i=0;i<n;++i) {
                put_lane(io.operand,i,j,e.top[i]);put_lane(io.second,i,j,e.left[i]);
            }
            put_lane(io.operand,16,j,e.corner);
        },[&](const int32_t *v,int j,int k){
            for(int i=0;i<3;++i) jobs[k]->params[i]=v[lane_offset(i,j)];
        });
    }
    if(bypass && kind==IntraBlock::axis) {
        for(int line=1;line<n;++line) {
            auto index=[&](int k) {
                const auto &job=*jobs[k/n];
                return job.residual_index(job.vertical()?k%n:line,job.vertical()?line:k%n);
            };
            lanes(io,count*n,20,false,[&](int j,int k){
                const auto &job=*jobs[k/n];int pos=index(k);
                put_lane(io.operand,0,j,residual[pos]);
                put_lane(io.operand,1,j,residual[pos-(job.vertical()?job.pitch():1)]);
            },[&](const int32_t *v,int j,int k){residual[index(k)]=v[lane_offset(0,j)];});
        }
    }
    if(kind==IntraBlock::plane_mode || kind==IntraBlock::angular) {
        lanes(io,count*area,kind==IntraBlock::plane_mode?19:6,false,[&](int j,int k){
            auto &job=*jobs[k/area];int x=k%n,y=(k%area)/n;
            if(kind==IntraBlock::plane_mode) {
                int mid=n/2-1;
                put_lane(io.operand,0,j,job.params[0]);put_lane(io.operand,1,j,job.params[1]);
                put_lane(io.operand,2,j,x-mid);put_lane(io.operand,3,j,job.params[2]);put_lane(io.operand,4,j,y-mid);
            } else {
                int v[3];direction(job.edges,job.mode,x,y,n,false,v);
                for(int i=0;i<3;++i) put_lane(io.operand,i,j,v[i]);
            }
        },[&](const int32_t *v,int j,int k){jobs[k/area]->sample(k%n,(k%area)/n)=v[lane_offset(0,j)];});
    }
    lanes(io,count*area,5,false,[&](int j,int k){
        auto &job=*jobs[k/area];int x=k%n,y=(k%area)/n;
        int pred=kind==IntraBlock::axis?(job.vertical()?job.edges.top[x]:job.edges.left[y]):
                 kind==IntraBlock::dc_mode?job.params[chroma?2*(y/4)+x/4:0]:job.sample(x,y);
        put_lane(io.operand,0,j,pred);put_lane(io.operand,1,j,residual[job.residual_index(x,y)]);
    },[&](const int32_t *v,int j,int k){jobs[k/area]->sample(k%n,(k%area)/n)=v[lane_offset(0,j)];});
}

void predict_intra(const Slice &s,const H264Mb &m,bool bypass) {
    int count=0,max_level=1,owners[4][4]{};
    auto append=[&](int p,int bx,int by,int n,int mode){
        auto &j=intra_blocks[count++];
        j.plane=p;j.bx=bx;j.by=by;j.n=n;j.mode=mode;
        int pitch=j.pitch();
        j.x=int(s.addr%cols)*pitch+bx;j.y=int(s.addr/cols)*pitch+by;
        j.dest=plane(pic,p,16*cols,16*rows,16*cols,16*rows);
        int prior=0,scan=order(bx/4,by/4);
        auto include=[&](int x,int y) {
            if(!p && x>=0 && x<16 && y>=0 && y<16 && order(x/4,y/4)<scan)
                prior=larger(prior,owners[y/4][x/4]);
        };
        if(!p) {
            for(int i=0;i<n;i+=4) { include(bx-1,by+i);include(bx+i,by-1); }
            include(bx-1,by-1);
            if(available(s,p,j.x+n,j.y-1,scan)) for(int i=n;i<2*n;i+=4) include(bx+i,by-1);
            for(int y=by;y<by+n;y+=4) for(int x=bx;x<bx+n;x+=4) owners[y/4][x/4]=prior+1;
        }
        j.level=prior+1;max_level=larger(max_level,j.level);
    };
    if(m.intra==2) append(0,0,0,16,m.cell[0].mode);
    else for(int g=0;g<4;++g) for(int b=0;b<(m.tx8?1:4);++b) {
        int x=8*(g&1)+4*(b&1),y=8*(g/2)+4*(b/2);
        append(0,x,y,m.tx8?8:4,m.cell[4*(y/4)+x/4].mode);
    }
    append(1,0,0,8,m.chroma);
    append(2,0,0,8,m.chroma);
    for(int level=1;level<=max_level;++level) for(int i=0;i<count;++i) {
        auto &first=intra_blocks[i];
        if(first.level!=level) continue;
        IntraBlock *group[18];int members=0;
        for(int k=i;k<count;++k) {
            auto &j=intra_blocks[k];
            if(j.level==level && j.n==first.n && (!j.plane)==(!first.plane) && j.kind()==first.kind()) {
                group[members++]=&j;j.level=0;
            }
        }
        predict_group(s,group,members,bypass);
    }
}
