// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Included inside the codec namespace.
inline int chroma_qp(int q, int offset) {
    static constexpr int curve[]={29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39};
    int i=bound(q+offset,0,51);
    return i<30?i:curve[i-30];
}

struct Scaling {
    uint8_t weight[8][64];
    void resolve(const H264Sps &s, const H264Pps &p) {
        uint8_t seq[8][64];
        for(int i=0;i<8;++i) {
            bool big=i>=6, intra=i<3 || i==6, root=i==0 || i==3 || big;
            unsigned count=big?64:16;
            const auto *scan=big?scan8:scan4;
            const auto *def=big?(intra?VIDEO_L1_TABLE(default8_intra):VIDEO_L1_TABLE(default8_inter)):(intra?VIDEO_L1_TABLE(default4_intra):VIDEO_L1_TABLE(default4_inter));
            for(unsigned k=0;k<count;++k) {
                auto val=[&](const H264Scaling &l) { return l.use_default?def[k]:l.values[k]; };
                int pos=scan[k];
                seq[i][pos]=s.scaling[i].present?val(s.scaling[i]):
                    !s.matrix_present?16:root?def[k]:seq[i-1][pos];
                weight[i][pos]=p.scaling[i].present?val(p.scaling[i]):
                    !p.matrix_present?seq[i][pos]:!root?weight[i-1][pos]:
                    s.matrix_present?seq[i][pos]:def[k];
            }
        }
    }
    int factor(int list,int i,int j,int qp) const {
        static constexpr int small[6][3]={{10,16,13},{11,18,14},{13,20,16},{14,23,18},{16,25,20},{18,29,23}};
        static constexpr int big[6][6]={{20,18,32,19,25,24},{22,19,35,21,28,26},{26,23,42,24,33,31},
                                         {28,25,45,26,35,33},{32,28,51,30,40,38},{36,32,58,34,46,43}};
        if(list<6) {
            int k=(i&1)==(j&1)?(i&1):2;
            return weight[list][j*4+i]*small[qp%6][k];
        }
        int x=i&3,y=j&3;
        int k=x==0&&y==0?0:(x&y&1)?1:x==2&&y==2?2:
              ((x==0&&(y&1)) || (y==0&&(x&1)))?3:
              ((x==0&&y==2) || (y==0&&x==2))?4:5;
        return weight[list][j*8+i]*big[qp%6][k];
    }
};
