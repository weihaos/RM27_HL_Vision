#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rm27::detail {
// A radius-r square dilation followed by 8-connectivity joins original
// pixels iff their Chebyshev distance is <= 2r+1 (transitive closure).
// Link runs directly; dilate only the bounding boxes of the resulting sets.
class Candidates {
    struct Run { int left,right,parent; cv::Rect box; };
    std::vector<Run> runs;
    std::vector<int> rows;
    std::vector<cv::Rect> out;

    int root(int i) {
        while(runs[i].parent!=i){
            i=runs[i].parent=runs[runs[i].parent].parent;
        }
        return i;
    }
    void join(int i,int j){
        i=root(i);j=root(j);
        if(i==j) return;
        if(i>j) std::swap(i,j);
        runs[j].parent=i;
        runs[i].box |= runs[j].box;
    }
    void scanRow(const uchar* p,int w,int y,int gap){
        int a=-1,b=-1;
        auto flush=[&](){
            runs.push_back({a,b,int(runs.size()),{a,y,b-a+1,1}});
        };
        auto add=[&](int lo,int hi){
            if(a<0) a=lo;
            else if(lo>b+gap) {flush();a=lo;}
            b=hi;
        };
        int x=0;
#if defined(__AVX2__)
        const auto z=_mm256_setzero_si256();
        for(;x+32<=w;x+=32){
            auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+x));
            uint32_t bits=~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,z)));
            while(bits){
                int first=__builtin_ctz(bits);
                uint32_t tail=bits+(uint32_t(1)<<first);
                int end=tail ? __builtin_ctz(tail) : 32;
                add(x+first,x+end-1);
                bits&=tail;
            }
        }
#else
        for(;x+8<=w;x+=8){
            uint64_t word;
            std::memcpy(&word,p+x,sizeof(word));
            if(word) for(int k=0;k<8;++k) if(p[x+k]) add(x+k,x+k);
        }
#endif
        for(;x<w;++x) if(p[x]) add(x,x);
        if(a>=0) flush();
    }
public:
    const std::vector<cv::Rect>& extract(const cv::Mat& mask,int step) {
        runs.clear();out.clear();rows.resize(mask.rows+1);
        int r=std::max(1,3/step), gap=2*r+1;
        for(int y=0;y<mask.rows;++y){
            int first=rows[y]=int(runs.size());
            scanRow(mask.ptr(y),mask.cols,y,gap);
            int end=rows[y+1]=int(runs.size());
            if(first==end) continue;
            for(int k=std::max(0,y-gap);k<y;++k){
                int j=rows[k],stop=rows[k+1];
                for(int i=first;i<end && j<stop;++i){
                    while(j<stop && runs[j].right+gap<runs[i].left) ++j;
                    for(int h=j;h<stop && runs[h].left<=runs[i].right+gap;++h)
                        join(i,h);
                }
            }
        }
        cv::Rect bounds{0,0,mask.cols,mask.rows};
        for(int i=0;i<int(runs.size());++i){
            if(runs[i].parent!=i) continue;
            auto b=runs[i].box;
            b.x-=r;b.y-=r;b.width+=2*r;b.height+=2*r;
            b &= bounds;
            // Match external-only contours for isolated glyphs inside a frame.
            // Cap the containment search on heavily cluttered masks.
            bool inside=false;
            for(size_t k=0;k<std::min<size_t>(out.size(),32);++k){
                auto a=out[k];
                if(a.x<=b.x && a.x+a.width>=b.x+b.width && a.y+a.height>=b.y+b.height){
                    inside=true;break;
                }
            }
            if(!inside) out.push_back(b);
        }
        std::reverse(out.begin(),out.end());
        return out;
    }
};
}
