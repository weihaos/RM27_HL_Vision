#pragma once
#include "rm27/detector.hpp"
#include <cstring>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
namespace rm27::detail {
// Reject aliases at monochrome edges. The four green sites around an R/B pixel
// and the four opposite-color diagonals estimate neutral radiance at its center.
// Only visit flagged sites, skipping empty spans of 32 mask bytes.
inline void suppressAliases(const cv::Mat& src,cv::Mat& mask,int step,bool red,int th,int start,int end) {
    const int shift=red?0:1;
    const int w=mask.cols;
    for(int v=start;v<end;++v){
        int y=v*step+shift;
        auto dst=mask.ptr(v);
        if(y<2 || y>=src.rows-2) continue;
        const auto a=src.ptr(y-1), b=src.ptr(y), c=src.ptr(y+1);
        const auto top=src.ptr(y-2),bot=src.ptr(y+2);
        auto check=[&](int u){
            int x=u*step+shift;
            if(x<2 || x>=src.cols-2) return;
            int G=b[x-1]+b[x+1]+a[x]+c[x];
            int O=a[x-1]+a[x+1]+c[x-1]+c[x+1];
            int P=4*b[x]+top[x]+bot[x]+b[x-2]+b[x+2];
            if(P-2*std::max(G,O)<6*th) dst[u]=0;
        };
        int u=0;
#if defined(__AVX2__)
        for(;u+32<=w;u+=32){
            auto maskBytes=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+u));
            unsigned bits=static_cast<unsigned>(_mm256_movemask_epi8(maskBytes));
            while(bits){ check(u+__builtin_ctz(bits)); bits&=bits-1; }
        }
#endif
        for(;u<w;++u) if(dst[u]) check(u);
    }
}
}
