#pragma once
#include "rm27/detector.hpp"
namespace rm27::detail {
// Reject isolated color aliases at monochrome step edges. The four green samples
// around an R/B photosite and four diagonal opposite-color sites estimate neutral
// radiance at that same point; two neighbors must support the sign of the chroma.
inline void suppressAliases(const cv::Mat& src,cv::Mat& mask,int step,bool red,int th,int start,int end) {
    const int shift=red?0:1;
    const int w=mask.cols;
    for(int v=start;v<end;++v){
        int y=v*step+shift;
        auto dst=mask.ptr(v);
        if(y<2 || y>=src.rows-2) continue;
        const auto a=src.ptr(y-1), b=src.ptr(y), c=src.ptr(y+1);
        const auto top=src.ptr(y-2),bot=src.ptr(y+2);
        for(int u=0;u<w;++u){
            if(!dst[u]) continue;
            int x=u*step+shift;
            if(x<2 || x>=src.cols-2) continue;
            int G=b[x-1]+b[x+1]+a[x]+c[x];
            int O=a[x-1]+a[x+1]+c[x-1]+c[x+1];
            int P=4*b[x]+top[x]+bot[x]+b[x-2]+b[x+2];
            if(P-2*std::max(G,O)<6*th) dst[u]=0;
        }
    }
}
}
