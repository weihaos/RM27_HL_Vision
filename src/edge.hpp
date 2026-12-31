#pragma once
#include "geometry.hpp"
namespace rm27::detail {
// Estimate the midpoints of both half-height flanks. A saturated plateau
// has an ill-defined maximum but can still have two steep, measurable edges.
inline Quad flankCenters(const cv::Mat& light, const Quad& q){
    P a[4], v[4];
    for(int i=0;i<4;++i){
        P start=q[i], d=q[(i+1)%4]-start;
        P n=P(-d.y,d.x)/length(d);
        float step=std::clamp(.014f*length(q[(i+3)%4]-start),.40f,1.1f);
        float sw=0, sx=0, sy=0, sxx=0, sxy=0;
        for(int j=-7;j<=7;++j){
            float x=j*.05f;
            P p=start+d*(.5f+x);
            float s[13];
            for(int k=0;k<13;++k) s[k]=value(light,p+n*((k-6)*step));
            int peak=std::max_element(s+4,s+9)-s;
            float floor=std::max(s[0],s[12]);
            float contrast=s[peak]-floor;
            if(contrast<35) continue;
            float target=floor+.5f*contrast;
            int l=peak,r=peak;
            while(l>0 && s[l]>target) --l;
            while(r<12 && s[r]>target) ++r;
            if(l>=peak||r<=peak) continue;
            float left=l+(target-s[l])/(s[l+1]-s[l]);
            float right=r-(target-s[r])/(s[r-1]-s[r]);
            float mid=(left+right-12)*(.5f*step);
            float w=std::min(1.f,contrast/125)/(1+mid*mid*2);
            sw+=w;sx+=x*w;sy+=mid*w;sxy+=x*w*mid;sxx+=x*x*w;
        }
        float slope=0, off=0;
        if(sw>=4 && sw*sxx-sx*sx>.1f){
            slope=(sxy*sw-sx*sy)/(sw*sxx-sx*sx+.9f);
            off=(sy-sx*slope)/sw;
        }
        a[i]=start+n*(off-.5f*slope);
        v[i]=d+n*slope;
    }
    Quad out=q;
    for(int i=0;i<4;++i){
        int j=(i+3)%4;
        float den=cross(v[i],v[j]);
        if(std::abs(den)<1.f) return q;
        P p=a[i]+v[i]*(cross(a[j]-a[i],v[j])/den);
        if(length(p-q[i])<1.25f) out[i]=q[i]*.2f+p*.8f;
    }
    return aspect(out)>0?out:q;
}
}
