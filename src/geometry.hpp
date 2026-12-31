#pragma once
#include "rm27/detector.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace rm27::detail {
using P=cv::Point2f;
inline float length(P v) { return std::sqrt(v.dot(v)); }
inline float cross(P a,P b) { return a.x*b.y-a.y*b.x; }
inline float aspect(const Quad& q) {
    float s[4];
    for(int i=0;i<4;++i){
        P a=q[(i+1)%4]-q[i], b=q[(i+2)%4]-q[(i+1)%4];
        s[i]=length(a);
        if(cross(a,b)<=0 || s[i]<4 || std::abs(i%2?a.x:a.y)>.75f*s[i]) return 0;
    }
    for(int i=0;i<4;++i) if(s[i]<.43f*s[(i+2)%4]) return 0;
    return s[1]+s[3]<18 ? 0 : (s[0]+s[2])/(s[1]+s[3]);
}
inline bool initialize(const cv::Mat& signal,int th,Quad& q) {
    std::vector<cv::Point> pts,hull,poly;
    // Row extrema preserve the exact convex hull and discard the bright interior.
    pts.reserve(2*signal.rows);
    for(int y=0;y<signal.rows;++y){
        auto row=signal.ptr(y);
        int l=0,r=signal.cols-1;
        while(l<=r && row[l]<=th) ++l;
        if(l>r) continue;
        while(r>l && row[r]<=th) --r;
        pts.emplace_back(l,y);pts.emplace_back(r,y);
    }
    if(pts.size()<14) return false;
    cv::convexHull(pts,hull);
    auto bounds=cv::boundingRect(hull);
    if(bounds.height<10 || cv::contourArea(hull)<.32*bounds.area()) return false;
    cv::approxPolyDP(hull,poly,.043*cv::arcLength(hull,true),true);
    if(poly.size()!=4) cv::minAreaRect(hull).points(q.data());
    else std::copy(poly.begin(),poly.end(),q.begin());
    std::sort(q.begin(),q.end(),[](P a,P b){return a.y<b.y;});
    if(q[0].x>q[1].x) std::swap(q[0],q[1]);
    if(q[2].x<q[3].x) std::swap(q[2],q[3]);
    float r=aspect(q);
    return r>.16f && r<1.9f;
}
inline float value(const cv::Mat& m,P p) {
    if(!(p.x>=0 && p.y>=0 && p.x<m.cols-1 && p.y<m.rows-1)) return 0;
    int x=int(p.x), y=int(p.y);
    float dx=p.x-x, dy=p.y-y;
    auto a=m.ptr(y)+x,b=a+m.step;
    return (a[0]+dx*(a[1]-a[0]))*(1-dy)+(b[0]+dx*(b[1]-b[0]))*dy;
}
// Sample across each luminous ridge, then solve the tiny weighted normal equations.
inline Quad refine(const cv::Mat& m,const Quad& q) {
    struct Line {P p,d;};
    Line lines[4];
    for(int i=0;i<4;++i){
        P a=q[i],v=q[(i+1)%4]-a;
        P n=P(-v.y,v.x)/length(v);
        float span=.5f*(length(q[(i+3)%4]-a)+length(q[(i+2)%4]-q[(i+1)%4]));
        float h=std::clamp(span*.105f,2.f,11.f);
        float sw=0,sx=0,sy=0,sxx=0,sxy=0;
        for(int j=-10;j<=10;++j){
            float x=j*.036f;
            P p=a+v*(.5f+x);
            float s[15],peak=0;
            for(int k=0;k<15;++k){
                s[k]=value(m,p+n*((k-5)*h/9));
                peak=std::max(peak,s[k]);
            }
            if(peak<28) continue;
            float sum=0,t=0;
            for(int k=0;k<15;++k){
                float w=std::max(0.f,s[k]-.4f*peak);
                t+=(k-5)*w;sum+=w;
            }
            float y=t*h/(9*sum), w=std::min(1.f,peak/120);
            sw+=w;sx+=w*x;sy+=w*y;sxx+=w*x*x;sxy+=w*x*y;
        }
        lines[i]={a,v};
        float den=sw*sxx-sx*sx;
        if(sw<4 || den<.1f) continue;
        float slope=(sw*sxy-sx*sy)/den;
        float mid=(sy-slope*sx)/sw;
        if(std::abs(slope)<2*h) lines[i]={a+n*(mid-.5f*slope),v+n*slope};
    }
    Quad out;
    for(int i=0;i<4;++i){
        auto a=lines[i],b=lines[(i+3)%4];
        float d=cross(a.d,b.d);
        if(std::abs(d)<1.f) return q;
        out[i]=a.p+a.d*(cross(b.p-a.p,b.d)/d);
        if(length(out[i]-q[i])>.18f*(length(a.d)+length(b.d))) return q;
    }
    return aspect(out)>0?out:q;
}
}
