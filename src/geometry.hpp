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
// Search both sides of a chamfered outline. Its chord may lie inside the LED line.
// Recenter the probes before fitting the narrower, symmetric second pass.
inline Quad refine(const cv::Mat& m,const Quad& q) {
    struct Line {P p,d;};
    Line lines[4];
    for(int i=0;i<4;++i){
        P a=q[i],v=q[(i+1)%4]-a;
        P n=P(-v.y,v.x)/length(v);
        float span=.5f*(length(q[(i+3)%4]-a)+length(q[(i+2)%4]-q[(i+1)%4]));
        float mid=0,slope=0;
        for(int pass=0;pass<2;++pass){
            float h=pass?std::clamp(span*.062f,1.65f,7.f):std::clamp(span*.165f,3.f,15.f);
            int count=pass?4:8;
            float step=h/count;
            float weights[17],offsets[17];
            for(int j=-8;j<=8;++j){
                float x=j*.045f, expected=mid+slope*x;
                P p=a+v*(.5f+x)+n*expected;
                float s[17],peak=0;
                int center=0;
                for(int k=-count;k<=count;++k){
                    float z=value(m,p+n*(k*step));
                    s[k+count]=z;
                    // The initial polygon encloses the lights. Avoid an adjacent
                    // specular rim outside the hull and strokes deep inside it.
                    if(!pass && (k < -3 || k > 6)) continue;
                    if(z>peak){ peak=z;center=k; }
                }
                if(!pass) {
                    for(int k=-count;k<center;++k){
                        if(k>=-3 && s[k+count]>.82f*peak &&
                           s[k+count]>=s[k+count+1] && s[k+count]>=s[k+count-1]) {peak=s[k+count]; center=k; break;}
                    }
                }
                float w=0,y=0;
                if(peak>23) {
                    float sum=0,t=0;
                    int start=std::max(-count,center-2),end=std::min(count,center+2);
                    for(int k=start;k<=end;++k){
                        float u=std::max(0.f,s[k+count]-.45f*peak);
                        t+=k*u;sum+=u;
                    }
                    // Low local contrast carries little positional information.
                    // On the second pass use the nearby minima as a pedestal estimate.
                    y=expected+t*step/sum;
                    w=std::min(1.f,peak/115);
                    if(pass){
                        float contrast=std::max(0.f,peak-std::min(s[0],s[2*count]));
                        w*=.2f+.8f*std::min(1.f,2.f*contrast/peak);
                        float floor=std::max(.35f*peak,std::min(s[0],s[2*count]));
                        float zsum=0,z=0;
                        for(int k=-count;k<=count;++k){
                            float u=std::max(0.f,s[k+count]-floor);
                            zsum+=u; z+=k*u;
                        }
                        if(zsum>1) y=.4f*y+.6f*(expected+z*step/zsum);
                    }
                }
                weights[j+8]=w; offsets[j+8]=y;
            }
            for(int round=0;round<2;++round){
                float sw=0,sx=0,sy=0,sxx=0,sxy=0;
                for(int j=-8;j<=8;++j){
                    float x=j*.045f, y=offsets[j+8], w=weights[j+8];
                    if(round) {
                        float error=(y-mid-slope*x)/(step*1.5f);
                        w/=1+error*error;
                    }
                    sw+=w;sx+=w*x;sy+=w*y;sxx+=w*x*x;sxy+=w*x*y;
                }
                float den=sw*sxx-sx*sx;
                if(sw<3 || den<.1f) break;
                float trial=(sw*sxy-sx*sy)/den;
                if(std::abs(trial)>std::max(5.f,.28f*span)) break;
                slope=trial;mid=(sy-slope*sx)/sw;
            }
        }
        lines[i]={a+n*(mid-.5f*slope),v+n*slope};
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
// A narrow side may hide a vertical rail. Infer that rail by translating
// the visible side along the observed horizontal direction, only as a fallback.
inline bool side(const Quad& q,const Quad& out,Quad& corrected) {
    float ratio=aspect(q);
    if(ratio>=.74f || ratio<=.22f || aspect(out)<=0) return false;
    P h=(q[1]-q[0]+q[2]-q[3])*.5f;
    if(std::abs(h.y)<=.10f*std::abs(h.x)) return false;
    bool left=h.y>0;
    P a=out[left?0:1], b=out[left?3:2], v=b-a;
    float w=std::max(length(q[1]-q[0]),length(q[2]-q[3]));
    P t=out[1]-out[0], u=out[2]-out[3];
    P dir=h/length(h)+(t/length(t)+u/length(u))*.5f;
    dir*=w*1.04f/length(dir);
    float target=.5f*(length(q[3]-q[0])+length(q[2]-q[1]));
    P center=(a+b)*.5f;
    v*=.5f+.5f*target/length(v);
    a=center-v*.5f; b=center+v*.5f;
    corrected=left?Quad{a,a+dir,b+dir,b}:Quad{a-dir,a,b,b-dir};
    return aspect(corrected)>0;
}
}
