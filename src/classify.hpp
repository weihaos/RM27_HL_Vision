#pragma once
#include "geometry.hpp"
#include "codes.hpp"

namespace rm27::detail {
// Projective map from normalized unit square to the four light-line intersections.
struct Map {
    P origin,u,v;
    float g,h;
    explicit Map(const Quad& q) {
        P d=q[0]-q[1]+q[2]-q[3], a=q[1]-q[2], b=q[3]-q[2];
        g=cross(d,b)/cross(a,b);
        h=cross(a,d)/cross(a,b);
        origin=q[0]; u=q[1]*(1+g)-q[0]; v=q[3]*(1+h)-q[0];
    }
    P operator()(float x,float y) const {
        x/=17; y/=15;
        return (origin+u*x+v*y)*(1.f/(1+g*x+h*y));
    }
};
constexpr int cells=14*12;
// Precompute sub-cell phase offsets. Sample the original image only once.
// Blur of 0.7 LED pitches models the loss of contrast at small sizes.
struct Bank {
    alignas(32) float patterns[6][9][cells];
    Bank(){
        for(int k=0;k<6;++k) for(int j=0;j<9;++j){
            float sum=0,sq=0;
            int i=0;
            for(int y=2;y<14;++y) for(int x=2;x<16;++x){
                float v=0;
                for(int b=1;b<15;++b) for(int a=1;a<17;++a){
                    if(!((codes[k][b]>>a)&1)) continue;
                    float dx=x-a+(j%3-1)*.75f,dy=y-b+(j/3-1)*.55f;
                    v+=std::exp(-(dx*dx+dy*dy));
                }
                sum+=v;sq+=v*v;patterns[k][j][i++]=v;
            }
            float norm=std::sqrt(sq-sum*sum/cells);
            for(auto& a:patterns[k][j]) a=(a-sum/cells)/norm;
        }
    }
};
inline Detection classify(const cv::Mat& m,const Quad& q,Team team) {
    static const Bank bank;
    Map f(q);
    float rails[4]={}, peak=0;
    for(int j=0;j<12;++j){
        rails[0]+=value(m,f(j+3,0)); rails[1]+=value(m,f(17,j+2));
        rails[2]+=value(m,f(j+3,15)); rails[3]+=value(m,f(0,j+2));
    }
    std::sort(rails,rails+4);
    float vec[cells],sum=0,sq=0;
    int i=0;
    for(int y=2;y<14;++y) for(int x=2;x<16;++x) {
        float a=value(m,f(x,y));
        peak=std::max(peak,a); vec[i++]=a;sum+=a;sq+=a*a;
    }
    float norm=std::sqrt(std::max(0.f,sq-sum*sum/cells));
    Detection best{q,team,Label::One,0,0,rails[1]/(12*peak+1)};
    if(norm<1.05f*peak || peak<24) return best;
    float runner=0;
    for(int k=0;k<6;++k){
        float score=0;
        for(auto& ref:bank.patterns[k]){
            float dot=0;
            for(int j=0;j<cells;++j) dot+=vec[j]*ref[j];
            score=std::max(score,dot/norm);
        }
        if(score>best.score){
            runner=best.score;best.score=score;best.label=Label(k);
        } else runner=std::max(score,runner);
    }
    best.margin=best.score-runner;
    return best;
}
}
