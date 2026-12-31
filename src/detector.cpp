#include "scan.hpp"
#include "mosaic.hpp"
#include "classify.hpp"
#include "edge.hpp"
#include "candidates.hpp"
#include <chrono>
#include <stdexcept>
namespace rm27 {
using namespace detail;
const char* name(Team t){return t==Team::Both?"both":t==Team::Red?"red":"blue";}
const char* name(Label k){
    static constexpr const char* labels[]={"1","3","4","7","base","outpost"};
    return labels[int(k)];
}

struct Detector::Impl {
    Config cfg;
    Candidates components;
    cv::Mat red,blue,signal,light,bgr,arena;
    explicit Impl(Config c):cfg(c){
        if(!(c.minMargin>=0 && c.minScore>=0 && c.minRail>=0) || c.stride<1 || c.stride>4 || c.threshold<1 || c.threshold>254)
            throw std::invalid_argument("bad scan configuration");
    }
};
Detector::Detector(Config c):impl_(std::make_unique<Impl>(c)){}
Detector::~Detector()=default;
Detector::Detector(Detector&&) noexcept=default;
Detector& Detector::operator=(Detector&&) noexcept=default;

std::vector<Detection> Detector::detect(const cv::Mat& image,Format format,Team team,cv::Rect roi,Timing* timing) {
    using Clock=std::chrono::steady_clock;
    Timing t;
    auto last=Clock::now();
    auto lap=[&](double& stage){
        auto end=Clock::now();
        stage+=std::chrono::duration<double,std::milli>(end-last).count();
        last=end;
    };
    const bool raw=format==Format::BayerRG8;
    if((!raw && format!=Format::BGR8) || (team!=Team::Both && team!=Team::Blue && team!=Team::Red))
        throw std::invalid_argument("invalid input format or team");
    if(image.empty() || image.dims!=2 || image.type()!=(raw?CV_8UC1:CV_8UC3))
        throw std::invalid_argument("expected BGR8 or RGGB8 image");
    if(roi==cv::Rect()) roi={0,0,image.cols,image.rows};
    if(roi.x<0 || roi.y<0 || roi.empty() || roi.x>image.cols-roi.width || roi.y>image.rows-roi.height)
        throw std::invalid_argument("invalid ROI");
    if(raw){
        roi.width=(roi.width-(roi.x&1))&~1; roi.x+=roi.x&1;
        roi.height=(roi.height-(roi.y&1))&~1; roi.y+=roi.y&1;
    }
    if(roi.width<6 || roi.height<10) {if(timing)*timing=t; return {};}
    cv::Mat src=image(roi);
    auto& m=*impl_;
    auto cfg=m.cfg;
    if(raw) cfg.threshold=std::max(46,cfg.threshold);
    int step=raw?((cfg.stride+1)&~1):cfg.stride;
    m.red.create(src.rows/step,src.cols/step,CV_8U);
    m.blue.create(m.red.size(),CV_8U);
    auto process=[&](const cv::Range& r){
        scan(src,format,team,cfg.threshold,step,m.red,m.blue,r.start,r.end);
        if(raw){
            if(team!=Team::Blue) suppressAliases(src,m.red,step,true,cfg.threshold,r.start,r.end);
            if(team!=Team::Red) suppressAliases(src,m.blue,step,false,cfg.threshold,r.start,r.end);
        }
    };
    if(cfg.parallel) cv::parallel_for_(cv::Range(0,m.red.rows),process,4);
    else process(cv::Range(0,m.red.rows));
    lap(t.preprocess);
    std::vector<Detection> results;
    for(auto color:{Team::Red,Team::Blue}){
        if(team!=Team::Both && color!=team) continue;
        bool red=color==Team::Red;
        cv::Mat& mask=red?m.red:m.blue;
        const auto& boxes=m.components.extract(mask,step);
        lap(t.candidates);
        for(auto b:boxes){
            if(b.height*step<15 || b.width*step<10 || b.width>2.3*b.height || b.width<.13*b.height) continue;
            int x=std::max(0,b.x*step-4)&~1,y=std::max(0,b.y*step-4)&~1;
            int w=std::min(src.cols,(b.x+b.width)*step+6)-x,h=std::min(src.rows,(b.y+b.height)*step+6)-y;
            cv::Rect crop{x,y,raw?w&~1:w,raw?h&~1:h};
            cv::Mat patch=src(crop);
            if(raw){ cv::cvtColor(patch,m.bgr,cv::COLOR_BayerBG2BGR); patch=m.bgr; }
            // Allocate a single reusable scratch arena for both planes.
            if(m.arena.rows<2*h || m.arena.cols<w)
                m.arena.create(std::max(2*h,m.arena.rows),std::max(w,m.arena.cols),CV_8U);
            m.signal=m.arena(cv::Rect(0,0,patch.cols,patch.rows));
            m.light=m.arena(cv::Rect(0,h,patch.cols,patch.rows));

            int peak=0;
            for(int row=0;row<patch.rows;++row){
                auto s=patch.ptr(row),o=m.signal.ptr(row),l=m.light.ptr(row);
                for(int j=0;j<patch.cols;++j,s+=3){
                    int diff=int(s[red?2:0])-std::max(s[1],s[red?0:2]);
                    peak=std::max(peak,diff);
                    o[j]=raw ? std::clamp(diff+48,0,255) : std::max(0,diff);
                    if(!raw) l[j]=(o[j]*3+int(s[1])*3)/5;
                }
            }
            if(raw){
                // Filter the signed opponent signal before fitting the mask.
                cv::GaussianBlur(m.signal,m.signal,{3,3},0,0,cv::BORDER_DEFAULT|cv::BORDER_ISOLATED);
                peak=0;
                for(int row=0;row<patch.rows;++row){
                    const auto s=patch.ptr(row),o=m.signal.ptr(row);
                    auto light=m.light.ptr(row);
                    for(int j=0;j<patch.cols;++j){
                        o[j]=std::max(0,int(o[j])-48);
                        peak=std::max(peak,int(o[j]));
                        light[j]=(3*o[j]+4*int(s[j*3+1])+s[j*3+(red?2:0)]+4)/8;
                    }
                }
            }
            Quad q;
            if(peak<(raw?64:73)) continue;
            if(!initialize(m.signal,std::max(cfg.threshold,peak*2/5),q)){
                // Residual isolated chroma spikes can distort the convex hull.
                // Keep a second contour only if the brighter core is consistent.
                if(!raw || peak<100 || !initialize(m.signal,peak*3/5,q)) continue;
            }
            lap(t.geometry);
            const Quad initial=q;
            q=refine(m.light,q);
            lap(t.refine);
            float width=.5f*(length(q[1]-q[0])+length(q[2]-q[3]));
            float height=.5f*(length(q[2]-q[1])+length(q[3]-q[0]));
            if(height<13 || width<4 || (width<9 && height<15)) continue;
            lap(t.geometry);
            auto d=classify(m.light,q,color);
            const bool tiny=height<25;
            float initRatio=aspect(initial);
            bool reliable=width>=8 && width/height>=.32f && d.score>=.60f &&
                d.margin>=.04f && d.rail>=.38f;
            if(tiny && (d.score<.66f || d.margin<.065f)) reliable=false;
            if(width/height<.72f && d.score<.67f) reliable=false;
            // A highly correlated but phase-ambiguous sample must also
            // resemble the same code at the neighboring scale.
            if(raw && !reliable && tiny && width>=12 && d.score>.79f && d.margin>.042f && d.rail>.54f){
                Quad inner;
                for(int j=0;j<4;++j) inner[j]=q[j]*.965f+q[j^2]*.035f;
                auto c=phaseMatch(m.light,inner,color);
                reliable=c.label==d.label && c.score>.72f && c.margin>.055f;
            }
            if(!reliable && initRatio<.92f && initRatio>.20f && peak>=95) {
                // Three-sided panels. A missing rail can pull the fit onto a stroke.
                // For unresolved LED spacing, regularize the hull toward the fitted
                // ridge instead of extrapolating an entire side from a few pixels.
                Quad alt;
                float rank=0;
                auto probe=[&](const Quad& t){
                    if(aspect(t)<.26f) return;
                    auto h=phaseMatch(m.light,t,color);
                    float merit=h.score+.45f*std::min(h.margin,.35f);
                    if(h.margin>.075f && h.rail>.30f && h.score>.54f && merit>rank){
                        h.inferred=true;
                        d=h;rank=merit;
                    }
                };
                if(!tiny && side(initial,q,alt)) probe(alt);
                const int k=(initial[1].y-initial[0].y+initial[2].y-initial[3].y)>0;
                auto adjust=[&](const Quad& base,float f){
                    auto trial=base;
                    trial[k]+=(base[k]-base[k^1])*f;
                    trial[3-k]+=(base[3-k]-base[(3-k)^1])*f;
                    probe(trial);
                };
                auto interpolate=[&](const Quad& refined){
                    Quad base;
                    for(int j=0;j<4;++j) base[j]=initial[j]*.52f+refined[j]*.48f;
                    if(tiny){
                        for(int j=0;j<4;++j) alt[j]=base[j]*.95f+base[j^3]*.05f;
                        for(float f:{.02f,.13f,.24f}) adjust(alt,f);
                        // A halo sometimes causes an over-wide hull rather than a missing side.
                        if(rank<.69f) adjust(alt,-.10f);
                    } else {
                        for(float f:{.20f,.38f,.52f}) adjust(base,f);
                    }
                };
                if(rank<.87f){
                    interpolate(q);
                    if(initRatio<.66f && rank<.78f) adjust(q,.34f);
                }
                // A small unresolved side can be corrupted by white housing glare.
                // Use a second signal only on weak small hypotheses, before rejecting.
                if(tiny && rank<.69f){
                    lap(t.classify);
                    for(int row=0;row<m.signal.rows;++row){
                        auto chroma=m.signal.ptr(row), light=m.light.ptr(row);
                        for(int j=0;j<m.signal.cols;++j)
                            chroma[j]=std::min(int(light[j]),24+3*int(chroma[j]));
                    }
                    Quad guided=refine(m.signal,initial);
                    lap(t.refine);
                    interpolate(guided);
                    if(rank<.69f) adjust(q,.48f);
                }
                reliable=rank>(tiny?.69f:.759f) && (!tiny || d.margin>.10f);
            }
            if(raw && !reliable && peak>105 && height<55 && width<1.4f*height){
                // Probe the upper and lower covers of the ridge with a
                // simple affine prior instead of using one noisy vertex.
                Quad box;
                if(initialize(m.signal,peak*3/5,box)){
                    const P center=(box[0]+box[1]+box[2]+box[3])*.25f;
                    const P dx=(box[1]+box[2]-box[0]-box[3])*.25f;
                    const P dy=(box[2]+box[3]-box[0]-box[1])*.25f;
                    float rank=.825f;
                    for(float scale : {.88f,1.f,1.20f}) {
                        P a=dx*scale,b=dy*.94f;
                        Quad alt{center-a-b,center+a-b,center+a+b,center-a+b};
                        if(aspect(alt)<.35f) continue;
                        auto h=phaseMatch(m.light,alt,color);
                        float merit=h.score+.32f*h.margin;
                        if(h.rail>.42f && h.margin>.08f && merit>rank){
                            d=h;d.inferred=true;reliable=true;rank=merit;
                        }
                    }
                }
            }
            lap(t.classify);
            float ratio=aspect(d.quad);
            if(reliable && ratio>=.26f && ratio<1.65f &&
               d.score>=cfg.minScore && d.margin>=cfg.minMargin && d.rail>=cfg.minRail){
                if(!d.inferred){
                    lap(t.postprocess);
                    // Softly shrink the opposite-edge discrepancy when it is of the
                    // order of the sensor uncertainty. Preserve strong perspective.
                    auto& v=d.quad;
                    float unresolved=std::clamp((4.5f-height/15.f)/1.5f,0.f,1.f);
                    if(!raw && unresolved>0) v=flankCenters(m.light,v);
                    P skew=v[0]+v[2]-v[1]-v[3];
                    // Reduce corner noise when the perspective distortion is
                    // below a single LED pitch. Strong foreshortening is retained.
                    float prior=.16f/(1+skew.dot(skew)*.25f);
                    float tight=.245f/(1+skew.dot(skew)*.05f);
                    P delta=skew*(raw ? prior : prior+(tight-prior)*unresolved);
                    v[0]-=delta;v[1]+=delta;v[2]-=delta;v[3]+=delta;
                    if(!raw && unresolved>0){
                        // At sub-resolved LED pitch, the neighboring foreground
                        // biases the ridge toward the interior of the panel.
                        P center=(v[0]+v[1]+v[2]+v[3])*.25f;
                        float scale=unresolved*std::min(.013f,.34f/std::max(width,height));
                        for(auto& u:v) u+=(u-center)*scale;
                    }
                    lap(t.refine);
                }
                for(auto& pt:d.quad) pt+=P(x+roi.x,y+roi.y);
                results.push_back(d);
            }
            lap(t.postprocess);
        }
        lap(t.geometry);
    }
    if(timing) *timing=t;
    return results;
}
}
