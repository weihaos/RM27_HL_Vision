#include "scan.hpp"
#include "classify.hpp"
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
        if(c.stride<1 || c.stride>4 || c.threshold<1 || c.threshold>254)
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
    int step=raw?((cfg.stride+1)&~1):cfg.stride;
    m.red.create(src.rows/step,src.cols/step,CV_8U);
    m.blue.create(m.red.size(),CV_8U);
    auto process=[&](const cv::Range& r){
        scan(src,format,team,cfg.threshold,step,m.red,m.blue,r.start,r.end);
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
            if(b.height*step<13 || b.width*step<10 || b.width>2.3*b.height || b.width<.13*b.height) continue;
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
                    o[j]=std::max(0,diff);
                    l[j]=(o[j]*3+int(s[1])*3)/5;
                }
            }
            Quad q;
            if(peak<66 || !initialize(m.signal,std::max(cfg.threshold,peak*2/5),q)) continue;
            lap(t.geometry);
            const Quad initial=q;
            q=refine(m.light,q);
            lap(t.refine);
            float width=.5f*(length(q[1]-q[0])+length(q[2]-q[3]));
            float height=.5f*(length(q[2]-q[1])+length(q[3]-q[0]));
            if(width<8 || height<11 || (width<12 && height>2.3f*width)) continue;
            lap(t.geometry);
            auto d=classify(m.light,q,color);
            // When an occluded end was fitted to a glyph, test a translated rail.
            Quad alt;
            bool inferred=false;
            if((d.score<cfg.minScore || d.margin<cfg.minMargin || d.rail<cfg.minRail)
                && side(initial,q,alt)){
                auto retry=phaseMatch(m.light,alt,color);
                if(retry.score>.70f && retry.margin>.065f && retry.rail>.30f){
                    d=retry; q=alt; inferred=true;
                }
            }
            lap(t.classify);
            float ratio=aspect(q);
            if(ratio>=.32f && ratio<1.65f && d.score>=cfg.minScore &&
               d.margin>=cfg.minMargin && (inferred || d.rail>=cfg.minRail)){
                d.inferred=inferred;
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
