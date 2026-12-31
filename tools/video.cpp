#include "rm27/detector.hpp"
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <chrono>
#ifdef RM27_VIDEO_POSE
#include "pose_output.hpp"
#include "body_output.hpp"
#endif

namespace fs=std::filesystem;
using namespace rm27;
static void draw(cv::Mat& img,const Detection& d) {
    cv::Scalar col=d.team==Team::Red?cv::Scalar(75,226,255):cv::Scalar(155,255,95);
    int x=img.cols,y=img.rows;
    for(int i=0;i<4;++i) {
        cv::Point p=d.quad[i];
        cv::line(img,p,d.quad[(i+1)%4],col,1,cv::LINE_AA);
        cv::circle(img,p,i?2:3,i?col:cv::Scalar::all(255),-1,cv::LINE_AA);
        x=std::min(x,p.x);y=std::min(y,p.y);
    }
    std::ostringstream s;
    s<<(d.team==Team::Red?"R ":"B ")<<name(d.label)<<"  "<<std::fixed<<std::setprecision(2)<<d.score;
    int w=cv::getTextSize(s.str(),0,.48,1,nullptr).width+10;
    x=std::clamp(x,0,std::max(0,img.cols-w)); y=std::max(23,y-6);
    cv::rectangle(img,cv::Rect(x,y-20,w,21),cv::Scalar(26,21,15),-1);
    cv::putText(img,s.str(),{x+5,y-5},0,.48,col,1,cv::LINE_AA);
}
static void write(std::ostream& out,const Detection& d){
    out<<"{\"team\":\""<<name(d.team)<<"\",\"label\":\""<<name(d.label)
       <<"\",\"score\":"<<d.score<<",\"inferred\":"<<(d.inferred?"true":"false")<<",\"rail\":"<<d.rail<<",\"margin\":"<<d.margin<<",\"quad\":[";
    int i=0;
    for(auto p:d.quad) out<<(i++?",":"")<<'['<<p.x<<','<<p.y<<']';
    out<<"]";
}
int main(int argc,char** argv) try {
    if(argc<3) {
        std::cerr<<"Usage: rm27_video input.mp4 frames.jsonl [--overlay path.mp4] [--team both|red|blue] [--bayer] [--stride N] [--threshold N] [--score N] [--margin N] [--rail N] [--threads N]"
#ifdef RM27_VIDEO_POSE
                 <<" [--pose calibration.yml [--primary-only | --body | --body-only | --multi | --multi-only] [--radius-m R] [--second-radius-m R2]]"
#endif
                 <<"\n";
        return 2;
    }
    Config config;
    Team team=Team::Both;
    bool raw=false;
    int n=1;
    fs::path overlay;
#ifdef RM27_VIDEO_POSE
    fs::path calibration;
    std::optional<PoseSolver> solver;
    bool reference=false, primary_only=false;
    PrimarySelector selector;
    bool body_enabled=false, body_only=false, multi=false, mode_set=false;
    std::optional<MultiBodyTracker> fleet;
    BodyConfig model;
    std::optional<BodyTracker> tracker;
    CameraModel camera;
    double fps=0;
    std::vector<PoseResult> poses;
#endif
    for(int i=3;i<argc;++i) {
        std::string a=argv[i];
        if(a=="--bayer"){raw=true;continue;}
#ifdef RM27_VIDEO_POSE
        if(a=="--multi" || a=="--multi-only" || a=="--body" || a=="--body-only" || a=="--primary-only") {
            if(mode_set) throw std::invalid_argument("choose one output mode");
            mode_set=true;
        }
        if(a=="--multi"){multi=body_enabled=true;continue;}
        if(a=="--multi-only"){multi=body_only=body_enabled=true;continue;}
        if(a=="--body"){body_enabled=true;continue;}
        if(a=="--body-only"){body_only=body_enabled=true;continue;}
        if(a=="--primary-only"){primary_only=true;continue;}
#endif
        if(++i==argc) throw std::runtime_error("missing option value");
        std::string b=argv[i];
        if(a=="--overlay") overlay=b;
#ifdef RM27_VIDEO_POSE
        else if(a=="--radius-m" || a=="--second-radius-m") {
            std::size_t end=0;
            const double radius=std::stod(b,&end);
            if(end!=b.size() || !std::isfinite(radius) || radius<=0 || radius>=2)
                throw std::invalid_argument("expected a radius in metres, between 0 and 2");
            if(a=="--radius-m") model.initial_radius_m=radius;
            else { model.second_radius_m=radius;model.alternating=true; }
            body_enabled=true;
        }
        else if(a=="--pose"){
            if(b.empty()) throw std::invalid_argument("missing pose calibration path");
            calibration=b;
        }
#endif
        else if(a=="--team"){
            if(b=="red") team=Team::Red;
            else if(b=="blue") team=Team::Blue;
            else if(b!="both") throw std::runtime_error("unknown team");
        } else if(a=="--stride") config.stride=std::stoi(b);
        else if(a=="--threads") n=std::stoi(b);
        else if(a=="--threshold") config.threshold=std::stoi(b);
        else if(a=="--score") config.minScore=std::stof(b);
        else if(a=="--margin") config.minMargin=std::stof(b);
        else if(a=="--rail") config.minRail=std::stof(b);
        else throw std::runtime_error("unknown option "+a);
    }
    if(n<1) throw std::invalid_argument("invalid thread count");
    cv::setNumThreads(n);config.parallel=n>1;
    Detector detector(config);
    cv::VideoCapture cap(argv[1]);
    if(!cap.isOpened()) throw std::runtime_error("cannot open input");
    auto same=[](fs::path a,fs::path b){return fs::weakly_canonical(fs::absolute(a))==fs::weakly_canonical(fs::absolute(b))
        || (fs::exists(a)&&fs::exists(b)&&fs::equivalent(a,b));};
    if(same(argv[1],argv[2]) || (!overlay.empty() && (same(argv[1],overlay)||same(argv[2],overlay))))
        throw std::runtime_error("paths must be distinct");
#ifdef RM27_VIDEO_POSE
    if(primary_only && body_enabled) throw std::invalid_argument("choose one output mode");
    if((primary_only || body_enabled) && calibration.empty()) throw std::invalid_argument("missing --pose");
    if(!calibration.empty()) {
        if(same(calibration,argv[2]) || (!overlay.empty() && same(calibration,overlay)))
            throw std::runtime_error("output paths must differ from calibration");
        auto cfg=loadPoseConfig(calibration.string());
        if(cfg.camera.image_size!=cv::Size(int(cap.get(cv::CAP_PROP_FRAME_WIDTH)),int(cap.get(cv::CAP_PROP_FRAME_HEIGHT))))
            throw std::invalid_argument("pose calibration resolution does not match video");
        reference=cfg.reference_only;
        if(reference) std::cerr<<"Reference calibration only. Outputs are illustrative.\n";
        if(body_enabled) {
            if(!cfg.plates[0] && !cfg.plates[1] && !cfg.plates[2] && !cfg.plates[3])
                throw std::invalid_argument("body tracking requires metric vehicle plate sizes");
            camera=cfg.camera;
            fps=cap.get(cv::CAP_PROP_FPS);
            if(!(fps>0) || !std::isfinite(fps)) throw std::invalid_argument("invalid video frame rate");
            if(multi) fleet.emplace(MultiConfig{model});
            else tracker.emplace(model);
        }
        solver.emplace(cfg);
    }
#endif
    std::ofstream out(argv[2]);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::fixed<<std::setprecision(5);
    cv::VideoWriter video;
    cv::Mat frame,bayer;
    int frames=0,count=0;
    while(cap.read(frame)) {
        if(raw){
            bayer.create(frame.size(),CV_8U);
            for(int y=0;y<frame.rows;++y) for(int x=0;x<frame.cols;++x)
                bayer.ptr(y)[x]=frame.ptr(y)[3*x+2-(x&1)-(y&1)];
        }
        auto t=std::chrono::steady_clock::now();
        auto ds=detector.detect(raw?bayer:frame,raw?Format::BayerRG8:Format::BGR8,team);
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        out<<"{\"frame\":"<<frames<<",\"ms\":"<<ms;
#ifdef RM27_VIDEO_POSE
        std::optional<PrimaryObservation> selected;
        std::optional<BodyObservation> body;
        if(solver) {
            poses.clear();
            poses.reserve(ds.size());
            const auto begin=std::chrono::steady_clock::now();
            for(const auto& d:ds) poses.push_back(solver->solve(d,frame.size()));
            const auto solved=std::chrono::steady_clock::now();
            if (!body_only) selected=selector.select(ds,poses);
            const auto end=std::chrono::steady_clock::now();
            out<<",\"pose_ms\":"<<std::chrono::duration<double,std::milli>(solved-begin).count()
               <<",\"select_ms\":"<<std::chrono::duration<double,std::milli>(end-solved).count();
            if(!body_only) pose_io::primary(out,selected,ds,poses,reference);
            if(tracker || fleet) {
                const auto start=std::chrono::steady_clock::now();
                MultiObservation result;
                BodyState state;
                if(fleet) {
                    result=fleet->update(frames/fps,ds,poses);
                    body=result.primary;
                    state=body ? body->state : result.coasting ? BodyState::Coasting : BodyState::Lost;
                } else {
                    body=tracker->update(frames/fps,ds,poses);
                    state=tracker->state();
                }
                const auto finish=std::chrono::steady_clock::now();
                out<<",\"time_s\":"<<frames/fps<<",\"body_ms\":"
                   <<std::chrono::duration<double,std::milli>(finish-start).count();
                body_io::write(out,body,state,camera,reference,multi && !body_only ? &result : nullptr);
            }
        }
        if(body_only) {
            if(body) {
                if(!overlay.empty()) for(std::size_t i=0;i<body->count;++i)
                    draw(frame,ds[body->indices[i]]);
                ++count;
            }
        } else if(primary_only) {
            if(selected) {
                if(!overlay.empty()) draw(frame,ds[selected->detection_index]);
                ++count;
            }
        } else
#endif
        {
            out<<",\"detections\":[";
            for(std::size_t i=0;i<ds.size();++i) {
                if(i) out<<',';
                write(out,ds[i]);
#ifdef RM27_VIDEO_POSE
                if(solver) pose_io::write(out,poses[i],reference);
#endif
                out<<'}';
                if(!overlay.empty()) draw(frame,ds[i]);
                ++count;
            }
            out<<']';
        }
        out<<"}\n";
        if(!overlay.empty()){
            if(!frames && !video.open(overlay.string(),cv::VideoWriter::fourcc('m','p','4','v'),cap.get(cv::CAP_PROP_FPS),frame.size()))
                throw std::runtime_error("cannot open overlay");
            video.write(frame);
        }
        ++frames;
    }
    out.close();
    std::cerr<<frames<<" frames, "<<count<<" board outputs\n";
    if(!frames || frames+0.5<cap.get(cv::CAP_PROP_FRAME_COUNT)) throw std::runtime_error("short decode");
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
