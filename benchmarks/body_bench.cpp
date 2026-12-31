#include <rm27/body.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

// Time only the tracker, replaying an in-memory sequence of complete frames.
struct Frame {
    std::vector<rm27::Detection> ds;
    std::vector<rm27::PoseResult> poses;
};

int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: rm27_body_bench video calibration.yml");
    cv::setNumThreads(1);
    cv::VideoCapture video(argv[1]);
    const double fps=video.get(cv::CAP_PROP_FPS);
    if (!video.isOpened() || !(fps>0)) throw std::runtime_error("invalid video or FPS");
    rm27::Detector detector;
    rm27::PoseSolver solver(rm27::loadPoseConfig(argv[2]));
    std::vector<Frame> frames;
    cv::Mat img;
    while (video.read(img)) {
        auto& f=frames.emplace_back();
        f.ds=detector.detect(img);
        for (const auto& d:f.ds) f.poses.push_back(solver.solve(d,img.size()));
    }
    if (frames.empty() || frames.size()+.5<video.get(cv::CAP_PROP_FRAME_COUNT))
        throw std::runtime_error("incomplete video");
    const auto calls=frames.size()*((10000+frames.size()-1)/frames.size());
    std::cout<<std::fixed<<std::setprecision(6)
             <<"{\"unit\":\"ms\",\"threads\":1,\"frames\":"<<frames.size()
             <<",\"warmup\":300,\"calls_per_round\":"<<calls<<",\"runs\":[";
    for (int run=0;run<3;++run) {
        std::vector<double> ms;
        ms.reserve(calls);
        rm27::BodyTracker tracker;
        std::size_t valid=0;
        auto one=[&](std::size_t k,bool record) {
            auto i=k%frames.size();
            if (!i) tracker.reset();
            const auto& f=frames[i];
            const double t=i/fps;
            const auto begin=std::chrono::steady_clock::now();
            auto body=tracker.update(t,f.ds,f.poses);
            const auto end=std::chrono::steady_clock::now();
            if (record) {
                valid+=body.has_value();
                ms.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
            }
        };
        for (int i=0;i<300;++i) one(i,false);
        for (std::size_t i=0;i<calls;++i) one(i,true);
        if (!valid) throw std::runtime_error("no body observations");
        std::sort(ms.begin(),ms.end());
        const auto avg=std::accumulate(ms.begin(),ms.end(),0.)/ms.size();
        auto q=[&](double p){return ms[static_cast<std::size_t>(std::ceil(ms.size()*p))-1];};
        if (run) std::cout<<',';
        std::cout<<"{\"observed\":"<<valid<<",\"mean\":"<<avg<<",\"p50\":"<<q(.50)
                 <<",\"p95\":"<<q(.95)<<",\"p99\":"<<q(.99)<<",\"max\":"<<ms.back()
                 <<",\"updates_per_s\":"<<1000./avg<<'}';
    }
    std::cout<<"]}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
