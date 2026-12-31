#include <rm27/multi.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

// Time only the tracker, replaying an in-memory sequence of complete frames.
struct Frame {
    std::vector<rm27::Detection> ds;
    std::vector<rm27::PoseResult> poses;
};

std::size_t observed(const std::optional<rm27::BodyObservation>& result) {
    return result.has_value();
}
std::size_t observed(const rm27::MultiObservation& result) {
    return result.tracks.size(); // primary is already in tracks; exclude coasting
}

template<class Tracker>
void run_round(Tracker& tracker, const std::vector<Frame>& frames, double fps,
               std::size_t calls) {
    std::vector<double> ms;
    ms.reserve(calls);
    std::size_t valid=0, observations=0, multiple=0;
    auto one=[&](std::size_t k,bool record) {
        const auto i=k%frames.size();
        if (!i) tracker.reset();
        const auto& f=frames[i];
        const double t=static_cast<double>(i)/fps;
        const auto begin=std::chrono::steady_clock::now();
        const auto body=tracker.update(t,f.ds,f.poses);
        const auto end=std::chrono::steady_clock::now();
        if (record) {
            const auto count=observed(body);
            valid+=count>0;
            observations+=count;
            multiple+=count>1;
            ms.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
        }
    };
    for (std::size_t i=0;i<300;++i) one(i,false);
    for (std::size_t i=0;i<calls;++i) one(i,true);
    if (!valid) throw std::runtime_error("no body observations");
    std::sort(ms.begin(),ms.end());
    const double n=static_cast<double>(ms.size());
    const auto avg=std::accumulate(ms.begin(),ms.end(),0.)/n;
    auto q=[&](double p){return ms[static_cast<std::size_t>(std::ceil(n*p))-1];};
    std::cout<<"{\"observed\":"<<valid<<",\"track_observations\":"<<observations
             <<",\"multi_observed_frames\":"<<multiple
             <<",\"mean\":"<<avg<<",\"p50\":"<<q(.50)<<",\"p95\":"<<q(.95)
             <<",\"p99\":"<<q(.99)<<",\"max\":"<<ms.back()
             <<",\"updates_per_s\":"<<1000./avg<<'}';
}

int main(int argc,char** argv) try {
    constexpr auto usage="usage: rm27_body_bench video calibration.yml [--multi] [--alternating]";
    if (argc<3) throw std::invalid_argument(usage);
    rm27::MultiConfig cfg;
    bool multi=false;
    for (int i=3;i<argc;++i) {
        const std::string_view option(argv[i]);
        if (option=="--multi") multi=true;
        // Both priors start at 0.25 m, then the two groups evolve independently.
        else if (option=="--alternating") cfg.body.alternating=true;
        else throw std::invalid_argument(usage);
    }
    cv::setNumThreads(1);
    cv::VideoCapture video(argv[1]);
    const double fps=video.get(cv::CAP_PROP_FPS);
    if (!video.isOpened() || !(fps>0) || !std::isfinite(fps))
        throw std::runtime_error("invalid video or FPS");
    rm27::Detector detector;
    rm27::PoseSolver solver(rm27::loadPoseConfig(argv[2]));
    std::vector<Frame> frames;
    cv::Mat img;
    while (video.read(img)) {
        auto& f=frames.emplace_back();
        f.ds=detector.detect(img);
        for (const auto& d:f.ds) f.poses.push_back(solver.solve(d,img.size()));
    }
    if (frames.empty() || static_cast<double>(frames.size())+.5<video.get(cv::CAP_PROP_FRAME_COUNT))
        throw std::runtime_error("incomplete video");
    const auto calls=frames.size()*((10000+frames.size()-1)/frames.size());
    std::cout<<std::fixed<<std::setprecision(6)<<std::boolalpha
             <<"{\"unit\":\"ms\",\"threads\":1,\"frames\":"<<frames.size()
             <<",\"multi\":"<<multi<<",\"alternating\":"<<cfg.body.alternating
             <<",\"initial_radius_m\":"<<cfg.body.initial_radius_m
             <<",\"second_radius_m\":"<<cfg.body.second_radius_m
             <<",\"warmup\":300,\"calls_per_round\":"<<calls<<",\"runs\":[";
    for (int run=0;run<3;++run) {
        if (run) std::cout<<',';
        if (multi) {
            rm27::MultiBodyTracker tracker(cfg);
            run_round(tracker,frames,fps,calls);
        } else {
            rm27::BodyTracker tracker(cfg.body);
            run_round(tracker,frames,fps,calls);
        }
    }
    std::cout<<"]}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
