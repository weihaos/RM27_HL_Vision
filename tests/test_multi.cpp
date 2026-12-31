#include <rm27/multi.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <algorithm>

namespace {
using namespace rm27;
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Frame {
    std::vector<Detection> ds;
    std::vector<PoseResult> ps;
    void add(double theta, cv::Vec3d center, Team team=Team::Blue, Label label=Label::Three) {
        const auto s=std::sin(theta), c=std::cos(theta);
        const cv::Vec3d pos=center+cv::Vec3d(.25*s,0,-.25*c);
        const float u=static_cast<float>(600+800*pos[0]/pos[2]), v=300;
        const float w=static_cast<float>(16*c);
        Detection d{{{{u-w,v-15},{u+w,v-15},{u+w,v+15},{u-w,v+15}}},team,label,.95f,1,1};
        PoseCandidate p{};
        p.position_m=pos;
        p.R_camera_from_plate={c,0,-s,0,1,0,s,0,c};
        PoseResult pose;
        pose.status=PoseStatus::Ok;
        pose.best=p;
        ds.push_back(d);
        ps.push_back(pose);
    }
};
}
int main() try {
    MultiConfig config;
    config.body.alternating=true;
    MultiBodyTracker tracker(config);
    check(!tracker.update(0,{},{}).primary,"blank start");
    std::uint64_t near_id=0, far_id=0;
    for (int i=1;i<=120;++i) {
        Frame f;
        const bool hide=i>=45 && i<=48;
        const double x=.013*(i-60);
        auto add=[&](double px,double z) {
            f.add(-CV_PI/4,{px,.1,z});
            f.add(CV_PI/4,{px,.1,z});
        };
        if (i%2) add(-x,4.4);
        if (!hide) add(x,3.);
        if (!(i%2)) add(-x,4.4);
        auto out=tracker.update(i*.02,f.ds,f.ps);
        check(out.tracks.size()==(hide?1:2) && out.primary,"one output per visible vehicle");
        check(out.coasting==std::size_t(hide),"coasting count");
        std::vector<int> used(f.ds.size());
        for (const auto& b:out.tracks) {
            const bool near=b.center_m[2]<3.7;
            auto& id=near ? near_id : far_id;
            if (!id) id=b.track_id;
            check(b.count==2 && id==b.track_id,"paired observations, same ID through crossing");
            check(std::abs(b.center_m[0]-(near?x:-x))<.02,"vehicle association");
            for (unsigned j=0;j<b.count;++j) {
                const auto idx=b.indices[j];
                check(!used.at(idx)++,"exclusive detection ownership");
                check((f.ps.at(idx).best->position_m[2]<3.7)==near,"original index mapping");
            }
        }
        check(near_id!=far_id,"two IDs");
        check(out.primary->track_id==far_id,"primary remains on first vehicle nearest optical axis");
    }
    auto blank=tracker.update(2.44,{},{});
    check(!blank.primary && blank.tracks.empty() && blank.coasting==2,"no stale measurement");
    Frame one;
    one.add(0,{.1,.1,3.});
    auto fresh=tracker.update(2.72,one.ds,one.ps);
    check(fresh.primary && fresh.primary->track_id>std::max(near_id,far_id),"expire after long gap");
    const auto last=fresh.primary->track_id;
    tracker.reset();
    one.add(0,{.1,.1,3.},Team::Red);
    one.add(0,{.1,.1,3.},Team::Blue,Label::Four);
    one.add(0,{.1,.1,3.},Team::Blue,Label::Outpost);
    one.add(0,{.1,.1,3.},Team::Blue,Label::Seven);
    one.ds.back().inferred=true;
    auto many=tracker.update(0,one.ds,one.ps);
    check(many.tracks.size()==3 && many.primary->track_id>last,"reset, team and label separation");
    config.max_tracks=1;
    check(MultiBodyTracker(config).update(0,one.ds,one.ps).tracks.size()==1,"track limit");
    Frame weak;
    weak.add(0,{0,.05,3.});
    weak.ds[0].score=.74f;
    MultiBodyTracker waiting(config);
    check(!waiting.update(0,weak.ds,weak.ps).primary,"hold a weak single start");
    weak.ds[0].score=.96f;
    check(!waiting.update(.02,weak.ds,weak.ps).primary,"wait for confirmation");
    auto confirmed=waiting.update(.04,weak.ds,weak.ps);
    check(confirmed.primary && confirmed.primary->state==BodyState::Tracking,"publish confirmed track");
    int caught=0;
    try { tracker.update(0,{},{}); } catch(const std::invalid_argument&) {++caught;}
    try { tracker.update(1,one.ds,{}); } catch(const std::invalid_argument&) {++caught;}
    config.max_tracks=0;
    try { MultiBodyTracker invalid(config); } catch(const std::invalid_argument&) {++caught;}
    check(caught==3,"invalid arguments");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
