#include <rm27/body.hpp>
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
    BodyTracker tracker;
    check(!tracker.update(0,{},{}) && tracker.state()==BodyState::Lost,"empty start");
    Frame f;
    const cv::Vec3d center(.05,.14,3.5);
    f.add(-CV_PI/4,center);
    f.add(CV_PI/4,center);
    auto a=tracker.update(.01,f.ds,f.ps);
    check(a && a->count==2 && a->state==BodyState::Tentative,"initial adjacent pair");
    const auto id=a->track_id;
    std::reverse(f.ds.begin(),f.ds.end());
    std::reverse(f.ps.begin(),f.ps.end());
    tracker.update(.02,f.ds,f.ps);
    a=tracker.update(.03,f.ds,f.ps);
    check(a && a->state==BodyState::Tracking && a->indices[0]!=a->indices[1] &&
          cv::norm(a->center_m-center)<1e-5, "center and unique association");
    check(!tracker.update(.04,{},{}) && tracker.state()==BodyState::Coasting, "drop measurement");
    a=tracker.update(.08,f.ds,f.ps);
    check(a && a->track_id==id, "short occlusion");
    Frame other;
    other.add(.2,center,Team::Red);
    other.add(.2,center,Team::Blue,Label::Four);
    other.add(.2,{2,.2,3.});
    check(!tracker.update(.09,other.ds,other.ps),"wrong team, label or unrelated position");
    check(!tracker.update(.32,{},{}) && tracker.state()==BodyState::Lost,"expired");
    a=tracker.update(.33,f.ds,f.ps);
    check(a && a->track_id!=id && a->state==BodyState::Tentative, "new ID after expiration");
    bool failed=false;
    try { tracker.update(.33,f.ds,f.ps); } catch (const std::invalid_argument&) { failed=true; }
    check(failed,"duplicate timestamp");
    tracker.reset();
    f.ds[0].inferred=true;
    f.ps[1].status=PoseStatus::HighResidual;
    check(!tracker.update(0,f.ds,f.ps),"no invalid poses");
    Frame base;
    base.add(.2,center,Team::Blue,Label::Base);
    check(!tracker.update(.1,base.ds,base.ps),"base is not a four-panel vehicle");
    tracker.reset();
    for (int i=0;i<300;++i) {
        const double time=i*.01;
        Frame rotating;
        for (int j=0;j<4;++j) {
            double phase=.4+3.*time+j*CV_PI/2;
            if (std::cos(phase)>.25) rotating.add(phase,center);
        }
        a=tracker.update(time,rotating.ds,rotating.ps);
        check(a && a->count && a->count<=2, "rotating current observations");
        if (i>100) check(std::abs(a->omega_rad_s-3)<.05 && cv::norm(a->center_m-center)<.01,
                         "angular velocity or center inconsistent");
    }
    tracker.reset();
    // A pair in which both lower-reprojection roots have reflected yaw.
    Frame mirrored;
    mirrored.add(-.67,center);
    mirrored.add(CV_PI/2-.67,center);
    for (auto& p:mirrored.ps) {
        p.orientation_ambiguous=true;
        p.alternate=p.best;
        p.alternate->rms_px=.15;
        p.best->R_camera_from_plate(0,2)*=-1;
        p.best->R_camera_from_plate(2,0)*=-1;
    }
    a=tracker.update(0,mirrored.ds,mirrored.ps);
    check(a && a->count==2 && cv::norm(a->center_m-center)<1e-5, "mirror consistency");
    tracker.reset();
    for (int i=0;i<240;++i) {
        const double phase=.43+(i<=120 ? i : 240-i)*.10;
        Frame turn;
        for (int j=0;j<4;++j) {
            const double t=phase+j*CV_PI/2;
            if (std::cos(t)>.32) turn.add(t,center);
        }
        a=tracker.update(i/60.,turn.ds,turn.ps);
        if (i>180) check(a && std::abs(a->omega_rad_s+6)<.15 &&
                          cv::norm(a->center_m-center)<.02, "recover after reversal");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
