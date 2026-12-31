#include <rm27/body.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace rm27;
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Frame {
    std::vector<Detection> ds;
    std::vector<PoseResult> ps;

    void add(double theta, double radius, cv::Vec3d center) {
        const double s=std::sin(theta), c=std::cos(theta);
        Detection d{};
        d.team=Team::Blue;
        d.label=Label::Three;
        d.score=.97f;
        const float w=static_cast<float>(16*c);
        d.quad={{{-w,-12},{w,-12},{w,12},{-w,12}}};
        PoseCandidate candidate{};
        candidate.position_m=center+cv::Vec3d(radius*s,0,-radius*c);
        candidate.R_camera_from_plate={c,0,-s,0,1,0,s,0,c};
        PoseResult p;
        p.status=PoseStatus::Ok;
        p.best=candidate;
        ds.push_back(d);
        ps.push_back(p);
    }
};
Frame view(double phase, cv::Vec3d center, double r0, double r1, bool one, bool reverse) {
    Frame f;
    for (int k=0;k<4;++k) {
        const int j=reverse ? 3-k : k;
        const double a=phase+j*CV_PI/2;
        if (std::cos(a)>(one ? std::sqrt(.5) : .30))
            f.add(a,j%2 ? r1 : r0,center);
    }
    return f;
}

void rotation(double phase, double omega, bool one, bool swap_priors, bool equal_priors) {
    BodyConfig cfg;
    cfg.alternating=true;
    // Deliberately incorrect priors. A fixed-radius implementation cannot pass.
    if (!equal_priors) {
        cfg.initial_radius_m=swap_priors ? .29 : .205;
        cfg.second_radius_m=swap_priors ? .205 : .29;
    }
    BodyTracker tracker(cfg);
    cv::Vec3d previous{};
    for (int i=0;i<360;++i) {
        const double t=i/60.;
        const cv::Vec3d center{.08+.03*t,.1,3.5-.05*t};
        const auto f=view(phase+omega*t,center,.19,.31,one,i%2);
        const auto a=tracker.update(t,f.ds,f.ps);
        check(a && a->count==f.ds.size() && a->track_id==1,"lost current plate or identity");
        if (a->count==2) check(a->indices[0]!=a->indices[1],"duplicate plate");
        const double r0=a->radii_m[0],r1=a->radii_m[1];
        check(std::abs(a->radius_m-.5*(r0+r1))<1e-12,"mean radius");
        if (i>=150) {
            check(cv::norm(a->center_m-center)<.009,"moving center after convergence");
            check(cv::norm(a->center_m-previous)<.005,"center jump on slot change");
            check(std::abs(a->omega_rad_s-omega)<.10,"rotation rate");
            check(std::abs(std::min(r0,r1)-.19)<.008 &&
                  std::abs(std::max(r0,r1)-.31)<.008,"independent radii");
            if (!equal_priors) check((r0>r1)==swap_priors,"swapped radius groups");
        }
        previous=a->center_m;
    }
}

void association(bool alternating) {
    BodyConfig cfg;
    cfg.alternating=alternating;
    cfg.initial_radius_m=.19;
    cfg.second_radius_m=.31;
    const double b=alternating ? .31 : .19;
    const cv::Vec3d center{.03,.12,3.6};
    BodyTracker tracker(cfg), control(cfg);
    for (int i=0;i<120;++i) {
        const double t=i/60.;
        auto f=view(-.70+4*t,center,.19,b,false,i%2);
        const auto& read=tracker;
        const auto state=read.state();
        const double cost=read.association_cost(0,t,f.ds,f.ps);
        check(i ? cost>=0 && cost<18 : std::isinf(cost),"single plate gate");
        check(read.association_cost(0,t,f.ds,f.ps)==cost &&
              read.state()==state,"association query must be pure");
        check(std::isinf(read.association_cost(f.ds.size(),t,f.ds,f.ps)) &&
              std::isinf(read.association_cost(0,t+.3,f.ds,f.ps)),"bad index or expired");
        auto invalid=f;
        invalid.ds[0].inferred=true;
        check(std::isinf(read.association_cost(0,t,invalid.ds,invalid.ps)),"inferred");
        invalid.ds[0]=f.ds[0];
        invalid.ds[0].team=Team::Red;
        check(std::isinf(read.association_cost(0,t,invalid.ds,invalid.ps)),"team");
        invalid.ds[0]=f.ds[0];
        invalid.ds[0].label=Label::Four;
        check(std::isinf(read.association_cost(0,t,invalid.ds,invalid.ps)),"label");
        invalid.ds[0]=f.ds[0];
        invalid.ps[0].best->position_m[0]+=2;
        check(std::isinf(read.association_cost(0,t,invalid.ds,invalid.ps)),"distant vehicle");
        invalid.ps[0].alternate=f.ps[0].best;
        invalid.ps[0].orientation_ambiguous=true;
        check(read.association_cost(0,t,invalid.ds,invalid.ps)==cost,"alternate branch");
        invalid.ps[0].status=PoseStatus::HighResidual;
        check(std::isinf(read.association_cost(0,t,invalid.ds,invalid.ps)),"invalid pose");
        const auto a=tracker.update(t,f.ds,f.ps), c=control.update(t,f.ds,f.ps);
        check(a && c && a->center_m==c->center_m && a->radii_m==c->radii_m &&
              a->omega_rad_s==c->omega_rad_s && a->state==c->state,"query mutated filter");
        if (!i) check(a->count==2 && cv::norm(a->center_m-center)<1e-8,"initial pair");
        if (!alternating) check(a->radii_m[0]==a->radius_m && a->radii_m[1]==a->radius_m,
                                "single-radius compatibility");
    }
    check(!tracker.update(2.,{},{}) && tracker.state()==BodyState::Coasting,"missing measurement");
    const auto f=view(-.70+4*2.02,center,.19,b,false,false);
    check(std::isfinite(tracker.association_cost(0,2.02,f.ds,f.ps)),"short occlusion");
    check(!tracker.update(2.4,{},{}) && tracker.state()==BodyState::Lost,"expiration");
    const auto a=tracker.update(2.42,f.ds,f.ps);
    check(a && a->track_id==2,"reinitialization");
    tracker.reset();
    check(std::isinf(tracker.association_cost(0,.1,f.ds,f.ps)),"reset removes prediction");
}
} // namespace

int main() try {
    for (double bad:{0.,-.1,2.,std::numeric_limits<double>::quiet_NaN()}) {
        BodyConfig cfg;
        cfg.alternating=true;
        cfg.second_radius_m=bad;
        bool rejected=false;
        try { BodyTracker tracker(cfg); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected,"invalid second radius");
    }
    association(false);
    association(true);
    for (int j=0;j<4;++j) {
        // Start either on a single face or on an adjacent pair, from both parities.
        const double phase=.014+j*CV_PI/2;
        for (double speed:{3.,-6.,9.,-12.}) {
            rotation(phase,speed,true,false,false);
            rotation(phase-.68,speed,false,true,false);
            rotation(phase-.4,speed,false,false,true);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
