#include <rm27/primary.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace rm27;
namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
Detection plate(float x, float width, Label label=Label::Three) {
    return {{{{x,0},{x+width,0},{x+width,40},{x,40}}},Team::Red,label,1,1,1};
}
PoseResult metric(double yaw) {
    PoseResult p;
    p.status=PoseStatus::Ok;
    p.ray=Angles{yaw+.1,5};
    p.best=PoseCandidate{};
    p.best->bearing=Angles{yaw,-3};
    p.best->normal=Angles{50,20};
    return p;
}
}

int main() try {
    PrimarySelector select;
    auto left=plate(50,40), right=plate(200,39), other=plate(350,80,Label::Four);
    auto l=metric(-6), r=metric(4);
    auto a=select.select({left,right},{l,r});
    check(a && a->detection_index==0 && a->bearing.yaw_deg==-6 &&
          a->bearing.pitch_deg==-3, "expect exactly the left center");
    right=plate(198,45);
    l=metric(-5);
    a=select.select({right,left},{r,l});
    check(a && a->detection_index==1 && a->bearing.yaw_deg==-5, "identity over order and small size change");
    a=select.select({left,right},{l,r});
    check(a && a->detection_index==1, "repeat advantage switches on second observation");
    select.reset();
    select.select({left},{l});
    select.select({right,left},{r,l});
    select.select({left},{l});
    a=select.select({left,right},{l,r});
    check(a && a->detection_index==0, "miss broke challenger streak");
    a=select.select({left,plate(430,44)},{l,r});
    check(a && a->detection_index==0, "different challenger cannot inherit a confirmation");
    right=plate(193,55);
    a=select.select({left,right,other},{l,r,metric(10)});
    check(a && a->detection_index==1, "larger second panel of current identity");
    auto rejected=r;
    rejected.status=PoseStatus::HighResidual;
    a=select.select({left,right},{l,rejected});
    check(a && a->detection_index==0, "reject failed previous board");
    left.inferred=true;
    check(!select.select({left,right},{l,rejected}), "no stale angle after failed frame");
    check(!select.select({},{}), "no angle on empty frame");
    left.inferred=false;
    right=plate(200,42);
    a=select.select({right,left},{r,l});
    check(a && a->detection_index==0, "reacquire after invalid frame");
    select.reset();
    a=select.select({left,other},{l,metric(10)});
    check(a && a->detection_index==1, "reset between streams");
    PoseResult ray;
    ray.status=PoseStatus::BearingOnly;
    ray.ray=Angles{-4,2};
    a=select.select({other},{ray});
    check(a && a->bearing.pitch_deg==2, "angular observation without plate size");
    a=select.select({other,left},{ray,l});
    check(a && a->detection_index==1, "metric first");
    auto invalid=metric(std::numeric_limits<double>::quiet_NaN());
    check(!select.select({left},{invalid}), "non-finite bearing");
    bool caught=false;
    try { select.select({left},{}); } catch (const std::invalid_argument&) { caught=true; }
    check(caught, "invalid correspondence count");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
