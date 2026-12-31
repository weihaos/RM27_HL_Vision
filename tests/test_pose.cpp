#include <rm27/pose.hpp>
#include <opencv2/calib3d.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace rm27;
const cv::Size image{1280, 720};
constexpr double rad = CV_PI / 180.0;

void check(bool hit, const char* message) {
    if (!hit) throw std::runtime_error(message); // active in Release
}
template<class F> void invalid(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

void angles(const Angles& result, double yaw, double pitch) {
    check(std::abs(result.yaw_deg-yaw) < .01, "yaw in degrees");
    check(std::abs(result.pitch_deg-pitch) < .01, "pitch in degrees");
}

// Synthetic 170 x 150 mm rectangle with calibrated but offset principal point.
PoseConfig fixture() {
    PoseConfig c;
    c.camera.image_size = image;
    c.camera.K = {1000,0,612, 0,960,338, 0,0,1};
    c.plates[static_cast<int>(Label::Three)] = PlateSize{.17,.15};
    return c;
}

Detection roundTrip(const PoseConfig& cfg, double yaw, double pitch,
                    double normalYaw, double normalPitch, double roll) {
    const double a=yaw*rad, b=pitch*rad;
    const cv::Vec3d t = 2.*cv::Vec3d{std::sin(a)*std::cos(b), -std::sin(b), std::cos(a)*std::cos(b)};
    cv::Matx33d ry,rx,rz;
    cv::Rodrigues(cv::Vec3d{0,normalYaw*rad,0}, ry);
    cv::Rodrigues(cv::Vec3d{normalPitch*rad,0,0}, rx);
    cv::Rodrigues(cv::Vec3d{0,0,roll*rad}, rz);
    const cv::Matx33d R = ry*rx*rz;
    const std::vector<cv::Point3d> p{{-.085,-.075,0},{.085,-.075,0},{.085,.075,0},{-.085,.075,0}};
    std::vector<cv::Point2d> uv;
    cv::projectPoints(p,R,t,cfg.camera.K,cfg.camera.distortion,uv);
    Detection d{};
    d.label = Label::Three;
    for (size_t i=0; i<4; ++i) d.quad[i] = uv[i];

    auto result = PoseSolver(cfg).solve(d,image);
    check(result.status == PoseStatus::Ok && result.best && result.ray, "missing pose");
    const auto& s = *result.best;
    angles(*result.ray,yaw,pitch);
    angles(s.bearing,yaw,pitch);
    angles(s.normal,normalYaw,normalPitch);
    check(cv::norm(s.position_m-t) < 1.e-4 && std::abs(s.range_m-2.) < 1.e-4, "metric center and range");
    check(cv::norm(s.R_camera_from_plate-R) < 1.e-3, "plate-to-camera rotation");
    check(s.rms_px >= 0 && s.rms_px < .01, "projection residual");
    return d;
}

void run() {
    auto cfg = fixture();
    roundTrip(cfg, 0,0, 0,0,0);
    cfg.camera.distortion = {-.14,.03,.001,-.002,.001};
    roundTrip(cfg, -19,9, 42,12,4);
    auto d = roundTrip(cfg, 18,-11, -52,-8,-6);
    PoseSolver solver(cfg);
    check(solver.solve(d,image).best.has_value(), "first observation");
    auto reject = [&](const Detection& sample, PoseStatus status) {
        auto r = solver.solve(sample,image);
        check(r.status == status && !r.best && !r.alternate,"invalid observation or stale pose");
    };
    auto bad = d;
    bad.inferred = true;
    reject(bad,PoseStatus::Inferred);
    bad = d;
    bad.quad[0].x = std::numeric_limits<float>::quiet_NaN();
    reject(bad,PoseStatus::InvalidQuad);
    bad.quad = {cv::Point2f{50,50},{100,50},{60,60},{50,100}};
    reject(bad,PoseStatus::InvalidQuad);
    bad.quad = {cv::Point2f{50,50},{52,50},{52,110},{50,110}};
    reject(bad,PoseStatus::TooSmall);
    d.label = Label::Base;
    auto ray = solver.solve(d,image);
    check(ray.status == PoseStatus::BearingOnly && ray.ray && !ray.best && !ray.alternate,"unknown size");
    angles(*ray.ray,18,-11);
    invalid([&]{ solver.solve(d,{640,360}); });
    invalid([&]{ PoseConfig c; c.camera.image_size=image; PoseSolver s(c); });
    bad=d;
    bad.quad={cv::Point2f{10,10},{110,10},{140,11},{40,11}};
    reject(bad,PoseStatus::TooSmall);
    auto edge=fixture();
    edge.camera.K={600,0,640,0,600,360,0,0,1};
    edge.camera.distortion={-.26,.05,0,0,0};
    roundTrip(edge,47.73,-5.76,5.73,0,0);
    auto strict=fixture();
    strict.max_rms_px=.001;
    auto crooked=roundTrip(fixture(),0,0,20,0,0);
    crooked.quad[1].x+=4;
    auto rejected=PoseSolver(strict).solve(crooked,image);
    check(rejected.status==PoseStatus::HighResidual && !rejected.best,"inconsistent corners");
    invalid([&]{ auto c=cfg; c.camera.K(0,0)=0; PoseSolver s(c); });
    invalid([&]{ auto c=cfg; c.plates[0]=PlateSize{.17,-.15}; PoseSolver s(c); });
}
}

int main() try {
    run();
    std::cout << "Pose projection and validity checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
