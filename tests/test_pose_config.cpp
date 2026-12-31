#include <rm27/pose.hpp>
#include <opencv2/calib3d.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace rm27;
void check(bool b, const char* msg) {
    if (!b) throw std::runtime_error(msg);
}
}

int main(int argc, char** argv) try {
    check(argc==3, "expected config directory and scratch path");
    namespace fs=std::filesystem;
    fs::path dir=argv[1], path=argv[2];
    auto full=loadPoseConfig((dir/"pose_tongji_demo.yml").string());
    auto crop=loadPoseConfig((dir/"pose_tongji_crop720.yml").string());
    check(full.reference_only && crop.reference_only, "reference label");
    check(full.camera.image_size==cv::Size(1440,1080) &&
          crop.camera.image_size==cv::Size(1280,720), "wrong image size");
    check(full.camera.distortion==crop.camera.distortion,"crop must preserve distortion");
    auto k=full.camera.K;
    k(0,2)-=80;
    k(1,2)-=180;
    check(cv::norm(k-crop.camera.K)<1e-9,"principal point offset");
    for (auto& s:crop.plates) check(!s,"no reference dimensions");
    auto photo=loadPoseConfig((dir/"pose_rm27_photo_720.yml").string());
    check(photo.reference_only && !photo.allow_inferred, "photo estimate flags");
    check(photo.camera.image_size==crop.camera.image_size &&
          cv::norm(photo.camera.K-crop.camera.K)<1e-9 &&
          photo.camera.distortion==crop.camera.distortion, "photo estimate camera");
    for (auto& s:photo.plates)
        check(s && s->width_m==.111 && s->height_m==.098, "photo estimate units");
    // Synthetic projection validates units and ordering, not the physical dimensions.
    const std::vector<cv::Point3d> points{{-.0555,-.049,0},{.0555,-.049,0},
                                          {.0555,.049,0},{-.0555,.049,0}};
    const cv::Vec3d xyz{.17,-.08,2.7};
    std::vector<cv::Point2d> pixels;
    cv::projectPoints(points, cv::Vec3d{.15,.48,.06}, xyz, photo.camera.K,
                      photo.camera.distortion, pixels);
    Detection d{};
    d.label=Label::Three;
    for (int i=0;i<4;++i) d.quad[i]=pixels[i];
    auto result=PoseSolver(photo).solve(d, photo.camera.image_size);
    check(result.best && cv::norm(result.best->position_m-xyz)<1e-4, "photo config projection");
    auto ray=PoseSolver(crop).solve(d, crop.camera.image_size);
    check(ray.status==PoseStatus::BearingOnly && !ray.best && ray.ray && result.ray &&
          ray.ray->yaw_deg==result.ray->yaw_deg && ray.ray->pitch_deg==result.ray->pitch_deg,
          "size must not change center ray");
    auto demo=loadPoseConfig((dir/"pose_synthetic.yml").string());
    for (auto& s:demo.plates) check(s && s->width_m==.170,"synthetic board");
    const std::string data=R"(%YAML:1.0
---
image_width: 1280
image_height: 720
camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [820., 0., 630., 0., 830., 344., 0., 0., 1.]
distortion_coefficients: !!opencv-matrix
   rows: 5
   cols: 1
   dt: d
   data: [-0.15,0.01,0.,0.,0.]
plate_sizes_m:
   id3: [0.170,0.150]
)";
    std::ofstream(path) << data;
    auto cfg=loadPoseConfig(path.string());
    check(cfg.camera.K(0,2)==630 && cfg.camera.distortion.size()==5,"OpenCV matrix conversion");
    check(cfg.plates[1] && !cfg.plates[0],"per-label dimensions");
    PoseSolver solver(cfg);
    std::ofstream(path) << data << "distortion_model: equidistant\n";
    bool rejected=false;
    try { loadPoseConfig(path.string()); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"fisheye read as standard pinhole");
    fs::remove(path);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
