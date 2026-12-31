#include <rm27/pose.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rm27 {
namespace {
double scalar(const cv::FileNode& n) {
    if ((!n.isInt() && !n.isReal()) || !std::isfinite(n.real()))
        throw std::invalid_argument("pose config expects a finite number");
    return n.real();
}

std::vector<double> values(const cv::FileNode& node) {
    std::vector<double> v;
    if (node.isSeq()) {
        for (const auto& k : node) v.push_back(scalar(k));
    } else if (node.isMap()) {
        cv::Mat mat;
        node >> mat;
        if (mat.empty() || mat.channels()!=1)
            throw std::invalid_argument("invalid OpenCV calibration matrix");
        mat.reshape(1,1).convertTo(v, CV_64F);
    } else {
        throw std::invalid_argument("expected a flat sequence or an OpenCV calibration matrix");
    }
    return v;
}

PlateSize dimensions(const cv::FileNode& n) {
    auto v=values(n);
    if (v.size()!=2) throw std::invalid_argument("plate size requires [width_m, height_m]");
    return {v[0],v[1]};
}
} // namespace

PoseConfig loadPoseConfig(const std::string& path) {
    cv::FileStorage f(path, cv::FileStorage::READ);
    if (!f.isOpened()) throw std::invalid_argument("cannot open calibration " + path);
    PoseConfig cfg;
    auto& c=cfg.camera;
    const auto model=f["camera_model"];
    if (!model.empty() && model.string()!="pinhole")
        throw std::invalid_argument("pose solver requires a pinhole camera");
    const auto lens=f["distortion_model"];
    if (!lens.empty() && lens.string()!="plumb_bob" &&
        lens.string()!="rational_polynomial" && lens.string()!="opencv")
        throw std::invalid_argument("unsupported distortion model");
    if (!f["image_width"].isInt() || !f["image_height"].isInt())
        throw std::invalid_argument("provide calibration image_width and image_height");
    c.image_size={int(f["image_width"]),int(f["image_height"])};
    const auto v=values(f["camera_matrix"]);
    if (v.size()!=9) throw std::invalid_argument("camera_matrix requires 9 row-major entries");
    c.K=cv::Matx33d(v.data());
    auto dist=f["distort_coeffs"];
    if (dist.empty()) dist=f["distortion_coefficients"];
    if (dist.empty() && !dist.isSeq())
        throw std::invalid_argument("supply distortion coefficients or an explicit empty sequence");
    c.distortion=values(dist);
    const auto sizes=f["plate_sizes_m"];
    if (!sizes.empty()) {
        if (!sizes.isMap()) throw std::invalid_argument("plate_sizes_m must be a mapping");
        if (!sizes["all"].empty()) cfg.plates.fill(dimensions(sizes["all"]));
        const std::array<std::string,6> keys{"id1","id3","id4","id7","base","outpost"};
        for (const auto& entry : sizes) {
            if (entry.name()=="all") continue;
            auto it=std::find(keys.begin(),keys.end(),entry.name());
            if (it==keys.end()) throw std::invalid_argument("unknown plate size key " + entry.name());
            cfg.plates[it-keys.begin()]=dimensions(entry);
        }
    }
    if (!f["min_edge_px"].empty()) cfg.min_edge_px=scalar(f["min_edge_px"]);
    if (!f["max_rms_px"].empty()) cfg.max_rms_px=scalar(f["max_rms_px"]);
    if (!f["ambiguity_gap_px"].empty()) cfg.ambiguity_gap_px=scalar(f["ambiguity_gap_px"]);
    if (!f["allow_inferred"].empty()) {
        double a=scalar(f["allow_inferred"]);
        if (a!=0 && a!=1) throw std::invalid_argument("allow_inferred must be 0 or 1");
        cfg.allow_inferred=a!=0;
    }
    if (!f["reference_only"].empty()) {
        double a=scalar(f["reference_only"]);
        if (a!=0 && a!=1) throw std::invalid_argument("reference_only must be 0 or 1");
        cfg.reference_only=a!=0;
    }
    return cfg;
}
} // namespace rm27
