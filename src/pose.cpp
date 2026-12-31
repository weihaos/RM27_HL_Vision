#include <rm27/pose.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace rm27 {
namespace {
using Pixels = std::vector<cv::Point2d>;
using Points = std::vector<cv::Point3d>;

bool positive(double x) { return std::isfinite(x) && x > 0; }

Angles angles(const cv::Vec3d& v) {
    return {std::atan2(v[0], v[2]) * 180 / CV_PI,
            std::atan2(-v[1], std::hypot(v[0], v[2])) * 180 / CV_PI};
}

bool ordered(const Pixels& p) {
    for (size_t i=0; i<4; ++i) {
        auto a = p[(i+1)%4] - p[i];
        auto b = p[(i+2)%4] - p[(i+1)%4];
        if (!positive(a.cross(b))) return false;
    }
    return true;
}

// The image of a planar rectangle's center is the intersection of its
// diagonals in an undistorted pinhole image, even under strong foreshortening.
std::optional<Angles> centerRay(const Pixels& p) {
    if (!ordered(p)) return {};
    auto a = p[2] - p[0], b = p[3] - p[1];
    double t = (p[1] - p[0]).cross(b) / a.cross(b);
    auto center = p[0] + t*a;
    if (!(t>0 && t<1 && std::isfinite(center.x) && std::isfinite(center.y))) return {};
    return angles({center.x, center.y, 1});
}

std::optional<PoseCandidate> evaluate(const Points& object, const Pixels& pixels,
    const CameraModel& camera, const cv::Vec3d& r, const cv::Vec3d& t) {
    if (!std::isfinite(cv::norm(r)) || !positive(t[2]) || !positive(cv::norm(t))) return {};
    cv::Matx33d R;
    cv::Rodrigues(r, R);
    cv::Vec3d inward{R(0,2), R(1,2), R(2,2)};
    if (!positive(inward.dot(t))) return {};
    for (auto p : object)
        if (!positive(R(2,0)*p.x + R(2,1)*p.y + t[2])) return {};
    Pixels reproj;
    cv::projectPoints(object, r, t, camera.K, camera.distortion, reproj);
    double sq=0;
    for (size_t i=0; i<4; ++i) {
        auto e = pixels[i]-reproj[i];
        sq += e.dot(e);
    }
    if (!std::isfinite(sq)) return {};
    return PoseCandidate{t, R, cv::norm(t), angles(t), angles(inward), std::sqrt(sq/4)};
}
} // namespace

const char* name(PoseStatus s) {
    switch (s) {
        case PoseStatus::Ok: return "ok";
        case PoseStatus::InvalidQuad: return "invalid_quad";
        case PoseStatus::TooSmall: return "too_small";
        case PoseStatus::Inferred: return "inferred";
        case PoseStatus::BearingOnly: return "bearing_only";
        case PoseStatus::HighResidual: return "high_residual";
        case PoseStatus::NoSolution: return "no_solution";
    }
    return "unknown";
}

PoseSolver::PoseSolver(PoseConfig config) : config_(std::move(config)) {
    const auto& c=config_.camera;
    const auto& k=c.K;
    if (c.image_size.width<=0 || c.image_size.height<=0 ||
        !positive(k(0,0)) || !positive(k(1,1)) ||
        !std::isfinite(k(0,2)) || !std::isfinite(k(1,2)) ||
        k(0,1)!=0 || k(1,0)!=0 || k(2,0)!=0 || k(2,1)!=0 || k(2,2)!=1)
        throw std::invalid_argument("invalid pinhole camera matrix or calibration image size");
    const auto n=c.distortion.size();
    if ((n!=0 && n!=4 && n!=5 && n!=8 && n!=12 && n!=14) ||
        !std::all_of(c.distortion.begin(), c.distortion.end(), [](double x){return std::isfinite(x);}))
        throw std::invalid_argument("invalid OpenCV pinhole distortion coefficients");
    for (const auto& s : config_.plates)
        if (s && (!positive(s->width_m) || !positive(s->height_m)))
            throw std::invalid_argument("invalid light center dimensions in meters");
    if (!positive(config_.max_rms_px) || !positive(config_.min_edge_px) ||
        !(config_.ambiguity_gap_px>=0 && std::isfinite(config_.ambiguity_gap_px)))
        throw std::invalid_argument("invalid pose quality thresholds");
}

PoseResult PoseSolver::solve(const Detection& d, cv::Size full) const {
    const auto& c=config_.camera;
    if (full!=c.image_size) throw std::invalid_argument("calibration size differs from full input image");
    auto index=static_cast<size_t>(d.label);
    if (index>=config_.plates.size()) throw std::invalid_argument("unknown panel label");
    PoseResult out;
    const auto reject = [&](PoseStatus status) {
        out.status=status;
        return out;
    };
    if (d.inferred && !config_.allow_inferred) return reject(PoseStatus::Inferred);
    Pixels pixels(d.quad.begin(), d.quad.end());
    if (!ordered(pixels)) return reject(PoseStatus::InvalidQuad);
    double longest=0;
    for (size_t i=0; i<4; ++i) {
        const double edge=cv::norm(pixels[(i+1)%4]-pixels[i]);
        if (edge<config_.min_edge_px) return reject(PoseStatus::TooSmall);
        longest=std::max(longest,edge);
    }
    // Side lengths alone miss nearly collinear, heavily sheared quads.
    const double area=.5*(pixels[2]-pixels[0]).cross(pixels[3]-pixels[1]);
    if (area<longest*config_.min_edge_px) return reject(PoseStatus::TooSmall);
    try {
        Pixels normalized;
        cv::undistortPoints(pixels,normalized,c.K,c.distortion,cv::noArray(),cv::noArray(),
                            {cv::TermCriteria::COUNT|cv::TermCriteria::EPS,30,1e-8});
        out.ray=centerRay(normalized);
        if (!out.ray) return reject(PoseStatus::InvalidQuad);
        const auto& size=config_.plates[index];
        if (!size) return reject(PoseStatus::BearingOnly);
        const double w=size->width_m/2, h=size->height_m/2;
        const Points board{{-w,-h,0},{w,-h,0},{w,h,0},{-w,h,0}};
        std::vector<cv::Vec3d> rv, tv;
        cv::solvePnPGeneric(board,normalized,cv::Matx33d::eye(),cv::noArray(),rv,tv,
                            false,cv::SOLVEPNP_IPPE);
        // IPPE produces at most two physically distinct planar candidates.
        std::array<PoseCandidate,2> candidates{};
        size_t count=0;
        for (size_t i=0; i<rv.size() && count<2; ++i) {
            auto s=evaluate(board,pixels,c,rv[i],tv[i]);
            if (!s) continue;
            candidates[count++]=*s;
        }
        if (!count) return reject(PoseStatus::NoSolution);
        if (count==2 && candidates[1].rms_px<candidates[0].rms_px)
            std::swap(candidates[0],candidates[1]);
        if (candidates[0].rms_px>config_.max_rms_px) return reject(PoseStatus::HighResidual);
        out.best=candidates[0];
        if (count==2) {
            out.alternate=candidates[1];
            // Conservative heuristic. A larger residual also raises the gap
            // needed to distinguish hypotheses. This is not a probability.
            out.orientation_ambiguous=candidates[1].rms_px-candidates[0].rms_px<=
                std::max(config_.ambiguity_gap_px,2.*candidates[0].rms_px);
        }
        out.status=PoseStatus::Ok;
        return out;
    } catch (const cv::Exception&) {
        return reject(PoseStatus::NoSolution);
    }
}
} // namespace rm27
