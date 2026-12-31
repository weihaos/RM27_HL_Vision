#pragma once

#include <rm27/detector.hpp>
#include <optional>
#include <string>

namespace rm27 {

// Pinhole camera in the detector's full image coordinates, without skew.
// The distortion coefficients follow OpenCV's standard pinhole ordering.
struct CameraModel {
    cv::Size image_size{};
    cv::Matx33d K = cv::Matx33d::zeros();
    std::vector<double> distortion;
};

// Physical distances between the centers of opposing luminous rails.
struct PlateSize {
    double width_m = 0, height_m = 0;
};

struct PoseConfig {
    CameraModel camera;
    // Index by Label. Missing size permits a bearing but no metric pose.
    std::array<std::optional<PlateSize>, 6> plates{};
    double max_rms_px = 1.5;
    double ambiguity_gap_px = 0.5;
    double min_edge_px = 4.0;
    bool allow_inferred = false;
    bool reference_only = false; // provenance flag for example intrinsics in the offline tool
};

struct Angles {
    double yaw_deg, pitch_deg; // right positive, up positive
};

struct PoseCandidate {
    // P_camera = R_camera_from_plate * P_plate + position_m.
    // Board axes are right, down and into the panel, origin at its center.
    cv::Vec3d position_m;
    cv::Matx33d R_camera_from_plate;
    double range_m;
    Angles bearing;       // line from camera to plate center
    Angles normal;        // direction of the plate's +Z axis, not full rotation
    double rms_px;
};

enum class PoseStatus {
    Ok, InvalidQuad, TooSmall, Inferred, BearingOnly, NoSolution, HighResidual
};
const char* name(PoseStatus status);

struct PoseResult {
    PoseStatus status = PoseStatus::NoSolution;
    // Center ray from undistorted diagonals, also available without a size.
    std::optional<Angles> ray;
    std::optional<PoseCandidate> best;
    std::optional<PoseCandidate> alternate; // diagnostic, may exceed max_rms_px
    bool orientation_ambiguous = false;
};

class PoseSolver {
public:
    explicit PoseSolver(PoseConfig config);
    // A size mismatch is a calibration error, including when detecting an ROI.
    PoseResult solve(const Detection& detection, cv::Size full_image_size) const;
private:
    PoseConfig config_;
};

PoseConfig loadPoseConfig(const std::string& path);

} // namespace rm27
