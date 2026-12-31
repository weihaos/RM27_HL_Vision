#pragma once

#include <rm27/pose.hpp>
#include <cstddef>

namespace rm27 {

// Index into the current detection and pose vectors. The two angles always
// describe one observed plate center in camera coordinates.
struct PrimaryObservation {
    std::size_t detection_index;
    Angles bearing;
};

class PrimarySelector {
public:
    explicit PrimarySelector(double switch_ratio = 1.25);
    // One instance per ordered camera stream. Call once per frame, even when
    // detections is empty. No previous angle or pose is stored or re-emitted.
    std::optional<PrimaryObservation> select(const std::vector<Detection>& detections,
                                             const std::vector<PoseResult>& poses);
    void reset() { previous_.reset(); pending_.reset(); }
private:
    struct Anchor {
        Team team;
        Label label;
        cv::Point2d center;
        double height;
    };
    std::optional<Anchor> previous_, pending_;
    double switch_ratio_;
};

} // namespace rm27
