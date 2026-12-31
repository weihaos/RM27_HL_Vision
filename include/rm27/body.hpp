#pragma once
#include <rm27/pose.hpp>
#include <cstdint>
#include <memory>

namespace rm27 {

// Model of the horizontal ring of four equally spaced, equal-height plates.
// The camera is fixed. Camera Y is assumed parallel to the rotation axis.
struct BodyConfig {
    double initial_radius_m = .25;    // geometry prior, not an official dimension
    double max_gap_s = .20;           // maximum duration of measurement loss
    int confirm_frames = 3;
};

enum class BodyState { Lost, Tentative, Tracking, Coasting };
const char* name(BodyState state);

struct BodyObservation {
    std::uint64_t track_id;
    Team team;
    Label label;
    BodyState state;
    cv::Vec3d center_m, velocity_m_s;
    Angles bearing;
    double distance_m;
    double omega_rad_s;  // positive when the nearest face moves towards camera +X
    double radius_m;
    std::array<std::size_t, 2> indices{};  // original detection indices used this frame
    std::size_t count = 0;
};

class BodyTracker {
public:
    explicit BodyTracker(BodyConfig config={});
    ~BodyTracker();
    BodyTracker(BodyTracker&&) noexcept;
    BodyTracker& operator=(BodyTracker&&) noexcept;
    // One active vehicle per stream. Call for every frame, including empty ones.
    // Strictly increasing capture timestamps in seconds. No measurement -> nullopt.
    std::optional<BodyObservation> update(double time_s,
        const std::vector<Detection>& detections, const std::vector<PoseResult>& poses);
    BodyState state() const;
    void reset(); // discard association on a seek or camera change; IDs are not reused
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace rm27
