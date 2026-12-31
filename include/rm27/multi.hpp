#pragma once

#include <rm27/body.hpp>

namespace rm27 {

struct MultiConfig {
    BodyConfig body;
    std::size_t max_tracks = 16; // includes associations waiting for a short occlusion to end
    double min_birth_score = .80; // weak single faces must be confirmed before publication
};

struct MultiObservation {
    // Only tracks supported by this frame's own observations. No interpolated poses.
    std::vector<BodyObservation> tracks;
    // Exactly one of the above measurements when the list is nonempty.
    std::optional<BodyObservation> primary;
    std::size_t coasting = 0;
};

class MultiBodyTracker {
public:
    explicit MultiBodyTracker(MultiConfig config={});
    ~MultiBodyTracker();
    MultiBodyTracker(MultiBodyTracker&&) noexcept;
    MultiBodyTracker& operator=(MultiBodyTracker&&) noexcept;
    // Timings and coordinates have the same contract as BodyTracker.
    MultiObservation update(double time_s, const std::vector<Detection>& detections,
                            const std::vector<PoseResult>& poses);
    void reset(); // camera change or seek; previously allocated IDs are not reused
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rm27
