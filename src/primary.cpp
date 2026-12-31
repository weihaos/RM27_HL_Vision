#include <rm27/primary.hpp>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace rm27 {

PrimarySelector::PrimarySelector(double switch_ratio) : switch_ratio_(switch_ratio) {
    if (!std::isfinite(switch_ratio) || switch_ratio < 1.)
        throw std::invalid_argument("switch ratio must be finite and at least one");
}

std::optional<PrimaryObservation> PrimarySelector::select(
    const std::vector<Detection>& detections, const std::vector<PoseResult>& poses) {
    if (detections.size()!=poses.size())
        throw std::invalid_argument("expected one pose per detection");

    struct Candidate {
        PrimaryObservation observation;
        Anchor anchor;
        bool metric;
        double area;
        float score;
        double error;
        // Geometry breaks ties independently of the detector's enumeration.
        auto rank() const {
            return std::make_tuple(metric, area, score, -error, -anchor.center.x, -anchor.center.y,
                                   anchor.team, anchor.label);
        }
    };
    std::optional<Candidate> best, same, match;
    double nearest=0;
    for (std::size_t i=0; i<poses.size(); ++i) {
        const auto& d=detections[i];
        const auto& p=poses[i];
        if (d.inferred || !std::isfinite(d.score) || d.score<=0) continue;
        const bool metric=p.status==PoseStatus::Ok && p.best.has_value();
        if (!metric && !(p.status==PoseStatus::BearingOnly && p.ray)) continue;
        const Angles angles=metric ? p.best->bearing : *p.ray;
        if (!std::isfinite(angles.pitch_deg) || !std::isfinite(angles.yaw_deg)) continue;

        const auto& q=d.quad;
        const cv::Point2d u=q[2]-q[0], v=q[3]-q[1];
        const double area=.5*std::abs(u.cross(v));
        const double height=.5*(cv::norm(q[3]-q[0])+cv::norm(q[2]-q[1]));
        if (!std::isfinite(area) || !std::isfinite(height) || area<=0 || height<=0) continue;
        const cv::Point2d center=(q[0]+q[1]+q[2]+q[3])*.25f;
        Candidate c{{i,angles}, {d.team,d.label,center,height}, metric,
                    area, d.score, metric ? p.best->rms_px : 0.};
        if (!best || c.rank()>best->rank()) best=c;

        if (!previous_ || previous_->team!=d.team || previous_->label!=d.label) continue;
        if (!same || c.rank()>same->rank()) same=c;
        const double offset=cv::norm(center-previous_->center);
        if (offset>.5*(height+previous_->height)) continue;
        if (!match || offset<nearest || (offset==nearest && c.rank()>match->rank())) {
            match=c;
            nearest=offset;
        }
    }
    if (!best) {
        reset();
        return std::nullopt;
    }
    // A clear size advantage permits immediate change. For a small advantage,
    // require the same challenger to lead again on the next frame. An invalid
    // incumbent is replaced immediately, without waiting for confirmation.
    std::optional<Anchor> pending;
    if (match && match->metric==best->metric) {
        const auto& next=same->anchor;
        const bool confirmed=pending_ && pending_->team==next.team && pending_->label==next.label &&
            cv::norm(next.center-pending_->center)<=.5*(next.height+pending_->height);
        best=match;
        if (same->area>match->area) {
            if (confirmed || same->area>match->area*switch_ratio_) best=same;
            else pending=next;
        }
    }
    pending_=pending;
    previous_=best->anchor;
    return best->observation;
}

} // namespace rm27
