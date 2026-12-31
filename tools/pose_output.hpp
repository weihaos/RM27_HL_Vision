#pragma once
#include <rm27/pose.hpp>
#include <ostream>

namespace pose_io {
inline void angles(std::ostream& out, rm27::Angles a) {
    out << "{\"yaw_deg\":" << a.yaw_deg << ",\"pitch_deg\":" << a.pitch_deg << '}';
}

inline void candidate(std::ostream& out, const std::optional<rm27::PoseCandidate>& c) {
    if (!c) { out << "null"; return; }
    const auto& t=c->position_m;
    out << "{\"position_m\":[" << t[0] << ',' << t[1] << ',' << t[2]
        << "],\"range_m\":" << c->range_m << ",\"bearing\":";
    angles(out,c->bearing);
    out << ",\"normal\":";
    angles(out,c->normal);
    out << ",\"R_camera_from_plate\":[";
    for (int i=0;i<3;i++) {
        if (i) out << ',';
        auto row=c->R_camera_from_plate.val+i*3;
        out << '[' << row[0] << ',' << row[1] << ',' << row[2] << ']';
    }
    out << "],\"rms_px\":" << c->rms_px << '}';
}

inline void write(std::ostream& out, const rm27::PoseResult& r, bool reference) {
    out << ",\"pose\":{\"status\":\"" << rm27::name(r.status)
        << "\",\"reference_only\":" << (reference?"true":"false")
        << ",\"orientation_ambiguous\":" << (r.orientation_ambiguous?"true":"false")
        << ",\"ray\":";
    if (r.ray) angles(out,*r.ray);
    else out << "null";
    out << ",\"best\":";
    candidate(out,r.best);
    out << ",\"alternate\":";
    candidate(out,r.alternate);
    out << '}';
}
} // namespace pose_io
