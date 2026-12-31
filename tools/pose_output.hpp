#pragma once
#include <rm27/primary.hpp>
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

inline void primary(std::ostream& out, const std::optional<rm27::PrimaryObservation>& selected,
                    const std::vector<rm27::Detection>& ds,
                    const std::vector<rm27::PoseResult>& poses, bool reference) {
    out << ",\"primary\":";
    if (!selected) { out << "null"; return; }
    const auto i=selected->detection_index;
    const auto& p=poses[i];
    out << "{\"detection_index\":" << i << ",\"team\":\"" << rm27::name(ds[i].team)
        << "\",\"label\":\"" << rm27::name(ds[i].label) << "\",\"status\":\""
        << rm27::name(p.status) << "\",\"reference_only\":" << (reference?"true":"false")
        << ",\"orientation_ambiguous\":" << (p.orientation_ambiguous?"true":"false")
        << ",\"pitch_deg\":" << selected->bearing.pitch_deg
        << ",\"yaw_deg\":" << selected->bearing.yaw_deg;
    if (p.status==rm27::PoseStatus::Ok) {
        const auto& xyz=p.best->position_m;
        out << ",\"position_m\":[" << xyz[0] << ',' << xyz[1] << ',' << xyz[2]
            << "],\"distance_m\":" << p.best->range_m;
    } else {
        out << ",\"position_m\":null,\"distance_m\":null";
    }
    out << '}';
}
} // namespace pose_io
