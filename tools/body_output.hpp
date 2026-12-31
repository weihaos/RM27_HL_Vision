#pragma once
#include <rm27/multi.hpp>
#include <opencv2/calib3d.hpp>
#include <ostream>

namespace body_io {
inline void observation(std::ostream& out, const rm27::BodyObservation& b,
                        const rm27::CameraModel& camera, bool reference) {
    const auto& t=b.center_m;
    const auto& v=b.velocity_m_s;
    cv::Point3d center(t[0],t[1],t[2]);
    cv::Point2d pixel;
    cv::Mat point(1,1,CV_64FC2,&pixel);
    cv::projectPoints(cv::Mat(1,1,CV_64FC3,&center), cv::Vec3d{}, cv::Vec3d{},
                      camera.K, camera.distortion, point);
    out<<"{\"track_id\":"<<b.track_id<<",\"team\":\""<<rm27::name(b.team)
       <<"\",\"label\":\""<<rm27::name(b.label)<<"\",\"state\":\""<<rm27::name(b.state)
       <<"\",\"reference_only\":"<<(reference?"true":"false")
       <<",\"center_m\":["<<t[0]<<','<<t[1]<<','<<t[2]<<']'
       <<",\"center_px\":["<<pixel.x<<','<<pixel.y<<']'
       <<",\"velocity_m_s\":["<<v[0]<<','<<v[1]<<','<<v[2]<<']'
       <<",\"pitch_deg\":"<<b.bearing.pitch_deg<<",\"yaw_deg\":"<<b.bearing.yaw_deg
       <<",\"distance_m\":"<<b.distance_m<<",\"omega_rad_s\":"<<b.omega_rad_s
       <<",\"radius_m\":"<<b.radius_m
       <<",\"radii_m\":["<<b.radii_m[0]<<','<<b.radii_m[1]<<"],\"indices\":[";
    for (std::size_t j=0;j<b.count;++j) {
        if (j) out<<',';
        out<<b.indices[j];
    }
    out<<"]}";
}

inline void write(std::ostream& out, const std::optional<rm27::BodyObservation>& value,
                  rm27::BodyState state, const rm27::CameraModel& camera, bool reference,
                  const rm27::MultiObservation* multi=nullptr) {
    out<<",\"body_state\":\""<<rm27::name(state)<<"\",\"body\":";
    if (value) observation(out,*value,camera,reference);
    else out<<"null";
    if (multi) {
        out<<",\"coasting_count\":"<<multi->coasting<<",\"tracks\":[";
        bool first=true;
        for (const auto& b:multi->tracks) {
            if (!first) out<<',';
            observation(out,b,camera,reference);
            first=false;
        }
        out<<']';
    }
}
} // namespace body_io
