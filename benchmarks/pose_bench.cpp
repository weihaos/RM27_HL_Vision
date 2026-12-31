// Synthetic pose-only benchmark. No imagery, detection, tracking or camera I/O.
// Run rm27_pose_bench > pose_synthetic.json. All lengths are fixture values.
#include <rm27/pose.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
using Mat = cv::Matx33d;
using Vec = cv::Vec3d;
using Clock = std::chrono::steady_clock;
constexpr double rad = CV_PI / 180.0;
constexpr int seed = 270328, trials = 128, warmup = 300, calls = 10000, rounds = 3;
constexpr rm27::PlateSize plate{0.170, 0.150}; // arbitrary synthetic rectangle
constexpr double ranges[] = {2, 3, 5};
constexpr double tilts[] = {0, 35, 65};
constexpr double sigmas[] = {0, .25, .5, 1};

rm27::PoseConfig fixture() {
    rm27::PoseConfig cfg;
    cfg.camera.image_size = {1280, 720};
    cfg.camera.K = {880, 0, 639.5, 0, 865, 359.5, 0, 0, 1};
    cfg.camera.distortion = {-.12, .025, .0008, -.0005, .001};
    cfg.plates.fill(plate);
    return cfg;
}

Mat rx(double a) {
    double c = std::cos(a), s = std::sin(a);
    return {1,0,0, 0,c,-s, 0,s,c};
}
Mat ry(double a) {
    double c = std::cos(a), s = std::sin(a);
    return {c,0,s, 0,1,0, -s,0,c};
}
Mat rz(double a) {
    double c = std::cos(a), s = std::sin(a);
    return {c,-s,0, s,c,0, 0,0,1};
}
Vec direction(rm27::Angles a) {
    return ry(a.yaw_deg*rad) * rx(a.pitch_deg*rad) * Vec(0,0,1);
}
double degreesBetween(const Vec& a, const Vec& b) {
    return std::atan2(cv::norm(a.cross(b)), a.dot(b)) / rad;
}

// Direct Brown-Conrady projection independent of the inverse solver.
cv::Point2f project(const Vec& p, const rm27::CameraModel& camera) {
    const auto& d = camera.distortion;
    const auto& k = camera.K;
    double x=p[0]/p[2], y=p[1]/p[2], r2=x*x+y*y;
    double radial=1+r2*(d[0]+r2*(d[1]+r2*d[4]));
    double u=x*radial + 2*d[2]*x*y + d[3]*(r2+2*x*x);
    double v=y*radial + 2*d[3]*x*y + d[2]*(r2+2*y*y);
    return {float(k(0,0)*u+k(0,2)), float(k(1,1)*v+k(1,2))};
}

struct Samples {
    std::vector<double> data;
    void add(double x) {
        if(!std::isfinite(x)) throw std::runtime_error("Nonfinite metric");
        data.push_back(x);
    }
    void write() const {
        if(data.empty()) {std::cout << "null";return;}
        auto v=data;
        std::sort(v.begin(),v.end());
        double sum=0;
        for(double x:v) sum+=x;
        auto quantile=[&](double f){
            double i=(v.size()-1)*f;
            auto j=static_cast<std::size_t>(i);
            return v[j]+(i-j)*(v[std::size_t(std::ceil(i))]-v[j]);
        };
        std::cout << "{\"n\":" << v.size() << ",\"mean\":" << sum/v.size()
                  << ",\"p50\":" << quantile(.50) << ",\"p95\":" << quantile(.95)
                  << ",\"p99\":" << quantile(.99) << ",\"max\":" << v.back() << '}';
    }
};

struct Metrics {
    int total=0, valid=0, ambiguous=0;
    std::map<std::string,Samples> errors;
    void add(const rm27::PoseResult& result, rm27::Angles bearing,
             const Vec& position, const Mat& rotation) {
        ++total;
        if(result.ray)
            errors["diagonal_ray_deg"].add(degreesBetween(direction(*result.ray),position));
        if(result.status!=rm27::PoseStatus::Ok || !result.best) return;
        ++valid;
        ambiguous+=result.orientation_ambiguous;
        const auto& p=*result.best;
        errors["abs_range_mm"].add(1000*std::abs(p.range_m-cv::norm(position)));
        errors["position_mm"].add(1000*cv::norm(p.position_m-position));
        errors["abs_yaw_deg"].add(std::abs(std::remainder(p.bearing.yaw_deg-bearing.yaw_deg,360.0)));
        errors["abs_pitch_deg"].add(std::abs(p.bearing.pitch_deg-bearing.pitch_deg));
        errors["bearing_deg"].add(degreesBetween(direction(p.bearing),position));
        errors["normal_deg"].add(degreesBetween(direction(p.normal),rotation*Vec(0,0,1)));
        const Mat delta=p.R_camera_from_plate*rotation.t();
        double angle=std::acos(std::clamp((delta(0,0)+delta(1,1)+delta(2,2)-1)*.5,-1.,1.))/rad;
        errors["rotation_deg"].add(angle);
        if(!result.orientation_ambiguous) errors["unflagged_rotation_deg"].add(angle);
    }
    void write() const {
        std::cout << "\"total\":" << total << ",\"valid\":" << valid
                  << ",\"valid_rate\":" << double(valid)/total
                  << ",\"ambiguous\":" << ambiguous << ",\"ambiguous_per_valid\":";
        if(valid) std::cout << double(ambiguous)/valid;
        else std::cout << "null";
        for(const auto& e:errors) {
            std::cout << ",\n      \"" << e.first << "\":";
            e.second.write();
        }
    }
};

// All corner sets are made before this stage. Time each solve independently.
void runTiming(const rm27::PoseSolver& solver, const cv::Size size,
               const std::vector<rm27::Detection>& pool) {
    Samples all;
    int accepted=0;
    double seconds=0;
    std::cout << "\"timing\":{\"unit\":\"ms_per_solve\",\"warmup_per_round\":" << warmup
              << ",\"calls_per_round\":" << calls << ",\"rounds\":[";
    for(int r=0;r<rounds;++r) {
        for(int i=0;i<warmup;++i) solver.solve(pool[i%pool.size()],size);
        Samples round;
        round.data.reserve(calls);
        int valid=0;
        const auto start=Clock::now();
        for(int i=0;i<calls;++i) {
            const auto& detection=pool[i%pool.size()];
            const auto begin=Clock::now();
            auto result=solver.solve(detection,size);
            const auto end=Clock::now();
            round.add(std::chrono::duration<double,std::milli>(end-begin).count());
            valid+=result.status==rm27::PoseStatus::Ok && result.best.has_value();
        }
        double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        seconds+=elapsed;
        accepted+=valid;
        all.data.insert(all.data.end(),round.data.begin(),round.data.end());
        std::cout << (r?",\n    ":"\n    ") << "{\"round\":" << r+1
                  << ",\"valid\":" << valid << ",\"calls_per_second\":" << calls/elapsed
                  << ",\"solve_ms\":";
        round.write();
        std::cout << '}';
    }
    std::cout << "],\"valid\":" << accepted << ",\"calls_per_second\":" << rounds*calls/seconds
              << ",\"solve_ms\":";
    all.write();
    std::cout << '}';
}
} // namespace

int main() try {
    cv::setNumThreads(1);
    const auto cfg=fixture();
    const rm27::PoseSolver solver(cfg);
    const double w=plate.width_m/2, h=plate.height_m/2;
    const Vec corners[]={{-w,-h,0},{w,-h,0},{w,h,0},{-w,h,0}};
    const auto size=cfg.camera.image_size;
    std::vector<rm27::Detection> pool;
    Metrics all;
    std::cout << std::setprecision(10)
              << "{\n  \"domain\":\"synthetic_corners_only\",\"seed\":" << seed
              << ",\"size_px\":[" << size.width << ',' << size.height << ']'
              << ",\"plate_m\":[" << plate.width_m << ',' << plate.height_m << ']'
              << ",\"fx_fy_cx_cy\":[" << cfg.camera.K(0,0) << ',' << cfg.camera.K(1,1)
              << ',' << cfg.camera.K(0,2) << ',' << cfg.camera.K(1,2) << "],\"distortion\":[";
    for(std::size_t j=0;j<cfg.camera.distortion.size();++j)
        std::cout << (j?",":"") << cfg.camera.distortion[j];
    std::cout << "],\"min_edge_px\":" << cfg.min_edge_px << ",\"max_rms_px\":" << cfg.max_rms_px
              << ",\"ambiguity_gap_px\":" << cfg.ambiguity_gap_px << ",\n  \"groups\":[";
    for(double range:ranges) for(double tilt:tilts) for(double sigma:sigmas) {
        Metrics group;
        cv::RNG rng(seed); // matched viewpoints and unit noise across all cells
        for(int i=0;i<trials;++i) {
            const rm27::Angles bearing{rng.uniform(-18.,18.),rng.uniform(-10.,10.)};
            const Mat view=ry(bearing.yaw_deg*rad)*rx(bearing.pitch_deg*rad);
            const Vec position=view*Vec(0,0,range);
            // Incidence angle is measured against the ray to the plate center.
            const Mat rotation=view*rz(rng.uniform(-10.,10.)*rad)*ry((i%2 ? tilt:-tilt)*rad);
            rm27::Detection d{};
            d.team=rm27::Team::Red;
            d.label=rm27::Label::One;
            d.score=d.margin=d.rail=1;
            for(int j=0;j<4;++j) {
                auto p=project(rotation*corners[j]+position,cfg.camera);
                p.x+=float(sigma*rng.gaussian(1));
                p.y+=float(sigma*rng.gaussian(1));
                d.quad[j]=p;
            }
            const auto result=solver.solve(d,size);
            group.add(result,bearing,position,rotation);
            all.add(result,bearing,position,rotation);
            pool.push_back(d);
        }
        std::cout << (all.total>trials?",":"") << "\n    {\"range_m\":" << range
                  << ",\"incidence_deg\":" << tilt << ",\"sigma_per_axis_px\":" << sigma << ',';
        group.write();
        std::cout << '}';
    }
    std::cout << "],\n  \"overall\":{";
    all.write();
    std::cout << "},\n  ";
    // Deterministically mix distances and inclinations for the timing rounds.
    cv::RNG shuffle(seed+1);
    for(int i=int(pool.size())-1;i>0;--i)
        std::swap(pool[i],pool[shuffle.uniform(0,i+1)]);
    runTiming(solver,size,pool);
    std::cout << "\n}\n";
    return all.valid ? 0 : 1;
} catch(const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
}
