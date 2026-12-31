#include <rm27/multi.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace rm27 {
namespace {
constexpr double missing=18.;
constexpr double impossible=1e6;
using Costs=std::vector<std::vector<double>>;

// Minimum-cost rectangular assignment. Give each row an unmatched option.
// Costs above the gate cannot consume a real column.
std::vector<int> assign(const Costs& costs) {
    const int n=static_cast<int>(costs.size());
    if (!n) return {};
    const int m=static_cast<int>(costs.front().size()), cols=m+n;
    std::vector<double> u(n+1), v(cols+1), best(cols+1);
    std::vector<int> owner(cols+1), via(cols+1), result(n,-1);
    std::vector<char> used(cols+1);
    for (int i=1;i<=n;++i) {
        std::fill(best.begin(),best.end(),impossible);
        std::fill(used.begin(),used.end(),false);
        owner[0]=i;
        int col=0;
        do {
            used[col]=true;
            const int row=owner[col];
            double step=impossible;
            int next=0;
            for (int j=1;j<=cols;++j) if (!used[j]) {
                const double value=j>m ? missing : costs[row-1][j-1];
                const double reduced=value-u[row]-v[j];
                if (reduced<best[j]) { best[j]=reduced; via[j]=col; }
                if (best[j]<step) { step=best[j]; next=j; }
            }
            for (int j=0;j<=cols;++j) {
                if (used[j]) { u[owner[j]]+=step; v[j]-=step; }
                else best[j]-=step;
            }
            col=next;
        } while (owner[col]);
        do {
            int previous=via[col];
            owner[col]=owner[previous];
            col=previous;
        } while (col);
    }
    for (int j=1;j<=m;++j)
        if (owner[j] && costs[owner[j]-1][j-1]<missing) result[owner[j]-1]=j-1;
    return result;
}

bool usable(const Detection& d, const PoseResult& p) {
    return !d.inferred && d.team!=Team::Both && d.label!=Label::Base && d.label!=Label::Outpost &&
           p.status==PoseStatus::Ok && p.best && p.best->position_m[2]>0 &&
           std::isfinite(cv::norm(p.best->position_m));
}

struct Track {
    std::uint64_t id;
    BodyTracker filter;
    BodyObservation last;
    double seen;
    bool pending=false;
};

// Avoid duplicate births from an extra panel on the same ring. This test
// runs only after assignment; it never merges two established tracks.
bool explained(const Detection& d, const PoseResult& p, const Track& t, double time) {
    const auto& b=t.last;
    if (d.team!=b.team || d.label!=b.label) return false;
    const auto c=b.center_m+(time-t.seen)*b.velocity_m_s;
    const auto z=p.best->position_m;
    const auto r=std::max(b.radii_m[0],b.radii_m[1]);
    return std::abs(z[1]-c[1]) < .5*r &&
           std::abs(z[0]-c[0]) < 1.35*r &&
           std::abs(z[2]-c[2]) < r+.065*z[2];
}
} // namespace

struct MultiBodyTracker::Impl {
    MultiConfig cfg;
    std::uint64_t next_id=1, preferred=0;
    double last_time=-1;
    std::vector<Track> active;
    std::vector<Detection> subset;
    std::vector<PoseResult> measurements;

    explicit Impl(MultiConfig config) : cfg(config) {
        if (!cfg.max_tracks) throw std::invalid_argument("max_tracks must be positive");
        if (!(cfg.min_birth_score>=0 && cfg.min_birth_score<=1))
            throw std::invalid_argument("invalid minimum birth score");
        BodyTracker validate(cfg.body);
    }

    std::optional<BodyObservation> apply(BodyTracker& filter, double time,
        const std::vector<Detection>& ds, const std::vector<PoseResult>& poses,
        const std::vector<std::size_t>& indices) {
        subset.clear();
        measurements.clear();
        for (auto i:indices) {
            subset.push_back(ds[i]);
            measurements.push_back(poses[i]);
        }
        auto b=filter.update(time,subset,measurements);
        if (b) for (std::size_t i=0;i<b->count;++i) b->indices[i]=indices.at(b->indices[i]);
        return b;
    }

    MultiObservation step(double time, const std::vector<Detection>& ds,
                          const std::vector<PoseResult>& poses) {
        if (ds.size()!=poses.size()) throw std::invalid_argument("expected one pose per detection");
        if (!std::isfinite(time) || time<0 || time<=last_time)
            throw std::invalid_argument("expected increasing, nonnegative frame time in seconds");
        last_time=time;
        active.erase(std::remove_if(active.begin(),active.end(),[&](const auto& t) {
            return time-t.seen>cfg.body.max_gap_s || t.filter.state()==BodyState::Lost;
        }),active.end());

        std::vector<std::size_t> valid;
        for (std::size_t i=0;i<ds.size();++i) if (usable(ds[i],poses[i])) valid.push_back(i);
        // Consistent column order even when the detector permutes its output.
        std::sort(valid.begin(),valid.end(),[&](auto i,auto j) {
            const auto& a=poses[i].best->position_m;
            const auto& b=poses[j].best->position_m;
            return std::tie(a[0],a[1],a[2])<std::tie(b[0],b[1],b[2]);
        });

        Costs costs(active.size(),std::vector<double>(valid.size(),impossible));
        for (std::size_t i=0;i<active.size();++i) {
            const auto& t=active[i];
            for (std::size_t j=0;j<valid.size();++j) {
                auto k=valid[j];
                if (ds[k].team!=t.last.team || ds[k].label!=t.last.label) continue;
                // A missing far vehicle must not take the nearer vehicle's
                // adjacent panel just because its phase gate has widened.
                const auto age=time-t.seen;
                const auto z=t.last.center_m[2]+age*t.last.velocity_m_s[2];
                const auto r=std::max(t.last.radii_m[0],t.last.radii_m[1]);
                if (std::abs(poses[k].best->position_m[2]-z)>r+.085*z+age) continue;
                double e=t.filter.association_cost(k,time,ds,poses);
                if (std::isfinite(e) && e<missing) costs[i][j]=e;
            }
        }

        // Reserve at least one panel for each match before considering a
        // second observation. Each original detection can appear at most once.
        const auto first=assign(costs);
        std::vector<int> owner(valid.size(),-1);
        for (std::size_t i=0;i<first.size();++i) if (first[i]>=0) owner[first[i]]=int(i);
        for (std::size_t j=0;j<valid.size();++j) if (owner[j]<0) {
            double best=missing;
            for (std::size_t i=0;i<active.size();++i) {
                if (first[i]>=0 && costs[i][j]<best) {
                    best=costs[i][j];
                    owner[j]=int(i);
                }
            }
        }

        // A newly revealed second face can disagree with a mirrored normal
        // from a single-face start. Let the joint geometry check resolve the
        // ambiguity when two observations are within one ring diagonal.
        for (std::size_t j=0;j<valid.size();++j) if (owner[j]<0) {
            const auto k=valid[j];
            const auto p=poses[k].best->position_m;
            double best=impossible;
            for (std::size_t i=0;i<active.size();++i) if (first[i]>=0) {
                const auto& b=active[i].last;
                if (ds[k].team!=b.team || ds[k].label!=b.label) continue;
                const auto a=poses[valid[first[i]]].best->position_m;
                const auto span=std::hypot(b.radii_m[0],b.radii_m[1]);
                const auto dx=std::abs(p[0]-a[0]),dy=std::abs(p[1]-a[1]),dz=std::abs(p[2]-a[2]);
                if (dx>1.4*span || dy>.32*span || dz>span+.05*a[2]) continue;
                const double cost=std::hypot(dx,dz)+dy;
                if (cost<best) {best=cost; owner[j]=int(i);}
            }
        }

        MultiObservation out;
        std::vector<char> consumed(ds.size());
        auto accept=[&](Track& t,BodyObservation b) {
            b.track_id=t.id;
            for (std::size_t i=0;i<b.count;++i) consumed[b.indices[i]]=true;
            const bool weak=b.count==1 && ds[b.indices[0]].score<cfg.min_birth_score;
            t.pending=b.count==1 && b.state==BodyState::Tentative && (t.pending || weak);
            t.seen=time;
            t.last=b;
            // Keep weak single-face starts internal until corroborated.
            if (t.pending) return;
            out.tracks.push_back(b);
        };
        std::vector<std::size_t> group;
        for (std::size_t i=0;i<active.size();++i) {
            group.clear();
            for (std::size_t j=0;j<valid.size();++j)
                if (owner[j]==int(i)) group.push_back(valid[j]);
            auto& t=active[i];
            auto b=apply(t.filter,time,ds,poses,group);
            if (b) accept(t,*b);
            else if (!t.pending && t.filter.state()==BodyState::Coasting) ++out.coasting;
        }

        // Seed each new ring from remaining observations. BodyTracker itself
        // tests the geometry of adjacent faces before accepting any pair.
        while (active.size()<cfg.max_tracks) {
            group.clear();
            for (auto j:valid) if (!consumed[j]) {
                if (std::none_of(active.begin(),active.end(),[&](const auto& t) {
                        return explained(ds[j],poses[j],t,time);
                    })) group.push_back(j);
            }
            if (group.empty()) break;
            BodyTracker tracker(cfg.body);
            auto b=apply(tracker,time,ds,poses,group);
            if (!b || !b->count) break;
            active.push_back(Track{next_id++,std::move(tracker),*b,time});
            accept(active.back(),*b);
        }

        // Keep one observed ID as the main reading. When it disappears a
        // different visible vehicle may take over, but no old reading is sent.
        if (!out.tracks.empty()) {
            auto rank=[&](const auto& b) {
                return std::make_tuple(b.track_id==preferred,b.state==BodyState::Tracking,
                    -std::hypot(b.bearing.pitch_deg,b.bearing.yaw_deg),-b.distance_m,-double(b.track_id));
            };
            out.primary=*std::max_element(out.tracks.begin(),out.tracks.end(),
                [&](const auto& a,const auto& b){return rank(a)<rank(b);});
            preferred=out.primary->track_id;
        }
        return out;
    }
};

MultiBodyTracker::MultiBodyTracker(MultiConfig cfg):impl_(std::make_unique<Impl>(cfg)) {}
MultiBodyTracker::~MultiBodyTracker()=default;
MultiBodyTracker::MultiBodyTracker(MultiBodyTracker&&) noexcept=default;
MultiBodyTracker& MultiBodyTracker::operator=(MultiBodyTracker&&) noexcept=default;
MultiObservation MultiBodyTracker::update(double time_s,const std::vector<Detection>& ds,
                                           const std::vector<PoseResult>& poses) {
    return impl_->step(time_s,ds,poses);
}
void MultiBodyTracker::reset() {
    impl_->active.clear();
    impl_->preferred=0;
    impl_->last_time=-1;
}
} // namespace rm27
