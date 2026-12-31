#include <rm27/body.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rm27 {
namespace {
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr int PHASE=6, RATE=7, RADIUS=8;
constexpr double quarter=CV_PI/2;
double wrap(double a) { return std::remainder(a,2*CV_PI); }
double sq(double a) { return a*a; }

struct Observation {
    std::size_t index;
    cv::Vec3d pos;
    double heading, error;
    bool ambiguous;
};
struct Match {
    const Observation* obs=nullptr;
    int slot=0;
    double cost=inf;
    double angle_bias=0;
};
struct Matches {
    Match first, second;
    explicit operator bool() const { return first.obs; }
};

cv::Vec3d offset(double theta, double radius) {
    return {radius*std::sin(theta), 0, -radius*std::cos(theta)};
}
bool vehicle(Label l) {
    return l==Label::One || l==Label::Three || l==Label::Four || l==Label::Seven;
}

// Apply identical eligibility checks to the update and read-only association paths.
template<class Add>
void measurements(std::size_t i, const Detection& d, const PoseResult& pose, Add add) {
    if (!vehicle(d.label) || d.inferred || d.team==Team::Both ||
        pose.status!=PoseStatus::Ok || !pose.best) return;
    auto emit=[&](const PoseCandidate& a) {
        const auto& t=a.position_m;
        const double nx=a.R_camera_from_plate(0,2), nz=a.R_camera_from_plate(2,2);
        if (!(t[2]>.01) || !std::isfinite(cv::norm(t)) ||
            !(std::hypot(nx,nz)>.35) || !std::isfinite(nx+nz) ||
            !std::isfinite(a.rms_px) || a.rms_px<0) return;
        add(Observation{i,t,std::atan2(-nx,nz),a.rms_px,pose.orientation_ambiguous});
    };
    emit(*pose.best);
    if (pose.orientation_ambiguous && pose.alternate &&
        pose.alternate->rms_px<=std::max(1.5,pose.best->rms_px))
        emit(*pose.alternate);
}

// N=9 retains the original constant-velocity filter. N=10 adds an independent
// random walk for the radius of slots 1 and 3. Never swap radii in mid-track.
template<int N> struct Ring {
    using State=cv::Vec<double,N>;
    using Cov=cv::Matx<double,N,N>;
    static constexpr bool dual=N==10;
    static constexpr int radius_index(int j) { return RADIUS+(dual ? (j&1) : 0); }
    State x{};
    Cov p{};
    double evidence_cost=0;
    bool active=false;
    double radius(int j) const { return x[radius_index(j)]; }
    double mean_radius() const { return dual ? .5*(radius(0)+radius(1)) : radius(0); }
    cv::Vec3d position() const { return {x[0],x[1],x[2]}; }

    // Constant-velocity prior. Radius evolves much more slowly than the center.
    void propagate(double dt) {
        Cov f=Cov::eye();
        for (int i=0;i<3;++i) f(i,i+3)=dt;
        f(PHASE,RATE)=dt;
        x=f*x;
        x[PHASE]=wrap(x[PHASE]);
        p=f*p*f.t();
        auto accelerate=[&](int i, int j, double sigma) {
            const double a=.5*dt*dt*sigma, b=dt*sigma;
            p(i,i)+=a*a; p(j,j)+=b*b;
            p(i,j)+=a*b; p(j,i)+=a*b;
        };
        accelerate(0,3,1.0); accelerate(1,4,.6); accelerate(2,5,1.6);
        accelerate(PHASE,RATE,18.);
        for (int k=RADIUS;k<N;++k) p(k,k)+=sq(.001)*dt;
    }

    // Each measured ray defines two planes through the camera. These constraints
    // avoid treating noisy PnP depth as an equally precise lateral measurement.
    bool correct(const Match& match, const BodyConfig& cfg, double& innovation_cost) {
        const auto& o=*match.obs;
        const int ri=radius_index(match.slot);
        const double a=x[PHASE]+quarter*match.slot, r=x[ri];
        const double s=std::sin(a), c=std::cos(a);
        const auto pt=position()+offset(a,r);
        const double u=o.pos[0]/o.pos[2], v=o.pos[1]/o.pos[2];
        cv::Matx<double,4,N> h=cv::Matx<double,4,N>::zeros();
        h(0,0)=1; h(0,2)=-u; h(0,PHASE)=r*(c-u*s); h(0,ri)=s+u*c;
        h(1,1)=1; h(1,2)=-v; h(1,PHASE)=-v*r*s; h(1,ri)=v*c;
        h(2,2)=1; h(2,PHASE)=r*s; h(2,ri)=-c;
        h(3,PHASE)=1;
        const cv::Vec4d residual{u*pt[2]-pt[0],v*pt[2]-pt[1],o.pos[2]-pt[2],wrap(o.heading+match.angle_bias-a)};
        const double k=1+.5*o.error;
        const double lateral=(.006+.0015*o.pos[2])*k;
        // Near head-on, mirror IPPE roots can have nearly equal residuals.
        // Allow displacement of the plate center to inform phase in that case.
        const double incidence=std::abs(std::sin(o.heading+std::atan(u)));
        const double angular=o.ambiguous ? .13+.34*std::max(0.,1.-incidence/.55) : .14;
        const auto noise=cv::Matx44d::diag(cv::Vec4d{
            sq(lateral),sq(lateral*1.3),sq(.035*o.pos[2]*k),sq(angular*k)});
        const auto ph=p*h.t();
        bool success=false;
        const auto inv=(h*ph+noise).inv(cv::DECOMP_CHOLESKY,&success);
        if (!success) return false;
        if constexpr (dual) innovation_cost+=residual.dot(inv*residual);
        const auto gain=ph*inv;
        x+=gain*residual;
        x[PHASE]=wrap(x[PHASE]);
        for (int j=RADIUS;j<N;++j) {
            const double prior=j==RADIUS ? cfg.initial_radius_m : cfg.second_radius_m;
            x[j]=std::clamp(x[j],prior*.55,prior*1.50);
        }
        // Joseph form limits loss of covariance symmetry under repeated updates.
        const auto t=Cov::eye()-gain*h;
        p=t*p*t.t()+gain*noise*gain.t();
        p=(p+p.t())*.5;
        for (double v0:x.val) if (!std::isfinite(v0)) return false;
        return x[2]>std::max(radius(0),radius(1)) && std::abs(x[RATE])<50.;
    }

    // Simultaneous left/right measurements on adjacent faces resolve the
    // mirror ambiguity without assuming that the previous turn rate is correct.
    Matches pair(const std::vector<Observation>& obs, const Observation* seed, int origin=0) const {
        const double r=mean_radius();
        Matches m;
        double cost=inf;
        for (const auto& l:obs) {
            for (const auto& right:obs) {
                if (l.index==right.index || l.pos[0]/l.pos[2]>=right.pos[0]/right.pos[2])
                    continue;
                if (seed && l.index!=seed->index && right.index!=seed->index) continue;
                const double da=wrap(right.heading-l.heading-quarter);
                if (std::abs(da)>.55) continue;
                const double angle=l.heading+.5*da;
                const int j=seed ? origin :
                    (static_cast<int>(std::lround((angle-x[PHASE])/quarter))+8)%4;
                const auto cl=l.pos-offset(angle,radius(j));
                const auto cr=right.pos-offset(angle+quarter,radius(j+1));
                const auto shift=cr-cl;
                if (std::abs(shift[0])>.58*r || std::abs(shift[1])>.4*r ||
                    std::abs(shift[2])>1.8*r) continue;
                double e=sq(da)+sq(shift[0]/r)+sq(shift[1]/r)+sq(.3*shift[2]/r)
                    +.02*(l.error+right.error);
                if (!seed) {
                    const auto c=.5*(cl+cr);
                    const auto delta=c-position();
                    if (std::abs(delta[0])>1.5*r || std::abs(delta[1])>.5*r ||
                        std::abs(delta[2])>std::max(2*r,.14*c[2])) continue;
                    e+=sq(delta[0]/r)+sq(delta[1]/r)+sq(.4*delta[2]/r)
                       +sq(wrap(angle-x[PHASE]-quarter*j));
                }
                if (e<cost) {
                    cost=e;
                    m={{&l,j,0},{&right,(j+1)%4,0}};
                }
            }
        }
        return m;
    }

    Matches initialize(const BodyConfig& cfg, const std::vector<Observation>& obs,
                       const Observation* seed, int origin) {
        x[RADIUS]=cfg.initial_radius_m;
        if constexpr (dual) x[RADIUS+1]=cfg.second_radius_m;
        active=true;
        evidence_cost=0.;
        Matches m{{seed,origin,0},{}};
        if (auto adjacent=pair(obs,seed,origin)) m=adjacent;
        const auto& first=*m.first.obs;
        double a=first.heading;
        if (m.second.obs) a+=.5*wrap(m.second.obs->heading-quarter-a);
        else if (first.ambiguous) {
            const double front=-std::atan2(first.pos[0],first.pos[2]);
            if (std::abs(wrap(a-front))<.25) {
                m.first.angle_bias=wrap(front-a);
                a=front;
            }
        }
        auto center=first.pos-offset(a,radius(origin));
        if (m.second.obs)
            center=(center+m.second.obs->pos-offset(a+quarter,radius(origin+1)))*.5;
        x[0]=center[0]; x[1]=center[1]; x[2]=center[2];
        x[3]=x[4]=x[5]=x[RATE]=0.;
        x[PHASE]=origin ? wrap(a-origin*quarter) : a;
        p=Cov::zeros();
        const double variance[]={sq(.12),sq(.05),sq(.20),1.,sq(.3),1.,sq(.28),sq(6.)};
        for (int j=0;j<RADIUS;++j) p(j,j)=variance[j];
        for (int j=RADIUS;j<N;++j) p(j,j)=sq(.15*x[j]);
        return m;
    }

    // Only position and phase are needed for the innovation gate. Extrapolate
    // these four values without mutating the state, covariance or timestamps.
    double cost(const Observation& o, int j, double age, double dt=0) const {
        const double a=(dt>0 ? wrap(x[PHASE]+dt*x[RATE]) : x[PHASE])+j*quarter;
        const cv::Vec3d v{x[3],x[4],x[5]};
        const auto expected=position()+v*dt+offset(a,radius(j));
        if (std::cos(a+std::atan2(expected[0],expected[2])) < -.18)
            return inf;
        const double dx=o.pos[0]*expected[2]/o.pos[2]-expected[0];
        const double dy=o.pos[1]*expected[2]/o.pos[2]-expected[1];
        const double dz=o.pos[2]-expected[2], da=wrap(o.heading-a);
        const double err=sq(dx/(.045+age*.50))+sq(dy/(.035+age*.18))
            +sq(dz/(.065*expected[2]+age*.5))+sq(da/(.23+age*1.2))+.15*sq(o.error);
        return err<18. ? err : inf;
    }

    Matches associate(const std::vector<Observation>& obs, double age) const {
        if (auto adjacent=pair(obs,nullptr)) return adjacent;
        Matches m;
        for (int j=0;j<4;++j) {
            for (const auto& o:obs) {
                const double e=cost(o,j,age);
                if (e<m.first.cost) m.first={&o,j,e};
            }
        }
        // For a nearly face-on single panel both normals can be equally
        // plausible. Marginalize the mirror branch instead of hard-switching it.
        if (m.first.obs && m.first.obs->ambiguous) {
            const auto& best=*m.first.obs;
            const double phase=x[PHASE]+quarter*m.first.slot;
            for (const auto& other:obs) {
                if (&other==&best || other.index!=best.index) continue;
                const double gap=wrap(other.heading-best.heading);
                if (std::abs(gap)>.95) continue;
                const double delta=(sq(wrap(other.heading-phase))-sq(wrap(best.heading-phase)))/(.18*.18*2);
                m.first.angle_bias=gap/(1.+std::exp(delta));
            }
        }
        return m;
    }

    Matches run(const BodyConfig& cfg, const std::vector<Observation>& obs,
                const Observation* seed, int origin, double dt, double age) {
        Matches m;
        if (seed) m=initialize(cfg,obs,seed,origin);
        else if (active) {
            propagate(dt);
            m=associate(obs,age);
        }
        if (!m) return {};
        if (m.second.obs) {
            const double phase=m.first.obs->heading+
                .5*wrap(m.second.obs->heading-m.first.obs->heading-quarter);
            const double innovation=wrap(phase-x[PHASE]-quarter*m.first.slot);
            if (std::abs(innovation)>.30) {
                // A geometrically consistent pair can expose a motion reversal.
                // Increase phase uncertainty rather than translating the whole ring.
                p(PHASE,PHASE)+=sq(.22);
                p(RATE,RATE)+=sq(5.);
            }
        }
        double innovation_cost=0;
        if (!correct(m.first,cfg,innovation_cost) ||
            (m.second.obs && !correct(m.second,cfg,innovation_cost))) {
            active=false;
            return {};
        }
        if constexpr (dual) evidence_cost+=std::min(18.,innovation_cost/(m.second.obs ? 2. : 1.));
        return m;
    }
};
} // namespace

struct BodyTracker::Impl {
    BodyConfig cfg;
    BodyState state=BodyState::Lost;
    std::uint64_t id=0;
    int hits=0;
    double last=-1, seen=-1;
    Team team{};
    Label label{};
    Ring<9> single;
    std::array<Ring<10>,2> dual;
    bool pair_seen=false;
    std::vector<Observation> obs;

    const Observation* collect(const std::vector<Detection>& ds,
                               const std::vector<PoseResult>& poses) {
        obs.clear();
        std::size_t seed=ds.size();
        double quality=-1;
        for (std::size_t i=0;i<ds.size();++i) {
            const auto& d=ds[i];
            if (state!=BodyState::Lost && (d.team!=team || d.label!=label)) continue;
            measurements(i,d,poses[i],[&](const Observation& o) {
                obs.push_back(o);
                if (state!=BodyState::Lost) return;
                const auto& q=d.quad;
                const double score=std::abs((q[2]-q[0]).cross(q[3]-q[1]))*d.score;
                if (score>quality) { seed=i; quality=score; }
            });
        }
        if (seed==ds.size()) return nullptr;
        team=ds[seed].team; label=ds[seed].label;
        obs.erase(std::remove_if(obs.begin(),obs.end(),[&](const auto& o) {
            return ds[o.index].team!=team || ds[o.index].label!=label;
        }),obs.end());
        ++id; hits=0; pair_seen=false;
        return &*std::find_if(obs.begin(),obs.end(),[&](const auto& o){ return o.index==seed; });
    }

    double association_cost(std::size_t i, double time, const std::vector<Detection>& ds,
                            const std::vector<PoseResult>& poses) const {
        if (state==BodyState::Lost || i>=ds.size() || ds.size()!=poses.size() ||
            !std::isfinite(time) || time<=last || time-seen>cfg.max_gap_s ||
            ds[i].team!=team || ds[i].label!=label) return inf;
        double best=inf;
        measurements(i,ds[i],poses[i],[&](const Observation& o) {
            auto score=[&](const auto& f) {
                if (!f.active) return;
                for (int j=0;j<4;++j)
                    best=std::min(best,f.cost(o,j,time-seen,time-last));
            };
            if (!cfg.alternating) score(single);
            else for (const auto& ring:dual) score(ring);
        });
        return best;
    }

    template<int N>
    std::optional<BodyObservation> output(double time, const Ring<N>& f, Matches m,
                                          const Ring<N>* other=nullptr) {
        last=time;
        if (!m) {
            state=f.active ? BodyState::Coasting : BodyState::Lost;
            return std::nullopt;
        }
        auto x=f.x;
        if constexpr (N==10) {
            // For identical single-plate evidence before the first pair,
            // marginalize over slot parity. Phase is internal to each filter.
            if (other) {
                const double weight=1./(1.+std::exp(.5*(other->evidence_cost-f.evidence_cost)));
                for (int k=0;k<N;++k) if (k!=PHASE)
                    x[k]+=weight*(other->x[k]-x[k]);
            }
        }
        seen=time;
        if (hits<cfg.confirm_frames) ++hits;
        state=hits>=cfg.confirm_frames ? BodyState::Tracking : BodyState::Tentative;
        const cv::Vec3d c{x[0],x[1],x[2]};
        Angles angles{std::atan2(c[0],c[2])*180/CV_PI,
                      std::atan2(-c[1],std::hypot(c[0],c[2]))*180/CV_PI};
        BodyObservation result{id,team,label,state,c,{x[3],x[4],x[5]},angles,
                               cv::norm(c),x[RATE],x[RADIUS]};
        result.radii_m={x[RADIUS],x[f.radius_index(1)]};
        if constexpr (N==10) result.radius_m=.5*(result.radii_m[0]+result.radii_m[1]);
        result.indices[result.count++]=m.first.obs->index;
        if (m.second.obs) result.indices[result.count++]=m.second.obs->index;
        return result;
    }

    std::optional<BodyObservation> step(double time, const std::vector<Detection>& ds,
                                        const std::vector<PoseResult>& poses) {
        if (ds.size()!=poses.size()) throw std::invalid_argument("expected one pose per detection");
        if (!std::isfinite(time) || time<0 || time<=last)
            throw std::invalid_argument("expected increasing, nonnegative frame time in seconds");
        const double dt=time-last, age=time-seen;
        if (age>cfg.max_gap_s) state=BodyState::Lost;
        const auto* seed=collect(ds,poses);
        if (state==BodyState::Lost && !seed) {
            last=time;
            return std::nullopt;
        }
        if (!cfg.alternating) {
            const auto m=single.run(cfg,obs,seed,0,dt,age);
            return output(time,single,m);
        }
        // A single face cannot determine which opposite pair is visible.
        // Keep both initial assignments until relative motion or an adjacent
        // pair supplies enough evidence. Equal priors give equivalent starts.
        std::array<Matches,2> m{};
        m[0]=dual[0].run(cfg,obs,seed,0,dt,age);
        if (cfg.initial_radius_m!=cfg.second_radius_m)
            m[1]=dual[1].run(cfg,obs,seed,1,dt,age);
        if (dual[0].active && dual[1].active) {
            for (int j=0;j<2;++j) {
                if (!m[j] && m[1-j]) dual[j].evidence_cost+=18.;
                if (m[j] && !m[j].second.obs && m[1-j].second.obs)
                    dual[j].evidence_cost+=6.;
            }
            const double delta=dual[1].evidence_cost-dual[0].evidence_cost;
            if (std::abs(delta)>18.) dual[delta>0 ? 1 : 0].active=false;
        }
        if (!dual[0].active) return output(time,dual[1],m[1]);
        if (!dual[1].active) return output(time,dual[0],m[0]);
        if (m[0].second.obs || m[1].second.obs) pair_seen=true;
        const int j=bool(m[1])!=bool(m[0]) ? int(bool(m[1])) :
                    int(dual[1].evidence_cost<dual[0].evidence_cost);
        const bool combine=!pair_seen && m[0].first.obs==m[1].first.obs;
        return output(time,dual[j],m[j],combine ? &dual[1-j] : nullptr);
    }
};

const char* name(BodyState s) {
    switch (s) {
    case BodyState::Lost: return "lost";
    case BodyState::Tentative: return "tentative";
    case BodyState::Tracking: return "tracking";
    case BodyState::Coasting: return "coasting";
    }
    return "unknown";
}
BodyTracker::BodyTracker(BodyConfig cfg) : impl_(std::make_unique<Impl>()) {
    if (!(cfg.initial_radius_m>0 && cfg.initial_radius_m<2) ||
        (cfg.alternating && !(cfg.second_radius_m>0 && cfg.second_radius_m<2)) ||
        !(cfg.max_gap_s>0 && cfg.max_gap_s<=2) || cfg.confirm_frames<1)
        throw std::invalid_argument("invalid body model configuration");
    impl_->cfg=cfg;
}
BodyTracker::~BodyTracker()=default;
BodyTracker::BodyTracker(BodyTracker&&) noexcept=default;
BodyTracker& BodyTracker::operator=(BodyTracker&&) noexcept=default;
std::optional<BodyObservation> BodyTracker::update(double t, const std::vector<Detection>& ds,
                                                  const std::vector<PoseResult>& poses) {
    return impl_->step(t,ds,poses);
}
double BodyTracker::association_cost(std::size_t i, double t, const std::vector<Detection>& ds,
                                     const std::vector<PoseResult>& poses) const {
    return impl_->association_cost(i,t,ds,poses);
}
BodyState BodyTracker::state() const { return impl_->state; }
void BodyTracker::reset() {
    impl_->last=-1;
    impl_->seen=-1;
    impl_->state=BodyState::Lost;
}
} // namespace rm27
