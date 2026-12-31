#include <rm27/body.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rm27 {
namespace {
using State = cv::Vec<double,9>;
using Cov = cv::Matx<double,9,9>;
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
    double cost=std::numeric_limits<double>::infinity();
    double angle_bias=0;
};
struct Matches {
    Match first, second;
    explicit operator bool() const { return first.obs; }
};

cv::Vec3d offset(double theta, double radius) {
    return {radius*std::sin(theta), 0, -radius*std::cos(theta)};
}
cv::Vec3d position(const State& x) { return {x[0],x[1],x[2]}; }

// Constant-velocity prior. Radius evolves much more slowly than the center.
void propagate(State& x, Cov& p, double dt) {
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
    p(RADIUS,RADIUS)+=sq(.001)*dt;
}

// Each measured ray defines two planes through the camera. These constraints
// avoid treating noisy PnP depth as an equally precise lateral measurement.
bool correct(State& x, Cov& p, const Match& match, double prior) {
    const auto& o=*match.obs;
    const double a=x[PHASE]+quarter*match.slot, r=x[RADIUS];
    const double s=std::sin(a), c=std::cos(a);
    const auto pt=position(x)+offset(a,r);
    const double u=o.pos[0]/o.pos[2], v=o.pos[1]/o.pos[2];
    cv::Matx<double,4,9> h=cv::Matx<double,4,9>::zeros();
    h(0,0)=1; h(0,2)=-u; h(0,PHASE)=r*(c-u*s); h(0,RADIUS)=s+u*c;
    h(1,1)=1; h(1,2)=-v; h(1,PHASE)=-v*r*s; h(1,RADIUS)=v*c;
    h(2,2)=1; h(2,PHASE)=r*s; h(2,RADIUS)=-c;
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
    const auto gain=ph*inv;
    x+=gain*residual;
    x[PHASE]=wrap(x[PHASE]);
    x[RADIUS]=std::clamp(x[RADIUS],prior*.55,prior*1.50);
    // Joseph form limits loss of covariance symmetry under repeated updates.
    const auto t=Cov::eye()-gain*h;
    p=t*p*t.t()+gain*noise*gain.t();
    p=(p+p.t())*.5;
    for (double v0:x.val) if (!std::isfinite(v0)) return false;
    return x[2]>x[RADIUS] && std::abs(x[RATE])<50.;
}

bool vehicle(Label l) {
    return l==Label::One || l==Label::Three || l==Label::Four || l==Label::Seven;
}
} // namespace

struct BodyTracker::Impl {
    BodyConfig cfg;
    BodyState state=BodyState::Lost;
    std::uint64_t id=0;
    int hits=0;
    double last=-1, seen=-1;
    Team team{};
    Label label{};
    State x{};
    Cov p{};
    std::vector<Observation> obs;

    void collect(const std::vector<Detection>& ds, const std::vector<PoseResult>& poses) {
        obs.clear();
        for (std::size_t i=0;i<ds.size();++i) {
            const auto& d=ds[i];
            const auto& pose=poses[i];
            if (!vehicle(d.label) || d.inferred || d.team==Team::Both ||
                pose.status!=PoseStatus::Ok || !pose.best) continue;
            auto add=[&](const PoseCandidate& a) {
                const auto& t=a.position_m;
                const double nx=a.R_camera_from_plate(0,2), nz=a.R_camera_from_plate(2,2);
                if (!(t[2]>.01) || !std::isfinite(cv::norm(t)) ||
                    !(std::hypot(nx,nz)>.35) || !std::isfinite(nx+nz) ||
                    !std::isfinite(a.rms_px) || a.rms_px<0) return;
                obs.push_back({i,t,std::atan2(-nx,nz),a.rms_px,pose.orientation_ambiguous});
            };
            add(*pose.best);
            if (pose.orientation_ambiguous && pose.alternate &&
                pose.alternate->rms_px<=std::max(1.5,pose.best->rms_px))
                add(*pose.alternate);
        }
    }

    // Simultaneous left/right measurements on adjacent faces resolve the
    // mirror ambiguity without assuming that the previous turn rate is correct.
    Matches pair(const std::vector<Detection>& ds, const Observation* seed) const {
        const double r=seed ? cfg.initial_radius_m : x[RADIUS];
        Matches m;
        double cost=std::numeric_limits<double>::infinity();
        for (const auto& l:obs) {
            if (ds[l.index].team!=team || ds[l.index].label!=label) continue;
            for (const auto& right:obs) {
                if (l.index==right.index || ds[right.index].team!=team ||
                    ds[right.index].label!=label || l.pos[0]/l.pos[2]>=right.pos[0]/right.pos[2])
                    continue;
                if (seed && l.index!=seed->index && right.index!=seed->index) continue;
                const double da=wrap(right.heading-l.heading-quarter);
                if (std::abs(da)>.55) continue;
                const double angle=l.heading+.5*da;
                const auto cl=l.pos-offset(angle,r), cr=right.pos-offset(angle+quarter,r);
                const auto shift=cr-cl;
                if (std::abs(shift[0])>.58*r || std::abs(shift[1])>.4*r ||
                    std::abs(shift[2])>1.8*r) continue;
                double e=sq(da)+sq(shift[0]/r)+sq(shift[1]/r)+sq(.3*shift[2]/r)
                    +.02*(l.error+right.error);
                int j=0;
                if (!seed) {
                    const auto c=.5*(cl+cr);
                    const auto delta=c-position(x);
                    if (std::abs(delta[0])>1.5*r || std::abs(delta[1])>.5*r ||
                        std::abs(delta[2])>std::max(2*r,.14*c[2])) continue;
                    j=(static_cast<int>(std::lround((angle-x[PHASE])/quarter))+8)%4;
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

    Matches initialize(const std::vector<Detection>& ds) {
        if (obs.empty()) return {};
        const Observation* seed=nullptr;
        double quality=-1;
        for (const auto& o:obs) {
            const auto& d=ds[o.index];
            const auto& q=d.quad;
            const double score=std::abs((q[2]-q[0]).cross(q[3]-q[1]))*d.score;
            if (score>quality) { seed=&o; quality=score; }
        }
        if (!seed) return {};
        team=ds[seed->index].team; label=ds[seed->index].label;
        const double r=cfg.initial_radius_m;
        Matches m{{seed,0,0},{}};
        if (auto adjacent=pair(ds,seed)) m=adjacent;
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
        auto center=first.pos-offset(a,r);
        if (m.second.obs) center=(center+m.second.obs->pos-offset(a+quarter,r))*.5;
        x=State{center[0],center[1],center[2],0,0,0,a,0,r};
        p=Cov::diag(State{sq(.12),sq(.05),sq(.20),1.,sq(.3),1.,sq(.28),sq(6.),sq(.15*r)});
        ++id; hits=0;
        return m;
    }

    Matches associate(const std::vector<Detection>& ds, double age) const {
        if (auto adjacent=pair(ds,nullptr)) return adjacent;
        std::array<Match,4> slots{};
        const auto center=position(x);
        const double r=x[RADIUS];
        // Predict each face separately. Match by position and normal jointly.
        for (int j=0;j<4;++j) {
            const double a=x[PHASE]+j*quarter;
            const auto expected=center+offset(a,r);
            if (std::cos(a+std::atan2(expected[0],expected[2])) < -.18) continue;
            for (const auto& o:obs) {
                if (ds[o.index].team!=team || ds[o.index].label!=label) continue;
                const double dx=o.pos[0]*expected[2]/o.pos[2]-expected[0];
                const double dy=o.pos[1]*expected[2]/o.pos[2]-expected[1];
                const double dz=o.pos[2]-expected[2], da=wrap(o.heading-a);
                const double err=sq(dx/(.045+age*.50))+sq(dy/(.035+age*.18))
                    +sq(dz/(.065*expected[2]+age*.5))+sq(da/(.23+age*1.2))+.15*sq(o.error);
                if (err<18. && err<slots[j].cost) slots[j]={&o,j,err};
            }
        }
        Matches m;
        for (const auto& s:slots) if (s.cost<m.first.cost) m.first=s;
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

    std::optional<BodyObservation> step(double time, const std::vector<Detection>& ds,
                                         const std::vector<PoseResult>& poses) {
        if (ds.size()!=poses.size()) throw std::invalid_argument("expected one pose per detection");
        if (!std::isfinite(time) || time<0 || time<=last)
            throw std::invalid_argument("expected increasing, nonnegative frame time in seconds");
        collect(ds,poses);
        if (time-seen>cfg.max_gap_s) state=BodyState::Lost;
        Matches m;
        if (state!=BodyState::Lost) {
            propagate(x,p,time-last);
            m=associate(ds,time-seen);
        } else {
            m=initialize(ds);
        }
        last=time;
        if (!m) {
            if (state!=BodyState::Lost) state=BodyState::Coasting;
            return std::nullopt;
        }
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
        if (!correct(x,p,m.first,cfg.initial_radius_m) ||
            (m.second.obs && !correct(x,p,m.second,cfg.initial_radius_m))) {
            state=BodyState::Lost;
            return std::nullopt;
        }
        seen=time;
        if (hits<cfg.confirm_frames) ++hits;
        state=hits>=cfg.confirm_frames ? BodyState::Tracking : BodyState::Tentative;
        const auto c=position(x);
        Angles angles{std::atan2(c[0],c[2])*180/CV_PI,
                      std::atan2(-c[1],std::hypot(c[0],c[2]))*180/CV_PI};
        BodyObservation result{id,team,label,state,c,{x[3],x[4],x[5]},angles,
                               cv::norm(c),x[RATE],x[RADIUS]};
        result.indices[result.count++]=m.first.obs->index;
        if (m.second.obs) result.indices[result.count++]=m.second.obs->index;
        return result;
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
BodyState BodyTracker::state() const { return impl_->state; }
void BodyTracker::reset() {
    impl_->last=-1;
    impl_->seen=-1;
    impl_->state=BodyState::Lost;
}
} // namespace rm27
