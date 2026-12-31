#include <rm27/detector.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using std::string;
using std::vector;
namespace fs = std::filesystem;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr auto usage = R"(rm27_bench VIDEO [--csv PATH] [--raw PATH] [--tag ID]
    [--mode detect|offline|all] [--all] [--format bgr|bayer|all]
    [--area full|roi|all] [--team both|red|blue|all] [--threads 1|2|all]
    [--warmup 300] [--calls 10000] [--rounds 3] [--pool 96]
Defaults: detect bgr full both 1, CSV on stdout. --all selects 16 combinations
(two formats x two areas x both/red x 1/2 threads), not the offline mode.
Offline uses sequential VideoCapture, includes reopening on EOF, no camera.
BayerRG8 here always means a simulated RGGB mosaic made from decoded BGR.
)";

struct Options {
    string video, csv, raw, tag = "local";
    string mode = "detect", format = "bgr", area = "full", team = "both", threads = "1";
    int warmup = 300, calls = 10000, rounds = 3, pool = 96;
};

int positive(const string& v) {
    int n = 0;
    auto end = v.data() + v.size();
    auto res = std::from_chars(v.data(), end, n);
    if (res.ec != std::errc{} || res.ptr != end || n <= 0)
        throw std::invalid_argument("expected a positive integer: " + v);
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    o.video = argv[1];
    for (int i = 2; i < argc; ++i) {
        string k = argv[i];
        if (k == "--all") {
            o.format = o.area = o.team = o.threads = "all";
            continue;
        }
        if (++i >= argc) throw std::invalid_argument("missing value for " + k);
        string v = argv[i];
        if (k == "--csv") o.csv = v;
        else if (k == "--raw") o.raw = v;
        else if (k == "--tag") o.tag = v;
        else if (k == "--mode") o.mode = v;
        else if (k == "--format") o.format = v;
        else if (k == "--area") o.area = v;
        else if (k == "--team") o.team = v;
        else if (k == "--threads") o.threads = v;
        else if (k == "--warmup") o.warmup = positive(v);
        else if (k == "--calls") o.calls = positive(v);
        else if (k == "--rounds") o.rounds = positive(v);
        else if (k == "--pool") o.pool = positive(v);
        else throw std::invalid_argument("unknown option " + k);
    }
    if (!fs::is_regular_file(o.video)) throw std::runtime_error("missing local video");
    if (o.warmup < 300 || o.calls < 10000 || o.rounds < 3)
        std::cerr << "Diagnostic run only, below acceptance sample size.\n";
    return o;
}

vector<string> expand(const string& value, const string& a, const string& b) {
    if (value == "all") return {a, b};
    if (value == a || value == b) return {value};
    throw std::invalid_argument("expected " + a + ", " + b + " or all, got " + value);
}

void simulateBayer(const cv::Mat& bgr, cv::Mat& dst) {
    dst.create(bgr.size(), CV_8UC1);
    for (int y = 0; y < bgr.rows; ++y) {
        auto src = bgr.ptr<cv::Vec3b>(y);
        auto row = dst.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; ++x)
            row[x] = src[x][2 - (x & 1) - (y & 1)];  // R G / G B
    }
}

struct Clip {
    string path;
    cv::VideoCapture video;
    cv::Size size;
    int index = 0;
    cv::Mat bgr, mosaic;

    explicit Clip(const string& path) : path(path) { open(); }

    void open() {
        video.release();
        if (!video.open(path)) throw std::runtime_error("cannot open " + path);
        index = 0;
    }

    bool read() {
        if (!video.read(bgr)) {
            if (!index || video.get(cv::CAP_PROP_FRAME_COUNT) > index + 0.5)
                throw std::runtime_error("empty or incomplete video at frame " + std::to_string(index));
            return false;
        }
        if (size.empty()) size = bgr.size();
        if (bgr.type() != CV_8UC3 || bgr.size() != size)
            throw std::runtime_error("need constant dimensions and BGR8 video decoding");
        ++index;
        return true;
    }
};

// Load a contiguous prefix exactly once. Keep decoding and simulation out of
// the detector-only timer. A separate decoder is used for sequential replay.
vector<cv::Mat> preload(Clip& clip, int limit, bool bayer) {
    vector<cv::Mat> frames;
    while (int(frames.size()) < limit && clip.read()) {
        if (bayer) {
            frames.emplace_back();
            simulateBayer(clip.bgr, frames.back());
        } else {
            frames.push_back(clip.bgr.clone());
        }
    }
    clip.video.release();
    return frames;
}

struct Stats {
    double mean, p50, p95, p99, maximum;
};

Stats summarize(vector<double>& x) {
    std::sort(x.begin(), x.end());
    auto pct = [&](double p) {
        double u = p * (x.size() - 1);
        auto a = size_t(u);
        return x[a] + (u - a) * (x[size_t(std::ceil(u))] - x[a]);
    };
    return {std::accumulate(x.begin(), x.end(), 0.0) / x.size(),
            pct(0.50), pct(0.95), pct(0.99), x.back()};
}

string quote(const string& s) {
    string q = "\"";
    for (char c : s) {
        if (c == '"') q += '"';
        q += c;
    }
    return q + '"';
}

void output(std::ofstream& file, const string& path, const string& video) {
    if (path.empty()) return;
    if (fs::exists(path) && fs::equivalent(path, video))
        throw std::invalid_argument("output would replace input video");
    auto dir = fs::path(path).parent_path();
    if (!dir.empty()) fs::create_directories(dir);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path);
    file << std::fixed << std::setprecision(9);
}

constexpr std::array stages = {"preprocess", "candidates", "geometry", "refine", "classify",
                               "postprocess", "total", "read", "convert", "offline_total"};

struct Sample {
    int frame;
    size_t boards;
    std::array<double, stages.size()> times;
};

struct Mode {
    string mode, format, area, team;
    int threads;
};

void run(const Options& o, const Mode& m, Clip& clip, const vector<cv::Mat>& pool,
         std::ostream& csv, std::ofstream& raw) {
    cv::setNumThreads(m.threads);
    rm27::Config cfg;
    cfg.parallel = m.threads > 1;
    rm27::Detector detector(cfg);
    const bool offline = m.mode == "offline", bayer = m.format == "bayer";
    const auto format = bayer ? rm27::Format::BayerRG8 : rm27::Format::BGR8;
    const auto team = m.team == "both" ? rm27::Team::Both :
                      m.team == "red" ? rm27::Team::Red : rm27::Team::Blue;
    int w = clip.size.width, h = clip.size.height;
    const cv::Rect roi = m.area == "full" ? cv::Rect{} : cv::Rect(w/4, h/4, w/2, h/2);
    if (roi.empty() && m.area == "roi") throw std::runtime_error("image too small for ROI");
    const size_t nstages = offline ? stages.size() : 7;
    auto prefix = [&](std::ostream& s) -> std::ostream& {
        return s << quote(o.tag) << ',' << quote(o.video) << ',' << m.mode << ',' << m.format
                 << ',' << m.area << ',' << m.team << ',' << m.threads << ',' << w << ',' << h
                 << ',' << roi.x << ',' << roi.y << ',' << (roi.empty() ? w : roi.width)
                 << ',' << (roi.empty() ? h : roi.height) << ',' << pool.size() << ',';
    };

    auto once = [&](int i) -> Sample {
        auto start = Clock::now(), read = start, begin = start;
        const cv::Mat* frame;
        int index;
        if (offline) {
            if (!clip.read()) {
                clip.open();
                clip.read();
            }
            read = Clock::now();
            if (bayer) simulateBayer(clip.bgr, clip.mosaic);
            frame = bayer ? &clip.mosaic : &clip.bgr;
            index = clip.index - 1;
            begin = Clock::now();
        } else {
            index = i % pool.size();
            frame = &pool[index];
            begin = Clock::now();
        }
        rm27::Timing t{};
        const auto found = detector.detect(*frame, format, team, roi, &t);
        auto end = Clock::now();
        return {index, found.size(), {t.preprocess, t.candidates, t.geometry, t.refine,
                t.classify, t.postprocess, ms(begin, end), ms(start, read),
                ms(read, begin), ms(start, end)}};
    };

    vector<Sample> samples(size_t(o.calls) * o.rounds);
    vector<double> x;
    x.reserve(samples.size());
    auto report = [&](const string& round, size_t first, size_t past, double seconds, size_t warmup) {
        const auto count = past - first;
        size_t boards = 0;
        for (size_t i = first; i < past; ++i) boards += samples[i].boards;
        for (size_t k = 0; k < nstages; ++k) {
            x.clear();
            for (size_t i = first; i < past; ++i) x.push_back(samples[i].times[k]);
            auto s = summarize(x);
            prefix(csv) << round << ',' << warmup << ',' << count << ',' << boards
                        << ',' << stages[k] << ',' << s.mean << ',' << s.p50 << ',' << s.p95
                        << ',' << s.p99 << ',' << s.maximum << ',' << seconds << ','
                        << count / seconds << '\n';
            if (k == nstages - 1)
                std::cerr << m.mode << ' ' << m.format << ' ' << m.area << ' ' << m.team
                          << " t=" << m.threads << " round=" << round << " n=" << count
                          << " boards=" << boards << " p50/p95/p99(ms)=" << s.p50 << '/'
                          << s.p95 << '/' << s.p99 << " fps=" << count / seconds << '\n';
        }
        csv.flush();
    };

    double seconds = 0;
    for (int r = 0; r < o.rounds; ++r) {
        if (offline) clip.open();
        for (int i = 0; i < o.warmup; ++i) once(i);
        if (offline) clip.open();  // measured sequence starts at frame 0
        size_t first = size_t(r) * o.calls;
        auto start = Clock::now();
        for (int i = 0; i < o.calls; ++i) samples[first + i] = once(i);
        double elapsed = ms(start, Clock::now()) / 1000.;
        seconds += elapsed;
        report(std::to_string(r + 1), first, first + o.calls, elapsed, o.warmup);
        if (raw.is_open()) {
            for (int i = 0; i < o.calls; ++i) {
                const auto& s = samples[first + i];
                prefix(raw) << r + 1 << ',' << i << ',' << s.frame << ',' << s.boards;
                for (size_t k = 0; k < stages.size(); ++k) {
                    raw << ',';
                    if (k < nstages) raw << s.times[k];
                }
                raw << '\n';
            }
            raw.flush();
        }
    }
    report("all", 0, samples.size(), seconds, size_t(o.warmup) * o.rounds);
    if (offline) clip.video.release();
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || string(argv[1]) == "--help") {
        std::cout << usage;
        return argc < 2 ? 2 : 0;
    }
    auto o = parse(argc, argv);
    auto modes = expand(o.mode, "detect", "offline");
    auto formats = expand(o.format, "bgr", "bayer");
    auto areas = expand(o.area, "full", "roi");
    auto teams = o.team == "blue" ? vector<string>{"blue"} : expand(o.team, "both", "red");
    auto threads = expand(o.threads, "1", "2");
    Clip clip(o.video);
    clip.read();
    clip.video.release();
    if (clip.size != cv::Size(1280, 720))
        std::cerr << "Non-720p input, no resizing: " << clip.size << '\n';
    std::ofstream out, raw;
    output(out, o.csv, o.video);
    if (!o.csv.empty() && !o.raw.empty() && fs::exists(o.raw) && fs::equivalent(o.csv, o.raw))
        throw std::invalid_argument("choose distinct summary and raw paths");
    output(raw, o.raw, o.video);
    auto& csv = o.csv.empty() ? std::cout : out;
    constexpr auto fields = "tag,video,mode,format,area,team,threads,width,height,roi_x,roi_y,"
                            "roi_w,roi_h,pool,round,";
    csv << std::fixed << std::setprecision(9) << fields
        << "warmup,calls,boards,stage,mean_ms,p50_ms,p95_ms,p99_ms,max_ms,elapsed_s,throughput_fps\n";
    if (raw.is_open()) {
        raw << fields << "call,frame,boards";
        for (auto stage : stages) raw << ',' << stage << "_ms";
        raw << '\n';
    }
    for (auto& mode : modes) {
        for (auto& format : formats) {
            vector<cv::Mat> pool;
            if (mode == "detect") {
                clip.open();
                pool = preload(clip, o.pool, format == "bayer");
            }
            for (auto& area : areas)
                for (auto& team : teams)
                    for (auto& n : threads)
                        run(o, {mode, format, area, team, positive(n)}, clip, pool, csv, raw);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "rm27_bench: " << e.what() << '\n';
    return 1;
}
