#include <rm27/detector.hpp>
#include "codes.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace rm27;
using Detections = std::vector<Detection>;

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);  // also active in Release
}

template<class F>
void invalid(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("missing invalid_argument");
}

void checkInputs() {
    Config cfg;
    for (int bad : {0, 5}) {
        cfg.stride = bad;
        invalid([&] { Detector d(cfg); });
    }
    cfg = {};
    for (int bad : {0, 255}) {
        cfg.threshold = bad;
        invalid([&] { Detector d(cfg); });
    }
    Detector detector;
    cv::Mat bgr(23, 37, CV_8UC3, cv::Scalar::all(0));
    invalid([&] { detector.detect({}); });
    invalid([&] { detector.detect(cv::Mat(8, 8, CV_16UC3)); });
    invalid([&] { detector.detect(bgr, Format::BayerRG8); });
    invalid([&] { detector.detect(cv::Mat(16, 16, CV_8UC1), Format::BGR8); });
    for (auto r : {cv::Rect(-1, 0, 4, 4), cv::Rect(0, 0, 38, 23),
                   cv::Rect(1, 1, 36, 23), cv::Rect(2, 2, 0, 5)}) {
        invalid([&] { detector.detect(bgr, Format::BGR8, Team::Both, r); });
    }
    Timing t{-1, -1, -1, -1, -1, -1};
    check(detector.detect(bgr, Format::BGR8, Team::Both, {2, 2, 5, 5}, &t).empty(),
          "tiny ROI should be empty");
    check(t.preprocess == 0 && t.candidates == 0 && t.geometry == 0 &&
          t.refine == 0 && t.classify == 0 && t.postprocess == 0, "stale stage timing");
}

// An API fixture. The emitter and classifier share codes, so this test cannot
// measure real classification accuracy or provide real corner ground truth.
cv::Point origin(Team color, int label) {
    return {40 + 112 * label, color == Team::Red ? 40 : 161};
}

cv::Mat fixture(Format format) {
    cv::Mat bgr(267, 719, CV_8UC3, cv::Scalar::all(8));
    for (Team color : {Team::Red, Team::Blue}) {
        auto rgb = color == Team::Red ? cv::Scalar(8, 14, 248) : cv::Scalar(248, 14, 8);
        for (int k = 0; k < 6; ++k) {
            auto p = origin(color, k);
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 18; ++x)
                    if ((codes[k][y] >> x) & 1u)
                        cv::circle(bgr, p + cv::Point(4*x, 4*y), 2, rgb, -1, cv::LINE_AA);
        }
    }
    cv::GaussianBlur(bgr, bgr, {7, 7}, 1.1);
    // Padded rows and an unaligned data pointer, as on SDK buffers.
    cv::Mat storage(bgr.rows + 4, bgr.cols + 18, format == Format::BGR8 ? CV_8UC3 : CV_8UC1);
    cv::Mat view = storage({3, 1, bgr.cols, bgr.rows});
    if (format == Format::BGR8) {
        bgr.copyTo(view);
    } else {
        // The image origin, not the allocation origin, defines RGGB phase.
        constexpr int channel[2][2] = {{2, 1}, {1, 0}};
        for (int y = 0; y < view.rows; ++y)
            for (int x = 0; x < view.cols; ++x)
                view.at<uchar>(y,x) = bgr.at<cv::Vec3b>(y,x)[channel[y%2][x%2]];
    }
    check(!view.isContinuous(), "fixture needs row padding");
    return view;
}

const Detection& find(const Detections& ds, Team color, Label label) {
    auto it = std::find_if(ds.begin(), ds.end(), [&](const Detection& d) {
        return d.team == color && d.label == label;
    });
    check(it != ds.end(), std::string("missing ") + name(color) + "_" + name(label));
    return *it;
}

void verify(const Detections& ds, Team color, int k) {
    auto& d = find(ds, color, Label(k));
    auto a = cv::Point2f(origin(color, k));
    Quad q{a, a + cv::Point2f(68,0), a + cv::Point2f(68,60), a + cv::Point2f(0,60)};
    for (int i = 0; i < 4; ++i)
        check(cv::norm(d.quad[i] - q[i]) < 3, "wrong corner order or ROI offset");
    check(std::isfinite(d.score) && std::isfinite(d.margin) && std::isfinite(d.rail),
          "non-finite score");
}

void same(const Detections& a, const Detections& b) {
    check(a.size() == b.size(), "output count changed");
    for (const auto& d : a) {
        const auto& e = find(b, d.team, d.label);
        check(d.quad == e.quad && d.score == e.score && d.margin == e.margin &&
              d.rail == e.rail && d.inferred == e.inferred, "detection changed");
    }
}

void checkFrame(Detector& serial, Detector& parallel, Format f) {
    std::cout << (f == Format::BGR8 ? "BGR8" : "simulated RGGB") << std::endl;
    cv::Mat image = fixture(f), copy = image.clone();
    cv::setNumThreads(1);
    Timing t{-1, -1, -1, -1, -1, -1};
    auto full = serial.detect(image, f, Team::Both, {}, &t);
    for (double dt : {t.preprocess, t.candidates, t.geometry, t.refine, t.classify, t.postprocess})
        check(dt >= 0 && std::isfinite(dt), "stage not measured");
    for (auto team : {Team::Red, Team::Blue}) {
        auto one = serial.detect(image, f, team);
        for (int k = 0; k < 6; ++k) {
            verify(full, team, k);
            verify(one, team, k);
            // Odd ROI origin exercises RGGB alignment and global coordinates.
            auto a = origin(team, k);
            cv::Rect roi{a.x - 17, (a.y - 17) | 1, 103, 97};
            auto local = serial.detect(image, f, Team::Both, roi);
            verify(local, team, k);
            check(local.size() == 1, "ROI leaked a neighboring board");
        }
        check(one.size() == 6, "single-color count");
    }
    check(full.size() == 12, "dual-color count");
    same(full, serial.detect(copy, f));
    check(serial.detect(cv::Mat::zeros(image.size(), image.type()), f).empty(),
          "detections leaked into blank frame");
    cv::setNumThreads(2);
    same(full, parallel.detect(image, f));
    check(cv::norm(image, copy, cv::NORM_INF) == 0, "input mutated");
}
}

int main() try {
    checkInputs();
    rm27::Config cfg;
    cfg.parallel = true;
    rm27::Detector serial, parallel(cfg);
    checkFrame(serial, parallel, rm27::Format::BGR8);
    checkFrame(serial, parallel, rm27::Format::BayerRG8);
    std::cout << "Detector API checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
