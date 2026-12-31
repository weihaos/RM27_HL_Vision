#pragma once
#include <array>
#include <vector>
#include <memory>
#include <opencv2/core.hpp>

namespace rm27 {
enum class Format { BGR8, BayerRG8 }; // BayerRG8 = RGGB, (0,0) red
enum class Team { Both, Red, Blue };
enum class Label { One, Three, Four, Seven, Base, Outpost };
using Quad = std::array<cv::Point2f, 4>; // TL, TR, BR, BL in full input coordinates
struct Detection {
    Quad quad;
    Team team;
    Label label;
    float score, margin, rail;
    bool inferred=false; // one side was reconstructed
};
struct Timing { // milliseconds, per call
    double preprocess=0, candidates=0, geometry=0, refine=0, classify=0, postprocess=0;
};
struct Config {
    int threshold=36;
    float minScore=.55f, minMargin=.04f, minRail=.30f;
    int stride=4;
    bool parallel=false;
};
class Detector {
public:
    explicit Detector(Config config={});
    ~Detector();
    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;
    // Empty ROI -> full frame. The instance owns scratch space, use one per caller.
    std::vector<Detection> detect(const cv::Mat& image, Format format=Format::BGR8,
                                  Team team=Team::Both, cv::Rect roi={}, Timing* timing=nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
const char* name(Team);
const char* name(Label);
}
