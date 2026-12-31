#pragma once
#include "rm27/detector.hpp"
namespace rm27 {
// image is already cropped. Bayer input has even origin and dimensions.
// Given red & blue already sized to image.rows/stride x image.cols/stride,
// set mask entries 255 or 0. No access to disabled channel.
// Compare strictly primary > threshold + max(green, other).
// BGR: choose top left pixel. Bayer: top left RGGB cell, green = (g1+g2)/2.
// The caller handles threading. Source and output may have nonstandard pitch.
void scan(const cv::Mat& image, Format format, Team team, int threshold, int stride,
          cv::Mat& red, cv::Mat& blue, int yBegin, int yEnd);
}
