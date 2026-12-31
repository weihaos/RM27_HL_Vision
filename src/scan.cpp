#include "scan.hpp"
namespace rm27 {
void scan(const cv::Mat& image, Format format, Team team, int threshold, int stride,
          cv::Mat& red, cv::Mat& blue, int yBegin, int yEnd) {
    for(int y=yBegin;y<yEnd;++y){
        auto src=image.ptr(y*stride);
        auto a=red.ptr(y), b=blue.ptr(y);
        for(int x=0;x<image.cols/stride;++x){
            int i=x*stride, r,g,z;
            if(format==Format::BGR8) {
                z=src[3*i]; g=src[3*i+1]; r=src[3*i+2];
            } else {
                auto v=src+image.step;
                r=src[i]; g=(src[i+1]+v[i])/2; z=v[i+1];
            }
            if(team!=Team::Blue) a[x]=r>threshold+std::max(z,g)?255:0;
            if(team!=Team::Red) b[x]=z>threshold+std::max(r,g)?255:0;
        }
    }
}
}
