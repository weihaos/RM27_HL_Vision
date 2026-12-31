#include "scan.hpp"
#include <iostream>
using namespace rm27;

int main() {
    int n=0;
    cv::RNG rng(27027);
    for (auto format:{Format::BayerRG8,Format::BGR8})
    for (auto team:{Team::Red,Team::Blue,Team::Both})
    for (int stride:{2,3,4,5})
    for (int w=6;w<270;++w) {
        if (format==Format::BayerRG8 && (w&1)) continue;
        cv::Mat src(26,w+7,format==Format::BGR8?CV_8UC3:CV_8UC1);
        rng.fill(src,cv::RNG::UNIFORM,0,256);
        auto a=src(cv::Rect(2,0,w,26));
        // Untouched rows, padding and disabled outputs must retain the sentinel.
        cv::Mat red(26/stride,w/stride+7,CV_8UC1,cv::Scalar(13)), blue=red.clone();
        cv::Mat expectedRed=red.clone(), expectedBlue=blue.clone();
        const int th=(w*23)%264-4;
        scan(a,format,team,th,stride,red,blue,1,25/stride);
        for (int y=1;y<25/stride;++y) {
            for (int x=0;x<w/stride;++x) {
                int r,g,b,i=y*stride,j=x*stride;
                if (format==Format::BGR8) {
                    auto v=a.at<cv::Vec3b>(i,j);
                    r=v[2]; g=v[1]; b=v[0];
                } else {
                    r=a.at<uchar>(i,j); b=a.at<uchar>(i+1,j+1);
                    g=(a.at<uchar>(i+1,j)+a.at<uchar>(i,j+1))/2;
                }
                if (team!=Team::Blue)
                    expectedRed.at<uchar>(y,x)=r-th>std::max(g,b)?255:0;
                if (team!=Team::Red)
                    expectedBlue.at<uchar>(y,x)=b-th>std::max(g,r)?255:0;
            }
        }
        if (cv::countNonZero(red!=expectedRed) || cv::countNonZero(blue!=expectedBlue)) {
            std::cerr<<"scan mismatch w="<<w<<" format="<<int(format)
                     <<" team="<<int(team)<<" stride="<<stride<<'\n';
            return 1;
        }
        ++n;
    }
    std::cout<<n<<" scan comparisons passed\n";
}
