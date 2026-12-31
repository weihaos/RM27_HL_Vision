#pragma once
#include "rm27/detector.hpp"
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace rm27::hik {
using Clock=std::chrono::steady_clock;
struct Frame {
    const unsigned char* bytes;
    std::size_t size, pitch;
    int width, height;
    Format format;
    std::uint64_t number;
    Clock::time_point acquired; // host time of buffer availability, not exposure
    cv::Mat view() const {
        const bool raw=format==Format::BayerRG8;
        if(!bytes || width<=0 || height<=0 || (!raw && format!=Format::BGR8) ||
           std::size_t(width)>std::numeric_limits<std::size_t>::max()/3 ||
           pitch<std::size_t(width)*(raw?1u:3u) || std::size_t(height)>size/pitch)
            throw std::invalid_argument("invalid MVS frame or pitch");
        return {height,width,raw?CV_8UC1:CV_8UC3,const_cast<unsigned char*>(bytes),pitch};
    }
};
// Works with MV_FRAME_OUT from MvCameraControl.h. Only unpacked PFNC BGR8 and BayerRG8.
// Pass the actual row pitch for padded buffers. The owner must retain the SDK buffer
// through detect() or clone view() before returning it to the MVS driver.
template<class MVFrame>
Frame fromMvs(const MVFrame& f,std::size_t pitch=0,Clock::time_point received=Clock::now()) {
    const auto& meta=f.stFrameInfo;
    Format fmt;
    switch(static_cast<std::uint32_t>(meta.enPixelType)){
        case 0x01080009u: fmt=Format::BayerRG8; break;
        case 0x02180015u: fmt=Format::BGR8; break;
        default: throw std::invalid_argument("unsupported MVS pixel format");
    }
    if(!pitch) pitch=std::size_t(meta.nWidth)*(fmt==Format::BGR8?3:1);
    Frame result{f.pBufAddr,meta.nFrameLen,pitch,int(meta.nWidth),int(meta.nHeight),fmt,
                 meta.nFrameNum,received};
    result.view();
    return result;
}
struct Sample {
    std::vector<Detection> boards;
    Timing stages;
    std::uint64_t number;
    double queue_ms, preparation_ms, detection_ms, available_to_result_ms;
};
// Sensor delivery is not included. For exposure-to-result, use a synchronized
// hardware timestamp in the caller, not the device ticks as a host time point.
inline Sample process(Detector& detector,const Frame& frame,Team team=Team::Both,cv::Rect roi={}){
    auto start=Clock::now();
    auto image=frame.view();
    auto ready=Clock::now();
    Sample s{};
    s.number=frame.number;
    s.boards=detector.detect(image,frame.format,team,roi,&s.stages);
    auto end=Clock::now();
    auto ms=[](Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();};
    s.queue_ms=ms(start-frame.acquired);
    s.preparation_ms=ms(ready-start);
    s.detection_ms=ms(end-ready);
    s.available_to_result_ms=ms(end-frame.acquired);
    return s;
}
}
