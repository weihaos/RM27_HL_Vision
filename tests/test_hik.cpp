#include <rm27/hik.hpp>
struct Buffer {
    unsigned char* pBufAddr;
    struct {
        unsigned nWidth, nHeight, nFrameLen, enPixelType, nFrameNum;
    } stFrameInfo;
};
int main(){
    unsigned char pixels[16*64]={};
    Buffer f{pixels,{16,16,1024,0x02180015,7}};
    auto frame=rm27::hik::fromMvs(f,64);
    if(frame.view().step!=64 || frame.view().type()!=CV_8UC3) return 1;
    rm27::Detector d;
    auto sample=rm27::hik::process(d,frame);
    if(sample.number!=7 || !sample.boards.empty() || sample.queue_ms<0) return 2;
    f.stFrameInfo.enPixelType=0x01080009;
    if(rm27::hik::fromMvs(f).view().step!=16) return 3;
    f.stFrameInfo.nFrameLen=3;
    try{ rm27::hik::fromMvs(f);return 4; }catch(const std::invalid_argument&){}
    f.stFrameInfo.enPixelType=0;
    try{ rm27::hik::fromMvs(f);return 5; }catch(const std::invalid_argument&){}
}
