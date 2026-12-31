#include "scan.hpp"
#include <algorithm>
#include <type_traits>
#if defined(__AVX2__)
# include <immintrin.h>
#endif

namespace rm27 {
namespace {
#if defined(__AVX2__)
// Each 128-bit lane holds the same phase of an independent 48-byte block.
// 48 bytes = 16 BGR pixels. A shuffle zeroes slots owned by the other phases.
inline __m256i pairLoad(const uchar* p) {
    const auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+48));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a),b,1);
}
template<int phase, int step, bool green>
constexpr int pick(int slot) {
    // Pack B and R together as 16-bit lanes. G occupies the low byte only.
    int source=(slot/2)*step*3+(green?1:(slot&1)*2)-phase*16;
    return (green && (slot&1)) || source<0 || source>=16 ? -1 : source;
}
template<int phase, int step, bool green>
inline __m256i selectBytes(__m256i x) {
    constexpr auto k=pick<phase,step,green>;
    auto idx=_mm_setr_epi8(k(0),k(1),k(2),k(3),k(4),k(5),k(6),k(7),
                           k(8),k(9),k(10),k(11),k(12),k(13),k(14),k(15));
    return _mm256_shuffle_epi8(x,_mm256_broadcastsi128_si256(idx));
}
template<int step,bool green>
inline __m256i gather(__m256i a,__m256i b,__m256i c) {
    return _mm256_or_si256(selectBytes<0,step,green>(a),
           _mm256_or_si256(selectBytes<1,step,green>(b),selectBytes<2,step,green>(c)));
}
template<int step,bool bayer>
inline void channels(const uchar* p,const uchar* q,__m256i& r,__m256i& g,__m256i& b) {
    const auto low=_mm256_set1_epi16(255);
    if constexpr (bayer) {
        const auto top=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto bottom=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
        r=_mm256_and_si256(top,low);
        b=_mm256_srli_epi16(bottom,8);
        g=_mm256_srli_epi16(_mm256_add_epi16(_mm256_srli_epi16(top,8),
                                              _mm256_and_si256(bottom,low)),1);
    } else {
        const auto a=pairLoad(p), m=pairLoad(p+16), z=pairLoad(p+32);
        auto br=gather<step,false>(a,m,z);
        g=gather<step,true>(a,m,z);
        r=_mm256_srli_epi16(br,8);
        b=_mm256_and_si256(br,low);
    }
}
inline __m256i mask(__m256i x,__m256i y,__m256i g,__m256i threshold) {
    return _mm256_cmpgt_epi16(_mm256_sub_epi16(x,_mm256_max_epi16(y,g)),threshold);
}
template<int step,bool bayer>
inline void storeMasks(uchar* out,__m256i a,__m256i b) {
    // Restore linear order after lane-local pack.
    auto v=_mm256_permute4x64_epi64(_mm256_packs_epi16(a,b),0xd8);
    if constexpr (step==2) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),v);
    } else {
        if constexpr (bayer) {
            // Keep one RGGB cell in two.
            v=_mm256_and_si256(v,_mm256_set1_epi16(255));
            v=_mm256_packus_epi16(v,v);
        } else {
            // Four valid samples per 128-bit input lane.
            v=_mm256_shuffle_epi32(v,0x88);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
            _mm256_castsi256_si128(_mm256_permute4x64_epi64(v,0xd8)));
    }
}
template<int step,bool bayer,Team team>
int blocks(const uchar* p,const uchar* q,uchar* red,uchar* blue,int count,int threshold) {
    const auto t=_mm256_set1_epi16(threshold);
    constexpr int bytes=bayer?32:96;
    constexpr int samples=64/step;
    int x=0;
    for(;x+samples<=count;x+=samples,p+=2*bytes){
        __m256i r1,g1,b1,r2,g2,b2;
        channels<step,bayer>(p,q,r1,g1,b1);
        channels<step,bayer>(p+bytes,bayer?q+bytes:q,r2,g2,b2);
        if constexpr(bayer) q+=2*bytes;
        if constexpr(team!=Team::Blue)
            storeMasks<step,bayer>(red+x,mask(r1,b1,g1,t),mask(r2,b2,g2,t));
        if constexpr(team!=Team::Red)
            storeMasks<step,bayer>(blue+x,mask(b1,r1,g1,t),mask(b2,r2,g2,t));
    }
    return x;
}
#endif

template<bool bayer,Team team>
void scanRows(const cv::Mat& image,int threshold,int stride,cv::Mat& red,cv::Mat& blue,
              int yBegin,int yEnd) {
    const int count=image.cols/stride;
    for(int y=yBegin;y<yEnd;++y) {
        auto p=image.ptr(y*stride);
        auto q=bayer?p+image.step:nullptr;
        uchar* a=team==Team::Blue?nullptr:red.ptr(y);
        uchar* b=team==Team::Red?nullptr:blue.ptr(y);
        int x=0;
#if defined(__AVX2__)
        if(stride==2) x=blocks<2,bayer,team>(p,q,a,b,count,threshold);
        if(stride==4) x=blocks<4,bayer,team>(p,q,a,b,count,threshold);
#endif
        for(;x<count;++x){
            int i=x*stride, r,g,z;
            if constexpr(!bayer) {
                z=p[3*i]; g=p[3*i+1]; r=p[3*i+2];
            } else {
                r=p[i]; g=(p[i+1]+q[i])/2; z=q[i+1];
            }
            if constexpr(team!=Team::Blue) a[x]=r>threshold+std::max(z,g)?255:0;
            if constexpr(team!=Team::Red) b[x]=z>threshold+std::max(r,g)?255:0;
        }
    }
}
} // namespace

void scan(const cv::Mat& image,Format format,Team team,int threshold,int stride,
          cv::Mat& red,cv::Mat& blue,int yBegin,int yEnd) {
    auto dispatch=[&](auto bayer) {
        constexpr bool raw=decltype(bayer)::value;
        const auto fn=team==Team::Both?scanRows<raw,Team::Both>:
                       team==Team::Red?scanRows<raw,Team::Red>:scanRows<raw,Team::Blue>;
        fn(image,std::clamp(threshold,-256,255),stride,red,blue,yBegin,yEnd);
    };
    if(format==Format::BayerRG8) dispatch(std::true_type{});
    else dispatch(std::false_type{});
}
}
