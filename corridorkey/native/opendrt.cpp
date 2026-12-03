// SPDX-License-Identifier: GPL-3.0-only
// CPU compatibility adapter for Jed Smith's unmodified OpenDRT v1.1.0 DCTL.
// This adapter and the included transform retain GPLv3; see third_party/opendrt.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <thread>
#include <vector>

struct float2 { float x, y; };
struct float3 { float x, y, z; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
#define VECTOR_OP(op) \
static inline float3 operator op(float3 a, float3 b) { return {a.x op b.x, a.y op b.y, a.z op b.z}; } \
static inline float3 operator op(float3 a, float b) { return a op make_float3(b,b,b); } \
static inline float3 operator op(float a, float3 b) { return make_float3(a,a,a) op b; }
VECTOR_OP(+)
VECTOR_OP(-)
VECTOR_OP(*)
VECTOR_OP(/)
#undef VECTOR_OP
static inline float3 operator-(float3 a) { return {-a.x,-a.y,-a.z}; }
static inline float3& operator+=(float3& a, float3 b) { a=a+b; return a; }
static inline float3& operator+=(float3& a, float b) { a=a+b; return a; }
static inline float3& operator*=(float3& a, float b) { a=a*b; return a; }
static inline float3& operator/=(float3& a, float b) { a=a/b; return a; }

#define _powf ::powf
#define _sqrtf ::sqrtf
#define _logf ::logf
#define _log2f ::log2f
#define _expf ::expf
#define _exp2f ::exp2f
#define _fmaxf ::fmaxf
#define _fminf ::fminf
#define _fabs ::fabsf
#define _fmod ::fmodf
#define _atan2f ::atan2f
static inline float _exp10f(float x) { return ::powf(10.0f, x); }

constexpr bool same(const char* a, const char* b) {
    return *a == *b && (*a == '\0' || same(a+1, b+1));
}
template<typename T>
constexpr T parameter(const char* name, T value, int look) {
    if (same(name, "in_gamut")) return T(5);  // signed scene-linear Rec.709
    if (same(name, "in_oetf")) return T(0);   // already decoded by camera_color
    if (same(name, "look_preset")) return T(look);
    if (same(name, "display_encoding_preset")) return T(1); // upstream sRGB Display
    return value;
}

// Constant parameters make each preset immutable and safe for concurrent calls.
// Compile the original functions directly; no curve/matrix reimplementation.
#define __DEVICE__ static inline
#define __CONSTANT__ static constexpr
#define DCTLUI_SLIDER_FLOAT float
#define DCTLUI_CHECK_BOX int
#define DCTLUI_COMBO_BOX int
#define DEFINE_UI_PARAMS(name,label,type,value,...) static constexpr type name = parameter(#name, value, Look);
#define DEFINE_UI_TOOLTIP(...)
template<int Look> struct OpenDRT {
#include "../../third_party/opendrt/OpenDRT.dctl"
};

template<int Look>
static void render(const float* source, float* dest, std::size_t begin, std::size_t end) {
    for (std::size_t i=begin; i<end; ++i) {
        const float3 rgb = OpenDRT<Look>::transform(1, 1, 0, 0, source[3*i], source[3*i+1], source[3*i+2]);
        dest[3*i]=rgb.x; dest[3*i+1]=rgb.y; dest[3*i+2]=rgb.z;
    }
}

#ifdef _WIN32
#define CK_EXPORT extern "C" __declspec(dllexport)
#else
#define CK_EXPORT extern "C"
#endif
CK_EXPORT int ck_opendrt_abi() { return 2; }
CK_EXPORT const char* ck_opendrt_source_sha256() {
    return "75f73562c4b93ea8e9827939a34b4232f169e73816a10261bfe208863b152026";
}
CK_EXPORT int ck_opendrt_render(const float* source, float* dest, std::size_t pixels, int look) {
    if (!source || !dest || look < 0 || look > 7) return -1;
    constexpr decltype(&render<0>) presets[] = {
        render<0>, render<1>, render<2>, render<3>, render<4>, render<5>, render<6>, render<7>};
    const auto fn = presets[look];
    const unsigned workers = pixels < 262144 ? 1 : std::min(4u, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    // Reserve before creating any joinable thread. Never let a C++ exception
    // escape into ctypes or destroy a still-joinable thread on allocation failure.
    try {
        threads.reserve(workers-1);
        for (unsigned i=1; i<workers; ++i)
            threads.emplace_back(fn, source, dest, pixels*i/workers, pixels*(i+1)/workers);
    } catch (...) {
        for (auto& thread : threads) thread.join();
        return -2;
    }
    fn(source, dest, 0, pixels/workers);
    for (auto& thread : threads) thread.join();
    return 0;
}
