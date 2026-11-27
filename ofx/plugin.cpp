// CorridorKey community OFX bridge. See ../LICENSE for the project licence.
#include <ofxCore.h>
#include <ofxImageEffect.h>
#include <ofxParam.h>
#include <ofxProperty.h>
#include <ofxMessage.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <poll.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
OfxHost* host = nullptr;
OfxPropertySuiteV1* props = nullptr;
OfxImageEffectSuiteV1* effects = nullptr;
OfxParameterSuiteV1* params = nullptr;
OfxMessageSuiteV2* messages = nullptr;
constexpr size_t maxSide = 8192;
constexpr size_t maxPixels = maxSide * maxSide;
// 8192*8192*16 bytes = 1 GiB: fits the protocol's u32 payload length.
static_assert(uint64_t(maxPixels) * 16 < (uint64_t(1) << 32), "payload length must fit in u32");
constexpr float kScales[3] = {1.0f, 2.0f / 3.0f, 0.5f};
// Protocol v2 request flags.
constexpr uint32_t kFlagLinear = 1, kFlagLowMemory = 2;
// "Temporal context" choice index -> frames on each side of the current one.
constexpr int kRadii[4] = {0, 1, 2, 4};
constexpr size_t maxFrames = 9;
// Mirrors ofx/protocol.py MAX_TOTAL_PIXELS (9 frames of 4096 x 4096).
constexpr uint64_t maxTotalPixels = uint64_t(maxFrames) * 4096 * 4096;
// Non-finite grades must not fail the frame: NaN -> 0, +/-Inf -> +/-65504.
float sanitize(float v) {
    if (std::isnan(v)) return 0.f;
    if (std::isinf(v)) return v > 0 ? 65504.f : -65504.f;
    return v;
}
struct KeyParams {
    int colour = 0, resolution = 0, despillColour = 0, despillMethod = 0, lowMemory = 0, temporal = 0;
    float despill = 0.5f;
    bool operator==(const KeyParams& o) const {
        return colour == o.colour && resolution == o.resolution && despillColour == o.despillColour &&
               temporal == o.temporal &&
               despillMethod == o.despillMethod && lowMemory == o.lowMemory && despill == o.despill;
    }
};

void check(OfxStatus s) { if (s != kOfxStatOK) throw std::runtime_error("Host rejected an OpenFX operation (status " + std::to_string(s) + ")"); }
void str(OfxPropertySetHandle p, const char* key, const char* value, int i = 0) {
    const auto status = props->propSetString(p, key, i, value);
    if (status != kOfxStatOK) throw std::runtime_error(std::string(key) + ": status " + std::to_string(status));
}
void integer(OfxPropertySetHandle p, const char* key, int value, int i = 0) {
    const auto status = props->propSetInt(p, key, i, value);
    if (status != kOfxStatOK) throw std::runtime_error(std::string(key) + ": status " + std::to_string(status));
}
std::string getstr(OfxPropertySetHandle p, const char* key) {
    char* value = nullptr;
    check(props->propGetString(p, key, 0, &value));
    return value ? value : "";
}
std::string defaultSocket() { return "/tmp/corridorkey-" + std::to_string(getuid()) + "/engine.sock"; }
struct Cancelled {};
struct Instance {
    OfxImageEffectHandle effect;
    OfxImageClipHandle source{}, output{};
    OfxParamHandle colour{}, despill{}, mode{}, socket{}, resolution{}, despillColour{}, despillMethod{}, lowMemory{}, temporal{};
    std::mutex mutex;
    std::vector<float> previous, result;  // previous: every window frame, concatenated
    std::string previousSocket;
    int width = 0, height = 0, previousFrames = 1, previousCentre = 0;
    bool havePrevious = false;
    KeyParams previousParams;
};
Instance* instance(OfxImageEffectHandle h) {
    OfxPropertySetHandle p; check(effects->getPropertySet(h, &p));
    void* data = nullptr; check(props->propGetPointer(p, kOfxPropInstanceData, 0, &data));
    if (!data) throw std::runtime_error("Missing OpenFX instance");
    return static_cast<Instance*>(data);
}

struct Image {
    OfxPropertySetHandle handle{};
    std::array<int, 4> bounds{};
    int rowBytes{};
    char* data{};
    Image(OfxImageClipHandle clip, double time) {
        check(effects->clipGetImage(clip, time, nullptr, &handle));
        try {
            if (getstr(handle, kOfxImageEffectPropPixelDepth) != kOfxBitDepthFloat ||
                getstr(handle, kOfxImageEffectPropComponents) != kOfxImageComponentRGBA)
                throw std::runtime_error("CorridorKey requires float32 RGBA host images");
            check(props->propGetIntN(handle, kOfxImagePropBounds, 4, bounds.data()));
            check(props->propGetInt(handle, kOfxImagePropRowBytes, 0, &rowBytes));
            void* ptr = nullptr; check(props->propGetPointer(handle, kOfxImagePropData, 0, &ptr));
            data = static_cast<char*>(ptr);
            const int64_t width = int64_t(bounds[2]) - bounds[0];
            const int64_t height = int64_t(bounds[3]) - bounds[1];
            if (!data || width < 1 || height < 1 || width > int(maxSide) || height > int(maxSide) ||
                uint64_t(width * height) > maxPixels || std::abs(int64_t(rowBytes)) < width * 16)
                throw std::runtime_error("Invalid host image or frame exceeds 8192 per side / 67 megapixels");
        } catch (...) { effects->clipReleaseImage(handle); handle = nullptr; throw; }
    }
    ~Image() { if (handle) effects->clipReleaseImage(handle); }
    Image(const Image&) = delete;
    float* pixel(int x, int y) const {
        if (x < bounds[0] || x >= bounds[2] || y < bounds[1] || y >= bounds[3]) return nullptr;
        return reinterpret_cast<float*>(data + ptrdiff_t(y - bounds[1]) * rowBytes) + ptrdiff_t(x - bounds[0]) * 4;
    }
};

struct Socket {
    int fd = -1;
    ~Socket() { if (fd >= 0) close(fd); }
};
void transfer(int fd, void* buffer, size_t length, bool sending, OfxImageEffectHandle effect) {
    auto* p = static_cast<char*>(buffer);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    while (length) {
        if (effects->abort(effect)) throw Cancelled{};
        if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("CorridorKey engine timed out after 10 minutes");
        pollfd wait{fd, short(sending ? POLLOUT : POLLIN), 0};
        const int ready = poll(&wait, 1, 100);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0) throw std::runtime_error("Cannot poll CorridorKey engine");
        if (!ready) continue;
        // Linux needs MSG_NOSIGNAL per send; Darwin uses SO_NOSIGPIPE on the
        // socket. Never change the host application's process-wide signals.
#if defined(__APPLE__)
        constexpr int sendFlags = 0;
#else
        constexpr int sendFlags = MSG_NOSIGNAL;
#endif
        const ssize_t n = sending ? send(fd, p, length, sendFlags) : recv(fd, p, length, 0);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
        if (n <= 0) throw std::runtime_error("CorridorKey engine disconnected; check the desktop app log");
        p += n; length -= size_t(n);
    }
}
void put32(char* p, uint32_t v) { std::memcpy(p, &v, 4); }
uint32_t u32(const char* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
// `input` holds `frames` consecutive width x height RGBA frames. One frame is
// sent as protocol v2 (exactly as before temporal context existed); more
// frames use v3 with the index of the frame to key. The reply is one frame.
std::vector<float> infer(Instance& inst, const std::string& path, std::vector<float>& input,
                         int width, int height, const KeyParams& kp, int frames, int centre) {
    const size_t frameFloats = size_t(width) * height * 4;
    if (frames < 1 || size_t(frames) > maxFrames || centre < 0 || centre >= frames || input.size() != frameFloats * frames)
        throw std::runtime_error("Invalid temporal window");
    if (frameFloats > maxPixels * 4) throw std::runtime_error("Frame exceeds 8192 per side / 67 megapixels");
    if (uint64_t(frames) * width * height > maxTotalPixels)
        throw std::runtime_error("Temporal context is too large for this frame size; choose fewer frames or a smaller frame");
    sockaddr_un address{}; address.sun_family = AF_UNIX;
    if (path.empty() || path.size() >= sizeof(address.sun_path)) throw std::runtime_error("Invalid engine socket path");
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
#if defined(__APPLE__)
    address.sun_len = static_cast<decltype(address.sun_len)>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
#endif
    Socket sock;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    for (;;) {
        if (effects->abort(inst.effect)) throw Cancelled{};
        // Set flags with fcntl instead of socket type flags, which are not
        // available consistently across Linux and macOS.
        sock.fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (sock.fd < 0) throw std::runtime_error("Cannot create engine connection");
#if defined(__APPLE__)
        int noSigPipe = 1;
        if (setsockopt(sock.fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, sizeof(noSigPipe)) != 0) {
            close(sock.fd); sock.fd = -1;
            throw std::runtime_error("Cannot configure engine connection");
        }
#endif
        const int fdFlags = fcntl(sock.fd, F_GETFD);
        const int statusFlags = fcntl(sock.fd, F_GETFL);
        if (fdFlags < 0 || statusFlags < 0 ||
            fcntl(sock.fd, F_SETFD, fdFlags | FD_CLOEXEC) < 0 ||
            fcntl(sock.fd, F_SETFL, statusFlags | O_NONBLOCK) < 0) {
            close(sock.fd); sock.fd = -1;
            throw std::runtime_error("Cannot configure engine connection");
        }
        const socklen_t addressSize = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
        int error = 0;
        if (connect(sock.fd, reinterpret_cast<sockaddr*>(&address), addressSize) == 0) break;
        error = errno;
        if (error == EINPROGRESS) {
            while (error == EINPROGRESS) {
                if (effects->abort(inst.effect)) throw Cancelled{};
                if (std::chrono::steady_clock::now() > deadline) break;
                pollfd wait{sock.fd, POLLOUT, 0};
                const int ready = poll(&wait, 1, 100);
                if (ready < 0 && errno == EINTR) continue;
                if (ready < 0) { error = errno; break; }
                if (ready == 0) continue;
                socklen_t errorSize = sizeof(error);
                if (getsockopt(sock.fd, SOL_SOCKET, SO_ERROR, &error, &errorSize) != 0) error = errno;
                else if (error == 0) break;
            }
            if (error == 0) break;
        }
        close(sock.fd); sock.fd = -1;
        if (error != EAGAIN && error != EINTR && error != EINPROGRESS)
            throw std::runtime_error("Start the OFX engine in the CorridorKey desktop app, then press Refresh in this effect");
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("CorridorKey engine remained busy for 10 minutes");
        poll(nullptr, 0, 100);
    }
#if defined(__APPLE__)
    uid_t peerUid = static_cast<uid_t>(-1); gid_t peerGid = static_cast<gid_t>(-1);
    const bool sameUser = getpeereid(sock.fd, &peerUid, &peerGid) == 0 && peerUid == getuid();
#else
    ucred peer{}; socklen_t peerSize = sizeof(peer);
    const bool sameUser = getsockopt(sock.fd, SOL_SOCKET, SO_PEERCRED, &peer, &peerSize) == 0 && peer.uid == getuid();
#endif
    if (!sameUser)
        throw std::runtime_error("Engine socket belongs to another user");
    // Protocol v2 header, little-endian: magic[8], width, height, channels(4),
    // flags, despill f32, payload bytes, model scale f32, despill colour,
    // despill method (44 bytes). Protocol v3 (52 bytes, "CK2REQ03") appends
    // frame count and centre index; its payload field is ONE frame's size.
    const bool temporalRequest = frames > 1;
    std::array<char, 52> request{};
    std::memcpy(request.data(), temporalRequest ? "CK2REQ03" : "CK2REQ02", 8);
    put32(request.data()+8, uint32_t(width)); put32(request.data()+12, uint32_t(height));
    put32(request.data()+16, 4);
    put32(request.data()+20, (kp.colour == 1 ? kFlagLinear : 0) | (kp.lowMemory ? kFlagLowMemory : 0));
    const float despill = kp.despill, scale = kScales[kp.resolution];
    std::memcpy(request.data()+24, &despill, 4);
    const uint32_t bytes = uint32_t(frameFloats * sizeof(float));
    put32(request.data()+28, bytes);
    std::memcpy(request.data()+32, &scale, 4);
    put32(request.data()+36, uint32_t(kp.despillColour));
    put32(request.data()+40, uint32_t(kp.despillMethod));
    if (temporalRequest) { put32(request.data()+44, uint32_t(frames)); put32(request.data()+48, uint32_t(centre)); }
    transfer(sock.fd, request.data(), temporalRequest ? 52 : 44, true, inst.effect);
    transfer(sock.fd, input.data(), size_t(bytes) * size_t(frames), true, inst.effect);
    std::array<char, 16> response{};
    transfer(sock.fd, response.data(), response.size(), false, inst.effect);
    if (std::memcmp(response.data(), "CK2RES01", 8)) throw std::runtime_error("Invalid engine response");
    const uint32_t status = u32(response.data()+8), size = u32(response.data()+12);
    if (status) {
        if (size > 16384) throw std::runtime_error("Oversized engine error");
        std::string error(size, '\0'); transfer(sock.fd, error.data(), size, false, inst.effect);
        throw std::runtime_error(error);
    }
    if (size != bytes) throw std::runtime_error("Engine returned the wrong frame size");
    std::vector<float> output(frameFloats);
    transfer(sock.fd, output.data(), bytes, false, inst.effect);
    for (float v : output) if (!std::isfinite(v)) throw std::runtime_error("Engine returned non-finite pixels");
    return output;
}

// Host (bottom-up) RGBA float -> the model's top-down straight RGBA.
void convertFrame(const Image& source, bool premult, float* out, int width, int height, OfxImageEffectHandle effect) {
    for (int y = 0; y < height; ++y) {
        if (effects->abort(effect)) throw Cancelled{};
        const float* src = source.pixel(source.bounds[0], source.bounds[3] - 1 - y);
        float* dst = out + size_t(y) * width * 4;
        for (int x = 0; x < width; ++x, src += 4, dst += 4) {
            dst[3] = std::clamp(sanitize(src[3]), 0.f, 1.f);
            for (int c = 0; c < 3; ++c) {
                const float v = sanitize(src[c]);
                dst[c] = premult ? (dst[3] > 1e-6f ? v / dst[3] : 0.f) : v;
            }
        }
    }
}
bool isPremultiplied(const Image& image) { return getstr(image.handle, kOfxImageEffectPropPreMultiplication) == kOfxImagePreMultiplied; }
// The source clip's frame range, when the host reports one.
bool sourceRange(Instance& inst, double& first, double& last) {
    OfxPropertySetHandle clip = nullptr;
    if (effects->clipGetPropertySet(inst.source, &clip) != kOfxStatOK || !clip) return false;
    double a = 0, b = 0;
    if (props->propGetDouble(clip, kOfxImageEffectPropFrameRange, 0, &a) != kOfxStatOK ||
        props->propGetDouble(clip, kOfxImageEffectPropFrameRange, 1, &b) != kOfxStatOK || !(a <= b)) return false;
    first = a; last = b;
    return true;
}
int temporalRadius(Instance& inst, double time) {
    int choice = 0;
    if (params->paramGetValueAtTime(inst.temporal, time, &choice) != kOfxStatOK || choice < 0 || choice > 3) return 0;
    return kRadii[choice];
}

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    auto& inst = *instance(effect);
    std::lock_guard<std::mutex> lock(inst.mutex);
    double time = 0, despill = 0.5; int mode = 0; char* socketName = nullptr;
    KeyParams kp;
    check(props->propGetDouble(in, kOfxPropTime, 0, &time));
    char* field = nullptr;
    if (props->propGetString(in, kOfxImageEffectPropFieldToRender, 0, &field) == kOfxStatOK && field &&
        std::strcmp(field, kOfxImageFieldNone) && std::strcmp(field, kOfxImageFieldBoth))
        throw std::runtime_error("CorridorKey requires progressive frames; deinterlace upstream");
    check(params->paramGetValueAtTime(inst.colour, time, &kp.colour));
    check(params->paramGetValueAtTime(inst.resolution, time, &kp.resolution));
    check(params->paramGetValueAtTime(inst.despillColour, time, &kp.despillColour));
    check(params->paramGetValueAtTime(inst.despillMethod, time, &kp.despillMethod));
    check(params->paramGetValueAtTime(inst.lowMemory, time, &kp.lowMemory));
    check(params->paramGetValueAtTime(inst.temporal, time, &kp.temporal));
    check(params->paramGetValueAtTime(inst.mode, time, &mode));
    check(params->paramGetValueAtTime(inst.despill, time, &despill));
    check(params->paramGetValueAtTime(inst.socket, time, &socketName));
    std::string path = socketName ? socketName : "";
    if (kp.colour < 0 || kp.colour > 1 || mode < 0 || mode > 2 || !std::isfinite(despill) || despill < 0 || despill > 1 ||
        kp.resolution < 0 || kp.resolution > 2 || kp.despillColour < 0 || kp.despillColour > 2 ||
        kp.despillMethod < 0 || kp.despillMethod > 2 || kp.lowMemory < 0 || kp.lowMemory > 1 ||
        kp.temporal < 0 || kp.temporal > 3)
        throw std::runtime_error("Invalid keying parameters");
    kp.despill = float(despill);
    Image source(inst.source, time), output(inst.output, time);
    const int width = source.bounds[2] - source.bounds[0], height = source.bounds[3] - source.bounds[1];
    // Host coordinates are bottom-up. The model's arrays are top-down.
    // The window is the centre frame plus up to `radius` neighbours each side,
    // limited to the clip's frame range. A neighbour that cannot be fetched or
    // whose bounds/format differ is skipped, so the window may shrink.
    const bool premult = isPremultiplied(source);
    const size_t frameFloats = size_t(width) * height * 4;
    const int radius = kRadii[kp.temporal];
    if (radius && uint64_t(2 * radius + 1) * width * height > maxTotalPixels)
        throw std::runtime_error("Temporal context is too large for this frame size; choose fewer frames or a smaller frame");
    double first = time, last = time;
    const bool haveRange = radius && sourceRange(inst, first, last);
    std::vector<float> pixels;
    pixels.reserve(frameFloats * size_t(2 * radius + 1));
    int frames = 0, centre = 0;
    for (int k = -radius; k <= radius; ++k) {
        if (effects->abort(effect)) throw Cancelled{};
        if (k == 0) {
            centre = frames++;
            pixels.resize(pixels.size() + frameFloats);
            convertFrame(source, premult, pixels.data() + pixels.size() - frameFloats, width, height, effect);
            continue;
        }
        const double t = time + k;
        if (haveRange && (t < first || t > last)) continue;
        try {
            Image neighbour(inst.source, t);  // released at the end of this block on every path
            if (neighbour.bounds != source.bounds || isPremultiplied(neighbour) != premult) continue;
            pixels.resize(pixels.size() + frameFloats);
            convertFrame(neighbour, premult, pixels.data() + pixels.size() - frameFloats, width, height, effect);
            ++frames;
        } catch (const Cancelled&) { throw;
        } catch (const std::bad_alloc&) { throw;
        } catch (const std::exception&) {
            // Unavailable or incompatible neighbour: key with the frames we have.
            // (convertFrame cannot throw anything but Cancelled, so no partial frame is kept.)
        }
    }
    // Exact source comparison avoids stale results on upstream grade changes.
    // One frame only: bounded memory, independent of timeline duration.
    // Every keying parameter is part of the key; only the View mode is applied locally.
    if (!inst.havePrevious || pixels != inst.previous || width != inst.width || height != inst.height ||
        frames != inst.previousFrames || centre != inst.previousCentre ||
        !(kp == inst.previousParams) || path != inst.previousSocket) {
        auto result = infer(inst, path, pixels, width, height, kp, frames, centre);
        inst.result = std::move(result); inst.previous = std::move(pixels);
        inst.previousFrames = frames; inst.previousCentre = centre;
        inst.width = width; inst.height = height; inst.previousParams = kp;
        inst.previousSocket = path; inst.havePrevious = true;
    }
    std::array<int, 4> window{};
    check(props->propGetIntN(in, kOfxImageEffectPropRenderWindow, 4, window.data()));
    for (int y = std::max(window[1], output.bounds[1]); y < std::min(window[3], output.bounds[3]); ++y) {
        if (effects->abort(effect)) throw Cancelled{};
        for (int x = std::max(window[0], output.bounds[0]); x < std::min(window[2], output.bounds[2]); ++x) {
            float* dst = output.pixel(x, y);
            if (!source.pixel(x, y)) { std::fill(dst, dst+4, 0.f); continue; }
            const float* src = inst.result.data() + (size_t(source.bounds[3] - 1 - y) * width + (x - source.bounds[0])) * 4;
            const float alpha = std::clamp(src[3], 0.f, 1.f);
            for (int c = 0; c < 3; ++c) dst[c] = mode == 1 ? alpha : src[c] * (mode == 0 ? alpha : 1.f);
            dst[3] = mode == 0 ? alpha : 1.f;
        }
    }
    if (messages) messages->clearPersistentMessage(effect);
    return kOfxStatOK;
}

OfxStatus describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle p; check(effects->getPropertySet(effect, &p));
    str(p, kOfxPropLabel, "CorridorKey 2.0 Community");
    str(p, kOfxImageEffectPluginPropGrouping, "Keyer");
    // Optional OFX 1.2 metadata: Resolve's bundled wrapper likewise ignores
    // unsupported-description errors. Essential rendering properties stay strict.
    props->propSetString(p, kOfxPropPluginDescription, 0, "Experimental keyer, single frame by default with optional temporal context. Start Resolve engine in the CorridorKey desktop UI. Use the GUI queue for long clips and hints.");
    str(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextFilter);
    str(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextGeneral, 1);
    str(p, kOfxImageEffectPropSupportedPixelDepths, kOfxBitDepthFloat);
    str(p, kOfxImageEffectPluginRenderThreadSafety, kOfxImageEffectRenderInstanceSafe);
    integer(p, kOfxImageEffectPluginPropHostFrameThreading, 0);
    integer(p, kOfxImageEffectPropSupportsTiles, 0);
    integer(p, kOfxImageEffectPropSupportsMultiResolution, 0);
    // Needed to read neighbouring frames for "Temporal context". With the
    // parameter Off the plugin asks the host only for the current frame.
    integer(p, kOfxImageEffectPropTemporalClipAccess, 1);
    return kOfxStatOK;
}
OfxStatus describeContext(OfxImageEffectHandle effect) {
    for (const char* name : {"Source", "Output"}) {
        OfxPropertySetHandle p; check(effects->clipDefine(effect, name, &p));
        str(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentRGBA);
        integer(p, kOfxImageEffectPropSupportsTiles, 0);
    }
    OfxParamSetHandle set; check(effects->getParamSet(effect, &set));
    auto define = [&](const char* type, const char* name, const char* label) {
        OfxPropertySetHandle p; check(params->paramDefine(set, type, name, &p));
        str(p, kOfxPropLabel, label); return p;
    };
    auto p = define(kOfxParamTypeChoice, "output", "View");
    str(p, kOfxParamPropChoiceOption, "Keyed RGBA (premultiplied)");
    str(p, kOfxParamPropChoiceOption, "Alpha matte", 1);
    str(p, kOfxParamPropChoiceOption, "Foreground RGB", 2);
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeChoice, "colour", "Input colour");
    str(p, kOfxParamPropChoiceOption, "sRGB transfer / Rec.709 primaries");
    str(p, kOfxParamPropChoiceOption, "Linear / Rec.709 primaries", 1);
    str(p, kOfxParamPropHint, "Convert camera log, ACEScg or wide gamut into sRGB/Rec.709 primaries upstream. This effect does no primary-space transform. Output uses the selected input transfer function.");
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeDouble, "despill", "Despill");
    check(props->propSetDouble(p, kOfxParamPropDefault, 0, 0.5));
    check(props->propSetDouble(p, kOfxParamPropMin, 0, 0.0));
    check(props->propSetDouble(p, kOfxParamPropMax, 0, 1.0));
    check(props->propSetDouble(p, kOfxParamPropDisplayMin, 0, 0.0));
    check(props->propSetDouble(p, kOfxParamPropDisplayMax, 0, 1.0));
    p = define(kOfxParamTypeChoice, "resolution", "Internal resolution");
    str(p, kOfxParamPropChoiceOption, "Full");
    str(p, kOfxParamPropChoiceOption, "Two thirds", 1);
    str(p, kOfxParamPropChoiceOption, "Half", 2);
    str(p, kOfxParamPropHint, "Lower internal resolution is faster and uses less GPU memory; the result is resampled to the frame size.");
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeChoice, "despillColour", "Despill colour");
    str(p, kOfxParamPropChoiceOption, "Auto");
    str(p, kOfxParamPropChoiceOption, "Green", 1);
    str(p, kOfxParamPropChoiceOption, "Blue", 2);
    str(p, kOfxParamPropHint, "Auto picks green or blue from the input frame.");
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeChoice, "despillMethod", "Despill method");
    str(p, kOfxParamPropChoiceOption, "Average");
    str(p, kOfxParamPropChoiceOption, "Max (gentle)", 1);
    str(p, kOfxParamPropChoiceOption, "Min (strong)", 2);
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeBoolean, "lowMemory", "Low GPU memory");
    str(p, kOfxParamPropHint, "Offload model stages to the CPU between phases. Slower; only needed when the GPU runs out of memory.");
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeChoice, "temporal", "Temporal context");
    str(p, kOfxParamPropChoiceOption, "Off");
    str(p, kOfxParamPropChoiceOption, "3 frames", 1);
    str(p, kOfxParamPropChoiceOption, "5 frames", 2);
    str(p, kOfxParamPropChoiceOption, "9 frames", 3);
    str(p, kOfxParamPropHint, "Gives the model neighbouring frames for steadier mattes. Each output frame costs roughly as many model frames as the window size (3, 5 or 9 times slower than Off) and more GPU memory. Off keys every frame alone.");
    integer(p, kOfxParamPropDefault, 0);
    p = define(kOfxParamTypeString, "socket", "Engine socket");
    str(p, kOfxParamPropDefault, defaultSocket().c_str());
    integer(p, kOfxParamPropAnimates, 0);
    p = define(kOfxParamTypePushButton, "refresh", "Refresh / retry engine");
    integer(p, kOfxParamPropEvaluateOnChange, 1);
    p = define(kOfxParamTypePage, "controls", "CorridorKey");
    int index = 0;
    for (const char* name : {"output", "colour", "despill", "despillColour", "despillMethod", "resolution", "temporal", "lowMemory", "socket", "refresh"}) str(p, kOfxParamPropPageChild, name, index++);
    return kOfxStatOK;
}
OfxStatus create(OfxImageEffectHandle effect) {
    auto inst = std::make_unique<Instance>(); inst->effect = effect;
    check(effects->clipGetHandle(effect, "Source", &inst->source, nullptr));
    check(effects->clipGetHandle(effect, "Output", &inst->output, nullptr));
    OfxParamSetHandle set; check(effects->getParamSet(effect, &set));
    check(params->paramGetHandle(set, "output", &inst->mode, nullptr));
    check(params->paramGetHandle(set, "colour", &inst->colour, nullptr));
    check(params->paramGetHandle(set, "despill", &inst->despill, nullptr));
    check(params->paramGetHandle(set, "socket", &inst->socket, nullptr));
    check(params->paramGetHandle(set, "resolution", &inst->resolution, nullptr));
    check(params->paramGetHandle(set, "despillColour", &inst->despillColour, nullptr));
    check(params->paramGetHandle(set, "despillMethod", &inst->despillMethod, nullptr));
    check(params->paramGetHandle(set, "lowMemory", &inst->lowMemory, nullptr));
    check(params->paramGetHandle(set, "temporal", &inst->temporal, nullptr));
    OfxPropertySetHandle p; check(effects->getPropertySet(effect, &p));
    check(props->propSetPointer(p, kOfxPropInstanceData, 0, inst.get())); inst.release();
    return kOfxStatOK;
}
OfxStatus entry(const char* action, const void* handle, OfxPropertySetHandle in, OfxPropertySetHandle out) {
    auto effect = (OfxImageEffectHandle)handle;
    try {
        if (!std::strcmp(action, kOfxActionLoad)) {
            props = (OfxPropertySuiteV1*)host->fetchSuite(host->host, kOfxPropertySuite, 1);
            effects = (OfxImageEffectSuiteV1*)host->fetchSuite(host->host, kOfxImageEffectSuite, 1);
            params = (OfxParameterSuiteV1*)host->fetchSuite(host->host, kOfxParameterSuite, 1);
            messages = (OfxMessageSuiteV2*)host->fetchSuite(host->host, kOfxMessageSuite, 2);
            return props && effects && params ? kOfxStatOK : kOfxStatErrMissingHostFeature;
        }
        if (!std::strcmp(action, kOfxActionUnload)) return kOfxStatOK;
        if (!std::strcmp(action, kOfxActionDescribe)) return describe(effect);
        if (!std::strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeContext(effect);
        if (!std::strcmp(action, kOfxActionCreateInstance)) return create(effect);
        if (!std::strcmp(action, kOfxActionDestroyInstance)) {
            delete instance(effect);
            OfxPropertySetHandle p; check(effects->getPropertySet(effect, &p));
            check(props->propSetPointer(p, kOfxPropInstanceData, 0, nullptr));
            return kOfxStatOK;
        }
        if (!std::strcmp(action, kOfxImageEffectActionRender)) return render(effect, in);
        if (!std::strcmp(action, kOfxImageEffectActionGetFramesNeeded)) {
            auto& inst = *instance(effect);
            double time = 0; check(props->propGetDouble(in, kOfxPropTime, 0, &time));
            const int radius = temporalRadius(inst, time);
            double first = time - radius, last = time + radius, a = 0, b = 0;
            if (radius && sourceRange(inst, a, b)) { first = std::max(first, a); last = std::min(last, b); }
            // Never ask for less than the current frame, even if it lies outside the reported range.
            first = std::min(first, time); last = std::max(last, time);
            check(props->propSetDouble(out, "OfxImageClipPropFrameRange_Source", 0, first));
            check(props->propSetDouble(out, "OfxImageClipPropFrameRange_Source", 1, last));
            return kOfxStatOK;
        }
        if (!std::strcmp(action, kOfxImageEffectActionGetClipPreferences)) {
            str(out, kOfxImageEffectPropPreMultiplication, kOfxImagePreMultiplied); return kOfxStatOK;
        }
        if (!std::strcmp(action, kOfxActionInstanceChanged)) {
            if (getstr(in, kOfxPropName) == "refresh") {
                auto* inst = instance(effect); std::lock_guard<std::mutex> lock(inst->mutex);
                inst->previous.clear(); inst->result.clear(); inst->havePrevious = false;
                inst->previousFrames = 1; inst->previousCentre = 0;
            }
            return kOfxStatReplyDefault;
        }
        return kOfxStatReplyDefault;
    // The host discards renders it aborted, so reporting success here is safe.
    } catch (const Cancelled&) { return kOfxStatOK; }
      catch (const std::bad_alloc&) { return kOfxStatErrMemory; }
      catch (const std::exception& error) {
        std::fprintf(stderr, "CorridorKey %s: %s\n", action, error.what());
        if (messages && effect && !std::strcmp(action, kOfxImageEffectActionRender))
            messages->setPersistentMessage(effect, kOfxMessageError, "corridorkey-engine", "%s", error.what());
        return kOfxStatFailed;
    } catch (...) { return kOfxStatFailed; }
}
void setHost(OfxHost* h) { host = h; }
// Keep this identifier stable: saved Resolve effects refer to it, including
// on macOS where the plugin is packaged in a platform-specific bundle.
OfxPlugin plugin{kOfxImageEffectPluginApi, 1, "org.corridorkey.community.linux", 0, 1, setHost, entry};
} // namespace

extern "C" __attribute__((visibility("default"))) int OfxGetNumberOfPlugins() { return 1; }
extern "C" __attribute__((visibility("default"))) OfxPlugin* OfxGetPlugin(int n) { return n == 0 ? &plugin : nullptr; }
