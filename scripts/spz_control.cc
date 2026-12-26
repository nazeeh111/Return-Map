// Optional bridge for the upstream Niantic SPZ CPU codec. Build separately.
// Each little-endian input record is one 22-byte Return Map SPLAT. Keep the
// observation and conflict counts in a lossless side stream in the Python driver.
#include "load-spz.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr float kSH0 = 0.28209479177387814f;
constexpr size_t kStride = 22;
float read_float(const uint8_t *src) {
    float x;
    std::memcpy(&x, src, sizeof(float));
    return x;
}
void put_float(uint8_t *dst, float x) {
    std::memcpy(dst, &x, sizeof(float));
}
uint8_t byte(float x) {
    return static_cast<uint8_t>(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f));
}
}  // namespace

extern "C" size_t encode_page(const uint8_t *src, size_t n, uint8_t *out, size_t capacity) {
    try {
        if (!src || !out || !n || n > 262144) return 0;
        spz::GaussianCloud page;
        page.numPoints = static_cast<int>(n);
        page.positions.resize(3*n);
        page.rotations.resize(4*n);
        page.scales.resize(3*n);
        page.alphas.resize(n);
        page.colors.resize(3*n);
        for (size_t i=0; i<n; ++i) {
            const auto *p = src + kStride*i;
            float radius = read_float(p+16);
            if (!std::isfinite(radius) || radius <= 0) return 0;
            for (size_t j=0; j<3; ++j) {
                float position = read_float(p+4*j);
                if (!std::isfinite(position) || std::abs(position) >= 2047.99f) return 0;
                page.positions[3*i+j] = position;
                page.scales[3*i+j] = std::log(radius);
                page.colors[3*i+j] = (p[12+j]/255.0f-0.5f)/kSH0;
            }
            page.rotations[4*i+3] = 1;
            float a = std::clamp(p[15]/255.0f, 1e-6f, 1.0f-1e-6f);
            page.alphas[i] = std::log(a/(1-a));
        }
        spz::PackOptions settings;
        settings.from = spz::CoordinateSystem::RDF;
        std::vector<uint8_t> blob;
        if (!spz::saveSpz(page, settings, &blob) || blob.size() > capacity) return 0;
        std::memcpy(out, blob.data(), blob.size());
        return blob.size();
    } catch (...) {
        return 0;
    }
}

extern "C" size_t decode_page(const uint8_t *src, size_t bytes, uint8_t *out, size_t n) {
    try {
        if (!src || !out || !n || n > 262144 || bytes > n*32+4096) return 0;
        spz::UnpackOptions settings;
        settings.to = spz::CoordinateSystem::RDF;
        auto page = spz::loadSpz(std::vector<uint8_t>(src,src+bytes), settings);
        if (page.numPoints != static_cast<int>(n) || page.positions.size() != 3*n ||
            page.scales.size() != 3*n || page.alphas.size() != n || page.colors.size() != 3*n)
            return 0;
        for (size_t i=0; i<n; ++i) {
            auto *p = out + kStride*i;
            for (size_t j=0; j<3; ++j) {
                put_float(p+4*j, page.positions[3*i+j]);
                p[12+j] = byte(0.5f + page.colors[3*i+j]*kSH0);
            }
            p[15] = byte(1 / (1 + std::exp(-page.alphas[i])));
            put_float(p+16, std::exp(page.scales[3*i]));
        }
        return n;
    } catch (...) {
        return 0;
    }
}
