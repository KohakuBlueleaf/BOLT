#include "bolt/frontend/empty/environment_map.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // The luminance that chooses a pixel: positive weights, so a pixel with any
        // radiance in any channel has a positive probability.
        Real luminance(Colour c) {
            return Real(0.2126) * c.x + Real(0.7152) * c.y + Real(0.0722) * c.z;
        }

        // The index of the cumulative interval [cdf[k], cdf[k + 1]) that holds t, among
        // the n intervals of cdf (n + 1 values), skipping intervals of no width; the
        // place of t inside it is *rest.
        int pick(const Real* cdf, int n, Real t, Real* rest) {
            const Real* hit = std::upper_bound(cdf, cdf + n + 1, t);
            int k = static_cast<int>(hit - cdf) - 1;
            k = std::clamp(k, 0, n - 1);
            // A last interval of no width (rounding of the sum): the nearest below.
            while (k > 0 && !(cdf[k + 1] > cdf[k])) {
                --k;
            }
            const Real width = cdf[k + 1] - cdf[k];
            *rest = width > 0.0 ? std::clamp<Real>((t - cdf[k]) / width, 0.0, 1.0)
                    : 0.0;
            return k;
        }

    }  // namespace

    EnvironmentMap::EnvironmentMap(int width, int height, std::vector<Real> rgb)
        : width_(width), height_(height) {
        if (width < 1 || height < 1 ||
            rgb.size() != static_cast<std::size_t>(3) * width * height) {
            throw std::invalid_argument(
                "environment map: width and height are counts of 1 or more and the "
                "array holds 3 values a pixel");
        }
        pixel_.resize(static_cast<std::size_t>(width) * height);
        for (std::size_t p = 0; p < pixel_.size(); ++p) {
            pixel_[p] = {rgb[3 * p], rgb[3 * p + 1], rgb[3 * p + 2]};
            if (!(pixel_[p].x >= 0.0 && pixel_[p].y >= 0.0 && pixel_[p].z >= 0.0)) {
                throw std::invalid_argument("environment map: a radiance below 0");
            }
        }
        row_weight_.assign(static_cast<std::size_t>(height), 0.0);
        column_cdf_.assign(static_cast<std::size_t>(height) * (width + 1), 0.0);
        for (int j = 0; j < height; ++j) {
            Real sum = 0.0;
            Real* cdf = &column_cdf_[static_cast<std::size_t>(j) * (width + 1)];
            for (int i = 0; i < width; ++i) {
                const Colour c = pixel_[static_cast<std::size_t>(j) * width + i];
                sum += luminance(c);
                cdf[i + 1] = sum;
                integral_ = integral_ + pixel_solid_angle(j) * c;
            }
            for (int i = 1; i <= width; ++i) {
                cdf[i] = sum > 0.0 ? cdf[i] / sum : Real(0.0);
            }
            row_weight_[static_cast<std::size_t>(j)] = sum * pixel_solid_angle(j);
            luminance_integral_ += row_weight_[static_cast<std::size_t>(j)];
        }
        row_cdf_.assign(static_cast<std::size_t>(height) + 1, 0.0);
        Real run = 0.0;
        for (int j = 0; j < height; ++j) {
            run += row_weight_[static_cast<std::size_t>(j)];
            row_cdf_[static_cast<std::size_t>(j) + 1] = run;
        }
        for (int j = 1; j <= height; ++j) {
            row_cdf_[static_cast<std::size_t>(j)] =
                run > 0.0 ? row_cdf_[static_cast<std::size_t>(j)] / run : Real(0.0);
        }
    }

    Real EnvironmentMap::pixel_solid_angle(int row) const {
        const Real a = std::cos(PI * row / height_), b = std::cos(PI * (row
                + 1) / height_);
        return (2.0 * PI / width_) * (a - b);
    }

    Colour EnvironmentMap::radiance(Vec3 d) const {
        const Real theta = std::acos(std::clamp<Real>(d.y, -1.0, 1.0));
        Real phi = std::atan2(d.z, d.x);
        if (phi < 0.0) {
            phi += 2.0 * PI;
        }
        const int j = interval_of(theta / PI, height_);
        const int i = interval_of(phi / (2.0 * PI), width_);
        return pixel_[static_cast<std::size_t>(j) * width_ + i];
    }

    Real EnvironmentMap::density(Vec3 d) const {
        return luminance_integral_ > 0.0
                   ? luminance(radiance(d)) / luminance_integral_
                   : Real(0.0);
    }

    EnvironmentMap::Draw EnvironmentMap::draw(Vec2 u) const {
        Draw out;
        if (!(luminance_integral_ > 0.0)) {
            return out;
        }
        Real r1 = 0.0, r2 = 0.0;
        const int j = pick(row_cdf_.data(), height_, u.x, &r1);
        const int i = pick(&column_cdf_[static_cast<std::size_t>(j) * (width_ + 1)],
                           width_, u.y, &r2);
        const Real top = std::cos(PI * j / height_), bottom = std::cos(PI * (j
                + 1) / height_);
        const Real cos_theta = top - r1 * (top - bottom);
        const Real sin_theta = std::sqrt(std::max<Real>(0.0, 1.0 - cos_theta
                * cos_theta));
        const Real phi = 2.0 * PI * (i + r2) / width_;
        out.direction = {sin_theta * std::cos(phi), cos_theta, sin_theta * std::sin(
                phi)};
        out.radiance = pixel_[static_cast<std::size_t>(j) * width_ + i];
        out.density = luminance(out.radiance) / luminance_integral_;
        return out;
    }

}  // namespace bolt
