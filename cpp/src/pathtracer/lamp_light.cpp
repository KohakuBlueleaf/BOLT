#include "bolt/pathtracer/lamp_light.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"
#include "bolt/scene/lamp_rules.hpp"

namespace bolt {

    namespace {

        Real sum3(Colour c) {
            return c.x + c.y + c.z;
        }

        // Two unit axes across the unit vector n.
        void axes_across(Vec3 n, Vec3* a, Vec3* b) {
            const Vec3 h = std::abs(n.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            *a = normalize(h - dot(h, n) * n);
            *b = cross(n, *a);
        }

        // The direction at the cosine c from the unit axis n, turned by phi about it.
        Vec3 about(Vec3 n, Real c, Real phi) {
            Vec3 a, b;
            axes_across(n, &a, &b);
            const Real s = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
            return normalize((s * std::cos(phi)) * a + (s * std::sin(phi)) * b + c * n);
        }

        // glTF's law of a spot at the cosine c to its axis (1.3).
        Real spot_law(const SpotLamp& l, Real c) {
            const Real ci = std::cos(l.inner_angle), co = std::cos(l.outer_angle);
            if (c >= ci) {
                return 1.0;
            }
            if (!(ci > co)) {
                return 0.0;
            }
            const Real s = std::clamp<Real>((c - co) / (ci - co), 0.0, 1.0);
            return s * s;
        }

        // The solid angle of a directional lamp's disc.
        Real cap(const DirectionalLamp& l) {
            return 2.0 * PI * (1.0 - std::cos(l.half_angle));
        }

    }  // namespace

    LampLight::LampLight(const Scene& scene) : scene_(scene) {
        validate_lamps(scene);
        points_ = static_cast<int>(scene.points.size());
        spots_ = static_cast<int>(scene.spots.size());
        directionals_ = static_cast<int>(scene.directionals.size());
        sky_ = !scene.sky.empty();
        if (sky_) {
            const int w = scene.sky.width, h = scene.sky.height;
            Real total = 0.0;
            for (int j = 0; j < h; ++j) {
                const Real omega = (2.0 * PI / w) * (std::cos(PI * j / h) - std::cos(PI * (j + 1) / h));
                for (int i = 0; i < w; ++i) {
                    total += sum3(sky_colour(j * w + i)) * omega;
                    sky_cdf_.push_back(total);
                }
            }
        }
    }

    Colour LampLight::sky_colour(int pixel) const {
        const std::size_t k = 3 * static_cast<std::size_t>(pixel);
        return {scene_.sky.rgb[k], scene_.sky.rgb[k + 1], scene_.sky.rgb[k + 2]};
    }

    int LampLight::sky_pixel(Vec3 d) const {
        const int w = scene_.sky.width, h = scene_.sky.height;
        const Real theta = std::acos(std::clamp<Real>(d.y, -1.0, 1.0));
        Real phi = std::atan2(d.z, d.x);
        if (phi < 0.0) {
            phi += 2.0 * PI;
        }
        const int j = std::clamp(static_cast<int>(theta / PI * h), 0, h - 1);
        const int i = std::clamp(static_cast<int>(phi / (2.0 * PI) * w), 0, w - 1);
        return j * w + i;
    }

    Vec3 LampLight::sky_draw(Vec2 u, int* pixel) const {
        const int w = scene_.sky.width, h = scene_.sky.height;
        const Real x = u.x * sky_cdf_.back();
        const int p = std::min(
            static_cast<int>(std::upper_bound(sky_cdf_.begin(), sky_cdf_.end(), x) - sky_cdf_.begin()), w * h - 1);
        const Real below = p > 0 ? sky_cdf_[static_cast<std::size_t>(p - 1)] : Real(0.0);
        const Real width = sky_cdf_[static_cast<std::size_t>(p)] - below;
        // The place inside the pixel: the rest of u.x along the azimuth, u.y along the cosine.
        const Real a = width > 0.0 ? std::clamp<Real>((x - below) / width, 0.0, 1.0) : Real(0.5);
        const int j = p / w, i = p % w;
        const Real c0 = std::cos(PI * j / h), c1 = std::cos(PI * (j + 1) / h);
        const Real c = c0 + u.y * (c1 - c0), s = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
        const Real phi = 2.0 * PI * (i + a) / w;
        *pixel = p;
        return normalize(Vec3{s * std::cos(phi), c, s * std::sin(phi)});
    }

    bool LampLight::delta(int l) const {
        if (l < points_ + spots_) {
            return true;
        }
        if (l < points_ + spots_ + directionals_) {
            return !(scene_.directionals[static_cast<std::size_t>(l - points_ - spots_)].half_angle > 0.0);
        }
        return false;
    }

    LampDraw LampLight::toward(int l, Vec3 x, Vec2 u) const {
        LampDraw out;
        if (l < points_ + spots_) {
            const bool point = l < points_;
            const Vec3 place = point ? scene_.points[static_cast<std::size_t>(l)].position
                                     : scene_.spots[static_cast<std::size_t>(l - points_)].position;
            const Real r = length(place - x);
            if (!(r > 0.0)) {
                return out;
            }
            out.direction = (1.0 / r) * (place - x);
            out.distance = r;
            if (point) {
                out.value = (1.0 / (r * r)) * scene_.points[static_cast<std::size_t>(l)].intensity;
            } else {
                const SpotLamp& s = scene_.spots[static_cast<std::size_t>(l - points_)];
                out.value = (spot_law(s, -dot(s.axis, out.direction)) / (r * r)) * s.intensity;
            }
            return out;
        }
        if (l < points_ + spots_ + directionals_) {
            const DirectionalLamp& d = scene_.directionals[static_cast<std::size_t>(l - points_ - spots_)];
            if (!(d.half_angle > 0.0)) {
                out.direction = -1.0 * d.direction;
                out.value = d.irradiance;
                return out;
            }
            // Uniform in the cap: the radiance E / Omega over the density 1 / Omega.
            out.direction = about(-1.0 * d.direction, 1.0 - u.x * (1.0 - std::cos(d.half_angle)), 2.0 * PI * u.y);
            out.value = d.irradiance;
            out.pdf = 1.0 / cap(d);
            return out;
        }
        int p = 0;
        out.direction = sky_draw(u, &p);
        const Colour c = sky_colour(p);
        const Real q = sum3(c) / sky_cdf_.back();
        if (q > 0.0) {
            out.value = (1.0 / q) * c;
            out.pdf = q;
        }
        return out;
    }

    Real LampLight::pdf(int l, Vec3 d) const {
        if (l < points_ + spots_) {
            return 0.0;
        }
        if (l < points_ + spots_ + directionals_) {
            const DirectionalLamp& s = scene_.directionals[static_cast<std::size_t>(l - points_ - spots_)];
            return s.half_angle > 0.0 && -dot(d, s.direction) >= std::cos(s.half_angle) ? 1.0 / cap(s) : Real(0.0);
        }
        return sum3(sky_colour(sky_pixel(d))) / sky_cdf_.back();
    }

    Colour LampLight::radiance(int l, Vec3 d) const {
        if (l < points_ + spots_) {
            return {};
        }
        if (l < points_ + spots_ + directionals_) {
            const DirectionalLamp& s = scene_.directionals[static_cast<std::size_t>(l - points_ - spots_)];
            return s.half_angle > 0.0 && -dot(d, s.direction) >= std::cos(s.half_angle) ? (1.0 / cap(s)) * s.irradiance
                                                                                        : Colour{};
        }
        return sky_colour(sky_pixel(d));
    }

    Real LampLight::inner_power(int k) const {
        if (k < points_) {
            return 4.0 * sum3(scene_.points[static_cast<std::size_t>(k)].intensity);
        }
        const SpotLamp& s = scene_.spots[static_cast<std::size_t>(k - points_)];
        const Real ci = std::cos(s.inner_angle), co = std::cos(s.outer_angle);
        return 2.0 * ((1.0 - ci) + (ci - co) / 3.0) * sum3(s.intensity);
    }

    Vec3 LampLight::inner_position(int k) const {
        return k < points_ ? scene_.points[static_cast<std::size_t>(k)].position
                           : scene_.spots[static_cast<std::size_t>(k - points_)].position;
    }

    Colour LampLight::inner_colour(int k) const {
        return k < points_ ? scene_.points[static_cast<std::size_t>(k)].intensity
                           : scene_.spots[static_cast<std::size_t>(k - points_)].intensity;
    }

    Vec3 LampLight::inner_direction(int k, Vec2 u) const {
        if (k < points_) {
            const Real c = 1.0 - 2.0 * u.x, s = std::sqrt(std::max<Real>(0.0, 1.0 - c * c)), phi = 2.0 * PI * u.y;
            return {s * std::cos(phi), s * std::sin(phi), c};
        }
        // The spot: the core (the law 1) and the ramp (the law s^2, s linear in the cosine) by
        // their shares of the law's integral over the cosine, 1 - cos i and (cos i - cos o) / 3.
        const SpotLamp& l = scene_.spots[static_cast<std::size_t>(k - points_)];
        const Real ci = std::cos(l.inner_angle), co = std::cos(l.outer_angle);
        const Real core = 1.0 - ci, ramp = (ci - co) / 3.0;
        const Real x = u.x * (core + ramp);
        const Real c = x < core ? 1.0 - x : co + std::cbrt((x - core) / ramp) * (ci - co);
        return about(l.axis, c, 2.0 * PI * u.y);
    }

    Real LampLight::outer_power(int k) const {
        return k < directionals_ ? sum3(scene_.directionals[static_cast<std::size_t>(k)].irradiance) : sky_cdf_.back();
    }

    Vec3 LampLight::outer_direction(int k, Vec2 u, Colour* colour) const {
        if (k < directionals_) {
            const DirectionalLamp& d = scene_.directionals[static_cast<std::size_t>(k)];
            *colour = d.irradiance;
            if (!(d.half_angle > 0.0)) {
                return d.direction;
            }
            return -1.0 * about(-1.0 * d.direction, 1.0 - u.x * (1.0 - std::cos(d.half_angle)), 2.0 * PI * u.y);
        }
        int p = 0;
        const Vec3 look = sky_draw(u, &p);
        *colour = sky_colour(p);
        return -1.0 * look;
    }

}  // namespace bolt
