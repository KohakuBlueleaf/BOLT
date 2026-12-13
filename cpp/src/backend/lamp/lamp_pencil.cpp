#include "bolt/backend/lamp/lamp_pencil.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // The lattices of `p` offset by the description's fractions of half a cell and given the
        // border row and column.
        Pencil shifted(Pencil p, const PencilDescription& d) {
            // An offset leaves the cells at one edge of the face out unless the border row and column
            // hold them: a shift brings its border.
            const bool border = d.border || d.shift_a != 0.0 || d.shift_b != 0.0;
            for (PencilView& v : p.views) {
                v.border = border;
                if (border) {
                    v.width += 1;
                    v.height += 1;
                }
                v.shift_a = d.shift_a * v.half_a();
                v.shift_b = d.shift_b * v.half_b();
            }
            return p;
        }

        Pencil unshifted_pencil(const PencilDescription& d) {
            switch (d.shape) {
                case PencilDescription::Shape::SPHERE:
                    // The cube's six faces.
                    return cube_pencil(d.origin, d.size);
                case PencilDescription::Shape::HEMISPHERE:
                    // One whole face of the cube about the axis and four half faces.
                    return hemisphere_pencil(d.origin, d.axis, d.size);
                case PencilDescription::Shape::CONE:
                    if (!(d.cone_angle > 0.0 && d.cone_angle < 0.5 * PI)) {
                        throw std::invalid_argument("pencil: a cone's angle is below pi / 2");
                    }
                    return spot_pencil(d.origin, d.axis, d.cone_angle, d.size);
                case PencilDescription::Shape::PARALLEL:
                    if (!(d.radius > 0.0)) {
                        throw std::invalid_argument("pencil: a parallel pencil needs the sphere");
                    }
                    // A circular aperture has no preferred transverse axis. Stagger
                    // successive intercepts of aligned strips (transport_binding.md).
                    Pencil pencil = directional_pencil(d.axis, d.centre, d.radius, d.size);
                    const Real slope = (std::sqrt(Real(5)) - 1) / 2;
                    const Real c = 1 / std::sqrt(1 + slope * slope);
                    const Real s = c * slope;
                    for (PencilView& v : pencil.views) {
                        const Vec3 x = v.ax, y = v.ay;
                        v.ax = c * x + s * y;
                        v.ay = c * y - s * x;
                    }
                    return pencil;
            }
            return {};
        }

    }  // namespace

    Pencil make_pencil(const PencilDescription& d) {
        if (d.size < 1) {
            throw std::invalid_argument("pencil: the lattice size is 1 or more");
        }
        return shifted(unshifted_pencil(d), d);
    }

    namespace {

        // The integral of sqrt(1 - t^2) from 0 to x, |x| <= 1.
        Real half_chord_integral(Real x) {
            return 0.5 * (x * std::sqrt(std::max<Real>(0.0, 1.0 - x * x)) + std::asin(x));
        }

        // The area of the rectangle [x0, x1] x [y0, y1] inside the unit disc: the integral over
        // x of the overlap of [y0, y1] with [-s, s], s = sqrt(1 - x^2), split where s crosses
        // |y0| and |y1| so that each piece is one of s, y0, y1 (exact to rounding).
        Real disc_overlap(Real x0, Real x1, Real y0, Real y1) {
            x0 = std::max<Real>(x0, -1.0);
            x1 = std::min<Real>(x1, 1.0);
            if (!(x1 > x0)) {
                return 0.0;
            }
            std::vector<Real> cuts{x0, x1};
            for (const Real y : {y0, y1}) {
                if (std::abs(y) < 1.0) {
                    const Real x = std::sqrt(1.0 - y * y);
                    for (const Real c : {-x, x}) {
                        if (c > x0 && c < x1) {
                            cuts.push_back(c);
                        }
                    }
                }
            }
            std::sort(cuts.begin(), cuts.end());
            Real area = 0.0;
            for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
                const Real a = cuts[i], b = cuts[i + 1];
                const Real mid = 0.5 * (a + b);
                const Real s = std::sqrt(std::max<Real>(0.0, 1.0 - mid * mid));
                const Real chord = half_chord_integral(b) - half_chord_integral(a);
                const bool upper_is_curve = s<y1, lower_is_curve = -s> y0;
                const Real upper = std::min(y1, s), lower = std::max(y0, -s);
                if (!(upper > lower)) {
                    continue;
                }
                area += (upper_is_curve ? chord : y1 * (b - a)) - (lower_is_curve ? -chord : y0 * (b - a));
            }
            return area;
        }

    }  // namespace

    Colour pencil_point_power(const PencilDescription& d, const PencilView& view, int i, int j) {
        if (view.keep && !(*view.keep)[static_cast<std::size_t>(j) * static_cast<std::size_t>(view.width) +
                                       static_cast<std::size_t>(i)]) {
            return Colour{};
        }
        if (d.shape == PencilDescription::Shape::PARALLEL) {
            // The lines of the disc of the scene's sphere carry the light: the lattice cell's
            // area inside the disc (lattice coordinates, the disc their unit disc).
            const Real a = view.coord_a(static_cast<Real>(i)), b = view.coord_b(static_cast<Real>(j));
            const Real da = view.half_a(), db = view.half_b();
            const Real overlap = disc_overlap(a - da, a + da, b - db, b + db);
            return (length(view.ax) * length(view.ay) * overlap) * d.strength;
        }
        Real scale = view.measure(i, j);
        if (d.shape == PencilDescription::Shape::HEMISPHERE) {
            const Real cosine = dot(view.direction(i, j), d.axis);
            if (!(cosine > 0.0)) {
                return Colour{};
            }
            scale *= d.law ? d.law(cosine) : cosine;
        } else if (d.law) {
            scale *= d.law(dot(view.direction(i, j), d.axis));
        }
        return scale * d.strength;
    }

    PencilDescription describe_pencil(const SourcePencil& s, int size) {
        PencilDescription d;
        d.shape = s.shape == SourcePencil::Shape::SPHERE       ? PencilDescription::Shape::SPHERE
                  : s.shape == SourcePencil::Shape::CONE       ? PencilDescription::Shape::CONE
                  : s.shape == SourcePencil::Shape::HEMISPHERE ? PencilDescription::Shape::HEMISPHERE
                                                               : PencilDescription::Shape::PARALLEL;
        d.origin = s.origin;
        d.axis = s.axis;
        d.cone_angle = s.cone_angle;
        d.law = s.law;
        d.strength = s.strength;
        d.centre = s.centre;
        d.radius = s.radius;
        d.size = size;
        d.power = s.power;
        return d;
    }

    Colour pencil_power_scale(const PencilDescription& d, const Pencil& pencil) {
        Colour sum{};
        for (const PencilView& v : pencil.views) {
            for (int j = 0; j < v.height; ++j) {
                for (int i = 0; i < v.width; ++i) {
                    const Colour p = pencil_point_power(d, v, i, j);
                    sum = sum + p;
                }
            }
        }
        const auto channel = [](Real declared, Real held) {
            return declared > 0.0 && held > 0.0 ? declared / held : Real(1.0);
        };
        return {channel(d.power.x, sum.x), channel(d.power.y, sum.y), channel(d.power.z, sum.z)};
    }

    int pencil_size(const SourcePencil& s, Real points) {
        // A sphere's cube has six whole faces, a hemisphere's one whole and four half faces (three
        // faces' worth of lattice points).
        const Real views = s.shape == SourcePencil::Shape::SPHERE       ? 6.0
                           : s.shape == SourcePencil::Shape::HEMISPHERE ? 3.0
                                                                        : 1.0;
        const Real lit = s.shape == SourcePencil::Shape::PARALLEL ? 0.25 * PI : 1.0;
        return std::max(1, static_cast<int>(std::ceil(std::sqrt(points / (views * lit)))));
    }

}  // namespace bolt
