#include <omp.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "surface_event.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"

// The fine reference of a lobe's budget (docs/implementation.md 13.6, "THE BUDGET of a lobe"): the integral
// of the law's own response over the directions, made by a graded midpoint quadrature that knows nothing of
// the tables the budgets are looked up from.

namespace bolt {

    namespace detail {

        namespace {

            using Colours = std::vector<Colour>;

            // The integral over one side of the surface (sign +1 above, -1 below) of f(wi) |cos| dwi, f a colour
            // each: the polar angle graded about `centre` (the mirror or the refracted direction) with the scale
            // `a_theta`, the azimuth graded about pi (the mirror direction's azimuth) with the scale `a_phi`
            // (the law is symmetric about the plane of wo: half of it, twice), n and n / 2 midpoints.
            Colour integrate(const std::function<Colour(Vec3)>& f, int sign, Real centre, Real a_theta, Real a_phi,
                             int n) {
                const Real half_pi = 0.5 * PI;
                struct Node {
                    Real angle, weight;
                };
                const auto grade = [](Real a, Real lo, Real hi, Real middle, int count) {
                    std::vector<Node> nodes;
                    for (int side = 0; side < 2; ++side) {
                        const Real range = side == 0 ? hi - middle : middle - lo;
                        if (!(range > 0.0)) {
                            continue;
                        }
                        const Real top = std::asinh(range / a);
                        for (int i = 0; i < count; ++i) {
                            const Real x = (i + 0.5) / count;
                            const Real offset = a * std::sinh(x * top);
                            nodes.push_back(
                                {side == 0 ? middle + offset : middle - offset, a * std::cosh(x * top) * top / count});
                        }
                    }
                    return nodes;
                };
                const std::vector<Node> thetas = grade(a_theta, 0.0, half_pi, centre, n);
                const std::vector<Node> phis = grade(a_phi, 0.0, PI, PI, std::max(1, n / 2));
                double sum[3] = {0.0, 0.0, 0.0};
#pragma omp parallel
                {
                    double mine[3] = {0.0, 0.0, 0.0};
#pragma omp for schedule(dynamic, 4)
                    for (int a = 0; a < static_cast<int>(thetas.size()); ++a) {
                        const Real th = thetas[static_cast<std::size_t>(a)].angle;
                        const Real st = std::sin(th), ct = std::cos(th);
                        for (const Node& ph : phis) {
                            const Colour v = f(Vec3{st * std::cos(ph.angle), st * std::sin(ph.angle), sign * ct});
                            const double w = thetas[static_cast<std::size_t>(a)].weight * 2.0 * ph.weight * st;
                            mine[0] += w * v.x;
                            mine[1] += w * v.y;
                            mine[2] += w * v.z;
                        }
                    }
#pragma omp critical
                    for (int k = 0; k < 3; ++k) {
                        sum[k] += mine[k];
                    }
                }
                return Colour{static_cast<Real>(sum[0]), static_cast<Real>(sum[1]), static_cast<Real>(sum[2])};
            }

        }  // namespace

        Colour surface_lobe_reference(const MetSurface& s, int i, int n) {
            const Colour none{-1.0, -1.0, -1.0};
            const LineLayout& L = s.layout;
            if ((L.straight && i == L.straight_index) || n <= 0) {
                return none;
            }
            const Vec3 wo_world = -1.0 * s.along;
            const Real cos_o = dot(wo_world, s.law.m);
            if (!(cos_o > 0.0)) {
                return Colour{};
            }
            const Frame side{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
            const Vec3 wo{std::sqrt(std::max<Real>(0.0, 1.0 - cos_o * cos_o)), 0.0, cos_o};
            const Real theta_o = std::acos(std::min<Real>(1.0, cos_o)), sin_o = wo.x;
            const Real alpha = std::max<Real>(s.material.roughness * s.material.roughness, 1e-4);
            const Coat coat = s.coat;
            const bool coated = L.coat;
            const Real alpha_c = coated ? std::max<Real>(coat.roughness * coat.roughness, 1e-4) : alpha;
            const Real narrow = std::min(alpha, alpha_c);
            const Real a_theta = 2.0 * narrow;
            const Real a_phi = sin_o > 0.01 ? std::min<Real>(PI, 4.0 * narrow / sin_o) : PI;
            Colour result{};
            if (coated && i == L.coat_index) {
                result = integrate([&](Vec3 wi) { return wi.z * coat_lobe(coat, side, wo, wi).f; }, +1, theta_o,
                                   2.0 * alpha_c, sin_o > 0.01 ? std::min<Real>(PI, 4.0 * alpha_c / sin_o) : PI, n);
            } else if (s.kind == SurfaceKind::LAMBERT) {
                result = integrate(
                    [&](Vec3 wi) {
                        const Real att = coated ? coat_attenuation(coat, cos_o, wi.z) : Real(1.0);
                        return (att * wi.z / PI) * s.material.rho;
                    },
                    +1, theta_o, a_theta, a_phi, n);
            } else if (s.kind == SurfaceKind::ROUGH) {
                const bool field = i == L.n;
                const RoughPrepared law = rough_prepare(s.material, side, wo);
                result = integrate(
                    [&](Vec3 wi) {
                        const LawResponse r = rough_response(law, side, wo, wi);
                        const Real att = coated ? coat_attenuation(coat, cos_o, wi.z) : Real(1.0);
                        return (att * wi.z) * (field ? r.diffuse : r.reflected);
                    },
                    +1, theta_o, a_theta, a_phi, n);
            } else if (s.kind == SurfaceKind::FROSTED && i == 0) {
                const Real eta_o = s.back ? s.material.ior : Real(1.0), eta_t = s.back ? Real(1.0) : s.material.ior;
                const auto law = [&](Vec3 wi) {
                    const LawResponse r = rough_dielectric_response(s.material, side, s.back, wo, wi, s.radiance);
                    return std::abs(wi.z) * r.f;
                };
                const Real sin_t = std::min<Real>(1.0, eta_o / eta_t * sin_o);
                const Colour up = integrate(law, +1, theta_o, 2.0 * alpha, a_phi, n);
                const Colour down = integrate(law, -1, std::asin(sin_t), 2.0 * alpha,
                                              sin_t > 0.01 ? std::min<Real>(PI, 4.0 * alpha / sin_t) : PI, n);
                result = up + down;
                if (s.back) {
                    const Colour volume = volume_factor(s.material, s.inside_length);
                    result = Colour{result.x * volume.x, result.y * volume.y, result.z * volume.z};
                }
            } else {
                return none;
            }
            return s.cover * result;
        }

    }  // namespace detail

}  // namespace bolt
