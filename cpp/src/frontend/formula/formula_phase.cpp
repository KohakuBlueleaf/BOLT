#include "formula_phase.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "bolt/core/squares.hpp"
#include "bolt/material/medium.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // The solid angle of the part of the unit disc that the concentric map takes from the
            // rectangle [a1, a2] x [b1, b2] of the square [-1, 1]^2, in CLOSED FORM. In the sector
            // |b| < a the map is r = a, phi = (pi / 4) b / a, so an element of the square is an
            // element (pi / 4) da db of the disc and the lifted hemisphere's element is that over the
            // height sqrt(1 - a^2): for each a the rectangle's extent L(a) of b inside the sector
            // (piecewise linear in a, its kinks at |b1| and |b2|) gives
            //   (pi / 4) integral L(a) / sqrt(1 - a^2) da = (pi / 4) (c0 asin a - c1 sqrt(1 - a^2))
            // on each piece L = c0 + c1 a. The other three sectors are this one turned.
            Real sector_solid_angle(Real a1, Real a2, Real b1, Real b2) {
                const Real lo = std::max<Real>(a1, 0.0), hi = std::min<Real>(a2, 1.0);
                if (!(hi > lo)) {
                    return 0.0;
                }
                std::vector<Real> cuts = {lo, hi};
                for (const Real c : {b1, b2, Real(-b1), Real(-b2)}) {
                    if (c > lo && c < hi) {
                        cuts.push_back(c);
                    }
                }
                std::sort(cuts.begin(), cuts.end());
                const auto extent = [&](Real a) {
                    return std::max<Real>(0.0, std::min(b2, a) - std::max(b1, -a));
                };
                const auto height = [](Real a) { return std::sqrt(std::max<Real>(0.0, 1.0 - a * a)); };
                Real sum = 0.0;
                for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
                    const Real x0 = cuts[k], x1 = cuts[k + 1];
                    if (!(x1 > x0)) {
                        continue;
                    }
                    const Real l0 = extent(x0), l1 = extent(x1);
                    const Real c1 = (l1 - l0) / (x1 - x0), c0 = l0 - c1 * x0;
                    sum += c0 * (std::asin(std::min<Real>(x1, 1.0)) - std::asin(std::min<Real>(x0, 1.0))) -
                           c1 * (height(x1) - height(x0));
                }
                return Real(0.25 * PI * sum);
            }

            Real rectangle_solid_angle(Real a1, Real a2, Real b1, Real b2) {
                return sector_solid_angle(a1, a2, b1, b2) + sector_solid_angle(-a2, -a1, b1, b2) +
                       sector_solid_angle(b1, b2, a1, a2) + sector_solid_angle(-b2, -b1, a1, a2);
            }

        }  // namespace

        SphereSquares::SphereSquares(int K, int m) : K_(K), m_(m) {
            const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
            const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
            direction_.resize(static_cast<std::size_t>(2 * K * K));
            weight_.resize(direction_.size());
            solid_angle_.assign(direction_.size(), 0.0);
            for (int hemisphere = 0; hemisphere < 2; ++hemisphere) {
                const Frame& frame = hemisphere == 0 ? up : down;
                for (int k = 0; k < K * K; ++k) {
                    const int bin = hemisphere * K * K + k;
                    const int iu = k % K, iv = k / K;
                    for (int b = 0; b < m; ++b) {
                        for (int a = 0; a < m; ++a) {
                            // The sample's direction is the centre of the sub-square of the square;
                            // its weight is the sub-square's own solid angle (exact: the sub-squares
                            // of a square add to the square's, the squares of a hemisphere to 2 pi,
                            // with no singular 1 / cos sampled at the horizon).
                            const Vec2 sq{Real((iu + (a + 0.5) / m) / K), Real((iv + (b + 0.5) / m) / K)};
                            const Vec3 w = square_direction(frame, sq);
                            const Real a1 = Real(2.0 * (iu + static_cast<Real>(a) / m) / K - 1.0),
                                       a2 = Real(2.0 * (iu + (a + 1.0) / m) / K - 1.0),
                                       b1 = Real(2.0 * (iv + static_cast<Real>(b) / m) / K - 1.0),
                                       b2 = Real(2.0 * (iv + (b + 1.0) / m) / K - 1.0);
                            const Real weight = rectangle_solid_angle(a1, a2, b1, b2);
                            direction_[static_cast<std::size_t>(bin)].push_back(w);
                            weight_[static_cast<std::size_t>(bin)].push_back(weight);
                            solid_angle_[static_cast<std::size_t>(bin)] += weight;
                        }
                    }
                }
            }
        }

        int SphereSquares::bin_of(Vec3 w) const {
            static const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
            static const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
            return w.z >= 0.0 ? face_square_of(up, w, K_) : K_ * K_ + face_square_of(down, w, K_);
        }

        std::vector<std::vector<Real>> SphereSquares::scatter_matrix(Real g) const {
            const std::size_t n = direction_.size();
            std::vector<std::vector<Real>> F(n, std::vector<Real>(n, 0.0));
            for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t s = 0; s < direction_[k].size(); ++s) {
                    const Vec3 travel = -1.0 * direction_[k][s];
                    const Real share = weight_[k][s] / solid_angle_[k];
                    for (std::size_t kp = 0; kp < n; ++kp) {
                        Real sum = 0.0;
                        for (std::size_t t = 0; t < direction_[kp].size(); ++t) {
                            sum += weight_[kp][t] * phase(dot(travel, direction_[kp][t]), g);
                        }
                        F[kp][k] += share * sum;
                    }
                }
            }
            // A scattering neither makes nor loses light: every column sums to one exactly (the
            // squares' quadrature of the phase function is not exact near a square's horizon).
            for (std::size_t k = 0; k < n; ++k) {
                Real column = 0.0;
                for (std::size_t kp = 0; kp < n; ++kp) {
                    column += F[kp][k];
                }
                if (column > 0.0) {
                    for (std::size_t kp = 0; kp < n; ++kp) {
                        F[kp][k] /= column;
                    }
                }
            }
            return F;
        }

        std::vector<Real> SphereSquares::leaving_shares(Vec3 d, Real g) const {
            std::vector<Real> out(direction_.size(), 0.0);
            for (std::size_t k = 0; k < direction_.size(); ++k) {
                for (std::size_t t = 0; t < direction_[k].size(); ++t) {
                    out[k] += weight_[k][t] * phase(dot(d, direction_[k][t]), g);
                }
            }
            // The shares of one scattering sum to one exactly (as scatter_matrix's columns).
            Real total = 0.0;
            for (const Real v : out) {
                total += v;
            }
            if (total > 0.0) {
                for (Real& v : out) {
                    v /= total;
                }
            }
            return out;
        }

        std::vector<Real> SphereSquares::arriving_phase(Vec3 toward, Real g) const {
            std::vector<Real> out(direction_.size(), 0.0);
            for (std::size_t k = 0; k < direction_.size(); ++k) {
                for (std::size_t t = 0; t < direction_[k].size(); ++t) {
                    out[k] += weight_[k][t] * phase(dot(-1.0 * direction_[k][t], toward), g);
                }
                out[k] /= solid_angle_[k];
            }
            return out;
        }

    }  // namespace detail

}  // namespace bolt
