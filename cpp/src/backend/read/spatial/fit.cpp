#include "fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

#include "bolt/core/numerics.hpp"

namespace bolt {
    namespace spatial_detail {
        using Triple = std::array<Accum, 3>;
        using Matrix = std::array<Triple, 3>;
        constexpr int NODE_CAP = 300000;
        constexpr int INDEX_LIMIT = 10000000;
        constexpr int SWEEPS = 12;

        struct Node {
            Accum mass = 0;
            Triple centre{}, mean{}, limit{1, 1, 1};
            Matrix covariance{}, moment{}, gradient{};

            void add(Accum m, const Triple& x, Colour value) {
                mass += m;
                for (int i = 0; i < 3; ++i) {
                    centre[i] += m * x[i];
                    mean[i] += m * value[i];
                    for (int j = 0; j < 3; ++j) {
                        covariance[i][j] += m * x[i] * x[j];
                        moment[i][j] += m * x[i] * value[j];
                    }
                }
            }

            void solve(const Numerics& cfg, FitWork& work) {
                ++work.nodes;
                work.operations += 61;  // Six means, 18 centred moments and the relative cutoff.
                for (int i = 0; i < 3; ++i) {
                    centre[i] /= mass;
                    mean[i] /= mass;
                }
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        covariance[i][j] = covariance[i][j] / mass - centre[i] * centre[j];
                        moment[i][j] = moment[i][j] / mass - centre[i] * mean[j];
                    }
                }
                Matrix axes{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
                for (int sweep = 0; sweep < SWEEPS; ++sweep) {
                    bool changed = false;
                    for (int a = 0; a < 2; ++a) {
                        for (int b = a + 1; b < 3; ++b) {
                            if (std::abs(covariance[a][b]) < cfg.spatial_jacobi_round) {
                                continue;
                            }
                            changed = true;
                            ++work.rotations;
                            work.operations += 58;  // Scalar arithmetic, excluding transcendental functions.
                            const Accum angle =
                                Accum(0.5) * std::atan2(2 * covariance[a][b], covariance[a][a] - covariance[b][b]);
                            const Accum c = std::cos(angle), s = std::sin(angle);
                            const auto rotate = [c, s](Accum& u, Accum& v) {
                                const Accum first = c * u + s * v;
                                v = c * v - s * u;
                                u = first;
                            };
                            for (int i = 0; i < 3; ++i) {
                                rotate(covariance[i][a], covariance[i][b]);
                                rotate(axes[i][a], axes[i][b]);
                            }
                            for (int i = 0; i < 3; ++i) {
                                rotate(covariance[a][i], covariance[b][i]);
                            }
                        }
                    }
                    if (!changed) {
                        break;
                    }
                }
                // A surface need not span three dimensions. Invert only the supported directions.
                const Accum largest = std::max({covariance[0][0], covariance[1][1], covariance[2][2]});
                const Accum floor = std::max<Accum>(cfg.spatial_variance_floor, cfg.spatial_relative_floor * largest);
                for (int k = 0; k < 3; ++k) {
                    if (covariance[k][k] <= floor) {
                        continue;
                    }
                    for (int j = 0; j < 3; ++j) {
                        work.operations += 15;
                        Accum projection = 0;
                        for (int i = 0; i < 3; ++i) {
                            projection += axes[i][k] * moment[i][j];
                        }
                        for (int i = 0; i < 3; ++i) {
                            gradient[i][j] += projection * axes[i][k] / covariance[k][k];
                        }
                    }
                }
            }

            Accum delta(const Triple& x, int channel) const {
                Accum d = 0;
                for (int i = 0; i < 3; ++i) {
                    d += (x[i] - centre[i]) * gradient[i][channel];
                }
                return d;
            }
        };

        struct Grid {
            int low[3]{}, size[3]{};
            std::vector<Node> nodes;

            bool prepare(std::span<const FitSample> samples, FitWork& work) {
                int high[3]{};
                for (int j = 0; j < 3; ++j) {
                    low[j] = INDEX_LIMIT;
                    high[j] = -INDEX_LIMIT;
                }
                for (const auto& sample : samples) {
                    if (!(sample.mass > 0) || !std::isfinite(sample.mass)) {
                        return false;
                    }
                    for (int j = 0; j < 3; ++j) {
                        const Accum p = sample.position[j];
                        if (!std::isfinite(p) || std::abs(p) > INDEX_LIMIT || !std::isfinite(sample.value[j]) ||
                            sample.value[j] < 0) {
                            return false;
                        }
                        const int b = static_cast<int>(std::floor(p + Accum(0.5)));
                        ++work.operations;
                        low[j] = std::min(low[j], b);
                        high[j] = std::max(high[j], b);
                    }
                }
                int count = 1;
                for (int j = 0; j < 3; ++j) {
                    size[j] = high[j] - low[j] + 3;
                    if (size[j] > NODE_CAP / count) {
                        return false;
                    }
                    count *= size[j];
                }
                nodes.resize(count);
                return true;
            }

            template <class Visit> void visit(Vec3 point, FitWork& work, Visit visit_node) {
                apply(*this, point, work, visit_node);
            }
            template <class Visit> void visit(Vec3 point, FitWork& work, Visit visit_node) const {
                apply(*this, point, work, visit_node);
            }
            template <class G, class Visit> static void apply(G& grid, Vec3 point, FitWork& work, Visit visit_node) {
                const auto& low = grid.low;
                const auto& size = grid.size;
                // Three axis setups at 13 each and two products per tensor weight.
                work.operations += 93;
                int base[3];
                Triple x;
                Matrix w;
                for (int j = 0; j < 3; ++j) {
                    const Accum p = point[j];
                    const int b = static_cast<int>(std::floor(p + Accum(0.5)));
                    const Accum d = p - b;
                    base[j] = b - low[j];
                    x[j] = d + 1;
                    w[j] = {0.5 * (0.5 - d) * (0.5 - d), 0.75 - d * d, 0.5 * (0.5 + d) * (0.5 + d)};
                }
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        for (int k = 0; k < 3; ++k) {
                            const Accum weight = w[0][i] * w[1][j] * w[2][k];
                            if (weight == 0) {
                                continue;
                            }
                            if (base[0] + i < 0 || base[1] + j < 0 || base[2] + k < 0 || base[0] + i >= size[0] ||
                                base[1] + j >= size[1] || base[2] + k >= size[2])
                                continue;
                            const int index = ((base[0] + i) * size[1] + base[1] + j) * size[2] + base[2] + k;
                            visit_node(grid.nodes[index], Triple{x[0] - i, x[1] - j, x[2] - k}, weight);
                        }
                    }
                }
            }
        };

        // Both surface quadrature and stochastic samples use the same fit.
        // The lattice determines incidence only. For a warped surface the linear
        // polynomial is expressed in physical coordinates, not lattice coordinates.
        template <class Position>
        bool fit_nodes(Grid& grid, std::span<const FitSample> samples, FitWork& work, Position position) {
            const auto& cfg = numerics();
            for (const auto& sample : samples) {
                grid.visit(sample.position, work, [&](Node& node, const Triple& offset, Accum weight) {
                    ++work.links;
                    work.operations += 71;
                    node.add(sample.mass * weight, position(&sample - samples.data(), offset), sample.value);
                });
            }
            for (auto& node : grid.nodes) {
                if (!std::isfinite(node.mass))
                    return false;
                if (node.mass > 0)
                    node.solve(cfg, work);
            }
            const Accum safety = 1 - static_cast<Accum>(cfg.spatial_slope_round);
            for (const auto& sample : samples) {
                grid.visit(sample.position, work, [&](Node& node, const Triple& offset, Accum) {
                    work.operations += 30;
                    const auto x = position(&sample - samples.data(), offset);
                    for (int j = 0; j < 3; ++j) {
                        const Accum d = node.delta(x, j);
                        if (d < -node.mean[j]) {
                            node.limit[j] = std::min(node.limit[j], safety * node.mean[j] / -d);
                            work.operations += 2;
                        }
                    }
                });
            }
            return true;
        }
    }  // namespace spatial_detail
    using namespace spatial_detail;

    bool fit_spatial(std::span<FitSample> samples, FitWork& work) {
        if (samples.empty()) {
            return false;
        }
        Grid grid;
        std::vector<Colour> output;
        try {
            if (!grid.prepare(samples, work)) {
                return false;
            }
            output.resize(samples.size());
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (!fit_nodes(grid, samples, work, [](std::size_t, const Triple& offset) { return offset; })) {
            return false;
        }
        for (std::size_t i = 0; i < samples.size(); ++i) {
            Triple value{};
            grid.visit(samples[i].position, work, [&](const Node& node, const Triple& x, Accum weight) {
                work.operations += 42;  // As above, plus 12 to limit and blend.
                for (int j = 0; j < 3; ++j) {
                    value[j] += weight * (node.mean[j] + node.limit[j] * node.delta(x, j));
                }
            });
            for (Accum v : value) {
                if (!(v >= 0 && v <= std::numeric_limits<Real>::max())) {
                    return false;
                }
            }
            output[i] = {static_cast<Real>(value[0]), static_cast<Real>(value[1]), static_cast<Real>(value[2])};
        }
        for (std::size_t i = 0; i < samples.size(); ++i) {
            samples[i].value = output[i];
        }
        return true;
    }
}  // namespace bolt
#include "project.inc"
