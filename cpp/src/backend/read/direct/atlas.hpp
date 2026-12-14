#pragma once
#include "visibility.hpp"
#include "../../empty/coverage.hpp"
#include "bolt/core/colour.hpp"
#include "bolt/core/squares.hpp"

#include <algorithm>
#include <array>
#include <map>

namespace bolt::observation {
    using Field = std::vector<Colour>;
    using Gradients = std::vector<std::array<Colour, 4>>;
    struct Packet { int out, entry; Colour flux; };

    inline bool valid(Colour c) {
        for (int k = 0; k < 3; ++k) if (!(std::isfinite(c[k]) && c[k] >= 0)) return false;
        return true;
    }

    // A hat number identifies geometry, not a shared light value. Each receiving
    // piece owns its load, mass matrix and coefficients, including on seams.
    class Atlas {
        static constexpr int n = HatSpace::n;
        struct Node { int id; Colour value{}; Real mass = 0; };
        struct Sample {
            std::array<int, 3> node;
            std::array<Real, 3> basis;
            Real weight;
            Vec2 st;
        };
        struct Chart {
            std::vector<Node> nodes;
            bool rejected = false;
            int local(int id) const {
                auto it = std::lower_bound(nodes.begin(), nodes.end(), id,
                                           [](const Node& v, int key) { return v.id < key; });
                return it == nodes.end() || it->id != id ? -1 : int(it - nodes.begin());
            }
        };
        std::vector<HatSpace> spaces;
        std::vector<Chart> charts;
        std::vector<int> owner;

        // Use the same paired cut and split assignment as the transport table.
        // Integrate phi_i phi_j by the symmetric degree-two triangle rule.
        // Interpolate barycentrics directly: rounding a point back into face
        // coordinates first can create negative weights on a one-ulp cut.
        bool sample(size_t p, const ConvexSet& domain, std::vector<Sample>& points) {
            using receiver_cover::Vertex;
            auto& chart = charts[p];
            const auto& space = spaces[owner[p]];
            EmptyTable::Cover work;
            std::map<int, Real> mass;
            auto integrate = [&](const auto& ids, const Vertex& a, const Vertex& b, const Vertex& c, Real twice) {
                const Real weight = twice / 6;
                for (const auto* m : {&a, &b, &c}) {
                    Sample q{ids, {}, weight, m->delta + (Real(1)/6) *
                             ((a.delta-m->delta) + (b.delta-m->delta) + (c.delta-m->delta))};
                    for (int j = 0; j < 3; ++j) {
                        q.basis[j] = (a.phi[j] + b.phi[j] + c.phi[j] + 3*m->phi[j]) / 6;
                        mass[ids[j]] += weight * q.basis[j];
                    }
                    points.push_back(q);
                    cost.sample_weights += 3;
                }
            };
            for (const auto& poly : domain) {
                Real twice = 0;
                if (!receiver_cover::fans(space, poly, poly, {}, work, twice, integrate)) return false;
            }
            cost.polygon_tests += work.polygon_tests;
            cost.clipped_triangles += work.clips;
            chart.nodes.reserve(mass.size());
            for (auto [id, area] : mass) {
                if (!(area > 0 && std::isfinite(area))) return false;
                chart.nodes.push_back({id, {}, area});
            }
            for (auto& q : points) for (int& id : q.node) {
                id = chart.local(id);
                if (id < 0) return false;
            }
            return !points.empty();
        }

    public:
        ObservationBuild cost;
        size_t accepted = 0, terms = 0, unmatched = 0, common_pairs = 0;

        bool build(const Interface& f, const EmptyTable& table, const Field& mean, const std::vector<Packet>& rays,
                   const Field& field, const Gradients& gradient, const Field& common, size_t budget) {
            const auto& g = table.G;
            const size_t pieces = f.pieces.size();
            if (table.cover.size() != pieces || mean.size() != pieces || common.size() != pieces ||
                field.size() != g.vals.size()) return false;
            const Real tol = sizeof(Real) == 8 ? Real(1e-8) : Real(1e-4);
            owner.assign(pieces, -1);
            spaces = HatSpace::build_spaces(f, owner, &cost.polygon_tests);
            charts.resize(pieces);
            size_t bytes = owner.capacity()*sizeof(int) + charts.capacity()*sizeof(Chart) + spaces.capacity()*sizeof(HatSpace);
            for (const auto& space : spaces) {
                bytes += space.splits.capacity() * sizeof(HatSpace::Split);
                for (const auto& s : space.splits) {
                    bytes += s.regions.capacity() * sizeof(ConvexSet);
                    for (const auto& set : s.regions) {
                        bytes += set.capacity() * sizeof(Polygon);
                        for (const auto& poly : set) {
                            bytes += poly.capacity() * sizeof(Vec2);
                            cost.region_vertices += poly.size();
                        }
                    }
                }
            }
            if (bytes > budget) return false;
            std::vector<size_t> offset{0};
            std::vector<std::vector<Sample>> points(pieces);
            std::vector<Real> scale(pieces);
            for (size_t i = 0; i < pieces; ++i) {
                const auto& cv = table.cover[i];
                size_t last = offset.back();
                while (last < g.vals.size() && f.entry_piece(g.cols[last]) == int(i)) ++last;
                if (cv.invalid || last - offset.back() != cv.end.size() || cv.fraction.size() != 5*cv.node.size()) return false;
                offset.push_back(last);
                terms += cv.node.size();
                const auto& p = f.pieces[i];
                if (f.parts[p.part].shared) continue;
                if (owner[i] < 0 || !(p.area > 0)) return false;
                scale[i] = area(p.polygons) / (PI * p.area);
                auto& c = charts[i];
                c.rejected = !sample(i, p.polygons, points[i]);
                bytes += c.nodes.capacity() * sizeof(Node);
                cost.nodes += c.nodes.size();
                if (bytes > budget) return false;
            }
            if (offset.back() != g.vals.size()) return false;
            Field deposited(pieces), removed(g.vals.size());
            auto add = [&](int p, int local, Colour value) {
                auto& node = charts[p].nodes.at(local);
                node.value = node.value + value;
                deposited[p] = deposited[p] + value;
            };

            // The visible constant subfield retains the solved pair total. The
            // projected solid angle determines only its conditional distribution.
            Sight sight(f, cost);
            std::vector<Real> weights;
            for (size_t i = 0; i < pieces; ++i) {
                if (owner[i] < 0 || !length(common[i]) || sight.vertices(int(i)).size() != 4 ||
                    f.pieces[i].polygons.size() != 1) continue;
                std::array<Vec3,4> corners;
                std::copy_n(sight.vertices(int(i)).begin(), 4, corners.begin());
                std::map<int, std::vector<size_t>> groups;
                for (size_t j = offset[i]; j < offset[i+1]; ++j) groups[f.entry_piece(g.rows[j])].push_back(j);
                for (const auto& [r,edges] : groups) {
                    if (owner[r] < 0 || charts[r].rejected || !sight.clear(int(i), r)) continue;
                    Colour mass{};
                    bool ok = true;
                    for (auto j : edges) {
                        ++cost.transfers;
                        auto v = g.vals[j] * common[i];
                        if (!valid(v) || !valid(field[j] - v)) { ok = false; break; }
                        mass = mass + v;
                    }
                    if (!ok || !valid(mass) || !length(mass)) continue;
                    const auto& piece = f.pieces[r];
                    auto plane = f.plane(piece.cell, piece.face);
                    const auto& samples = points[r];
                    Real integral = 0;
                    weights.clear();
                    try {
                        for (const auto& q : samples) {
                            Real w = q.weight * projected(corners, plane.point(q.st), sight.normal(r), cost);
                            if (!(w > 0 && std::isfinite(w))) { ok = false; break; }
                            integral += w;
                            weights.push_back(w);
                        }
                    } catch (const std::domain_error&) { ok = false; }
                    if (!ok || !(integral > 0 && std::isfinite(integral))) continue;
                    cost.transfers += edges.size();
                    for (auto j : edges) removed[j] = g.vals[j] * common[i];
                    Real share = 0;
                    for (size_t k = 0; k < samples.size(); ++k) {
                        const auto& q = samples[k];
                        for (int m = 0; m < 3; ++m) if (q.basis[m] != 0) {
                            Real a = q.basis[m] * (weights[k] / integral);
                            share += a;
                            ++cost.sample_weights;
                            add(r, q.node[m], (scale[r] * a) * mass);
                        }
                    }
                    if (!(std::abs(share - 1) < tol)) return false;
                    ++common_pairs;
                }
            }

            // Packets already include transport. Use their ordered OUT/IN
            // edge for shape only; never multiply their flux by G again.
            std::map<std::pair<int,int>, Colour> pending;
            Colour total{}, used{}, missing{};
            for (const auto& h : rays) {
                auto& v = pending[{h.out,h.entry}];
                v = v + h.flux;
                total = total + h.flux;
            }
            for (size_t i = 0; i < pieces; ++i) {
                const auto& cv = table.cover[i];
                size_t k = 0;
                for (size_t j = offset[i]; j < offset[i+1]; ++j) {
                    const int recv = f.entry_piece(g.rows[j]);
                    if (owner[i] < 0 || owner[recv] < 0) return false;
                    auto it = pending.find({g.cols[j], g.rows[j]});
                    Colour packet{};
                    if (it != pending.end()) {
                        packet = it->second;
                        used = used + packet;
                        pending.erase(it);
                    }
                    const Colour transfer = field[j] - removed[j] + packet;
                    Colour integrated{};
                    const int end = cv.end[j-offset[i]];
                    if (end <= 0 || size_t(end) <= k || size_t(end) > cv.node.size()) return false;
                    for (; k < size_t(end); ++k) {
                        const int node = cv.node[k];
                        if (node >= 0 || node < -spaces[owner[recv]].count) return false;
                        cost.cover_products += 5;
                        auto amount = cv.fraction[5*k] * transfer;
                        for (int d = 0; d < 4; ++d)
                            amount = amount + (g.vals[j] * cv.fraction[5*k+1+d]) * gradient.at(g.cols[j])[d];
                        integrated = integrated + amount;
                        if (!valid(amount)) return false;
                        if (!charts[recv].rejected && (amount.x || amount.y || amount.z)) {
                            const int local = charts[recv].local(-1-node);
                            if (local < 0) { charts[recv].rejected = true; continue; }
                            ++cost.cover_products;
                            add(recv, local, scale[recv] * amount);
                        }
                    }
                    if (!(length(integrated - transfer) <= tol * (1 + length(field[j] + packet)))) return false;
                }
                if (k != cv.node.size()) return false;
            }
            // A packet with no sampled edge stays on its own receiver.
            unmatched = pending.size();
            for (const auto& [pair, v] : pending) {
                const int p = f.entry_piece(pair.second);
                if (owner[p] < 0) return false;
                missing = missing + v;
                if (charts[p].rejected) continue;
                for (const auto& q : points[p]) {
                    for (int m = 0; m < 3; ++m) if (q.basis[m] != 0) {
                        ++cost.sample_weights;
                        add(p, q.node[m], (q.weight * q.basis[m] / (PI * f.pieces[p].area)) * v);
                    }
                }
            }
            if (!(length(total - (used + missing)) <= tol * (1 + length(total)))) return false;
            for (size_t p = 0; p < pieces; ++p) if (owner[p] >= 0) {
                auto& c = charts[p];
                const Real a = area(f.pieces[p].polygons);
                const Colour target = a * mean[p];
                if (c.rejected || !valid(target) || !valid(deposited[p]) || !std::isfinite(length(target)) ||
                    !(length(deposited[p] - target) <= tol * length(target))) {
                    c.rejected = true;
                    continue;
                }
                Colour integral{};
                Real sum = 0;
                // A load is the integral against one nonnegative hat, not a
                // point constraint. Its conditional mean is load / mass. The
                // hats sum to one, so the reconstructed integral is exactly
                // the sum of loads. No inverse Gram sharpening or seam gain.
                for (auto& node : c.nodes) {
                    node.value = {node.value.x / node.mass, node.value.y / node.mass, node.value.z / node.mass};
                    if (!valid(node.value)) c.rejected = true;
                    ++cost.node_sums;
                    integral = integral + node.mass * node.value;
                    sum += node.mass;
                }
                if (!valid(integral) || !std::isfinite(sum) || !(length(integral - target) <= tol * length(target)) ||
                    !(std::abs(sum - a) <= tol * sum)) c.rejected = true;
                if (!c.rejected) ++accepted;
            }
            return accepted != 0;
        }

        bool query(int piece, Vec2 st, Colour& value, ObservationQuery& work) const {
            const int id = owner.at(piece);
            const auto& chart = charts.at(piece);
            if (id < 0 || chart.rejected || chart.nodes.empty()) return false;
            const int x = std::clamp(int(n*st.x),0,n-1), y = std::clamp(int(n*st.y),0,n-1);
            const Real dx = n*st.x - x, dy = n*st.y - y;
            const Real diagonal = (1 - dx) - dy;
            const int upper = diagonal < 0, s = upper ? -1 : 1;
            const int base = x + upper + (y + upper)*(n+1);
            const int ids[] = {base, base+s, base+s*(n+1)};
            const Real basis[] = {s*diagonal, s*(dx-upper), s*(dy-upper)};
            Colour v{};
            for (int j = 0; j < 3; ++j) if (basis[j] != 0) {
                if (basis[j] < 0) return false;
                const int index = spaces[id].locate(ids[j], st, &work.polygon_tests);
                const int local = chart.local(index);
                if (local < 0) return false;
                ++work.node_reads;
                ++work.products;
                v = v + basis[j] * chart.nodes[local].value;
            }
            value = v;
            return valid(v);
        }
    };
}  // namespace bolt::observation
