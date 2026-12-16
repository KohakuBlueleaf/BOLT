// One surface projection per reader, independent of the camera lattice.
#include "transport.hpp"
#include "bolt/backend/solve/relation.hpp"
#include <map>
namespace bolt {
    struct Reader::SurfaceTable {
        struct Fit {
            Grid grid;
            Real pitch;
            SurfaceMetric metric;
            Triple physical(Vec3 p) const { return {Accum(p.x) / pitch, Accum(p.y) / pitch, Accum(p.z) / pitch}; }
            bool build(const SurfaceChart& chart, FitWork& work) {
                pitch = chart.pitch;
                metric = chart.metric;
                if (!(pitch > 0) || chart.points.empty())
                    return false;
                std::vector<FitSample> source;
                for (const auto& p : chart.points)
                    source.push_back({chart.map(p.position), p.area, p.irradiance});
                if (!grid.prepare(source, work))
                    return false;
                return fit_nodes(grid, source, work,
                                 [&](std::size_t i, const Triple&) { return physical(chart.points[i].position); });
            }
            bool value(Vec3 q, Colour& E, FitWork& work) const {
                Triple sum{};
                Accum mass = 0;
                const auto u = metric.lattice(q, pitch);
                const auto x = physical(q);
                for (int j = 0; j < 3; j++)
                    if (!(std::abs(u[j]) <= INDEX_LIMIT))
                        return false;
                grid.visit(u, work, [&](const Node& n, const Triple&, Accum w) {
                    if (!(n.mass > 0))
                        return;
                    mass += w;
                    work.operations += 43;
                    for (int c = 0; c < 3; c++)
                        sum[c] += w * std::max(Accum(0), n.mean[c] + n.limit[c] * n.delta(x, c));
                });
                if (!(mass > 0))
                    return false;
                E = {Real(sum[0] / mass), Real(sum[1] / mass), Real(sum[2] / mass)};
                return std::isfinite(E.x + E.y + E.z);
            }
        };
        std::map<std::pair<int, int>, Fit> charts;
        std::map<std::pair<int, int>, const Fit*> terms;
    };
    void Reader::prepare_surface() {
        auto table = std::make_shared<SurfaceTable>();
        FitWork work;
        long long bytes = 0, failed = 0;
        double error = 0;
        // At zero event sharing, on tagged rows, the incident relation on the
        // unscattered solution consists of direct lines and turned line chains.
        // Remove only the latter from the complement. Reflections of light that
        // has already entered a field response are NOT in this subtraction.
        flight_no_turns_ = false;
        long long projection_bytes = 0, projection_nodes = 0, projection_mac = 0;
        std::vector<Colour> tail, residual_landed;
        directional_.clear();
        if (split_flight() && in_.flight_relation && in_.flight_relation->tagged && in_.solution) {
            const auto& sol = *in_.solution;
            const auto n = size_t(in_.flight_relation->unknowns);
            if (n && sol.first_in.size() == n && sol.first_z.size() == n && sol.first_rel.size() == n &&
                sol.after_first.size() == n) {
                const auto& incident = sol.first_relation_input;
                if (incident.size() != n)
                    throw std::logic_error("Flight: incomplete incidence provenance");
                tail.resize(n);
                // Before response the relation sees the full first-flight IN.
                // The post-response product below still excludes external IN.
                auto incidence = sol.first_z;
                for (const auto& group : in_.scene->numbering.in_global)
                    for (int j : group)
                        incidence[j] = sol.first_in[j];
                const auto mac = apply_relation_incident(*in_.flight_relation, incidence, tail);
                // At a directional receiver the deposits are OUTGOING already.
                // First-source lamp and straight/turned relation terms are handled
                // by Dp and the line walk. Keep only G/H on the other inputs.
                // Reuse untouched rows of the solution. For affected rows recompute
                // on rest in the original summation order, never subtract two large
                // almost equal radiance sums. The zero test is exact.
                const auto& rel = *in_.flight_relation;
                const bool reusable = sol.relation_landed.size() == n;
                residual_landed = sol.relation_landed;
                residual_landed.resize(n);
                long landing_mac = 0;
                std::vector<unsigned char> touched(n);
                for (size_t j = 0; j < n; ++j)
                    touched[j] = incident[j].x != 0 || incident[j].y != 0 || incident[j].z != 0;
                for (int o = rel.entries; o < rel.unknowns; ++o) {
                    const int start = rel.col_start[o], end = rel.col_start[o + 1];
                    if (reusable && std::none_of(rel.col_in.begin() + start, rel.col_in.begin() + end,
                                                 [&](int j) { return touched[j]; }))
                        continue;
                    Colour sum{};
                    for (int k = start; k < end; ++k) {
                        const int j = rel.col_in[k];
                        const Colour v = sol.u[j] + sol.xu[j] - incident[j];
                        if (v.x != 0 || v.y != 0 || v.z != 0) {
                            sum = sum + rel.col_weight[k] * v;
                            ++landing_mac;
                        }
                    }
                    residual_landed[o] = sum;
                }
                build_stats_.row_entries += mac + landing_mac;
                std::printf("FLIGHT_DIRECTIONAL landed_mac=%ld\n", long(landing_mac));
                directional_.resize(carrier_.count());
                double net = 0;
                for (size_t j = 0; j < n; ++j) {
                    tail[j] = (tail[j] - sol.first_rel[j]) + sol.after_first[j];
                    net += tail[j].x + tail[j].y + tail[j].z;
                }
                // A zero sample sum alone does not exclude an unresolved caustic.
                flight_no_turns_ =
                    std::all_of(tail.begin(), tail.end(), [](Colour v) { return v.x == 0 && v.y == 0 && v.z == 0; });
                for (int c = 0; flight_no_turns_ && c < carrier_.count(); ++c) {
                    const auto& a = carrier_.cell(c).abilities;
                    flight_no_turns_ =
                        a.has(Ability::EMPTY) || (a.has(Ability::PASSES_UNCHANGED) && a.has(Ability::DIFFUSE_SUPPORT));
                }
                std::printf("FLIGHT_SPLIT relation_mac=%ld projected_sum=%.9g zero_cert=%d\n", mac, net,
                            int(flight_no_turns_));
            }
        }
        for (int c = 0; c < carrier_.count(); ++c) {
            const auto& ab = carrier_.cell(c).abilities;
            if (!ab.has(Ability::SURFACE_CUBATURE) || !ab.surface_cubature)
                continue;
            if (!in_.solution || size_t(c) >= in_.solution->products.size())
                continue;
            const auto& p = in_.solution->products.at(c);
            const bool complement = flight();
            if (complement && (!ab.has(Ability::FLIGHT_PARTITION) || size_t(c) >= in_.solution->flight_local.size() ||
                               !in_.solution->flight_local[c]))
                continue;
            const auto field = p.find(complement ? "scattered_arrival" : ARRIVAL_FIELD);
            const auto slopes = p.find(complement ? "scattered_slopes" : "slopes");
            if (field == p.end() || slopes == p.end() || field->second.empty() ||
                slopes->second.size() != 2 * field->second.size())
                continue;
            const std::vector<Colour> empty;
            const auto& mean = !complement && p.count("diffuse_exit_mean") ? p.at("diffuse_exit_mean") : empty;
            std::vector<Colour> base, grad;
            if (split_flight()) {
                const auto& priv = in_.scene->numbering.private_first.at(c);
                if (!ab.separate_tail || priv.size() != 1 || tail.empty() || size_t(priv.front()) > tail.size() ||
                    field->second.size() > tail.size() - size_t(priv.front()))
                    continue;
                base = field->second;
                ab.separate_tail(std::span<const Colour>(tail).subspan(priv.front(), base.size()), base, grad);
                if (ab.directional_landed) {
                    auto& d = directional_[c];
                    d.leaving = ab.directional_landed(
                        std::span<const Colour>(residual_landed).subspan(priv.front(), base.size()));
                    if (!d.leaving.empty()) {
                        d.arriving = base;
                        if (ab.project_directions) {
                            d.projection = ab.project_directions(base, d.leaving);
                            projection_bytes += d.projection.bytes;
                            projection_nodes += d.projection.nodes;
                            projection_mac += d.projection.products;
                        }
                    }
                }
            }
            for (const auto& chart : ab.surface_cubature(split_flight() ? base : field->second,
                                                         split_flight() ? grad : slopes->second, mean)) {
                SurfaceTable::Fit fit;
                if (!fit.build(chart, work)) {
                    ++failed;
                    continue;
                }
                if (std::getenv("AUDIT_CHART")) {
                    double gap[3]{}, sum[3]{};
                    FitWork extra;
                    for (const auto& pt : chart.points) {
                        Colour E{};
                        if (!fit.value(pt.position, E, extra))
                            throw std::logic_error("invalid cubature");
                        for (int j = 0; j < 3; j++) {
                            gap[j] += double(pt.area) * (E[j] - pt.irradiance[j]);
                            sum[j] += double(pt.area) * pt.irradiance[j];
                        }
                    }
                    for (int j = 0; j < 3; j++)
                        if (sum[j] > 0)
                            error = std::max(error, std::abs(gap[j]) / sum[j]);
                }
                bytes += fit.grid.nodes.size() * sizeof(Node);
                const auto& stored = table->charts.emplace(std::make_pair(c, chart.id), std::move(fit)).first->second;
                for (auto j : chart.arrivals)
                    table->terms.emplace(std::make_pair(c, j), &stored);
            }
        }
        std::printf("SURFACE charts=%zu rejected=%lld bytes_nodes=%lld fit_ops=%lld balance=%.10g\n",
                    table->charts.size(), failed, bytes, work.operations, std::getenv("AUDIT_CHART") ? error : -1.0);
        if (split_flight()) {
            std::printf("PROJECT_BUILD nodes=%lld bytes_payload=%lld mac=%lld\n", projection_nodes, projection_bytes,
                        projection_mac);
            build_stats_.row_entries += projection_mac;
        }
        build_stats_.spatial_nodes += work.nodes;
        build_stats_.spatial_links += work.links;
        build_stats_.spatial_rotations += work.rotations;
        build_stats_.spatial_operations += work.operations;
        surfaces_ = std::move(table);
    }
    Real Reader::surface_pitch(int c, int id) const {
        if (!surfaces_)
            return 0;
        auto it = surfaces_->charts.find({c, id});
        return it == surfaces_->charts.end() ? 0 : it->second.pitch;
    }
    bool Reader::surface_value(int cell, int j, Vec3 x, Colour& e, ReadStats& stats) const {
        if (!surfaces_)
            return false;
        auto it = surfaces_->terms.find({cell, j});
        if (it == surfaces_->terms.end())
            return false;
        FitWork work;
        bool ok = it->second->value(x, e, work);
        stats.spatial_operations += work.operations;
        if (!hybrid()) {
            ++stats.spatial_queries;
            if (ok)
                ++stats.spatial_field;
            else
                ++stats.spatial_rejected;
        }
        return ok;
    }
}  // namespace bolt
