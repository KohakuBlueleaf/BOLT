#include "bolt/backend/frame/predicted.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>

#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    namespace {

        // A piece's centroid (the polygons' areas as weights) and its extent along the two axes,
        // in lengths (the face's axes are orthogonal: (s |eu|, t |ev|)).
        struct PieceShape {
            Vec2 centre{};
            Vec2 extent{};
        };

        PieceShape shape_of(const EntryPiece& piece, Vec2 scale) {
            PieceShape out;
            Real total = 0.0;
            const Real big = std::numeric_limits<Real>::max();
            Vec2 lo{big, big}, hi{-big, -big};
            for (const Polygon& poly : piece.polygons) {
                if (poly.size() < 3) {
                    continue;
                }
                const Real a = area(poly);
                Vec2 c{};
                for (const Vec2& v : poly) {
                    c = c + (1.0 / static_cast<Real>(poly.size())) * Vec2{v.x * scale.x, v.y * scale.y};
                    lo = {std::min(lo.x, v.x * scale.x), std::min(lo.y, v.y * scale.y)};
                    hi = {std::max(hi.x, v.x * scale.x), std::max(hi.y, v.y * scale.y)};
                }
                out.centre = out.centre + a * c;
                total += a;
            }
            if (total > 0.0) {
                out.centre = (1.0 / total) * out.centre;
            }
            out.extent = {hi.x - lo.x, hi.y - lo.y};
            return out;
        }

        // The curvature of the radiance `radiance` (by local entry of one side) of one cell:
        // s by local entry in flux, and the number of axes (of four) without an estimate.
        void cell_curvature(const CellGeometry& geometry, const CellEntries& entries, bool in,
                            const std::vector<Colour>& radiance, std::vector<Colour>* s,
                            std::vector<int>* missing, std::vector<Colour>* s_position) {
            const int K = geometry.K;
            const std::vector<Real>& measure = in ? entries.in_measure : entries.out_measure;
            const std::vector<EntryGroup>& groups = in ? entries.in_group : entries.out_group;
            const std::size_t count = in ? entries.in_ref.size() : entries.out_ref.size();
            s->assign(count, Colour{});
            s_position->assign(count, Colour{});
            missing->assign(count, 0);
            std::vector<PieceShape> shapes(entries.pieces.size());
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const FaceGeometry& f = geometry.faces[static_cast<std::size_t>(entries.pieces[p].face)];
                shapes[p] = shape_of(entries.pieces[p], {length(f.eu), length(f.ev)});
            }
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryGroup& g = groups[p];
                if (g.count != K * K) {
                    continue;
                }
                // The neighbours along each axis: by the direction of the line of centres, the
                // longest shared edge on each side.
                int lo[2] = {-1, -1}, hi[2] = {-1, -1};
                Real lo_edge[2] = {0, 0}, hi_edge[2] = {0, 0};
                for (const EntryNeighbour& n : entries.neighbours[p]) {
                    const Vec2 d = shapes[static_cast<std::size_t>(n.piece)].centre - shapes[p].centre;
                    const int axis = std::fabs(d.x) >= std::fabs(d.y) ? 0 : 1;
                    const Real along = axis == 0 ? d.x : d.y;
                    int& slot = along < 0 ? lo[axis] : hi[axis];
                    Real& edge = along < 0 ? lo_edge[axis] : hi_edge[axis];
                    if (n.length > edge && groups[static_cast<std::size_t>(n.piece)].count == K * K) {
                        slot = n.piece;
                        edge = n.length;
                    }
                }
                for (int k = 0; k < K * K; ++k) {
                    const std::size_t e = static_cast<std::size_t>(g.first + k);
                    const Colour L = radiance[e];
                    Colour sum{};
                    int absent = 0;
                    for (int axis = 0; axis < 2; ++axis) {
                        if (lo[axis] < 0 || hi[axis] < 0) {
                            absent += 1;
                            continue;
                        }
                        const std::size_t a = static_cast<std::size_t>(
                            groups[static_cast<std::size_t>(lo[axis])].first + k);
                        const std::size_t b = static_cast<std::size_t>(
                            groups[static_cast<std::size_t>(hi[axis])].first + k);
                        const Vec2 dl = shapes[p].centre - shapes[static_cast<std::size_t>(lo[axis])].centre;
                        const Vec2 dh = shapes[static_cast<std::size_t>(hi[axis])].centre - shapes[p].centre;
                        const Real d_lo = std::fabs(axis == 0 ? dl.x : dl.y);
                        const Real d_hi = std::fabs(axis == 0 ? dh.x : dh.y);
                        const Real h = axis == 0 ? shapes[p].extent.x : shapes[p].extent.y;
                        if (!(d_lo > 0.0) || !(d_hi > 0.0)) {
                            absent += 1;
                            continue;
                        }
                        const Colour second =
                            (2.0 / (d_lo + d_hi)) *
                            ((1.0 / d_hi) * (radiance[b] - L) - (1.0 / d_lo) * (L - radiance[a]));
                        sum = sum + (h * h) * second;
                    }
                    const Colour by_position = sum;
                    // The direction axes: the squares (iu +- 1, iv) and (iu, iv +- 1) of the same
                    // piece, equal in the square coordinates: h^2 d2 L = L_lo - 2 L + L_hi.
                    const int iu = k % K, iv = k / K;
                    for (int axis = 0; axis < 2; ++axis) {
                        const int i = axis == 0 ? iu : iv;
                        if (i == 0 || i == K - 1) {
                            absent += 1;
                            continue;
                        }
                        const int step = axis == 0 ? 1 : K;
                        sum = sum + (radiance[e - static_cast<std::size_t>(step)] - 2.0 * L +
                                     radiance[e + static_cast<std::size_t>(step)]);
                    }
                    (*s)[e] = (measure[e] / 12.0) * sum;
                    (*s_position)[e] = (measure[e] / 12.0) * by_position;
                    (*missing)[e] = absent;
                }
            }
        }

    }  // namespace

    FieldSolution predicted_bias_view(const PredictedError& predicted) {
        FieldSolution view = predicted.solution;
        view.xu = predicted.solution.in_field;
        return view;
    }

    FieldSolution predicted_share_view(const PredictedError& predicted) {
        FieldSolution view;
        view.u = predicted.curvature;
        view.xu = predicted.curvature;
        view.in_field = predicted.curvature;
        view.products.resize(predicted.solution.products.size());
        return view;
    }

    Stage predicted_error_stage(const SolveOptions& options) {
        Stage stage;
        stage.name = "predicted error";
        stage.when = When::AFTER_LOOP;
        stage.needs = {product::SOLUTION, product::SCENE, product::OPERATORS};
        stage.makes = {product::PREDICTED_ERROR};
        stage.run = [options, name = stage.name](StageContext& ctx, StageCost& cost) {
            const FieldSolution& solution = ctx.products.get<FieldSolution>(product::SOLUTION);
            const EntryNumbering& num = ctx.scene.numbering;
            const std::size_t N = static_cast<std::size_t>(num.unknown_count);
            PredictedError out;
            out.curvature.assign(N, Colour{});
            out.no_estimate.assign(N, 0);
            out.private_missing_by_cell.assign(ctx.cells.size(), 0);
            std::vector<Colour> source(N), laid(N);
            for (std::size_t c = 0; c < ctx.cells.size(); ++c) {
                const UnifiedCell& cell = ctx.cells[c];
                if (cell.geometry.has_region()) {
                    const CellEntries& entries = ctx.scene.cell_entries[c];
                    for (int side = 0; side < 2; ++side) {
                        const bool in = side == 0;
                        const std::vector<int>& global = in ? num.in_global[c] : num.out_global[c];
                        std::vector<Colour> radiance(global.size());
                        const std::vector<Real>& measure = in ? entries.in_measure : entries.out_measure;
                        for (std::size_t l = 0; l < global.size(); ++l) {
                            const std::size_t g = static_cast<std::size_t>(global[l]);
                            radiance[l] = (1.0 / measure[l]) * (in ? solution.in_field[g] : solution.u[g]);
                        }
                        std::vector<Colour> s, s_position;
                        std::vector<int> missing;
                        cell_curvature(cell.geometry, entries, in, radiance, &s, &missing, &s_position);
                        for (std::size_t l = 0; l < global.size(); ++l) {
                            const std::size_t g = static_cast<std::size_t>(global[l]);
                            out.curvature[g] = s[l];
                            out.no_estimate[g] = missing[l] >= 4 ? 1 : 0;
                            (in ? out.in_entries : out.out_entries) += 1;
                            (in ? out.in_partial : out.out_partial) += missing[l] > 0 ? 1 : 0;
                            (in ? out.in_missing : out.out_missing) += missing[l] >= 4 ? 1 : 0;
                            out.s_sum += std::fabs(s[l].x) + std::fabs(s[l].y) + std::fabs(s[l].z);
                            if (in) {
                                const Colour d = s[l] - s_position[l];
                                out.s_position_sum += std::fabs(s_position[l].x) + std::fabs(s_position[l].y) +
                                                      std::fabs(s_position[l].z);
                                out.s_direction_sum += std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z);
                            }
                            if (in) {
                                laid[g] = s[l];
                            }
                        }
                    }
                }
                // The private unknowns.
                const auto products = c < solution.products.size() ? solution.products[c].find(NEIGHBOURS_PRODUCT)
                                                                   : std::map<std::string, std::vector<Colour>>::const_iterator{};
                const bool given = c < solution.products.size() && products != solution.products[c].end();
                std::vector<std::size_t> unknown;
                for (std::size_t set = 0; set < cell.field.sets.size(); ++set) {
                    for (int i = 0; i < cell.field.sets[set].count; ++i) {
                        unknown.push_back(static_cast<std::size_t>(num.private_first[c][set] + i));
                    }
                }
                for (std::size_t i = 0; i < unknown.size(); ++i) {
                    out.private_unknowns += 1;
                    // The cell's product `neighbours` (5.5): for private unknown i and axis a (of five)
                    // two places at 2 (5 i + a): {before, after, 0} and {spacing before, spacing after, 0},
                    // -1 and 0 where there is none.
                    bool known = false;
                    Colour sum{};
                    if (given) {
                        const std::vector<Colour>& nb = products->second;
                        const Colour u = solution.u[unknown[i]];
                        for (std::size_t axis = 0; axis < 5; ++axis) {
                            const std::size_t at = 2 * (5 * i + axis);
                            if (at + 1 >= nb.size()) {
                                break;
                            }
                            const long before = static_cast<long>(std::lround(nb[at].x)),
                                       after = static_cast<long>(std::lround(nb[at].y));
                            const Real d_before = nb[at + 1].x, d_after = nb[at + 1].y;
                            if (before < 0 || after < 0 || before >= static_cast<long>(unknown.size()) ||
                                after >= static_cast<long>(unknown.size()) || !(d_before > 0.0) ||
                                !(d_after > 0.0)) {
                                continue;
                            }
                            // h^2 times the second difference over the unequal spacings, h the mean spacing.
                            const Real h = 0.5 * (d_before + d_after);
                            const Colour second =
                                (2.0 / (d_before + d_after)) *
                                ((1.0 / d_after) * (solution.u[unknown[static_cast<std::size_t>(after)]] - u) -
                                 (1.0 / d_before) * (u - solution.u[unknown[static_cast<std::size_t>(before)]]));
                            sum = sum + (h * h) * second;
                            known = true;
                        }
                    }
                    if (known) {
                        source[unknown[i]] = (1.0 / 12.0) * sum;
                        out.curvature[unknown[i]] = source[unknown[i]];
                    } else {
                        out.no_estimate[unknown[i]] = 1;
                        out.private_missing += 1;
                        out.private_missing_by_cell[c] += 1;
                    }
                }
            }
            const EntryRelation* relation =
                ctx.products.has(product::KEPT_RELATION)
                    ? &ctx.products.get<EntryRelation>(product::KEPT_RELATION)
                    : nullptr;
            out.solution = solve(ctx.cells, ctx.ops, ctx.scene, source, laid, options, relation);
            for (const Colour& v : out.solution.in_field) {
                out.e_bar_sum += v.x + v.y + v.z;
            }
            cost.entries = ctx.scene.numbering.entry_count;
            cost.matrices = {{"the same solve with the curvature as its source",
                              out.solution.blocks_multiply_adds, out.solution.rounds, 0}};
            char note[300];
            std::snprintf(note, sizeof note,
                          "curvature on %ld in-entries (%ld with some axis missing, %ld with no estimate) and %ld "
                          "out-entries (%ld, %ld), %ld private unknowns (%ld with no estimate); %d rounds",
                          out.in_entries, out.in_partial, out.in_missing, out.out_entries, out.out_partial,
                          out.out_missing,
                          out.private_unknowns, out.private_missing, out.solution.rounds);
            cost.note = note;
            ctx.products.make(product::PREDICTED_ERROR, std::move(out), name);
        };
        return stage;
    }

}  // namespace bolt
