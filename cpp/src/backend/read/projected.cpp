// After-loop piecewise-constant quadrature on the public visibility supports (§7.1.1).
#include "bolt/backend/read/angular.hpp"
#include "bolt/backend/read/stats.hpp"
#include "angular/projected_domain.hpp"
#include "angular/projected_refine.hpp"
#include "angular/split_projection.hpp"

namespace bolt {
    namespace {
        struct Layout {
            sector::Engine geometry;
            std::vector<sector::Bounds> boxes;
            std::vector<adaptive::Cell> parts;
        };

        Layout plan_layout(const StageContext& ctx, int budget, bool split) {
            Layout plan;
            std::vector<sector::Surface> roots;
            sector::Bounds box;
            for (std::size_t i = 0; i < ctx.cells.size(); ++i) {
                const auto& c = ctx.cells[i];
                const auto& flags = c.abilities;
                if (c.source.present() && (!flags.has(Ability::ANALYTIC_SOURCE) || !c.source.toward_complete ||
                                           c.source.sky || !c.source.toward)) {
                    return {};
                }
                if (flags.has(Ability::EMPTY)) {
                    continue;
                }
                if (split && flags.has(Ability::LENDS_TRIANGLES) && flags.has(Ability::PASSES_UNCHANGED) &&
                    (!flags.has(Ability::DIFFUSE_SUPPORT) || flags.triangles.size() > std::size_t(budget))) {
                    if (flags.triangles.empty() || plan.boxes.size() >= SplitDomain::MAX_BOXES) {
                        return {};
                    }
                    sector::Bounds bounds;
                    for (const auto& triangle : flags.triangles) {
                        for (const auto point : triangle.p) {
                            bounds.add(c.placement.to_world(point));
                        }
                    }
                    plan.boxes.push_back(bounds);
                    continue;
                }
                if (!flags.has(Ability::LENDS_TRIANGLES) || !flags.has(Ability::PASSES_UNCHANGED) ||
                    !flags.has(Ability::DIFFUSE_SUPPORT) || flags.diffuse_albedo.size() != flags.triangles.size() ||
                    !c.rays.answer || !c.rays.kernel || !c.rays.line || c.declaration.gives == Gives::FIELD_ONLY ||
                    flags.triangles.size() > std::size_t(budget)) {
                    return {};
                }
                std::size_t index = 0;
                for (const auto& t : flags.triangles) {
                    if (t.cover_varies || t.cover != 1) {
                        return {};
                    }
                    sector::Surface s{};
                    s.owner = static_cast<int>(i);
                    s.key = t.key;
                    s.rho = flags.diffuse_albedo[index++];
                    s.side = 1;
                    for (int j = 0; j < 3; ++j) {
                        s.p[j] = c.placement.to_world(t.p[j]);
                        box.add(s.p[j]);
                    }
                    const auto n = cross(s.p[1] - s.p[0], s.p[2] - s.p[0]);
                    if (!(length(n) > 0)) {
                        return {};
                    }
                    s.n = normalize(n);
                    roots.push_back(s);
                    if (t.two_sided) {
                        s.n = -s.n;
                        s.side = -1;
                        roots.push_back(s);
                    }
                    if (roots.size() > std::size_t(budget)) {
                        return {};
                    }
                }
            }
            if (roots.empty()) {
                return {};
            }
            auto& g = plan.geometry;
            g.axial = split;
            g.eps = length(box.hi - box.lo) * numerics().face_across_distance;
            for (const auto& cell : ctx.cells) {
                if (!cell.abilities.has(Ability::LENDS_TRIANGLES) || cell.abilities.has(Ability::EMPTY)) {
                    continue;
                }
                if (split && (!cell.abilities.has(Ability::DIFFUSE_SUPPORT) ||
                              cell.abilities.triangles.size() > std::size_t(budget))) {
                    continue;
                }
                const auto& p = cell.placement;
                for (const auto& t : cell.abilities.triangles) {
                    g.triangle(p.to_world(t.p[0]), p.to_world(t.p[1]), p.to_world(t.p[2]), t.two_sided);
                }
            }
            plan.parts = adaptive::partition(g, roots, budget);
            return plan;
        }

        struct PublicRow : Receiver {
            std::vector<std::pair<Unknown, Colour>> items;
            void add(const Unknown& id, Colour weight) override { items.emplace_back(id, weight); }
        };

        bool source_node(const StageContext& ctx, const AngularField& field, adaptive::Cell& h, Colour& reflected,
                         StageCost& cost) {
            const auto& cell = ctx.cells[h.owner];
            const Vec3 x = cell.placement.to_local(h.centroid);
            const Vec3 n = cell.placement.to_local_direction(h.n);
            RayExit exit;
            if (!ray_exit(cell.geometry, x, n, exit)) {
                return false;
            }
            Line line;
            line.face = exit.face;
            line.st = exit.st;
            line.direction = -n;
            line.carries = Line::Carries::RADIANCE;
            PublicRow row;
            ++cost.segments;
            auto a = cell.rays.answer(line, row);
            // The normal chord can hit a different surface. Bisect the interval between that
            // first hit and the target, never offset a hit or read a different visibility key.
            // On a boundary the chord may have zero length. The face-chart
            // round trip still incurs error at the scale of its two axes.
            const auto& face = cell.geometry.faces.at(line.face);
            const Real tolerance =
                numerics().plane_group_distance * std::max({length(face.eu), length(face.ev), exit.distance});
            const auto matches = [&] {
                return a.kind == Answer::Kind::EVENT && a.visibility.key == h.key && a.visibility.side == h.side &&
                       length(a.visibility.point - x) <= tolerance;
            };
            while (a.kind == Answer::Kind::EVENT && !matches()) {
                const Vec3 centre = x + Real(.5) * (a.visibility.point - x);
                if (sector::Engine::equal(centre, x) || sector::Engine::equal(centre, a.visibility.point) ||
                    !(dot(centre - x, n) > 0) || !(dot(centre - x, n) < exit.distance)) {
                    return false;
                }
                exit.distance = dot(centre - x, n);
                line.start = Line::Start::INSIDE;
                line.origin = centre;
                row.items.clear();
                ++cost.segments;
                a = cell.rays.answer(line, row);
            }
            if (!matches() || a.segment_row_items) {
                return false;
            }
            ++cost.events;
            // Emission lives on the analytic emitter supports. The RADIANCE
            // row is reflection even on an emitting side. Never discard it.
            if (a.lines || row.items.empty() || dot(a.visibility.geometric_normal, n) <= 0 ||
                length(cross(a.visibility.geometric_normal, n)) > numerics().face_across_normal) {
                return false;
            }
            for (const auto& [id, w] : row.items) {
                if (id.set.kind == SetKind::PRODUCT) {
                    const auto values = field.products.at(h.owner).at(id.set.index);
                    if (std::size_t(id.index) >= values.size()) {
                        return false;
                    }
                    reflected = reflected + w * values[id.index];
                } else if (id.set.kind == SetKind::PRIVATE) {
                    const auto first = ctx.scene.numbering.private_first.at(h.owner).at(id.set.index);
                    reflected = reflected + w * field.solution->u.at(first + id.index);
                } else {
                    return false;
                }
                ++cost.multiply_adds;
            }
            return true;
        }

        struct Projection final : AngularProjection {
            sector::Engine e;
            const FieldSolution* owner = nullptr;
            bool matches(const FieldSolution& solution) const override { return owner == &solution; }
            Real extent = 0;
            std::shared_ptr<int> identity = std::make_shared<int>();
            bool read(Vec3 x, Vec3 normal, Colour rho, Colour& out, ReadStats& stats) const override {
                const int f = e.locate(x, normal);
                if (f < 0) {
                    return false;
                }
                const auto& plane = e.faces[f];
                x = x - plane.at(x) * plane.n;
                struct Batch {
                    std::weak_ptr<int> token;
                    int face = -1;
                    Vec3 n{};
                    sector::Bounds box;
                    sector::Scratch scratch;
                };
                thread_local Batch batch;
                auto& scratch = batch.scratch;
                sector::Work work;
                Real white = 0;
                try {
                    bool reuse =
                        batch.token.lock() == identity && batch.face == f && sector::Engine::equal(batch.n, normal);
                    for (int j = 0; j < 3; ++j) {
                        reuse &= x[j] >= batch.box.lo[j] && x[j] <= batch.box.hi[j];
                    }
                    if (!reuse) {
                        batch.face = -1;
                        const Vec3 r{extent, extent, extent};
                        batch.box = {x - r, x + r};
                        e.prepare(f, normal, batch.box, scratch, work);
                        batch.n = normal;
                        batch.token = identity;
                        batch.face = f;
                    }
                    out = e.evaluate({x, normal, rho}, scratch, work, white);
                } catch (const std::runtime_error&) {
                    return false;
                }
                ++stats.angular_projected;
                stats.angular_edges += work.edges;
                stats.angular_cuts += work.tests;
                stats.angular_prepares += work.prepares;
                stats.angular_pairs += work.pairs;
                stats.angular_splits += work.splits;
                stats.angular_masses += work.masses;
                return true;
            }
        };
    }  // namespace

    void append_projection_stages(std::vector<Stage>& stages, int budget, bool split) {
        stages.push_back({"projection plan",
                          When::BEFORE_LOOP,
                          {product::CELLS},
                          {"projection_plan"},
                          [budget, split](StageContext& ctx, StageCost& cost) {
                              Layout plan;
                              try {
                                  plan = plan_layout(ctx, budget, split);
                              } catch (const std::runtime_error& error) {
                                  cost.note = error.what();
                              }
                              cost.entries = plan.parts.size();
                              if (plan.parts.empty() && cost.note.empty()) {
                                  cost.note = "use the cell law";
                              }
                              ctx.products.make("projection_plan", std::move(plan), cost.name);
                          }});
        stages.push_back(
            {"projection field",
             When::AFTER_LOOP,
             {"projection_plan", "angular_field", product::SOLUTION, product::SCENE},
             {split ? "split_projection" : "projection"},
             [budget, split](StageContext& ctx, StageCost& cost) {
                 const auto& field = ctx.products.get<AngularField>("angular_field");
                 const auto& plan = ctx.products.get<Layout>("projection_plan");
                 auto* partial = split ? &ctx.products.make<std::shared_ptr<const SplitProjection>>("split_projection",
                                                                                                    {}, cost.name)
                                       : nullptr;
                 auto* result =
                     split ? nullptr
                           : &ctx.products.make<std::shared_ptr<const AngularProjection>>("projection", {}, cost.name);
                 if (plan.parts.empty()) {
                     return;
                 }
                 auto parts = plan.parts;
                 sector::Model model{plan.geometry, plan.geometry};
                 try {
                     for (auto& h : parts) {
                         Colour value{};
                         if (!source_node(ctx, field, h, value, cost)) {
                             cost.note = "unavailable reflection row";
                             return;
                         }
                         model.rest.bind(h.p.verts(), h.n, static_cast<int>(model.rest.light.size()), {});
                         model.rest.light.push_back(value);
                     }
                     if (split) {
                         auto field_part = std::make_shared<SplitField>();
                         field_part->owner = field.solution;
                         field_part->boxes = plan.boxes;
                         auto& engine = field_part->engine;
                         engine = std::move(model.rest);
                         sector::Bounds bounds;
                         for (auto v : engine.vertices) {
                             bounds.add(v);
                         }
                         cost.entries = engine.light.size();
                         field_part->width = Real(.4) * (length(bounds.hi - bounds.lo) / std::sqrt(Real(cost.entries)));
                         cost.stored_values =
                             3 * (engine.vertices.size() + engine.light.size()) + 6 * plan.boxes.size();
                         *partial = std::move(field_part);
                         return;
                     }
                     for (const auto& c : ctx.cells) {
                         if (!c.source.present()) {
                             continue;
                         }
                         if (c.abilities.emitters.empty() ||
                             c.source.analytic_count != int(c.abilities.emitters.size())) {
                             return;
                         }
                         for (const auto& lamp : c.abilities.emitters) {
                             std::vector<Vec3> polygon;
                             for (const auto v : lamp.vertices) {
                                 polygon.push_back(c.placement.to_world(v));
                             }
                             if (polygon.size() < 3) {
                                 return;
                             }
                             const auto n = c.placement.to_world_direction(lamp.normal);
                             model.lamps.bind(polygon, n, int(model.lamps.light.size()), {});
                             model.lamps.light.push_back(lamp.radiance);
                         }
                     }
                     const auto work = adaptive::refine(model, parts, budget);
                     cost.geometric = {{"source-wall", work.pairs},
                                       {"source edge", work.edges},
                                       {"candidate cone", work.tests},
                                       {"clip", work.splits},
                                       {"projected edge", work.masses}};
                     auto p = std::make_shared<Projection>();
                     p->owner = field.solution;
                     p->e = std::move(model.rest);
                     cost.entries = p->e.light.size();
                     sector::Bounds bounds;
                     for (auto x : p->e.vertices) {
                         bounds.add(x);
                     }
                     p->extent = length(bounds.hi - bounds.lo) / std::sqrt(Real(cost.entries));
                     cost.stored_values = 3 * (p->e.vertices.size() + p->e.light.size());
                     *result = std::move(p);
                 } catch (const std::runtime_error& error) {
                     cost.note = error.what();
                 }
             }});
    }
}  // namespace bolt
