// The map BY LINES: each lattice line is walked through the cells by the carrier and
// the cells' answers (the same walk as carry/walk.cpp, which follows a camera line,
// stopped at the first thing the line meets).
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "realisations.hpp"
#include "bolt/backend/pencil/regions.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        // The row of an event is not read by a visibility question.
        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

        // What the answer `a` of the cell, to the line from `entry` (world) along d, is
        // when it ends the line's straight flight; false for a pass that keeps the
        // direction (the line goes on). o is the pencil line's start: distances are
        // measured from it.
        bool stop_of(const UnifiedCell& c, int cell, const Line& line, const Answer& a, Vec3 entry, Vec3 o, Vec3 d,
                     PencilHit* hit) {
            hit->cell = cell;
            switch (a.kind) {
                case Answer::Kind::EVENT: {
                    hit->kind = PencilHit::Kind::SURFACE;
                    hit->distance = dot(c.placement.to_world(a.point) - o, d);
                    hit->key_known = true;
                    hit->key = a.visibility.key;
                    hit->side = a.visibility.side;
                    const Vec3 n = c.placement.to_world_direction(a.visibility.geometric_normal);
                    hit->normal = length(n) > 0.0 ? normalize(n) : Vec3{};
                    return true;
                }
                case Answer::Kind::ENDED:
                    // A line the cell ended by a work budget is UNRESOLVED (booked apart, as the carry
                    // walk's and the lamp end's ledgers book it), not absorbed.
                    if (a.unresolved.x > 0.0 || a.unresolved.y > 0.0 || a.unresolved.z > 0.0) {
                        hit->kind = PencilHit::Kind::UNRESOLVED;
                        hit->unresolved = a.unresolved;
                    } else {
                        hit->kind = PencilHit::Kind::ABSORBED;
                    }
                    hit->distance = dot(entry - o, d) + a.distance;
                    return true;
                case Answer::Kind::EMIT:
                    hit->kind = PencilHit::Kind::EMITTER;
                    hit->distance = dot(entry - o, d) + a.distance;
                    return true;
                case Answer::Kind::PASS: {
                    if (!continues_straight(line, a.direction)) {
                        hit->kind = PencilHit::Kind::TURNED;
                        hit->distance = dot(c.placement.to_world(a.point) - o, d);
                        return true;
                    }
                    return false;
                }
            }
            return false;
        }

        Line line_of(const UnifiedCell& c, Vec3 d, std::uint64_t key) {
            Line line;
            line.carries = Line::Carries::RADIANCE;
            line.direction = c.placement.to_local_direction(d);
            line.key = key;
            return line;
        }

    }  // namespace

    void PencilCounts::add(const PencilCounts& o) {
        lattice_points += o.lattice_points;
        traced_points += o.traced_points;
        unresolved_lines += o.unresolved_lines;
        answers += o.answers;
        empty_stretches += o.empty_stretches;
        cells_crossed += o.cells_crossed;
        triangles_submitted += o.triangles_submitted;
        triangles_set_aside += o.triangles_set_aside;
        points_tested += o.points_tested;
        points_covered += o.points_covered;
        merged_lines += o.merged_lines;
        merged_answers += o.merged_answers;
        edges_looked_up += o.edges_looked_up;
        edges_shared += o.edges_shared;
        components += o.components;
        face_triangles += o.face_triangles;
        face_points_tested += o.face_points_tested;
        face_points_covered += o.face_points_covered;
    }

    bool lends_triangles(const UnifiedCell& cell) {
        return cell.abilities.has(Ability::LENDS_TRIANGLES);
    }

    bool meets_at_face(const UnifiedCell& cell) {
        return cell.geometry.has_region() && !cell.abilities.has(Ability::EMPTY) &&
               !(lends_triangles(cell) && cell.abilities.has(Ability::PASSES_UNCHANGED));
    }

    bool holds_unlent_content(const UnifiedCell& cell) {
        return cell.geometry.has_region() && !lends_triangles(cell) && !cell.abilities.has(Ability::EMPTY);
    }

    PencilHit meet_by_lines(const Carrier& carrier, Vec3 o, Vec3 d, int start_cell, std::uint64_t key,
                            PencilCounts* counts, std::vector<PencilCrossing>* crossings, bool faces_meet) {
        Discard row;
        enum class At { EMPTY, ENTER, INSIDE };
        At at = start_cell >= 0 ? At::INSIDE : At::EMPTY;
        int cell = start_cell, face = -1, skip = -1;
        Vec2 st;
        Vec3 point = o;
        // A straight line enters and leaves each convex region once, and every region
        // is preceded by one stretch of empty space at most.
        const int guard = 2 * carrier.count() + 2;
        for (int step = 0; step <= guard; ++step) {
            if (at == At::EMPTY) {
                if (counts != nullptr) {
                    counts->empty_stretches += 1;
                }
                CarrierHit h;
                if (!carrier.first_region(point, d, skip, key, &h)) {
                    return {};
                }
                at = At::ENTER;
                cell = h.cell;
                face = h.face;
                st = h.st;
                point = h.point;
            }
            const UnifiedCell& c = carrier.cell(cell);
            if (counts != nullptr) {
                counts->cells_crossed += 1;
            }
            if (crossings && at == At::ENTER) {
                crossings->push_back({cell, face, true, st, dot(point - o, d)});
            }
            PencilHit hit;
            if (!c.rays.present()) {
                hit.kind = PencilHit::Kind::ABSORBED;
                hit.cell = cell;
                hit.distance = dot(point - o, d);
                return hit;
            }
            if (faces_meet && meets_at_face(c)) {
                // A meeting at its face: the line is resumed here and the cell answers it.
                hit.kind = PencilHit::Kind::TURNED;
                hit.cell = cell;
                hit.distance = dot(point - o, d);
                return hit;
            }
            Line line = line_of(c, d, key);
            if (at == At::INSIDE) {
                line.start = Line::Start::INSIDE;
                line.origin = c.placement.to_local(point);
            } else {
                line.start = Line::Start::ENTER;
                line.face = face;
                line.st = st;
            }
            const Answer a = c.rays.answer(line, row);
            if (counts != nullptr) {
                counts->answers += 1;
            }
            if (stop_of(c, cell, line, a, point, o, d, &hit)) {
                return hit;
            }
            point = c.placement.to_world(a.point);
            if (crossings) {
                crossings->push_back({cell, a.face, false, a.st, dot(point - o, d)});
            }
            const Across x = carrier.across(cell, a.face, point, key);
            if (x.cell >= 0) {
                at = At::ENTER;
                cell = x.cell;
                face = x.face;
                st = x.st;
            } else {
                at = At::EMPTY;
                skip = cell;
            }
        }
        return {};
    }

    RegionEntry region_entry(const Carrier& carrier, int cell, Vec3 o, Vec3 d) {
        const UnifiedCell& c = carrier.cell(cell);
        const Vec3 ol = c.placement.to_local(o), dl = c.placement.to_local_direction(d);
        // The part of the line inside the region, by its planes: it enters at t_in (the
        // last plane it goes into) and leaves at t_out (the first it goes out of).
        constexpr Real inf = std::numeric_limits<Real>::infinity();
        Real t_in = -inf, t_out = inf;
        int f_in = -1;
        auto* queries = query_counts();
        if (queries) {
            ++queries->entry_plane.traces;
        }
        for (std::size_t f = 0; f < c.geometry.faces.size(); ++f) {
            if (queries) {
                ++queries->entry_plane.tests;
            }
            const FaceGeometry& fg = c.geometry.faces[f];
            const Vec3 m = fg.normal();
            const Real dn = dot(dl, m), num = dot(fg.origin - ol, m);
            if (dn < 0.0) {
                const Real t = num / dn;
                if (t > t_in) {
                    t_in = t;
                    f_in = static_cast<int>(f);
                }
            } else if (dn > 0.0) {
                t_out = std::min(t_out, num / dn);
            } else if (num < 0.0) {
                return {};
            }
        }
        if (!(t_in < t_out) || t_out <= 0.0) {
            return {};
        }
        return t_in > 0 ? RegionEntry{cell, f_in, t_in} : RegionEntry{cell, -1, 0};
    }

    PencilHit meet_in_cell(const Carrier& carrier, int cell, Vec3 o, Vec3 d, bool inside, PencilCounts* counts,
                           bool faces_meet, std::uint64_t key) {
        const RegionEntry x = region_entry(carrier, cell, o, d);
        if (x.cell < 0) {
            return {};
        }
        const UnifiedCell& c = carrier.cell(cell);
        const Real t_in = x.distance;
        const int f_in = x.face;
        if (counts != nullptr) {
            counts->merged_answers += 1;
        }
        PencilHit hit;
        if (!c.rays.present()) {
            hit.kind = PencilHit::Kind::ABSORBED;
            hit.cell = cell;
            hit.distance = t_in;
            return hit;
        }
        if (faces_meet && meets_at_face(c)) {
            hit.kind = PencilHit::Kind::TURNED;
            hit.cell = cell;
            hit.distance = t_in;
            return hit;
        }
        Discard row;
        Line line = line_of(c, d, key);
        Vec3 entry = o;
        if (inside || t_in <= 0.0) {
            line.start = Line::Start::INSIDE;
            line.origin = c.placement.to_local(o);
        } else {
            line.start = Line::Start::ENTER;
            line.face = f_in;
            entry = o + t_in * d;
            line.st = c.geometry.faces[static_cast<std::size_t>(f_in)].coords(c.placement.to_local(entry));
        }
        const Answer a = c.rays.answer(line, row);
        if (stop_of(c, cell, line, a, entry, o, d, &hit)) {
            return hit;
        }
        return {};
    }

    PencilMap map_by_lines(const Carrier& carrier, const Pencil& pencil, PencilCounts* counts, bool lamp_end) {
        PencilMap map;
        map.pencil = pencil;
        map.mode = PencilMode::LINES;
        for (const PencilView& v : pencil.views) {
            map.origin_cell.push_back(v.kind == PencilKind::PERSPECTIVE ? carrier.inside(v.origin) : -1);
            map.hits.emplace_back(static_cast<std::size_t>(v.width) * static_cast<std::size_t>(v.height));
        }
        std::vector<std::vector<std::vector<PencilCrossing>>> walked(pencil.views.size());
        PencilCounts total;
        for (std::size_t w = 0; w < pencil.views.size(); ++w) {
            const PencilView& v = pencil.views[w];
            const int n = v.width * v.height;
            if (lamp_end) {
                walked[w].resize(static_cast<std::size_t>(n));
            }
#pragma omp parallel
            {
                PencilCounts local;
#pragma omp for schedule(dynamic, 64)
                for (int p = 0; p < n; ++p) {
                    const int i = p % v.width, j = p / v.width;
                    const Vec3 o = v.start(i, j), d = v.direction(i, j);
                    const int start = v.kind == PencilKind::PERSPECTIVE ? map.origin_cell[w] : carrier.inside(o);
                    const std::uint64_t key = mix64(static_cast<std::uint64_t>(p) ^ mix64(w + 1));
                    map.hits[w][static_cast<std::size_t>(p)] =
                        meet_by_lines(carrier, o, d, start, key, &local,
                                      lamp_end ? &walked[w][static_cast<std::size_t>(p)] : nullptr, lamp_end);
                    local.lattice_points += 1;
                    local.traced_points += 1;
                    if (map.hits[w][static_cast<std::size_t>(p)].kind == PencilHit::Kind::UNRESOLVED) {
                        local.unresolved_lines += 1;
                    }
                }
#pragma omp critical
                total.add(local);
            }
        }
        if (lamp_end) {
            for (std::size_t w = 0; w < pencil.views.size(); ++w) {
                std::vector<int> first{0};
                std::vector<PencilCrossing> list;
                std::size_t all = 0;
                for (const std::vector<PencilCrossing>& point : walked[w]) {
                    all += point.size();
                }
                list.reserve(all);
                // A lattice point's list is moved into the one list and released at once, so the
                // crossings are never held twice.
                for (std::vector<PencilCrossing>& point : walked[w]) {
                    list.insert(list.end(), point.begin(), point.end());
                    first.push_back(static_cast<int>(list.size()));
                    std::vector<PencilCrossing>().swap(point);
                }
                map.crossing_first.push_back(std::move(first));
                map.crossing_list.push_back(std::move(list));
            }
        }
        if (counts != nullptr) {
            counts->add(total);
        }
        return map;
    }

    PencilMap make_map(const Carrier& carrier, const Pencil& pencil, PencilMode mode, PencilCounts* counts,
                       bool lamp_end, const PencilClip* clip, PencilWork* work) {
        if (mode == PencilMode::LINES && clip != nullptr) {
            // A clip leaves out the geometry on one side of a plane; the walk of the lines goes
            // through all of it. It is the raster's alone.
            throw std::invalid_argument("make_map: a clip is for a map by raster");
        }
        PencilMap map = mode == PencilMode::LINES ? map_by_lines(carrier, pencil, counts, lamp_end)
                                                  : map_by_raster(carrier, pencil, counts, lamp_end, clip, work);
        for (int c = 0; c < carrier.count(); ++c) {
            if (lamp_end ? meets_at_face(carrier.cell(c)) : holds_unlent_content(carrier.cell(c))) {
                map.unlent_cells.push_back(c);
            }
        }
        return map;
    }

}  // namespace bolt
