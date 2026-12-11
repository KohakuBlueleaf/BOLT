#include "bolt/frontend/handmade/arrangements.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/handmade/empty_space.hpp"
#include "bolt/frontend/handmade/more_cells.hpp"

namespace bolt {

    namespace {

        // The room's interior is [0, W] x [0, H] x [0, D]; its walls are T thick (the
        // scenes' own numbers).
        constexpr Real W = 4.0, H = 3.0, D = 5.0, T = 0.2;

        // The faces of a box: 2 a + 1 looks along +e_a, 2 a along -e_a.
        constexpr int MINUS_X = 0, PLUS_X = 1, MINUS_Y = 2, PLUS_Y = 3, MINUS_Z = 4,
                      PLUS_Z = 5;

        const Colour FLOOR{0.60, 0.55, 0.50}, CEILING{0.70, 0.70, 0.70},
            WALL_X0{0.65, 0.30, 0.25}, WALL_X1{0.30, 0.60, 0.35},
            WALL_Z0{0.60, 0.60, 0.60}, WALL_Z1{0.55, 0.55, 0.62},
            PANEL{0.5, 0.5, 0.5}, PANEL_LE{12.0, 11.0, 9.5},
            MIRROR{0.82, 0.84, 0.86};

        struct Builder {
            const ArrangementCounts& counts;
            SlabParts parts;
            Arrangement* out;

            // Places a cell of the box [lo, hi].
            void place(HandmadeCell h, Vec3 lo, Vec3 hi) const {
                h.cell.placement.origin = 0.5 * (lo + hi);
                out->cells.push_back(std::move(h));
            }
            // The table's ray part for a cell that gives the field part only.
            HandmadeCell tabled(HandmadeCell h) const {
                if (parts == SlabParts::FIELD_ONLY) {
                    h.cell.rays = rays_from_field(h.cell, h.entries);
                }
                return h;
            }
            void slab(Vec3 lo, Vec3 hi, int face, Colour rho) const {
                const Vec3 half = 0.5 * (hi - lo);
                place(tabled(diffuse_slab(half, counts.n, counts.K, face, rho, parts,
                                          counts.passage)),
                      lo, hi);
            }
            void mirror(Vec3 lo, Vec3 hi, int face, Colour k) const {
                place(mirror_slab(0.5 * (hi - lo), counts.n, counts.K, face, k), lo,
                      hi);
            }
            // The panel: a diffuse slab (albedo 0.5) that also emits PANEL_LE over its
            // whole face: the source of the lamp cell of the same box, and the emission
            // at its events (the radiance it gives a line that meets it).
            void panel(Vec3 lo, Vec3 hi, int face) const {
                const Vec3 half = 0.5 * (hi - lo);
                const SlabParts panel_parts =
                    parts == SlabParts::FIELD_ONLY ? SlabParts::BOTH : parts;
                HandmadeCell h = diffuse_slab(half, counts.n, counts.K, face, PANEL,
                                              panel_parts, counts.passage);
                const HandmadeCell lamp_cell = lamp(half, counts.n, counts.K, face,
                                                    {0.0, 0.0}, {1.0, 1.0}, PANEL_LE);
                h.cell.source = lamp_cell.cell.source;
                h.cell.abilities.set(Ability::ANALYTIC_SOURCE);
                h.cell.abilities.emitters = lamp_cell.cell.abilities.emitters;
                h.cell.declaration.content = 0;
                const RayPart base = h.cell.rays;
                h.cell.rays.answer = [base](const Line& line, Receiver& row) {
                    Answer a = base.answer(line, row);
                    if (a.kind == Answer::Kind::EVENT) {
                        a.value = line.weight * PANEL_LE;
                    }
                    return a;
                };
                place(std::move(h), lo, hi);
            }

            // The floor with a glossy surface (a Lambert part and a narrow lobe).
            void glossy_floor(Vec3 lo, Vec3 hi) const {
                place(glossy_slab(0.5 * (hi - lo), counts.n, counts.K, PLUS_Y,
                                  {0.45, 0.41, 0.37}, {0.15, 0.14, 0.13}, 50.0,
                                  counts.passage),
                      lo, hi);
            }
            // A glass ball of radius r (index 1.5) inscribed in the box [lo, hi].
            void glass(Vec3 lo, Vec3 hi, Real radius) const {
                place(glass_ball(0.5 * (hi - lo), counts.n, counts.K, radius, 1.5), lo,
                      hi);
            }
            // MARKED, to go when the cell's own transmit clips the segment to its box
            // (a crossed cell is given the whole segment): a transmit of a length
            // inside the box is given the length of the segment inside it.
            static void clipped(HandmadeCell* h, Vec3 half) {
                const auto base = h->cell.rays.transmit;
                h->cell.rays.transmit = [=](const LineSegment& s) {
                    Real t0 = 0.0, t1 = s.length;
                    for (int a = 0; a < 3; ++a) {
                        if (s.direction[a] == 0.0) {
                            if (std::fabs(s.origin[a]) >= half[a]) {
                                return base({s.origin, s.direction, 0.0, s.face, s.st});
                            }
                            continue;
                        }
                        const Real a0 = (-half[a] - s.origin[a]) / s.direction[a];
                        const Real a1 = (half[a] - s.origin[a]) / s.direction[a];
                        t0 = std::max(t0, std::min(a0, a1));
                        t1 = std::min(t1, std::max(a0, a1));
                    }
                    LineSegment in = s;
                    in.origin = s.origin + t0 * s.direction;
                    in.length = std::max<Real>(0.0, t1 - t0);
                    return base(in);
                };
            }
            // The isotropic fog (extinction 1.2, albedo 0.8) in the box [lo, hi].
            void fog(Vec3 lo, Vec3 hi) const {
                const Vec3 half = 0.5 * (hi - lo);
                HandmadeCell h = scattering_box(half, counts.n, counts.K, 1.2,
                                                Colour{0.8, 0.8, 0.8});
                clipped(&h, half);
                place(std::move(h), lo, hi);
            }

            // The shell: floor, ceiling (four boxes about the panel [1.5, 2.5] x [2, 3]
            // in x, z; the panel is the lamp, an ordinary ceiling box, or no ceiling at
            // all), the side walls and the front wall; the back wall is `back`.
            enum class Top { LAMP, PLAIN, OPEN };
            void shell(Top top, bool glossy = false) const {
                if (glossy) {
                    glossy_floor({-T, -T, -T}, {W + T, 0.0, D + T});
                } else {
                    slab({-T, -T, -T}, {W + T, 0.0, D + T}, PLUS_Y, FLOOR);
                }
                if (top != Top::OPEN) {
                    slab({-T, H, -T}, {W + T, H + T, 2.0}, MINUS_Y, CEILING);
                    slab({-T, H, 3.0}, {W + T, H + T, D + T}, MINUS_Y, CEILING);
                    slab({-T, H, 2.0}, {1.5, H + T, 3.0}, MINUS_Y, CEILING);
                    slab({2.5, H, 2.0}, {W + T, H + T, 3.0}, MINUS_Y, CEILING);
                }
                if (top == Top::LAMP) {
                    panel({1.5, H, 2.0}, {2.5, H + T, 3.0}, MINUS_Y);
                } else if (top == Top::PLAIN) {
                    slab({1.5, H, 2.0}, {2.5, H + T, 3.0}, MINUS_Y, CEILING);
                }
                slab({-T, 0.0, -T}, {0.0, H, D + T}, PLUS_X, WALL_X0);
                slab({W, 0.0, -T}, {W + T, H, D + T}, MINUS_X, WALL_X1);
                slab({0.0, 0.0, D}, {W, H, D + T}, MINUS_Z, WALL_Z1);
            }
            void back_wall() const {
                slab({0.0, 0.0, -T}, {W, H, 0.0}, PLUS_Z, WALL_Z0);
            }
            // The back wall with the mirror [1, 3] x [0.6, 2.25] in its face.
            void mirror_wall() const {
                slab({0.0, 0.0, -T}, {W, 0.6, 0.0}, PLUS_Z, WALL_Z0);
                slab({0.0, 2.25, -T}, {W, H, 0.0}, PLUS_Z, WALL_Z0);
                slab({0.0, 0.6, -T}, {1.0, 2.25, 0.0}, PLUS_Z, WALL_Z0);
                slab({3.0, 0.6, -T}, {W, 2.25, 0.0}, PLUS_Z, WALL_Z0);
                mirror({1.0, 0.6, -T}, {3.0, 2.25, 0.0}, PLUS_Z, MIRROR);
            }
        };

    }  // namespace

    std::vector<const UnifiedCell*> Arrangement::pointers() const {
        std::vector<const UnifiedCell*> p;
        for (const HandmadeCell& h : cells) {
            p.push_back(&h.cell);
        }
        return p;
    }

    Arrangement make_arrangement(const std::string& name, int width, int height,
                                 const ArrangementCounts& counts) {
        Arrangement a;
        a.name = name;
        SlabParts parts = SlabParts::BOTH;
        if (name == "room_rays_only") {
            parts = SlabParts::RAYS_ONLY;
        } else if (name == "room_field_only") {
            parts = SlabParts::FIELD_ONLY;
        } else if (name != "room" && name != "mirror_wall" && name != "room_point" &&
                   name != "room_env" && name != "slab_point" && name != "slab_env" &&
                   name != "room_glass" && name != "room_glossy" &&
                   name != "room_fog") {
            throw std::invalid_argument("unknown arrangement: " + name);
        }
        const Builder b{counts, parts, &a};
        // The scenes' camera: from (2, 1.6, 4.85) at (2, 0.9, 0), 70 degrees across.
        a.camera.position = {2.0, 1.6, 4.85};
        a.camera.forward = {0.0, 0.9 - 1.6, 0.0 - 4.85};
        a.camera.up = {0.0, 1.0, 0.0};
        a.camera.fov_x_degrees = 70.0;
        if (name == "slab_point" || name == "slab_env") {
            // One diffuse slab (its top face the surface) with a point light above it,
            // or under a constant environment, seen from above.
            b.slab({-3.0, -0.2, -3.0}, {3.0, 0.0, 3.0}, PLUS_Y, FLOOR);
            if (name == "slab_point") {
                const PointLight light{{0.5, 1.5, 0.3}, {4.0, 3.0, 2.0}};
                a.cells.push_back(
                    empty_space({0.0, 0.0, 0.0}, 20.0, light, std::nullopt));
            } else {
                a.cells.push_back(empty_space({0.0, 0.0, 0.0}, 20.0, std::nullopt,
                                              Colour{0.8, 0.8, 0.8}));
            }
            a.camera.position = {0.0, 2.5, 3.5};
            a.camera.forward = {0.0, -2.5, -3.5};
            a.camera.fov_x_degrees = 60.0;
        } else {
            const Builder::Top top = name == "room_point" ? Builder::Top::PLAIN
                                     : name == "room_env" ? Builder::Top::OPEN
                                                          : Builder::Top::LAMP;
            b.shell(top, name == "room_glossy");
            if (name == "mirror_wall") {
                b.mirror_wall();
            } else {
                b.back_wall();
            }
            if (name == "room_glass") {
                b.glass({0.7, 0.0, 1.7}, {1.7, 1.0, 2.7}, 0.45);
            } else if (name == "room_fog") {
                b.fog({1.25, 0.0, 1.75}, {2.75, 1.5, 3.25});
            }
            // The empty space, with a sphere that holds the room (centre and radius).
            if (name == "room_point") {
                // The lamp's place a little under the ceiling, its intensity the
                // panel's power (pi Le) over 4 pi.
                a.cells.push_back(empty_space(
                    {2.0, 1.5, 2.5}, 10.0,
                    PointLight{{2.0, 2.9, 2.5}, 0.25 * PANEL_LE}, std::nullopt));
            } else if (name == "room_env") {
                a.cells.push_back(empty_space({2.0, 1.5, 2.5}, 10.0, std::nullopt,
                                              Colour{1.0, 1.0, 1.0}));
            }
        }
        a.camera.width = width;
        a.camera.height = height;
        return a;
    }

    std::vector<const UnifiedCell*> BoundArrangement::pointers() const {
        std::vector<const UnifiedCell*> p;
        for (const UnifiedCell& c : cells) {
            p.push_back(&c);
        }
        return p;
    }

    BoundArrangement bind(Arrangement arrangement, const ArrangementCounts& counts) {
        if (counts.handover_m < 1 || counts.table_q < 1 || counts.table_s < 1) {
            throw std::invalid_argument(
                "bind: handover_m, table_q and table_s are counts of 1 or more");
        }
        BoundArrangement b;
        b.name = arrangement.name;
        b.camera = arrangement.camera;
        for (HandmadeCell& h : arrangement.cells) {
            b.cells.push_back(std::move(h.cell));
        }
        b.scene = assemble(b.cells, counts.handover_m, counts.table_q, counts.table_s);
        b.operators = prepare_operators(b.cells, b.scene, counts.passage);
        for (std::size_t c = 0; c < b.cells.size(); ++c) {
            UnifiedCell& cell = b.cells[c];
            // A cell that gives the field part only has the table's ray part on the
            // entries of the assembly (whatever the arrangement put there).
            if (cell.geometry.has_region() &&
                (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                cell.rays = rays_from_field(cell, b.scene.cell_entries[c]);
            }
        }
        return b;
    }

}  // namespace bolt
