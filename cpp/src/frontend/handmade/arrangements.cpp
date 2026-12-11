#include "bolt/frontend/handmade/arrangements.hpp"

#include <stdexcept>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/handmade/empty_space.hpp"
#include "bolt/frontend/handmade/cells.hpp"

namespace bolt {

    namespace {

        // The room's interior is [0, W] x [0, H] x [0, D]; its walls are T t (the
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
            // The walls' thickness.
            Real t = T;

            // Places a cell of the box [lo, hi].
            void place(HandmadeCell h, Vec3 lo, Vec3 hi) const {
                h.cell.placement.origin = 0.5 * (lo + hi);
                out->cells.push_back(std::move(h));
            }
            void slab_as(Vec3 lo, Vec3 hi, int face, Colour rho, SlabParts as) const {
                const Vec3 half = 0.5 * (hi - lo);
                HandmadeCell h = diffuse_slab(half, counts.n, counts.K, face, rho, as,
                                              counts.passage);
                if (as == SlabParts::FIELD_ONLY) {
                    h.cell.rays = rays_from_field(h.cell, h.entries);
                }
                place(std::move(h), lo, hi);
            }
            void slab(Vec3 lo, Vec3 hi, int face, Colour rho) const {
                slab_as(lo, hi, face, rho, parts);
            }
            // The wall that is the diffuse slab with a private unknown and its
            // callbacks (the product of the solved in-light).
            void product_wall(Vec3 lo, Vec3 hi, int face, Colour rho) const {
                place(diffuse_slab_with_product(0.5 * (hi - lo), counts.n, counts.K,
                                                face, rho, counts.passage),
                      lo, hi);
            }
            // The wall that gives the field part only, declared zero: it reflects
            // nothing (a black wall; its premise is false).
            void zero_wall(Vec3 lo, Vec3 hi, int face, Colour rho) const {
                place(zero_field_slab(0.5 * (hi - lo), counts.n, counts.K, face, rho),
                      lo, hi);
            }
            // Two walls of ONE cell description: the second is the first turned half a
            // turn about the vertical axis, standing at the other side of the room.
            void twice_walls(Vec3 lo, Vec3 hi, int face, Colour rho, Vec3 lo2,
                             Vec3 hi2) const {
                const HandmadeCell first =
                    diffuse_slab(0.5 * (hi - lo), counts.n, counts.K, face, rho,
                                 SlabParts::RAYS_ONLY, counts.passage);
                HandmadeCell second = first;
                second.cell.placement.axis = {Vec3{-1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                              Vec3{0.0, 0.0, -1.0}};
                place(first, lo, hi);
                place(std::move(second), lo2, hi2);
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
            // The isotropic fog (extinction 1.2, albedo 0.8) in the box [lo, hi].
            void fog(Vec3 lo, Vec3 hi) const {
                const Vec3 half = 0.5 * (hi - lo);
                place(scattering_box(half, counts.n, counts.K, 1.2,
                                     Colour{0.8, 0.8, 0.8}),
                      lo, hi);
            }

            // What differs in the rooms built on the shell.
            struct Shell {
                enum class Top { LAMP, PLAIN, OPEN } top = Top::LAMP;
                bool glossy_floor = false;
                // The left wall is the product slab; the right wall is the zero-field
                // slab; the two side walls are one description placed twice.
                bool product_left = false, zero_right = false, twice_sides = false;
                // The parts the walls give where they are not the arrangement's.
                SlabParts left = SlabParts::BOTH, right = SlabParts::BOTH,
                          front = SlabParts::BOTH;
                bool own_parts = false;
            };
            using Top = Shell::Top;

            // The shell: floor, ceiling (four boxes about the panel [1.5, 2.5] x [2, 3]
            // in x, z; the panel is the lamp, an ordinary ceiling box, or no ceiling at
            // all), the side walls and the front wall; the back wall is `back`.
            void shell(const Shell& o) const {
                if (o.glossy_floor) {
                    glossy_floor({-t, -t, -t}, {W + t, 0.0, D + t});
                } else {
                    slab({-t, -t, -t}, {W + t, 0.0, D + t}, PLUS_Y, FLOOR);
                }
                if (o.top != Top::OPEN) {
                    slab({-t, H, -t}, {W + t, H + t, 2.0}, MINUS_Y, CEILING);
                    slab({-t, H, 3.0}, {W + t, H + t, D + t}, MINUS_Y, CEILING);
                    slab({-t, H, 2.0}, {1.5, H + t, 3.0}, MINUS_Y, CEILING);
                    slab({2.5, H, 2.0}, {W + t, H + t, 3.0}, MINUS_Y, CEILING);
                }
                if (o.top == Top::LAMP) {
                    panel({1.5, H, 2.0}, {2.5, H + t, 3.0}, MINUS_Y);
                } else if (o.top == Top::PLAIN) {
                    slab({1.5, H, 2.0}, {2.5, H + t, 3.0}, MINUS_Y, CEILING);
                }
                const Vec3 x0_lo{-t, 0.0, -t}, x0_hi{0.0, H, D + t};
                const Vec3 x1_lo{W, 0.0, -t}, x1_hi{W + t, H, D + t};
                if (o.twice_sides) {
                    twice_walls(x0_lo, x0_hi, PLUS_X, WALL_X0, x1_lo, x1_hi);
                } else {
                    if (o.product_left) {
                        product_wall(x0_lo, x0_hi, PLUS_X, WALL_X0);
                    } else {
                        slab_as(x0_lo, x0_hi, PLUS_X, WALL_X0,
                                o.own_parts ? o.left : parts);
                    }
                    if (o.zero_right) {
                        zero_wall(x1_lo, x1_hi, MINUS_X, WALL_X1);
                    } else {
                        slab_as(x1_lo, x1_hi, MINUS_X, WALL_X1,
                                o.own_parts ? o.right : parts);
                    }
                }
                slab_as({0.0, 0.0, D}, {W, H, D + t}, MINUS_Z, WALL_Z1,
                        o.own_parts ? o.front : parts);
            }
            void back_wall(SlabParts as) const {
                slab_as({0.0, 0.0, -t}, {W, H, 0.0}, PLUS_Z, WALL_Z0, as);
            }
            // The back wall with the mirror [1, 3] x [0.6, 2.25] in its face.
            void mirror_wall() const {
                slab({0.0, 0.0, -t}, {W, 0.6, 0.0}, PLUS_Z, WALL_Z0);
                slab({0.0, 2.25, -t}, {W, H, 0.0}, PLUS_Z, WALL_Z0);
                slab({0.0, 0.6, -t}, {1.0, 2.25, 0.0}, PLUS_Z, WALL_Z0);
                slab({3.0, 0.6, -t}, {W, 2.25, 0.0}, PLUS_Z, WALL_Z0);
                mirror({1.0, 0.6, -t}, {3.0, 2.25, 0.0}, PLUS_Z, MIRROR);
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
        // The parts the slabs give, and what else the room has.
        SlabParts parts = SlabParts::BOTH;
        Builder::Shell shell;
        SlabParts back = SlabParts::BOTH;
        bool mirror_back = false;
        enum class Extra { NONE, GLASS, GLASS_MOVED, FOG, GALLERY } extra = Extra::NONE;
        enum class Sky { NONE, POINT, ENVIRONMENT } sky = Sky::NONE;
        bool slab_alone = false;
        if (name == "room") {
            // the plain room
        } else if (name == "mirror_wall") {
            mirror_back = true;
        } else if (name == "room_rays_only") {
            parts = SlabParts::RAYS_ONLY;
            back = parts;
        } else if (name == "room_field_only") {
            parts = SlabParts::FIELD_ONLY;
            back = parts;
        } else if (name == "room_point") {
            shell.top = Builder::Top::PLAIN;
            sky = Sky::POINT;
        } else if (name == "room_env") {
            shell.top = Builder::Top::OPEN;
            sky = Sky::ENVIRONMENT;
        } else if (name == "room_glass") {
            extra = Extra::GLASS;
        } else if (name == "room_moved") {
            extra = Extra::GLASS_MOVED;
        } else if (name == "room_glossy") {
            shell.glossy_floor = true;
        } else if (name == "room_fog") {
            extra = Extra::FOG;
        } else if (name == "room_product") {
            shell.product_left = true;
        } else if (name == "room_zero_field") {
            shell.zero_right = true;
        } else if (name == "room_twice") {
            shell.twice_sides = true;
        } else if (name == "room_mixed_gives") {
            // BOTH: the floor, the ceiling and the left wall; RAYS_ONLY: the right and
            // the front wall; FIELD_ONLY: the back wall.
            shell.own_parts = true;
            shell.left = SlabParts::BOTH;
            shell.right = SlabParts::RAYS_ONLY;
            shell.front = SlabParts::RAYS_ONLY;
            back = SlabParts::FIELD_ONLY;
        } else if (name == "room_gallery") {
            // Every hand-written operator at once: the mirror in the back wall, the
            // glass ball, the glossy floor, the fog box, the product slab as the left
            // wall, the lamp.
            mirror_back = true;
            shell.glossy_floor = true;
            shell.product_left = true;
            extra = Extra::GALLERY;
        } else if (name == "slab_point" || name == "slab_env") {
            slab_alone = true;
        } else {
            throw std::invalid_argument("unknown arrangement: " + name);
        }
        // The walls of room_twice are a quarter thick, a number the placements' turn
        // does not round: the two cells' pieces are then equal bit for bit.
        const Builder b{counts, parts, &a, name == "room_twice" ? Real(0.25) : T};
        // The scenes' camera: from (2, 1.6, 4.85) at (2, 0.9, 0), 70 degrees across.
        a.camera.position = {2.0, 1.6, 4.85};
        a.camera.forward = {0.0, 0.9 - 1.6, 0.0 - 4.85};
        a.camera.up = {0.0, 1.0, 0.0};
        a.camera.fov_x_degrees = 70.0;
        if (slab_alone) {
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
            b.shell(shell);
            if (mirror_back) {
                b.mirror_wall();
            } else {
                b.back_wall(back);
            }
            switch (extra) {
                case Extra::NONE:
                    break;
                case Extra::GLASS:
                    b.glass({0.7, 0.0, 1.7}, {1.7, 1.0, 2.7}, 0.45);
                    break;
                case Extra::GLASS_MOVED:
                    // The same ball cell at a second place: a motion of room_glass.
                    b.glass({2.5, 0.0, 2.9}, {3.5, 1.0, 3.9}, 0.45);
                    break;
                case Extra::FOG:
                    b.fog({1.25, 0.0, 1.75}, {2.75, 1.5, 3.25});
                    break;
                case Extra::GALLERY:
                    b.glass({0.5, 0.0, 1.0}, {1.5, 1.0, 2.0}, 0.45);
                    b.fog({2.5, 0.0, 2.2}, {3.5, 1.2, 3.2});
                    break;
            }
            // The empty space, with a sphere that holds the room (centre and radius).
            if (sky == Sky::POINT) {
                // The lamp's place a little under the ceiling, its intensity the
                // panel's power (pi Le) over 4 pi.
                a.cells.push_back(empty_space(
                    {2.0, 1.5, 2.5}, 10.0,
                    PointLight{{2.0, 2.9, 2.5}, 0.25 * PANEL_LE}, std::nullopt));
            } else if (sky == Sky::ENVIRONMENT) {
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
