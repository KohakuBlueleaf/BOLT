// The reading room of the scene kit (docs/implementation.md 10.1), in the kit's cutting.
#include "kit_complex.hpp"
#include <cmath>
#include "bolt/scene/vertex_normals.hpp"
#include "kit.hpp"
#include "props.hpp"
#include "kit_complex_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_complex_detail;

    namespace {

        Tex stripes_texture(Kit& k, int size, int count, Rgb a, Rgb b, bool vertical) {
            return make_texture(
                k, size, [=](Real u, Real v) { return static_cast<int>((vertical ? u : v) * count) % 2 == 0 ? a : b; });
        }

        int planks_normal(Kit& k, int size, int planks, Real strength) {
            return normal_texture(k, size, [=](Real u, Real v) {
                const Real fu = u * planks - std::floor(u * planks);
                const Real edge = fu < 0.04 ? -1.0 : fu > 0.96 ? 1.0 : 0.0;
                const Real grain = 0.1 * std::cos(2.0 * PI * (6.0 * v + 4.0 * fu));
                return Vec2{Real(0.5 * strength * edge), Real(0.5 * strength * grain)};
            });
        }

        constexpr Real BOARD_Y[5] = {0.0, 0.48, 0.96, 1.44, 1.97};

    }  // namespace

    Scene kit_reading_room(int w, int h) {
        Builder b("reading_room");
        Kit& k = b.k;
        Materials m{k};
        const Tex wood_tex = wood_texture(k, 512, {0.55, 0.36, 0.2}, {0.28, 0.15, 0.07}, 8, 11);
        const int floor_m = m.with_normal(m.plastic(0.45, wood_tex), planks_normal(k, 512, 8, 6.0), 1.0);
        const int wall_m = m.textured(noise_texture(k, 256, 8.0, {0.72, 0.69, 0.63}, {0.8, 0.77, 0.71}, 21));
        const int blue_m = m.diffuse({0.33, 0.42, 0.55});
        const int ceiling_m = m.diffuse({0.82, 0.82, 0.8});
        const int dark_wood = m.plastic(0.4, wood_texture(k, 256, {0.35, 0.2, 0.1}, {0.15, 0.08, 0.04}, 3, 4));

        // The shell: floor, ceiling, walls; a window in the west wall, a doorway in the partition.
        k.slab("floor", vec(-3.0 - T, -T, -5.0 - T), vec(3.0 + T, 0.0, 2.5 + T), floor_m, 0.6);
        k.slab("ceiling", vec(-3.0 - T, H, -5.0 - T), vec(3.0 + T, H + T, 2.5 + T), ceiling_m);
        k.wall("south", vec(-3.0 - T, 0.0, 2.5), vec(3.0 + T, H, 2.5 + T), 0, {}, wall_m, 1.0);
        k.wall("east", vec(3.0, 0.0, -2.5), vec(3.0 + T, H, 2.5), 2, {}, wall_m, 1.0);
        k.wall("west", vec(-3.0 - T, 0.0, -2.5), vec(-3.0, H, 2.5), 2, {{-1.2, 0.8, 0.85, 2.3}}, wall_m, 1.0);
        k.wall("partition", vec(-3.0 - T, 0.0, -2.5 - T), vec(3.0 + T, H, -2.5), 0, {{-2.3, -1.3, 0.0, 2.15}}, wall_m,
               1.0);
        k.wall("west2", vec(-3.0 - T, 0.0, -5.0), vec(-3.0, H, -2.5 - T), 2, {}, blue_m);
        k.wall("north2", vec(-3.0 - T, 0.0, -5.0 - T), vec(0.0 + T, H, -5.0), 0, {}, blue_m);
        k.wall("east2", vec(0.0, 0.0, -5.0), vec(0.0 + T, H, -2.5 - T), 2, {}, blue_m);

        // The dining table and five chairs.
        const TableParts table = kit_detail::table(1.6, 0.9, 0.75, 0.04, 0.03);
        Builder::Asset table_a;
        table_a.parts = {{table.top, dark_wood}, {table.legs, dark_wood}};
        b.place(exact(table_a, vec(-0.8, 0.0, -0.45), vec(0.8, 0.75, 0.45)), vec(0.6, 0.0, 0.2), 0, "dining_table");
        const ChairParts chair = kit_detail::chair();
        const int cushion = m.textured(stripes_texture(k, 128, 8, {0.6, 0.15, 0.1}, {0.75, 0.6, 0.4}, true));
        Builder::Asset chair_a;
        chair_a.parts = {{chair.frame, dark_wood}, {chair.seat, cushion}};
        chair_a = exact(chair_a, vec(-0.22, 0.0, -0.22), vec(0.22, 0.95, 0.22));
        b.place(chair_a, vec(0.2, 0.0, 0.89), 0, "chair_0");
        b.place(chair_a, vec(1.0, 0.0, 0.89), 0, "chair_1");
        b.place(chair_a, vec(0.2, 0.0, -0.49), 2, "chair_2");
        b.place(chair_a, vec(1.0, 0.0, -0.49), 2, "chair_3");
        b.place(chair_a, vec(1.64, 0.0, 0.2), 1, "chair_4");

        // On the table: a glass vase and a metal bowl with fruit, each its own cell on the top.
        const Shape vase = vessel([](Real t) { return Real(0.05 + 0.06 * std::sin(PI * (0.15 + 0.8 * t)) - 0.02 * t); },
                                  0.34, 0.006, 128, 256);
        b.place(margin(one(vase, m.glass({0.85, 0.95, 0.9})), 0.01), vec(0.25, 0.75, 0.25), 0, "vase");
        Shape fruit;
        fruit.add(sphere_shell(vec(0.03, 0.053, 0.0), 0.045, 48, 96));
        fruit.add(sphere_shell(vec(-0.05, 0.05, 0.03), 0.04, 48, 96));
        fruit.add(sphere_shell(vec(-0.01, 0.052, -0.06), 0.042, 48, 96));
        Builder::Asset bowl_a;
        bowl_a.parts = {{kit_detail::bowl(0.16, 192), m.metal({0.95, 0.75, 0.5}, 0.15)},
                        {fruit, m.plastic({0.85, 0.3, 0.05}, 0.35)}};
        b.place(margin(bowl_a, 0.01), vec(0.95, 0.75, 0.1), 0, "fruit_bowl");

        // The shelves (one against the partition, one against the north wall of the second
        // room) and the books in rows on their boards.
        Builder::Asset side_a = exact(one(box_shape(vec(-0.015, 0.0, -0.175), vec(0.015, 2.0, 0.175), 2.0), dark_wood),
                                      vec(-0.015, 0.0, -0.175), vec(0.015, 2.0, 0.175));
        Builder::Asset board_a = exact(one(box_shape(vec(-0.97, 0.0, -0.175), vec(0.97, 0.03, 0.175), 2.0), dark_wood),
                                       vec(-0.97, 0.0, -0.175), vec(0.97, 0.03, 0.175));
        // A shelf's two inner faces are shared by a side and the boards (and the first book of a row stands on
        // the left one): each is one number, written once per shelf, handed to every region that has the face.
        const Real shelf_x[2] = {1.6, -1.6};
        const Real inner_l[2] = {Real(shelf_x[0] - 0.97), Real(shelf_x[1] - 0.97)},
                   inner_r[2] = {Real(shelf_x[0] + 0.97), Real(shelf_x[1] + 0.97)};
        int shelf_count = 0;
        auto place_shelf = [&](Real cz) {
            const int s = shelf_count;
            const Real cx = shelf_x[s];
            const std::string n = "shelf" + std::to_string(shelf_count++);
            b.place(side_a, vec(cx - 0.985, 0.0, cz), 0, n + "_side_l", {{0, true, inner_l[s]}});
            b.place(side_a, vec(cx + 0.985, 0.0, cz), 0, n + "_side_r", {{0, false, inner_r[s]}});
            for (int i = 0; i < 5; ++i) {
                b.place(board_a, vec(cx, BOARD_Y[i], cz), 0, n + "_board_" + std::to_string(i),
                        {{0, false, inner_l[s]}, {0, true, inner_r[s]}});
            }
        };
        place_shelf(-2.5 + 0.175);
        place_shelf(-5.0 + 0.175);
        const Real bh[3] = {0.28, 0.24, 0.3}, bt[3] = {0.035, 0.03, 0.045}, bd[3] = {0.2, 0.17, 0.21};
        const Rgb bc[3] = {{0.45, 0.08, 0.06}, {0.08, 0.18, 0.35}, {0.55, 0.48, 0.3}};
        Builder::Asset book[9];
        Real thick[9];
        for (int size = 0; size < 3; ++size) {
            for (int c = 0; c < 3; ++c) {
                const int idx = 3 * size + c;
                book[idx] =
                    exact(one(box_shape(vec(0.0, 0.0, -0.5 * bd[size]), vec(bt[size], bh[size], 0.5 * bd[size]), 4.0),
                              m.plastic(bc[c], 0.55)),
                          vec(0.0, 0.0, -0.5 * bd[size]), vec(bt[size], bh[size], 0.5 * bd[size]));
                thick[idx] = bt[size];
            }
        }
        int book_count = 0;
        auto book_row = [&](Real x0, Real y, Real z, int count, int seed) {
            Real x = x0;
            for (int i = 0; i < count; ++i) {
                const int idx = (i * 7 + seed * 5 + (i * i) % 3) % 9;
                b.place(book[idx], vec(x, y, z), 0, "book_" + std::to_string(book_count++));
                x += thick[idx];
            }
            return x;
        };
        const Shape jar = vessel([](Real t) { return Real(0.06 + 0.015 * t); }, 0.16, 0.005, 8, 128);
        const Builder::Asset jar_a = margin(one(jar, m.plastic({0.2, 0.45, 0.5}, 0.1)), 0.005);
        int jar_count = 0;
        for (int bi = 0; bi < 4; ++bi) {
            const Real y = BOARD_Y[bi] + 0.03;
            const Real x = book_row(inner_l[0], y, -2.5 + 0.175, 14 + 3 * (bi % 2), bi);
            b.place(jar_a, vec(x + 0.25, y, -2.5 + 0.175), 0, "jar_" + std::to_string(jar_count++));
            book_row(x + 0.45, y, -2.5 + 0.175, 8, bi + 4);
            if (bi < 3) {
                const Real x2 = book_row(inner_l[1], y, -5.0 + 0.175, 10 + bi, bi + 7);
                b.place(jar_a, vec(x2 + 0.3, y, -5.0 + 0.175), 0, "jar_" + std::to_string(jar_count++));
            }
        }

        // The reading corner: an armchair against the west wall, a side table, a lamp on it.
        const int fabric = m.textured(noise_texture(k, 128, 30.0, {0.25, 0.33, 0.2}, {0.35, 0.45, 0.28}, 31));
        const ArmchairParts arm = kit_detail::armchair(0.8);
        Builder::Asset arm_a;
        arm_a.parts = {{arm.body, fabric}, {arm.cushion, m.diffuse({0.6, 0.52, 0.38})}};
        arm_a = exact(arm_a, vec(-0.4, 0.0, -0.42), vec(0.4, 0.95, 0.42));
        // The armchair and the side table touch: the plane z = side_edge is one number for both.
        const Real side_z = 0.95, side_edge = side_z + 0.25;
        b.place(arm_a, vec(-2.58, 0.0, 1.6), 3, "armchair_0", {{2, false, side_edge}});
        const TableParts side = kit_detail::table(0.5, 0.5, 0.55, 0.03, 0.02);
        Builder::Asset side_t;
        side_t.parts = {{side.top, dark_wood}, {side.legs, dark_wood}};
        b.place(exact(side_t, vec(-0.25, 0.0, -0.25), vec(0.25, 0.55, 0.25)), vec(-2.6, 0.0, side_z), 0, "side_table",
                {{2, true, side_edge}});
        const LampParts lamp = kit_detail::table_lamp();
        Builder::Asset lamp_a;
        lamp_a.parts = {{lamp.body, m.metal({0.7, 0.6, 0.4}, 0.3)},
                        {lamp.shade, m.diffuse({0.85, 0.8, 0.65})},
                        {lamp.bulb, m.emissive({1.0, 0.8, 0.55}, 60.0)}};
        b.place(margin(lamp_a, 0.005), vec(-2.6, 0.55, side_z), 0, "table_lamp");

        // The second room: a rug and the same armchair on it, facing its shelf.
        const Tex rug_tex = stripes_texture(k, 256, 10, {0.55, 0.1, 0.08}, {0.8, 0.65, 0.35}, false);
        b.place(exact(one(box_shape(vec(-1.0, 0.0, -0.7), vec(1.0, 0.01, 0.7), 0.5), m.textured(rug_tex)),
                      vec(-1.0, 0.0, -0.7), vec(1.0, 0.01, 0.7)),
                vec(-1.4, 0.0, -3.8), 0, "rug");
        b.place(arm_a, vec(-1.0, 0.01, -3.45), 0, "armchair_1");

        // Paintings: thin boards on the walls.
        const int art = m.plastic(0.6, noise_texture(k, 256, 3.0, {0.75, 0.35, 0.1}, {0.1, 0.3, 0.6}, 41));
        const Builder::Asset art_a = exact(one(box_shape(vec(0.0, -0.4, -0.5), vec(0.03, 0.4, 0.5), 1.0), art),
                                           vec(0.0, -0.4, -0.5), vec(0.03, 0.4, 0.5));
        b.place(art_a, vec(-3.0, 1.7, 1.6), 0, "painting_0");
        b.place(art_a, vec(-3.0, 1.5, -3.8), 0, "painting_1");

        // The sun through the window (irradiance 6 x (1 .9 .75)) and the sky.
        const Vec3 sun = normalize(vec(0.75, -0.5, -0.43));
        k.scene.directionals.push_back({sun, {6.0, 5.4, 4.5}, 0.0});
        sky_map(k.scene, 512, 256, {0.2, 0.35, 0.8}, {0.75, 0.8, 0.9}, {0.2, 0.18, 0.15}, -1.0 * sun, 0.12,
                {3.0, 2.5, 1.8}, 0.8);
        k.camera({2.6, 1.5, 2.2}, {-2.0, 1.0, -2.4}, 55.0, w, h);
        return b.done();
    }

}  // namespace bolt
