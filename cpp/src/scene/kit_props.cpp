#include "kit_props.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace kit_detail {

        namespace {

            void push(Shell& s, Vec3 a, Vec3 b, Vec3 c, Vec2 ua, Vec2 ub, Vec2 uc) {
                s.p.push_back({a, b, c});
                s.uv.push_back({ua, ub, uc});
            }

            // A smooth curve through (t, value) knots (cubic Hermite, zero slopes).
            Real knots(const std::vector<Vec2>& k, Real t) {
                if (t <= k.front().x) {
                    return k.front().y;
                }
                for (std::size_t i = 1; i < k.size(); ++i) {
                    if (t <= k[i].x) {
                        const Real s = (t - k[i - 1].x) / (k[i].x - k[i - 1].x);
                        const Real w = s * s * (3.0 - 2.0 * s);
                        return k[i - 1].y + (k[i].y - k[i - 1].y) * w;
                    }
                }
                return k.back().y;
            }

            Vec3 vec(Real x, Real y, Real z) {
                return {x, y, z};
            }

            Vec3 rot_x(Vec3 p, Real a) {
                const Real c = std::cos(a), s = std::sin(a);
                return {p.x, p.y * c - p.z * s, p.y * s + p.z * c};
            }
            Vec3 rot_y(Vec3 p, Real a) {
                const Real c = std::cos(a), s = std::sin(a);
                return {p.x * c + p.z * s, p.y, -p.x * s + p.z * c};
            }
            Vec3 rot_z(Vec3 p, Real a) {
                const Real c = std::cos(a), s = std::sin(a);
                return {p.x * c - p.y * s, p.x * s + p.y * c, p.z};
            }

            template <class F>
            Shape map_points(const Shape& s, F f) {
                Shape out = s;
                for (Shell& sh : out.shells) {
                    for (auto& t : sh.p) {
                        for (Vec3& p : t) {
                            p = f(p);
                        }
                    }
                }
                return out;
            }

            Shape one(Shell s) {
                Shape out;
                out.add(std::move(s));
                return out;
            }

            // Ear clipping of the simple counter-clockwise polygon: triangles of indices.
            std::vector<std::array<int, 3>> triangulate(const std::vector<Vec2>& v) {
                std::vector<int> idx(v.size());
                for (std::size_t i = 0; i < v.size(); ++i) {
                    idx[i] = static_cast<int>(i);
                }
                std::vector<std::array<int, 3>> out;
                auto inside = [&](Vec2 p, Vec2 a, Vec2 b, Vec2 c) {
                    return cross(b - a, p - a) >= 0.0 && cross(c - b, p - b) >= 0.0 &&
                           cross(a - c, p - c) >= 0.0;
                };
                int guard = 0;
                while (idx.size() > 3 && guard++ < 100000) {
                    bool clipped = false;
                    for (std::size_t k = 0; k < idx.size(); ++k) {
                        const int ia = idx[(k + idx.size() - 1) % idx.size()], ib = idx[k],
                                  ic = idx[(k + 1) % idx.size()];
                        const Vec2 a = v[static_cast<std::size_t>(ia)], b = v[static_cast<std::size_t>(ib)],
                                   c = v[static_cast<std::size_t>(ic)];
                        if (cross(b - a, c - b) <= 0.0) {
                            continue;  // reflex or flat
                        }
                        bool empty = true;
                        for (const int j : idx) {
                            if (j == ia || j == ib || j == ic) {
                                continue;
                            }
                            const Vec2 p = v[static_cast<std::size_t>(j)];
                            if ((p.x == a.x && p.y == a.y) || (p.x == b.x && p.y == b.y) ||
                                (p.x == c.x && p.y == c.y)) {
                                continue;
                            }
                            if (inside(p, a, b, c)) {
                                empty = false;
                                break;
                            }
                        }
                        if (empty) {
                            out.push_back({ia, ib, ic});
                            idx.erase(idx.begin() + static_cast<long>(k));
                            clipped = true;
                            break;
                        }
                    }
                    if (!clipped) {
                        break;
                    }
                }
                if (idx.size() == 3) {
                    out.push_back({idx[0], idx[1], idx[2]});
                }
                return out;
            }

        }  // namespace

        Shell box_shell(Vec3 lo, Vec3 hi, Real upm) {
            Shell s;
            for (int a = 0; a < 3; ++a) {
                for (const Real sign : {-1.0, 1.0}) {
                    const int b = (a + 1) % 3, c = (a + 2) % 3;
                    Vec3 e[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                    const Vec3 n = sign * e[a];
                    Vec3 o{}, eu{}, ev{};
                    auto set = [&](Vec3& v, int axis, Real val) {
                        (axis == 0 ? v.x : axis == 1 ? v.y : v.z) = val;
                    };
                    set(o, a, sign > 0 ? hi[a] : lo[a]);
                    set(o, b, lo[b]);
                    set(o, c, lo[c]);
                    set(eu, b, hi[b] - lo[b]);
                    set(ev, c, hi[c] - lo[c]);
                    bool swapped = false;
                    if (dot(cross(eu, ev), n) < 0.0) {
                        std::swap(eu, ev);
                        swapped = true;
                    }
                    const Vec3 q[4] = {o, o + eu, o + eu + ev, o + ev};
                    std::array<Vec2, 4> uv{};
                    for (int k = 0; k < 4; ++k) {
                        uv[static_cast<std::size_t>(k)] = {q[k][b] * upm, q[k][c] * upm};
                    }
                    (void)swapped;
                    push(s, q[0], q[1], q[2], uv[0], uv[1], uv[2]);
                    push(s, q[0], q[2], q[3], uv[0], uv[2], uv[3]);
                }
            }
            return s;
        }

        Shell lathe_shell(const std::vector<Vec2>& profile, int segments,
                          const std::function<Real(Real, Real)>& modulation) {
            Shell s;
            s.curved = true;
            std::vector<Real> length(profile.size(), 0.0);
            for (std::size_t i = 1; i < profile.size(); ++i) {
                length[i] = length[i - 1] + std::hypot(profile[i].x - profile[i - 1].x,
                                                         profile[i].y - profile[i - 1].y);
            }
            const Real total = length.back() > 0.0 ? length.back() : Real(1.0);  // a profile of no length: any

            auto at = [&](std::size_t i, int j) {
                const Real ph = 2.0 * PI * (j % segments) / segments;
                const Real r = profile[i].x * (modulation && profile[i].x > 0.0 ? modulation(ph, profile[i].y) : 1.0);
                return vec(r * std::cos(ph), profile[i].y, -r * std::sin(ph));
            };
            for (std::size_t i = 0; i + 1 < profile.size(); ++i) {
                const Real dr = profile[i + 1].x - profile[i].x, dy = profile[i + 1].y - profile[i].y;
                for (int j = 0; j < segments; ++j) {
                    const Real ph = 2.0 * PI * (j + 0.5) / segments;
                    const Vec3 out = vec(dy * std::cos(ph), -dr, -dy * std::sin(ph));
                    const std::array<Vec3, 4> q = {at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)};
                    const std::array<Vec2, 4> uv = {Vec2{Real(Real(j) / segments), Real(length[i] / total)},
                                                    Vec2{Real(Real(j + 1) / segments), Real(length[i] / total)},
                                                    Vec2{Real(Real(j + 1) / segments), Real(length[i + 1] / total)},
                                                    Vec2{Real(Real(j) / segments), Real(length[i + 1] / total)}};
                    for (const std::array<int, 3>& t : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
                        std::array<Vec3, 3> p{q[static_cast<std::size_t>(t[0])], q[static_cast<std::size_t>(t[1])],
                                              q[static_cast<std::size_t>(t[2])]};
                        std::array<Vec2, 3> u{uv[static_cast<std::size_t>(t[0])], uv[static_cast<std::size_t>(t[1])],
                                              uv[static_cast<std::size_t>(t[2])]};
                        const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
                        if (dot(n, n) == 0.0) {
                            continue;
                        }
                        if (dot(n, out) < 0.0) {
                            std::swap(p[1], p[2]);
                            std::swap(u[1], u[2]);
                        }
                        s.p.push_back(p);
                        s.uv.push_back(u);
                    }
                }
            }
            return s;
        }

        Shell cylinder_shell(Real r, Real y0, Real y1, int segments) {
            return lathe_shell({{0.0, y0}, {r, y0}, {r, y1}, {0.0, y1}}, segments);
        }

        Shell sphere_shell(Vec3 c, Real r, int n_lat, int n_lon) {
            Shell s;
            s.curved = true;
            auto ring = [&](int i, int j) {
                const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
                const Real st = i == 0 || i == n_lat ? Real(0.0) : Real(std::sin(th));
                const Real ct = i == 0 ? Real(1.0) : i == n_lat ? Real(-1.0) : Real(std::cos(th));
                return c + vec(r * st * std::cos(ph), r * ct, -r * st * std::sin(ph));
            };
            auto uv = [&](int i, int j) {
                return Vec2{Real(Real(n_lon - j) / n_lon), Real(Real(i) / n_lat)};
            };
            for (int j = 0; j < n_lon; ++j) {
                for (int i = 0; i < n_lat; ++i) {
                    const Vec3 a = ring(i, j), b = ring(i, j + 1), cc = ring(i + 1, j + 1), d = ring(i + 1, j);
                    if (i > 0) {
                        push(s, a, d, cc, uv(i, j), uv(i + 1, j), uv(i + 1, j + 1));
                    } else {
                        push(s, a, d, cc, uv(i, j), uv(i + 1, j), uv(i + 1, j + 1));
                    }
                    if (i < n_lat - 1) {
                        push(s, a, cc, b, uv(i, j), uv(i + 1, j + 1), uv(i, j + 1));
                    }
                    // at the top row the second triangle (a, cc, b) is degenerate (a == b) and
                    // left out; at the bottom row (a, d, cc) has d == cc and is left out below.
                }
            }
            // The bottom row's first triangle has d == cc: drop the zero-area triangles.
            Shell clean;
            clean.curved = true;
            for (std::size_t k = 0; k < s.p.size(); ++k) {
                const Vec3 n = cross(s.p[k][1] - s.p[k][0], s.p[k][2] - s.p[k][0]);
                if (dot(n, n) > 0.0) {
                    clean.p.push_back(s.p[k]);
                    clean.uv.push_back(s.uv[k]);
                }
            }
            return clean;
        }

        Shell torus_shell(Real big, Real small, int ring, int tube) {
            Shell s;
            s.curved = true;
            auto vertex = [&](int i, int j, Vec3& n) {
                const Real u = 2.0 * PI * (i % ring) / ring, v = 2.0 * PI * (j % tube) / tube;
                n = vec(std::cos(v) * std::cos(u), std::sin(v), std::cos(v) * std::sin(u));
                const Real d = big + small * std::cos(v);
                return vec(d * std::cos(u), small * std::sin(v), d * std::sin(u));
            };
            for (int i = 0; i < ring; ++i) {
                for (int j = 0; j < tube; ++j) {
                    Vec3 n0, n1, n2, n3;
                    const Vec3 a = vertex(i, j, n0), b = vertex(i + 1, j, n1), c = vertex(i + 1, j + 1, n2),
                               d = vertex(i, j + 1, n3);
                    const Vec2 uv0{Real(Real(i) / ring), Real(Real(j) / tube)};
                    for (const std::array<int, 3>& t : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
                        const Vec3 q[4] = {a, b, c, d};
                        const Vec3 nn = n0 + n1 + n2 + n3;
                        std::array<Vec3, 3> p{q[t[0]], q[t[1]], q[t[2]]};
                        if (dot(cross(p[1] - p[0], p[2] - p[0]), nn) < 0.0) {
                            std::swap(p[1], p[2]);
                        }
                        s.p.push_back(p);
                        s.uv.push_back({uv0, uv0, uv0});
                    }
                }
            }
            return s;
        }

        Shell extrude_shell(const std::vector<Vec2>& outline, Real z0, Real z1) {
            Shell s;
            const std::size_t n = outline.size();
            Real area = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                area += cross(outline[i], outline[(i + 1) % n]);
            }
            std::vector<Vec2> o = outline;
            if (area < 0.0) {
                std::reverse(o.begin(), o.end());
            }
            auto p3 = [&](Vec2 q, Real z) { return vec(q.x, q.y, z); };
            for (const std::array<int, 3>& t : triangulate(o)) {
                const Vec2 a = o[static_cast<std::size_t>(t[0])], b = o[static_cast<std::size_t>(t[1])],
                           c = o[static_cast<std::size_t>(t[2])];
                push(s, p3(a, z1), p3(b, z1), p3(c, z1), a, b, c);
                push(s, p3(a, z0), p3(c, z0), p3(b, z0), a, c, b);
            }
            for (std::size_t i = 0; i < n; ++i) {
                const Vec2 a = o[i], b = o[(i + 1) % n];
                push(s, p3(a, z0), p3(b, z0), p3(b, z1), {0, 0}, {1, 0}, {1, 1});
                push(s, p3(a, z0), p3(b, z1), p3(a, z1), {0, 0}, {1, 1}, {0, 1});
            }
            return s;
        }

        Shape moved(const Shape& s, Vec3 t) {
            return map_points(s, [&](Vec3 p) { return p + t; });
        }
        Shape turned_x(const Shape& s, Real a) {
            return map_points(s, [&](Vec3 p) { return rot_x(p, a); });
        }
        Shape turned_y(const Shape& s, Real a) {
            return map_points(s, [&](Vec3 p) { return rot_y(p, a); });
        }
        Shape turned_z(const Shape& s, Real a) {
            return map_points(s, [&](Vec3 p) { return rot_z(p, a); });
        }

        Shape vessel(const std::function<Real(Real)>& radius, Real h, Real wall, int rings, int segments) {
            std::vector<Vec2> p;
            p.push_back({0.0, 0.0});
            for (int i = 0; i <= rings; ++i) {
                const Real t = Real(i) / rings;
                p.push_back({radius(t), Real(h * t)});
            }
            for (int i = rings; i >= 0; --i) {
                const Real t = Real(i) / rings;
                const Real y = std::max<Real>(h * t, wall);
                p.push_back({std::max<Real>(radius(t) - wall, 0.2 * radius(t)), y});
                if (y <= wall) {
                    break;
                }
            }
            p.push_back({0.0, wall});
            return one(lathe_shell(p, segments));
        }

        TableParts table(Real w, Real d, Real h, Real t, Real leg_r) {
            TableParts out;
            out.top.add(box_shell(vec(-0.5 * w, h - t, -0.5 * d), vec(0.5 * w, h, 0.5 * d), 1.0));
            const Real ix = 0.5 * w - 0.07, iz = 0.5 * d - 0.07;
            for (int k = 0; k < 4; ++k) {
                const Real x = k & 1 ? ix : -ix, z = k & 2 ? iz : -iz;
                out.legs.add(moved(one(cylinder_shell(leg_r, 0.0, h - t, 48)), vec(x, 0.0, z)));
            }
            return out;
        }

        ChairParts chair() {
            ChairParts c;
            const Real l = 0.0175;
            for (int k = 0; k < 4; ++k) {
                const Real x = k & 1 ? 0.2 : -0.2, z = k & 2 ? 0.2 : -0.2;
                const Real top = z > 0.0 ? 0.95 : 0.42;  // the back legs run up as posts
                c.frame.add(box_shell(vec(x - l, 0.0, z - l), vec(x + l, top, z + l)));
            }
            c.frame.add(box_shell(vec(-0.22, 0.40, -0.22), vec(0.22, 0.45, 0.22)));
            for (int s = 0; s < 3; ++s) {
                const Real y = 0.6 + 0.12 * s;
                c.frame.add(box_shell(vec(-0.1825, y, 0.19), vec(0.1825, y + 0.06, 0.21)));
            }
            c.seat.add(box_shell(vec(-0.2, 0.45, -0.2), vec(0.2, 0.5, 0.18), 2.0));
            return c;
        }

        ArmchairParts armchair(Real w) {
            ArmchairParts a;
            const Real hw = 0.5 * w;
            for (int k = 0; k < 4; ++k) {
                const Real x = k & 1 ? hw - 0.05 : -hw + 0.05, z = k & 2 ? 0.37 : -0.37;
                a.body.add(box_shell(vec(x - 0.03, 0.0, z - 0.03), vec(x + 0.03, 0.08, z + 0.03)));
            }
            a.body.add(box_shell(vec(-hw, 0.08, -0.42), vec(hw, 0.42, 0.42), 2.0));
            a.body.add(box_shell(vec(-hw, 0.42, 0.27), vec(hw, 0.95, 0.42), 2.0));
            a.body.add(box_shell(vec(-hw, 0.42, -0.42), vec(-hw + 0.15, 0.65, 0.27), 2.0));
            a.body.add(box_shell(vec(hw - 0.15, 0.42, -0.42), vec(hw, 0.65, 0.27), 2.0));
            a.cushion.add(box_shell(vec(-hw + 0.15, 0.42, -0.4), vec(hw - 0.15, 0.55, 0.27), 2.0));
            return a;
        }

        LampParts table_lamp() {
            LampParts l;
            l.body.add(lathe_shell({{0.0, 0.0}, {0.1, 0.0}, {0.1, 0.02}, {0.07, 0.04}, {0.03, 0.06},
                                    {0.015, 0.08}, {0.0, 0.08}}, 96));
            l.body.add(cylinder_shell(0.012, 0.08, 0.34, 32));
            l.shade.add(lathe_shell({{0.17, 0.3}, {0.1, 0.5}, {0.094, 0.5}, {0.164, 0.3}, {0.17, 0.3}}, 128));
            l.bulb.add(sphere_shell(vec(0.0, 0.38, 0.0), 0.04, 32, 64));
            return l;
        }

        ColumnParts column(Real h, Real s, int flutes, int segments, int rings) {
            ColumnParts c;
            const Real plinth = 0.18, abacus = 0.12, echinus = 0.18;
            const Real r0 = 0.36 * s, r1 = 0.3 * s;
            c.stone.add(box_shell(vec(-0.5 * s, 0.0, -0.5 * s), vec(0.5 * s, plinth, 0.5 * s), 1.0));
            c.stone.add(box_shell(vec(-0.5 * s, h - abacus, -0.5 * s), vec(0.5 * s, h, 0.5 * s), 1.0));
            // The capital: the flared ring between the shaft and the abacus, a closed solid.
            std::vector<Vec2> cap;
            const Real y_a = h - abacus - echinus;
            cap.push_back({0.0, y_a});
            for (int i = 0; i <= 16; ++i) {
                const Real t = Real(i) / 16.0;
                const Real r = r1 + (0.47 * s - r1) * std::pow(t, 2.2);
                cap.push_back({r, Real(y_a + echinus * t)});
            }
            cap.push_back({0.0, h - abacus});
            c.stone.add(lathe_shell(cap, segments));
            std::vector<Vec2> shaft;
            const Real y0 = plinth, y1 = y_a;
            shaft.push_back({0.0, y0});
            for (int i = 0; i <= rings; ++i) {
                const Real t = Real(i) / rings;
                // entasis: a slight swelling a third of the way up, tapering to the top
                const Real r = r0 + (r1 - r0) * t + 0.02 * s * std::sin(PI * t) * (1.0 - t);
                shaft.push_back({r, Real(y0 + (y1 - y0) * t)});
            }
            shaft.push_back({0.0, y1});
            const Real n = flutes;
            c.shaft.add(lathe_shell(shaft, segments, [n](Real phi, Real) {
                return 1.0 - 0.03 * (0.5 + 0.5 * std::cos(n * phi));
            }));
            return c;
        }

        Shape arch_block(Real width, Real height, Real side, Real z0, Real z1, int arc) {
            std::vector<Vec2> outline;
            const Real r = 0.5 * width - side, cx = 0.5 * width;
            outline.push_back({0.0, 0.0});
            if (side > 0.0) {
                outline.push_back({side, 0.0});
            }
            for (int k = 1; k < arc; ++k) {
                const Real a = PI - PI * k / arc;
                outline.push_back({Real(cx + r * std::cos(a)), Real(r * std::sin(a))});
            }
            if (side > 0.0) {
                outline.push_back({Real(width - side), 0.0});
            }
            outline.push_back({width, 0.0});
            outline.push_back({width, height});
            outline.push_back({0.0, height});
            return one(extrude_shell(outline, z0, z1));
        }

        Shape urn(int segments) {
            const std::vector<Vec2> k = {{0.0, 0.09}, {0.12, 0.12}, {0.45, 0.22}, {0.82, 0.08}, {0.93, 0.09}, {1.0, 0.12}};
            return vessel([k](Real t) { return knots(k, t); }, 0.7, 0.012, 96, segments);
        }

        Shape bottle(Real h, Real r, int segments) {
            const std::vector<Vec2> k = {{0.0, r}, {0.6, r}, {0.8, Real(0.35 * r)}, {1.0, Real(0.33 * r)}};
            return vessel([k](Real t) { return knots(k, t); }, h, 0.004, 64, segments);
        }

        Shape pot(Real r, Real h, int segments) {
            return vessel([r](Real t) { return Real(r * (1.0 - 0.1 * t)); }, h, 0.006, 8, segments);
        }

        Shape bowl(Real r, int segments) {
            return vessel([r](Real t) { return Real(r * (0.45 + 0.55 * std::sin(PI * 0.5 * t))); }, Real(0.45 * r),
                          0.006, 32, segments);
        }

        Shape crate(Real w, Real h, Real d) {
            Shape m;
            const Real hw = 0.5 * w, hd = 0.5 * d, p = 0.025;
            for (int k = 0; k < 4; ++k) {
                const Real x = k & 1 ? hw - p : -hw + p, z = k & 2 ? hd - p : -hd + p;
                m.add(box_shell(vec(x - p, 0.0, z - p), vec(x + p, h, z + p)));
            }
            // The floor lies between the posts (a face in the plane of a post's would be one surface
            // given twice).
            m.add(box_shell(vec(-hw + 2 * p, 0.0, -hd + 2 * p), vec(hw - 2 * p, 0.015, hd - 2 * p), 2.0));
            for (int s = 0; s < 3; ++s) {
                const Real y0 = 0.03 + s * (h - 0.03) / 3.0, y1 = y0 + 0.7 * (h - 0.03) / 3.0;
                m.add(box_shell(vec(-hw + 2 * p, y0, -hd), vec(hw - 2 * p, y1, -hd + 0.012), 2.0));
                m.add(box_shell(vec(-hw + 2 * p, y0, hd - 0.012), vec(hw - 2 * p, y1, hd), 2.0));
                m.add(box_shell(vec(-hw, y0, -hd + 2 * p), vec(-hw + 0.012, y1, hd - 2 * p), 2.0));
                m.add(box_shell(vec(hw - 0.012, y0, -hd + 2 * p), vec(hw, y1, hd - 2 * p), 2.0));
            }
            return m;
        }

        Shape stool(Real h, Real r) {
            Shape m;
            m.add(cylinder_shell(r, h - 0.04, h, 96));
            for (int k = 0; k < 3; ++k) {
                const Real a = 2.0 * PI * k / 3.0;
                m.add(moved(one(cylinder_shell(0.018, 0.0, h - 0.04, 24)),
                            vec(0.7 * r * std::cos(a), 0.0, 0.7 * r * std::sin(a))));
            }
            m.add(moved(one(torus_shell(0.62 * r, 0.012, 64, 16)), vec(0.0, 0.3 * h, 0.0)));
            return m;
        }

        Shape hammer_head() {
            return one(box_shell(vec(0.24, 0.0, -0.02), vec(0.27, 0.04, 0.06)));
        }

        Shape hammer_handle() {
            return moved(turned_z(one(cylinder_shell(0.014, 0.0, 0.26, 32)), -0.5 * PI), vec(0.0, 0.02, 0.02));
        }

        Shape spanner(Real length) {
            const Real L = length;
            const std::vector<Vec2> outline = {{0.0, -0.012}, {Real(L - 0.05), -0.012}, {Real(L - 0.04), -0.025},
                                               {L, -0.025}, {L, -0.008}, {Real(L - 0.025), -0.008},
                                               {Real(L - 0.025), 0.008}, {L, 0.008}, {L, 0.025},
                                               {Real(L - 0.04), 0.025}, {Real(L - 0.05), 0.012}, {0.0, 0.012}};
            return turned_x(one(extrude_shell(outline, 0.0, 0.008)), -0.5 * PI);
        }

    }  // namespace kit_detail

}  // namespace bolt
