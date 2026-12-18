#include "formula_certificate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <utility>

#include "formula_leaving.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace detail {

        const char* reason_name(Reason r) {
            switch (r) {
                case Reason::CERTIFIED:
                    return "certified";
                case Reason::MEDIUM:
                    return "the cell holds a medium";
                case Reason::NO_PLACE:
                    return "not a surface event";
                case Reason::NOT_LAMBERT:
                    return "not one Lambert base (mirror, glTF law)";
                case Reason::COAT:
                    return "a clear coat";
                case Reason::COVERAGE:
                    return "coverage below 1 or varying";
                case Reason::EMISSION:
                    return "emission";
                case Reason::TEXTURE:
                    return "textured base colour";
                case Reason::NORMAL_MAP:
                    return "normal map";
                case Reason::ONE_SIDED_BACK:
                    return "back of a one-sided surface";
                case Reason::NORMALS_DIFFER:
                    return "normals differ";
                case Reason::NO_PATCH:
                    return "no patch holds the point";
                case Reason::COUNT:
                    break;
            }
            return "";
        }

        Reason certify_event(const CertificateContext& c, const Handle& handle, DiffuseSurfacePoint* out,
                             EventPlace* where) {
            // THE KIND DECIDES BY ITS OWN MATERIAL RECORD, never from `density`, from the number of lines or from the
            // normals alone. A medium's items before the event belong to the answer of a cell that holds one.
            if (c.medium) {
                return Reason::MEDIUM;
            }
            EventPlace ep;
            if (c.place == nullptr || !*c.place || !(*c.place)(handle, &ep) || ep.piece < 0 ||
                ep.piece >= static_cast<int>(c.pieces->size())) {
                return Reason::NO_PLACE;
            }
            if (where != nullptr) {
                *where = ep;
            }
            const Piece& pc = (*c.pieces)[static_cast<std::size_t>(ep.piece)];
            const Material& m = c.scene->materials[static_cast<std::size_t>(pc.material)];
            const Triangle& tri = c.scene->triangles[static_cast<std::size_t>(pc.triangle)];
            // One opaque Lambert base and nothing further: every other line, lobe or term is another event.
            if (m.gltf || m.mirror) {
                return Reason::NOT_LAMBERT;
            }
            if (m.coat.present()) {
                return Reason::COAT;
            }
            if (m.opacity.partial()) {
                return Reason::COVERAGE;
            }
            if (m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0) {
                return Reason::EMISSION;
            }
            if (m.base_texture >= 0) {
                return Reason::TEXTURE;
            }
            if (m.normal.present()) {
                return Reason::NORMAL_MAP;
            }
            if (ep.back && !tri.two_sided) {
                return Reason::ONE_SIDED_BACK;
            }
            // The triangle kind cuts a direction whose side by the law's normal and by the side's disagree (it gives
            // the line weight 0 and the kernel nothing): the indicator is not part of this version's guarantee, so a
            // surface whose two normals differ is not certified.
            if (ep.shaded || !(ep.law_normal.x == ep.geometric_normal.x && ep.law_normal.y == ep.geometric_normal.y &&
                               ep.law_normal.z == ep.geometric_normal.z)) {
                return Reason::NORMALS_DIFFER;
            }
            if (c.patches == nullptr) {
                return Reason::NO_PATCH;
            }
            // The patch that holds the point: a surface lying in a face is cut by the entry piece the arrival
            // enters or leaves by (the arrival's own direction says which).
            int entry_piece = -1;
            if (pc.face >= 0) {
                bool leaves = false;
                const int in = c.locator->find(
                    pc.face, c.geometry->faces[static_cast<std::size_t>(pc.face)].coords(ep.point), ep.along, &leaves);
                entry_piece = in < 0   ? -1
                              : leaves ? c.entries->out_ref[static_cast<std::size_t>(in)].piece
                                       : c.entries->in_ref[static_cast<std::size_t>(in)].piece;
            }
            const int side = ep.back ? -1 : 1;
            const int p = c.patches->find(ep.piece, side, ep.point, entry_piece);
            if (p < 0 || c.patches->patch(p).box || c.patches->patch(p).surface < 0) {
                return Reason::NO_PATCH;
            }
            if (out != nullptr) {
                out->surface = c.patches->patch(p).surface;
                out->chart = c.patches->patch(p).chart;
                out->side = side;
                out->point = ep.point;
                out->geometric_normal = ep.geometric_normal;
                out->law_normal = ep.law_normal;
                out->reflectance = m.rho;
            }
            return Reason::CERTIFIED;
        }

        namespace {

            struct Discard : Receiver {
                void add(const Unknown&, Colour) override {}
            };

            // The event of the piece at the patch's leaving place, by the cell's own answer (the way `surface_handle`
            // of the kind makes a handle, with the whole answer kept): a line from above the side, back along the
            // normal, or entering by the face a surface lying in it. False where nothing meets the piece there.
            bool probe_event(const RayPart& rays, const CertificateContext& c, int index, Vec3 point, Vec3 normal,
                             Real reach, Answer* answer) {
                const Piece& piece = (*c.pieces)[static_cast<std::size_t>(index)];
                Discard discard;
                Line probe;
                probe.carries = Line::Carries::LIGHT;
                probe.weight = {1.0, 1.0, 1.0};
                if (piece.face >= 0) {
                    const FaceGeometry& f = c.geometry->faces[static_cast<std::size_t>(piece.face)];
                    probe.start = Line::Start::ENTER;
                    probe.face = piece.face;
                    probe.st = f.coords(point);
                    probe.direction = -1.0 * f.normal();
                } else {
                    probe.start = Line::Start::INSIDE;
                    probe.origin = point + reach * normal;
                    probe.direction = -1.0 * normal;
                }
                *answer = rays.answer(probe, discard);
                return answer->kind == Answer::Kind::EVENT && static_cast<int>(answer->visibility.key) == index;
            }

            Vec3 any_tangent(Vec3 n) {
                const Vec3 a = std::abs(n.x) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
                return normalize(cross(n, a));
            }

            // The text of a comparison of a density value with the expected one, a channel each: the ratio over the
            // channels the expectation is above 0 in, "0 = 0" where both are 0, else the two numbers.
            std::string compare(Colour value, Colour expected) {
                char buf[160];
                Real lo = std::numeric_limits<Real>::max(), hi = std::numeric_limits<Real>::lowest();
                bool any = false, mismatch = false;
                const Real v[3] = {value.x, value.y, value.z}, e[3] = {expected.x, expected.y, expected.z};
                for (int k = 0; k < 3; ++k) {
                    if (e[k] > 0.0) {
                        any = true;
                        lo = std::min(lo, v[k] / e[k]);
                        hi = std::max(hi, v[k] / e[k]);
                    } else if (v[k] != 0.0) {
                        mismatch = true;
                    }
                }
                if (mismatch) {
                    std::snprintf(buf, sizeof buf, "value (%.3g %.3g %.3g) where 0 expected", double(v[0]),
                                  double(v[1]), double(v[2]));
                } else if (!any) {
                    std::snprintf(buf, sizeof buf, "0 = 0");
                } else {
                    std::snprintf(buf, sizeof buf, "ratio %.6f..%.6f", double(lo), double(hi));
                }
                return buf;
            }

        }  // namespace

        std::string certificate_account(const CertificateContext& c, const RayPart& rays, const std::string& name,
                                        int l_u) {
            const PatchSet& patches = *c.patches;
            long counts[static_cast<int>(Reason::COUNT)] = {};
            long not_uniform = 0, probes = 0, missed = 0;
            std::set<std::pair<int, int>> surfaces;  // (surface, side) of the certified events
            std::set<int> surface_numbers;
            std::string text;
            int shown = 0, shown_differ = 0, shown_no_patch = 0;
            char buf[512];
            for (int p = 0; p < patches.count(); ++p) {
                const Patch& patch = patches.patch(p);
                if (patch.box) {
                    continue;
                }
                const LeavingPlace place =
                    leaving_place(patches, *c.pieces, patches.leaving_first(p), 0, 1, Vec2{0.5, 0.5});
                if (place.piece < 0) {
                    continue;
                }
                ++probes;
                Answer a;
                bool met = false;
                for (const Real reach : {place.reach, Real(0.01) * place.reach}) {
                    met = probe_event(rays, c, place.piece, place.origin, place.normal, reach, &a);
                    if (met) {
                        break;
                    }
                }
                if (!met) {
                    ++missed;
                    continue;
                }
                DiffuseSurfacePoint cert;
                EventPlace ep;
                const Reason why = certify_event(c, a.handle, &cert, &ep);
                ++counts[static_cast<int>(why)];
                if (why == Reason::CERTIFIED) {
                    surfaces.insert({cert.surface, cert.side});
                    surface_numbers.insert(cert.surface);
                    if (!patch.uniform) {
                        ++not_uniform;
                    }
                    if (shown < 3) {
                        ++shown;
                        // THE IDENTITY ITSELF: the density the cell gives at directions against the certificate's.
                        const Vec3 n = cert.law_normal, t = any_tangent(n);
                        std::string line;
                        for (const Real degrees : {0.0, 40.0, 70.0, 85.0, 100.0}) {
                            const Real th = degrees * PI / 180.0;
                            const Vec3 w = std::cos(th) * n + std::sin(th) * t;
                            const LawDensity d = rays.density ? rays.density(a.handle, w) : LawDensity{};
                            const Real cosine =
                                std::max<Real>(0.0, dot(n, w)) * (dot(cert.geometric_normal, w) > 0.0 ? 1.0 : 0.0);
                            const Colour expected = (cosine / PI) * cert.reflectance;
                            std::snprintf(buf, sizeof buf, "%s%.0f deg: %s%s", line.empty() ? "" : "; ",
                                          double(degrees), d.known ? "" : "density unknown, ",
                                          compare(d.value, expected).c_str());
                            line += buf;
                        }
                        std::snprintf(buf, sizeof buf,
                                      "    certified event %d: surface %d side %+d, reflectance (%.4f %.4f %.4f); the "
                                      "answer's lines %d, value %s, "
                                      "segment_row_items %d, handle lines %d; density against rho / pi x max(0, n . "
                                      "omega) x 1[n_geom . omega > 0]: ",
                                      shown, cert.surface, cert.side, double(cert.reflectance.x),
                                      double(cert.reflectance.y), double(cert.reflectance.z), a.lines,
                                      a.value ? "present" : "none", a.segment_row_items, a.handle.lines);
                        text += buf + line + "\n";
                    }
                } else if (why == Reason::NO_PATCH && shown_no_patch < 4) {
                    ++shown_no_patch;
                    // WHERE THE LOOKUP FAILED: the piece, the face it lies in, the entry the arrival's direction finds
                    // there.
                    const Piece& pc = (*c.pieces)[static_cast<std::size_t>(ep.piece)];
                    int entry_piece = -1, in = -2;
                    bool leaves = false;
                    Vec2 st{};
                    if (pc.face >= 0) {
                        st = c.geometry->faces[static_cast<std::size_t>(pc.face)].coords(ep.point);
                        in = c.locator->find(pc.face, st, ep.along, &leaves);
                        entry_piece = in < 0   ? -1
                                      : leaves ? c.entries->out_ref[static_cast<std::size_t>(in)].piece
                                               : c.entries->in_ref[static_cast<std::size_t>(in)].piece;
                    }
                    std::snprintf(buf, sizeof buf,
                                  "    no patch holds the point, probe %d: piece %d (face %d), side %+d, locator entry "
                                  "%d (%s), entry piece %d, face point (%.6f %.6f), "
                                  "point (%.6f %.6f %.6f), arrival direction (%.4f %.4f %.4f); the patch's own leaving "
                                  "place is that point\n",
                                  shown_no_patch, ep.piece, pc.face, ep.back ? -1 : 1, in,
                                  leaves ? "an out-entry" : "an in-entry", entry_piece, double(st.x), double(st.y),
                                  double(ep.point.x), double(ep.point.y), double(ep.point.z), double(ep.along.x),
                                  double(ep.along.y), double(ep.along.z));
                    text += buf;
                } else if (why == Reason::NORMALS_DIFFER && shown_differ < 2) {
                    ++shown_differ;
                    // WHAT THE KIND REALLY DOES where the law's cosine is above the surface and the side's below: its
                    // density, and its field-law line's weights.
                    const Real rho_x = c.scene
                                           ->materials[static_cast<std::size_t>(
                                               (*c.pieces)[static_cast<std::size_t>(place.piece)].material)]
                                           .rho.x;
                    const Vec3 nl = ep.law_normal, ng = ep.geometric_normal;
                    std::string line;
                    // Directions in the plane of the two normals between the side's surface and the law's: omega at the
                    // angle 90 + k alpha / 4 degrees from the side's normal toward the law's normal (alpha the angle
                    // between them), where n_geom . omega < 0 and n_law . omega > 0.
                    const Real cos_alpha = std::min<Real>(1.0, dot(nl, ng));
                    const Real alpha = std::acos(cos_alpha);
                    const Vec3 across = nl - cos_alpha * ng;
                    if (length(across) > 0.0) {
                        const Vec3 tn = normalize(across);
                        for (const Real quarter : {1.0, 2.0, 3.0}) {
                            const Real phi = 0.5 * PI + 0.25 * quarter * alpha;
                            const Vec3 w = std::cos(phi) * ng + std::sin(phi) * tn;
                            const LawDensity d = rays.density ? rays.density(a.handle, w) : LawDensity{};
                            const Colour expected =
                                (std::max<Real>(0.0, dot(nl, w)) / PI) * Colour{rho_x, rho_x, rho_x};
                            std::snprintf(buf, sizeof buf, "%sn_law . omega %.2e, n_geom . omega %.2e: %s%s",
                                          line.empty() ? "" : "; ", double(dot(nl, w)), double(dot(ng, w)),
                                          d.known ? "" : "density unknown, ",
                                          compare(Colour{d.value.x, 0, 0}, Colour{expected.x, 0, 0}).c_str());
                            line += buf;
                        }
                    }
                    // The field-law line's draws (the lattice of the kind): those that go below the side's surface.
                    int below = 0, below_zero = 0, total = 0;
                    const int field_line = std::max(a.handle.lines, 0);
                    constexpr int DRAWS = 256;
                    (void)l_u;
                    for (int u = 0; u < DRAWS; ++u) {
                        for (int v = 0; v < DRAWS; ++v) {
                            const LineDraw d =
                                rays.line(a.handle, field_line, Vec2{Real((u + 0.5) / DRAWS), Real((v + 0.5) / DRAWS)});
                            ++total;
                            if (dot(ng, d.direction) < 0.0) {
                                ++below;
                                below_zero += (d.weight.x == 0.0 && d.weight.y == 0.0 && d.weight.z == 0.0) ? 1 : 0;
                            }
                        }
                    }
                    std::snprintf(buf, sizeof buf,
                                  "    not certified (normals differ) event %d: the kind's density against rho / pi x "
                                  "n_law . omega at directions with "
                                  "n_law . omega > 0 and n_geom . omega < 0: %s; of the field-law line's %d lattice "
                                  "draws, %d fall where n_geom . omega < 0 and %d of them "
                                  "carry weight 0 (the cut, not renormalised)\n",
                                  shown_differ, line.empty() ? "no such direction sampled" : line.c_str(), total, below,
                                  below_zero);
                    text += buf;
                }
            }
            std::string head = "formula certificates of cell '" + name +
                               "' (one event at every side of every surface patch: " + std::to_string(probes) +
                               " probes, " + std::to_string(missed) + " met no piece there): certified " +
                               std::to_string(counts[0]) + " (" + std::to_string(surface_numbers.size()) +
                               " surfaces, " + std::to_string(surfaces.size()) + " (surface, side) pairs" +
                               (not_uniform > 0 ? ", " + std::to_string(not_uniform) + " ON A PATCH THAT IS NOT UNIFORM"
                                                : std::string()) +
                               ")";
            for (int r = 1; r < static_cast<int>(Reason::COUNT); ++r) {
                if (counts[r] > 0) {
                    head += "; not certified, " + std::string(reason_name(static_cast<Reason>(r))) + ": " +
                            std::to_string(counts[r]);
                }
            }
            return head + "\n" + text;
        }

    }  // namespace detail

}  // namespace bolt
