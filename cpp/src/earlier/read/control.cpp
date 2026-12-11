#include "bolt/earlier/read/control.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/scene/material_rules.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/frontend/triangles/surface_law.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/point_data.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/medium.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/shaded_surface.hpp"
#include "bolt/material/shading.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {

        // The interval [*t0, *t1] of o + t d, 0 <= t <= t_max, inside the region (cut by
        // its planes): false when it is empty.
        bool region_interval(const Region& r, Vec3 o, Vec3 d, Real t_max, Real* t0,
                             Real* t1) {
            Real lo = 0.0, hi = t_max;
            for (int f = 0; f < r.face_count(); ++f) {
                const Region::Plane p = r.plane(f);
                const Real dn = dot(p.normal, d);
                const Real s = dot(p.normal, o - p.point);
                if (dn == 0.0) {
                    if (s > 0.0) {
                        return false;
                    }
                    continue;
                }
                const Real t = -s / dn;
                if (dn < 0.0) {
                    lo = std::max(lo, t);
                } else {
                    hi = std::min(hi, t);
                }
            }
            *t0 = lo;
            *t1 = hi;
            return lo < hi;
        }

        // True if the ray may meet the box [lo, hi] (inclusive; the box is a cull
        // only).
        bool may_meet(Vec3 o, Vec3 d, Vec3 lo, Vec3 hi) {
            Real t0 = 0.0, t1 = std::numeric_limits<Real>::infinity();
            for (int a = 0; a < 3; ++a) {
                if (d[a] == 0.0) {
                    if (o[a] < lo[a] || o[a] > hi[a]) {
                        return false;
                    }
                    continue;
                }
                Real ta = (lo[a] - o[a]) / d[a], tb = (hi[a] - o[a]) / d[a];
                if (ta > tb) {
                    std::swap(ta, tb);
                }
                t0 = std::max(t0, ta);
                t1 = std::min(t1, tb);
            }
            return t0 <= t1;
        }

        // The barycentric weights of the point p of the plane of triangle t (the corners'
        // order).
        Vec3 barycentric(const std::array<Vec3, 3>& t, Vec3 p) {
            const Vec3 v0 = t[1] - t[0], v1 = t[2] - t[0], v2 = p - t[0];
            const Real d00 = dot(v0, v0), d01 = dot(v0, v1), d11 = dot(v1, v1);
            const Real d20 = dot(v2, v0), d21 = dot(v2, v1);
            const Real den = d00 * d11 - d01 * d01;
            const Real v = (d11 * d20 - d01 * d21) / den;
            const Real w = (d00 * d21 - d01 * d20) / den;
            return {Real(1.0 - v - w), v, w};
        }

        // The lobes' normals of a dielectric at the point p of triangle i hit along the viewer's
        // wo: on the facing geometric normal's side, from the interpolated vertex normals.
        ShadingNormals normals_at(const Triangle& t, Vec3 facing, Vec3 p, Vec3 wo) {
            const Vec3 w = barycentric(t.p, p);
            const Vec3 ns =
                normalize(w.x * t.normal[0] + w.y * t.normal[1] + w.z * t.normal[2]);
            return shading_normals(facing, ns, wo);
        }

        // A frame about the unit vector n.
        Frame frame_about(Vec3 n) {
            const Vec3 a = std::abs(n.x) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            const Vec3 t1 = normalize(cross(a, n));
            return {t1, cross(n, t1), n};
        }

    }  // namespace

    std::string unread_by_control(const Scene& scene) {
        std::vector<char> used(scene.materials.size(), 0);
        for (const Triangle& t : scene.triangles) {
            used[static_cast<std::size_t>(t.material)] = 1;
        }
        std::string coat, normal;
        for (std::size_t m = 0; m < scene.materials.size(); ++m) {
            const Material& mat = scene.materials[m];
            if (!used[m]) {
                continue;
            }
            const bool transmits = mat.gltf && mat.transmission > 0.0;
            if (mat.coat.present() && (is_sharp(mat) || transmits)) {
                coat += (coat.empty() ? "" : ", ") + std::to_string(m);
            }
            if (mat.normal.present() && transmits) {
                normal += (normal.empty() ? "" : ", ") + std::to_string(m);
            }
        }
        if (coat.empty() && normal.empty()) {
            return "";
        }
        std::string out = "scene " + scene.name + ":";
        if (!coat.empty()) {
            out += " materials " + coat + " have a clear coat over a mirror or a dielectric";
        }
        if (!normal.empty()) {
            out += std::string(coat.empty() ? "" : ",") + " materials " + normal + " have a normal texture on a transmitting surface";
        }
        return out + ": not read yet by the path tracer";
    }

    // The law at a point (control.hpp).
    struct ControlTracer::PointLaw {
        Material base;
        Coat coat;
        bool coated = false;
        Vec3 n_g;
        SurfaceFacets facets;
        Frame shading;
    };

    ControlTracer::ControlTracer(const Scene& scene) : scene_(scene), lamps_(scene) {
        light_of_.assign(scene.triangles.size(), -1);
        const std::string unread = unread_by_control(scene);
        if (!unread.empty()) {
            throw std::invalid_argument("the control path tracer: " + unread);
        }
        refuse_invalid(scene);
        validate_media(scene);
        validate_materials(scene);
        for (const Material& m : scene.materials) {
            cuts_by_weight_ = cuts_by_weight_ || m.gltf || m.coat.present() || m.normal.present();
            if (m.gltf && m.transmission > 0.0 && !is_smooth_dielectric(m) &&
                !is_rough_dielectric(m)) {
                throw std::invalid_argument(
                    "scene " + scene.name + ": a transmitting surface other than the smooth or "
                    "the frosted dielectric (transmission 1, metallic 0) is not built yet");
            }
        }
        plane_ = plane_groups(scene);
        // A mesh is culled by runs of CHUNK triangles in index order, each in its box.
        constexpr int CHUNK = 64;
        std::map<std::pair<int, int>, int> group_of_run;
        std::map<int, int> seen_of_mesh, mesh_index;
        for (std::size_t i = 0; i < scene.triangles.size(); ++i) {
            const Triangle& t = scene.triangles[i];
            cuts_by_weight_ = cuts_by_weight_ || t.smooth();
            frame_.push_back(triangle_frame(t.p));
            if (t.mesh >= 0) {
                const int run = seen_of_mesh[t.mesh]++ / CHUNK;
                auto [it, fresh] = group_of_run.try_emplace(
                    {t.mesh, run}, static_cast<int>(groups_.size()));
                if (fresh) {
                    const auto [mit, new_mesh] = mesh_index.try_emplace(
                        t.mesh, static_cast<int>(mesh_index.size()));
                    (void)new_mesh;
                    groups_.push_back({t.p[0], t.p[0], {}, mit->second});
                }
                Group& g = groups_[static_cast<std::size_t>(it->second)];
                g.triangles.push_back(static_cast<int>(i));
                for (const Vec3& p : t.p) {
                    g.lo = {std::min(g.lo.x, p.x), std::min(g.lo.y, p.y),
                            std::min(g.lo.z, p.z)};
                    g.hi = {std::max(g.hi.x, p.x), std::max(g.hi.y, p.y),
                            std::max(g.hi.z, p.z)};
                }
            } else {
                loose_.push_back(static_cast<int>(i));
            }
            guard::touch();
            const Material& mat = scene.materials[static_cast<std::size_t>(t.material)];
            const Colour e = mat.emitted;
            if (e.x > 0.0 || e.y > 0.0 || e.z > 0.0) {
                const Real a = triangle_area(t.p);
                const Real power = a * (e.x + e.y + e.z);
                sources_.push_back(static_cast<int>(i));
                source_cdf_.push_back(source_cdf_.empty() ? power
                                                          : source_cdf_.back() + power);
                // Next-event estimation draws the smoothing emitters only (11).
                if (!is_sharp(mat)) {
                    light_of_[i] = static_cast<int>(lights_.size());
                    lights_.push_back(static_cast<int>(i));
                    cdf_.push_back(cdf_.empty() ? a : cdf_.back() + a);
                }
            }
        }
        // The point and spot lamps (1.3), after the emitters in the particles' source table.
        for (int k = 0; k < lamps_.inner_count(); ++k) {
            const Real power = lamps_.inner_power(k);
            if (power > 0.0) {
                sources_.push_back(-(k + 1));
                source_cdf_.push_back(source_cdf_.empty() ? power : source_cdf_.back() + power);
            }
        }
        cut_ = walk_cut(largest_albedo(scene));
        sharp_cut_ = sharp_chain_cut(largest_albedo(scene));
        // The cull boxes widened (control_cull_pad of their size): a cull never
        // decides.
        for (Group& g : groups_) {
            const Real pad = numerics().control_cull_pad * length(g.hi - g.lo);
            g.lo = g.lo - Vec3{pad, pad, pad};
            g.hi = g.hi + Vec3{pad, pad, pad};
        }
        // A mesh's box holds its runs' boxes.
        for (const Group& g : groups_) {
            const std::size_t m = static_cast<std::size_t>(g.mesh);
            if (mesh_lo_.size() <= m) {
                mesh_lo_.resize(m + 1, g.lo);
                mesh_hi_.resize(m + 1, g.hi);
            }
            mesh_lo_[m] = {std::min(mesh_lo_[m].x, g.lo.x), std::min(mesh_lo_[m].y, g.lo.y),
                           std::min(mesh_lo_[m].z, g.lo.z)};
            mesh_hi_[m] = {std::max(mesh_hi_[m].x, g.hi.x), std::max(mesh_hi_[m].y, g.hi.y),
                           std::max(mesh_hi_[m].z, g.hi.z)};
        }
    }

    int ControlTracer::nearest(Vec3 o, Vec3 d, int skip, Real& t, bool& back) const {
        t = std::numeric_limits<Real>::infinity();
        int hit = -1;
        bool hit_back = false;
        auto test = [&](int i) {
            const std::size_t k = static_cast<std::size_t>(i);
            if (plane_[k] == skip) {
                return;
            }
            Real ti;
            if (!ray_triangle(o, d, scene_.triangles[k].p, ti)) {
                return;
            }
            const bool bi = dot(d, frame_[k].m) > 0.0;
            // Two events in one plane are at one distance (a ray meets a plane once):
            // of them the one met from behind comes first (docs/implementation.md 2:
            // each surface lies just behind its own plane), else the lower index.
            // Otherwise the nearer.
            bool better;
            if (hit >= 0 && plane_[k] == plane_[static_cast<std::size_t>(hit)]) {
                better = (bi && !hit_back) || (bi == hit_back && i < hit);
                if (bi != hit_back) {
                    ++plane_ties_;
                }
            } else {
                better = ti < t;
            }
            if (better) {
                t = ti;
                hit = i;
                hit_back = bi;
            }
        };
        for (int i : loose_) {
            test(i);
        }
        // Whether the ray may meet a mesh, decided once a ray.
        thread_local std::vector<signed char> mesh_met;
        mesh_met.assign(mesh_lo_.size(), -1);
        for (const Group& g : groups_) {
            signed char& met = mesh_met[static_cast<std::size_t>(g.mesh)];
            if (met < 0) {
                met = may_meet(o, d, mesh_lo_[static_cast<std::size_t>(g.mesh)],
                               mesh_hi_[static_cast<std::size_t>(g.mesh)])
                          ? 1
                          : 0;
            }
            if (met == 1 && may_meet(o, d, g.lo, g.hi)) {
                for (int i : g.triangles) {
                    test(i);
                }
            }
        }
        back = hit_back;
        return hit;
    }

    PathEvent ControlTracer::event(int i, Vec3 p, bool back) const {
        PathEvent e;
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(i)];
        // A surface met from behind absorbs, but the inside of a frosted dielectric (13.3).
        if (back && !t.two_sided &&
            !(scene_.materials[static_cast<std::size_t>(t.material)].gltf &&
              scene_.materials[static_cast<std::size_t>(t.material)].transmission > 0.0)) {
            e.kind = PathEvent::ABSORBED;
            return e;
        }
        guard::touch();
        const Material& m = scene_.materials[static_cast<std::size_t>(t.material)];
        e.kind = PathEvent::SURFACE;
        e.surface.point = p;
        e.surface.normal = back ? -frame_[static_cast<std::size_t>(i)].m
                                : frame_[static_cast<std::size_t>(i)].m;
        // The base colour at the point: the material's, times its texture where it has
        // one (scene/base_colour.hpp).
        e.surface.rho =
            m.base_texture < 0 ? m.rho : base_colour(scene_, i, barycentric(t.p, p));
        e.surface.emitted = m.emitted;
        e.surface.piece = i;
        e.surface.back = back;
        // The albedo alone answers a flat Lambert surface with no coat; a glTF surface, a
        // clear coat and a shading normal are answered by their law (scatter, respond).
        e.lambert = !m.gltf && !m.coat.present() && !t.smooth() && !m.normal.present();
        return e;
    }

    bool ControlTracer::sharp(int i) const {
        guard::touch();
        const Material& m = scene_.materials[static_cast<std::size_t>(
            scene_.triangles[static_cast<std::size_t>(i)].material)];
        return is_sharp(m) || is_smooth_dielectric(m);
    }

    bool ControlTracer::glass(int i) const {
        guard::touch();
        return is_smooth_dielectric(scene_.materials[static_cast<std::size_t>(
            scene_.triangles[static_cast<std::size_t>(i)].material)]);
    }

    bool ControlTracer::transmitting(int i) const {
        guard::touch();
        const Material& m = scene_.materials[static_cast<std::size_t>(
            scene_.triangles[static_cast<std::size_t>(i)].material)];
        return m.gltf && m.transmission > 0.0;
    }

    ControlTracer::GlassBranch ControlTracer::glass_branch(int i, bool back, Vec3 d,
                                                           Real u, bool radiance,
                                                           Vec3 point) const {
        guard::touch();
        const Triangle& tri = scene_.triangles[static_cast<std::size_t>(i)];
        const Material& m = scene_.materials[static_cast<std::size_t>(tri.material)];
        const Frame& f = frame_[static_cast<std::size_t>(i)];
        const Vec3 facing = back ? -1.0 * f.m : f.m;
        // The lobe's normal: the facing one, or with vertex normals the glossy one (13.4).
        const Vec3 n =
            tri.smooth() ? normals_at(tri, facing, point, -1.0 * d).glossy : facing;
        // The front is the outside (index 1), the back the inside.
        const Real n_i = back ? m.ior : Real(1.0), n_t = back ? Real(1.0) : m.ior;
        const DielectricInterface x = dielectric_interface(d, n, n_i, n_t);
        GlassBranch out;
        if (u < x.fresnel) {
            out.direction = x.reflected;
            out.weight = Colour{1.0, 1.0, 1.0};
            out.inside = back;
        } else {
            out.direction = x.refracted;
            out.weight = refraction_weight(m, n_i, n_t, radiance);
            out.inside = !back;
        }
        out.dropped = tri.smooth() && !same_side(facing, n, out.direction);
        return out;
    }

    bool ControlTracer::shaded(int i) const {
        const Triangle& tri = scene_.triangles[static_cast<std::size_t>(i)];
        return tri.smooth() || scene_.materials[static_cast<std::size_t>(tri.material)].normal.present();
    }

    Real ControlTracer::coverage(int i, Vec3 p) const {
        const Triangle& tri = scene_.triangles[static_cast<std::size_t>(i)];
        if (!scene_.materials[static_cast<std::size_t>(tri.material)].opacity.partial()) {
            return 1.0;
        }
        guard::touch();
        return point_coverage(scene_, i, barycentric(tri.p, p));
    }

    Vec3 ControlTracer::mirror_branch(int i, Vec3 point, Vec3 facing, Vec3 d, Real u,
                                      bool* dropped) const {
        *dropped = false;
        if (!shaded(i)) {
            return sharp_branch(facing, d);
        }
        const Triangle& tri = scene_.triangles[static_cast<std::size_t>(i)];
        const Vec3 ns = turned_to(facing, point_shading_normal(scene_, i, barycentric(tri.p, point), frame_[static_cast<std::size_t>(i)].m));
        const SurfaceFacets facets = surface_facets(facing, ns);
        if (facets.flat) {
            return sharp_branch(facing, d);
        }
        // The two facets of 13.4 with the mirror as the base: the first facet seen and its
        // point, the reflection about the shading normal, the wall's reflection after it.
        const FacetStart start = facet_start(facets, -1.0 * d, u);
        if (facets.closed || !(dot(ns, start.view) > 0.0)) {
            *dropped = true;
            return d;
        }
        const Vec3 reflected = sharp_branch(ns, -1.0 * start.view);
        Vec3 out = reflected;
        *dropped = !facet_exit(facets, start, reflected, &out);
        return out;
    }

    ControlTracer::PointLaw ControlTracer::law_at(const PathEvent& at) const {
        const int i = at.surface.piece;
        guard::touch();
        const Triangle& tri = scene_.triangles[static_cast<std::size_t>(i)];
        PointLaw law;
        law.base = scene_.materials[static_cast<std::size_t>(tri.material)];
        law.base.rho = at.surface.rho;  // the base colour at the point (textured or not)
        law.n_g = at.surface.normal;
        const bool has_coat = law.base.coat.present(), has_normal = shaded(i);
        const Vec3 w = has_coat || has_normal ? barycentric(tri.p, at.surface.point) : Vec3{};
        if (has_coat) {
            law.coat = point_coat(scene_, i, w);
            law.coated = law.coat.factor > 0.0;
        }
        const Vec3 ns = has_normal ? turned_to(law.n_g, point_shading_normal(scene_, i, w, frame_[static_cast<std::size_t>(i)].m)) : law.n_g;
        law.facets = surface_facets(law.n_g, ns);
        law.shading = law.facets.flat ? side_frame(frame_[static_cast<std::size_t>(i)], at.surface.back) : frame_about_normal(ns);
        return law;
    }

    Colour ControlTracer::glass_volume(int i, Real length) const {
        guard::touch();
        return volume_factor(scene_.materials[static_cast<std::size_t>(
                                 scene_.triangles[static_cast<std::size_t>(i)].material)],
                             length);
    }

    int ControlTracer::flight(Vec3 o, Vec3 d, Real t_max, Real* depth, Real* t) const {
        std::vector<std::tuple<Real, Real, int>> along;
        for (std::size_t m = 0; m < scene_.media.size(); ++m) {
            const Medium& md = scene_.media[m];
            Real t0, t1;
            if (region_interval(scene_.regions[static_cast<std::size_t>(md.region)], o,
                                d, t_max, &t0, &t1)) {
                along.emplace_back(t0, t1, static_cast<int>(m));
            }
        }
        std::sort(along.begin(), along.end());
        for (const auto& [t0, t1, m] : along) {
            guard::touch();
            const Real sigma = scene_.media[static_cast<std::size_t>(m)].extinction;
            const Real need = sigma * (t1 - t0);
            if (*depth < need) {
                *t = t0 + *depth / sigma;
                return m;
            }
            *depth -= need;
        }
        return -1;
    }

    Real ControlTracer::transmittance(Vec3 o, Vec3 d, Real t_max) const {
        Real tr = 1.0;
        for (const Medium& md : scene_.media) {
            Real t0, t1;
            if (region_interval(scene_.regions[static_cast<std::size_t>(md.region)], o,
                                d, t_max, &t0, &t1)) {
                guard::touch();
                tr *= bolt::transmittance(md.extinction, t1 - t0);
            }
        }
        return tr;
    }

    PathEvent ControlTracer::scattering(int m, Vec3 p, Vec3 d) const {
        guard::touch();
        PathEvent e;
        e.kind = PathEvent::SURFACE;
        e.surface.point = p;
        e.surface.rho = scene_.media[static_cast<std::size_t>(m)].albedo;
        e.medium = m;
        e.along = d;
        return e;
    }

    PathEvent ControlTracer::trace_ray(Vec3 o, Vec3 d, int skip, Real depth, Real branch,
                                       int target) const {
        Passage pass;
        // Inside a body (13.2), and the number of branches drawn on this passage.
        bool inside = false;
        int drawn = 0;
        // The length of the line since its last event or its start: a pass through a partly
        // covered surface (13.5) ends no segment.
        Real run = 0.0;
        // A shadow line is one drawn to an emitter's plane.
        const bool shadow = target >= 0;
        // The keyed numbers of the passage: the first is `branch`, the next derive from it.
        auto next_branch = [&] {
            const Real u =
                drawn == 0
                    ? branch
                    : keyed_uniform(static_cast<std::uint64_t>(branch * Real(16777216.0)),
                                    static_cast<std::uint64_t>(drawn), 0, PURPOSE_BRANCH);
            ++drawn;
            return u;
        };
        while (true) {
            Real t;
            bool back = false;
            const int i = nearest(o, d, skip, t, back);
            if (!scene_.media.empty()) {
                // The media before the surface met (13).
                if (depth < 0.0) {
                    const Real tr = transmittance(o, d, t);
                    pass.weight = pass.weight * Colour{tr, tr, tr};
                } else {
                    Real ts;
                    const int m = flight(o, d, t, &depth, &ts);
                    if (m >= 0) {
                        PathEvent e = scattering(m, o + ts * d, d);
                        pass.emitted =
                            pass.emitted +
                            pass.weight * scene_.media[static_cast<std::size_t>(m)].emitted;
                        e.passage = pass;
                        return e;
                    }
                }
            }
            if (i < 0) {
                PathEvent e;
                e.passage = pass;
                e.along = d;
                return e;
            }
            // Opacity (13.5): the surface is there with its coverage a at the point. A line
            // meets the covering part with probability a and goes on straight otherwise; a
            // shadow line goes on with the weight 1 - a, but at the emitter it is drawn to.
            const Real a = coverage(i, o + t * d);
            if (a < 1.0) {
                bool passes;
                if (shadow) {
                    passes = !(plane_[static_cast<std::size_t>(i)] == target && !back);
                    if (passes) {
                        pass.weight = pass.weight * Colour{Real(1.0 - a), Real(1.0 - a), Real(1.0 - a)};
                    }
                } else {
                    passes = !(next_branch() < a);
                }
                if (passes) {
                    run += t;
                    o = o + t * d;
                    skip = plane_[static_cast<std::size_t>(i)];
                    continue;
                }
            }
            const Real segment = run + t;
            if (glass(i)) {
                // A smooth dielectric (13.2): inside a body the segment takes the
                // volume's factor; one branch is drawn by a keyed number.
                if (pass.sharp >= sharp_cut_) {
                    PathEvent cut;
                    cut.kind = PathEvent::ABSORBED;
                    cut.passage = pass;
                    return cut;
                }
                if (inside) {
                    pass.weight = pass.weight * glass_volume(i, segment);
                }
                const Real u = next_branch();
                const GlassBranch b = glass_branch(i, back, d, u, true, o + t * d);
                if (b.dropped) {
                    // The branch leaves on the wrong side of the geometric surface:
                    // dropped, the line is absorbed.
                    PathEvent lost;
                    lost.kind = PathEvent::ABSORBED;
                    lost.passage = pass;
                    return lost;
                }
                pass.weight = pass.weight * b.weight;
                pass.sharp += 1;
                inside = b.inside;
                o = o + t * d;
                d = b.direction;
                skip = plane_[static_cast<std::size_t>(i)];
                run = 0.0;
                continue;
            }
            PathEvent e = event(i, o + t * d, back);
            if (back && e.kind == PathEvent::SURFACE && !sharp(i)) {
                // A frosted dielectric met from behind: the segment was inside its body
                // (13.3), which takes its volume's factor.
                const Material& bm = scene_.materials[static_cast<std::size_t>(
                    scene_.triangles[static_cast<std::size_t>(i)].material)];
                if (is_rough_dielectric(bm)) {
                    pass.weight = pass.weight * volume_factor(bm, segment);
                }
            }
            if (e.kind != PathEvent::SURFACE || !sharp(i)) {
                e.passage = pass;
                e.along = d;
                return e;
            }
            if (pass.sharp >= sharp_cut_) {
                // The (N + 1)-th sharp event of a passage: the line is cut (absorbed).
                PathEvent cut;
                cut.kind = PathEvent::ABSORBED;
                cut.passage = pass;
                return cut;
            }
            pass.emitted = pass.emitted + pass.weight * e.surface.emitted;
            pass.weight = pass.weight * e.surface.rho;
            pass.sharp += 1;
            o = e.surface.point;
            bool dropped = false;
            d = mirror_branch(i, o, e.surface.normal, d, shaded(i) ? next_branch() : Real(0.0),
                              &dropped);
            if (dropped) {
                PathEvent lost;
                lost.kind = PathEvent::ABSORBED;
                lost.passage = pass;
                return lost;
            }
            skip = plane_[static_cast<std::size_t>(i)];
            run = 0.0;
        }
    }

    PathEvent ControlTracer::trace_camera(Vec3 o, Vec3 d, Real depth, Real branch) const {
        return trace_ray(o, d, -1, depth, branch);
    }

    PathEvent ControlTracer::trace_from(const PathEvent& from, Vec3 d, Real depth,
                                        Real branch) const {
        const int piece = from.surface.piece;
        return trace_ray(from.surface.point, d,
                         piece >= 0 ? plane_[static_cast<std::size_t>(piece)] : -1, depth,
                         branch);
    }

    PathEvent ControlTracer::shadow_from(const PathEvent& from, Vec3 d,
                                         const LightPoint& to) const {
        const int piece = from.surface.piece;
        return trace_ray(from.surface.point, d,
                         piece >= 0 ? plane_[static_cast<std::size_t>(piece)] : -1,
                         TRANSMITTANCE, 0.0, plane_[static_cast<std::size_t>(to.piece)]);
    }

    Colour ControlTracer::unoccluded(const PathEvent& from, Vec3 d, Real t_max) const {
        Vec3 o = from.surface.point;
        const int piece = from.surface.piece;
        int skip = piece >= 0 ? plane_[static_cast<std::size_t>(piece)] : -1;
        Real keep = scene_.media.empty() ? Real(1.0) : transmittance(o, d, t_max);
        Real left = t_max;
        while (true) {
            Real t;
            bool back = false;
            const int i = nearest(o, d, skip, t, back);
            if (i < 0 || !(t < left)) {
                break;
            }
            const Real a = coverage(i, o + t * d);
            if (!(a < 1.0)) {
                return {};
            }
            keep *= 1.0 - a;
            left -= t;
            o = o + t * d;
            skip = plane_[static_cast<std::size_t>(i)];
        }
        return {keep, keep, keep};
    }

    Real ControlTracer::response(const PathEvent& at, Vec3 toward) const {
        if (at.medium >= 0) {
            guard::touch();
            return PI * phase(dot(at.along, toward),
                              scene_.media[static_cast<std::size_t>(at.medium)].g);
        }
        return dot(at.surface.normal, toward);
    }

    Vec3 ControlTracer::sample(const PathEvent& at, Vec2 u) const {
        if (at.medium >= 0) {
            guard::touch();
            return phase_direction(
                at.along, scene_.media[static_cast<std::size_t>(at.medium)].g, u);
        }
        return lambert_direction(frame_[static_cast<std::size_t>(at.surface.piece)],
                                 at.surface.back, u);
    }

    Scatter ControlTracer::scatter(const PathEvent& at, Vec3 wo, ScatterKey key,
                                   bool radiance) const {
        const std::size_t i = static_cast<std::size_t>(at.surface.piece);
        guard::touch();
        const Triangle& tri = scene_.triangles[i];
        if (is_rough_dielectric(scene_.materials[static_cast<std::size_t>(tri.material)])) {
            Material m = scene_.materials[static_cast<std::size_t>(tri.material)];
            m.rho = at.surface.rho;  // the base colour at the point (textured or not)
            // A dielectric's lobes take the facing geometric normal, or with vertex normals
            // the glossy one, a direction on the wrong side of the geometric surface dropped.
            const Frame side = tri.smooth()
                                   ? frame_about(normals_at(tri, at.surface.normal,
                                                            at.surface.point, wo).glossy)
                                   : side_frame(frame_[i], at.surface.back);
            const LawSample s = rough_dielectric_sample(m, side, at.surface.back, wo, key.lobe, key.u, radiance);
            if (tri.smooth() && s.pdf > 0.0 && !same_side(at.surface.normal, side.m, s.direction)) {
                return {};
            }
            return {s.direction, s.weight, s.pdf};
        }
        // A non-transmitting surface: the base law (Lambert or 13.1), under its clear coat
        // (13.6), on the two facets of its shading normal (13.4, 13.7).
        const PointLaw law = law_at(at);
        if (law.facets.closed) {
            return {};
        }
        // The numbers of the facet and of the coat's technique derive from the lobe's.
        const std::uint64_t seed = static_cast<std::uint64_t>(key.lobe * Real(16777216.0));
        const Real u_facet = keyed_uniform(seed, 1, 0, PURPOSE_LOBE), u_coat = keyed_uniform(seed, 2, 0, PURPOSE_LOBE);
        LawSample s;
        if (!law.coated) {
            s = law.facets.flat && law.base.gltf ? rough_sample(law.base, law.shading, wo, key.lobe, key.u) : shaded_sample(law.base, law.shading, law.n_g, wo, key.lobe, key.u, u_facet);
        } else if (law.facets.flat) {
            s = coated_sample(law.base, law.coat, law.shading, wo, u_coat, key.lobe, key.u);
        } else {
            // The coated base on the facets: the base's own draw from the direction the first
            // facet shows, followed out of the facets (13.4, "The draw").
            const FacetStart start = facet_start(law.facets, wo, u_facet);
            if (!(dot(law.shading.m, start.view) > 0.0)) {
                return {};
            }
            const LawSample drawn = coated_sample(law.base, law.coat, law.shading, start.view, u_coat, key.lobe, key.u);
            s.direction = drawn.direction;
            const bool valid = drawn.pdf > 0.0 && facet_exit(law.facets, start, drawn.direction, &s.direction);
            s.weight = valid ? drawn.weight : Colour{};
            s.pdf = facets_density(law.facets, wo, s.direction, [&](Vec3 a, Vec3 b) { return coated_response(law.base, law.coat, law.shading, a, b).pdf; });
        }
        return {s.direction, s.weight, s.pdf};
    }

    Response ControlTracer::respond(const PathEvent& at, Vec3 wo, Vec3 wi,
                                    bool radiance) const {
        const std::size_t i = static_cast<std::size_t>(at.surface.piece);
        guard::touch();
        const Triangle& tri = scene_.triangles[i];
        if (is_rough_dielectric(scene_.materials[static_cast<std::size_t>(tri.material)])) {
            Material m = scene_.materials[static_cast<std::size_t>(tri.material)];
            m.rho = at.surface.rho;  // the base colour at the point (textured or not)
            const Frame side = tri.smooth()
                                   ? frame_about(normals_at(tri, at.surface.normal,
                                                            at.surface.point, wo).glossy)
                                   : side_frame(frame_[i], at.surface.back);
            if (tri.smooth() && !same_side(at.surface.normal, side.m, wi)) {
                return {};
            }
            const LawResponse r = rough_dielectric_response(m, side, at.surface.back, wo, wi, radiance);
            Response out{r.f, r.pdf};
            out.cosine = std::abs(dot(side.m, wi));
            return out;
        }
        const PointLaw law = law_at(at);
        if (law.facets.closed) {
            return {};
        }
        LawResponse r;
        if (!law.coated) {
            r = law.facets.flat && law.base.gltf ? rough_response(law.base, law.shading, wo, wi) : shaded_response(law.base, law.shading, law.n_g, wo, wi);
        } else if (law.facets.flat) {
            r = coated_response(law.base, law.coat, law.shading, wo, wi);
        } else {
            r.f = facets_response(law.facets, wo, wi, [&](Vec3 a, Vec3 b) { return coated_response(law.base, law.coat, law.shading, a, b).f; });
            r.pdf = facets_density(law.facets, wo, wi, [&](Vec3 a, Vec3 b) { return coated_response(law.base, law.coat, law.shading, a, b).pdf; });
        }
        // The cosine of a shaded surface's law is the geometric one (13.4: F cos_g).
        Response out{r.f, r.pdf};
        out.cosine = std::abs(dot(law.n_g, wi));
        return out;
    }

    Real ControlTracer::light_pdf(const PathEvent& hit, Vec3 x) const {
        if (hit.kind != PathEvent::SURFACE || hit.surface.back || cdf_.empty()) {
            return 0.0;
        }
        const int c = light_of_[static_cast<std::size_t>(hit.surface.piece)];
        if (c < 0) {
            return 0.0;
        }
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(hit.surface.piece)];
        Vec3 point, direction;
        Real omega = 0.0;
        if (!triangle_point_seen(t.p, x, {0.5, 0.5}, &point, &omega, &direction) ||
            !(omega > 0.0)) {
            return 0.0;
        }
        const Real chosen = (cdf_[static_cast<std::size_t>(c)] -
                             (c > 0 ? cdf_[static_cast<std::size_t>(c - 1)] : 0.0)) /
                            cdf_.back();
        return chosen / omega;
    }

    LightPoint ControlTracer::light_by_power(Real u, Vec2 uv) const {
        const int i =
            sources_[static_cast<std::size_t>(choose_by_area(source_cdf_, u))];
        if (i < 0) {
            // A point or a spot lamp (1.3).
            const int k = -i - 1;
            return {k, -1, lamps_.inner_position(k), {}, lamps_.inner_colour(k), 0.0, {}};
        }
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(i)];
        guard::touch();
        return {-1,
                i,
                triangle_point(t.p, uv.x, uv.y),
                frame_[static_cast<std::size_t>(i)].m,
                scene_.materials[static_cast<std::size_t>(t.material)].emitted,
                0.0,
                {}};
    }

    Colour ControlTracer::source_flux(const LightPoint& lp, long count) const {
        const Colour e = lp.emitted;
        const Real quantum = PI * total_source_power() / static_cast<Real>(count);
        return (quantum / (e.x + e.y + e.z)) * e;
    }

    LightPoint ControlTracer::light(Real u, Vec2 uv, Vec3 x) const {
        const int c = choose_by_area(cdf_, u);
        const int i = lights_[static_cast<std::size_t>(c)];
        const Triangle& t = scene_.triangles[static_cast<std::size_t>(i)];
        LightPoint lp;
        lp.piece = i;
        lp.normal = frame_[static_cast<std::size_t>(i)].m;
        Real omega = 0.0;
        if (!triangle_point_seen(t.p, x, uv, &lp.point, &omega, &lp.direction)) {
            return lp;
        }
        guard::touch();
        // A partly covered emitter emits its coverage of its radiance (13.5).
        lp.emitted = coverage(i, lp.point) * scene_.materials[static_cast<std::size_t>(t.material)].emitted;
        const Real chosen = (cdf_[static_cast<std::size_t>(c)] -
                             (c > 0 ? cdf_[static_cast<std::size_t>(c - 1)] : 0.0)) /
                            cdf_.back();
        lp.weight = omega / chosen;
        return lp;
    }

    bool ControlTracer::is(const PathEvent& e, const LightPoint& l) const {
        // The line reached the emitter's plane before anything else (see the cells'
        // reaches_plane_of): the same decision as the traced estimator's.
        return e.kind == PathEvent::SURFACE && e.passage.sharp == 0 &&
               !e.surface.back && e.surface.piece >= 0 &&
               plane_[static_cast<std::size_t>(e.surface.piece)] ==
                   plane_[static_cast<std::size_t>(l.piece)];
    }

}  // namespace bolt
