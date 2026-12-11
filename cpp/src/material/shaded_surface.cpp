#include "bolt/material/shaded_surface.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // A direction as the mapped facet sees it: `dir` the direction the base law is evaluated
        // at (the direction itself, or its mirror image by the wall), `q` its q, and the interval
        // [lo, hi] of the mapped facet's points (0 at the top, 1 at the foot of the wall) the
        // path runs through.
        struct Image {
            Vec3 dir;
            Real q = 0.0, lo = 0.0, hi = 0.0;
        };

        struct Images {
            Image item[2];
            int count = 0;
        };

        Real along_tilt(const SurfaceFacets& f, Vec3 w) {
            return dot(w, f.t);
        }

        Vec3 mirrored(const SurfaceFacets& f, Vec3 w) {
            return w - (2.0 * dot(w, f.t)) * f.t;
        }

        // q(w) of a direction above n_g, else 0.
        Real ratio(const SurfaceFacets& f, Vec3 w) {
            const Real g = dot(f.n_g, w), s = dot(f.n_s, w);
            return g > 0.0 && s > 0.0 ? s / g : Real(0.0);
        }

        // The mapped facet's visible length from a direction with q > 0: all of it from a
        // direction leaning against the tilt, the part clear of the next wall otherwise.
        Real visible_length(const SurfaceFacets& f, Real q) {
            return std::min<Real>(1.0, f.c / q);
        }

        // The images of a direction above n_g: itself where the mapped facet faces it, and its
        // mirror image where the wall is visible (the direction leans against the tilt). With r
        // = w_n / |w_t| the tangent of the elevation, the wall's visible part is the top min(H, r)
        // and the mapped-facet points whose line to the wall's visible part leaves clear lie in
        // [r / (r + H), min(1, 2 r / (r + H))].
        Images images_of(const SurfaceFacets& f, Vec3 w) {
            Images out;
            const Real gn = dot(f.n_g, w);
            if (!(gn > 0.0)) {
                return out;
            }
            const Real q = ratio(f, w);
            if (q > 0.0) {
                out.item[out.count++] = {w, q, 0.0, visible_length(f, q)};
            }
            const Real wt = along_tilt(f, w);
            if (wt < 0.0) {
                const Real r = gn / (-wt);
                const Vec3 m = mirrored(f, w);
                const Real qm = dot(f.n_s, m) / gn;
                out.item[out.count++] = {m, qm, r / (r + f.height),
                                         std::min<Real>(1.0, 2.0 * r / (r + f.height))};
            }
            return out;
        }

        Real overlap(const Image& a, const Image& b) {
            return std::max<Real>(0.0, std::min(a.hi, b.hi) - std::max(a.lo, b.lo));
        }

    }  // namespace

    Vec3 turned_to(Vec3 n_g, Vec3 n) {
        return dot(n, n_g) < 0.0 ? -1.0 * n : n;
    }

    Frame frame_about_normal(Vec3 n) {
        const Vec3 helper = std::abs(n.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 t1 = normalize(cross(helper, n));
        return {t1, cross(n, t1), n};
    }

    SurfaceFacets surface_facets(Vec3 n_g, Vec3 n_s) {
        SurfaceFacets f;
        f.n_g = n_g;
        f.n_s = n_s;
        if (n_s.x == n_g.x && n_s.y == n_g.y && n_s.z == n_g.z) {
            return f;
        }
        f.c = dot(n_s, n_g);
        const Vec3 across = n_s - f.c * n_g;
        const Real length_across = length(across);
        if (!(length_across > 0.0)) {
            return f;
        }
        f.flat = false;
        if (!(f.c > 0.0)) {
            f.closed = true;
            return f;
        }
        f.t = (1.0 / length_across) * across;
        f.height = length_across / f.c;
        return f;
    }

    FacetShares facet_shares(const SurfaceFacets& f, Vec3 w) {
        FacetShares s;
        if (f.flat) {
            return s;
        }
        const Real q = ratio(f, w);
        s.mapped = std::min<Real>(1.0, q / f.c);
        s.wall = 1.0 - s.mapped;
        return s;
    }

    Colour facets_response(const SurfaceFacets& f, Vec3 wo, Vec3 wi, const BaseF& base) {
        if (f.flat) {
            return base(wo, wi);
        }
        if (f.closed) {
            return {};
        }
        const Images a = images_of(f, wo), b = images_of(f, wi);
        Colour sum{};
        for (int i = 0; i < a.count; ++i) {
            for (int j = 0; j < b.count; ++j) {
                const Real len = overlap(a.item[i], b.item[j]);
                if (len > 0.0) {
                    sum = sum + (a.item[i].q * b.item[j].q * len) *
                                    base(a.item[i].dir, b.item[j].dir);
                }
            }
        }
        return (1.0 / f.c) * sum;
    }

    Real facets_density(const SurfaceFacets& f, Vec3 wo, Vec3 wi, const BasePdf& base) {
        if (f.flat) {
            return base(wo, wi);
        }
        if (f.closed) {
            return 0.0;
        }
        const Images a = images_of(f, wo), b = images_of(f, wi);
        Real sum = 0.0;
        for (int i = 0; i < a.count; ++i) {
            for (int j = 0; j < b.count; ++j) {
                const Real len = overlap(a.item[i], b.item[j]);
                if (len > 0.0) {
                    sum += a.item[i].q * len * base(a.item[i].dir, b.item[j].dir);
                }
            }
        }
        return sum / f.c;
    }

    FacetStart facet_start(const SurfaceFacets& f, Vec3 wo, Real u) {
        FacetStart s;
        s.view = wo;
        if (f.flat || f.closed) {
            return s;
        }
        const Images a = images_of(f, wo);
        // The share of an image: q times the length of its interval over cos tau (the shares sum
        // to 1); a point of the interval is uniform in it.
        Real total = 0.0;
        for (int i = 0; i < a.count; ++i) {
            total += a.item[i].q * (a.item[i].hi - a.item[i].lo);
        }
        Real target = u * total, below = 0.0;
        for (int i = 0; i < a.count; ++i) {
            const Real mass = a.item[i].q * (a.item[i].hi - a.item[i].lo);
            if (target < below + mass || i + 1 == a.count) {
                const Real fraction = mass > 0.0 ? std::clamp<Real>((target - below) / mass, 0.0, 1.0) : 0.0;
                s.view = a.item[i].dir;
                s.x = a.item[i].lo + fraction * (a.item[i].hi - a.item[i].lo);
                return s;
            }
            below += mass;
        }
        return s;
    }

    bool facet_exit(const SurfaceFacets& f, const FacetStart& start, Vec3 drawn, Vec3* wi) {
        *wi = drawn;
        if (f.flat) {
            return true;
        }
        if (f.closed) {
            return false;
        }
        const Real gn = dot(f.n_g, drawn), wt = along_tilt(f, drawn);
        if (!(gn > 0.0)) {
            return false;
        }
        if (!(wt > 0.0)) {
            // Leaving against the tilt: clear of everything.
            return true;
        }
        // Leaving with the tilt at the tangent r of its elevation: clear of the wall's top
        // from the points [0, r / (r + H)], onto the wall from the points beyond it, which the
        // light reaches by the mirror image if the wall point is lit.
        const Real r = gn / wt;
        if (start.x <= r / (r + f.height)) {
            return true;
        }
        if (start.x <= std::min<Real>(1.0, 2.0 * r / (r + f.height))) {
            *wi = mirrored(f, drawn);
            return true;
        }
        return false;
    }

    FacetWalk facet_walk(const SurfaceFacets& f, Vec3 travel, bool in_glass, Real u,
                         const FacetLaw& law) {
        FacetWalk out;
        out.direction = travel;
        const Vec3 t = f.t;
        const Real H = f.height;
        const Vec3 wall_normal = -1.0 * t;
        Vec3 D = travel;
        Real x = u, z = in_glass ? -H : 0.0;
        long last = -1000000;
        int m_events = 0;
        Colour weight{1.0, 1.0, 1.0};
        for (int step = 0; step < 24; ++step) {
            const Real dx = dot(D, t), dz = dot(D, f.n_g);
            Real best = 1e300;
            long id = -1000000;
            int kind = -1;
            const long k0 = static_cast<long>(std::floor(x));
            for (long k = k0 - 3; k <= k0 + 3; ++k) {
                // The mapped facet of tooth k: (k + w, -H w), w in [0, 1].
                const Real den = dz + H * dx;
                if (std::abs(den) > 1e-14 && 4 * k != last) {
                    const Real s = -(z + H * (x - static_cast<Real>(k))) / den;
                    const Real w = x + s * dx - static_cast<Real>(k);
                    if (s > 1e-12 && w >= 0.0 && w <= 1.0 && s < best) {
                        best = s;
                        id = 4 * k;
                        kind = 0;
                    }
                }
                // Its wall: x = k + 1, z in [-H, 0].
                if (std::abs(dx) > 1e-14 && 4 * k + 1 != last) {
                    const Real s = (static_cast<Real>(k + 1) - x) / dx;
                    const Real zz = z + s * dz;
                    if (s > 1e-12 && zz >= -H && zz <= 0.0 && s < best) {
                        best = s;
                        id = 4 * k + 1;
                        kind = 1;
                    }
                }
            }
            if (kind < 0) {
                // Nothing met: the ray leaves, up into the air or down into the glass.
                out.direction = D;
                out.glass = in_glass;
                out.x = x;
                out.z = z;
                const bool valid = in_glass ? dz < 0.0 : dz > 0.0;
                out.weight = valid ? weight : Colour{};
                return out;
            }
            x += best * dx;
            z += best * dz;
            last = id;
            if (kind == 1) {
                D = D - (2.0 * dot(D, wall_normal)) * wall_normal;
                continue;
            }
            if (m_events >= 1) {
                out.weight = Colour{};
                out.direction = D;
                return out;
            }
            ++m_events;
            const bool from_glass = dot(D, f.n_s) > 0.0;
            const FacetEvent e = law(D, f.n_s, from_glass);
            weight = weight * e.weight;
            D = e.direction;
            in_glass = dot(D, f.n_s) < 0.0;
            if (!(weight.x > 0.0 || weight.y > 0.0 || weight.z > 0.0)) {
                out.weight = Colour{};
                out.direction = D;
                return out;
            }
        }
        out.weight = Colour{};
        return out;
    }

    namespace {

        BaseF base_f(const Material& base, const Frame& shading) {
            if (base.gltf) {
                return [&base, &shading](Vec3 a, Vec3 b) {
                    return rough_response(base, shading, a, b).f;
                };
            }
            return [&base, &shading](Vec3 a, Vec3 b) {
                return dot(shading.m, a) > 0.0 && dot(shading.m, b) > 0.0
                           ? (1.0 / PI) * base.rho
                           : Colour{};
            };
        }

        BasePdf base_pdf(const Material& base, const Frame& shading) {
            if (base.gltf) {
                return [&base, &shading](Vec3 a, Vec3 b) {
                    return rough_response(base, shading, a, b).pdf;
                };
            }
            return [&shading](Vec3 a, Vec3 b) {
                return dot(shading.m, a) > 0.0 && dot(shading.m, b) > 0.0
                           ? dot(shading.m, b) / PI
                           : Real(0.0);
            };
        }

    }  // namespace

    LawResponse shaded_response(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                                Vec3 wi) {
        LawResponse r;
        const SurfaceFacets f = surface_facets(n_g, shading.m);
        r.f = facets_response(f, wo, wi, base_f(base, shading));
        r.pdf = facets_density(f, wo, wi, base_pdf(base, shading));
        return r;
    }

    LawSample shaded_sample(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                            Real u_lobe, Vec2 u, Real u_path) {
        LawSample out;
        const SurfaceFacets f = surface_facets(n_g, shading.m);
        const FacetStart start = facet_start(f, wo, u_path);
        if (!(dot(shading.m, start.view) > 0.0)) {
            return out;
        }
        LawSample drawn;
        if (base.gltf) {
            drawn = rough_sample(base, shading, start.view, u_lobe, u);
        } else {
            drawn.direction = square_direction(shading, u);
            drawn.pdf = dot(shading.m, drawn.direction) / PI;
            drawn.weight = base.rho;
        }
        out.direction = drawn.direction;
        const bool valid = facet_exit(f, start, drawn.direction, &out.direction);
        out.weight = valid ? drawn.weight : Colour{};
        out.pdf = facets_density(f, wo, out.direction, base_pdf(base, shading));
        return out;
    }

}  // namespace bolt
