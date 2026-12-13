// Support of check_handmade: the counts, the helpers and the fixture every section
// uses.
#pragma once

#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/frontend/handmade/handmade_empty_space.hpp"
#include "bolt/unified/legal.hpp"

namespace handmade_check {

    using namespace bolt;

    inline int bad = 0;

    inline void expect(bool ok, const std::string& what) {
        std::printf("  %-76s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    inline constexpr int N = 3, K = 4, SURFACE = 5, WALK_EVENTS = 64;
    inline constexpr Real STANDARD_ERRORS = 6.0;
    inline const Vec3 HALF{1.0, 1.0, 0.25};
    inline const Colour RHO{0.7, 0.5, 0.3};

    // A sparse block's table, by (out, in).
    inline std::vector<Colour> table(const FieldPart& f, int n_out, int n_in) {
        std::vector<Colour> t(static_cast<std::size_t>(n_out) * n_in);
        const SparseBlock s = summed_table(f);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            Colour& x = t[static_cast<std::size_t>(s.rows[k]) * n_in + s.cols[k]];
            x = x + s.vals[k];
        }
        return t;
    }

    inline bool near(Real a, Real b, Real rel) {
        return std::abs(a - b) <= rel * (std::abs(a) + std::abs(b));
    }
    inline bool near(Colour a, Colour b, Real rel) {
        return near(a.x, b.x, rel) && near(a.y, b.y, rel) && near(a.z, b.z, rel);
    }

    class Collect : public Receiver {
    public:
        std::vector<std::pair<Unknown, Colour>> rows;
        Colour sum() const {
            Colour s{};
            for (const auto& r : rows) {
                s = s + r.second;
            }
            return s;
        }
        void add(const Unknown& u, Colour w) override { rows.emplace_back(u, w); }
    };

    inline LegalOptions options_of_build(const FieldBuildCounts& build) {
        LegalOptions o;
        o.build = build;
        o.standard_errors = STANDARD_ERRORS;
        return o;
    }

    inline LegalReport check_legal(const char* name, const HandmadeCell& h,
                                   const FieldBuildCounts& build) {
        LegalOptions o;
        o.field_rays = h.field_rays;
        o.build = build;
        o.standard_errors = STANDARD_ERRORS;
        const LegalReport r = legal(h.cell, h.entries, o);
        std::printf("%s\n", name);
        for (const LegalRow& row : r.rows) {
            std::printf("    %-20s %-6s worst %-10.4g bound %-10.4g\n",
                        row.name.c_str(), row.ok ? "ok" : "FAILS", row.worst,
                        row.bound);
        }
        expect(r.ok(), std::string(name) + " is legal");
        return r;
    }

    inline Line entering(const HandmadeCell& h, int face, Vec2 st, Vec3 d) {
        Line l;
        l.start = Line::Start::ENTER;
        l.face = face;
        l.st = st;
        l.origin = h.cell.geometry.faces[static_cast<std::size_t>(face)].point(st);
        l.direction = d;
        return l;
    }

    // The cells every section of the check is made on (built once, in main).
    struct Fixture {
        FieldBuildCounts fine{8, 8, WALK_EVENTS, 9};
        FieldBuildCounts build{4, 4, WALK_EVENTS, 17};
        HandmadeCell both =
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::BOTH, fine);
        HandmadeCell rays =
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::RAYS_ONLY, fine);
        HandmadeCell field =
            diffuse_slab(HALF, N, K, SURFACE, RHO, SlabParts::FIELD_ONLY, fine);
        HandmadeCell mirror = mirror_slab(HALF, N, K, SURFACE, {0.9, 0.8, 0.7});
        HandmadeCell lamp_cell =
            lamp(HALF, N, K, SURFACE, {0.25, 0.25}, {0.75, 0.75}, {2.0, 1.5, 1.0});
        int n_in = both.entries.in_count(), n_out = both.entries.out_count();
    };

}  // namespace handmade_check
