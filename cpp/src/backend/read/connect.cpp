#include "bolt/backend/read/connect.hpp"

#include <algorithm>
#include <cmath>

namespace bolt {

    namespace {

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

    }  // namespace

    Connector::Connector(const Carrier& carrier) : carrier_(carrier) {
        for (int c = 0; c < carrier.count(); ++c) {
            if (carrier.cell(c).source.toward) {
                sources_.push_back(c);
            }
        }
    }

    Colour Connector::transmit(int cell, const LineSegment& segment) const {
        const RayPart& r = carrier_.cell(cell).rays;
        return r.transmit ? r.transmit(segment) : Colour{};
    }

    Colour Connector::transmittance(int e, const LineSegment& leaving, Vec3 target,
                                    int target_cell, std::uint64_t key) const {
        const UnifiedCell& E = carrier_.cell(e);
        Colour T{1.0, 1.0, 1.0};
        LineSegment seg = leaving;
        if (leaving.face < 0) {
            return T * transmit(e, seg);
        }
        const Vec3 exit_local =
            E.geometry.faces[static_cast<std::size_t>(leaving.face)].point(leaving.st);
        seg.length = length(exit_local - leaving.origin);
        T = T * transmit(e, seg);
        Vec3 pos = E.placement.to_world(exit_local);
        const Vec3 start = E.placement.to_world(leaving.origin);
        const Vec3 dir = normalize(target - start);
        const Real full = length(target - start);
        Across x = carrier_.across(e, leaving.face, pos, key);
        int skip = e;
        // Every cell the segment crosses is one entry and one exit, so the count of cells
        // bounds the loop.
        for (int guard = 0; guard <= 2 * carrier_.count(); ++guard) {
            if (x.cell < 0) {
                CarrierHit h;
                const Real remaining = length(target - pos);
                if (!carrier_.first_region(pos, dir, skip, key, &h) ||
                    (h.cell != target_cell && h.distance >= remaining)) {
                    return T;
                }
                x = {h.cell, h.face, h.st};
                pos = h.point;
            }
            if (x.cell == target_cell) {
                return T;
            }
            const UnifiedCell& C = carrier_.cell(x.cell);
            const Vec3 o = C.placement.to_local(pos);
            const Vec3 d = C.placement.to_local_direction(dir);
            RayExit ex;
            if (!ray_exit(C.geometry, o, d, ex)) {
                return {};
            }
            // The cell is given the whole segment, from the event to the target, in its
            // frame, with where it leaves this cell.
            const LineSegment sg{C.placement.to_local(start), d, full, ex.face, ex.st};
            T = T * transmit(x.cell, sg);
            if (largest(T) <= 0.0) {
                return T;
            }
            pos = C.placement.to_world(ex.point);
            const int left = x.cell;
            x = carrier_.across(left, ex.face, pos, key);
            skip = left;
        }
        return {};
    }

    Colour Connector::connection(int e, const Answer& a, Vec3 xw, Colour weight,
                                 std::uint64_t key, std::size_t k, Vec2 u,
                                 ReadStats* stats) const {
        const UnifiedCell& E = carrier_.cell(e);
        if (!E.rays.kernel) {
            return {};
        }
        const int s = sources_[k];
        const UnifiedCell& S = carrier_.cell(s);
        const SourceToward t = S.source.toward(S.placement.to_local(xw), u);
        if (!(t.density > 0.0)) {
            return {};
        }
        const Vec3 pw = S.placement.to_world(t.point);
        const Vec3 nw = S.placement.to_world_direction(t.normal);
        const Vec3 to_light = pw - xw;
        const Real r2 = dot(to_light, to_light);
        if (!(r2 > 0.0)) {
            return {};
        }
        const Vec3 dir = (1.0 / std::sqrt(r2)) * to_light;
        // From the density's measure to what the radiance is counted per. A source that
        // no line reaches (a point light) is a delta: its `radiance` is the irradiance it
        // gives, so there is no cosine and no 1 / r^2 left; a source over a solid angle
        // needs none either.
        Real jacobian = 1.0 / t.density;
        if (t.measure == DensityMeasure::AREA && t.reachable) {
            const Real cosine = -dot(nw, dir);
            if (!(cosine > 0.0)) {
                return {};
            }
            jacobian = cosine / (r2 * t.density);
        }
        const KernelValue kv =
            E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)});
        if (kv.value.x <= 0.0 && kv.value.y <= 0.0 && kv.value.z <= 0.0) {
            return {};
        }
        stats->connections += 1;
        const Colour T = transmittance(e, kv.leaving, pw, s, key);
        if (largest(T) <= 0.0) {
            stats->blocked += 1;
            return {};
        }
        return jacobian * (weight * kv.value * T * t.radiance);
    }

}  // namespace bolt
