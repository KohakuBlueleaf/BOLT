#include "bolt/unified/ray_share.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    Real beam_unevenness(const BeamCount& beam) {
        if (!(beam.sum > 0.0) || !(beam.square > 0.0)) {
            return 0.0;
        }
        const Real m = static_cast<Real>(SUB_CELLS);
        const Real n_eff = beam.sum * beam.sum / beam.square;
        Real chi = 0.0;
        for (const Real w : beam.sub) {
            const Real d = w / beam.sum - 1.0 / m;
            chi += d * d;
        }
        return std::max<Real>(0.0, n_eff * m * chi - (m - 1.0));
    }

    Real ray_share(ShareSetting setting, bool field_law, const BeamCount* beam) {
        if (!field_law || setting == ShareSetting::ALL_RAYS) {
            return 1.0;
        }
        if (setting == ShareSetting::ALL_FIELD || !beam) {
            return 0.0;
        }
        const Real s = beam_unevenness(*beam);
        return s / (1.0 + s);
    }

    namespace {

        // The area of the piece's polygons on the side of the line `axis` = x (axis 0: s,
        // 1: t) where the coordinate is at most x.
        Real area_below(const ConvexSet& polygons, int axis, Real x) {
            const HalfPlane h{axis == 0 ? Vec2{-1.0, 0.0} : Vec2{0.0, -1.0},
                              axis == 0 ? Vec2{x, 0.0} : Vec2{0.0, x}};
            Real a = 0.0;
            for (const Polygon& p : polygons) {
                a += area(clip(p, h));
            }
            return a;
        }

        // The coordinate that halves the piece's measure along `axis`: bisection until the
        // interval no longer shrinks.
        Real median(const ConvexSet& polygons, int axis) {
            Vec2 lo{0.0, 0.0}, hi{0.0, 0.0};
            bool first = true;
            for (const Polygon& p : polygons) {
                Vec2 a, b;
                bounds(p, a, b);
                lo = first ? a : Vec2{std::min(lo.x, a.x), std::min(lo.y, a.y)};
                hi = first ? b : Vec2{std::max(hi.x, b.x), std::max(hi.y, b.y)};
                first = false;
            }
            Real l = axis == 0 ? lo.x : lo.y, h = axis == 0 ? hi.x : hi.y;
            const Real half = 0.5 * area(polygons);
            for (;;) {
                const Real mid = 0.5 * (l + h);
                if (!(mid > l && mid < h)) {
                    return mid;
                }
                (area_below(polygons, axis, mid) < half ? l : h) = mid;
            }
        }

    }  // namespace

    SubCells::SubCells(const CellGeometry& geometry, const CellEntries& entries)
        : geometry_(&geometry), entries_(&entries) {
        median_.reserve(entries.pieces.size());
        for (const EntryPiece& pc : entries.pieces) {
            median_.push_back({median(pc.polygons, 0), median(pc.polygons, 1)});
        }
    }

    int SubCells::of(bool out, int entry, Vec2 st, Vec3 w) const {
        const EntryRef ref = (out ? entries_->out_ref : entries_->in_ref)[static_cast<std::size_t>(entry)];
        const EntryPiece& pc = entries_->pieces[static_cast<std::size_t>(ref.piece)];
        const Vec2 m = median_[static_cast<std::size_t>(ref.piece)];
        const Frame f = geometry_->faces[static_cast<std::size_t>(pc.face)].frame();
        const int K = geometry_->K;
        const Vec2 s = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        const int du = s.x * K - static_cast<Real>(ref.square % K) >= 0.5 ? 1 : 0;
        const int dv = s.y * K - static_cast<Real>(ref.square / K) >= 0.5 ? 1 : 0;
        const int pu = st.x >= m.x ? 1 : 0, pv = st.y >= m.y ? 1 : 0;
        return pu + 2 * pv + 4 * du + 8 * dv;
    }

}  // namespace bolt
