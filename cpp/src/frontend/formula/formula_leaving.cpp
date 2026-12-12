#include "formula_leaving.hpp"

#include <algorithm>
#include <cmath>

#include "formula_geometry.hpp"
#include "bolt/core/frame.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // The second coordinates of the places and the shifts of the directions run through
            // low-discrepancy sequences of the line's position index (the golden ratio, and the
            // two constants of the plastic number's sequence), so that no two positions share a
            // direction's shift or a second coordinate.
            constexpr Real GOLDEN = 0.6180339887498949;
            constexpr Real PLASTIC_U = 0.7548776662466927, PLASTIC_V = 0.5698402909980532;

            Real fraction(Real x) {
                return x - std::floor(x);
            }

            // The point of a patch's support at the fraction s of its area (the fragments in
            // order, each fanned into triangles) with the second coordinate t of the triangle's
            // map; `piece` and `reach` of the fragment it falls in.
            Vec3 place_on_patch(const PatchSet& patches, const Patch& patch, Real s, Real t,
                                int* piece, Real* reach) {
                Real total = 0.0;
                for (const int fi : patch.fragments) {
                    total += patches.fragments()[static_cast<std::size_t>(fi)].area;
                }
                Real target = s * total;
                const Fragment* chosen = nullptr;
                for (const int fi : patch.fragments) {
                    const Fragment& f = patches.fragments()[static_cast<std::size_t>(fi)];
                    chosen = &f;
                    if (target < f.area) {
                        break;
                    }
                    target -= f.area;
                }
                *piece = chosen->piece;
                *reach = 0.25 * std::sqrt(chosen->area);
                // The triangle of the fragment's fan that holds the remaining area.
                const Poly3& poly = chosen->poly;
                for (std::size_t j = 1; j + 1 < poly.size(); ++j) {
                    const Real at = 0.5 * length(cross(poly[j] - poly[0], poly[j + 1] - poly[0]));
                    if (target < at || j + 2 == poly.size()) {
                        const Real a = at > 0.0 ? std::min<Real>(std::max<Real>(target / at, 0.0), 0.999999) : Real(0.5);
                        return triangle_map(poly[0], poly[j], poly[j + 1], a, t);
                    }
                    target -= at;
                }
                return chosen->centroid;
            }

        }  // namespace

        LeavingLattice leaving_lattice(int n) {
            LeavingLattice r;
            n = std::max(1, n);
            r.side = std::max(1, static_cast<int>(std::lround(std::sqrt(std::sqrt(static_cast<Real>(n))))));
            r.positions = std::max(1, n / (r.side * r.side));
            return r;
        }

        LeavingPlace leaving_place(const PatchSet& patches, const std::vector<Piece>& pieces, int l,
                                   int i, int n, Vec2 u) {
            LeavingPlace out;
            const LeavingLattice lat = leaving_lattice(n);
            const int per = lat.side * lat.side;
            const int id = i % per;
            const int ip = (i / per) % lat.positions;
            // The place on the support: the stratum of the position index, shifted by u.x.
            const Real s = (ip + fraction(u.x)) / static_cast<Real>(lat.positions);
            const Real t = fraction(u.x + ip * GOLDEN);
            // The direction in the state's domain (the unit square): the stratum of the direction
            // index, shifted by u.y, differently for each position.
            const Real sx = (id % lat.side + fraction(u.y + ip * PLASTIC_U)) / static_cast<Real>(lat.side);
            const Real sy = (id / lat.side + fraction(u.y + ip * PLASTIC_V)) / static_cast<Real>(lat.side);
            const int p = patches.patch_of_leaving(l);
            const Patch& patch = patches.patch(p);
            const int K = static_cast<int>(std::lround(std::sqrt(static_cast<Real>(patches.square_count()))));
            const int square = l - patches.leaving_first(p);
            // The lattice is whole: positions x side^2 lines of equal weight; a line beyond it (n
            // not a whole lattice) carries nothing, so no stratum is taken twice.
            const int whole = lat.positions * per;
            if (i >= whole) {
                out.weight = 0.0;
                return out;
            }
            out.weight = 1.0 / static_cast<Real>(whole);
            if (patch.box) {
                out.box = true;
                if (patch.samples.empty()) {
                    out.origin = patch.centroid;
                } else {
                    const std::size_t count = patch.samples.size();
                    out.origin = patch.samples[std::min(count - 1, static_cast<std::size_t>(s * count))];
                }
                if (patch.uniform) {
                    // The sphere, by the area-preserving map of the unit square.
                    const Real z = 1.0 - 2.0 * sx, r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
                    const Real phi = 2.0 * PI * sy;
                    out.direction = Vec3{Real(r * std::cos(phi)), Real(r * std::sin(phi)), z};
                } else {
                    // The two hemispheres' squares, as PatchSet::tent and state_of number them.
                    static const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                    static const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                    const bool upper = square < K * K;
                    const int k = upper ? square : square - K * K;
                    out.direction = face_square_direction(upper ? up : down,
                                                          {(k % K + sx) / K, (k / K + sy) / K}, true);
                }
                return out;
            }
            if (patch.fragments.empty()) {
                out.origin = patch.centroid;
                out.weight = 0.0;
                return out;
            }
            out.origin = place_on_patch(patches, patch, s, t, &out.piece, &out.reach);
            const Piece& source = pieces[static_cast<std::size_t>(out.piece)];
            const Frame side = patch.side > 0 ? source.frame
                                              : Frame{source.frame.t1, -1.0 * source.frame.t2, -1.0 * source.frame.m};
            out.normal = side.m;
            if (patch.uniform) {
                // The cosine-weighted hemisphere about the fragment's own side: the squares of its
                // frame, all of them (the state holds the whole hemisphere).
                out.direction = face_square_direction(side, {sx, sy}, true);
            } else {
                // The state's own direction square of the patch's frame.
                out.direction = face_square_direction(patch.frame, {(square % K + sx) / K, (square / K + sy) / K}, true);
                if (!(dot(out.direction, side.m) > 0.0)) {
                    out.weight = 0.0;
                }
            }
            return out;
        }

    }  // namespace detail

}  // namespace bolt
