#include "bolt/backend/empty/reach.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        constexpr Real INF = std::numeric_limits<Real>::infinity();
        // A square's cone is tested as PARTS x PARTS parts (a tighter cone each).
        constexpr int PARTS = 4;

        void add(VectorBox& b, Vec3 v) {
            b.lo = {std::min(b.lo.x, v.x), std::min(b.lo.y, v.y), std::min(b.lo.z, v.z)};
            b.hi = {std::max(b.hi.x, v.x), std::max(b.hi.y, v.y), std::max(b.hi.z, v.z)};
        }

        VectorBox empty_box() {
            return {{INF, INF, INF}, {-INF, -INF, -INF}};
        }

        Real extent(const VectorBox& b) {
            return std::max({b.hi.x - b.lo.x, b.hi.y - b.lo.y, b.hi.z - b.lo.z});
        }

        // The face's outward-normal test: the smallest n . b over the box (a line enters a
        // region by a face it looks against: some direction must have it below 0).
        Real against(const VectorBox& S, Vec3 n) {
            return (n.x > 0.0 ? S.lo.x : S.hi.x) * n.x + (n.y > 0.0 ? S.lo.y : S.hi.y) * n.y +
                   (n.z > 0.0 ? S.lo.z : S.hi.z) * n.z;
        }

    }  // namespace

    VectorBox square_directions_box(int K, int k) {
        // The map's slope is at most 2 per unit of the square's own coordinate, doubled by
        // the map to [-1, 1]: between the points of a lattice of S x S per square a point of
        // the square is within 4 / (K S) of one of them.
        constexpr int S = 8;
        const Real pad = numerics().channel_pad;
        Real xlo = INF, xhi = -INF, ylo = INF, yhi = -INF;
        for (int j = 0; j <= S; ++j) {
            for (int i = 0; i <= S; ++i) {
                const Vec2 d = square_to_disc({(k % K + static_cast<Real>(i) / S) / K,
                                               (k / K + static_cast<Real>(j) / S) / K});
                xlo = std::min(xlo, d.x);
                xhi = std::max(xhi, d.x);
                ylo = std::min(ylo, d.y);
                yhi = std::max(yhi, d.y);
            }
        }
        const Real reach = 4.0 / (static_cast<Real>(K) * S) + pad;
        xlo -= reach;
        xhi += reach;
        ylo -= reach;
        yhi += reach;
        const Real fx = std::max(std::fabs(xlo), std::fabs(xhi)),
                   fy = std::max(std::fabs(ylo), std::fabs(yhi));
        const Real nx = xlo > 0.0 ? xlo : xhi < 0.0 ? -xhi : 0.0,
                   ny = ylo > 0.0 ? ylo : yhi < 0.0 ? -yhi : 0.0;
        VectorBox b = empty_box();
        add(b, {xlo, ylo, std::sqrt(std::max<Real>(0.0, 1.0 - fx * fx - fy * fy)) - pad});
        add(b, {xhi, yhi, std::min<Real>(1.0, std::sqrt(std::max<Real>(0.0, 1.0 - nx * nx - ny * ny)) + pad)});
        b.lo.z = std::max<Real>(b.lo.z, -pad);
        return b;
    }

    VectorBox direction_box(Vec3 v) {
        const Real pad = numerics().channel_pad;
        return {{v.x - pad, v.y - pad, v.z - pad}, {v.x + pad, v.y + pad, v.z + pad}};
    }

    bool cone_meets_box(const VectorBox& B, const VectorBox& H) {
        Real lower = 0.0, upper = INF;
        const Real lo[3] = {B.lo.x, B.lo.y, B.lo.z}, hi[3] = {B.hi.x, B.hi.y, B.hi.z};
        const Real h0[3] = {H.lo.x, H.lo.y, H.lo.z}, h1[3] = {H.hi.x, H.hi.y, H.hi.z};
        for (int a = 0; a < 3; ++a) {
            // lambda lo <= h1 and lambda hi >= h0.
            if (lo[a] > 0.0) {
                upper = std::min(upper, h1[a] / lo[a]);
            } else if (lo[a] < 0.0) {
                lower = std::max(lower, h1[a] / lo[a]);
            } else if (h1[a] < 0.0) {
                return false;
            }
            if (hi[a] > 0.0) {
                lower = std::max(lower, h0[a] / hi[a]);
            } else if (hi[a] < 0.0) {
                upper = std::min(upper, h0[a] / hi[a]);
            } else if (h0[a] > 0.0) {
                return false;
            }
        }
        return upper > 0.0 && lower <= upper;
    }

    BundleReach::BundleReach(const Interface& itf) : itf_(itf) {
        for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
            const Region& reg = itf.regions[static_cast<std::size_t>(c)];
            for (int f = 0; f < itf.face_count(c); ++f) {
                FaceInfo info;
                info.face = {c, f};
                const RegionFace rf = reg.face(f);
                if (reg.is_box()) {
                    for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                        info.vertices.push_back(rf.point(st));
                    }
                } else {
                    info.vertices = reg.polygon(f);
                }
                info.normal = rf.normal;
                faces_.push_back(std::move(info));
            }
            for (const int K : {itf.K_of(c), PARTS * itf.K_of(c)}) {
                bool have = false;
                for (const auto& entry : boxes_) {
                    have = have || entry.first == K;
                }
                if (!have) {
                    std::vector<VectorBox> list;
                    for (int k = 0; k < K * K; ++k) {
                        list.push_back(square_directions_box(K, k));
                    }
                    boxes_.emplace_back(K, std::move(list));
                }
            }
        }
    }

    const std::vector<VectorBox>& BundleReach::boxes_of(int K) const {
        for (const auto& entry : boxes_) {
            if (entry.first == K) {
                return entry.second;
            }
        }
        return boxes_.front().second;
    }

    BundleReach::OfPiece BundleReach::of(int piece) const {
        OfPiece out;
        out.owner_ = this;
        const PositionPiece& P = itf_.pieces[static_cast<std::size_t>(piece)];
        out.frame_ = itf_.regions[static_cast<std::size_t>(P.cell)].frame(P.face);
        out.K_ = itf_.K_of(P.cell);
        const PlaneCoords pe = itf_.plane(P.cell, P.face);
        const Frame& fr = out.frame_;
        const auto local = [&](Vec3 x) { return Vec3{dot(x, fr.t1), dot(x, fr.t2), dot(x, fr.m)}; };
        std::vector<Vec3> pl;
        for (const Polygon& poly : P.polygons) {
            for (const Vec2 v : poly) {
                pl.push_back(local(pe.point(v)));
            }
        }
        const Real pad = numerics().channel_pad;
        for (const Polygon& poly : P.polygons) {
            for (const Vec2 v : poly) {
                out.piece_.push_back(pe.point(v));
            }
        }
        for (const Vec3& a : out.piece_) {
            out.piece_extent_ = std::max(out.piece_extent_, length(a - out.piece_.front()));
        }
        for (const FaceInfo& F : faces_) {
            if (F.face.cell == P.cell) {
                continue;
            }
            VectorBox H = empty_box();
            for (const Vec3& X : F.vertices) {
                const Vec3 x = local(X);
                for (const Vec3& p : pl) {
                    add(H, x - p);
                }
            }
            const Real w = pad * extent(H);
            // A face wholly behind the piece's plane is met by no outgoing line.
            if (H.hi.z < -w) {
                continue;
            }
            H.lo = H.lo - Vec3{w, w, w};
            H.hi = H.hi + Vec3{w, w, w};
            out.cands_.push_back({static_cast<std::size_t>(&F - faces_.data()), F.face, H, local(F.normal)});
        }
        return out;
    }

    bool BundleReach::OfPiece::kept(const Cand& c, const VectorBox& B) const {
        return against(B, c.n) < numerics().channel_pad && cone_meets_box(B, c.H);
    }

    namespace {

        // The signed distance of the point x of a convex planar polygon's plane inside its
        // edges (the least over the edges, positive inside), the polygon given by its
        // vertices and its normal n; `sign` the polygon's winding about n.
        Real inside_distance(const std::vector<Vec3>& v, Vec3 n, Real sign, Vec3 x) {
            Real least = std::numeric_limits<Real>::infinity();
            for (std::size_t i = 0; i < v.size(); ++i) {
                const Vec3 e = v[(i + 1) % v.size()] - v[i];
                const Real len = length(e);
                if (len > 0.0) {
                    least = std::min(least, sign * dot(cross(e, x - v[i]), n) / len);
                }
            }
            return least;
        }

    }  // namespace

    void BundleReach::OfPiece::square(int k, std::vector<FaceRef>* out) const {
        out->clear();
        const std::vector<VectorBox>& coarse = owner_->boxes_of(K_);
        const std::vector<VectorBox>& finer = owner_->boxes_of(PARTS * K_);
        const int iu = k % K_, iv = k / K_;
        std::vector<std::size_t> kept_list;
        for (std::size_t ci = 0; ci < cands_.size(); ++ci) {
            const Cand& c = cands_[ci];
            if (!kept(c, coarse[static_cast<std::size_t>(k)])) {
                continue;
            }
            for (int h = 0; h < PARTS * PARTS; ++h) {
                if (kept(c, finer[static_cast<std::size_t>((PARTS * iu + h % PARTS) +
                                                           PARTS * K_ * (PARTS * iv + h / PARTS))])) {
                    kept_list.push_back(ci);
                    break;
                }
            }
        }
        // The faces every line of the bundle enters, and what lies wholly behind them.
        const Real pad = numerics().channel_pad;
        const VectorBox& B = coarse[static_cast<std::size_t>(k)];
        Vec3 gens[8];
        for (int g = 0; g < 8; ++g) {
            const Vec3 b{(g & 1) ? B.hi.x : B.lo.x, (g & 2) ? B.hi.y : B.lo.y, (g & 4) ? B.hi.z : B.lo.z};
            gens[g] = b.x * frame_.t1 + b.y * frame_.t2 + b.z * frame_.m;
        }
        std::vector<char> hidden(kept_list.size(), 0);
        for (std::size_t a = 0; a < kept_list.size(); ++a) {
            const FaceInfo& G = owner_->faces_[cands_[kept_list[a]].index];
            const Vec3 at = G.vertices.front();
            bool total = true;
            for (int g = 0; g < 8 && total; ++g) {
                total = dot(gens[g], G.normal) < -pad;
            }
            for (std::size_t j = 0; j < piece_.size() && total; ++j) {
                total = dot(piece_[j] - at, G.normal) > pad * piece_extent_;
            }
            if (!total) {
                continue;
            }
            // The polygon's winding about its normal and its size.
            Real sign = 0.0, extent = 0.0;
            for (std::size_t i = 0; i + 2 < G.vertices.size() && sign == 0.0; ++i) {
                const Real w = dot(cross(G.vertices[i + 1] - G.vertices[i], G.vertices[i + 2] - G.vertices[i + 1]), G.normal);
                sign = w > 0.0 ? 1.0 : w < 0.0 ? -1.0 : 0.0;
            }
            for (const Vec3& v : G.vertices) {
                extent = std::max(extent, length(v - at));
            }
            if (sign == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < piece_.size() && total; ++j) {
                for (int g = 0; g < 8 && total; ++g) {
                    const Real t = dot(at - piece_[j], G.normal) / dot(gens[g], G.normal);
                    const Vec3 x = piece_[j] + t * gens[g];
                    total = inside_distance(G.vertices, G.normal, sign, x) > pad * extent;
                }
            }
            if (!total) {
                continue;
            }
            for (std::size_t b2 = 0; b2 < kept_list.size(); ++b2) {
                if (b2 == a) {
                    continue;
                }
                const FaceInfo& F = owner_->faces_[cands_[kept_list[b2]].index];
                Real reach = 0.0;
                for (const Vec3& X : F.vertices) {
                    reach = std::max(reach, length(X - at));
                }
                bool behind = true;
                for (const Vec3& X : F.vertices) {
                    behind = behind && dot(X - at, G.normal) <= -pad * reach;
                }
                if (behind) {
                    hidden[b2] = 1;
                }
            }
        }
        for (std::size_t a = 0; a < kept_list.size(); ++a) {
            if (!hidden[a]) {
                out->push_back(cands_[kept_list[a]].face);
            }
        }
    }

    void BundleReach::OfPiece::direction(Vec3 d, std::vector<FaceRef>* out) const {
        out->clear();
        const VectorBox B = direction_box({dot(d, frame_.t1), dot(d, frame_.t2), dot(d, frame_.m)});
        for (const Cand& c : cands_) {
            if (kept(c, B)) {
                out->push_back(c.face);
            }
        }
    }

    void BundleReach::OfPiece::direction_among(Vec3 d, const std::vector<FaceRef>& among,
                                               std::vector<FaceRef>* out) const {
        out->clear();
        const VectorBox B = direction_box({dot(d, frame_.t1), dot(d, frame_.t2), dot(d, frame_.m)});
        std::size_t c = 0;
        for (const FaceRef& f : among) {
            while (c < cands_.size() && (cands_[c].face.cell < f.cell ||
                                         (cands_[c].face.cell == f.cell && cands_[c].face.face < f.face))) {
                ++c;
            }
            if (c < cands_.size() && cands_[c].face.cell == f.cell && cands_[c].face.face == f.face &&
                kept(cands_[c], B)) {
                out->push_back(f);
            }
        }
    }

}  // namespace bolt
