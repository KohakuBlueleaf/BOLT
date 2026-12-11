#include "bolt/backend/channels/channels.hpp"

#include <algorithm>
#include <limits>
#include <tuple>

#include "bolt/core/keyed.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    namespace {

        // The keyed rank of a cell among those that hold one point of a line: lower wins
        // (the carrier's own rule for regions met at the very same distance).
        std::uint64_t keyed_rank(std::uint64_t key, int cell) {
            return mix64(key ^ mix64(static_cast<std::uint64_t>(cell) + 1));
        }

    }  // namespace

    Channels::Channels(const Carrier& carrier, const AssembledScene& scene)
        : carrier_(carrier), scene_(scene) {
        const std::size_t cells = static_cast<std::size_t>(carrier.count());
        locators_.resize(cells);
        plane_first_.assign(cells + 1, 0);
        for (std::size_t c = 0; c < cells; ++c) {
            const UnifiedCell& cell = carrier.cell(static_cast<int>(c));
            plane_first_[c + 1] = plane_first_[c];
            if (!cell.geometry.has_region()) {
                continue;
            }
            locators_[c] = std::make_unique<EntryLocator>(cell.geometry,
                                                          scene.cell_entries[c]);
            for (const FaceGeometry& f : cell.geometry.faces) {
                planes_.push_back({cell.placement.to_world(f.origin),
                                   cell.placement.to_world_direction(f.normal())});
                plane_first_[c + 1] += 1;
            }
        }
        const EntryNumbering& num = scene.numbering;
        const Interface& faces = scene.faces;
        const std::size_t entries = static_cast<std::size_t>(num.entry_count);
        kind_.assign(entries, Kind::NONE);
        twin_.assign(entries, {-1, -1});
        // Every out-entry is a bundle: through a shared part its twin, else exposed.
        for (std::size_t g = 0; g < entries; ++g) {
            if (num.side_of[g] != SIDE_OUT) {
                continue;
            }
            const PositionPiece& piece = faces.pieces[static_cast<std::size_t>(
                faces.entry_piece(static_cast<int>(g)))];
            const Part& part = faces.parts[static_cast<std::size_t>(piece.part)];
            bundles_ += 1;
            if (!part.shared) {
                kind_[g] = Kind::EXPOSED;
                continue;
            }
            const bool on_a = piece.cell == part.cell_a && piece.face == part.face_a;
            const int other = on_a ? part.cell_b : part.cell_a;
            kind_[g] = Kind::SHARED;
            twin_[g] = {scene.cell_of_face_cell[static_cast<std::size_t>(other)],
                        on_a ? part.face_b : part.face_a};
        }
        // The exposed bundles' faces: the support of the empty space's table, a column of
        // G the in-entries an out-entry reaches, reduced to (cell, face).
        const Triplets& G = scene.table.G;
        std::vector<std::tuple<int, int, int>> reached;
        reached.reserve(G.vals.size());
        for (std::size_t k = 0; k < G.vals.size(); ++k) {
            if (!(G.vals[k] > 0.0) || kind_[static_cast<std::size_t>(G.cols[k])] != Kind::EXPOSED) {
                continue;
            }
            const int row = G.rows[k];
            reached.emplace_back(G.cols[k], num.cell_of[static_cast<std::size_t>(row)],
                                 faces.pieces[static_cast<std::size_t>(faces.entry_piece(row))].face);
        }
        std::sort(reached.begin(), reached.end());
        reached.erase(std::unique(reached.begin(), reached.end()), reached.end());
        first_.assign(entries + 1, 0);
        for (const auto& [out, cell, face] : reached) {
            first_[static_cast<std::size_t>(out) + 1] += 1;
            faces_.push_back({cell, face});
        }
        for (std::size_t g = 0; g < entries; ++g) {
            first_[g + 1] += first_[g];
        }
    }

    std::pair<const std::pair<int, int>*, const std::pair<int, int>*> Channels::list(
        int out) const {
        const std::size_t g = static_cast<std::size_t>(out);
        return {faces_.data() + first_[g], faces_.data() + first_[g + 1]};
    }

    int Channels::bundle(int cell, int face, Vec2 st, Vec3 direction) const {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (cell < 0 || !locators_[c]) {
            return -1;
        }
        bool out = false;
        const int e = locators_[c]->find(
            face, st, carrier_.cell(cell).placement.to_local_direction(direction), &out);
        if (e < 0 || !out) {
            return -1;
        }
        return scene_.numbering.out_global[c][static_cast<std::size_t>(e)];
    }

    NextCell Channels::live(const Leaving& line, ChannelCounts* counts) const {
        ChannelCounts scratch;
        long* tested = &(counts ? counts : &scratch)->live_faces_tested;
        if (line.cell >= 0) {
            const Across x = carrier_.across(line.cell, line.face, line.point, line.key, tested);
            if (x.cell >= 0) {
                return {x.cell, x.face, x.st, line.point, 0.0};
            }
        }
        CarrierHit h;
        if (!carrier_.first_region(line.point, line.direction, line.cell, line.key, &h,
                                   tested)) {
            return {};
        }
        return {h.cell, h.face, h.st, h.point, h.distance};
    }

    NextCell Channels::next(const Leaving& line, ChannelCounts* counts) const {
        ChannelCounts scratch;
        ChannelCounts& n = counts ? *counts : scratch;
        n.steps += 1;
        const int out = bundle(line.cell, line.face, line.st, line.direction);
        if (out < 0) {
            n.no_bundle += 1;
            return live(line, &n);
        }
        const std::size_t g = static_cast<std::size_t>(out);
        if (kind_[g] == Kind::SHARED) {
            // The twin: the line leaves one cell and enters the other at the same point.
            n.shared += 1;
            const int c = twin_[g].first, f = twin_[g].second;
            const UnifiedCell& cell = carrier_.cell(c);
            return {c, f,
                    cell.geometry.faces[static_cast<std::size_t>(f)].coords(
                        cell.placement.to_local(line.point)),
                    line.point, 0.0};
        }
        const auto [begin, end] = list(out);
        if (begin == end) {
            n.stored_sink += 1;
            return {};
        }
        n.listed += 1;
        constexpr Real INF = std::numeric_limits<Real>::infinity();
        Real best = INF;
        std::uint64_t best_rank = 0;
        NextCell hit;
        for (const std::pair<int, int>* it = begin; it != end; ++it) {
            n.faces_tested += 1;
            const Plane& pl = plane(it->first, it->second);
            const Real dn = dot(line.direction, pl.normal);
            if (!(dn < 0.0)) {
                continue;
            }
            const Real t = dot(pl.point - line.point, pl.normal) / dn;
            if (!(t >= 0.0) || t > best) {
                continue;
            }
            const UnifiedCell& cell = carrier_.cell(it->first);
            const FaceGeometry& g_face = cell.geometry.faces[static_cast<std::size_t>(it->second)];
            const Vec3 point = line.point + t * line.direction;
            const Vec2 st = g_face.coords(cell.placement.to_local(point));
            if (inside_margin(g_face.polygon, st) < 0.0) {
                continue;
            }
            const std::uint64_t rank = keyed_rank(line.key, it->first);
            if (t < best || rank < best_rank) {
                best = t;
                best_rank = rank;
                hit = {it->first, it->second, st, point, t};
            }
        }
        if (hit.cell >= 0) {
            return hit;
        }
        n.fallbacks += 1;
        return live(line, &n);
    }

}  // namespace bolt
