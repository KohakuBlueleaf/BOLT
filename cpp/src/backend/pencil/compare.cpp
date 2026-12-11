#include "bolt/backend/pencil/compare.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        bool same_piece(const PencilHit& a, const PencilHit& b) {
            return a.kind == b.kind && a.cell == b.cell &&
                   (!a.key_known || !b.key_known || a.key == b.key);
        }

    }  // namespace

    bool lattice_edge_near(const PencilMap& map, std::size_t w, int i, int j) {
        const PencilView& v = map.pencil.views[w];
        const PencilHit& centre = map.at(w, i, j);
        for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
                const int x = i + di, y = j + dj;
                if ((di == 0 && dj == 0) || x < 0 || y < 0 || x >= v.width ||
                    y >= v.height) {
                    continue;
                }
                if (!same_piece(centre, map.at(w, x, y))) {
                    return true;
                }
            }
        }
        return false;
    }

    bool finer_edge_near(const PencilMap& coarse, const PencilMap& fine, std::size_t w,
                         int i, int j, int factor) {
        const PencilView& v = fine.pencil.views[w];
        const PencilHit& centre = coarse.at(w, i, j);
        const int x0 = std::max(0, (i - 1) * factor),
                  x1 = std::min(v.width - 1, (i + 2) * factor - 1);
        const int y0 = std::max(0, (j - 1) * factor),
                  y1 = std::min(v.height - 1, (j + 2) * factor - 1);
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                if (!same_piece(centre, fine.at(w, x, y))) {
                    return true;
                }
            }
        }
        return false;
    }

    MapComparison compare_maps(const PencilMap& raster, const PencilMap& lines,
                               bool keep_classes) {
        if (raster.pencil.views.size() != lines.pencil.views.size()) {
            throw std::invalid_argument("compare_maps: the pencils differ in views");
        }
        MapComparison out;
        for (std::size_t w = 0; w < raster.pencil.views.size(); ++w) {
            const PencilView& v = raster.pencil.views[w];
            const PencilView& u = lines.pencil.views[w];
            if (v.width != u.width || v.height != u.height) {
                throw std::invalid_argument("compare_maps: the lattices differ");
            }
            std::vector<PencilAgreement> classes;
            if (keep_classes) {
                classes.resize(static_cast<std::size_t>(v.width) *
                               static_cast<std::size_t>(v.height));
            }
            for (int j = 0; j < v.height; ++j) {
                for (int i = 0; i < v.width; ++i) {
                    const PencilHit& r = raster.at(w, i, j);
                    const PencilHit& l = lines.at(w, i, j);
                    PencilAgreement cls;
                    const bool none = r.kind == PencilHit::Kind::NONE &&
                                      l.kind == PencilHit::Kind::NONE;
                    const bool both = r.kind != PencilHit::Kind::NONE &&
                                      l.kind != PencilHit::Kind::NONE;
                    Real relative = 0.0;
                    if (both) {
                        relative = std::abs(r.distance - l.distance) /
                                   std::max(r.distance, l.distance);
                    }
                    const bool near_distance =
                        both && relative <= numerics().pencil_distance_round;
                    if (none || (near_distance && same_piece(r, l))) {
                        cls = PencilAgreement::AGREE;
                        if (both) {
                            out.worst_distance = std::max(out.worst_distance, relative);
                            if (r.side != 0 && l.side != 0 && r.side != l.side) {
                                out.side_wrong += 1;
                            }
                        }
                    } else if (near_distance) {
                        cls = PencilAgreement::TIED;
                    } else if (lattice_edge_near(raster, w, i, j) ||
                               lattice_edge_near(lines, w, i, j)) {
                        cls = PencilAgreement::BAND;
                    } else {
                        cls = PencilAgreement::UNEXPLAINED;
                    }
                    out.points += 1;
                    switch (cls) {
                        case PencilAgreement::AGREE:
                            out.agree += 1;
                            break;
                        case PencilAgreement::TIED:
                            out.tied += 1;
                            break;
                        case PencilAgreement::BAND:
                            out.band += 1;
                            break;
                        case PencilAgreement::UNEXPLAINED:
                            out.unexplained += 1;
                            break;
                    }
                    if (keep_classes) {
                        classes[static_cast<std::size_t>(j) *
                                    static_cast<std::size_t>(v.width) +
                                static_cast<std::size_t>(i)] = cls;
                    }
                }
            }
            if (keep_classes) {
                out.classes.push_back(std::move(classes));
            }
        }
        return out;
    }

}  // namespace bolt
