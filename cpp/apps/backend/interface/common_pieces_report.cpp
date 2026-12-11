// What common pieces change in the interface (docs/implementation.md 3), scene by scene: the
// pieces and entries without and with them, the pieces under 1e-3 of their leaf's area, whether
// the two interfaces are the same piece by piece (bit for bit), and how many cells of equal
// content still share one field part (the builder's key, which holds the pieces).
// Usage: common_pieces_report [n [K [CELL:FACE]]]   (the run's n and K, default 8 and 4; with a
// face, the pieces of it on shared parts without and with common pieces, for each scene)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    bool same_pieces(const Interface& a, const Interface& b) {
        if (a.pieces.size() != b.pieces.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece &p = a.pieces[i], &q = b.pieces[i];
            if (p.cell != q.cell || p.face != q.face || p.part != q.part || p.iu != q.iu ||
                p.iv != q.iv || !(p.leaf == q.leaf) || p.polygons.size() != q.polygons.size()) {
                return false;
            }
            for (std::size_t k = 0; k < p.polygons.size(); ++k) {
                if (p.polygons[k].size() != q.polygons[k].size()) {
                    return false;
                }
                for (std::size_t v = 0; v < p.polygons[k].size(); ++v) {
                    if (p.polygons[k][v].x != q.polygons[k][v].x ||
                        p.polygons[k][v].y != q.polygons[k][v].y) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    struct Measure {
        std::size_t pieces = 0;
        int entries = 0;
        long thin = 0, shared = 0;
        int regions = 0, distinct = 0;
        Interface itf;
    };

    Measure measure(std::vector<UnifiedCell>& cells, bool common) {
        Measure m;
        const AssembledScene scene = assemble(cells, 2, 2, 1, {}, common);
        m.itf = scene.faces;
        m.pieces = m.itf.pieces.size();
        m.entries = m.itf.entry_count();
        for (int i = 0; i < static_cast<int>(m.itf.pieces.size()); ++i) {
            m.thin += m.itf.pieces[i].area < 1e-3 * m.itf.leaf_area(i) ? 1 : 0;
            m.shared += m.itf.parts[m.itf.pieces[i].part].shared ? 1 : 0;
        }
        FieldBuildCounts counts;
        counts.l_p = 3;
        counts.l_d = 6;
        counts.max_events = 64;
        std::set<std::vector<std::uint64_t>> keys;
        for (std::size_t u = 0; u < cells.size(); ++u) {
            if (!cells[u].geometry.has_region()) {
                continue;
            }
            m.regions += 1;
            keys.insert(field_key(cells[u], scene.cell_entries[u], counts).words);
        }
        m.distinct = static_cast<int>(keys.size());
        return m;
    }

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 8, K = argc > 2 ? std::atoi(argv[2]) : 4;
    int face_cell = -1, face_face = -1;
    if (argc > 3) {
        std::sscanf(argv[3], "%d:%d", &face_cell, &face_face);
    }
    std::printf("common pieces on the scenes: n %d, K %d (pieces, entries, pieces under 1e-3 of their "
                "leaf, cells with a region and the field parts they do not share; 'same' when the "
                "two interfaces are the same piece by piece, bit for bit)\n", n, K);
    std::printf("%-16s | %7s %7s %9s %5s %9s | %7s %7s %9s %5s %9s | same\n", "scene", "pieces",
                "shared", "entries", "thin", "cells/own", "pieces", "shared", "entries", "thin",
                "cells/own");
    const auto report = [&](const std::string& name, std::vector<UnifiedCell> a) {
        std::vector<UnifiedCell> b = a;
        const Measure off = measure(a, false);
        const Measure on = measure(b, true);
        if (face_cell >= 0) {
            const auto count = [&](const Measure& m, bool shared) {
                long c = 0;
                for (const PositionPiece& p : m.itf.pieces) {
                    c += p.face == face_face && m.itf.parts[static_cast<std::size_t>(p.part)].shared == shared &&
                                 p.cell == face_cell
                             ? 1
                             : 0;
                }
                return c;
            };
            std::printf("  %s face (%d,%d) (interface cell numbering): pieces on shared parts %ld -> %ld, "
                        "on exposed parts %ld -> %ld\n", name.c_str(), face_cell, face_face,
                        count(off, true), count(on, true), count(off, false), count(on, false));
        }
        std::printf("%-16s | %7zu %7ld %9d %5ld %4d/%-4d | %7zu %7ld %9d %5ld %4d/%-4d | %s\n",
                    name.c_str(), off.pieces, off.shared, off.entries, off.thin, off.regions,
                    off.distinct, on.pieces, on.shared, on.entries, on.thin, on.regions,
                    on.distinct,
                    same_pieces(off.itf, on.itf) ? "same" : "differ");
        std::fflush(stdout);
    };
    for (const char* name : {"steps", "two_boxes", "three_rooms", "sphere", "rough_row", "two_rooms",
                             "box", "big_lamp", "mat_diffuse"}) {
        try {
            const std::vector<std::string> kit_names = kit_scene_names();
            const bool kit = std::find(kit_names.begin(), kit_names.end(), std::string(name)) !=
                             kit_names.end();
            const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(
                kit ? kit_scene_by_name(name, 16, 16) : scene_by_name(name, 16, 16));
            report(name, unified_scene(scene, n, K).cells);
        } catch (const std::exception& e) {
            std::printf("%-16s | %s\n", name, e.what());
        }
    }
    for (const char* name : {"room", "room_twice", "mirror_wall", "room_moved", "room_gallery",
                             "room_glass"}) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {3, 6, 4, 1};
        counts.handover_m = 2;
        counts.table_q = 2;
        counts.table_s = 1;
        Arrangement a = make_arrangement(name, 8, 8, counts);
        std::vector<UnifiedCell> cells;
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        report(name, std::move(cells));
    }
    return 0;
}
