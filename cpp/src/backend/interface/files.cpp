#include "bolt/backend/interface/files.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"

namespace bolt {

    namespace {

        using I4 = std::vector<int32_t>;
        using F8 = std::vector<Real>;

        // A list of convex sets as three arrays: each set's first polygon (and the end),
        // each polygon's first vertex (and the end), the vertices (s, t).
        void write_sets(const std::vector<const ConvexSet*>& sets, const std::string& base) {
            I4 set_start{0}, poly_start{0};
            F8 st;
            for (const ConvexSet* s : sets) {
                for (const Polygon& p : *s) {
                    for (const Vec2 v : p) {
                        st.push_back(v.x);
                        st.push_back(v.y);
                    }
                    poly_start.push_back(static_cast<int32_t>(st.size() / 2));
                }
                set_start.push_back(static_cast<int32_t>(poly_start.size() - 1));
            }
            write_npy(base + "_set_start.npy", set_start);
            write_npy(base + "_polygon_start.npy", poly_start);
            write_npy(base + "_vertices_st.npy", st, {st.size() / 2, 2});
        }

        std::vector<ConvexSet> read_sets(const std::string& base) {
            const I4 set_start = read_npy_i4(base + "_set_start.npy");
            const I4 poly_start = read_npy_i4(base + "_polygon_start.npy");
            const F8 st = read_npy_f8(base + "_vertices_st.npy");
            std::vector<ConvexSet> out(set_start.size() - 1);
            for (size_t s = 0; s + 1 < set_start.size(); ++s) {
                for (int p = set_start[s]; p < set_start[s + 1]; ++p) {
                    Polygon poly;
                    for (int v = poly_start[p]; v < poly_start[p + 1]; ++v) {
                        poly.push_back({st[2 * v], st[2 * v + 1]});
                    }
                    out[s].push_back(std::move(poly));
                }
            }
            return out;
        }

    }  // namespace

    std::string numerics_json() {
        std::istringstream lines(numerics_text());
        std::string line, out = "  \"numerics\": {";
        bool first = true;
        while (std::getline(lines, line)) {
            const std::size_t eq = line.find(" = ");
            if (eq == std::string::npos) {
                continue;
            }
            out += (first ? "\n    \"" : ",\n    \"") + line.substr(0, eq) +
                   "\": " + line.substr(eq + 3);
            first = false;
        }
        return out + "\n  },\n";
    }

    void write_triplets(const Triplets& t, const std::string& dir, const std::string& prefix) {
        write_npy(dir + "/" + prefix + "_rows.npy", I4(t.rows.begin(), t.rows.end()));
        write_npy(dir + "/" + prefix + "_cols.npy", I4(t.cols.begin(), t.cols.end()));
        write_npy(dir + "/" + prefix + "_vals.npy", t.vals);
    }

    void write_interface(const Interface& itf, const std::string& scene_name, int m,
                         const std::string& dir) {
        std::filesystem::create_directories(dir);
        const std::string d = dir + "/";
        // Regions.
        F8 centre, axis, half;
        for (const Region& r : itf.regions) {
            for (int i = 0; i < 3; ++i) {
                centre.push_back(r.centre[i]);
                half.push_back(r.half[i]);
                for (int j = 0; j < 3; ++j) {
                    axis.push_back(r.axis[i][j]);
                }
            }
        }
        const std::size_t R = itf.regions.size();
        write_npy(d + "region_centre.npy", centre, {R, 3});
        write_npy(d + "region_axis.npy", axis, {R, 3, 3});
        write_npy(d + "region_half.npy", half, {R, 3});
        // Regions that are not boxes: each region's first face, whether it is a box, and
        // for every face its plane (normal, point, first axis u), its bounding rectangle
        // (origin, eu, ev, normal) and its polygon's corners; written only when a region
        // is not a box (a scene of boxes writes exactly what it always wrote).
        bool general = false;
        for (const Region& r : itf.regions) {
            general = general || !r.is_box();
        }
        if (general) {
            I4 box;
            F8 planes, rects, corners, own_v;
            bool any_own_v = false;
            I4 corner_start{0};
            for (const Region& r : itf.regions) {
                box.push_back(r.is_box() ? 1 : 0);
                for (int f = 0; f < r.face_count(); ++f) {
                    const Region::Plane pl = r.plane(f);
                    const Frame fr = r.frame(f);
                    for (const Vec3 v : {pl.normal, pl.point, fr.t1}) {
                        planes.insert(planes.end(), {v.x, v.y, v.z});
                    }
                    const bool own = !r.is_box() && r.planes[static_cast<std::size_t>(f)].own_v;
                    any_own_v = any_own_v || own;
                    own_v.insert(own_v.end(), {own ? Real(1.0) : Real(0.0), fr.t2.x, fr.t2.y, fr.t2.z});
                    const RegionFace rf = r.face(f);
                    for (const Vec3 v : {rf.origin, rf.eu, rf.ev, rf.normal}) {
                        rects.insert(rects.end(), {v.x, v.y, v.z});
                    }
                    for (const Vec3 v : r.polygon(f)) {
                        corners.insert(corners.end(), {v.x, v.y, v.z});
                    }
                    corner_start.push_back(static_cast<int32_t>(corners.size() / 3));
                }
            }
            const std::size_t NF = static_cast<std::size_t>(itf.face_total());
            write_npy(d + "region_face_start.npy",
                      I4(itf.face_start.begin(), itf.face_start.end()));
            write_npy(d + "region_is_box.npy", box);
            write_npy(d + "face_plane.npy", planes, {NF, 3, 3});
            write_npy(d + "face_rectangle.npy", rects, {NF, 4, 3});
            // The second axis of the faces that were given one (a left-handed face), written
            // only when there is one: (1, v) a face that has it, (0, ...) the others.
            if (any_own_v) {
                write_npy(d + "face_own_v.npy", own_v, {NF, 4});
            }
            write_npy(d + "face_corner_start.npy", corner_start);
            write_npy(d + "face_corners.npy", corners, {corners.size() / 3, 3});
        }
        write_npy(d + "face_nu.npy", I4(itf.face_nu.begin(), itf.face_nu.end()));
        write_npy(d + "face_nv.npy", I4(itf.face_nv.begin(), itf.face_nv.end()));
        write_npy(d + "cell_n.npy", I4(itf.cell_n.begin(), itf.cell_n.end()));
        write_npy(d + "cell_K.npy", I4(itf.cell_K.begin(), itf.cell_K.end()));
        write_npy(d + "piece_entry_start.npy",
                  I4(itf.piece_entry_start.begin(), itf.piece_entry_start.end()));
        // Parts.
        I4 shared, ca, fa, cb, fb;
        F8 parea, popen;
        std::vector<const ConvexSet*> regions, opens;
        for (const Part& p : itf.parts) {
            shared.push_back(p.shared ? 1 : 0);
            ca.push_back(p.cell_a);
            fa.push_back(p.face_a);
            cb.push_back(p.cell_b);
            fb.push_back(p.face_b);
            parea.push_back(p.area);
            popen.push_back(p.open_area);
            regions.push_back(&p.region);
            opens.push_back(&p.open);
        }
        write_npy(d + "part_shared.npy", shared);
        write_npy(d + "part_cell_a.npy", ca);
        write_npy(d + "part_face_a.npy", fa);
        write_npy(d + "part_cell_b.npy", cb);
        write_npy(d + "part_face_b.npy", fb);
        write_npy(d + "part_area.npy", parea);
        write_npy(d + "part_open_area.npy", popen);
        write_sets(regions, d + "part_region");
        write_sets(opens, d + "part_open");
        // Pieces.
        I4 pc, pf, pp, pu, pv;
        F8 pa;
        std::vector<const ConvexSet*> polys;
        for (const PositionPiece& p : itf.pieces) {
            pc.push_back(p.cell);
            pf.push_back(p.face);
            pp.push_back(p.part);
            pu.push_back(p.iu);
            pv.push_back(p.iv);
            pa.push_back(p.area);
            polys.push_back(&p.polygons);
        }
        write_npy(d + "piece_cell.npy", pc);
        write_npy(d + "piece_face.npy", pf);
        write_npy(d + "piece_part.npy", pp);
        write_npy(d + "piece_iu.npy", pu);
        write_npy(d + "piece_iv.npy", pv);
        write_npy(d + "piece_area.npy", pa);
        write_sets(polys, d + "piece");
        // Refined grids (written only when a leaf is split): each piece's leaf, and every
        // face's leaves by base cell in depth-first order.
        bool refined = false;
        for (const PositionPiece& p : itf.pieces) {
            refined = refined || p.leaf.level > 0;
        }
        for (const auto& face : itf.leaves) {
            for (const auto& cell : face) {
                refined = refined || cell.size() > 1;
            }
        }
        if (refined) {
            I4 ll, lx, ly;
            for (const PositionPiece& p : itf.pieces) {
                ll.push_back(p.leaf.level);
                lx.push_back(p.leaf.x);
                ly.push_back(p.leaf.y);
            }
            write_npy(d + "piece_leaf_level.npy", ll);
            write_npy(d + "piece_leaf_x.npy", lx);
            write_npy(d + "piece_leaf_y.npy", ly);
            I4 lf, lc, fl, fx, fy;
            for (std::size_t fi = 0; fi < itf.leaves.size(); ++fi) {
                for (std::size_t c = 0; c < itf.leaves[fi].size(); ++c) {
                    for (const Leaf& l : itf.leaves[fi][c]) {
                        lf.push_back(static_cast<int32_t>(fi));
                        lc.push_back(static_cast<int32_t>(c));
                        fl.push_back(l.level);
                        fx.push_back(l.x);
                        fy.push_back(l.y);
                    }
                }
            }
            write_npy(d + "leaf_face.npy", lf);
            write_npy(d + "leaf_base_cell.npy", lc);
            write_npy(d + "leaf_level.npy", fl);
            write_npy(d + "leaf_x.npy", fx);
            write_npy(d + "leaf_y.npy", fy);
        }
        // Dropped pieces.
        I4 dc, df, dp, du, dv;
        F8 da;
        for (const DroppedPiece& p : itf.dropped) {
            dc.push_back(p.cell);
            df.push_back(p.face);
            dp.push_back(p.part);
            du.push_back(p.iu);
            dv.push_back(p.iv);
            da.push_back(p.area);
        }
        write_npy(d + "dropped_cell.npy", dc);
        write_npy(d + "dropped_face.npy", df);
        write_npy(d + "dropped_part.npy", dp);
        write_npy(d + "dropped_iu.npy", du);
        write_npy(d + "dropped_iv.npy", dv);
        write_npy(d + "dropped_area.npy", da);
        // Entries.
        I4 ec, ef, ep, es, ed;
        F8 em;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            ec.push_back(p.cell);
            ef.push_back(p.face);
            ep.push_back(itf.entry_piece(e));
            es.push_back(itf.entry_square(e));
            ed.push_back(itf.entry_side(e));
            em.push_back(itf.measure(e));
        }
        write_npy(d + "entry_cell.npy", ec);
        write_npy(d + "entry_face.npy", ef);
        write_npy(d + "entry_piece.npy", ep);
        write_npy(d + "entry_square.npy", es);
        write_npy(d + "entry_side.npy", ed);
        write_npy(d + "entry_measure.npy", em);
        write_triplets(hand_over(itf, m), dir, "handover");
        // The header.
        std::ofstream j(d + "interface.json");
        j << "{\n"
          << "  \"scene\": \"" << scene_name << "\",\n"
          << "  \"n\": " << itf.n << ",\n"
          << "  \"K\": " << itf.K << ",\n"
          << "  \"handover_m\": " << m << ",\n"
          << "  \"regions\": " << itf.regions.size() << ",\n"
          << (general ? std::string("  \"faces_per_region\": \"region_face_start\",\n")
                      : "  \"faces_per_region\": " + std::to_string(Region::FACES) + ",\n")
          << "  \"parts\": " << itf.parts.size() << ",\n"
          << "  \"pieces\": " << itf.pieces.size() << ",\n"
          << "  \"dropped\": " << itf.dropped.size() << ",\n"
          << "  \"entries\": " << itf.entry_count() << ",\n"
          << "  \"empty_space\": " << EMPTY_SPACE << ",\n"
          << numerics_json()
          << "  \"index\": {\n"
          << "    \"face\": \"cell * 6 + face; face 2a+1 has normal +axis[a], 2a normal -axis[a]; "
             "its (s, t) run along axis[(a+1)%3], axis[(a+2)%3]\",\n"
          << "    \"grid\": \"face_nu x face_nv cells; cell (iu, iv) is [iu/nu, (iu+1)/nu) x "
             "[iv/nv, (iv+1)/nv), the last closed\",\n"
          << "    \"entry\": \"piece_entry_start[piece] + side * K_c * K_c + square, K_c = "
             "cell_K[the piece's cell]; side 0 in, 1 out\",\n"
          << "    \"cell_n, cell_K\": \"each cell's own counts (n and K above are the run's "
             "defaults)\",\n"
          << "    \"square\": \"iu + K_c * iv of the concentric map of the disc point (w . u, "
             "w . v), u and v the unit vectors of the entry's own face axes\",\n"
          << "    \"measure\": \"piece area * pi / K^2\",\n"
          << "    \"sets\": \"<name>_set_start[i]..[i+1] are polygons; polygon p's vertices "
             "are <name>_polygon_start[p]..[p+1] of <name>_vertices_st (face s, t)\",\n"
          << "    \"part_region, part_open\": \"in the coordinates of side a's face\",\n"
          << "    \"handover\": \"rows in-entries, cols out-entries, vals the direction "
             "part's share (m x m lattice), between a piece and its twin\"\n"
          << "  }\n"
          << "}\n";
    }

    Interface read_interface(const std::string& dir) {
        const std::string d = dir + "/";
        Interface itf;
        // n and K from the header.
        std::ifstream j(d + "interface.json");
        const std::string text((std::istreambuf_iterator<char>(j)), std::istreambuf_iterator<char>());
        auto number = [&](const std::string& key) {
            const auto at = text.find("\"" + key + "\": ");
            return std::stoi(text.substr(at + key.size() + 4));
        };
        itf.n = number("n");
        itf.K = number("K");
        const F8 centre = read_npy_f8(d + "region_centre.npy");
        const F8 axis = read_npy_f8(d + "region_axis.npy");
        const F8 half = read_npy_f8(d + "region_half.npy");
        const size_t R = centre.size() / 3;
        for (size_t r = 0; r < R; ++r) {
            Region g;
            g.centre = {centre[3 * r], centre[3 * r + 1], centre[3 * r + 2]};
            g.half = {half[3 * r], half[3 * r + 1], half[3 * r + 2]};
            for (int i = 0; i < 3; ++i) {
                g.axis[i] = {axis[9 * r + 3 * i], axis[9 * r + 3 * i + 1], axis[9 * r + 3 * i + 2]};
            }
            itf.regions.push_back(g);
        }
        // Regions that are not boxes, when the files hold them.
        if (std::filesystem::exists(d + "region_face_start.npy")) {
            const I4 start = read_npy_i4(d + "region_face_start.npy");
            const I4 box = read_npy_i4(d + "region_is_box.npy");
            const F8 planes = read_npy_f8(d + "face_plane.npy");
            const F8 rects = read_npy_f8(d + "face_rectangle.npy");
            const I4 cstart = read_npy_i4(d + "face_corner_start.npy");
            const F8 corners = read_npy_f8(d + "face_corners.npy");
            auto v3 = [](const F8& a, std::size_t i) { return Vec3{a[i], a[i + 1], a[i + 2]}; };
            F8 own_v;
            if (std::filesystem::exists(d + "face_own_v.npy")) {
                own_v = read_npy_f8(d + "face_own_v.npy");
            }
            for (size_t r = 0; r < R; ++r) {
                if (box[r] != 0) {
                    continue;
                }
                Region& g = itf.regions[r];
                for (int f = start[r]; f < start[r + 1]; ++f) {
                    const std::size_t p = 9 * static_cast<std::size_t>(f);
                    const std::size_t w = 4 * static_cast<std::size_t>(f);
                    const bool own = !own_v.empty() && own_v[w] != 0.0;
                    g.planes.push_back({v3(planes, p), v3(planes, p + 3), v3(planes, p + 6), own,
                                        own ? v3(own_v, w + 1) : Vec3{}});
                    const std::size_t q = 12 * static_cast<std::size_t>(f);
                    g.rectangles.push_back(
                        {v3(rects, q), v3(rects, q + 3), v3(rects, q + 6), v3(rects, q + 9)});
                    std::vector<Vec3> poly;
                    for (int k = cstart[f]; k < cstart[f + 1]; ++k) {
                        poly.push_back(v3(corners, 3 * static_cast<std::size_t>(k)));
                    }
                    g.polygons.push_back(std::move(poly));
                }
            }
        }
        itf.face_start.assign(1, 0);
        for (const Region& g : itf.regions) {
            itf.face_start.push_back(itf.face_start.back() + g.face_count());
        }
        const I4 nu = read_npy_i4(d + "face_nu.npy"), nv = read_npy_i4(d + "face_nv.npy");
        itf.face_nu.assign(nu.begin(), nu.end());
        itf.face_nv.assign(nv.begin(), nv.end());
        const I4 cn = read_npy_i4(d + "cell_n.npy"), ck = read_npy_i4(d + "cell_K.npy");
        itf.cell_n.assign(cn.begin(), cn.end());
        itf.cell_K.assign(ck.begin(), ck.end());
        const I4 shared = read_npy_i4(d + "part_shared.npy");
        const I4 ca = read_npy_i4(d + "part_cell_a.npy"), fa = read_npy_i4(d + "part_face_a.npy");
        const I4 cb = read_npy_i4(d + "part_cell_b.npy"), fb = read_npy_i4(d + "part_face_b.npy");
        const F8 parea = read_npy_f8(d + "part_area.npy");
        const F8 popen = read_npy_f8(d + "part_open_area.npy");
        std::vector<ConvexSet> regions = read_sets(d + "part_region");
        std::vector<ConvexSet> opens = read_sets(d + "part_open");
        itf.face_parts.assign(itf.face_total(), {});
        for (size_t p = 0; p < shared.size(); ++p) {
            Part part;
            part.shared = shared[p] != 0;
            part.cell_a = ca[p];
            part.face_a = fa[p];
            part.cell_b = cb[p];
            part.face_b = fb[p];
            part.area = parea[p];
            part.open_area = popen[p];
            part.region = std::move(regions[p]);
            part.open = std::move(opens[p]);
            itf.face_parts[itf.face_index(part.cell_a, part.face_a)].push_back(static_cast<int>(p));
            if (part.shared) {
                itf.face_parts[itf.face_index(part.cell_b, part.face_b)].push_back(
                    static_cast<int>(p));
            }
            itf.parts.push_back(std::move(part));
        }
        const I4 pc = read_npy_i4(d + "piece_cell.npy"), pf = read_npy_i4(d + "piece_face.npy");
        const I4 pp = read_npy_i4(d + "piece_part.npy");
        const I4 pu = read_npy_i4(d + "piece_iu.npy"), pv = read_npy_i4(d + "piece_iv.npy");
        const F8 pa = read_npy_f8(d + "piece_area.npy");
        std::vector<ConvexSet> polys = read_sets(d + "piece");
        itf.grid.assign(itf.face_total(), {});
        for (size_t f = 0; f < itf.grid.size(); ++f) {
            itf.grid[f].assign(itf.face_nu[f] * itf.face_nv[f], {});
        }
        for (size_t p = 0; p < pc.size(); ++p) {
            PositionPiece piece{pc[p],          pf[p], pp[p], pu[p], pv[p],
                                std::move(polys[p]), pa[p], Leaf{}};
            const int fi = itf.face_index(piece.cell, piece.face);
            itf.grid[fi][piece.iu + itf.face_nu[fi] * piece.iv].push_back(static_cast<int>(p));
            itf.pieces.push_back(std::move(piece));
        }
        // Leaves: as written when refined, else every base cell one leaf.
        itf.leaves.assign(itf.face_total(), {});
        for (int fi = 0; fi < itf.face_total(); ++fi) {
            itf.leaves[fi].assign(itf.face_nu[fi] * itf.face_nv[fi], std::vector<Leaf>{});
        }
        if (std::filesystem::exists(d + "leaf_face.npy")) {
            const I4 ll = read_npy_i4(d + "piece_leaf_level.npy");
            const I4 lx = read_npy_i4(d + "piece_leaf_x.npy");
            const I4 ly = read_npy_i4(d + "piece_leaf_y.npy");
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                itf.pieces[p].leaf = {ll[p], lx[p], ly[p]};
            }
            const I4 lf = read_npy_i4(d + "leaf_face.npy");
            const I4 lc = read_npy_i4(d + "leaf_base_cell.npy");
            const I4 fl = read_npy_i4(d + "leaf_level.npy");
            const I4 fx = read_npy_i4(d + "leaf_x.npy");
            const I4 fy = read_npy_i4(d + "leaf_y.npy");
            for (std::size_t k = 0; k < lf.size(); ++k) {
                itf.leaves[lf[k]][lc[k]].push_back({fl[k], fx[k], fy[k]});
            }
        } else {
            for (auto& face : itf.leaves) {
                for (auto& cell : face) {
                    cell.push_back(Leaf{});
                }
            }
        }
        itf.number_entries();
        const I4 dc = read_npy_i4(d + "dropped_cell.npy"), df = read_npy_i4(d + "dropped_face.npy");
        const I4 dp = read_npy_i4(d + "dropped_part.npy");
        const I4 du = read_npy_i4(d + "dropped_iu.npy"), dv = read_npy_i4(d + "dropped_iv.npy");
        const F8 da = read_npy_f8(d + "dropped_area.npy");
        for (size_t p = 0; p < dc.size(); ++p) {
            itf.dropped.push_back({dc[p], df[p], dp[p], du[p], dv[p], da[p]});
        }
        return itf;
    }

}  // namespace bolt
