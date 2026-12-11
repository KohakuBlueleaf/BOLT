// Check: the builder's line count (docs/implementation.md 5.1). The field part of a
// hand-written diffuse slab built with 18, 72, 288, 1152, 3528 and 15488 lines an
// in-entry (about 16, 64, 256, 1024, 4096, 16384; the count of a piece's lattice
// follows its triangles, so the counts are those printed) against the one with the most
// lines: the relative difference in the entries' measure, in three measures (E1 the
// table's entries, E2 the out-fluxes of a uniform radiance, E3 the worst face-pair
// block), each with the scatter (the same measure between two builds of one count with
// different streams, over sqrt 2). Two slabs: a flat one with its surface on the large
// face and a tall one with its surface on a side. The check fails if E2 does not fall
// with the count, and prints the table the default is read from.
#include <cmath>
#include <cstdio>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/cells.hpp"

using namespace bolt;

namespace {

    constexpr int WALK_EVENTS = 64;

    // The table of a sparse block, by (out, in).
    std::vector<Colour> dense(const BuiltFieldPart& b, int n_out, int n_in) {
        const SparseBlock s = summed_table(b.part);
        std::vector<Colour> t(static_cast<std::size_t>(n_out) * n_in);
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            Colour& x = t[static_cast<std::size_t>(s.rows[k]) * n_in + s.cols[k]];
            x = x + s.vals[k];
        }
        return t;
    }

    // E1: the relative difference of the tables in the entries' measure, sum_i nu_i
    // sum_o |A_oi - R_oi| / sum_i nu_i sum_o R_oi (the three channels together).
    Real element_difference(const std::vector<Colour>& a, const std::vector<Colour>& r,
                            const CellEntries& e) {
        const int n_in = e.in_count();
        Real num = 0.0, den = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k) {
            const Real nu = e.in_measure[k % static_cast<std::size_t>(n_in)];
            num += nu * (std::abs(a[k].x - r[k].x) + std::abs(a[k].y - r[k].y) +
                         std::abs(a[k].z - r[k].z));
            den += nu * (r[k].x + r[k].y + r[k].z);
        }
        return num / den;
    }

    // The out-flux of every out-entry when every in-entry carries radiance 1 (flux nu):
    // what a smooth light gets from the table.
    std::vector<Colour> uniform_out(const std::vector<Colour>& t,
                                    const CellEntries& e) {
        const int n_in = e.in_count(), n_out = e.out_count();
        std::vector<Colour> y(static_cast<std::size_t>(n_out));
        for (int o = 0; o < n_out; ++o) {
            for (int i = 0; i < n_in; ++i) {
                y[static_cast<std::size_t>(o)] =
                    y[static_cast<std::size_t>(o)] +
                    e.in_measure[static_cast<std::size_t>(i)] *
                        t[static_cast<std::size_t>(o) * n_in + i];
            }
        }
        return y;
    }

    // E2: the same difference of the out-fluxes of a uniform radiance, over
    // out-entries.
    Real flux_difference(const std::vector<Colour>& a, const std::vector<Colour>& r,
                         const CellEntries& e) {
        const std::vector<Colour> ya = uniform_out(a, e), yr = uniform_out(r, e);
        Real num = 0.0, den = 0.0;
        for (std::size_t o = 0; o < ya.size(); ++o) {
            num += std::abs(ya[o].x - yr[o].x) + std::abs(ya[o].y - yr[o].y) +
                   std::abs(ya[o].z - yr[o].z);
            den += yr[o].x + yr[o].y + yr[o].z;
        }
        return num / den;
    }

    // E3: the worst relative difference of a block's flux: from the in-entries of one
    // face to the out-entries of one face (the sums over a face pair, where the scatter
    // of single entries has averaged out and a bias would remain).
    Real block_difference(const std::vector<Colour>& a, const std::vector<Colour>& r,
                          const CellEntries& e, int faces) {
        const int n_in = e.in_count(), n_out = e.out_count();
        std::vector<Real> da(static_cast<std::size_t>(faces) * faces),
            dr(static_cast<std::size_t>(faces) * faces);
        for (int o = 0; o < n_out; ++o) {
            const int fo = e.pieces[static_cast<std::size_t>(
                                        e.out_ref[static_cast<std::size_t>(o)].piece)]
                               .face;
            for (int i = 0; i < n_in; ++i) {
                const int fi =
                    e.pieces[static_cast<std::size_t>(
                                 e.in_ref[static_cast<std::size_t>(i)].piece)]
                        .face;
                const Colour x = a[static_cast<std::size_t>(o) * n_in + i];
                const Colour y = r[static_cast<std::size_t>(o) * n_in + i];
                const Real nu = e.in_measure[static_cast<std::size_t>(i)];
                da[static_cast<std::size_t>(fi * faces + fo)] += nu * (x.x + x.y + x.z);
                dr[static_cast<std::size_t>(fi * faces + fo)] += nu * (y.x + y.y + y.z);
            }
        }
        Real worst = 0.0, total = 0.0;
        for (const Real v : dr) {
            total += v;
        }
        for (std::size_t k = 0; k < da.size(); ++k) {
            // Blocks holding under a hundredth of the flux are not judged by their
            // ratio.
            if (dr[k] > 0.01 * total / static_cast<Real>(da.size())) {
                worst = std::max(worst, std::abs(da[k] - dr[k]) / dr[k]);
            }
        }
        return worst;
    }

    int table(const char* name, const HandmadeCell& h) {
        struct Count {
            int lp, ld;
        };
        const Count counts[] = {{1, 3}, {1, 6}, {3, 6}, {6, 6}, {8, 7}, {12, 11}};
        const int n_out = h.entries.out_count(), n_in = h.entries.in_count();
        const int faces = static_cast<int>(h.cell.geometry.faces.size());
        std::printf("%s: %d in-entries\n", name, n_in);
        std::vector<Colour> ref;
        Real ref_lines = 0.0;
        {
            const BuiltFieldPart r =
                build_field_part(h.cell, h.entries, {12, 11, WALK_EVENTS, 100});
            ref = dense(r, n_out, n_in);
            ref_lines = static_cast<Real>(r.total_rays) / n_in;
        }
        std::printf("  E1 table entries, E2 out-fluxes of a uniform radiance, E3 worst "
                    "face-pair\n"
                    "  block; each against the %.0f-line build; scatter = two builds "
                    "of one count\n"
                    "  over sqrt 2 (same measure)\n",
                    ref_lines);
        std::printf("  %-9s %-9s | %-8s %-8s | %-8s %-8s | %-8s %-8s\n", "lines/in",
                    "lines", "E1", "scatter", "E2", "scatter", "E3", "scatter");
        Real previous = 1.0;
        int bad = 0;
        for (const Count& c : counts) {
            const BuiltFieldPart a =
                build_field_part(h.cell, h.entries, {c.lp, c.ld, WALK_EVENTS, 1});
            const BuiltFieldPart b =
                build_field_part(h.cell, h.entries, {c.lp, c.ld, WALK_EVENTS, 2});
            const std::vector<Colour> ta = dense(a, n_out, n_in),
                                      tb = dense(b, n_out, n_in);
            const Real s2 = std::sqrt(2.0);
            const Real e2 = flux_difference(ta, ref, h.entries);
            std::printf(
                "  %-9.0f %-9ld | %-8.4f %-8.4f | %-8.4f %-8.4f | %-8.4f %-8.4f\n",
                static_cast<Real>(a.total_rays) / n_in, a.total_rays,
                element_difference(ta, ref, h.entries),
                element_difference(ta, tb, h.entries) / s2, e2,
                flux_difference(ta, tb, h.entries) / s2,
                block_difference(ta, ref, h.entries, faces),
                block_difference(ta, tb, h.entries, faces) / s2);
            if (!(e2 < previous)) {
                bad += 1;
            }
            previous = e2;
        }
        std::printf("  %s\n", bad == 0 ? "E2 falls with the count: ok"
                                       : "E2 does not fall with the count: FAILED");
        return bad;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int bad = 0;
    const FieldBuildCounts none{0, 0, 0, 0};
    const HandmadeCell flat = diffuse_slab({1.0, 1.0, 0.25}, 4, 4, 5, {0.7, 0.7, 0.7},
                                           SlabParts::RAYS_ONLY, none);
    const HandmadeCell tall = diffuse_slab({0.5, 0.5, 1.0}, 3, 4, 1, {0.7, 0.7, 0.7},
                                           SlabParts::RAYS_ONLY, none);
    bad += table("flat diffuse slab (surface on the large face), n 4, K 4", flat);
    bad += table("tall diffuse slab (surface on a side), n 3, K 4", tall);
    std::printf("unified convergence: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
