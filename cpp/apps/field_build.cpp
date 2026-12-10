// The field form and source of every cell of a scene (docs/implementation.md 5).
// Usage: field_build SCENE n K l_p l_d  (writes out/field/SCENE_n<n>_K<K>_lp<l_p>_ld<l_d>/).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/cells/guard.hpp"
#include "bolt/field/field_form.hpp"
#include "bolt/cells/make_cells.hpp"
#include "bolt/field/store.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s SCENE n K l_p l_d\n", argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const Scene scene = scene_by_name(argv[1], 16, 9);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = build_interface(scene, n, K);
    const auto cells = make_cells(scene, own_scene(scene));
    const auto t1 = std::chrono::steady_clock::now();
    guard::reset();
    const FieldForm ff = field_form(itf, cells, l_p, l_d);
    const auto t2 = std::chrono::steady_clock::now();
    const std::string dir = field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d);
    save_field_form(dir, ff, itf.entry_count());
    const ColumnSums cs = column_sums(itf, ff);
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    Colour s0{}, s1{};
    for (std::size_t e = 0; e < ff.s0.size(); ++e) {
        s0 = s0 + ff.s0[e];
        s1 = s1 + ff.s1[e];
    }
    std::printf("field_build %s n %d K %d l_p %d l_d %d: %zu pieces, %d entries\n",
                scene.name.c_str(), n, K, l_p, l_d, itf.pieces.size(), itf.entry_count());
    std::printf("  operator: %d columns, positions a piece %d to %d, %ld rays, F0 %zu values, "
                "F1 %zu values\n",
                cs.columns, ff.fewest_points, ff.most_points, ff.rays, ff.F0.vals.size(),
                ff.F1.vals.size());
    std::printf("  worst |F0 + F1 + absorbed + cut + lost - 1| %.3e, smallest value %.3e, "
                "largest cut %.3e, largest lost %.3e\n",
                cs.worst, cs.smallest, cs.cut, cs.lost);
    std::printf("  source: %ld rays; emitted (%.6f %.6f %.6f); s0 (%.6f %.6f %.6f); s1 "
                "(%.6f %.6f %.6f)\n",
                ff.source_rays, ff.emitted.x, ff.emitted.y, ff.emitted.z, s0.x, s0.y, s0.z,
                s1.x, s1.y, s1.z);
    std::printf("  source absorbed (%.6f %.6f %.6f), cut %.3e, lost %.3e; emitted - s0 - s1 - "
                "absorbed - cut - lost = %.3e\n",
                ff.source_absorbed.x, ff.source_absorbed.y, ff.source_absorbed.z,
                ff.source_cut.x, ff.source_lost.x,
                ff.emitted.x - s0.x - s1.x - ff.source_absorbed.x - ff.source_cut.x -
                    ff.source_lost.x);
    std::printf("  interface %.2f s, field form %.2f s; content accesses from outside cells "
                "%llu -> %s\n",
                secs(t0, t1), secs(t1, t2),
                static_cast<unsigned long long>(guard::outside()), dir.c_str());
    return guard::outside() == 0 ? 0 : 1;
}
