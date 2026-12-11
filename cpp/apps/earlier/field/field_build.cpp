// The field form of every cell of a scene (docs/implementation.md 5).
// Usage: field_build SCENE n K l_p l_d [--splits=FILE]  (writes
// out/field/SCENE_n<n>_K<K>_lp<l_p>_ld<l_d>/; with --splits the interface refined by FILE's
// leaf splits, written by refine_field, and the directory's name ends in _splits-<FILE's name>).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/earlier/field/field_form.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/earlier/field/store.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const SplitsOption sp = take_splits_option(argc, argv);
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s SCENE n K l_p l_d [--splits=FILE]\n", argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const Scene scene = scene_by_name(argv[1], 16, 9);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = build_interface(scene, n, K, {}, sp.splits);
    const auto cells = make_cells(scene, own_scene(scene));
    const auto t1 = std::chrono::steady_clock::now();
    guard::reset();
    const FieldForm ff = field_form(itf, cells, l_p, l_d);
    const auto t2 = std::chrono::steady_clock::now();
    const std::string dir = field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d) + sp.tag;
    save_field_form(dir, ff, itf.entry_count());
    const ColumnSums cs = column_sums(itf, ff);
    auto secs = [](auto a, auto b) { return std::chrono::duration<Real>(b - a).count(); };
    std::printf("field_build %s n %d K %d l_p %d l_d %d: %zu pieces, %d entries\n",
                scene.name.c_str(), n, K, l_p, l_d, itf.pieces.size(), itf.entry_count());
    std::printf("  operator: %d columns, positions a piece %d to %d, %ld rays, F0 %zu values, "
                "F1 %zu values\n",
                cs.columns, ff.fewest_points, ff.most_points, ff.rays, ff.F0.vals.size(),
                ff.F1.vals.size());
    std::printf("  worst |F0 + F1 + absorbed + cut + lost - 1| %.3e, smallest value %.3e, "
                "largest cut %.3e, largest lost %.3e\n",
                cs.worst, cs.smallest, cs.cut, cs.lost);
    std::printf("  interface %.2f s, field form %.2f s; content accesses from outside cells "
                "%llu -> %s\n",
                secs(t0, t1), secs(t1, t2),
                static_cast<unsigned long long>(guard::outside()), dir.c_str());
    return guard::outside() == 0 ? 0 : 1;
}
