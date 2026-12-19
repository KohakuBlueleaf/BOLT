#include "bolt/frontend/triangles/optix/own/device_groups.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/core/numerics.hpp"
#include "group_arrays.hpp"

namespace bolt {

    namespace {

        // The rounds after which the host groups instead (the longest chain of triangles that each wait for one before
        // it; a plane's triangles are decided in two).
        constexpr int ROUNDS = 2000;

    }  // namespace

    bool device_plane_groups(const Scene& s, std::vector<int>& group) {
        using namespace device_group;
        using device_walk::check;
        using device_walk::DeviceBlock;
        using device_walk::Layout;
        const int n = static_cast<int>(s.triangles.size());
        if (n == 0) {
            group.clear();
            return true;
        }
        std::vector<Real> corners(static_cast<std::size_t>(n) * 9);
        Real size = 0;
#pragma omp parallel for reduction(max : size) if (n > 1024)
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) {
                const Vec3 p = s.triangles[i].p[k];
                Real* at = corners.data() + 9 * static_cast<std::size_t>(i) + 3 * k;
                at[0] = p.x;
                at[1] = p.y;
                at[2] = p.z;
                size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
            }
        }
        const std::size_t count = static_cast<std::size_t>(n);

        Layout layout;
        const std::size_t at_corners = layout.place<Real>(9 * count), at_normals = layout.place<Real>(3 * count),
                          at_keys = layout.place<std::uint64_t>(count), at_sorted = layout.place<std::uint64_t>(count),
                          at_order = layout.place<int>(count), at_entries = layout.place<int>(count),
                          at_cell_of = layout.place<int>(count), at_cell_key = layout.place<std::uint64_t>(count),
                          at_cell_first = layout.place<int>(count), at_spread = layout.place<Real>(count),
                          at_run_key = layout.place<std::uint64_t>(count), at_run_start = layout.place<int>(count + 1),
                          at_state = layout.place<int>(count), at_open = layout.place<int>(count),
                          at_next = layout.place<int>(count), at_scratch = layout.place<int>(count),
                          at_group = layout.place<int>(count), at_counter = layout.place<int>(1),
                          at_near_count = layout.place<int>(count);
        DeviceBlock block, temporary, near;
        block.allocate(layout.size);
        const std::size_t sort_room = sort_bytes(n), scan_room = scan_bytes(n);
        temporary.allocate(std::max(sort_room, scan_room));
        set_scan_space(temporary.data, scan_room);
        const auto ints = [&](std::size_t at) { return reinterpret_cast<int*>(block.data + at); };
        const auto reals = [&](std::size_t at) { return reinterpret_cast<Real*>(block.data + at); };
        const auto words = [&](std::size_t at) { return reinterpret_cast<std::uint64_t*>(block.data + at); };
        check(
            cudaMemcpy(block.data + at_corners, corners.data(), corners.size() * sizeof(Real), cudaMemcpyHostToDevice),
            "upload of the corners");

        const Numerics& num = numerics();
        // The least |m_i . m_j| the host admits, as a Real.
        Real least_dot = static_cast<Real>(1.0 - num.plane_group_normal);
        if (least_dot < 1.0 - num.plane_group_normal) {
            least_dot = std::nextafter(least_dot, Real(2));
        }
        Arrays in{reals(at_corners),
                  reals(at_normals),
                  words(at_keys),
                  ints(at_cell_of),
                  words(at_cell_key),
                  ints(at_cell_first),
                  reals(at_spread),
                  words(at_run_key),
                  ints(at_run_start),
                  ints(at_entries),
                  nullptr,
                  ints(at_near_count),
                  ints(at_state),
                  num.plane_group_grid,
                  num.plane_group_distance * size,
                  least_dot,
                  2 * std::sqrt(Real(3)) * size,
                  n,
                  0,
                  0};

        normals_and_keys(in, ints(at_order));
        sort_pairs(temporary.data, sort_room, in.keys, words(at_sorted), ints(at_order), ints(at_entries), n);
        in.cells = number_cells(in, words(at_sorted), ints(at_entries), ints(at_scratch));
        spreads(in);
        bin_keys(in, in.keys, ints(at_order));
        sort_pairs(temporary.data, sort_room, in.keys, words(at_sorted), ints(at_order), ints(at_entries), n);
        in.runs = number_runs(in, words(at_sorted), ints(at_scratch));
        near.allocate(static_cast<std::size_t>(in.cells) * NEIGHBOURS * sizeof(int));
        in.near = reinterpret_cast<int*>(near.data);
        neighbours(in);

        std::vector<int> undecided(count, UNDECIDED);
        check(cudaMemcpy(in.state, undecided.data(), count * sizeof(int), cudaMemcpyHostToDevice), "states");
        int* open = ints(at_open);
        int* next = ints(at_next);
        open_all(open, n);
        int left = n, rounds = 0;
        while (left > 0) {
            if (++rounds > ROUNDS) {
                return false;
            }
            left = round(in, open, left, next, ints(at_counter));
            std::swap(open, next);
        }
        number_groups(in, ints(at_scratch), ints(at_group));
        check(cudaGetLastError(), "plane grouping's kernels");
        std::vector<int> made(count);
        check(cudaMemcpy(made.data(), block.data + at_group, count * sizeof(int), cudaMemcpyDeviceToHost),
              "plane numbers");
        group.swap(made);
        std::fprintf(stderr, "plane groups on the device: %d cells, %d runs, %d rounds\n", in.cells, in.runs, rounds);
        return true;
    }

}  // namespace bolt
