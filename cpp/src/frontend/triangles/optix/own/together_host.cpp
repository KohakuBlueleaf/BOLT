// The host's side of putting the cells' pieces together on the device (together_arrays.hpp): the marks and the faces
// up, the pieces ordered by region and put together, each cell's brought down into its own room.
#include <cstddef>
#include <cstdio>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/geometry/region.hpp"
#include "together_arrays.hpp"

namespace bolt::device_own {

    namespace {

        using device_walk::check;
        using device_walk::Clock;
        using device_walk::ms_since;
        using device_walk::PoolBlock;

        V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }
        template <class T> T* room(PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        template <class T> T* upload(PoolBlock& block, const std::vector<T>& from) {
            T* to = room<T>(block, from.size());
            check(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                  "the pieces' marks up");
            return to;
        }

        static_assert(sizeof(FlatCellPiece) == sizeof(Piece) &&
                          offsetof(FlatCellPiece, material) == offsetof(Piece, material) &&
                          offsetof(FlatCellPiece, st) == offsetof(Piece, st) &&
                          offsetof(FlatCellPiece, area) == offsetof(Piece, area),
                      "the device writes the pieces as the host holds them");

        void put(const Scene& scene, const FlatPiece* pieces, int total, const V3* corners, const int* two_sided,
                 cudaStream_t s, const std::vector<int>& plane, std::vector<std::vector<Piece>>& cells) {
            const auto t0 = Clock::now();
            const std::size_t count = static_cast<std::size_t>(total), region_count = scene.regions.size();
            std::vector<TriangleMarks> marks(scene.triangles.size());
#pragma omp parallel for if (marks.size() > 1024)
            for (std::size_t i = 0; i < marks.size(); ++i) {
                marks[i] = {scene.triangles[i].material, scene.triangles[i].mesh, plane[i]};
            }
            std::vector<FlatRegion> regions;
            std::vector<FaceAxes> faces;
            for (const Region& r : scene.regions) {
                regions.push_back({static_cast<int>(faces.size()), r.face_count(), 0});
                for (int f = 0; f < r.face_count(); ++f) {
                    if (r.is_box()) {
                        const int b = (f / 2 + 1) % 3, c = (f / 2 + 2) % 3;
                        faces.push_back({flat(r.centre), flat(r.axis[b]), flat(r.axis[c]), r.half[b], r.half[c], 1});
                    } else {
                        const RegionFace& rf = r.rectangles[static_cast<std::size_t>(f)];
                        faces.push_back({flat(rf.origin), flat(rf.eu), flat(rf.ev), 0, 0, 0});
                    }
                }
            }
            PoolBlock mark_block(s), region_block(s), face_block(s), key_block(s), sorted_block(s), id_block(s),
                order_block(s), start_block(s), out_block(s);
            int* order = room<int>(order_block, count);
            int* start = room<int>(start_block, region_count + 1);
            order_by_region(pieces, total, static_cast<int>(region_count), room<unsigned>(key_block, count),
                            room<unsigned>(sorted_block, count), room<int>(id_block, count), order, start, s);
            FlatCellPiece* out = room<FlatCellPiece>(out_block, count);
            put_pieces({pieces, corners, two_sided, upload(mark_block, marks), upload(region_block, regions),
                        upload(face_block, faces)},
                       order, total, out, s);
            std::vector<int> starts(region_count + 1);
            check(cudaMemcpyAsync(starts.data(), start, starts.size() * sizeof(int), cudaMemcpyDeviceToHost, s),
                  "the cells' starts down");
            check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            const double made = ms_since(t0);
            // Room for each cell's pieces, a thread a cell: the first writing of that much memory takes long.
#pragma omp parallel if (total > 1024)
            {
                {
                    guard::CellScope cell;
#pragma omp for schedule(dynamic, 1) nowait
                    for (std::size_t r = 0; r < region_count; ++r) {
                        cells[r].resize(static_cast<std::size_t>(starts[r + 1] - starts[r]));
                    }
                }
                guard::flush();
            }
            const double roomed = ms_since(t0);
            for (std::size_t r = 0; r < region_count; ++r) {
                if (!cells[r].empty()) {
                    check(cudaMemcpyAsync(static_cast<void*>(cells[r].data()), out + starts[r],
                                          cells[r].size() * sizeof(Piece), cudaMemcpyDeviceToHost, s),
                          "the cells' pieces down");
                }
            }
            check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            std::printf("pieces put together on the device: %d, made %.1f, room %.1f, down %.1f ms\n", total, made,
                        roomed - made, ms_since(t0) - roomed);
        }

    }  // namespace

    std::function<void(const std::vector<int>&, std::vector<std::vector<Piece>>&)>
    keep_to_put(const Scene& scene, std::shared_ptr<void> held, const FlatPiece* pieces, int total, const V3* corners,
                const int* two_sided, cudaStream_t s) {
        return [&scene, held, pieces, total, corners, two_sided, s](const std::vector<int>& plane,
                                                                    std::vector<std::vector<Piece>>& cells) {
            put(scene, pieces, total, corners, two_sided, s, plane, cells);
        };
    }

}  // namespace bolt::device_own
