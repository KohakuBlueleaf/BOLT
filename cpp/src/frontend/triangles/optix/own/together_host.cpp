// The host's side of putting the cells' pieces together on the device (together_arrays.hpp): the marks and the faces
// up, the pieces ordered by region and put together, each cell's brought down into its own room.
#include <cstddef>
#include <cstdio>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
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
                 cudaStream_t s, const std::vector<int>& plane, std::vector<std::vector<Piece>>& cells,
                 std::vector<std::vector<std::uint64_t>>* hashes) {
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
            // The pieces' hashes, beside them.
            PoolBlock in_region_block(s), origin_block(s), material_block(s), parent_block(s), hash_block(s);
            unsigned long long* hashed = nullptr;
            if (hashes) {
                std::vector<V3> origins;
                for (const Region& r : scene.regions) {
                    origins.push_back(flat(r.centre));
                }
                std::vector<HashMaterial> materials;
                for (const Material& m : scene.materials) {
                    materials.push_back({flat(m.rho), flat(m.emitted), m.metallic, m.roughness,
                                         static_cast<unsigned long long>((m.mirror ? 1 : 0) | (m.gltf ? 2 : 0)),
                                         m.base_texture, met_from_both_sides(m) ? 1 : 0});
                }
                std::vector<unsigned long long> parents(scene.triangles.size());
#pragma omp parallel for if (parents.size() > 1024)
                for (std::size_t i = 0; i < parents.size(); ++i) {
                    parents[i] = triangle_content_hash(scene.triangles[i]);
                }
                int* in_region = room<int>(in_region_block, count);
                piece_regions(pieces, order, total, in_region, s);
                hashed = room<unsigned long long>(hash_block, count);
                hash_pieces(out,
                            {in_region, upload(origin_block, origins), corners, upload(material_block, materials),
                             upload(parent_block, parents), PIECE_HASH_SEED},
                            total, hashed, s);
                check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            }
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
            if (hashes) {
                static_assert(sizeof(std::uint64_t) == sizeof(unsigned long long), "one word a hash");
                hashes->resize(region_count);
                for (std::size_t r = 0; r < region_count; ++r) {
                    (*hashes)[r].resize(cells[r].size());
                    if (!cells[r].empty()) {
                        check(cudaMemcpyAsync((*hashes)[r].data(), hashed + starts[r],
                                              cells[r].size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost, s),
                              "the pieces' hashes down");
                    }
                }
            }
            check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            std::printf("pieces put together on the device: %d, made %.1f, room %.1f, down %.1f ms\n", total, made,
                        roomed - made, ms_since(t0) - roomed);
        }

    }  // namespace

    PiecesPut keep_to_put(const Scene& scene, std::shared_ptr<void> held, const FlatPiece* pieces, int total,
                          const V3* corners, const int* two_sided, cudaStream_t s, bool hash) {
        return [&scene, held, pieces, total, corners, two_sided, s,
                hash](const std::vector<int>& plane, std::vector<std::vector<Piece>>& cells,
                      std::vector<std::vector<std::uint64_t>>* hashes) {
            put(scene, pieces, total, corners, two_sided, s, plane, cells, hash ? hashes : nullptr);
        };
    }

}  // namespace bolt::device_own
