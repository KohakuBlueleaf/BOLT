#include "bolt/frontend/triangles/optix/neighbours/device_neighbours.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/core/numerics.hpp"
#include "neighbour_arrays.hpp"

namespace bolt {

    PieceNeighbours device_piece_neighbours(const Interface& itf) {
        using namespace device_near;
        using device_walk::check;
        using device_walk::DeviceBlock;
        using device_walk::Layout;
        PieceNeighbours out;
        const int count = static_cast<int>(itf.pieces.size());
        out.same.resize(itf.pieces.size());
        out.across.resize(itf.pieces.size());
        if (count == 0) {
            return out;
        }

        // The faces' planes and the first bin of each.
        std::vector<Face> faces(itf.face_nu.size());
        std::vector<int> face_bins(itf.face_nu.size() + 1, 0);
        for (std::size_t f = 0; f < itf.face_nu.size(); ++f) {
            face_bins[f + 1] = face_bins[f] + itf.face_nu[f] * itf.face_nv[f];
        }
        std::vector<Piece> pieces(itf.pieces.size());
        std::vector<int> polygon_start{0};
        std::vector<Real> vertices;
        std::vector<int> bin_of(itf.pieces.size()), vertex_polygon;
        for (int p = 0; p < count; ++p) {
            const PositionPiece& q = itf.pieces[p];
            const int f = itf.face_index(q.cell, q.face);
            const PlaneCoords pc = itf.plane(q.cell, q.face);
            faces[f] = {
                {pc.origin.x, pc.origin.y, pc.origin.z}, {pc.eu.x, pc.eu.y, pc.eu.z}, {pc.ev.x, pc.ev.y, pc.ev.z}};
            Piece& d = pieces[p];
            d = {{INFINITY, INFINITY},
                 {-INFINITY, -INFINITY},
                 f,
                 face_bins[f],
                 itf.face_nu[f],
                 itf.face_nv[f],
                 q.iu,
                 q.iv,
                 q.part,
                 static_cast<int>(polygon_start.size()) - 1,
                 static_cast<int>(q.polygons.size())};
            for (const Polygon& polygon : q.polygons) {
                for (const Vec2& v : polygon) {
                    vertices.push_back(v.x);
                    vertices.push_back(v.y);
                    vertex_polygon.push_back(static_cast<int>(polygon_start.size()) - 1);
                    d.lo[0] = std::min(d.lo[0], v.x);
                    d.lo[1] = std::min(d.lo[1], v.y);
                    d.hi[0] = std::max(d.hi[0], v.x);
                    d.hi[1] = std::max(d.hi[1], v.y);
                }
                polygon_start.push_back(static_cast<int>(vertices.size() / 2));
            }
            bin_of[p] = d.face_bins + q.iu + d.nu * q.iv;
        }
        std::vector<int> bin_start(static_cast<std::size_t>(face_bins.back()) + 1, 0), order(itf.pieces.size());
        for (const int b : bin_of) {
            ++bin_start[b + 1];
        }
        for (std::size_t b = 1; b < bin_start.size(); ++b) {
            bin_start[b] += bin_start[b - 1];
        }
        std::vector<int> next = bin_start;
        for (int p = 0; p < count; ++p) {
            order[next[bin_of[p]]++] = p;
        }

        // Up, in one block.
        Layout layout;
        const std::size_t at_pieces = layout.place<Piece>(pieces.size()), at_faces = layout.place<Face>(faces.size()),
                          at_polygons = layout.place<int>(polygon_start.size()),
                          at_vertices = layout.place<Real>(vertices.size()),
                          at_bins = layout.place<int>(bin_start.size()), at_order = layout.place<int>(order.size()),
                          at_count = layout.place<int>(pieces.size()), at_start = layout.place<int>(pieces.size() + 1),
                          at_items = layout.place<int>(pieces.size() + 1),
                          at_owner = layout.place<int>(vertex_polygon.size());
        std::vector<char> host(layout.size);
        const auto put = [&host](std::size_t at, const auto& v) {
            std::memcpy(host.data() + at, v.data(), v.size() * sizeof(v[0]));
        };
        put(at_pieces, pieces);
        put(at_faces, faces);
        put(at_polygons, polygon_start);
        put(at_vertices, vertices);
        put(at_bins, bin_start);
        put(at_order, order);
        put(at_owner, vertex_polygon);
        DeviceBlock block;
        block.allocate(layout.size);
        check(cudaMemcpy(block.data, host.data(), layout.size, cudaMemcpyHostToDevice), "upload of the pieces");
        const Arrays in{reinterpret_cast<const Piece*>(block.data + at_pieces),
                        reinterpret_cast<const Face*>(block.data + at_faces),
                        reinterpret_cast<const int*>(block.data + at_polygons),
                        reinterpret_cast<const Real*>(block.data + at_vertices),
                        reinterpret_cast<const int*>(block.data + at_owner),
                        reinterpret_cast<const int*>(block.data + at_bins),
                        reinterpret_cast<const int*>(block.data + at_order),
                        numerics().neighbour_edge,
                        count};

        // The candidates of each piece counted and listed, then a thread an edge and candidate.
        int* device_count = reinterpret_cast<int*>(block.data + at_count);
        int* device_start = reinterpret_cast<int*>(block.data + at_start);
        count_candidates(in, device_count);
        std::vector<int> counts(itf.pieces.size()), start(itf.pieces.size() + 1, 0);
        check(cudaMemcpy(counts.data(), device_count, counts.size() * sizeof(int), cudaMemcpyDeviceToHost),
              "counts of the candidates");
        for (int p = 0; p < count; ++p) {
            start[p + 1] = start[p] + counts[p];
        }
        check(cudaMemcpy(device_start, start.data(), start.size() * sizeof(int), cudaMemcpyHostToDevice),
              "places of the candidates");
        std::vector<int> item_start(itf.pieces.size() + 1, 0);
        for (int p = 0; p < count; ++p) {
            const Piece& d = pieces[p];
            const long long edges = polygon_start[d.first_polygon + d.polygon_count] - polygon_start[d.first_polygon];
            const long long next_start = item_start[p] + edges * counts[p];
            if (next_start > std::numeric_limits<int>::max() - 256) {
                throw std::runtime_error("device_piece_neighbours: more edge tests than an int counts");
            }
            item_start[p + 1] = static_cast<int>(next_start);
        }
        int* device_items = reinterpret_cast<int*>(block.data + at_items);
        check(cudaMemcpy(device_items, item_start.data(), item_start.size() * sizeof(int), cudaMemcpyHostToDevice),
              "places of the edge tests");
        std::vector<Found> found(static_cast<std::size_t>(start.back()));
        DeviceBlock room, partial;
        room.allocate(found.size() * sizeof(Found));
        partial.allocate(static_cast<std::size_t>(item_start.back()) * sizeof(Real));
        Found* device_found = reinterpret_cast<Found*>(room.data);
        Real* device_partial = reinterpret_cast<Real*>(partial.data);
        list_candidates(in, device_start, device_found);
        if (item_start.back() > 0) {
            share_edges(in, device_start, device_found, device_items, item_start.back(), device_partial);
            sum_edges(in, device_start, device_items, device_partial, device_found);
        }
        check(cudaGetLastError(), "neighbours' kernels");
        check(cudaMemcpy(found.data(), room.data, found.size() * sizeof(Found), cudaMemcpyDeviceToHost), "neighbours");

#pragma omp parallel for schedule(dynamic, 256)
        for (int p = 0; p < count; ++p) {
            for (int k = start[p]; k < start[p + 1]; ++k) {
                if (found[k].length > 0) {
                    (found[k].same_part ? out.same : out.across)[p].push_back({found[k].piece, found[k].length});
                }
            }
            for (std::vector<Neighbour>* list : {&out.same[p], &out.across[p]}) {
                std::sort(list->begin(), list->end(),
                          [](const Neighbour& x, const Neighbour& y) { return x.piece < y.piece; });
            }
        }
        return out;
    }

}  // namespace bolt
