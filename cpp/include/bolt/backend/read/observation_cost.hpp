#pragma once

namespace bolt {
    // Per-read costs of the camera-independent reconstruction. Assembly's
    // optional receiver cover and the recorded paths belong to the frame.
    // A replay consumes stored coefficients; it launches no new segments.
    struct ObservationBuild {
        long long source_blocks = 0, source_transport = 0;
        long long packets = 0, transfers = 0, cover_products = 0;
        long long sample_weights = 0, gram_products = 0, node_sums = 0;
        long long polygon_tests = 0, clipped_triangles = 0;
        long long half_space_tests = 0, projected_edges = 0;
        long long nodes = 0, region_vertices = 0;
        double seconds = 0;

        long long multiply_adds() const {
            return source_blocks + source_transport + packets + transfers + cover_products +
                   sample_weights + gram_products + node_sums;
        }
        long long geometry() const {
            return polygon_tests + clipped_triangles + half_space_tests + projected_edges;
        }
    };

    // Count at the access site. Rejected queries can still have visited nodes.
    struct ObservationQuery {
        long long entries = 0, polygon_tests = 0, node_reads = 0, products = 0;
        void add(const ObservationQuery& q) {
            entries += q.entries;
            polygon_tests += q.polygon_tests;
            node_reads += q.node_reads;
            products += q.products;
        }
    };
}  // namespace bolt
