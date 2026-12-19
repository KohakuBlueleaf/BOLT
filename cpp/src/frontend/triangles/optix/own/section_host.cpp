// The host's side of the meshes' sections on the device (device_sections.hpp): the meshes' facts brought back, the
// pairs of a face and a mesh it may cut listed, their segments made and brought back.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "../device_memory.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/own/device_sections.hpp"
#include "section_arrays.hpp"

namespace bolt {

    namespace {

        using namespace device_section;
        using device_walk::check;
        using device_walk::PoolBlock;

        struct Stream {
            cudaStream_t stream = nullptr;
            Stream() { check(cudaStreamCreate(&stream), "cudaStreamCreate"); }
            Stream(const Stream&) = delete;
            Stream& operator=(const Stream&) = delete;
            ~Stream() { cudaStreamDestroy(stream); }
            void wait() const { check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
        };

        template <class T> T* room(PoolBlock& block, std::size_t count) {
            block.allocate(count * sizeof(T));
            return reinterpret_cast<T*>(block.data);
        }
        template <class T> T* upload(PoolBlock& block, const std::vector<T>& from) {
            T* to = room<T>(block, from.size());
            check(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, block.stream),
                  "the sections' inputs up");
            return to;
        }
        template <class T> void download(std::vector<T>& to, const T* from, cudaStream_t s) {
            check(cudaMemcpyAsync(to.data(), from, to.size() * sizeof(T), cudaMemcpyDeviceToHost, s),
                  "the sections down");
        }
        // A number's ordered bits (section_kernel.cu) back.
        Real number(unsigned bits) {
            const unsigned raw = (bits & 0x80000000u) ? bits & 0x7FFFFFFFu : ~bits;
            Real v = 0.0;
            std::memcpy(&v, &raw, sizeof v);
            return v;
        }

    }  // namespace

    bool device_sections(const Scene& scene, const std::vector<SectionFace>& faces, DeviceTriangles& triangles,
                         MadeSections& made) {
        static_assert(sizeof(Real) == sizeof(unsigned), "the device's sections are made in single precision");
        made = {};
        made.first.assign(faces.size() + 1, 0);
        const int n = static_cast<int>(scene.triangles.size());
        if (n == 0) {
            return true;
        }
        std::vector<int> mesh(static_cast<std::size_t>(n)), material(static_cast<std::size_t>(n));
        int meshes = 0;
#pragma omp parallel for reduction(max : meshes) if (n > 1024)
        for (int i = 0; i < n; ++i) {
            const Triangle& t = scene.triangles[static_cast<std::size_t>(i)];
            mesh[static_cast<std::size_t>(i)] = t.mesh;
            material[static_cast<std::size_t>(i)] = t.material;
            meshes = std::max(meshes, t.mesh + 1);
        }
        if (meshes == 0) {
            return true;
        }
        std::vector<int> transmits;
        for (const Material& m : scene.materials) {
            transmits.push_back(m.gltf && m.transmission > 0.0 ? 1 : 0);
        }
        const DeviceTriangles::View shared = triangles.of(scene);
        const V3* corners = static_cast<const V3*>(shared.corners);
        const std::size_t count = static_cast<std::size_t>(n), of_mesh = static_cast<std::size_t>(meshes);
        device_walk::kept_pool();
        const Stream stream;
        const cudaStream_t s = stream.stream;
        PoolBlock mesh_block(s), material_block(s), transmit_block(s), key_block(s), sorted_block(s), id_block(s),
            order_block(s), start_block(s), lo_block(s), hi_block(s), glass_block(s);
        int* order = room<int>(order_block, count);
        int* start = room<int>(start_block, of_mesh + 2);
        unsigned* lo = room<unsigned>(lo_block, 3 * of_mesh);
        unsigned* hi = room<unsigned>(hi_block, 3 * of_mesh);
        int* glass = room<int>(glass_block, of_mesh);
        mesh_facts(n, meshes, upload(mesh_block, mesh), upload(material_block, material),
                   upload(transmit_block, transmits), corners, room<unsigned>(key_block, count),
                   room<unsigned>(sorted_block, count), room<int>(id_block, count), order, start, lo, hi, glass, s);
        std::vector<int> starts(of_mesh + 2), first_glass(of_mesh);
        std::vector<unsigned> low(3 * of_mesh), high(3 * of_mesh);
        download(starts, start, s);
        download(low, lo, s);
        download(high, hi, s);
        download(first_glass, glass, s);
        stream.wait();

        // The meshes there are, with their boxes widened as mesh_index's.
        std::vector<int> sizes;
        for (std::size_t m = 0; m < of_mesh; ++m) {
            const int begin = starts[m + 1], size = starts[m + 2] - begin;
            if (size == 0) {
                continue;
            }
            const Vec3 a{number(low[3 * m]), number(low[3 * m + 1]), number(low[3 * m + 2])};
            const Vec3 b{number(high[3 * m]), number(high[3 * m + 1]), number(high[3 * m + 2])};
            const Real w = numerics().mesh_box_pad * std::max({b.x - a.x, b.y - a.y, b.z - a.z});
            made.lo.push_back(a - Vec3{w, w, w});
            made.hi.push_back(b + Vec3{w, w, w});
            const int g = first_glass[m];
            made.glass.push_back(g < n ? material[static_cast<std::size_t>(g)] : -1);
            sizes.push_back(static_cast<int>(m));
        }
        // The pairs of a face and a mesh whose box meets the face's and is not wholly beyond its plane.
        std::vector<PlaneFlat> planes;
        std::vector<JobFlat> jobs;
        std::vector<long long> ends;
        long long pairs = 0;
        const auto flat = [](Vec3 v) { return V3{v.x, v.y, v.z}; };
        for (std::size_t f = 0; f < faces.size(); ++f) {
            const SectionFace& face = faces[f];
            const PlaneCoords& p = face.plane;
            const Vec3 normal = p.unit_normal();
            const Real tol = numerics().slice_on_plane * std::max(length(p.eu), length(p.ev));
            planes.push_back({flat(p.origin), flat(p.eu), flat(p.ev), tol});
            for (std::size_t k = 0; k < made.lo.size(); ++k) {
                const Vec3 a = made.lo[k], b = made.hi[k];
                if (!(a.x <= face.hi.x && face.lo.x <= b.x && a.y <= face.hi.y && face.lo.y <= b.y &&
                      a.z <= face.hi.z && face.lo.z <= b.z)) {
                    continue;
                }
                Real least = std::numeric_limits<Real>::infinity(), most = -least;
                for (int c = 0; c < 8; ++c) {
                    const Vec3 corner{(c & 1) ? b.x : a.x, (c & 2) ? b.y : a.y, (c & 4) ? b.z : a.z};
                    const Real d = dot(corner - p.origin, normal);
                    least = std::min(least, d);
                    most = std::max(most, d);
                }
                if (least > tol || most < -tol) {
                    continue;
                }
                const std::size_t m = static_cast<std::size_t>(sizes[k]);
                const int size = starts[m + 2] - starts[m + 1];
                jobs.push_back({static_cast<int>(f), starts[m + 1], size});
                made.jobs.push_back({static_cast<int>(k), {}, {}});
                pairs += size;
                ends.push_back(pairs);
            }
            made.first[f + 1] = static_cast<int>(jobs.size());
        }
        if (pairs == 0) {
            return true;
        }
        if (pairs >= std::numeric_limits<int>::max() / 2) {
            return false;
        }
        const int total = static_cast<int>(pairs), job_count = static_cast<int>(jobs.size());
        PoolBlock plane_block(s), job_block(s), end_block(s), up_block(s), down_block(s), up_at_block(s),
            down_at_block(s), up_start_block(s), down_start_block(s), up_segment_block(s), down_segment_block(s);
        const PlaneFlat* plane_up = upload(plane_block, planes);
        const JobFlat* job_up = upload(job_block, jobs);
        const long long* end_up = upload(end_block, ends);
        int* up = room<int>(up_block, static_cast<std::size_t>(total) + 1);
        int* down = room<int>(down_block, static_cast<std::size_t>(total) + 1);
        int* up_at = room<int>(up_at_block, static_cast<std::size_t>(total) + 1);
        int* down_at = room<int>(down_at_block, static_cast<std::size_t>(total) + 1);
        count_segments(plane_up, job_up, job_count, end_up, corners, order, total, up, down, s);
        check(cudaMemsetAsync(up + total, 0, sizeof(int), s), "the last count emptied");
        check(cudaMemsetAsync(down + total, 0, sizeof(int), s), "the last count emptied");
        device_table::running_sums(up, up_at, total + 1, s);
        device_table::running_sums(down, down_at, total + 1, s);
        std::vector<int> up_first(static_cast<std::size_t>(job_count) + 1),
            down_first(static_cast<std::size_t>(job_count) + 1);
        int* up_start = room<int>(up_start_block, up_first.size());
        int* down_start = room<int>(down_start_block, down_first.size());
        job_starts(end_up, job_count, up_at, total, up_start, s);
        job_starts(end_up, job_count, down_at, total, down_start, s);
        download(up_first, up_start, s);
        download(down_first, down_start, s);
        stream.wait();
        SegmentFlat* above = room<SegmentFlat>(up_segment_block, static_cast<std::size_t>(up_first.back()));
        SegmentFlat* below = room<SegmentFlat>(down_segment_block, static_cast<std::size_t>(down_first.back()));
        write_segments(plane_up, job_up, job_count, end_up, corners, order, total, up_at, down_at, above, below, s);
        std::vector<SegmentFlat> ups(static_cast<std::size_t>(up_first.back())),
            downs(static_cast<std::size_t>(down_first.back()));
        download(ups, above, s);
        download(downs, below, s);
        stream.wait();
        const auto taken = [](const std::vector<SegmentFlat>& from, int begin, int end) {
            std::vector<Segment> out;
            out.reserve(static_cast<std::size_t>(end - begin));
            for (int k = begin; k < end; ++k) {
                const SegmentFlat& g = from[static_cast<std::size_t>(k)];
                out.push_back({{g.a.x, g.a.y}, {g.b.x, g.b.y}});
            }
            return out;
        };
#pragma omp parallel for schedule(dynamic, 16) if (job_count > 64)
        for (int j = 0; j < job_count; ++j) {
            const std::size_t at = static_cast<std::size_t>(j);
            made.jobs[at].up = taken(ups, up_first[at], up_first[at + 1]);
            made.jobs[at].down = taken(downs, down_first[at], down_first[at + 1]);
        }
        return true;
    }

}  // namespace bolt
