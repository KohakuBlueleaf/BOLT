// The host side of the device walks: every cell's region, locator and lines as flat arrays
// (walk_arrays.hpp) laid out in one block, one copy to the device, one launch over all
// the cells' in-entries, one copy back, and the walks put back by cell in each in-entry's own order.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../surface_event.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/device_walks.hpp"
#include "walk_arrays.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using Clock = std::chrono::steady_clock;

        Real ms_since(Clock::time_point t) {
            return std::chrono::duration<Real, std::milli>(Clock::now() - t).count();
        }

        void check(cudaError_t status, const char* what) {
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("device_walks: ") + what + ": " + cudaGetErrorString(status));
            }
        }

        dw::V3 v3(Vec3 a) {
            return {a.x, a.y, a.z};
        }
        dw::V2 v2(Vec2 a) {
            return {a.x, a.y};
        }

        // A pair of the device's events, read in milliseconds.
        struct Timer {
            cudaEvent_t begin = nullptr, end = nullptr;
            Timer() {
                check(cudaEventCreate(&begin), "cudaEventCreate");
                check(cudaEventCreate(&end), "cudaEventCreate");
            }
            Timer(const Timer&) = delete;
            Timer& operator=(const Timer&) = delete;
            ~Timer() {
                cudaEventDestroy(begin);
                cudaEventDestroy(end);
            }
            Real elapsed() const {
                static_assert(sizeof(Real) == sizeof(0.0F), "the device walks are built in single precision");
                Real ms = 0.0;
                check(cudaEventElapsedTime(&ms, begin, end), "cudaEventElapsedTime");
                return ms;
            }
        };

        // Memory of the device, or of the host, freed with its owner. The host's is ordinary (pageable) memory:
        // a block of page-locked memory copies faster (4 ms against 7 ms up, 3 against 14-22 down for the
        // workshop's 160 000 entries) but takes 56-67 ms to allocate, more than it saves in one call.
        struct DeviceBlock {
            char* data = nullptr;
            DeviceBlock() = default;
            DeviceBlock(const DeviceBlock&) = delete;
            DeviceBlock& operator=(const DeviceBlock&) = delete;
            ~DeviceBlock() {
                if (data) {
                    cudaFree(data);
                }
            }
            void allocate(std::size_t bytes) {
                if (data) {
                    cudaFree(data);
                    data = nullptr;
                }
                check(cudaMalloc(&data, std::max<std::size_t>(bytes, 1)), "cudaMalloc");
            }
        };
        struct HostBlock {
            char* data = nullptr;
            HostBlock() = default;
            HostBlock(const HostBlock&) = delete;
            HostBlock& operator=(const HostBlock&) = delete;
            ~HostBlock() { std::free(data); }
            void allocate(std::size_t bytes) {
                std::free(data);
                data = static_cast<char*>(std::malloc(std::max<std::size_t>(bytes, 1)));
            }
        };

        // Places arrays one after another in a block (each at a multiple of 256 bytes).
        struct Layout {
            std::size_t size = 0;
            template <class T> std::size_t place(std::size_t count) {
                const std::size_t at = size;
                size += (count * sizeof(T) + 255) / 256 * 256;
                return at;
            }
        };

        // The thirteen arrays of a cell, in the order they lie in the input block.
        enum : int {
            FACES,
            PIECES,
            SHADES,
            IN_FACE_START,
            IN_FACE,
            NODES,
            MEMBERS,
            MATERIALS,
            CELL_START,
            CELL_PIECES,
            ENTRY_PIECES,
            POLYGON_START,
            VERTICES,
            ARRAYS
        };

        // One cell's arrays: their lengths, and where each lies in the input block.
        struct CellPlace {
            std::size_t count[ARRAYS] = {};
            std::size_t at[ARRAYS] = {};
        };

        CellPlace cell_counts(const DeviceWalkCell& job) {
            const RegionArrays& region = *job.region;
            const CellGeometry& geometry = *job.geometry;
            const CellEntries& entries = *job.entries;
            CellPlace a;
            std::size_t grid_cells = 0, in_face = 0, polygons = 0, vertices = 0;
            for (const FaceGeometry& g : geometry.faces) {
                grid_cells += static_cast<std::size_t>(g.grid.nu) * g.grid.nv;
            }
            for (const std::vector<int>& here : region.in_face) {
                in_face += here.size();
            }
            std::size_t shades = 0;
            for (const Piece& pc : region.pieces) {
                shades += region.scene->triangles[static_cast<std::size_t>(pc.triangle)].smooth() ? 1 : 0;
            }
            for (const EntryPiece& pc : entries.pieces) {
                polygons += pc.polygons.size();
                for (const Polygon& poly : pc.polygons) {
                    vertices += poly.size();
                }
            }
            a.count[FACES] = geometry.faces.size();
            a.count[PIECES] = region.pieces.size();
            a.count[SHADES] = shades;
            a.count[IN_FACE_START] = region.in_face.size() + 1;
            a.count[IN_FACE] = in_face;
            a.count[NODES] = region.nodes.size();
            a.count[MEMBERS] = region.members.size();
            a.count[MATERIALS] = region.scene->materials.size();
            a.count[CELL_START] = grid_cells + 1;
            a.count[CELL_PIECES] = entries.pieces.size();
            a.count[ENTRY_PIECES] = entries.pieces.size();
            a.count[POLYGON_START] = polygons + 1;
            a.count[VERTICES] = vertices;
            return a;
        }

        // The device's kind of a material (walk_arrays.hpp), -1 for one it does not walk.
        int device_kind(const Material& m) {
            switch (detail::surface_kind(m)) {
                case detail::SurfaceKind::LAMBERT:
                    return dw::LAMBERT;
                case detail::SurfaceKind::MIRROR:
                    return dw::MIRROR;
                case detail::SurfaceKind::GLASS:
                    return dw::GLASS;
                default:
                    return -1;
            }
        }

        // The most lines of weight above 0 an event of the cells' surfaces makes: a Lambert surface's and a
        // mirror's one (a mirror's field-law line has weight 0), a smooth dielectric's two (its reflection and
        // refraction; its field-law line has weight 0).
        int weighted_lines(const std::vector<DeviceWalkCell>& jobs) {
            int most = 1;
            for (const DeviceWalkCell& job : jobs) {
                for (const Piece& pc : job.region->pieces) {
                    const Material& m = job.region->scene->materials[static_cast<std::size_t>(pc.material)];
                    most = std::max(most, device_kind(m) == dw::GLASS ? 2 : 1);
                }
            }
            return most;
        }

        template <class T> T* at_in(char* block, const CellPlace& a, int which) {
            return reinterpret_cast<T*>(block + a.at[which]);
        }

        // Writes one cell's arrays into the host's block at their places (indices the cell's own).
        void write_cell(const DeviceWalkCell& job, const CellPlace& a, char* block) {
            const RegionArrays& region = *job.region;
            const CellGeometry& geometry = *job.geometry;
            const CellEntries& entries = *job.entries;
            // The faces: the region's planes (ray_exit) and the cell's frames and grids (the locator).
            dw::Face* faces = at_in<dw::Face>(block, a, FACES);
            std::vector<int> face_first(geometry.faces.size());
            int cells = 0;
            for (std::size_t f = 0; f < geometry.faces.size(); ++f) {
                const FaceGeometry& r = region.geometry.faces[f];
                const FaceGeometry& g = geometry.faces[f];
                const Frame frame = g.frame();
                Vec2 lo, hi;
                bounds(g.polygon, lo, hi);
                faces[f] = {v3(r.origin), v3(r.eu), v3(r.ev), v3(r.normal()), v3(frame.t1), v3(frame.t2),
                            v3(frame.m),  v2(lo),   v2(hi),   g.grid.nu,      g.grid.nv,    cells};
                face_first[f] = cells;
                cells += g.grid.nu * g.grid.nv;
            }
            // The locator: the entry pieces of each grid cell, in the entries' order (a counting sort), and their
            // polygons.
            int* cell_start = at_in<int>(block, a, CELL_START);
            int* cell_pieces = at_in<int>(block, a, CELL_PIECES);
            dw::EntryPiece* entry_pieces = at_in<dw::EntryPiece>(block, a, ENTRY_PIECES);
            int* polygon_start = at_in<int>(block, a, POLYGON_START);
            dw::V2* vertices = at_in<dw::V2>(block, a, VERTICES);
            std::vector<int> grid_of(entries.pieces.size());
            std::fill(cell_start, cell_start + a.count[CELL_START], 0);
            int polygon = 0, vertex = 0;
            polygon_start[0] = 0;
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryPiece& pc = entries.pieces[p];
                const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(pc.face)];
                grid_of[p] = face_first[static_cast<std::size_t>(pc.face)] + pc.iu + g.grid.nu * pc.iv;
                ++cell_start[grid_of[p] + 1];
                entry_pieces[p] = {polygon, static_cast<int>(pc.polygons.size()), entries.in_group[p].first,
                                   entries.out_group[p].first};
                for (const Polygon& poly : pc.polygons) {
                    for (const Vec2 v : poly) {
                        vertices[vertex++] = v2(v);
                    }
                    polygon_start[++polygon] = vertex;
                }
            }
            for (int i = 0; i < cells; ++i) {
                cell_start[i + 1] += cell_start[i];
            }
            std::vector<int> next(cell_start, cell_start + cells);
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                cell_pieces[next[static_cast<std::size_t>(grid_of[p])]++] = static_cast<int>(p);
            }
            // The region's pieces (a smooth triangle's piece with its triangle's corners and normals), tree and
            // materials.
            dw::Piece* pieces = at_in<dw::Piece>(block, a, PIECES);
            dw::Shade* shades = at_in<dw::Shade>(block, a, SHADES);
            int shade = 0;
            for (std::size_t i = 0; i < region.pieces.size(); ++i) {
                const Piece& pc = region.pieces[i];
                const Triangle& t = region.scene->triangles[static_cast<std::size_t>(pc.triangle)];
                const int flags = (pc.two_sided ? dw::TWO_SIDED : 0) | (pc.back_across ? dw::BACK_ACROSS : 0) |
                                  (t.two_sided ? dw::TRIANGLE_TWO_SIDED : 0);
                int here = -1;
                if (t.smooth()) {
                    here = shade++;
                    shades[here] = {v3(t.p[0]),      v3(t.p[1]),      v3(t.p[2]),
                                    v3(t.normal[0]), v3(t.normal[1]), v3(t.normal[2])};
                }
                pieces[i] = {v3(pc.p[0]),  v3(pc.p[1]),  v3(pc.p[2]),  v3(pc.frame.t1), v3(pc.frame.t2), v3(pc.frame.m),
                             v2(pc.st[0]), v2(pc.st[1]), v2(pc.st[2]), pc.plane,        pc.face,         pc.material,
                             flags,        here};
            }
            int* in_face_start = at_in<int>(block, a, IN_FACE_START);
            int* in_face = at_in<int>(block, a, IN_FACE);
            int k = 0;
            in_face_start[0] = 0;
            for (std::size_t f = 0; f < region.in_face.size(); ++f) {
                for (const int i : region.in_face[f]) {
                    in_face[k++] = i;
                }
                in_face_start[f + 1] = k;
            }
            dw::Node* nodes = at_in<dw::Node>(block, a, NODES);
            for (std::size_t i = 0; i < region.nodes.size(); ++i) {
                const PieceTree::Node& n = region.nodes[i];
                nodes[i] = {v3(n.lo), v3(n.hi), n.first, n.count, n.second};
            }
            if (!region.members.empty()) {
                std::memcpy(block + a.at[MEMBERS], region.members.data(), region.members.size() * sizeof(int));
            }
            dw::Material* materials = at_in<dw::Material>(block, a, MATERIALS);
            for (std::size_t i = 0; i < region.scene->materials.size(); ++i) {
                const Material& m = region.scene->materials[i];
                materials[i] = {v3(m.rho), v3(m.attenuation), m.ior, device_kind(m)};
            }
        }

        // The most nodes the device's walk of the tree (walk_kernel.cu: nearest) holds on its stack at once: the walk
        // that culls no node, which every other walk's stack stays within.
        int tree_stack(const std::vector<PieceTree::Node>& nodes) {
            if (nodes.empty()) {
                return 0;
            }
            std::vector<int> stack{0};
            int most = 1;
            while (!stack.empty()) {
                const PieceTree::Node& n = nodes[static_cast<std::size_t>(stack.back())];
                stack.pop_back();
                if (n.count == 0) {
                    stack.push_back(n.first);
                    stack.push_back(n.second);
                    most = std::max(most, static_cast<int>(stack.size()));
                }
            }
            return most;
        }

        template <class T> const T* on_device(char* base, std::size_t at) {
            return reinterpret_cast<const T*>(base + at);
        }

    }  // namespace

    Real device_start() {
        const auto t0 = std::chrono::steady_clock::now();
        check(cudaFree(nullptr), "the device's context");
        device_walk::load_walks();
        check(cudaGetLastError(), "the walks' kernel");
        return std::chrono::duration<Real, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    DeviceFacts device_facts() {
        const dw::Facts f = dw::facts();
        check(cudaGetLastError(), "the device's facts");
        DeviceFacts d;
        d.sms = f.sms;
        d.threads_per_sm = f.threads_per_sm;
        d.registers_per_sm = f.registers_per_sm;
        d.warp = f.warp;
        d.block = f.block;
        d.blocks_per_sm = f.blocks_per_sm;
        d.registers_per_thread = f.registers_per_thread;
        d.local_bytes_per_thread = f.local_bytes_per_thread;
        return d;
    }

    std::string device_walk_refusal(const RegionArrays& region) {
        if (region.medium) {
            return "a medium in the region";
        }
        if (region.bodies) {
            return "a glass body reaching a face";
        }
        for (std::size_t i = 0; i < region.pieces.size(); ++i) {
            const Piece& pc = region.pieces[i];
            const Material& m = region.scene->materials[static_cast<std::size_t>(pc.material)];
            if (!region.partial.empty() && region.partial[i] != 0) {
                return "a partly covered surface";
            }
            switch (detail::surface_kind(m)) {
                case detail::SurfaceKind::LAMBERT:
                case detail::SurfaceKind::MIRROR:
                case detail::SurfaceKind::GLASS:
                    break;
                case detail::SurfaceKind::ROUGH:
                    return "a metallic-roughness surface";
                case detail::SurfaceKind::FROSTED:
                    return "a frosted surface";
            }
            if (m.base_texture >= 0) {
                return "a base colour texture";
            }
            if (m.coat.present()) {
                return "a clear coat";
            }
            if (m.normal.present()) {
                return "a normal map";
            }
        }
        return "";
    }

    std::vector<FieldWalks> device_walks(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts,
                                         DeviceWalkTimes* times) {
        nvtxRangePushA("prepare the arrays");
        const auto t_prepare = Clock::now();
        const long n_cells = static_cast<long>(jobs.size());
        for (const DeviceWalkCell& job : jobs) {
            const std::string refusal = device_walk_refusal(*job.region);
            if (!refusal.empty()) {
                throw std::invalid_argument("device_walks: the device does not walk " + refusal);
            }
            if (job.region->geometry.faces.size() != job.geometry->faces.size()) {
                throw std::invalid_argument("device_walks: the region's faces are not the cell's");
            }
            if (job.lines->size() != static_cast<std::size_t>(job.entries->in_count())) {
                throw std::invalid_argument("device_walks: the lines are not one list an in-entry");
            }
            if (tree_stack(job.region->nodes) > dw::TREE_STACK) {
                throw std::invalid_argument("device_walks: the region's tree is deeper than a thread's stack");
            }
        }
        // The run's numbering: cell c's in-entries from entry_first[c], their lines from line_start.
        std::vector<int> entry_first(static_cast<std::size_t>(n_cells) + 1, 0);
        for (long c = 0; c < n_cells; ++c) {
            entry_first[static_cast<std::size_t>(c) + 1] =
                entry_first[static_cast<std::size_t>(c)] + jobs[static_cast<std::size_t>(c)].entries->in_count();
        }
        const int n_entries = entry_first.back();
        std::vector<int> line_start(static_cast<std::size_t>(n_entries) + 1, 0),
            cell_of_entry(static_cast<std::size_t>(n_entries));
        for (long c = 0; c < n_cells; ++c) {
            const std::vector<std::vector<Line>>& lines = *jobs[static_cast<std::size_t>(c)].lines;
            for (std::size_t i = 0; i < lines.size(); ++i) {
                const std::size_t e = static_cast<std::size_t>(entry_first[static_cast<std::size_t>(c)]) + i;
                line_start[e + 1] = line_start[e] + static_cast<int>(lines[i].size());
                cell_of_entry[e] = static_cast<int>(c);
            }
        }
        const std::size_t n_lines = static_cast<std::size_t>(line_start.back());
        // Each cell's arrays' lengths, in parallel (the arrays themselves are written once, into the block).
        std::vector<CellPlace> places(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
        for (long c = 0; c < n_cells; ++c) {
            places[static_cast<std::size_t>(c)] = cell_counts(jobs[static_cast<std::size_t>(c)]);
        }
        // The input block: the run's arrays, then each cell's.
        Layout in;
        const std::size_t at_cells = in.place<dw::Cell>(static_cast<std::size_t>(n_cells));
        const std::size_t at_cell_of = in.place<int>(cell_of_entry.size());
        const std::size_t at_line_start = in.place<int>(line_start.size());
        const std::size_t at_lines = in.place<dw::StartLine>(n_lines);
        for (CellPlace& a : places) {
            a.at[FACES] = in.place<dw::Face>(a.count[FACES]);
            a.at[PIECES] = in.place<dw::Piece>(a.count[PIECES]);
            a.at[SHADES] = in.place<dw::Shade>(a.count[SHADES]);
            a.at[IN_FACE_START] = in.place<int>(a.count[IN_FACE_START]);
            a.at[IN_FACE] = in.place<int>(a.count[IN_FACE]);
            a.at[NODES] = in.place<dw::Node>(a.count[NODES]);
            a.at[MEMBERS] = in.place<int>(a.count[MEMBERS]);
            a.at[MATERIALS] = in.place<dw::Material>(a.count[MATERIALS]);
            a.at[CELL_START] = in.place<int>(a.count[CELL_START]);
            a.at[CELL_PIECES] = in.place<int>(a.count[CELL_PIECES]);
            a.at[ENTRY_PIECES] = in.place<dw::EntryPiece>(a.count[ENTRY_PIECES]);
            a.at[POLYGON_START] = in.place<int>(a.count[POLYGON_START]);
            a.at[VERTICES] = in.place<dw::V2>(a.count[VERTICES]);
        }
        // The output block: by line, by entry, the exits' count.
        Layout out;
        const std::size_t at_exits_after = out.place<int>(n_lines);
        const std::size_t at_landed = out.place<dw::V3>(n_lines);
        const std::size_t at_ledgers = out.place<dw::Ledger>(static_cast<std::size_t>(n_entries));
        const std::size_t at_count = out.place<unsigned long long>(1);
        const Real prepare_arrays_ms = ms_since(t_prepare);
        nvtxRangePop();

        const auto t_device = Clock::now();
        HostBlock host_in, host_out, host_exits;
        DeviceBlock dev_in, dev_out, dev_exits;
        host_in.allocate(in.size);
        dev_in.allocate(in.size);
        dev_out.allocate(out.size);
        const Real device_alloc_ms = ms_since(t_device);

        // Fill the input block (the cells' device pointers point into dev_in).
        nvtxRangePushA("fill the input block");
        const auto t_fill = Clock::now();
        dw::Cell* cells = reinterpret_cast<dw::Cell*>(host_in.data + at_cells);
        dw::StartLine* starts = reinterpret_cast<dw::StartLine*>(host_in.data + at_lines);
        std::memcpy(host_in.data + at_cell_of, cell_of_entry.data(), cell_of_entry.size() * sizeof(int));
        std::memcpy(host_in.data + at_line_start, line_start.data(), line_start.size() * sizeof(int));
#pragma omp parallel for schedule(dynamic, 1)
        for (long c = 0; c < n_cells; ++c) {
            const CellPlace& a = places[static_cast<std::size_t>(c)];
            const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
            write_cell(job, a, host_in.data);
            dw::Cell& d = cells[c];
            d.faces = on_device<dw::Face>(dev_in.data, a.at[FACES]);
            d.face_count = static_cast<int>(a.count[FACES]);
            d.K = job.geometry->K;
            d.pieces = on_device<dw::Piece>(dev_in.data, a.at[PIECES]);
            d.shades = on_device<dw::Shade>(dev_in.data, a.at[SHADES]);
            d.origin = v3(job.region->origin);
            d.in_face_start = on_device<int>(dev_in.data, a.at[IN_FACE_START]);
            d.in_face = on_device<int>(dev_in.data, a.at[IN_FACE]);
            d.nodes = on_device<dw::Node>(dev_in.data, a.at[NODES]);
            d.node_count = static_cast<int>(a.count[NODES]);
            d.members = on_device<int>(dev_in.data, a.at[MEMBERS]);
            d.materials = on_device<dw::Material>(dev_in.data, a.at[MATERIALS]);
            d.cell_start = on_device<int>(dev_in.data, a.at[CELL_START]);
            d.cell_pieces = on_device<int>(dev_in.data, a.at[CELL_PIECES]);
            d.entry_pieces = on_device<dw::EntryPiece>(dev_in.data, a.at[ENTRY_PIECES]);
            d.polygon_start = on_device<int>(dev_in.data, a.at[POLYGON_START]);
            d.vertices = on_device<dw::V2>(dev_in.data, a.at[VERTICES]);
            const std::vector<std::vector<Line>>& lines = *job.lines;
            for (std::size_t i = 0; i < lines.size(); ++i) {
                const std::size_t e = static_cast<std::size_t>(entry_first[static_cast<std::size_t>(c)]) + i;
                std::size_t li = static_cast<std::size_t>(line_start[e]);
                for (const Line& l : lines[i]) {
                    starts[li++] = {v3(l.origin), v3(l.direction), v2(l.st), l.weight.x, l.face, l.key};
                }
            }
        }
        const Real fill_ms = ms_since(t_fill);
        nvtxRangePop();

        const auto t_run = Clock::now();
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        struct StreamOwner {
            cudaStream_t s;
            ~StreamOwner() { cudaStreamDestroy(s); }
        } stream_owner{stream};
        Timer upload, walk, download;
        check(cudaEventRecord(upload.begin, stream), "cudaEventRecord");
        check(cudaMemcpyAsync(dev_in.data, host_in.data, in.size, cudaMemcpyHostToDevice, stream),
              "copy to the device");
        check(cudaEventRecord(upload.end, stream), "cudaEventRecord");

        dw::Run run{};
        run.cells = on_device<dw::Cell>(dev_in.data, at_cells);
        run.cell_of_entry = on_device<int>(dev_in.data, at_cell_of);
        run.entries = n_entries;
        run.max_events = counts.max_events;
        run.cut_weight = numerics().builder_cut_weight;
        run.entry_settle = numerics().entry_settle;
        run.chain_budget = static_cast<int>(numerics().glass_chain_budget);
        run.bend_cosine = numerics().shading_bend_cosine;
        run.raise_fraction = numerics().shading_raise_fraction;
        run.raise_height = numerics().shading_raise_height;
        run.lines = on_device<dw::StartLine>(dev_in.data, at_lines);
        run.line_start = on_device<int>(dev_in.data, at_line_start);
        run.exit_count = reinterpret_cast<unsigned long long*>(dev_out.data + at_count);
        run.exits_after = reinterpret_cast<int*>(dev_out.data + at_exits_after);
        run.landed_after = reinterpret_cast<dw::V3*>(dev_out.data + at_landed);
        run.ledgers = reinterpret_cast<dw::Ledger*>(dev_out.data + at_ledgers);
        // The walks in tiers. Tier 0 walks every in-entry with a thread's own stack of LOCAL_PENDING lines; an
        // in-entry whose walk outgrows its stack stops and is listed, and the next tier walks the listed ones again
        // from their start with a stack eight times deeper in the device's memory (`room` lines an in-entry), up to
        // the bound no walk exceeds: a line popped at its d-th event leaves at most C - 1 of its event's lines on
        // the stack at each of the d levels below it (C the most lines of weight above 0 an event makes), and its
        // own C children have d + 1 < max_events events (a line of max_events is cut, never pushed), so the stack
        // holds at most (C - 1) (max_events - 1) + 1 lines. A walk again writes all its in-entry's exits anew
        // (marked with its tier) and its ledger and lines' counts over the earlier ones; the exits of an earlier
        // tier of an in-entry walked again are left out at the unpack.
        const int most_lines = weighted_lines(jobs);
        const int bound = (most_lines - 1) * (std::max(counts.max_events, 1) - 1) + 1;
        DeviceBlock dev_tiers, dev_stacks;
        dev_tiers.allocate(2 * static_cast<std::size_t>(n_entries) * sizeof(int) + sizeof(unsigned int));
        int* overflow_lists[2] = {reinterpret_cast<int*>(dev_tiers.data),
                                  reinterpret_cast<int*>(dev_tiers.data) + n_entries};
        unsigned int* overflowed =
            reinterpret_cast<unsigned int*>(dev_tiers.data + 2 * static_cast<std::size_t>(n_entries) * sizeof(int));
        std::vector<int> tier_of(static_cast<std::size_t>(n_entries), 0), listed;
        std::size_t walked_again = 0;
        run.overflowed = overflowed;
        run.tier = 0;
        run.walked = n_entries;
        run.room = dw::LOCAL_PENDING;
        run.list = nullptr;
        run.stacks = nullptr;
        run.overflow = overflow_lists[0];
        // The exits' room: a guess, and a tier walked again with the room it took when it was short (the exits of
        // the earlier tiers kept).
        std::size_t capacity = 2 * n_lines + 1024;
        unsigned long long made = 0, before = 0;
        Real alloc_ms = 0.0;
        {
            const auto t_alloc = Clock::now();
            dev_exits.allocate(capacity * sizeof(dw::Exit));
            alloc_ms += ms_since(t_alloc);
        }
        check(cudaMemsetAsync(run.exit_count, 0, sizeof(unsigned long long), stream), "cudaMemset");
        check(cudaEventRecord(walk.begin, stream), "cudaEventRecord");
        for (;;) {
            unsigned int overflow_count = 0;
            for (;;) {
                run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
                run.exit_capacity = capacity;
                check(cudaMemsetAsync(overflowed, 0, sizeof(unsigned int), stream), "cudaMemset");
                device_walk::launch_walks(run, stream);
                check(cudaGetLastError(), "the walks' launch");
                check(cudaMemcpyAsync(&made, run.exit_count, sizeof made, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(
                    cudaMemcpyAsync(&overflow_count, overflowed, sizeof overflow_count, cudaMemcpyDeviceToHost, stream),
                    "copy from the device");
                check(cudaStreamSynchronize(stream), "the walks");
                if (made <= capacity) {
                    break;
                }
                // Short of room: a larger block holding the earlier tiers' exits, and this tier again.
                const auto t_alloc = Clock::now();
                DeviceBlock larger;
                larger.allocate(static_cast<std::size_t>(made) * sizeof(dw::Exit));
                check(cudaMemcpyAsync(larger.data, dev_exits.data, static_cast<std::size_t>(before) * sizeof(dw::Exit),
                                      cudaMemcpyDeviceToDevice, stream),
                      "copy on the device");
                check(cudaMemcpyAsync(run.exit_count, &before, sizeof before, cudaMemcpyHostToDevice, stream),
                      "copy to the device");
                check(cudaStreamSynchronize(stream), "the exits' room");
                std::swap(larger.data, dev_exits.data);
                capacity = static_cast<std::size_t>(made);
                alloc_ms += ms_since(t_alloc);
            }
            before = made;
            if (overflow_count == 0) {
                break;
            }
            if (run.room >= bound) {
                throw std::runtime_error("device_walks: an in-entry's walk outgrew the bound of its stack of pending "
                                         "lines");
            }
            // The next tier: the listed in-entries, a deeper stack.
            listed.resize(overflow_count);
            check(cudaMemcpyAsync(listed.data(), run.overflow, overflow_count * sizeof(int), cudaMemcpyDeviceToHost,
                                  stream),
                  "copy from the device");
            check(cudaStreamSynchronize(stream), "the listed in-entries");
            run.tier += 1;
            walked_again += listed.size();
            for (const int e : listed) {
                tier_of[static_cast<std::size_t>(e)] = run.tier;
            }
            run.room = std::min(8 * run.room, bound);
            run.walked = static_cast<int>(overflow_count);
            run.list = run.overflow;
            run.overflow = overflow_lists[run.tier % 2];
            const auto t_alloc = Clock::now();
            dev_stacks.allocate(static_cast<std::size_t>(run.walked) * static_cast<std::size_t>(run.room) *
                                sizeof(dw::Pending));
            alloc_ms += ms_since(t_alloc);
            run.stacks = reinterpret_cast<dw::Pending*>(dev_stacks.data);
        }
        check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
        const auto t_host_alloc = Clock::now();
        host_out.allocate(out.size);
        host_exits.allocate(static_cast<std::size_t>(made) * sizeof(dw::Exit));
        alloc_ms += ms_since(t_host_alloc);
        check(cudaEventRecord(download.begin, stream), "cudaEventRecord");
        check(cudaMemcpyAsync(host_out.data, dev_out.data, out.size, cudaMemcpyDeviceToHost, stream),
              "copy from the device");
        check(cudaMemcpyAsync(host_exits.data, dev_exits.data, static_cast<std::size_t>(made) * sizeof(dw::Exit),
                              cudaMemcpyDeviceToHost, stream),
              "copy from the device");
        check(cudaEventRecord(download.end, stream), "cudaEventRecord");
        check(cudaStreamSynchronize(stream), "the copies back");
        const Real run_ms = ms_since(t_run);

        // The walks by cell, each entry's exits in the order its thread made them.
        nvtxRangePushA("unpack");
        const auto t_unpack = Clock::now();
        const int* exits_after = reinterpret_cast<const int*>(host_out.data + at_exits_after);
        const dw::V3* landed = reinterpret_cast<const dw::V3*>(host_out.data + at_landed);
        const dw::Ledger* ledgers = reinterpret_cast<const dw::Ledger*>(host_out.data + at_ledgers);
        const dw::Exit* exits = reinterpret_cast<const dw::Exit*>(host_exits.data);
        std::vector<FieldWalks> walks(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
        for (long c = 0; c < n_cells; ++c) {
            FieldWalks& w = walks[static_cast<std::size_t>(c)];
            const int e0 = entry_first[static_cast<std::size_t>(c)], e1 = entry_first[static_cast<std::size_t>(c) + 1];
            const std::size_t n = static_cast<std::size_t>(e1 - e0);
            const int l0 = line_start[static_cast<std::size_t>(e0)], l1 = line_start[static_cast<std::size_t>(e1)];
            w.line_start.resize(n + 1);
            w.exit_start.resize(n + 1);
            w.exit_start[0] = 0;
            for (std::size_t i = 0; i <= n; ++i) {
                w.line_start[i] = line_start[static_cast<std::size_t>(e0) + i] - l0;
                if (i < n) {
                    w.exit_start[i + 1] = w.exit_start[i] + ledgers[static_cast<std::size_t>(e0) + i].exits;
                }
            }
            w.exits.resize(static_cast<std::size_t>(w.exit_start[n]));
            w.reach.resize(w.exits.size());
            w.exits_after.assign(exits_after + l0, exits_after + l1);
            w.landed_after.resize(static_cast<std::size_t>(l1 - l0));
            for (int li = l0; li < l1; ++li) {
                const dw::V3 x = landed[li];
                w.landed_after[static_cast<std::size_t>(li - l0)] = {x.x, x.y, x.z};
            }
            w.passes_after.assign(static_cast<std::size_t>(l1 - l0), 0);
            w.blocks_after.assign(static_cast<std::size_t>(l1 - l0), 0);
            w.absorbed.resize(n);
            w.cut.resize(n);
            w.lost.resize(n);
            w.unresolved.resize(n);
            w.answers.resize(n);
            w.events.resize(n);
            w.draws.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                const dw::Ledger& L = ledgers[static_cast<std::size_t>(e0) + i];
                w.absorbed[i] = {L.absorbed.x, L.absorbed.y, L.absorbed.z};
                w.cut[i] = {L.cut.x, L.cut.y, L.cut.z};
                w.lost[i] = {L.lost.x, L.lost.y, L.lost.z};
                w.unresolved[i] = {L.unresolved.x, L.unresolved.y, L.unresolved.z};
                w.answers[i] = static_cast<long>(L.answers);
                w.events[i] = static_cast<long>(L.events);
                w.draws[i] = static_cast<long>(L.draws);
            }
        }
        // The exits to their places (a counting sort by entry and order: every place of an in-entry's last walk is
        // written once; an earlier tier's exits of an in-entry walked again are left out).
        const long n_made = static_cast<long>(made);
#pragma omp parallel for schedule(static)
        for (long k = 0; k < n_made; ++k) {
            const dw::Exit& x = exits[k];
            if (x.tier != tier_of[static_cast<std::size_t>(x.entry)]) {
                continue;
            }
            const std::size_t c = static_cast<std::size_t>(cell_of_entry[static_cast<std::size_t>(x.entry)]);
            FieldWalks& w = walks[c];
            const std::size_t i = static_cast<std::size_t>(x.entry - entry_first[c]);
            const std::size_t at = static_cast<std::size_t>(w.exit_start[i] + x.seq);
            BuiltExit& b = w.exits[at];
            b.out = x.out;
            b.face = x.face;
            b.st = {x.st.x, x.st.y};
            b.direction = {x.direction.x, x.direction.y, x.direction.z};
            b.weight = {x.weight.x, x.weight.y, x.weight.z};
            b.start = x.start;
            b.key = x.key;
            b.field_law = x.field_law != 0;
            w.reach[at] = x.reach;
        }
        const Real unpack_ms = ms_since(t_unpack);
        nvtxRangePop();
        if (times) {
            times->prepare += prepare_arrays_ms + fill_ms;
            times->device += device_alloc_ms + alloc_ms + run_ms;
            times->allocate += device_alloc_ms + alloc_ms;
            times->unpack += unpack_ms;
            times->upload += upload.elapsed();
            times->walk += walk.elapsed();
            times->download += download.elapsed();
            for (const FieldWalks& w : walks) {
                times->exits += static_cast<long>(w.exits.size());
            }
            times->tiers = std::max(times->tiers, run.tier + 1);
            times->walked_again += static_cast<long>(walked_again);
        }
        return walks;
    }

}  // namespace bolt
