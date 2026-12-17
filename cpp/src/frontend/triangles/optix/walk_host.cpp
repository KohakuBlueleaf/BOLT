// The host side of the device walks: every cell's region, locator and lines as flat arrays
// (walk_arrays.hpp) laid out in one block, one copy to the device, one launch over all
// the cells' in-entries, one copy back, and the walks put back by cell in each in-entry's own order.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../surface_event.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/device_walks.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/texture.hpp"
#include "device_memory.hpp"
#include "in_face_grid.hpp"
#ifdef BOLT_OPTIX_WALKER
#include "optix_nearest.hpp"
#endif
#include "walk_arrays.hpp"
#include "walked_run.hpp"

namespace bolt {

    namespace {

        namespace dw = device_walk;
        using dw::check;
        using dw::Clock;
        using dw::DeviceBlock;
        using dw::HostBlock;
        using dw::Layout;
        using dw::ms_since;
        using dw::Timer;

        dw::V3 v3(Vec3 a) {
            return {a.x, a.y, a.z};
        }
        dw::V2 v2(Vec2 a) {
            return {a.x, a.y};
        }

        // The sixteen arrays of a cell, in the order they lie in the input block.
        enum : int {
            FACES,
            PIECES,
            PARENTS,
            IN_FACE_START,
            IN_FACE,
            IN_GRIDS,
            IN_GRID_START,
            IN_GRID,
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

        // Whether a point of the piece reads its triangle of the scene: a smooth triangle (its vertex normals), or a
        // material with a texture (the texture coordinates) or a normal map (the tangents).
        bool reads_parent(const Scene& scene, const Piece& pc) {
            if (pc.triangle < 0) {
                return false;
            }
            const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
            return scene.triangles[static_cast<std::size_t>(pc.triangle)].smooth() || m.base_texture >= 0 ||
                   m.opacity.texture >= 0 || m.coat.factor_texture >= 0 || m.coat.roughness_texture >= 0 ||
                   m.normal.present();
        }

        CellPlace cell_counts(const DeviceWalkCell& job, const dw::InFaceGrids& grids) {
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
            std::size_t parents = 0;
            for (const Piece& pc : region.pieces) {
                parents += reads_parent(*region.scene, pc) ? 1 : 0;
            }
            for (const EntryPiece& pc : entries.pieces) {
                polygons += pc.polygons.size();
                for (const Polygon& poly : pc.polygons) {
                    vertices += poly.size();
                }
            }
            a.count[FACES] = geometry.faces.size();
            a.count[PIECES] = region.pieces.size();
            a.count[PARENTS] = parents;
            a.count[IN_FACE_START] = region.in_face.size() + 1;
            a.count[IN_FACE] = in_face;
            a.count[IN_GRIDS] = grids.grids.size();
            a.count[IN_GRID_START] = grids.start.size();
            a.count[IN_GRID] = grids.at.size();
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
                case detail::SurfaceKind::ROUGH:
                    return dw::ROUGH;
                case detail::SurfaceKind::FROSTED:
                    return dw::FROSTED;
            }
            return -1;
        }

        // The most lines of weight above 0 an event of the cells' surfaces (or a scattering in their media) makes:
        // the base's (a Lambert surface's field-law line, a mirror's reflection, a frosted dielectric's draw: one; a
        // smooth dielectric's reflection and refraction, the metallic-roughness law's ray line and field-law line:
        // two; the other field-law lines have weight 0), and a coat's lobe and a partly covered surface's straight
        // line beside them; a scattering's one (a sharp lobe's field-law line has weight 0).
        int weighted_lines(const std::vector<DeviceWalkCell>& jobs) {
            int most = 1;
            for (const DeviceWalkCell& job : jobs) {
                for (const Piece& pc : job.region->pieces) {
                    const Material& m = job.region->scene->materials[static_cast<std::size_t>(pc.material)];
                    const int kind = device_kind(m);
                    const detail::LineLayout layout = detail::line_layout(m);
                    const int base = kind == dw::GLASS || kind == dw::ROUGH ? 2 : 1;
                    most = std::max(most, base + (layout.coat ? 1 : 0) + (layout.straight ? 1 : 0));
                }
            }
            return most;
        }

        // A material as the device reads it (walk_arrays.hpp).
        dw::Material device_material(const Material& m) {
            const detail::LineLayout layout = detail::line_layout(m);
            dw::Material d{};
            d.rho = v3(m.rho);
            d.attenuation = v3(m.attenuation);
            d.ior = m.ior;
            d.metallic = m.metallic;
            d.roughness = m.roughness;
            d.kind = device_kind(m);
            d.base_texture = m.base_texture;
            d.alpha_mode = m.opacity.mode == AlphaMode::MASK    ? dw::ALPHA_MASK
                           : m.opacity.mode == AlphaMode::BLEND ? dw::ALPHA_BLEND
                                                                : dw::ALPHA_OPAQUE;
            d.alpha_texture = m.opacity.texture;
            d.alpha_cutoff = m.opacity.cutoff;
            d.alpha_factor = m.opacity.factor;
            d.coat_factor = m.coat.factor;
            d.coat_roughness = m.coat.roughness;
            d.coat_factor_texture = m.coat.factor_texture;
            d.coat_roughness_texture = m.coat.roughness_texture;
            d.normal_texture = m.normal.texture;
            d.normal_scale = m.normal.scale;
            d.base = layout.base;
            d.coat_index = layout.coat_index;
            d.straight_index = layout.straight_index;
            d.lines = layout.n;
            return d;
        }

        template <class T> T* at_in(char* block, const CellPlace& a, int which) {
            return reinterpret_cast<T*>(block + a.at[which]);
        }

        // Writes one cell's arrays into the host's block at their places (indices the cell's own).
        void write_cell(const DeviceWalkCell& job, const dw::InFaceGrids& grids, const CellPlace& a, char* block) {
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
            // The region's pieces (one that reads its triangle with the triangle's corners, normals, texture
            // coordinates and tangents), tree and materials.
            dw::Piece* pieces = at_in<dw::Piece>(block, a, PIECES);
            dw::Parent* parents = at_in<dw::Parent>(block, a, PARENTS);
            int parent = 0;
            for (std::size_t i = 0; i < region.pieces.size(); ++i) {
                const Piece& pc = region.pieces[i];
                const Triangle& t = region.scene->triangles[static_cast<std::size_t>(pc.triangle)];
                const char partial = region.partial.empty() ? 0 : region.partial[i];
                const int flags = (pc.two_sided ? dw::TWO_SIDED : 0) | (pc.back_across ? dw::BACK_ACROSS : 0) |
                                  (t.two_sided ? dw::TRIANGLE_TWO_SIDED : 0) | (partial != 0 ? dw::PARTIAL : 0) |
                                  (partial == 2 ? dw::FINE : 0);
                int here = -1;
                if (reads_parent(*region.scene, pc)) {
                    here = parent++;
                    parents[here] = {v3(t.p[0]),       v3(t.p[1]),      v3(t.p[2]),       v3(t.normal[0]),
                                     v3(t.normal[1]),  v3(t.normal[2]), v3(t.tangent[0]), v3(t.tangent[1]),
                                     v3(t.tangent[2]), v2(t.uv[0]),     v2(t.uv[1]),      v2(t.uv[2]),
                                     t.tangent_w[0],   t.tangent_w[1],  t.tangent_w[2],   t.smooth() ? 1 : 0};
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
            std::copy(grids.grids.begin(), grids.grids.end(), at_in<dw::InGrid>(block, a, IN_GRIDS));
            std::copy(grids.start.begin(), grids.start.end(), at_in<int>(block, a, IN_GRID_START));
            std::copy(grids.at.begin(), grids.at.end(), at_in<int>(block, a, IN_GRID));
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
                materials[i] = device_material(m);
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
        if (region.bodies) {
            return "a glass body reaching a face";
        }
        return "";
    }

    namespace {

        // device_walk::walk_cells.
        void walk_run(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts, DeviceWalkTimes* times,
                      const std::function<void(dw::WalkedRun&)>& then, DeviceWalker walker) {
#ifndef BOLT_OPTIX_WALKER
            if (walker == DeviceWalker::OPTIX) {
                throw std::invalid_argument("device_walks: built without OptiX (OptiX_INSTALL_DIR), no OptiX walker");
            }
#endif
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
            // The scene's own numbers the surfaces read: its textures (where a material has one), the sRGB code's
            // linear values, and the GGX lobe's tables (where a material has the metallic-roughness law or a coat).
            const Scene* scene = jobs.empty() ? nullptr : jobs.front().region->scene.get();
            bool textured = false, tabled = false;
            for (const DeviceWalkCell& job : jobs) {
                if (job.region->scene.get() != scene) {
                    throw std::invalid_argument("device_walks: the cells are not of one scene");
                }
            }
            if (scene) {
                for (const Material& m : scene->materials) {
                    textured = textured || m.base_texture >= 0 || m.opacity.texture >= 0 ||
                               m.coat.factor_texture >= 0 || m.coat.roughness_texture >= 0 || m.normal.present();
                    tabled = tabled || detail::surface_kind(m) == detail::SurfaceKind::ROUGH || m.coat.present();
                }
            }
            const std::size_t n_textures = textured ? scene->textures.size() : 0;
            std::size_t n_texels = 0;
            for (std::size_t k = 0; k < n_textures; ++k) {
                n_texels += scene->textures[k].image.bytes.size();
            }
            const RoughTableData tables =
                tabled ? rough_table_data() : RoughTableData{0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
            const std::size_t table_nodes = static_cast<std::size_t>(tables.nodes);
            // Each cell's grids of its in-face pieces and its arrays' lengths, in parallel (the arrays themselves are
            // written once, into the block).
            std::vector<CellPlace> places(static_cast<std::size_t>(n_cells));
            std::vector<dw::InFaceGrids> grids(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
                grids[static_cast<std::size_t>(c)] = dw::in_face_grids(job.region->pieces, job.region->in_face);
                places[static_cast<std::size_t>(c)] = cell_counts(job, grids[static_cast<std::size_t>(c)]);
            }
            // The input block: the run's arrays, then each cell's.
            Layout in;
            const std::size_t at_cells = in.place<dw::Cell>(static_cast<std::size_t>(n_cells));
            const std::size_t at_cell_of = in.place<int>(cell_of_entry.size());
            const std::size_t at_line_start = in.place<int>(line_start.size());
            const std::size_t at_lines = in.place<dw::StartLine>(n_lines);
            const std::size_t at_textures = in.place<dw::Texture>(n_textures);
            const std::size_t at_texels = in.place<unsigned char>(n_texels);
            const std::size_t at_srgb = in.place<Real>(textured ? 256 : 0);
            std::size_t at_table[6] = {};
            const std::size_t table_size[6] = {table_nodes * table_nodes,
                                               table_nodes * table_nodes,
                                               table_nodes,
                                               table_nodes,
                                               table_nodes * table_nodes,
                                               table_nodes};
            const Real* table_of[6] = {tables.a1,    tables.a5,         tables.mean1,
                                       tables.mean5, tables.cumulative, tables.total};
            for (int k = 0; k < 6; ++k) {
                at_table[k] = in.place<Real>(table_size[k]);
            }
            for (CellPlace& a : places) {
                a.at[FACES] = in.place<dw::Face>(a.count[FACES]);
                a.at[PIECES] = in.place<dw::Piece>(a.count[PIECES]);
                a.at[PARENTS] = in.place<dw::Parent>(a.count[PARENTS]);
                a.at[IN_FACE_START] = in.place<int>(a.count[IN_FACE_START]);
                a.at[IN_FACE] = in.place<int>(a.count[IN_FACE]);
                a.at[IN_GRIDS] = in.place<dw::InGrid>(a.count[IN_GRIDS]);
                a.at[IN_GRID_START] = in.place<int>(a.count[IN_GRID_START]);
                a.at[IN_GRID] = in.place<int>(a.count[IN_GRID]);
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
            const std::size_t at_passes = out.place<int>(n_lines);
            const std::size_t at_blocks = out.place<int>(n_lines);
            const std::size_t at_ledgers = out.place<dw::Ledger>(static_cast<std::size_t>(n_entries));
            const std::size_t at_count = out.place<unsigned long long>(1);
            const Real prepare_arrays_ms = ms_since(t_prepare);
            nvtxRangePop();

            const auto t_device = Clock::now();
            HostBlock host_in;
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
            {
                dw::Texture* textures = reinterpret_cast<dw::Texture*>(host_in.data + at_textures);
                long long first = 0;
                for (std::size_t k = 0; k < n_textures; ++k) {
                    const Texture& t = scene->textures[k];
                    const auto wrap = [](Wrap w) {
                        return w == Wrap::CLAMP    ? dw::WRAP_CLAMP
                               : w == Wrap::MIRROR ? dw::WRAP_MIRROR
                                                   : dw::WRAP_REPEAT;
                    };
                    textures[k] = {first,          t.image.width,  t.image.height,   t.image.channels,
                                   wrap(t.wrap_u), wrap(t.wrap_v), t.nearest ? 1 : 0};
                    if (!t.image.bytes.empty()) {
                        std::memcpy(host_in.data + at_texels + first, t.image.bytes.data(), t.image.bytes.size());
                    }
                    first += static_cast<long long>(t.image.bytes.size());
                }
                if (textured) {
                    Real* srgb = reinterpret_cast<Real*>(host_in.data + at_srgb);
                    for (int k = 0; k < 256; ++k) {
                        srgb[k] = srgb_to_linear(k);
                    }
                }
                for (int k = 0; k < 6; ++k) {
                    if (table_size[k] > 0) {
                        std::memcpy(host_in.data + at_table[k], table_of[k], table_size[k] * sizeof(Real));
                    }
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                const CellPlace& a = places[static_cast<std::size_t>(c)];
                const DeviceWalkCell& job = jobs[static_cast<std::size_t>(c)];
                write_cell(job, grids[static_cast<std::size_t>(c)], a, host_in.data);
                dw::Cell& d = cells[c];
                d.faces = on_device<dw::Face>(dev_in.data, a.at[FACES]);
                d.face_count = static_cast<int>(a.count[FACES]);
                d.K = job.geometry->K;
                d.pieces = on_device<dw::Piece>(dev_in.data, a.at[PIECES]);
                d.parents = on_device<dw::Parent>(dev_in.data, a.at[PARENTS]);
                d.origin = v3(job.region->origin);
                d.medium = job.region->medium ? 1 : 0;
                d.sharp = job.region->medium_sharp ? 1 : 0;
                d.sigma = job.region->medium_sigma;
                d.g = job.region->medium_g;
                d.albedo = v3(job.region->medium_albedo);
                d.in_face_start = on_device<int>(dev_in.data, a.at[IN_FACE_START]);
                d.in_face = on_device<int>(dev_in.data, a.at[IN_FACE]);
                d.in_grids = on_device<dw::InGrid>(dev_in.data, a.at[IN_GRIDS]);
                d.in_grid_start = on_device<int>(dev_in.data, a.at[IN_GRID_START]);
                d.in_grid = on_device<int>(dev_in.data, a.at[IN_GRID]);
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
            Timer upload, walk;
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
            run.alpha_min = numerics().rough_alpha_min;
            run.textures = on_device<dw::Texture>(dev_in.data, at_textures);
            run.texels = on_device<unsigned char>(dev_in.data, at_texels);
            run.srgb = on_device<Real>(dev_in.data, at_srgb);
            run.a1 = on_device<Real>(dev_in.data, at_table[0]);
            run.a5 = on_device<Real>(dev_in.data, at_table[1]);
            run.mean1 = on_device<Real>(dev_in.data, at_table[2]);
            run.mean5 = on_device<Real>(dev_in.data, at_table[3]);
            run.cumulative = on_device<Real>(dev_in.data, at_table[4]);
            run.total = on_device<Real>(dev_in.data, at_table[5]);
            run.lines = on_device<dw::StartLine>(dev_in.data, at_lines);
            run.line_start = on_device<int>(dev_in.data, at_line_start);
            run.exit_count = reinterpret_cast<unsigned long long*>(dev_out.data + at_count);
            run.exits_after = reinterpret_cast<int*>(dev_out.data + at_exits_after);
            run.landed_after = reinterpret_cast<dw::V3*>(dev_out.data + at_landed);
            run.passes_after = reinterpret_cast<int*>(dev_out.data + at_passes);
            run.blocks_after = reinterpret_cast<int*>(dev_out.data + at_blocks);
            run.ledgers = reinterpret_cast<dw::Ledger*>(dev_out.data + at_ledgers);
            // The walks in tiers. Tier 0 walks every in-entry with a thread's own stack of LOCAL_PENDING lines; an
            // in-entry whose walk outgrows its stack stops and is listed, and the next tier walks the listed ones again
            // from their start with a stack eight times deeper in the device's memory (`room` lines an in-entry), up to
            // the bound no walk exceeds: a line popped at its d-th event leaves at most C - 1 of its event's lines on
            // the stack at each of the d levels below it (C the most lines of weight above 0 an event makes), and its
            // own C children have d + 1 < max_events events (a line of max_events is cut, never pushed), so the stack
            // holds at most (C - 1) (max_events - 1) + 1 lines. A walk again writes all its in-entry's exits anew
            // (marked with its launch) and its ledger and lines' counts over the earlier ones; the exits of an earlier
            // launch of an in-entry walked again are left out at the unpack.
            const int most_lines = weighted_lines(jobs);
            const int bound = (most_lines - 1) * (std::max(counts.max_events, 1) - 1) + 1;
            DeviceBlock dev_tiers, dev_stacks;
            const std::size_t n_e = static_cast<std::size_t>(n_entries);
            dev_tiers.allocate(sizeof(unsigned long long) + 2 * sizeof(unsigned int) + 4 * n_e * sizeof(int));
            unsigned long long* short_need = reinterpret_cast<unsigned long long*>(dev_tiers.data);
            unsigned int* overflowed = reinterpret_cast<unsigned int*>(dev_tiers.data + sizeof(unsigned long long));
            unsigned int* shorted = overflowed + 1;
            int* lists = reinterpret_cast<int*>(dev_tiers.data + sizeof(unsigned long long) + 2 * sizeof(unsigned int));
            int* overflow_lists[2] = {lists, lists + n_e};
            int* short_list = lists + 2 * n_e;
            int* again_list = lists + 3 * n_e;
            std::vector<int> launch_of(n_e, 0), listed;
            std::size_t walked_again = 0;
            run.overflowed = overflowed;
            run.shorted = shorted;
            run.short_need = short_need;
            run.short_list = short_list;
            run.tier = 0;
            run.launch = 0;
            run.walked = n_entries;
            run.room = dw::LOCAL_PENDING;
            run.list = nullptr;
            run.stacks = nullptr;
            run.overflow = overflow_lists[0];
            // The most memory of the device the call holds at once.
            std::size_t peak = 0;
            const auto held = [&](std::size_t besides) {
                peak = std::max(peak, dev_in.size + dev_out.size + dev_exits.size + dev_tiers.size + dev_stacks.size +
                                          besides);
            };
            // The exits' room: `made` of `capacity` written. Tier 0 starts with two exits a line, a later tier adds one
            // a line its stacks hold; an in-entry whose exits did not all fit is walked again, alone, once the room
            // holds the exits it needs (the in-entries that fitted keep theirs).
            unsigned long long made = 0;
            std::size_t capacity = 0;
            Real alloc_ms = 0.0;
            const auto grow = [&](std::size_t want) {
                if (want <= capacity) {
                    return;
                }
                const auto t_alloc = Clock::now();
                DeviceBlock larger;
                larger.allocate(want * sizeof(dw::Exit));
                held(larger.size);
                if (made > 0) {
                    check(cudaMemcpyAsync(larger.data, dev_exits.data,
                                          static_cast<std::size_t>(made) * sizeof(dw::Exit), cudaMemcpyDeviceToDevice,
                                          stream),
                          "copy on the device");
                    check(cudaStreamSynchronize(stream), "the exits' room");
                }
                std::swap(larger.data, dev_exits.data);
                std::swap(larger.size, dev_exits.size);
                capacity = want;
                alloc_ms += ms_since(t_alloc);
            };
            grow(2 * n_lines + 1024);
            held(0);
            // walker=optix: the cells' acceleration structures and the walks' pipeline, made before the walks' clock.
#ifdef BOLT_OPTIX_WALKER
            std::unique_ptr<dw::OptixNearest> optix;
            if (walker == DeviceWalker::OPTIX) {
                const auto t_structures = Clock::now();
                std::vector<int> piece_counts(jobs.size());
                for (std::size_t c = 0; c < jobs.size(); ++c) {
                    piece_counts[c] = static_cast<int>(jobs[c].region->pieces.size());
                }
                optix = std::make_unique<dw::OptixNearest>(run.cells, piece_counts, stream);
                optix->load_walks();
                if (times) {
                    const dw::OptixNearest::StackSizes st = optix->walk_stack();
                    times->structures += ms_since(t_structures);
                    times->structure_bytes = static_cast<long long>(optix->bytes());
                    times->raygen_stack = st.raygen;
                    times->continuation_stack = st.continuation;
                }
            }
#endif
            check(cudaMemsetAsync(run.exit_count, 0, sizeof(unsigned long long), stream), "cudaMemset");
            check(cudaEventRecord(walk.begin, stream), "cudaEventRecord");
            // One launch of the run as it stands: the exits made, the in-entries listed for the next tier and those
            // short of room.
            struct Counts {
                unsigned long long need;
                unsigned int overflowed, shorted;
            };
            unsigned long long tier_made = 0;
            const auto walk_once = [&](bool fresh_overflow) {
                run.exits = reinterpret_cast<dw::Exit*>(dev_exits.data);
                run.exit_capacity = capacity;
                // The short in-entries counted anew; the tier's overflowing ones kept over its launches again.
                check(cudaMemsetAsync(short_need, 0, sizeof(unsigned long long), stream), "cudaMemset");
                check(cudaMemsetAsync(shorted, 0, sizeof(unsigned int), stream), "cudaMemset");
                if (fresh_overflow) {
                    check(cudaMemsetAsync(overflowed, 0, sizeof(unsigned int), stream), "cudaMemset");
                }
#ifdef BOLT_OPTIX_WALKER
                if (optix) {
                    optix->launch_walks(run, stream);
                } else {
                    device_walk::launch_walks(run, stream);
                }
#else
                device_walk::launch_walks(run, stream);
#endif
                check(cudaGetLastError(), "the walks' launch");
                Counts k{};
                check(cudaMemcpyAsync(&tier_made, run.exit_count, sizeof tier_made, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaMemcpyAsync(&k, dev_tiers.data, sizeof k, cudaMemcpyDeviceToHost, stream),
                      "copy from the device");
                check(cudaStreamSynchronize(stream), "the walks");
                return k;
            };
            for (;;) {
                Counts k = walk_once(true);
                while (k.shorted > 0) {
                    // Short of room: every place up to the capacity written; the short in-entries again, alone, past
                    // them.
                    made = capacity;
                    listed.resize(k.shorted);
                    check(cudaMemcpyAsync(listed.data(), short_list, k.shorted * sizeof(int), cudaMemcpyDeviceToHost,
                                          stream),
                          "copy from the device");
                    check(cudaStreamSynchronize(stream), "the short in-entries");
                    grow(capacity + static_cast<std::size_t>(k.need));
                    run.launch += 1;
                    for (const int e : listed) {
                        launch_of[static_cast<std::size_t>(e)] = run.launch;
                    }
                    check(cudaMemcpyAsync(again_list, listed.data(), k.shorted * sizeof(int), cudaMemcpyHostToDevice,
                                          stream),
                          "copy to the device");
                    check(cudaMemcpyAsync(run.exit_count, &made, sizeof made, cudaMemcpyHostToDevice, stream),
                          "copy to the device");
                    const int walked = run.walked;
                    const int* list = run.list;
                    run.walked = static_cast<int>(k.shorted);
                    run.list = again_list;
                    k = walk_once(false);
                    run.walked = walked;
                    run.list = list;
                }
                made = tier_made;
                if (k.overflowed == 0) {
                    break;
                }
                if (run.room >= bound) {
                    throw std::runtime_error(
                        "device_walks: an in-entry's walk outgrew the bound of its stack of pending "
                        "lines");
                }
                // The next tier: the listed in-entries, a deeper stack.
                listed.resize(k.overflowed);
                check(cudaMemcpyAsync(listed.data(), run.overflow, k.overflowed * sizeof(int), cudaMemcpyDeviceToHost,
                                      stream),
                      "copy from the device");
                check(cudaStreamSynchronize(stream), "the listed in-entries");
                // In the in-entries' order: neighbours, whose walks are alike, share a warp.
                std::sort(listed.begin(), listed.end());
                check(cudaMemcpyAsync(run.overflow, listed.data(), k.overflowed * sizeof(int), cudaMemcpyHostToDevice,
                                      stream),
                      "copy to the device");
                run.tier += 1;
                run.launch += 1;
                walked_again += listed.size();
                for (const int e : listed) {
                    launch_of[static_cast<std::size_t>(e)] = run.launch;
                }
                run.room = std::min(8 * run.room, bound);
                run.walked = static_cast<int>(k.overflowed);
                run.list = run.overflow;
                run.overflow = overflow_lists[run.tier % 2];
                const auto t_alloc = Clock::now();
                dev_stacks.allocate(static_cast<std::size_t>(run.walked) * static_cast<std::size_t>(run.room) *
                                    sizeof(dw::Pending));
                alloc_ms += ms_since(t_alloc);
                held(0);
                run.stacks = reinterpret_cast<dw::Pending*>(dev_stacks.data);
                // The tier's exits: room for as many as its stacks hold lines.
                grow(static_cast<std::size_t>(made) +
                     static_cast<std::size_t>(run.walked) * static_cast<std::size_t>(run.room));
            }
            check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
            check(cudaEventRecord(walk.end, stream), "cudaEventRecord");
            check(cudaStreamSynchronize(stream), "the walks");
            const Real run_ms = ms_since(t_run);
            dw::WalkedRun walked;
            walked.jobs = &jobs;
            walked.stream = stream;
            walked.entry_first = std::move(entry_first);
            walked.line_start = std::move(line_start);
            walked.cell_of_entry = std::move(cell_of_entry);
            walked.launch_of = std::move(launch_of);
            walked.entries = n_entries;
            walked.lines = n_lines;
            walked.run = run;
            walked.exits = reinterpret_cast<const dw::Exit*>(dev_exits.data);
            walked.made = made;
            walked.out = dev_out.data;
            walked.out_size = out.size;
            walked.held = dev_in.size + dev_out.size + dev_exits.size + dev_tiers.size + dev_stacks.size;
            walked.peak = &peak;
            if (times) {
                times->prepare += prepare_arrays_ms + fill_ms;
                times->device += device_alloc_ms + alloc_ms + run_ms;
                times->allocate += device_alloc_ms + alloc_ms;
                times->upload += upload.elapsed();
                times->walk += walk.elapsed();
                times->tiers = std::max(times->tiers, run.tier + 1);
                times->walked_again += static_cast<long>(walked_again);
            }
            then(walked);
            if (times) {
                times->device_bytes = std::max<long long>(times->device_bytes, static_cast<long long>(peak));
            }
        }


    }  // namespace

    namespace device_walk {

        std::vector<FieldWalks> download_walks(WalkedRun& w, DeviceWalkTimes* times) {
            const std::vector<int>& entry_first = w.entry_first;
            const std::vector<int>& line_start = w.line_start;
            const std::vector<int>& cell_of_entry = w.cell_of_entry;
            const std::vector<int>& launch_of = w.launch_of;
            const long n_cells = static_cast<long>(w.jobs->size());
            const unsigned long long made = w.made;
            const auto at_out = [&](const void* p) {
                return static_cast<std::size_t>(static_cast<const char*>(p) - w.out);
            };
            const auto t_alloc = Clock::now();
            HostBlock host_out, host_exits;
            host_out.allocate(w.out_size);
            host_exits.allocate(static_cast<std::size_t>(made) * sizeof(Exit));
            const Real alloc_ms = ms_since(t_alloc);
            const auto t_run = Clock::now();
            Timer download;
            check(cudaEventRecord(download.begin, w.stream), "cudaEventRecord");
            check(cudaMemcpyAsync(host_out.data, w.out, w.out_size, cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaMemcpyAsync(host_exits.data, w.exits, static_cast<std::size_t>(made) * sizeof(Exit),
                                  cudaMemcpyDeviceToHost, w.stream),
                  "copy from the device");
            check(cudaEventRecord(download.end, w.stream), "cudaEventRecord");
            check(cudaStreamSynchronize(w.stream), "the copies back");
            const Real run_ms = ms_since(t_run);
            const std::size_t at_exits_after = at_out(w.run.exits_after), at_landed = at_out(w.run.landed_after),
                              at_passes = at_out(w.run.passes_after), at_blocks = at_out(w.run.blocks_after),
                              at_ledgers = at_out(w.run.ledgers);
            // The walks by cell, each entry's exits in the order its thread made them.
            nvtxRangePushA("unpack");
            const auto t_unpack = Clock::now();
            const int* exits_after = reinterpret_cast<const int*>(host_out.data + at_exits_after);
            const V3* landed = reinterpret_cast<const V3*>(host_out.data + at_landed);
            const int* passes = reinterpret_cast<const int*>(host_out.data + at_passes);
            const int* blocks = reinterpret_cast<const int*>(host_out.data + at_blocks);
            const Ledger* ledgers = reinterpret_cast<const Ledger*>(host_out.data + at_ledgers);
            const Exit* exits = reinterpret_cast<const Exit*>(host_exits.data);
            std::vector<FieldWalks> walks(static_cast<std::size_t>(n_cells));
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = 0; c < n_cells; ++c) {
                FieldWalks& w = walks[static_cast<std::size_t>(c)];
                const int e0 = entry_first[static_cast<std::size_t>(c)],
                          e1 = entry_first[static_cast<std::size_t>(c) + 1];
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
                    const V3 x = landed[li];
                    w.landed_after[static_cast<std::size_t>(li - l0)] = {x.x, x.y, x.z};
                }
                w.passes_after.assign(passes + l0, passes + l1);
                w.blocks_after.assign(blocks + l0, blocks + l1);
                w.absorbed.resize(n);
                w.cut.resize(n);
                w.lost.resize(n);
                w.unresolved.resize(n);
                w.answers.resize(n);
                w.events.resize(n);
                w.draws.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const Ledger& L = ledgers[static_cast<std::size_t>(e0) + i];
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
            // written once; an earlier launch's exits of an in-entry walked again are left out).
            const long n_made = static_cast<long>(made);
#pragma omp parallel for schedule(static)
            for (long k = 0; k < n_made; ++k) {
                const Exit& x = exits[k];
                if (x.launch != launch_of[static_cast<std::size_t>(x.entry)]) {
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
                times->device += alloc_ms + run_ms;
                times->allocate += alloc_ms;
                times->unpack += unpack_ms;
                times->download += download.elapsed();
                for (const FieldWalks& fw : walks) {
                    times->exits += static_cast<long>(fw.exits.size());
                }
            }
            return walks;
        }

        void walk_cells(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts, DeviceWalkTimes* times,
                        const std::function<void(WalkedRun&)>& then, DeviceWalker walker) {
            walk_run(jobs, counts, times, then, walker);
        }

    }  // namespace device_walk

    std::vector<FieldWalks> device_walks(const std::vector<DeviceWalkCell>& jobs, const FieldBuildCounts& counts,
                                         DeviceWalkTimes* times, DeviceWalker walker) {
        std::vector<FieldWalks> walks;
        dw::walk_cells(jobs, counts, times, [&](dw::WalkedRun& w) { walks = dw::download_walks(w, times); }, walker);
        return walks;
    }

}  // namespace bolt
