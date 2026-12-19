// The host's side of the empty space's table on the device (device_table.hpp): the interface as flat arrays, the
// batches of out-entries with their buffers, and the table put together from the batches' entries.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "../device_memory.hpp"
#include "bolt/backend/empty/reach.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "bolt/unified/ray_share.hpp"
#include "table_arrays.hpp"

namespace bolt {

    namespace {

        using namespace device_table;
        using device_walk::check;
        using device_walk::Clock;
        using device_walk::ms_since;
        using device_walk::PoolBlock;

        // The buffers of a batch, in elements; a batch that outgrows one is made again with half its out-entries.
        constexpr int NODE_ROOM = 1 << 22, LEAF_ROOM = 1 << 22, HANDED_ROOM = 1 << 18, SLOT_ROOM = 1 << 22,
                      ENTRY_ROOM = 3 << 20, CLASS_ROOM = 1 << 22;
        // Those of a chunk of nodes, whose landings are made together; a chunk that outgrows one is made again with
        // half its nodes.
        constexpr int CHUNK_ROOM = 1 << 18, RECEIVER_ROOM = 3 << 20, DONE_ROOM = 1 << 21, VERTEX_ROOM = 3 << 22,
                      PAIR_ROOM = 3 << 21, WEIGHT_SQUARES = 1 << 24;
        // The first batch's out-entries, and the share of a buffer the next batch is sized to fill.
        constexpr int FIRST_COLUMNS = 1 << 14;
        constexpr Real FILL = 0.6;

        V2 flat(Vec2 v) {
            return {v.x, v.y};
        }
        V3 flat(Vec3 v) {
            return {v.x, v.y, v.z};
        }

        [[noreturn]] void refuse(const std::string& what) {
            throw std::runtime_error("table_on_device: " + what);
        }

        // The interface as the kernels read it.
        struct Flat {
            std::vector<Face> faces;
            std::vector<Cell> regions;
            std::vector<Piece> pieces;
            std::vector<Loop> polygons;
            std::vector<V2> vertices;
            std::vector<Edge> edges;
            std::vector<int> grid_first, grid_piece;
            std::vector<Sender> senders;
            std::vector<Column> columns;
            std::vector<int> column_entry;
            std::vector<Box3> boxes;
            std::vector<int> coarse_first, fine_first;
        };

        void flatten_faces(const Interface& itf, Flat& out) {
            int most_K = 0;
            for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
                const bolt::Region& r = itf.regions[static_cast<std::size_t>(c)];
                const int K = itf.K_of(c);
                most_K = std::max(most_K, K);
                if (K * K > SQUARE_ROOM) {
                    refuse("more direction squares a face than the kernels hold");
                }
                Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
                const int first = static_cast<int>(out.faces.size());
                for (int f = 0; f < r.face_count(); ++f) {
                    const RegionFace rf = r.face(f);
                    const Frame frame = r.frame(f);
                    const bolt::Region::Plane plane = r.plane(f);
                    const int fi = itf.face_index(c, f);
                    Face g{};
                    g.origin = flat(rf.origin);
                    g.eu = flat(rf.eu);
                    g.ev = flat(rf.ev);
                    g.normal = flat(rf.normal);
                    g.t1 = flat(frame.t1);
                    g.t2 = flat(frame.t2);
                    g.m = flat(frame.m);
                    g.plane_normal = flat(plane.normal);
                    g.plane_point = flat(plane.point);
                    std::vector<Vec3> corners;
                    if (r.is_box()) {
                        for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                            corners.push_back(rf.point(st));
                        }
                    } else {
                        corners = r.polygon(f);
                    }
                    if (corners.size() > static_cast<std::size_t>(FACE_ROOM)) {
                        refuse("more vertices a face than the kernels hold");
                    }
                    g.vertices = static_cast<int>(corners.size());
                    for (std::size_t k = 0; k < corners.size(); ++k) {
                        g.vertex[k] = flat(corners[k]);
                    }
                    for (const Vec3 p : r.polygon(f)) {
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                    g.region = c;
                    g.nu = itf.face_nu[static_cast<std::size_t>(fi)];
                    g.nv = itf.face_nv[static_cast<std::size_t>(fi)];
                    g.grid = static_cast<int>(out.grid_first.size());
                    for (const std::vector<int>& cell : itf.grid[static_cast<std::size_t>(fi)]) {
                        out.grid_first.push_back(static_cast<int>(out.grid_piece.size()));
                        out.grid_piece.insert(out.grid_piece.end(), cell.begin(), cell.end());
                    }
                    out.faces.push_back(g);
                }
                const Real w = numerics().receiver_tree_pad * std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
                out.regions.push_back({flat(lo - Vec3{w, w, w}), flat(hi + Vec3{w, w, w}), first, r.face_count(), K});
            }
            out.grid_first.push_back(static_cast<int>(out.grid_piece.size()));
            // The squares' boxes of directions, by the counts that occur.
            out.coarse_first.assign(static_cast<std::size_t>(most_K) + 1, -1);
            out.fine_first = out.coarse_first;
            for (const Cell& r : out.regions) {
                const std::size_t k = static_cast<std::size_t>(r.K);
                if (out.coarse_first[k] >= 0) {
                    continue;
                }
                for (const auto& [first, count] :
                     {std::pair<int*, int>{&out.coarse_first[k], r.K}, {&out.fine_first[k], PARTS * r.K}}) {
                    *first = static_cast<int>(out.boxes.size());
                    for (int q = 0; q < count * count; ++q) {
                        const VectorBox b = square_directions_box(count, q);
                        out.boxes.push_back({flat(b.lo), flat(b.hi)});
                    }
                }
            }
        }

        // The edges whose sums over x are the polygons' (table_land.cu, add_edges): the upright ones have none, those
        // two polygons share cancel, level ones as far as they lie on each other.
        std::vector<Edge> outline(const std::vector<bolt::Polygon>& polygons) {
            std::vector<Edge> sloped, out;
            struct Step {
                Real y, x, turn;
            };
            std::vector<Step> level;
            for (const bolt::Polygon& poly : polygons) {
                for (std::size_t i = 0; i < poly.size(); ++i) {
                    const Vec2 a = poly[i], b = poly[(i + 1) % poly.size()];
                    if (a.x == b.x) {
                        continue;
                    }
                    const bool right = a.x < b.x;
                    const Vec2 l = right ? a : b, r = right ? b : a;
                    const Real turn = right ? 1.0 : -1.0;
                    if (l.y == r.y) {
                        level.push_back({l.y, l.x, turn});
                        level.push_back({l.y, r.x, -turn});
                    } else {
                        sloped.push_back({flat(l), r.x, r.y - l.y, Real(1.0) / (r.x - l.x), turn});
                    }
                }
            }
            const auto place = [](const Edge& e) { return std::tie(e.left.x, e.left.y, e.right, e.rise); };
            std::sort(sloped.begin(), sloped.end(), [&](const Edge& a, const Edge& b) { return place(a) < place(b); });
            for (std::size_t i = 0; i < sloped.size();) {
                Edge e = sloped[i];
                for (++i; i < sloped.size() && place(sloped[i]) == place(e); ++i) {
                    e.turn += sloped[i].turn;
                }
                if (e.turn != 0.0) {
                    out.push_back(e);
                }
            }
            std::sort(level.begin(), level.end(),
                      [](const Step& a, const Step& b) { return std::tie(a.y, a.x) < std::tie(b.y, b.x); });
            Real turn = 0.0, from = 0.0;
            for (std::size_t i = 0; i < level.size();) {
                const Step at = level[i];
                Real next = turn;
                for (; i < level.size() && level[i].y == at.y && level[i].x == at.x; ++i) {
                    next += level[i].turn;
                }
                if (next != turn) {
                    if (turn != 0.0) {
                        out.push_back({{from, at.y}, at.x, 0.0, Real(1.0) / (at.x - from), turn});
                    }
                    turn = next;
                    from = at.x;
                }
            }
            return out;
        }

        void flatten_pieces(const Interface& itf, Flat& out) {
            const int count = static_cast<int>(itf.pieces.size());
            out.pieces.resize(static_cast<std::size_t>(count));
            for (int p = 0; p < count; ++p) {
                const PositionPiece& q = itf.pieces[static_cast<std::size_t>(p)];
                Piece& g = out.pieces[static_cast<std::size_t>(p)];
                g.polygon = static_cast<int>(out.polygons.size());
                g.polygons = static_cast<int>(q.polygons.size());
                g.shared = itf.parts[static_cast<std::size_t>(q.part)].shared ? 1 : 0;
                for (const bolt::Polygon& poly : q.polygons) {
                    if (!g.shared && poly.size() > static_cast<std::size_t>(FRAGMENT_ROOM)) {
                        refuse("more vertices a piece's polygon than the kernels hold");
                    }
                    out.polygons.push_back(
                        {area(poly), static_cast<int>(out.vertices.size()), static_cast<int>(poly.size())});
                    for (const Vec2 v : poly) {
                        out.vertices.push_back(flat(v));
                    }
                }
                if (!g.shared) {
                    const int K = itf.K_of(q.cell);
                    for (int k = 0; k < K * K; ++k) {
                        out.columns.push_back({static_cast<int>(out.senders.size()), k});
                        out.column_entry.push_back(itf.entry(p, SIDE_OUT, k));
                    }
                    out.senders.push_back({});
                    out.senders.back().piece = p;
                }
            }
            std::vector<std::vector<Edge>> outlines(static_cast<std::size_t>(count));
#pragma omp parallel for schedule(static)
            for (int p = 0; p < count; ++p) {
                const PositionPiece& q = itf.pieces[static_cast<std::size_t>(p)];
                Piece& g = out.pieces[static_cast<std::size_t>(p)];
                Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
                // The area centroid, the origin of the moments (table.cpp's polygon_area_centroid).
                Vec2 at{0.0, 0.0};
                Real weight = 0.0;
                for (const bolt::Polygon& poly : q.polygons) {
                    Real twice = 0.0;
                    Vec2 m{0.0, 0.0};
                    for (std::size_t i = 0; i < poly.size(); ++i) {
                        const Vec2 u = poly[i], v = poly[(i + 1) % poly.size()];
                        const Real cr = cross(u, v);
                        twice += cr;
                        m = m + cr * (u + v);
                        lo = {std::min(lo.x, u.x), std::min(lo.y, u.y)};
                        hi = {std::max(hi.x, u.x), std::max(hi.y, u.y)};
                    }
                    if (twice != 0.0) {
                        const Real a = std::abs(0.5 * twice);
                        at = at + a * ((1.0 / (3.0 * twice)) * m);
                        weight += a;
                    }
                }
                at = weight > 0.0 ? (1.0 / weight) * at : q.polygons[0][0];
                g.lo = flat(lo);
                g.hi = flat(hi);
                g.centroid = flat(at);
                g.median = g.shared ? V2{0.0, 0.0} : flat(piece_medians(q.polygons));
                g.area = q.area;
                g.polygon_area = area(q.polygons);
                g.entry = itf.entry(p, SIDE_IN, 0);
                g.face = itf.face_index(q.cell, q.face);
                if (!g.shared) {
                    outlines[static_cast<std::size_t>(p)] = outline(q.polygons);
                }
            }
            for (int p = 0; p < count; ++p) {
                const std::vector<Edge>& edges = outlines[static_cast<std::size_t>(p)];
                out.pieces[static_cast<std::size_t>(p)].edge = static_cast<int>(out.edges.size());
                out.pieces[static_cast<std::size_t>(p)].edges = static_cast<int>(edges.size());
                out.edges.insert(out.edges.end(), edges.begin(), edges.end());
            }
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < out.senders.size(); ++i) {
                Sender& s = out.senders[i];
                const PositionPiece& q = itf.pieces[static_cast<std::size_t>(s.piece)];
                const Frame frame = itf.regions[static_cast<std::size_t>(q.cell)].frame(q.face);
                const PlaneCoords plane = itf.plane(q.cell, q.face);
                const Vec3 first = plane.point(q.polygons[0][0]);
                Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
                for (const bolt::Polygon& poly : q.polygons) {
                    for (const Vec2 v : poly) {
                        const Vec3 x = plane.point(v);
                        const Vec3 l{dot(x, frame.t1), dot(x, frame.t2), dot(x, frame.m)};
                        lo = {std::min(lo.x, l.x), std::min(lo.y, l.y), std::min(lo.z, l.z)};
                        hi = {std::max(hi.x, l.x), std::max(hi.y, l.y), std::max(hi.z, l.z)};
                        s.extent = std::max(s.extent, length(x - first));
                    }
                }
                s.box = {flat(lo), flat(hi)};
            }
        }

        // Memory of the device that the table holds, counted.
        struct Device {
            cudaStream_t stream = nullptr;
            long long bytes = 0, most = 0;
            Device() { check(cudaStreamCreate(&stream), "cudaStreamCreate"); }
            Device(const Device&) = delete;
            Device& operator=(const Device&) = delete;
            ~Device() { cudaStreamDestroy(stream); }
            void wait() const { check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
        };
        template <class T> struct Array {
            Device& device;
            PoolBlock block;
            explicit Array(Device& d) : device(d), block(d.stream) {}
            ~Array() { device.bytes -= static_cast<long long>(block.size); }
            T* make(std::size_t count) {
                device.bytes -= static_cast<long long>(block.size);
                block.allocate(count * sizeof(T));
                device.bytes += static_cast<long long>(block.size);
                device.most = std::max(device.most, device.bytes);
                return get();
            }
            T* upload(const std::vector<T>& from) {
                make(from.size());
                if (!from.empty()) {
                    check(cudaMemcpyAsync(block.data, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice,
                                          device.stream),
                          "the table's inputs up");
                }
                return get();
            }
            void release() {
                device.bytes -= static_cast<long long>(block.size);
                block.release();
            }
            T* get() const { return reinterpret_cast<T*>(block.data); }
        };

        template <class T> void download(Device& d, T* to, const T* from, std::size_t count) {
            if (count > 0) {
                check(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyDeviceToHost, d.stream),
                      "the table's entries down");
            }
        }

        // Values of the table in one block: the rows, the columns, the shares, the moments.
        struct EntryBlock {
            Array<char> bytes;
            std::size_t count;
            EntryBlock(Device& d, std::size_t n) : bytes(d), count(n) { bytes.make(n * ENTRY_BYTES); }
            Entries arrays() const {
                int* rows = reinterpret_cast<int*>(bytes.get());
                Real* vals = reinterpret_cast<Real*>(rows + 2 * count);
                return {rows, rows + count, vals, vals + count};
            }
        };

        void on_device(Device& d, void* to, const void* from, std::size_t bytes) {
            check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, d.stream), "the table's parts together");
        }

    }  // namespace

    struct DeviceTable::Held {
        Device device;
        int s = 1;
        Real c = 0.0;
        std::size_t entries = 0;
        EmptyTable::Counts counts;
        // None for an interface with no out-entry on an exposed part.
        std::unique_ptr<EntryBlock> values;
        Array<Real> by_entry{device};

        ByEntry arrays() const {
            Real* at = by_entry.get();
            return {at, at + entries, at + 2 * entries, at + 3 * entries, at + 4 * entries, at + 8 * entries};
        }
    };
    DeviceTable::DeviceTable(std::unique_ptr<Held> held) : held_(std::move(held)) {
    }
    DeviceTable::DeviceTable(DeviceTable&&) noexcept = default;
    DeviceTable& DeviceTable::operator=(DeviceTable&&) noexcept = default;
    DeviceTable::~DeviceTable() = default;

    EmptyTable DeviceTable::host() const {
        Device& d = held_->device;
        EmptyTable t;
        t.s = held_->s;
        t.c = held_->c;
        t.counts = held_->counts;
        const std::size_t ne = held_->entries, n = held_->values ? held_->values->count : 0;
        // The moments are over half of it: their memory is made beside the rest's.
        std::thread moments([&]() { t.M.resize(n); });
        t.G.rows.resize(n);
        t.G.cols.resize(n);
        t.G.vals.resize(n);
        for (std::vector<Real>* v : {&t.sink, &t.lost, &t.spread, &t.distance}) {
            v->assign(ne, 0.0);
        }
        t.sink_moment.assign(ne, std::array<Real, 4>{});
        t.lost_moment.assign(ne, std::array<Real, 4>{});
        moments.join();
        if (held_->values) {
            const Entries e = held_->values->arrays();
            download(d, t.G.rows.data(), e.rows, n);
            download(d, t.G.cols.data(), e.cols, n);
            download(d, t.G.vals.data(), e.vals, n);
            download(d, reinterpret_cast<Real*>(t.M.data()), e.moments, 4 * n);
            const ByEntry b = held_->arrays();
            download(d, t.sink.data(), b.sink, ne);
            download(d, t.lost.data(), b.lost, ne);
            download(d, t.spread.data(), b.spread, ne);
            download(d, t.distance.data(), b.distance, ne);
            download(d, reinterpret_cast<Real*>(t.sink_moment.data()), b.sink_moment, 4 * ne);
            download(d, reinterpret_cast<Real*>(t.lost_moment.data()), b.lost_moment, 4 * ne);
            d.wait();
        }
        return t;
    }

    DeviceTable table_on_device(const Interface& itf, int s, Real c, DeviceTableTimes* times) {
        if (s < 1) {
            throw std::invalid_argument("table_on_device: s must be at least 1");
        }
        if (!(c >= 0.0)) {
            throw std::invalid_argument("table_on_device: c must not be negative");
        }
        static_assert(sizeof(Real) == sizeof(0.0F), "the device's table is built in single precision");
        const auto start = Clock::now();
        DeviceTableTimes tm;
        auto t0 = Clock::now();
        Flat flat_itf;
        flatten_faces(itf, flat_itf);
        flatten_pieces(itf, flat_itf);
        const int columns = static_cast<int>(flat_itf.columns.size());
        tm.flatten = ms_since(t0);

        auto held = std::make_unique<DeviceTable::Held>();
        held->s = s;
        held->c = c;
        held->entries = static_cast<std::size_t>(itf.entry_count());
        if (columns == 0) {
            if (times) {
                *times = tm;
            }
            return DeviceTable(std::move(held));
        }

        t0 = Clock::now();
        device_walk::kept_pool();
        Device& dev = held->device;
        Array<Face> faces(dev);
        Array<Cell> regions(dev);
        Array<Piece> pieces(dev);
        Array<Loop> polygons(dev);
        Array<V2> vertices(dev);
        Array<Edge> edges(dev);
        Array<int> grid_first(dev), coarse_first(dev), fine_first(dev);
        Array<GridPiece> grid_pieces(dev);
        Array<Sender> senders(dev);
        Array<Column> column_list(dev);
        Array<int> column_entry(dev);
        Array<Box3> boxes(dev);
        TableScene sc{};
        sc.faces = faces.upload(flat_itf.faces);
        sc.regions = regions.upload(flat_itf.regions);
        sc.pieces = pieces.upload(flat_itf.pieces);
        sc.polygons = polygons.upload(flat_itf.polygons);
        sc.vertices = vertices.upload(flat_itf.vertices);
        sc.edges = edges.upload(flat_itf.edges);
        sc.grid_first = grid_first.upload(flat_itf.grid_first);
        std::vector<GridPiece> in_grid(flat_itf.grid_piece.size());
        for (std::size_t i = 0; i < in_grid.size(); ++i) {
            const int p = flat_itf.grid_piece[i];
            const Piece& piece = flat_itf.pieces[static_cast<std::size_t>(p)];
            in_grid[i] = {piece.lo, piece.hi, p, piece.edges};
        }
        sc.grid_pieces = grid_pieces.upload(in_grid);
        sc.senders = senders.upload(flat_itf.senders);
        sc.columns = column_list.upload(flat_itf.columns);
        column_entry.upload(flat_itf.column_entry);
        sc.boxes = boxes.upload(flat_itf.boxes);
        sc.coarse_first = coarse_first.upload(flat_itf.coarse_first);
        sc.fine_first = fine_first.upload(flat_itf.fine_first);
        sc.face_count = static_cast<int>(flat_itf.faces.size());
        sc.column_count = columns;
        if (sc.face_count > MEET_ROOM) {
            refuse("more faces than the kernels hold");
        }
        sc.words = (sc.face_count + 31) / 32;
        sc.s = s;
        sc.c = c;
        const Numerics& num = numerics();
        sc.channel_pad = num.channel_pad;
        sc.plane_reach = num.strata_plane_reach;
        sc.count_tie = num.strata_count_tie;
        sc.vertex_merge = num.polygon_vertex_merge;
        sc.sliver = num.landing_fragment_sliver;
        sc.touch = num.landing_touch_overlap;
        sc.square_boundary = num.square_boundary;
        sc.entry_settle = num.entry_settle;
        dev.wait();
        tm.upload = ms_since(t0);

        t0 = Clock::now();
        Array<int> meet_first(dev), region_first(dev), meet_face(dev), region_of(dev), region_meet(dev);
        std::vector<int> meets(static_cast<std::size_t>(columns) + 1);
        {
            Array<unsigned int> masks(dev);
            Array<int> face_counts(dev), region_counts(dev);
            const std::size_t n = static_cast<std::size_t>(columns) + 1;
            masks.make(static_cast<std::size_t>(columns) * 2 * static_cast<std::size_t>(sc.words));
            face_counts.make(n);
            region_counts.make(n);
            for (int* counts : {face_counts.get(), region_counts.get()}) {
                check(cudaMemsetAsync(counts, 0, n * sizeof(int), dev.stream), "the counts emptied");
            }
            mark_faces(sc, masks.get(), face_counts.get(), region_counts.get(), dev.stream);
            sc.meet_first = meet_first.make(n);
            sc.region_first = region_first.make(n);
            running_sums(face_counts.get(), sc.meet_first, columns + 1, dev.stream);
            running_sums(region_counts.get(), sc.region_first, columns + 1, dev.stream);
            int region_total = 0;
            download(dev, meets.data(), sc.meet_first, n);
            download(dev, &region_total, sc.region_first + columns, 1);
            dev.wait();
            sc.meet_face = meet_face.make(static_cast<std::size_t>(meets.back()));
            sc.region_of = region_of.make(static_cast<std::size_t>(region_total));
            sc.region_meet = region_meet.make(static_cast<std::size_t>(region_total));
            list_faces(sc, masks.get(), dev.stream);
            dev.wait();
        }
        tm.reach = ms_since(t0);

        // The batches' buffers.
        Array<Node> nodes(dev), next(dev);
        Array<Leaf> leaves(dev);
        Array<int> at(dev), at_alt(dev), weighed(dev);
        Array<Handed> handed(dev);
        Array<int> ready(dev);
        Array<Slot> slots(dev);
        Array<ColumnSums> sums(dev);
        Array<Real> classes(dev);
        Array<NodeInfo> info(dev);
        Array<Receiver> receivers(dev);
        Array<ReceiverBox> receiver_boxes(dev);
        Array<ReceiverPlane> receiver_planes(dev);
        Array<Done> done(dev);
        Array<V2> fragment_vertices(dev), there(dev);
        Array<Real> weights(dev);
        Array<unsigned long long> hits(dev);
        Array<Pair> pairs(dev);
        Array<Counters> counters(dev);
        Array<unsigned long long> keys(dev), keys_alt(dev);
        Array<char> scratch(dev);
        Batch b{};
        b.nodes = nodes.make(NODE_ROOM);
        b.next = next.make(NODE_ROOM);
        b.leaves = leaves.make(LEAF_ROOM);
        b.handed = handed.make(HANDED_ROOM);
        b.ready = ready.make(HANDED_ROOM);
        check(cudaMemsetAsync(b.ready, 0, HANDED_ROOM * sizeof(int), dev.stream), "the places emptied");
        b.slots = slots.make(SLOT_ROOM);
        b.classes = classes.make(static_cast<std::size_t>(CLASS_ROOM) * 4);
        b.count = counters.make(1);
        b.node_room = NODE_ROOM;
        b.leaf_room = LEAF_ROOM;
        b.handed_room = HANDED_ROOM;
        b.slot_mask = SLOT_ROOM - 1;
        b.info = info.make(CHUNK_ROOM);
        b.receivers = receivers.make(RECEIVER_ROOM);
        b.boxes = receiver_boxes.make(RECEIVER_ROOM);
        b.planes = receiver_planes.make(RECEIVER_ROOM);
        b.done = done.make(DONE_ROOM);
        b.vertices = fragment_vertices.make(VERTEX_ROOM);
        b.there = there.make(VERTEX_ROOM);
        b.pairs = pairs.make(PAIR_ROOM);
        b.square_count = 0;
        for (const Cell& cell : flat_itf.regions) {
            b.square_count = std::max(b.square_count, cell.K * cell.K);
        }
        b.weight_room = WEIGHT_SQUARES / b.square_count;
        b.weighed = weighed.make(static_cast<std::size_t>(b.weight_room) * 2);
        b.weights =
            weights.make(static_cast<std::size_t>(b.weight_room) * 3 * static_cast<std::size_t>(b.square_count));
        b.hits = hits.make(static_cast<std::size_t>(b.weight_room));
        b.receiver_room = RECEIVER_ROOM;
        b.done_room = DONE_ROOM;
        b.vertex_room = VERTEX_ROOM;
        b.pair_room = PAIR_ROOM;
        b.sums = sums.make(static_cast<std::size_t>(columns));
        keys.make(ENTRY_ROOM);
        keys_alt.make(ENTRY_ROOM);
        at.make(ENTRY_ROOM);
        at_alt.make(ENTRY_ROOM);
        const std::size_t scratch_bytes = sort_bytes(ENTRY_ROOM);
        scratch.make(scratch_bytes);

        held->by_entry.make(held->entries * BY_ENTRY_REALS);
        check(cudaMemsetAsync(held->by_entry.get(), 0, held->entries * BY_ENTRY_REALS * sizeof(Real), dev.stream),
              "the table's numbers by entry emptied");

        Counters seen{};
        const auto read = [&]() {
            download(dev, &seen, b.count, 1);
            dev.wait();
            if (seen.refused != 0) {
                refuse("more vertices a fragment, or receivers a node, than the kernels hold");
            }
        };
        const auto empty = [&](int* counter) {
            check(cudaMemsetAsync(counter, 0, sizeof(int), dev.stream), "a count emptied");
        };
        // The landings of the nodes [b.first, b.first + b.chunk); false when the chunk outgrew a list, with nothing of
        // it added to the sums.
        const auto land_chunk = [&]() {
            check(cudaMemsetAsync(&b.count->receivers, 0, sizeof(Counters) - offsetof(Counters, receivers), dev.stream),
                  "a chunk's counts emptied");
            list_receivers(sc, b, dev.stream);
            ++b.number;
            split_fragments(sc, b, b.chunk, dev.stream);
            read();
            tm.launches += 2;
            tm.handed_on += seen.handed + seen.broad;
            // The fragments from both ends of their list must not have met.
            if (seen.full != 0 || seen.handed > HANDED_ROOM - seen.broad) {
                return false;
            }
            if (seen.broad > 0) {
                const int broad = seen.broad;
                for (int* counter : {&b.count->handed, &b.count->taken, &b.count->claimed, &b.count->finished}) {
                    empty(counter);
                }
                ++b.number;
                split_broad(sc, b, broad, dev.stream);
                read();
                ++tm.launches;
                tm.handed_on += seen.handed;
                if (seen.full != 0 || seen.handed > HANDED_ROOM - broad) {
                    return false;
                }
            }
            if (seen.done == 0) {
                return true;
            }
            carry_fragments(sc, b, seen.done, dev.stream);
            read();
            ++tm.launches;
            // The pairs from both ends of their list must not have met.
            if (seen.full != 0 || seen.pairs > PAIR_ROOM - seen.long_pairs) {
                return false;
            }
            if (seen.pairs + seen.long_pairs > 0) {
                weigh_squares(sc, b, seen.weights, dev.stream);
                add_overlaps(sc, b, seen.pairs, seen.long_pairs, dev.stream);
            }
            add_landings(sc, b, seen.done, dev.stream);
            read();
            tm.launches += 3;
            tm.fragments += seen.done;
            tm.pairs += seen.pairs + seen.long_pairs;
            return true;
        };
        std::vector<std::unique_ptr<EntryBlock>> parts;
        int chunk = CHUNK_ROOM;
        int size = FIRST_COLUMNS;
        for (int column = 0; column < columns;) {
            size = std::max(1, std::min(size, columns - column));
            // The batch's classes: the faces its out-entries meet, and the sink of each.
            while (size > 1 &&
                   meets[static_cast<std::size_t>(column + size)] - meets[static_cast<std::size_t>(column)] + size >
                       CLASS_ROOM) {
                size /= 2;
            }
            b.column = column;
            b.columns = size;
            b.class_count =
                meets[static_cast<std::size_t>(column + size)] - meets[static_cast<std::size_t>(column)] + size;
            if (b.class_count > CLASS_ROOM) {
                refuse("more faces an out-entry can meet than the kernels hold");
            }
            ++tm.batches;
            t0 = Clock::now();
            check(cudaMemsetAsync(b.count, 0, sizeof(Counters), dev.stream), "the counts emptied");
            first_nodes(sc, b, dev.stream);
            read();
            int most_nodes = seen.nodes;
            while (seen.nodes > 0 && seen.full == 0) {
                std::swap(b.nodes, b.next);
                const int n = seen.nodes;
                empty(&b.count->nodes);
                divide_nodes(sc, b, n, dev.stream);
                read();
                most_nodes = std::max(most_nodes, seen.nodes);
            }
            tm.nodes += ms_since(t0);
            const int made = std::min(seen.leaves, LEAF_ROOM);
            if (seen.full == 0) {
                t0 = Clock::now();
                clear_sums(b, dev.stream);
                for (int first = 0; first < made && seen.full == 0;) {
                    b.first = first;
                    b.chunk = std::min(chunk, made - first);
                    if (land_chunk()) {
                        first += b.chunk;
                        // A list at most half full: the next chunk may be larger.
                        if (seen.done < DONE_ROOM / 2 && seen.pairs + seen.long_pairs < PAIR_ROOM / 2 &&
                            seen.weights < b.weight_room / 2) {
                            chunk = std::min(CHUNK_ROOM, chunk + chunk / 4 + 1);
                        }
                        continue;
                    }
                    if ((seen.full & FULL_SLOTS) != 0) {
                        break;
                    }
                    if (b.chunk == 1) {
                        refuse("more fragments a node than the lists hold");
                    }
                    ++tm.halved;
                    chunk = b.chunk / 2;
                    empty(&b.count->full);
                    seen.full = 0;
                }
                tm.land += ms_since(t0);
            }
            if (seen.full == 0 && seen.used > ENTRY_ROOM) {
                seen.full = FULL_SLOTS;
            }
            if (seen.full != 0) {
                ++tm.outgrown;
                if (size == 1) {
                    refuse("more nodes, fragments or entries an out-entry than the buffers hold");
                }
                size /= 2;
                continue;
            }
            tm.leaves += made;
            t0 = Clock::now();
            if (seen.used > 0) {
                parts.push_back(std::make_unique<EntryBlock>(dev, static_cast<std::size_t>(seen.used)));
                sort_entries(b, seen.used, keys.get(), keys_alt.get(), at.get(), at_alt.get(), scratch.get(),
                             scratch_bytes, column_entry.get(), parts.back()->arrays(), dev.stream);
            }
            finish_columns(sc, b, column_entry.get(), held->arrays(), dev.stream);
            tm.sums += ms_since(t0);
            const Real used = std::max({static_cast<Real>(most_nodes) / NODE_ROOM, static_cast<Real>(made) / LEAF_ROOM,
                                        static_cast<Real>(seen.used) / ENTRY_ROOM, Real(1e-6)});
            column += size;
            size = static_cast<int>(static_cast<Real>(size) * std::min(Real(4.0), FILL / used));
        }

        t0 = Clock::now();
        // The largest buffers given back before the parts are put together.
        for (Array<Node>* a : {&nodes, &next}) {
            a->release();
        }
        leaves.release();
        slots.release();
        receivers.release();
        done.release();
        fragment_vertices.release();
        there.release();
        weights.release();
        std::size_t total = 0;
        for (const auto& p : parts) {
            total += p->count;
        }
        if (parts.size() == 1) {
            held->values = std::move(parts.front());
        } else {
            held->values = std::make_unique<EntryBlock>(dev, total);
            const Entries to = held->values->arrays();
            std::size_t base = 0;
            for (auto& p : parts) {
                const Entries from = p->arrays();
                const std::size_t n = p->count;
                on_device(dev, to.rows + base, from.rows, n * sizeof(int));
                on_device(dev, to.cols + base, from.cols, n * sizeof(int));
                on_device(dev, to.vals + base, from.vals, n * sizeof(Real));
                on_device(dev, to.moments + 4 * base, from.moments, 4 * n * sizeof(Real));
                base += n;
            }
        }
        dev.wait();
        tm.sums += ms_since(t0);
        held->counts.directions = static_cast<long>(tm.leaves);
        held->counts.values = static_cast<long>(total);
        tm.device_bytes = dev.most;
        tm.total = ms_since(start);
        held->counts.loop_seconds = tm.total / 1000;
        if (times) {
            *times = tm;
        }
        return DeviceTable(std::move(held));
    }

}  // namespace bolt
