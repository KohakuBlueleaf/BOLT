#include "formula_tau.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <omp.h>
#include <unordered_map>

#include "formula_geometry.hpp"
#include "formula_law.hpp"
#include "formula_phase.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // A hit nearer than this along a line that starts on a surface is that surface itself.
            constexpr Real SELF_HIT = 1e-9;
            // The shifts of the lattices: a fixed irrational part of a cell, so that no line runs
            // along an edge or a corner of the content or of a square (a null set that rounding
            // would decide). Regular, not random: the same for every cell.
            constexpr Vec2 POSITION_SHIFT{0.6180339887498949, 0.4142135623730951};
            constexpr Vec2 DIRECTION_SHIFT{0.4142135623730951, 0.6180339887498949};
            // The balance of the tables is done when every row sum is within this of its exact
            // measure; or when a sweep moves no factor by more than the solve's own stop
            // (numerics().solve_stop), the residual then being the answer; or when the residual's own
            // decrease says so (gaining less than BALANCE_GAIN while the sweeps double: flat; not below
            // where it began: no solution): no count of sweeps ends them. The cells
            // that ended each way are in the ledger and printed with the balance.
            constexpr Real BALANCE_TOLERANCE = 1e-12;
            // The first checkpoint of the balance's sweeps (then every doubling of them).
            constexpr int BALANCE_FIRST_CHECK = 16;
            // What the balance is worth: the raw rows are off their targets by the lattice's count
            // error, of order 1 (relative); the sweeps are continued while doubling them gains more
            // than this in the residual. A scaling whose support has no total support converges only
            // sub-geometrically (the residual like 1/k while the factors grow without bound: the
            // residual halves per doubling of the sweeps, at a cost that doubles), and one at a gauge
            // does not change at all: both end here, with the residual reported.
            constexpr Real BALANCE_GAIN = 1e-4;
            // A flat residual above this (ten times the gain's order) is not the end of a sub-geometric
            // tail but a scaling with no solution.
            constexpr Real BALANCE_STUCK = 10.0 * BALANCE_GAIN;

            struct Position2 {
                Vec2 st;
                Real weight = 0.0;
            };

            int lattice_side(Real share, int l_p) {
                const Real count = std::max<Real>(1.0, std::round(static_cast<Real>(l_p) * l_p * share));
                return std::max(1, static_cast<int>(std::ceil(std::sqrt(count))));
            }

            // The lattice of a piece of a face: each polygon fanned into triangles, each triangle
            // its own lattice by the area-preserving map, its count in proportion to its share of
            // the piece's area and never less than one.
            std::vector<Position2> piece_positions(const ConvexSet& polygons, const FaceGeometry& face,
                                                   int l_p) {
                Real total = 0.0;
                for (const Polygon& poly : polygons) {
                    total += area(poly);
                }
                std::vector<Position2> out;
                for (const Polygon& poly : polygons) {
                    for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                        const Real at = 0.5 * std::abs(cross(poly[i] - poly[0], poly[i + 1] - poly[0]));
                        if (!(at > 0.0)) {
                            continue;
                        }
                        const int a = lattice_side(at / total, l_p);
                        for (int v = 0; v < a; ++v) {
                            for (int u = 0; u < a; ++u) {
                                out.push_back(
                                    {triangle_map(poly[0], poly[i], poly[i + 1],
                                                  (u + POSITION_SHIFT.x) / a, (v + POSITION_SHIFT.y) / a),
                                     at * face.scale() / (static_cast<Real>(a) * a)});
                            }
                        }
                    }
                }
                return out;
            }

            // A state at the end of a segment: of the source side an in-entry, a leaving state
            // or the sink; of the destination side an arriving state, an out-entry or the sink.
            struct End {
                enum class Kind { IN, LEAVE, ARRIVE, OUT, SINK } kind = Kind::SINK;
                int index = 0;
            };

            struct Triple {
                int source, destination;
                Real weight;
                Moment mom;
            };

            struct SinkEntry {
                int source;
                Real weight;
                Moment mom;
            };

            // Where the two ends of a segment lie and the direction it travels from the first to
            // the second; an end that is a box (or no real state) has no place on its element.
            struct Ends {
                Vec3 pa{}, pb{}, d{};
                bool a_real = true, b_real = true;
            };

            // What one thread collects.
            struct Collector {
                std::vector<Triple> triples;
                std::vector<SinkEntry> sinks;
                std::vector<Real> arrived, arrived_x;
                std::vector<Colour> albedo;
                std::unordered_map<std::uint64_t, Colour> law, law_x;
                long lines = 0, crossings = 0, segments = 0, unplaced = 0, arrivals = 0, law_lost = 0,
                     law_draws = 0;
                // The response's mass by part (the law's weights times the arrivals' weights).
                Real mass_branches = 0.0, mass_wide = 0.0, mass_narrow = 0.0;
                // The lines that end in matter or meet no face, and the weight of the lines of a
                // state's own measure that point below the plane they start on.
                long matter_ends = 0, open_ends = 0;
                Real matter_weight = 0.0, open_weight = 0.0, below_weight = 0.0;
            };

            struct Discard : Receiver {
                void add(const Unknown&, Colour) override {}
            };

            bool in_footprint(const FaceGeometry& face, Vec2 st) {
                for (const Polygon& poly : face.footprint) {
                    if (holds_half_open(poly, st)) {
                        return true;
                    }
                }
                return false;
            }

            struct Crossing {
                Real t = 0.0;
                int piece = -1;
                bool front_first = true;
            };


            // THE SLOTS of the tables: by node (an in-entry, then a leaving state), the destinations
            // of its column, the arriving states first and then the out-entries, as they are stored;
            // `to` the node each belongs to and `rev` the slot of the same pair seen from the other end
            // (-1 where the other end has no such pair).
            struct SlotGraph {
                std::vector<int> start, to, rev;
            };

            template <class NodeOf>
            SlotGraph slot_graph(const Tau& tau, int nin, int nodes, int nA, const NodeOf& node_of) {
                SlotGraph g;
                const auto column = [&](int s) -> const Column& {
                    return s < nin ? tau.in_columns[static_cast<std::size_t>(s)]
                                   : tau.leave_columns[static_cast<std::size_t>(s - nin)];
                };
                g.start.assign(static_cast<std::size_t>(nodes) + 1, 0);
                for (int s = 0; s < nodes; ++s) {
                    const Column& col = column(s);
                    g.start[static_cast<std::size_t>(s) + 1] =
                        g.start[static_cast<std::size_t>(s)] + static_cast<int>(col.arrive.size() + col.out.size());
                }
                g.to.assign(static_cast<std::size_t>(g.start.back()), 0);
                for (int s = 0; s < nodes; ++s) {
                    const Column& col = column(s);
                    int slot = g.start[static_cast<std::size_t>(s)];
                    for (const int d : col.arrive) {
                        g.to[static_cast<std::size_t>(slot++)] = node_of(d);
                    }
                    for (const int o : col.out) {
                        g.to[static_cast<std::size_t>(slot++)] = node_of(o + nA);
                    }
                }
                std::vector<int> by_to(g.to.size());
                for (int s = 0; s < nodes; ++s) {
                    const auto first = by_to.begin() + g.start[static_cast<std::size_t>(s)];
                    const auto last = by_to.begin() + g.start[static_cast<std::size_t>(s) + 1];
                    std::iota(first, last, g.start[static_cast<std::size_t>(s)]);
                    std::sort(first, last, [&](int a, int b) { return g.to[static_cast<std::size_t>(a)] < g.to[static_cast<std::size_t>(b)]; });
                }
                g.rev.assign(g.to.size(), -1);
                for (int s = 0; s < nodes; ++s) {
                    for (int slot = g.start[static_cast<std::size_t>(s)]; slot < g.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                        const int t = g.to[static_cast<std::size_t>(slot)];
                        const auto first = by_to.begin() + g.start[static_cast<std::size_t>(t)];
                        const auto last = by_to.begin() + g.start[static_cast<std::size_t>(t) + 1];
                        const auto at = std::lower_bound(first, last, s, [&](int x, int value) {
                            return g.to[static_cast<std::size_t>(x)] < value;
                        });
                        if (at != last && g.to[static_cast<std::size_t>(*at)] == s) {
                            g.rev[static_cast<std::size_t>(slot)] = *at;
                        }
                    }
                }
                return g;
            }

            // The percentile of a sample (the sample is sorted by the call).
            Real percentile(std::vector<Real>* v, Real p) {
                if (v->empty()) {
                    return 0.0;
                }
                std::sort(v->begin(), v->end());
                return (*v)[std::min(v->size() - 1, static_cast<std::size_t>(p * static_cast<Real>(v->size())))];
            }

            // THE MEASUREMENT of the tables as they are handed out, by class of element (0 in-entries,
            // 1 surface states, 2 boxes), no element left out (an element with a target and an empty row
            // counts with a ratio of 0): `ratio` the row sum of the candidate over the element's exact
            // measure (what the sweeps began with is the raw table's; the declared components' are the
            // lines' own), the segments and the largest single weight over the measure, the geometric
            // furnace F_b = (1 / e_b) sum_a e_a P(b <- a) of the handed table P (`transfer` by slot),
            // the two directions' gap |D_ab - D_ba| / (D_ab + D_ba) of D_ab = e_a P(b <- a) over the
            // pairs, and the refused part sum |D_ab - D_ba| over the sum of e.
            std::string table_report(const SlotGraph& g, const std::vector<Real>& exact, const std::vector<Real>& ratio,
                                     const std::vector<long>& segments, const std::vector<Real>& largest,
                                     const std::vector<char>& klass, const std::vector<Real>& transfer,
                                     const std::vector<Real>& lost, long unmatched) {
                const int nodes = static_cast<int>(exact.size());
                std::vector<Real> furnace(static_cast<std::size_t>(nodes), 0.0);
                for (int a = 0; a < nodes; ++a) {
                    for (int slot = g.start[static_cast<std::size_t>(a)]; slot < g.start[static_cast<std::size_t>(a) + 1]; ++slot) {
                        furnace[static_cast<std::size_t>(g.to[static_cast<std::size_t>(slot)])] +=
                            exact[static_cast<std::size_t>(a)] * transfer[static_cast<std::size_t>(slot)];
                    }
                }
                std::ostringstream out;
                out << std::scientific << std::setprecision(3);
                static const char* const names[3] = {"in-entries", "surface states", "boxes"};
                for (int c = 0; c < 3; ++c) {
                    std::vector<Real> r, f, gaps;
                    int worst = -1, worst_f = -1, best_f = -1;
                    Real total = 0.0, refused = 0.0, own_loss = 0.0;
                    long count = 0;
                    for (int a = 0; a < nodes; ++a) {
                        if (klass[static_cast<std::size_t>(a)] != c || !(exact[static_cast<std::size_t>(a)] > 0.0)) {
                            continue;
                        }
                        ++count;
                        total += exact[static_cast<std::size_t>(a)];
                        own_loss += lost[static_cast<std::size_t>(a)];
                        const Real ra = ratio[static_cast<std::size_t>(a)];
                        r.push_back(ra);
                        if (worst < 0 || ra > ratio[static_cast<std::size_t>(worst)]) {
                            worst = a;
                        }
                        const Real fa = furnace[static_cast<std::size_t>(a)] / exact[static_cast<std::size_t>(a)];
                        f.push_back(fa);
                        if (worst_f < 0 || fa > furnace[static_cast<std::size_t>(worst_f)] / exact[static_cast<std::size_t>(worst_f)]) {
                            worst_f = a;
                        }
                        if (best_f < 0 || fa < furnace[static_cast<std::size_t>(best_f)] / exact[static_cast<std::size_t>(best_f)]) {
                            best_f = a;
                        }
                        for (int slot = g.start[static_cast<std::size_t>(a)]; slot < g.start[static_cast<std::size_t>(a) + 1]; ++slot) {
                            const int b = g.to[static_cast<std::size_t>(slot)];
                            const int back = g.rev[static_cast<std::size_t>(slot)];
                            if (b <= a) {
                                continue;  // each pair once
                            }
                            const Real dab = exact[static_cast<std::size_t>(a)] * transfer[static_cast<std::size_t>(slot)];
                            const Real dba = back >= 0 ? exact[static_cast<std::size_t>(b)] * transfer[static_cast<std::size_t>(back)] : Real(0.0);
                            if (dab + dba > 0.0) {
                                gaps.push_back(std::abs(dab - dba) / (dab + dba));
                                refused += std::abs(dab - dba);
                            }
                        }
                    }
                    if (count == 0) {
                        continue;
                    }
                    out << "  " << names[c] << " (" << count << "): r/e min " << percentile(&r, 0.0) << " p50 " << percentile(&r, 0.5)
                        << " p95 " << percentile(&r, 0.95) << " p99 " << percentile(&r, 0.99) << " max " << percentile(&r, 1.0);
                    if (worst >= 0) {
                        out << " [element " << worst << " measure " << exact[static_cast<std::size_t>(worst)] << " segments "
                            << segments[static_cast<std::size_t>(worst)] << " largest line / e "
                            << largest[static_cast<std::size_t>(worst)] / exact[static_cast<std::size_t>(worst)] << "]";
                    }
                    out << "; furnace F min " << percentile(&f, 0.0) << " p50 " << percentile(&f, 0.5) << " p95 " << percentile(&f, 0.95)
                        << " p99 " << percentile(&f, 0.99) << " max " << percentile(&f, 1.0);
                    if (worst_f >= 0) {
                        out << " [max at element " << worst_f << " measure " << exact[static_cast<std::size_t>(worst_f)] << "]";
                    }
                    out << "; pair gap max " << percentile(&gaps, 1.0) << " p50 " << percentile(&gaps, 0.5) << " p95 " << percentile(&gaps, 0.95)
                        << " (" << gaps.size() << " pairs); refused / sum e " << (total > 0.0 ? refused / total : Real(0.0))
                        << "; loss / sum e " << (total > 0.0 ? own_loss / total : Real(0.0)) << "\n";
                }
                out << "  pairs with no reverse slot: " << unmatched << "\n";
                return out.str();
            }

        }  // namespace

        Tau compute_tau(const UnifiedCell& lines, const Scene& scene, Vec3 world_origin,
                        const PatchSet& patches, const std::vector<Piece>& pieces,
                        const CellEntries& entries, const FormulaCounts& counts) {
            const CellGeometry& geometry = lines.geometry;
            const int K = geometry.K, l_p = counts.l_p, l_d = counts.l_d;
            const Real pi_over = PI / static_cast<Real>(K * K);
            const int nin = entries.in_count(), nA = patches.arriving_count(),
                      nL = patches.leaving_count();
            Tau tau;
            const EntryLocator locator(geometry, entries);

            // The tree over the content that lies in no face; which meshes are opaque matter
            // (no light inside) and which pieces are partly covered (a hole there is no crossing).
            std::vector<std::array<Vec3, 3>> triangles;
            std::vector<int> plane, members;
            std::vector<char> partial;
            std::map<int, char> opaque;
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                triangles.push_back(pieces[j].p);
                plane.push_back(pieces[j].plane);
                if (pieces[j].face < 0) {
                    members.push_back(static_cast<int>(j));
                }
                const Material& m = scene.materials[static_cast<std::size_t>(pieces[j].material)];
                partial.push_back(m.opacity.partial() ? 1 : 0);
                if (pieces[j].mesh >= 0) {
                    char& o = opaque.emplace(pieces[j].mesh, char(1)).first->second;
                    if (m.transmission > 0.0) {
                        o = 0;
                    }
                }
            }
            const TriangleTree tree(triangles, plane, members);
            // The faces that hold a partly covered surface: where it holds, the line may pass
            // through a hole of it (the kind's own answer says).
            std::vector<char> face_partial(geometry.faces.size(), 0);
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                if (pieces[j].face >= 0 && partial[j]) {
                    face_partial[static_cast<std::size_t>(pieces[j].face)] = 1;
                }
            }
            std::vector<Frame> face_frame;
            for (const FaceGeometry& f : geometry.faces) {
                face_frame.push_back(f.frame());
            }
            std::vector<std::vector<Position2>> piece_lattice(entries.pieces.size());
#pragma omp parallel for schedule(dynamic, 4)
            for (long p = 0; p < static_cast<long>(entries.pieces.size()); ++p) {
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(p)];
                // The piece's integral is taken over the parts the content cuts it into: every
                // surface lying in the face is a part of its own (its polygon in the piece) and
                // the rest of the piece is the others, each its own lattice (the integrand
                // changes at their borders), so that every patch of the piece has lines.
                ConvexSet parts = pc.polygons;
                std::vector<Polygon> holes;
                patches.in_face_polygons(static_cast<int>(p), &holes);
                if (!holes.empty()) {
                    parts.clear();
                    for (const Polygon& poly : pc.polygons) {
                        for (Polygon& rest : minus_polygons(poly, holes)) {
                            parts.push_back(std::move(rest));
                        }
                    }
                    for (Polygon& hole : holes) {
                        parts.push_back(std::move(hole));
                    }
                }
                piece_lattice[static_cast<std::size_t>(p)] =
                    piece_positions(parts, geometry.faces[static_cast<std::size_t>(pc.face)], l_p);
            }

            // The reverse states of the faces.
            const auto reverse_out = [&](int i) {
                const EntryRef r = entries.in_ref[static_cast<std::size_t>(i)];
                return entries.out_group[static_cast<std::size_t>(r.piece)].first +
                       reversed_square(r.square, K);
            };
            const auto reverse_in = [&](int o) {
                const EntryRef r = entries.out_ref[static_cast<std::size_t>(o)];
                return entries.in_group[static_cast<std::size_t>(r.piece)].first +
                       reversed_square(r.square, K);
            };

            const int threads = omp_get_max_threads();
            std::vector<Collector> collectors(static_cast<std::size_t>(threads));
            for (Collector& c : collectors) {
                c.arrived.assign(static_cast<std::size_t>(nA), 0.0);
                c.arrived_x.assign(static_cast<std::size_t>(nA), 0.0);
                c.albedo.assign(static_cast<std::size_t>(nA), Colour{});
            }

            using Kind = End::Kind;
            const auto source_of = [&](const End& e) {
                return e.kind == Kind::IN ? e.index : nin + e.index;
            };
            const auto destination_of = [&](const End& e) {
                return e.kind == Kind::ARRIVE ? e.index : nA + e.index;
            };
            // The source state that is the reverse of a destination state.
            const auto reverse_source = [&](const End& e) {
                return e.kind == Kind::OUT ? reverse_in(e.index)
                                           : nin + patches.leaving_of(e.index);
            };

            // The places of the source ends on their elements, for the moments. An in-entry: the
            // place on its piece in the face's own scaled coordinates (s |eu|, t |ev|: lengths
            // along the face's two orthogonal axes, the frame the correction's widths and spacings
            // are in), relative to the piece's reference point (the mean of its vertices), and the
            // square coordinates of the direction the line travels inward, relative to the
            // square's centre; a leaving state: the place on its patch relative to its centroid
            // along its two axes.
            const auto polygon_centroid = [](const Polygon& poly, Real* weight) {
                Vec2 sum{};
                Real total = 0.0;
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Real at = 0.5 * std::abs(cross(poly[i] - poly[0], poly[i + 1] - poly[0]));
                    sum = sum + at * (1.0 / 3.0) * (poly[0] + poly[i] + poly[i + 1]);
                    total += at;
                }
                *weight = total;
                return total > 0.0 ? (1.0 / total) * sum : Vec2{};
            };
            std::vector<Vec2> piece_ref(entries.pieces.size());
            // By piece: the area centroid of its polygons relative to the reference point, scaled
            // (the exact mean place of its lines).
            std::vector<Vec2> piece_centroid(entries.pieces.size());
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryPiece& pc = entries.pieces[p];
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                Vec2 sum{}, centroid{};
                Real total = 0.0, area_total = 0.0;
                for (const Polygon& poly : pc.polygons) {
                    for (const Vec2& v : poly) {
                        sum = sum + v;
                        total += 1.0;
                    }
                    Real a = 0.0;
                    const Vec2 c = polygon_centroid(poly, &a);
                    centroid = centroid + a * c;
                    area_total += a;
                }
                piece_ref[p] = total > 0.0 ? (1.0 / total) * sum : Vec2{};
                const Vec2 rel = (area_total > 0.0 ? (1.0 / area_total) * centroid : piece_ref[p]) - piece_ref[p];
                piece_centroid[p] = {Real(rel.x * length(face.eu)), Real(rel.y * length(face.ev))};
            }
            const auto in_moment = [&](int in, Vec3 point, Vec3 inward, Real w) {
                const EntryRef r = entries.in_ref[static_cast<std::size_t>(in)];
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(r.piece)];
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                const Frame& f = face_frame[static_cast<std::size_t>(pc.face)];
                const Vec2 rel = face.coords(point) - piece_ref[static_cast<std::size_t>(r.piece)];
                const Vec2 sq = disc_to_square({dot(inward, f.t1), dot(inward, f.t2)});
                const int iu = r.square % K, iv = r.square / K;
                const Real inv = 1.0 / static_cast<Real>(K);
                return Moment{Real(w * rel.x * length(face.eu)), Real(w * rel.y * length(face.ev)),
                              Real(w * (sq.x - (iu + 0.5) * inv)), Real(w * (sq.y - (iv + 0.5) * inv)),
                              Real(0.0)};
            };
            // The moment at a leaving state, the line leaving its place `point` along `away`: the
            // place relative to the support's centroid along the slots 0, 1 (a box: 0, 1, 2 of the
            // cell frame) and, for a state of a side or a box of squares, the direction's place in
            // its square relative to the square's centre along the slots 3, 4.
            const auto leave_moment = [&](int leaving, Vec3 point, Vec3 away, Real w) {
                const int pi = patches.patch_of_leaving(leaving);
                const Patch& P = patches.patch(pi);
                const Vec3 rel = point - P.centroid;
                Moment m{};
                if (P.box) {
                    m[0] = w * rel.x;
                    m[1] = w * rel.y;
                    m[2] = w * rel.z;
                } else {
                    m[0] = w * dot(rel, P.frame.t1);
                    m[1] = w * dot(rel, P.frame.t2);
                }
                if (!P.uniform) {
                    static const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                    static const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                    const int s = leaving - patches.leaving_first(pi);
                    const int local = s % (K * K);
                    const Frame& f = P.box ? (s < K * K ? up : down) : P.frame;
                    const Vec2 sq = disc_to_square({dot(away, f.t1), dot(away, f.t2)});
                    const Real inv = 1.0 / static_cast<Real>(K);
                    m[3] = Real(w * (sq.x - (local % K + 0.5) * inv));
                    m[4] = Real(w * (sq.y - (local / K + 0.5) * inv));
                }
                return m;
            };
            // The moment of the segment's weight at the source end `e` placed at `point`, the line
            // travelling `inward` (into the cell, for an in-entry).
            const auto source_moment = [&](const End& e, Vec3 point, Vec3 inward, Real w) {
                if (e.kind == Kind::IN) {
                    return in_moment(e.index, point, inward, w);
                }
                if (e.kind == Kind::LEAVE) {
                    return leave_moment(e.index, point, inward, w);
                }
                return Moment{};
            };
            // The moment at the source end that is the REVERSE of the destination end `b`.
            const auto reverse_moment = [&](const End& b, Vec3 point, Vec3 travel, Real w) {
                if (b.kind == Kind::OUT) {
                    return in_moment(reverse_in(b.index), point, -1.0 * travel, w);
                }
                if (b.kind == Kind::ARRIVE) {
                    return leave_moment(patches.leaving_of(b.index), point, -1.0 * travel, w);
                }
                return Moment{};
            };

            // The segment from `a` to `b` with the weight w: G[b, a] and the reverse's.
            const auto add_gap = [&](Collector& c, const End& a, const End& b, Real w, const Ends& ends) {
                if (a.kind == Kind::SINK && b.kind == Kind::SINK) {
                    return;
                }
                c.segments += 1;
                const Moment ma = ends.a_real ? source_moment(a, ends.pa, ends.d, w) : Moment{};
                const Moment mb = ends.b_real ? reverse_moment(b, ends.pb, ends.d, w) : Moment{};
                if (b.kind == Kind::SINK) {
                    c.sinks.push_back({source_of(a), w, ma});
                    return;
                }
                if (a.kind == Kind::SINK) {
                    c.sinks.push_back({reverse_source(b), w, mb});
                    return;
                }
                c.triples.push_back({source_of(a), destination_of(b), w, ma});
                const int destination_back =
                    a.kind == Kind::IN ? nA + reverse_out(a.index) : patches.arriving_of(a.index);
                c.triples.push_back({reverse_source(b), destination_back, w, mb});
            };

            // The medium (9.5): along a gap of length L in free space from `a` to `b`, the flights
            // between its two ends and the boxes it crosses, in closed form (VOL), each added by
            // add_gap (so counted for both its ends). t is measured from the gap's start. The
            // boxes the gap crosses are given back in `crossed` (empty without a medium).
            const Real sigma = patches.sigma();
            const auto series = [](Real x) {
                // x + expm1(-x) = x^2/2 - x^3/6 + ...: the flights that start and collide in one box.
                return x < 0.1 ? x * x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0)))
                               : x + std::expm1(-x);
            };
            // The mean of the free flight that starts and collides in one box of chord T, as a
            // share of T, x = sigma T: the place of the source end (T less it from the box's far
            // side) and of the destination end (from its near side) of the pair the box makes
            // with itself, whose density along the chord is sigma (1 - e^{-sigma u}) in the
            // distance u to the far (near) side: (x^2 / 2 - 1 + e^{-x} (1 + x)) / (x (x - 1 + e^{-x})),
            // 2/3 for a thin box (series), 1/2 for a thick one.
            const auto self_fraction = [](Real x) {
                if (x < 0.1) {
                    const Real top = 1.0 / 3.0 - x * (1.0 / 8.0 - x * (1.0 / 30.0 - x * (1.0 / 144.0 - x / 840.0)));
                    const Real bottom = 0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x * (1.0 / 120.0 - x / 720.0)));
                    return Real(top / bottom);
                }
                const Real decay = std::exp(-x);
                return Real((0.5 * x * x - 1.0 + decay * (1.0 + x)) / (x * (x - 1.0 + decay)));
            };
            // `in_solid`: the gap lies inside a closed solid that transmits: the region's medium does not
            // exist there (the solid displaces it; its own medium is the law's), so the gap is a flight
            // with no attenuation, no collision and no box.
            const auto medium_gap = [&](Collector& c, const End& a, const End& b, Real w, Vec3 o,
                                        Vec3 d, Real length, std::vector<PatchSet::BoxPiece>* crossed,
                                        bool in_solid) {
                crossed->clear();
                const Ends whole{o, o + length * d, d, true, true};
                if (in_solid || !(sigma > 0.0) || !(length > 0.0)) {
                    add_gap(c, a, b, w, whole);
                    return;
                }
                add_gap(c, a, b, w * std::exp(-sigma * length), whole);
                patches.segment_boxes(o, d, length, crossed);
                const std::vector<PatchSet::BoxPiece>& boxes = *crossed;
                std::vector<End> leave(boxes.size()), arrive(boxes.size());
                for (std::size_t i = 0; i < boxes.size(); ++i) {
                    if (boxes[i].box >= 0) {
                        const int l = patches.leaving_state(boxes[i].box, d);
                        const int r = patches.arriving_state(boxes[i].box, -1.0 * d);
                        leave[i] = {Kind::LEAVE, l};
                        arrive[i] = {Kind::ARRIVE, r};
                    }
                }
                const auto e = [&](Real x) { return std::exp(-sigma * x); };
                // The mean depth, from the start of a stretch, of a collision whose free flight has
                // the density sigma e^(-sigma s) on [s1, s2]: the place of a box's end of a segment
                // from (or to) a surface, exact for that density.
                const auto mean_depth = [&](Real s1, Real s2) {
                    const Real m = e(s1) - e(s2);
                    return m > 0.0 ? Real((s1 * e(s1) - s2 * e(s2) + m / sigma) / m) : Real(0.5 * (s1 + s2));
                };
                // The pair measure of the box i and a later box j along the line factorises,
                // sigma e^{sigma x} dx sigma e^{-sigma y} dy, so the place of each end is the mean of
                // its own factor: the source end in [t1, t2] at t2 less the mean depth of a collision
                // from t2 backwards, the destination end in [t3, t4] at t3 plus the mean depth from
                // t3 forwards (the same densities as a box's end of a segment from or to a surface,
                // with the box's own far or near side in the place of the surface). Exact for the
                // pair, so are the places of a box with itself (self_fraction).
                for (std::size_t i = 0; i < boxes.size(); ++i) {
                    const Real t1 = boxes[i].t1, t2 = boxes[i].t2;
                    add_gap(c, a, arrive[i], w * (e(t1) - e(t2)), {o, o + mean_depth(t1, t2) * d, d, true, true});
                    add_gap(c, leave[i], b, w * (e(length - t2) - e(length - t1)),
                            {o + (length - mean_depth(length - t2, length - t1)) * d, o + length * d, d, true, true});
                    const Real chord = t2 - t1;
                    const Real within = self_fraction(sigma * chord) * chord;
                    add_gap(c, leave[i], arrive[i], w * series(sigma * chord),
                            {o + (t2 - within) * d, o + (t1 + within) * d, d, true, true});
                    for (std::size_t j = i + 1; j < boxes.size(); ++j) {
                        const Real t3 = boxes[j].t1, t4 = boxes[j].t2;
                        add_gap(c, leave[i], arrive[j],
                                w * (e(t3 - t2) - e(t4 - t2) - e(t3 - t1) + e(t4 - t1)),
                                {o + (t2 - mean_depth(0.0, t2 - t1)) * d,
                                 o + (t3 + mean_depth(0.0, t4 - t3)) * d, d, true, true});
                    }
                }
            };
            // The collided part of a gap of length L as the arrivals the boxes' flights make: the
            // sum over the boxes it crosses of the weights of (VOL)'s pairs a box to the end of the
            // gap (`forward`: w (e^{-sigma (L - t2)} - e^{-sigma (L - t1)})) or the start of the gap
            // to a box, reversed (w (e^{-sigma t1} - e^{-sigma t2})). Where the boxes tile the gap
            // (every point of the free space has a box) either sum is 1 - e^{-sigma L}: with the
            // passed part e^{-sigma L} the arrival at a surface is the line's own weight w. The
            // albedo is not in it: the weight is the pair's measure (geometry, G); what a collision
            // scatters is the box's matrix B = varpi p, applied once to the light the box holds.
            const auto collided_share = [&](const std::vector<PatchSet::BoxPiece>& boxes, Real length,
                                            bool forward) {
                Real share = 0.0;
                for (const PatchSet::BoxPiece& bp : boxes) {
                    if (bp.box < 0) {
                        continue;
                    }
                    share += forward ? std::exp(-sigma * (length - bp.t2)) - std::exp(-sigma * (length - bp.t1))
                                     : std::exp(-sigma * bp.t1) - std::exp(-sigma * bp.t2);
                }
                return share;
            };

            // An arrival at the arriving state `a` of `patch` (side `side` of `piece`) at
            // `point`, travelling along `travel`, the other end of its segment at `other`.
            const auto albedo_at = [&](int piece, Vec3 point) {
                const Piece& pc = pieces[static_cast<std::size_t>(piece)];
                return base_colour(scene, pc.triangle,
                                   barycentric(scene.triangles[static_cast<std::size_t>(pc.triangle)].p,
                                               point + world_origin));
            };
            // The triangle kind's event at `piece`, met by a line from `from` along `travel`
            // (or the entering line given): false when the first meeting is not that piece at
            // that distance (a hole of a partly covered surface).
            const auto event_at = [&](int piece, Vec3 point, Vec3 from, Vec3 travel, const Line* entering,
                                      Answer* out) {
                Discard discard;
                Line line;
                if (entering) {
                    line = *entering;
                } else {
                    line.start = Line::Start::INSIDE;
                    line.origin = from;
                    line.direction = travel;
                }
                line.carries = Line::Carries::LIGHT;
                line.weight = {1.0, 1.0, 1.0};
                *out = lines.rays.answer(line, discard);
                if (out->kind != Answer::Kind::EVENT ||
                    static_cast<int>(out->visibility.key) != piece) {
                    return false;
                }
                if (entering) {
                    return out->distance == 0.0;
                }
                const Real expected = length(point - line.origin);
                return std::abs(out->distance - expected) <=
                       numerics().pencil_distance_round * expected;
            };
            const auto arrival = [&](Collector& c, int a, int patch, int piece, int side, Vec3 point,
                                          Vec3 travel, Vec3 other, Real w, const Line* entering,
                                          const Answer* known, bool from_entry) {
                c.arrivals += 1;
                c.arrived[static_cast<std::size_t>(a)] += w;
                if (from_entry) {
                    c.arrived_x[static_cast<std::size_t>(a)] += w;
                }
                const Patch& P = patches.patch(patch);
                if (P.uniform) {
                    c.albedo[static_cast<std::size_t>(a)] =
                        c.albedo[static_cast<std::size_t>(a)] + w * albedo_at(piece, point);
                    return;
                }
                Answer ans;
                if (known) {
                    ans = *known;
                } else if (!event_at(piece, point, 0.5 * (other + point), travel, entering, &ans)) {
                    // The law gave no answer for this arrival: it is not one of the arrivals the
                    // matrix is the mean over (its weight would stay in the denominator and the
                    // column would lose that light with no entry in the ledger).
                    c.arrived[static_cast<std::size_t>(a)] -= w;
                    if (from_entry) {
                        c.arrived_x[static_cast<std::size_t>(a)] -= w;
                    }
                    c.law_lost += 1;
                    return;
                }
                // The response's split BY SCALE (5.5): the narrow density lines go by lines where the
                // light comes from an in-entry (the relation carries them), so B_x holds the wide
                // density only; light from inside the cell has no lines that start there, so B_z
                // holds the whole response.
                // (the response's narrow lines are in `r.narrow`; the bit set the call also gives is
                // not read: formula_law.cpp writes it through the pointer whatever it is)
                std::uint32_t narrow_bits = 0;
                const Response r = respond_by_scale(lines.rays, ans.handle, ans.lines, counts.l_u, K,
                                                    P.frame.m, &c.law_draws, &narrow_bits, nullptr);
                const Piece& pc = pieces[static_cast<std::size_t>(piece)];
                for (const std::vector<LawLine>* set : {&r.branches, &r.density, &r.narrow}) {
                    const bool density = set == &r.density;
                    Real& mass = set == &r.branches ? c.mass_branches : density ? c.mass_wide : c.mass_narrow;
                    for (const LawLine& line : *set) {
                        mass += w * (line.weight.x + line.weight.y + line.weight.z) / 3.0;
                        const int out_side = dot(line.direction, pc.frame.m) >= 0.0 ? 1 : -1;
                        const int q = out_side == side ? patch
                                                       : patches.find(piece, out_side, point, -1);
                        const int l = q >= 0 ? patches.leaving_state(q, line.direction) : -1;
                        if (l < 0) {
                            c.law_lost += 1;
                            continue;
                        }
                        const std::uint64_t key =
                            (static_cast<std::uint64_t>(l) << 32) | static_cast<std::uint32_t>(a);
                        if (from_entry) {
                            if (density) {
                                Colour& vx = c.law_x[key];
                                vx = vx + w * line.weight;
                            }
                        } else {
                            Colour& v = c.law[key];
                            v = v + w * line.weight;
                        }
                    }
                }
            };

            // The walk along one line of weight w from the state `previous` at the point q in the
            // direction d (the crossings of the content in order, `start_patch` the patch the line
            // starts on when it starts in a face's surface), booking its gaps; an in-entry's line
            // carries `entering_line` (the law's question at the entry), a state's does not.
            const auto walk = [&](Collector& c, End previous, Vec3 q, Vec3 d, Real w,
                                  const std::vector<Crossing>& crossings, int start_patch,
                                  const Line* entering_line, bool leaves, const RayExit& exit,
                                  int previous_piece, int previous_side, int previous_patch) {
                // The walk along the line: `previous` is the state that begins the
                // next gap (the far side of the last crossing; the entry at first).
                Vec3 previous_point = q;
                int depth = 0;
                std::map<int, int> inside;
                // The closed solids that transmit (glass): `solid` counts those the line is inside, the
                // region's medium not being there. A line that begins inside one (it enters the cell
                // through a face inside the solid, or starts on its surface going in) meets the solid's
                // BACK first: for a mesh whose first crossing is a back one the line began inside it.
                int solid = 0;
                std::map<int, int> inside_solid;
                {
                    for (const Crossing& cr : crossings) {
                        const int mesh = pieces[static_cast<std::size_t>(cr.piece)].mesh;
                        if (mesh >= 0 && opaque.at(mesh) == 0 && inside_solid.find(mesh) == inside_solid.end()) {
                            inside_solid[mesh] = cr.front_first ? 0 : 1;
                            solid += cr.front_first ? 0 : 1;
                        }
                    }
                }
                for (const Crossing& cr : crossings) {
                    const Piece& met = pieces[static_cast<std::size_t>(cr.piece)];
                    const Vec3 point = cr.t > 0.0 ? q + cr.t * d : q;
                    const bool at_entry = cr.t == 0.0 && start_patch >= 0 &&
                                          &cr == &crossings.front();
                    const int near_side = cr.front_first ? 1 : -1, far_side = -near_side;
                    const int patch_near =
                        at_entry ? start_patch : patches.find(cr.piece, near_side, point, -1);
                    const int patch_far =
                        at_entry ? -1 : patches.find(cr.piece, far_side, point, -1);
                    // A partly covered surface: the crossing is there only where the
                    // surface is (the kind's own answer at the point).
                    Answer known;
                    bool have_known = false;
                    const bool non_uniform =
                        patch_near >= 0 && !patches.patch(patch_near).uniform;
                    if (partial[static_cast<std::size_t>(cr.piece)] || non_uniform) {
                        have_known = event_at(cr.piece, point,
                                              0.5 * (previous_point + point), d,
                                              at_entry ? entering_line : nullptr, &known);
                        if (!have_known && partial[static_cast<std::size_t>(cr.piece)]) {
                            continue;  // a hole: no crossing
                        }
                    }
                    c.crossings += 1;
                    End near_end{Kind::SINK, 0};
                    if (patch_near >= 0) {
                        const int s = patches.arriving_state(patch_near, -1.0 * d);
                        if (s >= 0) {
                            near_end = {Kind::ARRIVE, s};
                        } else {
                            c.unplaced += 1;
                        }
                    }
                    End far_end{Kind::SINK, 0};
                    if (patch_far >= 0) {
                        const int s = patches.leaving_state(patch_far, d);
                        if (s >= 0) {
                            far_end = {Kind::LEAVE, s};
                        } else {
                            c.unplaced += 1;
                        }
                    }
                    const bool matter = met.mesh >= 0 && opaque.at(met.mesh) != 0;
                    if (depth == 0) {
                        const Real gap_length = length(point - previous_point);
                        std::vector<PatchSet::BoxPiece> crossed;
                        const bool in_solid = solid > 0;
                        medium_gap(c, previous, near_end, w, previous_point, d, gap_length, &crossed, in_solid);
                        // What arrives at a state is the line's whole weight: the part that passed
                        // (from the state that began the gap, an in-entry's or a leaving state's)
                        // and the part the boxes collided, which arrives as the boxes' flights to
                        // the state (their pairs of (VOL), along the line's own direction: a box's
                        // leaving state of that direction), summed (collided_share). The part that
                        // comes from the sink is only the collided one.
                        const Real through = in_solid ? Real(1.0) : std::exp(-sigma * gap_length);
                        const Real flights = collided_share(crossed, gap_length, true);
                        const Real returns = collided_share(crossed, gap_length, false);
                        const bool from_real =
                            previous.kind == Kind::IN || previous.kind == Kind::LEAVE;
                        if (near_end.kind == Kind::ARRIVE) {
                            if (from_real) {
                                arrival(c, near_end.index, patch_near, cr.piece, near_side,
                                        point, d, previous_point, w * through,
                                        at_entry ? entering_line : nullptr,
                                        have_known ? &known : nullptr,
                                        previous.kind == Kind::IN);
                            }
                            if (flights > 0.0) {
                                arrival(c, near_end.index, patch_near, cr.piece, near_side,
                                        point, d, previous_point, w * flights,
                                        at_entry ? entering_line : nullptr,
                                        have_known ? &known : nullptr, false);
                            }
                        }
                        if (previous.kind == Kind::LEAVE) {
                            if (near_end.kind == Kind::ARRIVE) {
                                arrival(c, patches.arriving_of(previous.index), previous_patch,
                                        previous_piece, previous_side, previous_point,
                                        -1.0 * d, point, w * through, nullptr, nullptr, false);
                            }
                            if (returns > 0.0) {
                                arrival(c, patches.arriving_of(previous.index), previous_patch,
                                        previous_piece, previous_side, previous_point,
                                        -1.0 * d, point, w * returns, nullptr, nullptr, false);
                            }
                        }
                    }
                    if (matter) {
                        int& n = inside[met.mesh];
                        const int before = n;
                        n = cr.front_first ? n + 1 : std::max(0, n - 1);
                        depth += n - before;
                    } else if (met.mesh >= 0) {
                        // A crossing of a closed solid that transmits: the medium of the region is
                        // absent inside it (only a transmission through the surface changes it: the
                        // line goes straight through; a reflection is another line).
                        int& n = inside_solid[met.mesh];
                        const int before = n;
                        n = cr.front_first ? n + 1 : std::max(0, n - 1);
                        solid += n - before;
                    }
                    previous = far_end;
                    previous_point = point;
                    previous_piece = cr.piece;
                    previous_side = far_side;
                    previous_patch = patch_far;
                }
                if (leaves && depth == 0) {
                    const FaceGeometry& out_face =
                        geometry.faces[static_cast<std::size_t>(exit.face)];
                    End end{Kind::SINK, 0};
                    bool held = in_footprint(out_face, exit.st);
                    if (held && face_partial[static_cast<std::size_t>(exit.face)]) {
                        // A hole lets the line out: the kind's own answer from the
                        // middle of the gap says whether it leaves there.
                        Discard discard;
                        Line probe;
                        probe.start = Line::Start::INSIDE;
                        probe.origin = 0.5 * (previous_point + exit.point);
                        probe.direction = d;
                        probe.weight = {1.0, 1.0, 1.0};
                        const Answer through = lines.rays.answer(probe, discard);
                        held = !(through.kind == Answer::Kind::PASS &&
                                 through.face == exit.face);
                    }
                    if (!held) {
                        const int out = locator.find(exit.face, exit.st, d);
                        if (out >= 0) {
                            end = {Kind::OUT, out};
                        } else {
                            c.unplaced += 1;
                        }
                    }
                    const Real gap_length = length(exit.point - previous_point);
                    std::vector<PatchSet::BoxPiece> crossed;
                    const bool in_solid = solid > 0;
                    medium_gap(c, previous, end, w, previous_point, d, gap_length, &crossed, in_solid);
                    if (previous.kind == Kind::LEAVE) {
                        const Real through = in_solid ? Real(1.0) : std::exp(-sigma * gap_length);
                        const Real returns = collided_share(crossed, gap_length, false);
                        if (end.kind == Kind::OUT) {
                            arrival(c, patches.arriving_of(previous.index), previous_patch,
                                    previous_piece, previous_side, previous_point, -1.0 * d,
                                    exit.point, w * through, nullptr, nullptr, true);
                        }
                        if (returns > 0.0) {
                            arrival(c, patches.arriving_of(previous.index), previous_patch,
                                    previous_piece, previous_side, previous_point, -1.0 * d,
                                    exit.point, w * returns, nullptr, nullptr, false);
                        }
                    }
                } else if (depth == 0) {
                    // A line that meets no face (a convex region has none but by rounding): what
                    // is left of its weight travels to nothing, the sink.
                    c.open_ends += 1;
                    c.open_weight += w;
                    add_gap(c, previous, End{Kind::SINK, 0}, w,
                            Ends{previous_point, previous_point, d, true, false});
                } else {
                    // A line that ends inside opaque matter (a closed mesh clipped by a face of the
                    // cell): the rest of its weight lies in the matter, which is no state; the gaps
                    // before it were booked as they were met, and the weight of this end is named.
                    c.matter_ends += 1;
                    c.matter_weight += w;
                }
            };

#pragma omp parallel for schedule(dynamic, 4)
            for (long i = 0; i < static_cast<long>(nin); ++i) {
                Collector& c = collectors[static_cast<std::size_t>(omp_get_thread_num())];
                const EntryRef ref = entries.in_ref[static_cast<std::size_t>(i)];
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(ref.piece)];
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                const Frame& frame = face_frame[static_cast<std::size_t>(pc.face)];
                const int iu = ref.square % K, iv = ref.square / K;
                std::vector<std::pair<Real, int>> hits;
                std::vector<Crossing> crossings;
                for (const Position2& pos : piece_lattice[static_cast<std::size_t>(ref.piece)]) {
                    const Vec3 q = face.point(pos.st);
                    const int start_patch = patches.in_face_patch(ref.piece, pos.st);
                    const int start_piece =
                        start_patch >= 0 ? patches.in_face_piece(ref.piece, pos.st) : -1;
                    for (int b = 0; b < l_d; ++b) {
                        for (int a = 0; a < l_d; ++a) {
                            const Vec2 sq{(iu + (a + DIRECTION_SHIFT.x) / l_d) / K,
                                          (iv + (b + DIRECTION_SHIFT.y) / l_d) / K};
                            const Vec3 d = face_square_direction(frame, sq, false);
                            const Real w = pos.weight * pi_over / (static_cast<Real>(l_d) * l_d);
                            c.lines += 1;
                            RayExit exit;
                            const bool leaves = ray_exit(geometry, q, d, exit);
                            const Real tmax = leaves ? std::max<Real>(exit.distance, 0.0)
                                                     : std::numeric_limits<Real>::infinity();
                            tree.all_hits(q, d, tmax, &hits);
                            crossings.clear();
                            if (start_patch >= 0) {
                                crossings.push_back({0.0, start_piece, true});
                            }
                            for (const auto& [t, j] : hits) {
                                crossings.push_back(
                                    {t, j, dot(d, pieces[static_cast<std::size_t>(j)].frame.m) < 0.0});
                            }
                            Line entering;
                            entering.start = Line::Start::ENTER;
                            entering.face = pc.face;
                            entering.st = pos.st;
                            entering.direction = d;
                            entering.key = static_cast<std::uint64_t>(i);

                            walk(c, End{Kind::IN, static_cast<int>(i)}, q, d, w, crossings, start_patch,
                                 &entering, leaves, exit, -1, 0, -1);
                        }
                    }
                }
            }

            // The states no line reaches. A patch that the lattice's lines of the in-entries pass
            // between (a sliver at a facet's corner, a piece of a curved surface smaller than the
            // lines' spacing) has no arrival: no row to balance and no light, a dark spot. The tables
            // are symmetric (a segment counts for both its ends), so such a state makes lines of its
            // OWN, from the centroid of each fragment of its patch, l_d x l_d directions in each square
            // of the state (a uniform side's state holds all K x K), with the state's exact measure
            // shared over them: the
            // segments they make are booked as any other (the balance then scales the row to the
            // measure). A side of squares takes the lines of the square that is unreached, in
            // the directions that leave the fragment's own plane; a surface lying in a face keeps
            // the in-entries' lines.
            std::vector<int> unreached;
            {
                std::vector<Real> reached(static_cast<std::size_t>(nA), 0.0);
                for (const Collector& c : collectors) {
                    for (int a = 0; a < nA; ++a) {
                        reached[static_cast<std::size_t>(a)] += c.arrived[static_cast<std::size_t>(a)];
                    }
                }
                for (int a = 0; a < nA; ++a) {
                    const Patch& P = patches.patch(patches.patch_of_arriving(a));
                    if (!(reached[static_cast<std::size_t>(a)] > 0.0) && !P.box && P.face < 0) {
                        unreached.push_back(a);
                    }
                }
            }
            tau.unreached_states = static_cast<long>(unreached.size());
#pragma omp parallel for schedule(dynamic, 4)
            for (long u = 0; u < static_cast<long>(unreached.size()); ++u) {
                Collector& c = collectors[static_cast<std::size_t>(omp_get_thread_num())];
                const int a = unreached[static_cast<std::size_t>(u)];
                const int patch_index = patches.patch_of_arriving(a);
                const Patch& P = patches.patch(patch_index);
                const int l = patches.leaving_of(a);
                const Real measure = patches.state_measure(l);
                const int squares = P.uniform ? K * K : 1;
                const int own_square = a - patches.arriving_first(patch_index);
                std::vector<std::pair<Real, int>> hits;
                std::vector<Crossing> crossings;
                for (const int fi : P.fragments) {
                    const Fragment& fr = patches.fragments()[static_cast<std::size_t>(fi)];
                    if (fr.entry_piece >= 0 || !(fr.area > 0.0)) {
                        continue;
                    }
                    const Piece& source_piece = pieces[static_cast<std::size_t>(fr.piece)];
                    const Frame side_frame = P.side > 0 ? source_piece.frame
                                                        : Frame{source_piece.frame.t1, -1.0 * source_piece.frame.t2,
                                                                -1.0 * source_piece.frame.m};
                    const Vec3 q = fr.centroid;
                    for (int k = 0; k < squares; ++k) {
                        const int square = P.uniform ? k : own_square;
                        const int iu = square % K, iv = square / K;
                        for (int b = 0; b < l_d; ++b) {
                            for (int aa = 0; aa < l_d; ++aa) {
                                const Vec2 sq{(iu + (aa + DIRECTION_SHIFT.x) / l_d) / K,
                                              (iv + (b + DIRECTION_SHIFT.y) / l_d) / K};
                                const Vec3 d = face_square_direction(P.uniform ? side_frame : P.frame, sq, true);
                                const Real w = measure / static_cast<Real>(squares) * (fr.area / P.area) /
                                               (static_cast<Real>(l_d) * l_d);
                                if (!(dot(d, side_frame.m) > 0.0)) {
                                    // Below the fragment's own plane: its share of the state's
                                    // measure is the sink's (a direction the surface does not hold),
                                    // so that the lines of the state sum to its measure.
                                    c.sinks.push_back({source_of(End{Kind::LEAVE, l}), w,
                                                       leave_moment(l, q, d, w)});
                                    c.below_weight += w;
                                    continue;
                                }
                                c.lines += 1;
                                RayExit exit;
                                const bool leaves = ray_exit(geometry, q, d, exit);
                                const Real tmax = leaves ? std::max<Real>(exit.distance, 0.0)
                                                         : std::numeric_limits<Real>::infinity();
                                tree.all_hits(q, d, tmax, &hits);
                                crossings.clear();
                                for (const auto& [t, j] : hits) {
                                    if (t <= SELF_HIT) {
                                        continue;  // the surface the line starts on
                                    }
                                    crossings.push_back(
                                        {t, j, dot(d, pieces[static_cast<std::size_t>(j)].frame.m) < 0.0});
                                }
                                walk(c, End{Kind::LEAVE, l}, q, d, w, crossings, -1, nullptr, leaves,
                                     exit, fr.piece, P.side, patch_index);
                            }
                        }
                    }
                }
            }

            // The sums G[d, s], by source, in the order of the source and the destination.
            std::vector<Triple> all;
            std::vector<Real> sink(static_cast<std::size_t>(nin + nL), 0.0);
            std::vector<Moment> sink_mom(static_cast<std::size_t>(nin + nL), Moment{});
            std::vector<Real> arrived(static_cast<std::size_t>(nA), 0.0);
            std::vector<Colour> albedo(static_cast<std::size_t>(nA), Colour{});
            std::vector<Real> arrived_x(static_cast<std::size_t>(nA), 0.0);
            std::map<std::uint64_t, Colour> law, law_x;
            for (Collector& c : collectors) {
                tau.lines += c.lines;
                tau.crossings += c.crossings;
                tau.segments += c.segments;
                tau.unplaced += c.unplaced;
                tau.arrivals += c.arrivals;
                tau.law_lost += c.law_lost;
                tau.law_draws += c.law_draws;
                tau.mass_branches += c.mass_branches;
                tau.mass_wide += c.mass_wide;
                tau.mass_narrow += c.mass_narrow;
                tau.matter_ends += c.matter_ends;
                tau.matter_weight += c.matter_weight;
                tau.open_ends += c.open_ends;
                tau.open_weight += c.open_weight;
                tau.below_weight += c.below_weight;
                all.insert(all.end(), c.triples.begin(), c.triples.end());
                for (const SinkEntry& s : c.sinks) {
                    sink[static_cast<std::size_t>(s.source)] += s.weight;
                    for (std::size_t k = 0; k < MOMENT_COMPONENTS; ++k) {
                        sink_mom[static_cast<std::size_t>(s.source)][static_cast<std::size_t>(k)] +=
                            s.mom[static_cast<std::size_t>(k)];
                    }
                }
                for (int a = 0; a < nA; ++a) {
                    arrived[static_cast<std::size_t>(a)] += c.arrived[static_cast<std::size_t>(a)];
                    albedo[static_cast<std::size_t>(a)] =
                        albedo[static_cast<std::size_t>(a)] + c.albedo[static_cast<std::size_t>(a)];
                }
                for (const auto& [key, v] : c.law) {
                    Colour& t = law[key];
                    t = t + v;
                }
                for (const auto& [key, v] : c.law_x) {
                    Colour& t = law_x[key];
                    t = t + v;
                }
                for (int a = 0; a < nA; ++a) {
                    arrived_x[static_cast<std::size_t>(a)] += c.arrived_x[static_cast<std::size_t>(a)];
                }
                c = Collector{};
            }
            std::sort(all.begin(), all.end(), [](const Triple& a, const Triple& b) {
                return a.source != b.source ? a.source < b.source : a.destination < b.destination;
            });
            tau.in_columns.resize(static_cast<std::size_t>(nin));
            tau.leave_columns.resize(static_cast<std::size_t>(nL));
            const auto column_of = [&](int source) -> Column& {
                return source < nin ? tau.in_columns[static_cast<std::size_t>(source)]
                                    : tau.leave_columns[static_cast<std::size_t>(source - nin)];
            };
            // THE ELEMENTS: the exact measure of each (an in-entry's, a state's in the tables' basis),
            // the node a destination belongs to (the element that is the reverse of the arriving
            // state, the in-entry that is the reverse of an out-entry), and, for the measurement of
            // the tables, the segments each element's lines made and the largest weight of one.
            const int nodes = nin + nL;
            std::vector<Real> exact(static_cast<std::size_t>(nodes), 0.0);
            for (int i = 0; i < nin; ++i) {
                exact[static_cast<std::size_t>(i)] = entries.in_measure[static_cast<std::size_t>(i)];
            }
            for (int l = 0; l < nL; ++l) {
                exact[static_cast<std::size_t>(nin + l)] = patches.state_measure(l);
            }
            const auto node_of = [&](int d) { return d < nA ? nin + patches.leaving_of(d) : reverse_in(d - nA); };
            std::vector<long> element_segments(static_cast<std::size_t>(nodes), 0);
            std::vector<Real> element_largest(static_cast<std::size_t>(nodes), 0.0);
            for (std::size_t k = 0; k < all.size();) {
                std::size_t m = k;
                Real w = 0.0;
                Moment mom{};
                while (m < all.size() && all[m].source == all[k].source &&
                       all[m].destination == all[k].destination) {
                    w += all[m].weight;
                    element_segments[static_cast<std::size_t>(all[m].source)] += 1;
                    element_largest[static_cast<std::size_t>(all[m].source)] =
                        std::max(element_largest[static_cast<std::size_t>(all[m].source)], all[m].weight);
                    for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                        mom[q] += all[m].mom[q];
                    }
                    ++m;
                }
                Column& col = column_of(all[k].source);
                col.nu += w;
                if (all[k].destination < nA) {
                    col.arrive.push_back(all[k].destination);
                    col.arrive_tau.push_back(w);
                    col.arrive_mom.push_back(mom);
                } else {
                    col.out.push_back(all[k].destination - nA);
                    col.out_tau.push_back(w);
                    col.out_mom.push_back(mom);
                }
                k = m;
            }
            // THE BALANCE. The tables are measures of pairs of elements made by a quadrature (the
            // lines' weights between two elements: in-entries, patch states, boxes); every element
            // has an EXACT total, an in-entry's measure, a patch's pi times its area (a side of
            // squares: its states' shares, a box's collisions). A line's weight is the same at both
            // its ends, so the pair table is symmetric, and ONE positive factor an element,
            // G'[a, b] = s_a G[a, b] s_b (the sink's weight s_a times its own), makes every row sum
            // to the element's exact measure: the symmetric scaling, by sweeps of
            // s_a <- s_a sqrt(exact_a / row_a) until the largest relative residual is rounding.
            // The tables stay exactly reciprocal (G' is symmetric), every column sums to its
            // measure exactly (energy), and an element's arrival no longer carries the lattice's
            // count error of its own measure; no line is added. The moments take the same factors.
            //
            // THE SCALING HAS A SOLUTION ONLY WHERE THE LINES CAN MEET THE TARGETS: a set of elements
            // whose lines all end on a set whose targets sum to less (a large element reached by a few
            // lines that land only on elements far smaller) is out of reach of any positive factors,
            // and the sweeps then drive the factors to zero and infinity. The sweeps are therefore
            // judged by the residual's own decrease, at the sweeps 16, 32, 64, ... (each checkpoint
            // against the one before, the doubling of the sweeps): the residual must be below the one
            // the sweeps began with (else the scaling DIVERGES: no solution), and it must still change
            // by more than BALANCE_GAIN (else it is FLAT: what the sweeps reached is the
            // answer, and the residual is reported); a factor that is not a finite positive number is
            // a divergence too. A cell whose scaling diverges is DECLARED and keeps its unbalanced
            // tables (every factor 1): no factor is clamped to make a sum come out. An element with a
            // target and no line at all has no row and takes no part (it is counted and declared).
            {
                std::vector<Real> scale(static_cast<std::size_t>(nodes), 1.0), row(static_cast<std::size_t>(nodes), 0.0);
                // The elements the balance acts on: a target and a row (a line at all).
                std::vector<char> active(static_cast<std::size_t>(nodes), 0);
                const auto row_of = [&](int s) {
                    const Column& col = column_of(s);
                    Real r = sink[static_cast<std::size_t>(s)];
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        r += col.arrive_tau[k] * scale[static_cast<std::size_t>(node_of(col.arrive[k]))];
                    }
                    for (std::size_t k = 0; k < col.out.size(); ++k) {
                        r += col.out_tau[k] * scale[static_cast<std::size_t>(node_of(col.out[k] + nA))];
                    }
                    return r;
                };
                // The rows at the current factors and their largest relative distance from the
                // targets (the active elements only; not finite when a row is not).
                const auto rows = [&]() {
                    Real worst = 0.0;
                    for (int s = 0; s < nodes; ++s) {
                        const Real r = row_of(s) * scale[static_cast<std::size_t>(s)];
                        row[static_cast<std::size_t>(s)] = r;
                        if (active[static_cast<std::size_t>(s)]) {
                            const Real d = std::abs(r / exact[static_cast<std::size_t>(s)] - 1.0);
                            if (!(d <= worst)) {
                                worst = d;  // also a d that is not a number
                            }
                        }
                    }
                    return worst;
                };
                for (int s = 0; s < nodes; ++s) {
                    active[static_cast<std::size_t>(s)] = exact[static_cast<std::size_t>(s)] > 0.0 && row_of(s) > 0.0 ? 1 : 0;
                }
                // THE SUPPORT GRAPH: the active elements, an edge where a table has a value. Its
                // connected components are balanced apart. A component with no sink weight and no odd
                // cycle (no self line: a bipartite one, the entries and the states a light goes
                // between) has a scaling only if the targets of its two sides agree: the rows of one
                // side sum to the columns of the other. A component that does not agree is DECLARED and
                // kept as the lines made it.
                std::vector<int> component(static_cast<std::size_t>(nodes), -1);
                std::vector<std::vector<int>> members;
                {
                    std::vector<char> side(static_cast<std::size_t>(nodes), 0);
                    std::vector<int> stack;
                    for (int root = 0; root < nodes; ++root) {
                        if (!active[static_cast<std::size_t>(root)] || component[static_cast<std::size_t>(root)] >= 0) {
                            continue;
                        }
                        const int id = static_cast<int>(members.size());
                        members.emplace_back();
                        bool grounded = false;
                        Real sum_side[2] = {0.0, 0.0};
                        component[static_cast<std::size_t>(root)] = id;
                        stack.assign(1, root);
                        while (!stack.empty()) {
                            const int s = stack.back();
                            stack.pop_back();
                            members[static_cast<std::size_t>(id)].push_back(s);
                            sum_side[static_cast<int>(side[static_cast<std::size_t>(s)])] += exact[static_cast<std::size_t>(s)];
                            grounded = grounded || sink[static_cast<std::size_t>(s)] > 0.0;
                            const Column& col = column_of(s);
                            const auto visit = [&](int t) {
                                if (!active[static_cast<std::size_t>(t)]) {
                                    return;
                                }
                                if (t == s) {
                                    grounded = true;  // a self line: an odd cycle
                                    return;
                                }
                                if (component[static_cast<std::size_t>(t)] < 0) {
                                    component[static_cast<std::size_t>(t)] = id;
                                    side[static_cast<std::size_t>(t)] = static_cast<char>(1 - side[static_cast<std::size_t>(s)]);
                                    stack.push_back(t);
                                } else if (side[static_cast<std::size_t>(t)] == side[static_cast<std::size_t>(s)]) {
                                    grounded = true;  // an odd cycle
                                }
                            };
                            for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                                visit(node_of(col.arrive[k]));
                            }
                            for (std::size_t k = 0; k < col.out.size(); ++k) {
                                visit(node_of(col.out[k] + nA));
                            }
                        }
                        if (!grounded && std::abs(sum_side[0] - sum_side[1]) > numerics().solve_stop * (sum_side[0] + sum_side[1])) {
                            // No scaling: the component is declared and its elements take no part.
                            for (const int s : members[static_cast<std::size_t>(id)]) {
                                active[static_cast<std::size_t>(s)] = 0;
                            }
                            tau.balance_components_declared += 1;
                            tau.balance_elements_declared += static_cast<long>(members[static_cast<std::size_t>(id)].size());
                            if (tau.balance_note.empty()) {
                                tau.balance_note = "a component of " + std::to_string(members[static_cast<std::size_t>(id)].size()) +
                                                   " elements has no sink and no odd cycle and the targets of its two sides are " +
                                                   std::to_string(sum_side[0]) + " and " + std::to_string(sum_side[1]);
                            }
                        }
                    }
                }
                tau.balance_residual_before = rows();
                Real worst = tau.balance_residual_before;
                int sweeps = 0;
                tau.balance_stop = 0;
                // The residual of each component at the factors as they stand.
                const auto component_worst = [&](std::vector<Real>* out) {
                    out->assign(members.size(), 0.0);
                    for (int s = 0; s < nodes; ++s) {
                        if (active[static_cast<std::size_t>(s)]) {
                            const Real d = std::abs(row[static_cast<std::size_t>(s)] / exact[static_cast<std::size_t>(s)] - 1.0);
                            Real& w = (*out)[static_cast<std::size_t>(component[static_cast<std::size_t>(s)])];
                            if (!(d <= w)) {
                                w = d;
                            }
                        }
                    }
                };
                std::vector<Real> component_start;
                component_worst(&component_start);
                std::string diverged_why;
                // The sweeps; where the scaling diverges, the components that diverge are declared
                // and kept as the lines made them, and the sweeps begin again on the others.
                for (;;) {
                    Real previous = worst;  // the residual at the checkpoint before
                    diverged_why.clear();
                    tau.balance_stop = 0;
                    sweeps = 0;
                    while (worst > BALANCE_TOLERANCE && tau.balance_stop == 0) {
                        // A sweep sets each factor in turn (the others as they stand) to the one
                        // that makes its own row exact, taken half way in the logarithm (the damping
                        // that keeps the symmetric scaling from oscillating).
                        Real moved = 0.0;
                        for (int s = 0; s < nodes; ++s) {
                            if (!active[static_cast<std::size_t>(s)]) {
                                continue;
                            }
                            const Real r = row_of(s);
                            const Real before = scale[static_cast<std::size_t>(s)];
                            const Real after = std::sqrt(before * (exact[static_cast<std::size_t>(s)] / r));
                            if (!(after > 0.0) || !std::isfinite(after)) {
                                diverged_why = "a factor is not a finite positive number after " + std::to_string(sweeps + 1) + " sweeps";
                                break;
                            }
                            moved = std::max(moved, Real(std::abs(after / before - 1.0)));
                            scale[static_cast<std::size_t>(s)] = after;
                        }
                        if (!diverged_why.empty()) {
                            break;
                        }
                        worst = rows();
                        ++sweeps;
                        if (!std::isfinite(worst)) {
                            diverged_why = "a row is not finite after " + std::to_string(sweeps) + " sweeps";
                            break;
                        }
                        if (worst <= BALANCE_TOLERANCE) {
                            break;
                        }
                        if (moved <= numerics().solve_stop) {
                            tau.balance_stop = 1;  // settled: no factor moves
                            break;
                        }
                        if (sweeps >= BALANCE_FIRST_CHECK && (sweeps & (sweeps - 1)) == 0) {
                            if (!(worst < tau.balance_residual_before)) {
                                diverged_why = "the residual " + std::to_string(worst) + " is not below its start " +
                                               std::to_string(tau.balance_residual_before) + " after " +
                                               std::to_string(sweeps) + " sweeps";
                                break;
                            }
                            if (sweeps > BALANCE_FIRST_CHECK && previous - worst <= BALANCE_GAIN) {
                                tau.balance_stop = 2;  // flat: the doubling of the sweeps gained less than BALANCE_GAIN
                                break;
                            }
                            previous = worst;
                        }
                    }
                    if (diverged_why.empty() && tau.balance_stop == 2) {
                        // Flat. A component that is flat ABOVE the residual a converging sweep reaches
                        // (the sub-geometric tail ends near BALANCE_GAIN) is stuck: the support has no
                        // total support, only an approximate scaling exists and its factors grow without
                        // bound. Such a component has no solution.
                        std::vector<Real> now;
                        component_worst(&now);
                        for (const Real w : now) {
                            if (w > BALANCE_STUCK) {
                                diverged_why = "flat at the residual " + std::to_string(w) + " after " +
                                               std::to_string(sweeps) + " sweeps (only an approximate scaling exists)";
                                break;
                            }
                        }
                    }
                    if (diverged_why.empty()) {
                        break;
                    }
                    // Which components diverge: those whose own residual is not below where it began
                    // (a factor not finite: those with such a factor).
                    std::vector<char> bad(members.size(), 0);
                    {
                        std::vector<Real> now;
                        component_worst(&now);
                        for (std::size_t c = 0; c < members.size(); ++c) {
                            bad[c] = !(now[c] < component_start[c]) || (tau.balance_stop == 2 && now[c] > BALANCE_STUCK) ? 1 : 0;
                        }
                        for (int s = 0; s < nodes; ++s) {
                            if (active[static_cast<std::size_t>(s)] &&
                                !(scale[static_cast<std::size_t>(s)] > 0.0 && std::isfinite(scale[static_cast<std::size_t>(s)]))) {
                                bad[static_cast<std::size_t>(component[static_cast<std::size_t>(s)])] = 1;
                            }
                        }
                    }
                    bool any = false;
                    for (const char c : bad) {
                        any = any || c != 0;
                    }
                    std::fill(scale.begin(), scale.end(), Real(1.0));
                    for (std::size_t c = 0; c < members.size(); ++c) {
                        if (any && !bad[c]) {
                            continue;
                        }
                        bool live = false;
                        for (const int s : members[c]) {
                            live = live || active[static_cast<std::size_t>(s)];
                            active[static_cast<std::size_t>(s)] = 0;
                        }
                        if (live) {
                            tau.balance_components_declared += 1;
                            tau.balance_elements_declared += static_cast<long>(members[c].size());
                        }
                    }
                    if (tau.balance_note.empty()) {
                        tau.balance_note = diverged_why;
                    }
                    worst = rows();
                    bool left = false;
                    for (const char a : active) {
                        left = left || a != 0;
                    }
                    if (!left) {
                        break;
                    }
                }
                // NO SOLUTION (3) where a component was declared; the others stand as the sweeps ended.
                if (tau.balance_components_declared > 0) {
                    tau.balance_stop = 3;
                }
                tau.balance_sweeps = sweeps;
                tau.balance_residual = worst;
                {
                    // The residual weighted by the measure: sum |row - exact| over sum exact.
                    Real off = 0.0, total = 0.0;
                    for (int s = 0; s < nodes; ++s) {
                        if (!active[static_cast<std::size_t>(s)]) {
                            continue;
                        }
                        off += std::abs(row[static_cast<std::size_t>(s)] - exact[static_cast<std::size_t>(s)]);
                        total += exact[static_cast<std::size_t>(s)];
                    }
                    tau.balance_residual_weighted = total > 0.0 ? off / total : 0.0;
                    // The mass no row matches, in absolute terms (the measure of the elements the
                    // scaling leaves off their target).
                    tau.balance_unmatched_mass = off;
                }
                // How far the declared elements' rows stand from their targets (the tables as the lines
                // made them).
                for (int s = 0; s < nodes; ++s) {
                    if (!active[static_cast<std::size_t>(s)] && component[static_cast<std::size_t>(s)] >= 0) {
                        tau.balance_declared_residual = std::max<Real>(
                            tau.balance_declared_residual,
                            std::abs(row[static_cast<std::size_t>(s)] / exact[static_cast<std::size_t>(s)] - 1.0));
                    }
                }
                Real lo = 1.0, hi = 1.0;
                for (int s = 0; s < nodes; ++s) {
                    if (active[static_cast<std::size_t>(s)]) {
                        lo = std::min(lo, scale[static_cast<std::size_t>(s)]);
                        hi = std::max(hi, scale[static_cast<std::size_t>(s)]);
                    } else if (exact[static_cast<std::size_t>(s)] > 0.0 && component[static_cast<std::size_t>(s)] < 0) {
                        (s < nin ? tau.balance_unscaled_entries : tau.balance_unscaled_states) += 1;
                    }
                }
                tau.balance_factor_min = lo;
                tau.balance_factor_max = hi;
                for (int s = 0; s < nodes; ++s) {
                    Column& col = column_of(s);
                    const Real ss = scale[static_cast<std::size_t>(s)];
                    col.nu = 0.0;
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        const Real f = ss * scale[static_cast<std::size_t>(node_of(col.arrive[k]))];
                        col.arrive_tau[k] *= f;
                        for (Real& q : col.arrive_mom[k]) {
                            q *= f;
                        }
                        col.nu += col.arrive_tau[k];
                    }
                    for (std::size_t k = 0; k < col.out.size(); ++k) {
                        const Real f = ss * scale[static_cast<std::size_t>(node_of(col.out[k] + nA))];
                        col.out_tau[k] *= f;
                        for (Real& q : col.out_mom[k]) {
                            q *= f;
                        }
                        col.nu += col.out_tau[k];
                    }
                    sink[static_cast<std::size_t>(s)] *= ss;
                    for (Real& q : sink_mom[static_cast<std::size_t>(s)]) {
                        q *= ss;
                    }
                }
            }
            std::vector<Real> row_ratio(static_cast<std::size_t>(nodes), 0.0);
            for (int s = 0; s < nin + nL; ++s) {
                Column& col = column_of(s);
                col.sink = sink[static_cast<std::size_t>(s)];
                col.sink_mom = sink_mom[static_cast<std::size_t>(s)];
                col.nu += col.sink;
                row_ratio[static_cast<std::size_t>(s)] =
                    exact[static_cast<std::size_t>(s)] > 0.0 ? col.nu / exact[static_cast<std::size_t>(s)] : Real(0.0);
                if (col.nu > 0.0) {
                    // The moments about the mean place of the element's lines: the raw sums less
                    // the weight times the mean, so that over every destination and the sink they
                    // add to zero (the correction moves light and makes none).
                    Moment total = col.sink_mom;
                    for (const Moment& mm : col.arrive_mom) {
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            total[q] += mm[q];
                        }
                    }
                    for (const Moment& mm : col.out_mom) {
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            total[q] += mm[q];
                        }
                    }
                    Moment mean{};
                    for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                        mean[q] = total[q] / col.nu;
                    }
                    col.mean = mean;
                    if (s < nin) {
                        const std::size_t piece = static_cast<std::size_t>(entries.in_ref[static_cast<std::size_t>(s)].piece);
                        col.exact_mean = Moment{piece_centroid[piece].x, piece_centroid[piece].y, 0.0, 0.0, 0.0};
                    }
                    const auto centre = [&](Moment& mm, Real weight) {
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            mm[q] -= weight * mean[q];
                        }
                    };
                    for (std::size_t k2 = 0; k2 < col.arrive.size(); ++k2) {
                        centre(col.arrive_mom[k2], col.arrive_tau[k2]);
                    }
                    for (std::size_t k2 = 0; k2 < col.out.size(); ++k2) {
                        centre(col.out_mom[k2], col.out_tau[k2]);
                    }
                    centre(col.sink_mom, col.sink);
                    for (Real& v : col.arrive_tau) {
                        v /= col.nu;
                    }
                    for (Real& v : col.out_tau) {
                        v /= col.nu;
                    }
                    col.sink /= col.nu;
                }
            }

            if (counts.report) {
                const SlotGraph graph = slot_graph(tau, nin, nodes, nA, node_of);
                std::vector<Real> transfer(graph.to.size(), 0.0), lost(static_cast<std::size_t>(nodes), 0.0);
                std::vector<char> klass(static_cast<std::size_t>(nodes), 0);
                long unmatched = 0;
                for (int s = 0; s < nodes; ++s) {
                    const Column& col = column_of(s);
                    int slot = graph.start[static_cast<std::size_t>(s)];
                    for (const Real v : col.arrive_tau) {
                        transfer[static_cast<std::size_t>(slot++)] = v;
                    }
                    for (const Real v : col.out_tau) {
                        transfer[static_cast<std::size_t>(slot++)] = v;
                    }
                    klass[static_cast<std::size_t>(s)] =
                        s < nin ? 0 : patches.patch(patches.patch_of_leaving(s - nin)).box ? 2 : 1;
                }
                for (const int back : graph.rev) {
                    unmatched += back < 0 ? 1 : 0;
                }
                tau.report = table_report(graph, exact, row_ratio, element_segments, element_largest, klass, transfer, lost,
                                          unmatched);
            }
            // The material's matrix: a column of B by arriving state, the law's leaving lines
            // over the weight that arrived there; a uniform side's is the mean albedo of what
            // arrived (the patch's area mean where nothing did).
            tau.matrix_x.assign(static_cast<std::size_t>(nA), {});
            tau.matrix_z.assign(static_cast<std::size_t>(nA), {});
            tau.arrived = arrived;
            for (int a = 0; a < nA; ++a) {
                const int p = patches.patch_of_arriving(a);
                const Patch& P = patches.patch(p);
                if (P.uniform) {
                    const Real w = arrived[static_cast<std::size_t>(a)];
                    const Colour rho = w > 0.0 ? (1.0 / w) * albedo[static_cast<std::size_t>(a)] : P.rho;
                    tau.matrix_x[static_cast<std::size_t>(a)].push_back({patches.leaving_first(p), rho});
                    tau.matrix_z[static_cast<std::size_t>(a)].push_back({patches.leaving_first(p), rho});
                }
            }
            // The boxes of a medium whose phase function is not isotropic: B = albedo times the
            // phase function averaged over the squares of the sphere.
            if (patches.sigma() > 0.0 && patches.medium_g() != 0.0) {
                const SphereSquares sphere(K, counts.l_u);
                const std::vector<std::vector<Real>> F = sphere.scatter_matrix(patches.medium_g());
                const Colour albedo = patches.medium_albedo();
                for (int p = 0; p < patches.count(); ++p) {
                    if (!patches.patch(p).box) {
                        continue;
                    }
                    for (int k = 0; k < sphere.count(); ++k) {
                        auto& column = tau.matrix_z[static_cast<std::size_t>(patches.arriving_first(p) + k)];
                        for (int kp = 0; kp < sphere.count(); ++kp) {
                            const Real f = F[static_cast<std::size_t>(kp)][static_cast<std::size_t>(k)];
                            if (f > 0.0) {
                                column.push_back({patches.leaving_first(p) + kp, f * albedo});
                                tau.matrix_x[static_cast<std::size_t>(patches.arriving_first(p) + k)].push_back(
                                    {patches.leaving_first(p) + kp, f * albedo});
                            }
                        }
                    }
                }
            }
            for (const auto& [key, v] : law) {
                const int l = static_cast<int>(key >> 32), a = static_cast<int>(key & 0xFFFFFFFFULL);
                const Real w = arrived[static_cast<std::size_t>(a)] - arrived_x[static_cast<std::size_t>(a)];
                if (w > 0.0) {
                    tau.matrix_z[static_cast<std::size_t>(a)].push_back({l, (1.0 / w) * v});
                }
            }
            for (const auto& [key, v] : law_x) {
                const int l = static_cast<int>(key >> 32), a = static_cast<int>(key & 0xFFFFFFFFULL);
                const Real w = arrived_x[static_cast<std::size_t>(a)];
                if (w > 0.0) {
                    tau.matrix_x[static_cast<std::size_t>(a)].push_back({l, (1.0 / w) * v});
                }
            }
            return tau;
        }

    }  // namespace detail

}  // namespace bolt
