#include "bolt/unified/build_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t FIELD_STREAM = 2ULL << 60;
        // What the jitter's numbers decide (event 0 of a ray; a walk's are events >=
        // 1).
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;

        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // A thread's accumulator of one column over the cell's out-entries: a flat
        // array and the list of the entries touched.
        struct Column {
            std::vector<Colour> value;
            std::vector<char> seen;
            std::vector<int> touched;
            explicit Column(int out_count)
                : value(static_cast<std::size_t>(out_count)),
                  seen(static_cast<std::size_t>(out_count), 0) {}
            void add(int out, Colour w) {
                const std::size_t o = static_cast<std::size_t>(out);
                if (!seen[o]) {
                    seen[o] = 1;
                    touched.push_back(out);
                }
                value[o] = value[o] + w;
            }
            // The column as (row, value) in increasing row, and the accumulator
            // cleared.
            void take(std::vector<int>& rows, std::vector<Colour>& vals) {
                std::sort(touched.begin(), touched.end());
                for (const int o : touched) {
                    rows.push_back(o);
                    vals.push_back(value[static_cast<std::size_t>(o)]);
                    value[static_cast<std::size_t>(o)] = {};
                    seen[static_cast<std::size_t>(o)] = 0;
                }
                touched.clear();
            }
        };

        struct Fate {
            Colour absorbed{}, cut{}, lost{};
            // The weight that reached an out-entry (kept and mixed together).
            Colour landed{};
            // The calls the column's lines made of the ray part: answers (the segments:
            // a line's way from one answer to the next) and line draws.
            long answers = 0, draws = 0;
        };

        // One line of a walk and the events it has had.
        struct Pending {
            Line line;
            int events = 0;
            // The line has gone through a field-law line (i = n of an event) at least
            // once: what it brings to an out-entry is mixed.
            bool mixed = false;
        };

        // The walk of one starting line through the cell's ray part: to a pass
        // (deposited at its out-entry), an end, an emitter, or the cut. An event's
        // lines are all followed: the ray part's own n and the field part's one line (i
        // = n) drawn by the cell's law with numbers keyed by the line.
        void walk(const RayPart& rays, const EntryLocator& locator, const Line& start,
                  int max_events, Column& kept, Column& mixed, Fate& fate) {
            Discard row;
            const Real floor = numerics().walk_cut_weight * largest(start.weight);
            std::vector<Pending> stack;
            stack.push_back({start, 0});
            while (!stack.empty()) {
                const Pending cur = stack.back();
                stack.pop_back();
                const Answer a = rays.answer(cur.line, row);
                ++fate.answers;
                switch (a.kind) {
                case Answer::Kind::PASS: {
                    const int out = locator.find(a.face, a.st, a.direction);
                    if (out < 0) {
                        fate.lost = fate.lost + a.weight;
                    } else {
                        (cur.mixed ? mixed : kept).add(out, a.weight);
                        fate.landed = fate.landed + a.weight;
                    }
                    fate.absorbed = fate.absorbed + (cur.line.weight - a.weight);
                    break;
                }
                case Answer::Kind::ENDED:
                case Answer::Kind::EMIT:
                    fate.absorbed = fate.absorbed + cur.line.weight;
                    break;
                case Answer::Kind::EVENT: {
                    Colour total{};
                    for (int i = 0; i <= a.lines; ++i) {
                        const std::uint64_t e = static_cast<std::uint64_t>(cur.events);
                        const std::uint64_t key = mix64(cur.line.key ^ (e << 20) ^ i);
                        ++fate.draws;
                        const LineDraw d =
                            rays.line(a.handle, i,
                                      {keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_U),
                                       keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_V)});
                        const Colour w = cur.line.weight * d.weight;
                        total = total + w;
                        if (largest(w) <= floor || cur.events + 1 >= max_events) {
                            fate.cut = fate.cut + w;
                            continue;
                        }
                        Line next;
                        next.start = Line::Start::LEAVE;
                        next.carries = cur.line.carries;
                        next.handle = a.handle;
                        next.origin = d.origin;
                        next.direction = d.direction;
                        next.weight = w;
                        next.channel = cur.line.channel;
                        next.key = key;
                        stack.push_back(
                            {next, cur.events + 1, cur.mixed || i == a.lines});
                    }
                    fate.absorbed = fate.absorbed + (cur.line.weight - total);
                    break;
                }
                }
            }
        }

        // The area-preserving map of the unit square onto the triangle (a, b, c).
        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, Real u, Real v) {
            const Real su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

        // One stratum of a piece's positions: a sub-cell (x, y) of k x k of the
        // triangle (a, b, c), with its weight (an area).
        struct Stratum {
            Vec2 a, b, c;
            int x = 0, y = 0, k = 1;
            Real weight = 0.0;
        };

        // The area of the leaf a piece lies in, in the cell's frame.
        Real leaf_area(const FaceGeometry& g, const EntryPiece& pc) {
            Vec2 lo, hi;
            bounds(g.polygon, lo, hi);
            const Real cell =
                (hi.x - lo.x) / g.grid.nu * ((hi.y - lo.y) / g.grid.nv) * g.scale();
            return cell / std::pow(4.0, pc.leaf.level);
        }

        // The strata of a piece's positions: each convex polygon cut into a fan of
        // triangles; triangle t gets k_t x k_t sub-cells, k_t = max(1, round(l_p
        // sqrt(A_t / A_leaf))), each a stratum of weight A_t / k_t^2 (the weights sum
        // to the piece's area). A line takes its position by jittering inside its
        // stratum (stratum_point) with numbers of its own: no two lines share a
        // position.
        std::vector<Stratum> piece_strata(const FaceGeometry& g, const EntryPiece& pc,
                                          int l_p) {
            const Real leaf = leaf_area(g, pc);
            std::vector<Stratum> out;
            for (const Polygon& poly : pc.polygons) {
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Vec2 a = poly[0], b = poly[i], c = poly[i + 1];
                    const Real area_t = 0.5 * std::abs(cross(b - a, c - a)) * g.scale();
                    if (area_t == 0.0) {
                        continue;
                    }
                    const int k = std::max(1, static_cast<int>(std::lround(
                                                  l_p * std::sqrt(area_t / leaf))));
                    const Real w = area_t / (static_cast<Real>(k) * k);
                    for (int y = 0; y < k; ++y) {
                        for (int x = 0; x < k; ++x) {
                            out.push_back({a, b, c, x, y, k, w});
                        }
                    }
                }
            }
            return out;
        }

        // The point of a stratum jittered by the line's own numbers.
        Vec2 stratum_point(const Stratum& t, std::uint64_t stream, std::uint64_t ray) {
            const Real u =
                (t.x + keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U)) / t.k;
            const Real v =
                (t.y + keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V)) / t.k;
            return triangle_map(t.a, t.b, t.c, u, v);
        }

        // The key of a piece's rays: the run's stream, its face, grid cell and rank
        // among the pieces of its grid cell.
        std::uint64_t piece_stream(const CellEntries& entries, std::size_t p,
                                   std::uint64_t run, int rank) {
            const EntryPiece& pc = entries.pieces[p];
            std::uint64_t h = mix64(FIELD_STREAM ^ run);
            h = mix64(h ^ static_cast<std::uint64_t>(pc.face));
            h = mix64(h ^ static_cast<std::uint64_t>(pc.iu));
            h = mix64(h ^ static_cast<std::uint64_t>(pc.iv));
            return mix64(h ^ static_cast<std::uint64_t>(rank));
        }

        // Every piece's rank among the pieces of its grid cell, in the entries' order.
        std::vector<int> ranks(const CellEntries& entries) {
            std::map<std::array<int, 3>, int> next;
            std::vector<int> out;
            for (const EntryPiece& pc : entries.pieces) {
                out.push_back(next[{pc.face, pc.iu, pc.iv}]++);
            }
            return out;
        }

    }  // namespace

    BuiltFieldPart build_field_part(const UnifiedCell& cell, const CellEntries& entries,
                                    const FieldBuildCounts& counts) {
        if (!cell.rays.present()) {
            throw std::invalid_argument("build_field_part: the cell has no ray part");
        }
        if (counts.l_p < 1 || counts.l_d < 1 || counts.max_events < 1) {
            throw std::invalid_argument(
                "build_field_part: the counts must be at least 1");
        }
        const EntryLocator locator(cell.geometry, entries);
        const int n_in = entries.in_count(), n_out = entries.out_count();
        const int n_pieces = static_cast<int>(entries.pieces.size());
        const int K = cell.geometry.K;
        const std::vector<int> rank = ranks(entries);
        BuiltFieldPart built;
        built.losses.absorbed.assign(static_cast<std::size_t>(n_in), {});
        built.losses.cut = built.losses.absorbed;
        built.losses.lost = built.losses.absorbed;
        built.rays.assign(static_cast<std::size_t>(n_in), 0);
        built.answers.assign(static_cast<std::size_t>(n_in), 0);
        built.column_se.assign(static_cast<std::size_t>(n_in), Colour{});
        // By in-entry: the column of what arrived kept and of what arrived mixed.
        std::vector<std::vector<int>> kept_rows(static_cast<std::size_t>(n_in)),
            mixed_rows(static_cast<std::size_t>(n_in));
        std::vector<std::vector<Colour>> kept_vals(static_cast<std::size_t>(n_in)),
            mixed_vals(static_cast<std::size_t>(n_in));
        long total_rays = 0, total_answers = 0, total_draws = 0;
#pragma omp parallel reduction(+ : total_rays, total_answers, total_draws)
        {
            Column kept(n_out), mixed(n_out);
#pragma omp for schedule(dynamic, 1)
            for (int p = 0; p < n_pieces; ++p) {
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(p)];
                const FaceGeometry& face =
                    cell.geometry.faces[static_cast<std::size_t>(pc.face)];
                const Frame frame = face.frame();
                const std::uint64_t base =
                    piece_stream(entries, static_cast<std::size_t>(p), counts.stream,
                                 rank[static_cast<std::size_t>(p)]);
                const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p);
                const EntryGroup group = entries.in_group[static_cast<std::size_t>(p)];
                for (int k = 0; k < K * K; ++k) {
                    const int e = group.first + k;
                    const std::uint64_t stream =
                        mix64(base ^ static_cast<std::uint64_t>(k));
                    // Every line has its own position and direction (jittered inside
                    // its stratum and sub-square by its own numbers): lines and columns
                    // sample independently, so the error of a sum over them is the sum
                    // of their errors. (A position shared by a column's lines, or by
                    // the columns of a piece, puts one position error into all of them:
                    // a block's sum then has up to K^2 l_d^2 times the binomial
                    // variance where the position decides the landing, as on a thin
                    // box.)
                    Real total = 0.0;
                    for (const Stratum& wp : strata) {
                        total += wp.weight;
                    }
                    Fate fate;
                    std::uint64_t ray = 0;
                    // The sums that give the sampling error of the column's total
                    // weight (per channel): each line is an independent draw of the
                    // share its stratum stands for, so the variance of the total is
                    // estimated by sum (x - s y)^2 with y the weighted mean of x / s.
                    Real sxx[3] = {0, 0, 0}, sxs[3] = {0, 0, 0}, sss = 0.0;
                    Colour sx{};
                    for (const Stratum& wp : strata) {
                        const Real each = wp.weight / (total * counts.l_d * counts.l_d);
                        for (int b = 0; b < counts.l_d; ++b) {
                            for (int a = 0; a < counts.l_d; ++a, ++ray) {
                                const Vec2 s{
                                    (k % K + (a + keyed_uniform(stream, ray, 0,
                                                                PURPOSE_SQUARE_U)) /
                                                 counts.l_d) /
                                        K,
                                    (k / K + (b + keyed_uniform(stream, ray, 0,
                                                                PURPOSE_SQUARE_V)) /
                                                 counts.l_d) /
                                        K};
                                Line line;
                                line.start = Line::Start::ENTER;
                                line.face = pc.face;
                                line.st = stratum_point(wp, stream, ray);
                                line.origin = face.point(line.st);
                                line.direction = face_square_direction(frame, s, false);
                                line.weight = {each, each, each};
                                line.key = mix64(stream ^ ray);
                                const Colour before = fate.landed;
                                walk(cell.rays, locator, line, counts.max_events, kept,
                                     mixed, fate);
                                const Colour x = fate.landed - before;
                                for (int ch = 0; ch < 3; ++ch) {
                                    sxx[ch] += x[ch] * x[ch];
                                    sxs[ch] += x[ch] * each;
                                }
                                sss += each * each;
                                sx = sx + x;
                            }
                        }
                    }
                    const std::size_t ce = static_cast<std::size_t>(e);
                    kept.take(kept_rows[ce], kept_vals[ce]);
                    mixed.take(mixed_rows[ce], mixed_vals[ce]);
                    built.losses.absorbed[ce] = fate.absorbed;
                    built.losses.cut[ce] = fate.cut;
                    built.losses.lost[ce] = fate.lost;
                    built.rays[ce] = static_cast<int>(ray);
                    {
                        // y = sum x / sum s (the shares sum to 1); the error of the
                        // total is sqrt(sum x^2 - 2 y sum x s + y^2 sum s^2).
                        Colour se{};
                        for (int ch = 0; ch < 3; ++ch) {
                            const Real y = sx[ch];
                            const Real v = sxx[ch] - 2.0 * y * sxs[ch] + y * y * sss;
                            (ch == 0   ? se.x
                             : ch == 1 ? se.y
                                       : se.z) = std::sqrt(std::max<Real>(0.0, v));
                        }
                        built.column_se[ce] = se;
                    }
                    built.answers[ce] = fate.answers;
                    total_rays += static_cast<long>(ray);
                    total_answers += fate.answers;
                    total_draws += fate.draws;
                }
            }
        }
        built.total_rays = total_rays;
        built.total_answers = total_answers;
        built.total_line_draws = total_draws;
        std::vector<int> group_of_column(static_cast<std::size_t>(n_in));
        for (int e = 0; e < n_in; ++e) {
            group_of_column[static_cast<std::size_t>(e)] =
                entries.in_ref[static_cast<std::size_t>(e)].piece;
        }
        // Two blocks: what no field-law line touched (passes and ray lines: KEPT,
        // first) and the rest (MIXED); their sum is the table of the whole operator.
        const auto block_of = [&](const std::vector<std::vector<int>>& r,
                                  const std::vector<std::vector<Colour>>& v,
                                  Arrival arrival) {
            std::vector<int> rows, cols;
            std::vector<Colour> vals;
            for (int e = 0; e < n_in; ++e) {
                const std::size_t ce = static_cast<std::size_t>(e);
                for (std::size_t j = 0; j < r[ce].size(); ++j) {
                    rows.push_back(r[ce][j]);
                    cols.push_back(e);
                    vals.push_back(v[ce][j]);
                }
            }
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.arrival = arrival;
            block.payload =
                make_sparse_block(rows, cols, vals, group_of_column, n_pieces);
            return block;
        };
        built.part.blocks.push_back(block_of(kept_rows, kept_vals, Arrival::KEPT));
        built.part.blocks.push_back(block_of(mixed_rows, mixed_vals, Arrival::MIXED));
        return built;
    }

    namespace {

        // The words of a key.
        class Words {
        public:
            std::vector<std::uint64_t> out;
            void put(std::uint64_t w) { out.push_back(w); }
            void put(int i) { out.push_back(static_cast<std::uint64_t>(i)); }
            void put(Real r) {
                std::uint64_t w = 0;
                std::memcpy(&w, &r, sizeof(Real));
                out.push_back(w);
            }
            void put(Vec3 v) {
                put(v.x);
                put(v.y);
                put(v.z);
            }
            void put(Vec2 v) {
                put(v.x);
                put(v.y);
            }
            void put(const ConvexSet& s) {
                put(static_cast<int>(s.size()));
                for (const Polygon& poly : s) {
                    put(static_cast<int>(poly.size()));
                    for (const Vec2& v : poly) {
                        put(v);
                    }
                }
            }
        };

    }  // namespace

    FieldKey field_key(const UnifiedCell& cell, const CellEntries& entries,
                       const FieldBuildCounts& counts) {
        Words w;
        w.put(
            cell.declaration.content != 0
                ? cell.declaration.content
                : static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&cell)));
        w.put(counts.l_p);
        w.put(counts.l_d);
        w.put(counts.max_events);
        w.put(counts.stream);
        w.put(cell.geometry.K);
        w.put(static_cast<int>(cell.geometry.faces.size()));
        for (const FaceGeometry& f : cell.geometry.faces) {
            w.put(f.origin);
            w.put(f.eu);
            w.put(f.ev);
            w.put(f.hand);
            ConvexSet one;
            one.push_back(f.polygon);
            w.put(one);
            w.put(f.grid.nu);
            w.put(f.grid.nv);
            w.put(static_cast<int>(f.grid.leaves.size()));
            for (const auto& cellLeaves : f.grid.leaves) {
                w.put(static_cast<int>(cellLeaves.size()));
                for (const GridLeaf& l : cellLeaves) {
                    w.put(l.level);
                    w.put(l.x);
                    w.put(l.y);
                }
            }
            w.put(f.blocked);
        }
        w.put(static_cast<int>(entries.pieces.size()));
        for (const EntryPiece& pc : entries.pieces) {
            w.put(pc.face);
            w.put(pc.iu);
            w.put(pc.iv);
            w.put(pc.leaf.level);
            w.put(pc.leaf.x);
            w.put(pc.leaf.y);
            w.put(pc.polygons);
            w.put(pc.area);
        }
        return {std::move(w.out)};
    }

    std::shared_ptr<const BuiltFieldPart>
    FieldCache::get(const UnifiedCell& cell, const CellEntries& entries,
                    const FieldBuildCounts& counts) {
        const FieldKey key = field_key(cell, entries, counts);
        const auto it = built_.find(key);
        if (it != built_.end()) {
            ++hits;
            return it->second;
        }
        ++misses;
        auto made = std::make_shared<const BuiltFieldPart>(
            build_field_part(cell, entries, counts));
        built_.emplace(key, made);
        lines += made->total_rays;
        answers += made->total_answers;
        line_draws += made->total_line_draws;
        return made;
    }

}  // namespace bolt
