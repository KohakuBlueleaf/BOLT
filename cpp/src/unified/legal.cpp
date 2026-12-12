#include "bolt/unified/legal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace {

        using Key = std::tuple<int, int, int>;  // set kind, set index, unknown index

        Key key_of(const Unknown& u) {
            return {static_cast<int>(u.set.kind), u.set.index, u.index};
        }

        class Record : public Receiver {
        public:
            std::map<Key, Colour> row;
            void add(const Unknown& unknown, Colour weight) override {
                Colour& r = row[key_of(unknown)];
                r = r + weight;
            }
        };

        Real channel(Colour c, int i) {
            return i == 0 ? c.x : i == 1 ? c.y : c.z;
        }
        Real least(Colour c) {
            return std::min({c.x, c.y, c.z});
        }
        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // What a line was answered, with the row it wrote.
        struct Observed {
            Answer answer;
            Record record;
        };

        Observed observe(const RayPart& rays, const Line& line) {
            Observed o;
            o.answer = rays.answer(line, o.record);
            return o;
        }

        // The worst ratio of |x - s y| to tol (|x| + |s y|) over the channels, merged
        // into *worst.
        void compare(Colour x, Colour y, Real s, Real tol, Real* worst) {
            for (int c = 0; c < 3; ++c) {
                const Real a = channel(x, c), b = s * channel(y, c);
                const Real denom = std::abs(a) + std::abs(b);
                if (denom > 0.0) {
                    *worst = std::max(*worst, std::abs(a - b) / (tol * denom));
                }
            }
        }

        // x equals s y in every compared field of two observations of one line; a kind
        // or a face that differs is an infinite ratio.
        void compare_observed(const Observed& x, const Observed& y, Real s, Real tol,
                              Real* worst) {
            const Answer& a = x.answer;
            const Answer& b = y.answer;
            const Real inf = std::numeric_limits<Real>::infinity();
            if (a.kind != b.kind || a.face != b.face || a.lines != b.lines) {
                *worst = inf;
                return;
            }
            const Real dd = std::abs(a.distance - b.distance);
            if (dd > tol * (std::abs(a.distance) + std::abs(b.distance))) {
                *worst = inf;
            }
            compare(a.weight, b.weight, s, tol, worst);
            compare(a.radiance, b.radiance, s, tol, worst);
            if (a.value.has_value() != b.value.has_value()) {
                *worst = inf;
            } else if (a.value) {
                compare(*a.value, *b.value, s, tol, worst);
            }
            if (x.record.row.size() != y.record.row.size()) {
                *worst = inf;
                return;
            }
            for (const auto& [k, v] : x.record.row) {
                const auto it = y.record.row.find(k);
                if (it == y.record.row.end()) {
                    *worst = inf;
                    return;
                }
                compare(v, it->second, s, tol, worst);
            }
        }

        Real noise(Real t, int n) {
            if (n <= 0) {
                return 0.0;
            }
            const Real tc = std::min<Real>(1.0, std::max<Real>(0.0, t));
            const Real p = (tc * n + 1.0) / (n + 2.0);
            return std::sqrt(p * (1.0 - p) / n);
        }

        using Table = std::map<std::pair<int, int>, Colour>;  // (row, column)

        // The sums of a difference by (in-face, out-face) block, with their variances:
        // the element-wise comparison cannot see a bias of a few percent hidden in the
        // scatter of single small entries, the sum over a block can.
        struct Blocks {
            std::map<std::pair<int, int>, Real> delta, variance;
            void add(int in_face, int out_face, Real d, Real v) {
                delta[{in_face, out_face}] += d;
                variance[{in_face, out_face}] += v;
            }
            // The worst |sum| over its standard deviation (rounding allowance `slack`
            // times the scale `scale` taken off first).
            Real worst_z(Real slack) const {
                Real w = 0.0;
                for (const auto& [k, d] : delta) {
                    const Real v = variance.at(k);
                    const Real dev = std::max<Real>(0.0, std::abs(d) - slack);
                    if (dev > 0.0) {
                        w = std::max(w, v > 0.0
                                            ? dev / std::sqrt(v)
                                            : std::numeric_limits<Real>::infinity());
                    }
                }
                return w;
            }
        };

        // The sampling variance of the block sums of a table over its in-entries: for
        // each (in-face, out-face, channel), the sum over the columns i of the face of
        // nu_i^2 p (1 - p) (1 / n_i + 1 / m_i), p the column's sum over the out-face
        // (the multinomial variance of the column's lines landing in that face), n_i
        // the lines that made the table and m_i those of a second table compared with
        // it (0: none).
        using BlockVariance = std::map<std::tuple<int, int, int>, Real>;
        BlockVariance block_variance(const std::map<std::pair<int, int>, Colour>& t,
                                     const CellEntries& e, const std::vector<int>& n,
                                     const std::vector<int>& m) {
            std::map<std::tuple<int, int, int>, Colour>
                p;  // (in-entry, in-face, out-face)
            for (const auto& [rc, v] : t) {
                const int i = rc.second;
                const int fi =
                    e.pieces[static_cast<std::size_t>(
                                 e.in_ref[static_cast<std::size_t>(i)].piece)]
                        .face;
                const int fo =
                    e.pieces[static_cast<std::size_t>(
                                 e.out_ref[static_cast<std::size_t>(rc.first)].piece)]
                        .face;
                Colour& c = p[{i, fi, fo}];
                c = c + v;
            }
            BlockVariance out;
            for (const auto& [k, c] : p) {
                const int i = std::get<0>(k);
                const Real nu = e.in_measure[static_cast<std::size_t>(i)];
                for (int ch = 0; ch < 3; ++ch) {
                    const Real pc =
                        std::min<Real>(1.0, std::max<Real>(0.0, channel(c, ch)));
                    Real inv = 0.0;
                    if (!n.empty() && n[static_cast<std::size_t>(i)] > 0) {
                        inv += Real(1.0) / n[static_cast<std::size_t>(i)];
                    }
                    if (!m.empty() && m[static_cast<std::size_t>(i)] > 0) {
                        inv += Real(1.0) / m[static_cast<std::size_t>(i)];
                    }
                    out[{std::get<1>(k), std::get<2>(k), ch}] +=
                        nu * nu * pc * (1.0 - pc) * inv;
                }
            }
            return out;
        }

        // The field part's blocks from the in-entries to the out-entries as one table;
        // the column sums of every block from every set; whether a format could not be
        // read.
        struct Gathered {
            Table in_out;
            std::map<std::tuple<int, int, int>, Colour> column_sum;
            Real smallest = std::numeric_limits<Real>::infinity();
            bool unsupported = false;
            // Some KEPT block holds a value above 0.
            bool kept_nonzero = false;
            // By in-entry: the largest channel of the KEPT values of its column (the
            // blocks that go from the in-entries).
            std::map<int, Real> kept_in;
        };

        Gathered gather(const FieldPart& field) {
            Gathered g;
            for (const Block& b : field.blocks) {
                const bool in_out =
                    b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT;
                const auto put = [&](int row, int col, Colour v) {
                    g.smallest = std::min(g.smallest, least(v));
                    g.kept_nonzero = g.kept_nonzero ||
                                     (b.arrival == Arrival::KEPT && largest(v) > 0.0);
                    if (b.arrival == Arrival::KEPT && b.from.kind == SetKind::IN &&
                        largest(v) > 0.0) {
                        g.kept_in[col] += largest(v);
                    }
                    Colour& s = g.column_sum[{static_cast<int>(b.from.kind),
                                              b.from.index, col}];
                    s = s + v;
                    if (in_out) {
                        Colour& t = g.in_out[{row, col}];
                        t = t + v;
                    }
                };
                if (b.format() == BlockFormat::APPLY) {
                    g.unsupported = true;
                    continue;
                }
                const SparseBlock s = triplets_of(b);
                for (std::size_t k = 0; k < s.vals.size(); ++k) {
                    put(s.rows[k], s.cols[k], s.vals[k]);
                }
            }
            return g;
        }

        Colour at(const Table& t, int row, int col) {
            const auto it = t.find({row, col});
            return it == t.end() ? Colour{} : it->second;
        }

        // A line entering at the centre of the piece's largest polygon's vertices,
        // along the centre of the square.
        Line probe_line(const CellGeometry& geometry, const CellEntries& entries,
                        int e) {
            const EntryRef ref = entries.in_ref[static_cast<std::size_t>(e)];
            const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(ref.piece)];
            const FaceGeometry& face =
                geometry.faces[static_cast<std::size_t>(pc.face)];
            const Polygon* best = nullptr;
            for (const Polygon& poly : pc.polygons) {
                if (!best || area(poly) > area(*best)) {
                    best = &poly;
                }
            }
            Vec2 c{};
            for (const Vec2& v : *best) {
                c = c + v;
            }
            c = (1.0 / static_cast<Real>(best->size())) * c;
            const int K = geometry.K;
            const Vec2 s{Real((ref.square % K + 0.5) / K),
                         Real((ref.square / K + 0.5) / K)};
            Line line;
            line.start = Line::Start::ENTER;
            line.face = pc.face;
            line.st = c;
            line.origin = face.point(c);
            line.direction = face_square_direction(face.frame(), s, false);
            return line;
        }

        LegalRow row(const char* name, bool ok, Real worst, Real bound,
                     std::string note) {
            LegalRow r;
            r.name = name;
            r.ok = ok;
            r.worst = worst;
            r.bound = bound;
            r.note = std::move(note);
            return r;
        }


        // A line drawn over an in-entry in the measure the builder uses: a point uniform
        // over the piece (its polygons cut into fans of triangles, a triangle by its
        // area) and a direction uniform over the entry's square, by the numbers of
        // (stream, k).
        Line drawn_line(const CellGeometry& geometry, const CellEntries& entries, int e,
                        std::uint64_t stream, std::uint64_t k) {
            constexpr std::uint64_t POSITION_PICK = 21, POSITION_U = 22, POSITION_V = 23,
                                    SQUARE_U = 24, SQUARE_V = 25;
            const EntryRef ref = entries.in_ref[static_cast<std::size_t>(e)];
            const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(ref.piece)];
            const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
            struct Tri {
                Vec2 a, b, c;
                Real area;
            };
            std::vector<Tri> tris;
            Real total = 0.0;
            for (const Polygon& poly : pc.polygons) {
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Real a =
                        0.5 * std::abs(cross(poly[i] - poly[0], poly[i + 1] - poly[0]));
                    if (a > 0.0) {
                        tris.push_back({poly[0], poly[i], poly[i + 1], a});
                        total += a;
                    }
                }
            }
            Real pick = keyed_uniform(stream, k, 0, POSITION_PICK) * total;
            std::size_t t = 0;
            while (t + 1 < tris.size() && pick >= tris[t].area) {
                pick -= tris[t].area;
                ++t;
            }
            const Real u = keyed_uniform(stream, k, 0, POSITION_U),
                       v = keyed_uniform(stream, k, 0, POSITION_V);
            const Real su = std::sqrt(u);
            const Vec2 st = (1.0 - su) * tris[t].a + (su * (1.0 - v)) * tris[t].b +
                            (su * v) * tris[t].c;
            const int K = geometry.K;
            const Vec2 s{Real((ref.square % K + keyed_uniform(stream, k, 0, SQUARE_U)) / K),
                         Real((ref.square / K + keyed_uniform(stream, k, 0, SQUARE_V)) / K)};
            Line line;
            line.start = Line::Start::ENTER;
            line.face = pc.face;
            line.st = st;
            line.origin = face.point(st);
            line.direction = face_square_direction(face.frame(), s, false);
            return line;
        }

    }  // namespace

    LegalReport legal(const UnifiedCell& cell, const CellEntries& entries,
                      const LegalOptions& options) {
        LegalReport report;
        const Real tol = numerics().check_legal_round;
        // The rows non-negative, reciprocity and both parts are held to rounding plus
        // the relative tolerance a LOW_RANK block was truncated at; the column sums are
        // not (a converted block keeps every column's sum: it holds as for SPARSE).
        const Real allow = tol + options.storage_tolerance;
        // A cell with a ray part and no field part has the framework's: the operator
        // its rays induce is what is checked (its lines are the sampling).
        const bool induced = cell.field.blocks.empty() && cell.rays.present();
        BuiltFieldPart induced_part;
        if (induced) {
            induced_part = build_field_part(cell, entries, options.build);
        }
        const Gathered g = gather(induced ? induced_part.part : cell.field);
        if (cell.field.first_rays) {
            try {
                check_first_rays(cell.field, entries.in_count());
                report.rows.push_back(row("first_rays", true, 0, 0, "finite nonnegative R, D + M + R <= 1"));
            } catch (const std::invalid_argument& ex) {
                report.rows.push_back(row("first_rays", false, 1, 0, ex.what()));
            }
        }
        const int K = cell.geometry.K;
        const std::vector<int>& field_rays =
            induced ? induced_part.rays : options.field_rays;
        const bool sampled = !field_rays.empty();
        const auto rays_of = [&](int in_entry) {
            return sampled ? field_rays[static_cast<std::size_t>(in_entry)] : 0;
        };

        // --- The ray part's probes: one line into every in-entry, linearity, channels,
        // the light it creates, the least weight it gives, and the emission it meets.
        Real least_weight = std::numeric_limits<Real>::infinity();
        Real linear_worst = 0.0, created = 0.0;
        long probes = 0, emitted = 0;
        // Whether the probes saw a pass or an event with lines of its own (what a KEPT
        // block's light can come from).
        bool saw_pass = false, saw_lines = false;
        if (cell.rays.present()) {
            for (int e = 0; e < entries.in_count(); ++e) {
                Line line = probe_line(cell.geometry, entries, e);
                line.weight = {1.0, 1.0, 1.0};
                const Observed one = observe(cell.rays, line);
                Line twice = line;
                twice.weight = {2.0, 2.0, 2.0};
                compare_observed(observe(cell.rays, twice), one, 2.0, tol,
                                 &linear_worst);
                // The same line asked by a walk by lines alone (Line::rows false): linear too,
                // and a pass it leaves by creates no light.
                Line alone = line;
                alone.rows = false;
                Line alone_twice = alone;
                alone_twice.weight = {2.0, 2.0, 2.0};
                const Observed by_lines = observe(cell.rays, alone);
                compare_observed(observe(cell.rays, alone_twice), by_lines, 2.0, tol,
                                 &linear_worst);
                if (by_lines.answer.kind == Answer::Kind::PASS) {
                    least_weight = std::min(least_weight, least(by_lines.answer.weight));
                    created = std::max(created, Real(largest(by_lines.answer.weight) - 1.0));
                }
                // Channels apart: each alone, off-channel parts zero, the three add up.
                Observed sum;
                for (int c = 0; c < 3; ++c) {
                    Line one_channel = line;
                    one_channel.weight = {Real(c == 0 ? 1.0 : 0.0),
                                          Real(c == 1 ? 1.0 : 0.0),
                                          Real(c == 2 ? 1.0 : 0.0)};
                    one_channel.channel = c;
                    const Observed o = observe(cell.rays, one_channel);
                    for (int d = 0; d < 3; ++d) {
                        if (d != c) {
                            linear_worst =
                                std::max(linear_worst,
                                         std::abs(channel(o.answer.weight, d)) / tol);
                        }
                    }
                    sum.answer.weight = sum.answer.weight + o.answer.weight;
                }
                compare(sum.answer.weight, one.answer.weight, 1.0, tol, &linear_worst);
                probes += 1;
                const Answer& a = one.answer;
                saw_pass = saw_pass || a.kind == Answer::Kind::PASS;
                saw_lines = saw_lines || (a.kind == Answer::Kind::EVENT && a.lines > 0);
                if (a.kind == Answer::Kind::PASS) {
                    least_weight = std::min(least_weight, least(a.weight));
                    created = std::max(created, Real(largest(a.weight) - 1.0));
                } else if (a.kind == Answer::Kind::EMIT) {
                    emitted += 1;
                    least_weight = std::min(least_weight, least(a.radiance));
                } else if (a.kind == Answer::Kind::EVENT) {
                    for (const auto& [k, v] : one.record.row) {
                        least_weight = std::min(least_weight, least(v));
                    }
                    if (a.value) {
                        least_weight = std::min(least_weight, least(*a.value));
                    }
                    // One line leaving the event, by the cell's law: linear too.
                    const LineDraw d = cell.rays.line(a.handle, a.lines, {0.3, 0.7});
                    least_weight = std::min(least_weight, least(d.weight));
                    Line leave;
                    leave.start = Line::Start::LEAVE;
                    leave.handle = a.handle;
                    leave.origin = d.origin;
                    leave.direction = d.direction;
                    Line leave2 = leave;
                    leave2.weight = {2.0, 2.0, 2.0};
                    compare_observed(observe(cell.rays, leave2),
                                     observe(cell.rays, leave), 2.0, tol,
                                     &linear_worst);
                }
            }
        }

        // 1. Non-negative: every value of the field part, every weight the ray part
        // gave on the probes, and the source's.
        Real smallest = std::min(g.smallest, least_weight);
        for (const SourceVector& v : cell.source.field) {
            for (const Colour& c : v.values) {
                smallest = std::min(smallest, least(c));
            }
        }
        smallest = std::min(smallest, least(cell.source.bounds.power));
        report.rows.push_back(row(
            "non_negative", smallest >= -allow, smallest, -allow,
            "the least value of the field part, the probes' weights and the source"));

        // 2. Column sums: every column of every set sums to at most 1 (the rest is
        // lost).
        // A column made by lines is a sampled total: it is held to 1 plus its own
        // sampling error (standard_errors times the error of its lines, from the
        // column's own draws: a law whose sampler has weights above 1 sums above 1 in a
        // sample while its albedo is below 1); a column that is a closed form, to
        // rounding.
        const std::vector<Colour>& se =
            induced ? induced_part.column_se : options.column_se;
        Real excess = -std::numeric_limits<Real>::infinity();
        for (const auto& [k, s] : g.column_sum) {
            for (int c = 0; c < 3; ++c) {
                Real allowance = 0.0;
                if (std::get<0>(k) == static_cast<int>(SetKind::IN) && !se.empty()) {
                    allowance =
                        options.standard_errors *
                        channel(se[static_cast<std::size_t>(std::get<2>(k))], c);
                }
                excess = std::max(excess, Real(channel(s, c) - 1.0 - allowance));
            }
        }
        report.rows.push_back(row(
            "column_sums", excess <= tol || g.column_sum.empty(),
            g.column_sum.empty() ? 0.0 : excess, tol,
            std::string("the largest (column sum - 1 - its sampling allowance)") +
                (g.unsupported ? "; a block of a format not built was not read" : "")));

        // 3. Reciprocity of the in -> out table in the entries' measure:
        // T(o <- i) nu(i) = T(i' <- o') nu(o'), i' the out-entry of i's piece in the
        // reversed square, o' the in-entry of o's piece in the reversed square.
        if (cell.field.quadrature && !induced) {
            // A part made by a quadrature declares its measure nu_hat (field_part.hpp): its
            // blocks are reciprocal in it, T[to <- from] m(from) = T[rev(from) <- rev(to)]
            // m(rev(to)), held to rounding; the difference of nu_hat from the entries' own
            // measure is the quadrature's error (8.2), printed as a size.
            const QuadratureMeasure& q = *cell.field.quadrature;
            using Id = std::array<int, 2>;  // kind (0 in, 1 out, 2 private), index
            std::map<std::pair<Id, Id>, Colour> table;  // (to, from) -> value
            Real biggest = 0.0;
            bool read_all = true;
            for (const Block& b : cell.field.blocks) {
                if (b.format() == BlockFormat::APPLY || b.from.kind == SetKind::PRODUCT ||
                    b.to.kind == SetKind::PRODUCT) {
                    read_all = read_all && b.format() != BlockFormat::APPLY;
                    continue;
                }
                if (q.private_blocks_by_law &&
                    (b.from.kind == SetKind::PRIVATE || b.to.kind == SetKind::PRIVATE)) {
                    continue;  // carries the material's matrix: reciprocal by the law
                }
                const auto id = [](const SetId& set, int i) {
                    return Id{set.kind == SetKind::IN ? 0 : set.kind == SetKind::OUT ? 1 : 2,
                              set.kind == SetKind::PRIVATE ? set.index * 1000000 + i : i};
                };
                const SparseBlock t = triplets_of(b);
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    Colour& v = table[{id(b.to, t.rows[k]), id(b.from, t.cols[k])}];
                    v = v + t.vals[k];
                }
            }
            const auto measure = [&](const Id& x, int c) {
                if (x[0] == 0) {
                    return q.in[static_cast<std::size_t>(x[1])];
                }
                if (x[0] == 2) {
                    return channel(q.sets[static_cast<std::size_t>(x[1] / 1000000)]
                                         [static_cast<std::size_t>(x[1] % 1000000)],
                                   c);
                }
                return Real(0.0);
            };
            const auto reverse = [&](const Id& x) {
                if (x[0] == 2) {
                    return x;
                }
                if (x[0] == 0) {
                    const EntryRef r = entries.in_ref[static_cast<std::size_t>(x[1])];
                    return Id{1, entries.out_group[static_cast<std::size_t>(r.piece)].first +
                                     reversed_square(r.square, K)};
                }
                const EntryRef r = entries.out_ref[static_cast<std::size_t>(x[1])];
                return Id{0, entries.in_group[static_cast<std::size_t>(r.piece)].first +
                                 reversed_square(r.square, K)};
            };
            for (const auto& [key, v] : table) {
                for (int c = 0; c < 3; ++c) {
                    biggest = std::max(biggest, channel(v, c) * measure(key.second, c));
                }
            }
            Real worst = 0.0;
            long pairs = 0;
            for (const auto& [key, v] : table) {
                const Id& to = key.first;
                const Id& from = key.second;
                const auto partner = table.find({reverse(from), reverse(to)});
                const Colour w = partner == table.end() ? Colour{} : partner->second;
                pairs += 1;
                for (int c = 0; c < 3; ++c) {
                    // measure(reverse(to)): the in-entry of an out-entry, or the private unknown.
                    const Id rt = reverse(to);
                    const Real a = channel(v, c) * measure(from, c);
                    const Real b = channel(w, c) * measure(rt, c);
                    const Real bound = allow * (a + b + biggest);
                    const Real dev = std::abs(a - b);
                    if (dev > 0.0) {
                        worst = std::max(worst, bound > 0.0 ? dev / bound
                                                            : std::numeric_limits<Real>::infinity());
                    }
                }
            }
            Real gap = 0.0;
            for (int i = 0; i < entries.in_count(); ++i) {
                const Real own = entries.in_measure[static_cast<std::size_t>(i)];
                gap = std::max(gap, std::abs(q.in[static_cast<std::size_t>(i)] - own) / own);
            }
            report.rows.push_back(
                row("reciprocity", worst <= 1.0 && read_all, worst, 1.0,
                    std::to_string(pairs) +
                        " table values in the part's declared measure, worst |a - b| over its "
                        "rounding allowance; the quadrature's measure differs from the entries' "
                        "own by at most " +
                        std::to_string(static_cast<double>(gap)) +
                        " relative (the class quadrature of 8.2, a size, not decided)"));
        } else
        {
            Real worst = 0.0;
            long pairs = 0;
            Blocks blocks[3];
            std::map<std::pair<int, int>, Real> sums[3];
            Real scale = 0.0;
            const auto face_of_in = [&](int i) {
                return entries
                    .pieces[static_cast<std::size_t>(
                        entries.in_ref[static_cast<std::size_t>(i)].piece)]
                    .face;
            };
            const auto face_of_out = [&](int o) {
                return entries
                    .pieces[static_cast<std::size_t>(
                        entries.out_ref[static_cast<std::size_t>(o)].piece)]
                    .face;
            };
            // The largest value of the table in the entries' measure (the scale of the
            // absolute part of the allowance).
            Real biggest = 0.0;
            for (const auto& [rc, t] : g.in_out) {
                biggest = std::max(
                    biggest, entries.in_measure[static_cast<std::size_t>(rc.second)] *
                                 largest(t));
            }
            for (const auto& [rc, t] : g.in_out) {
                const int o = rc.first, i = rc.second;
                const EntryRef ri = entries.in_ref[static_cast<std::size_t>(i)];
                const EntryRef ro = entries.out_ref[static_cast<std::size_t>(o)];
                const int ir =
                    entries.out_group[static_cast<std::size_t>(ri.piece)].first +
                    reversed_square(ri.square, K);
                const int orr =
                    entries.in_group[static_cast<std::size_t>(ro.piece)].first +
                    reversed_square(ro.square, K);
                const Colour tb = at(g.in_out, ir, orr);
                const Real nu_i = entries.in_measure[static_cast<std::size_t>(i)];
                const Real nu_o = entries.in_measure[static_cast<std::size_t>(orr)];
                const Colour a = nu_i * t, b = nu_o * tb;
                for (int c = 0; c < 3; ++c) {
                    // The two sides estimate one quantity: the noise of each is taken
                    // at their mean (a side that drew nothing is not given no noise).
                    const Real mean = Real(0.5) * (channel(a, c) + channel(b, c));
                    const Real sa = nu_i * noise(mean / nu_i, rays_of(i));
                    const Real sb = nu_o * noise(mean / nu_o, rays_of(orr));
                    // A pair both of whose values are rounding of the table's largest
                    // is equal: the allowance has an absolute part as well as the
                    // relative.
                    const Real bound =
                        allow * (channel(a, c) + channel(b, c) + biggest) +
                        options.standard_errors * std::sqrt(sa * sa + sb * sb);
                    const Real dev = std::abs(channel(a, c) - channel(b, c));
                    if (dev > 0.0) {
                        worst = std::max(
                            worst, bound > 0.0 ? dev / bound
                                               : std::numeric_limits<Real>::infinity());
                    }
                }
                pairs += 1;
                for (int c = 0; c < 3; ++c) {
                    sums[c][{face_of_in(i), face_of_out(o)}] += channel(a, c);
                    scale += channel(a, c);
                }
            }
            // The block sums A(f -> g) = sum of nu_i T over the entries of the block,
            // whole: reciprocity makes A(f -> g) = A(g -> f) (a pair's partner may be
            // an entry too small to have been drawn, so the sums are compared, not the
            // pairs'). The variance of the difference is the two blocks' own.
            const BlockVariance variance =
                block_variance(g.in_out, entries, field_rays, {});
            for (int c = 0; c < 3; ++c) {
                for (const auto& [k, d] : sums[c]) {
                    if (k.first > k.second) {
                        continue;
                    }
                    const auto rev = sums[c].find({k.second, k.first});
                    const Real other = rev == sums[c].end() ? Real(0.0) : rev->second;
                    const auto v1 = variance.find({k.first, k.second, c});
                    const auto v2 = variance.find({k.second, k.first, c});
                    blocks[c].delta[k] = k.first == k.second ? Real(0.0) : d - other;
                    blocks[c].variance[k] =
                        (v1 == variance.end() ? Real(0.0) : v1->second) +
                        (v2 == variance.end() || k.first == k.second ? Real(0.0)
                                                                     : v2->second);
                }
            }
            for (const Blocks& bl : blocks) {
                worst = std::max(worst,
                                 bl.worst_z(allow * scale) / options.standard_errors);
            }
            report.rows.push_back(
                row("reciprocity", worst <= 1.0, worst, 1.0,
                    std::to_string(pairs) +
                        " entries, worst |a - b| over its allowance, and the blocks' "
                        "sums over their standard errors (rounding" +
                        (sampled ? " and the sampling's standard errors)" : " only)") +
                        (g.unsupported ? "; a block of a format not built was not read"
                                       : "")));
        }

        // 4. Linearity of the ray part, and no light created by a pass.
        if (cell.rays.present()) {
            report.rows.push_back(row(
                "linearity", linear_worst <= 1.0 && created <= tol, linear_worst, 1.0,
                std::to_string(probes) +
                    " lines: twice the weight gives twice every output, a channel "
                    "alone "
                    "gives its own, the three add up; the largest pass weight beyond "
                    "1: " +
                    std::to_string(created)));
        } else {
            report.rows.push_back(row("linearity", true, 0.0, 1.0, "no ray part"));
        }

        // 5. Both parts: the field part against the framework's builder within the
        // noise.
        if (cell.rays.present() && cell.declaration.gives == Gives::BOTH &&
            !cell.field.blocks.empty() && !g.unsupported && !cell.field.sets.empty()) {
            // A part with private unknowns passes the light through them: the two parts are
            // not compared pair by pair. What is comparable is the light that crosses the cell
            // touching nothing (the KEPT blocks): its relative difference is printed as a size
            // (quadrature of E_x and the builder's noise); the rest differs by the inner
            // projection ((REL) of 6.3), which is a property of the form and is not decided.
            const BuiltFieldPart built = build_field_part(cell, entries, options.build);
            const auto kept_table = [&](const FieldPart& part) {
                Table t;
                for (const Block& b : part.blocks) {
                    if (b.arrival == Arrival::KEPT && b.from.kind == SetKind::IN &&
                        b.to.kind == SetKind::OUT && b.format() != BlockFormat::APPLY) {
                        const SparseBlock s = triplets_of(b);
                        for (std::size_t k = 0; k < s.vals.size(); ++k) {
                            Colour& v = t[{s.rows[k], s.cols[k]}];
                            v = v + s.vals[k];
                        }
                    }
                }
                return t;
            };
            const Table mine = kept_table(cell.field), theirs = kept_table(built.part);
            Real diff = 0.0, ref = 0.0;
            for (const auto& [rc, v] : mine) {
                const auto it = theirs.find(rc);
                const Real nu = entries.in_measure[static_cast<std::size_t>(rc.second)];
                diff += nu * (std::abs(v.x - (it == theirs.end() ? 0.0 : it->second.x)));
            }
            for (const auto& [rc, v] : theirs) {
                const Real nu = entries.in_measure[static_cast<std::size_t>(rc.second)];
                ref += nu * v.x;
                if (!mine.count(rc)) {
                    diff += nu * v.x;
                }
            }
            report.rows.push_back(
                row("both_parts", true, ref > 0.0 ? diff / ref : 0.0, 1.0,
                    "a part with private unknowns: the KEPT light (free passage) against the "
                    "builder's, relative L1 difference as a size (quadrature and the builder's "
                    "noise; the light through the private unknowns differs by the inner "
                    "projection, (REL) of 6.3); not decided"));
        } else if (cell.rays.present() && cell.declaration.gives == Gives::BOTH &&
                   !cell.field.blocks.empty() && !g.unsupported) {
            const BuiltFieldPart built = build_field_part(cell, entries, options.build);
            const Gathered b = gather(built.part);
            Real worst = 0.0;
            Blocks blocks[3];
            Real scale = 0.0;
            std::map<std::pair<int, int>, bool> seen;
            Real biggest = 0.0;
            for (const Table* t : {&g.in_out, &b.in_out}) {
                for (const auto& [rc, v] : *t) {
                    biggest = std::max(biggest, largest(v));
                }
            }
            const auto visit = [&](int o, int i) {
                if (seen[{o, i}]) {
                    return;
                }
                seen[{o, i}] = true;
                const Colour x = at(g.in_out, o, i), y = at(b.in_out, o, i);
                for (int c = 0; c < 3; ++c) {
                    const Real sx = noise(channel(x, c), rays_of(i));
                    const Real sy =
                        noise(channel(x, c), built.rays[static_cast<std::size_t>(i)]);
                    const Real bound =
                        allow * (channel(x, c) + channel(y, c) + biggest) +
                        options.standard_errors * std::sqrt(sx * sx + sy * sy);
                    const Real dev = std::abs(channel(x, c) - channel(y, c));
                    if (dev > 0.0) {
                        worst = std::max(
                            worst, bound > 0.0 ? dev / bound
                                               : std::numeric_limits<Real>::infinity());
                    }
                    const Real nu = entries.in_measure[static_cast<std::size_t>(i)];
                    const int fi =
                        entries
                            .pieces[static_cast<std::size_t>(
                                entries.in_ref[static_cast<std::size_t>(i)].piece)]
                            .face;
                    const int fo =
                        entries
                            .pieces[static_cast<std::size_t>(
                                entries.out_ref[static_cast<std::size_t>(o)].piece)]
                            .face;
                    blocks[c].add(fi, fo, nu * (channel(x, c) - channel(y, c)), 0.0);
                    scale += nu * channel(x, c);
                }
            };
            const BlockVariance variance =
                block_variance(g.in_out, entries, field_rays, built.rays);
            for (const auto& [rc, v] : g.in_out) {
                visit(rc.first, rc.second);
            }
            for (const auto& [rc, v] : b.in_out) {
                visit(rc.first, rc.second);
            }
            for (int c = 0; c < 3; ++c) {
                for (const auto& [k, d] : blocks[c].delta) {
                    const auto v = variance.find({k.first, k.second, c});
                    blocks[c].variance[k] = v == variance.end() ? Real(0.0) : v->second;
                }
            }
            for (const Blocks& bl : blocks) {
                worst = std::max(worst,
                                 bl.worst_z(allow * scale) / options.standard_errors);
            }
            report.rows.push_back(
                row("both_parts", worst <= 1.0, worst, 1.0,
                    "the field part against the builder's (" +
                        std::to_string(built.total_rays) +
                        " lines), worst |difference| over its allowance and the "
                        "blocks' sums over their standard errors"));
        } else {
            report.rows.push_back(
                row("both_parts", true, 0.0, 1.0, "the cell does not give both parts"));
        }

        // 6. All emission is in the source: a line that meets an emitter needs a
        // source, and the source's own numbers are sound.
        {
            bool sound = true;
            std::string note = "lines meeting an emitter: " + std::to_string(emitted);
            if (emitted > 0 && !cell.source.present()) {
                sound = false;
                note += "; but the cell has no source";
            }
            if (cell.source.emit) {
                const int of = 16;
                for (int k = 0; k < of; ++k) {
                    const Line l = cell.source.emit(k, of, {0.3, 0.6}, {0.7, 0.2});
                    sound = sound && least(l.weight) >= -tol &&
                            std::abs(length(l.direction) - 1.0) <= tol;
                }
                note += "; 16 emitted lines have weights >= 0 and unit directions";
            }
            report.rows.push_back(
                row("emission_in_source", sound, sound ? 0.0 : 1.0, 0.0, note));
        }
        // 8. A KEPT block (light that keeps its radiance across the cell) can come only
        // from a pass or from the ray lines of an event: the block of a cell that has
        // neither is empty. A cell that gives the field only has dropped its rays and
        // is taken on its premise.
        {
            // The statement: a KEPT block may hold light only if the ray part lets light
            // through unmixed (a pass, or a ray line of an event). The witness: the probes
            // at the entries' centres; where they saw neither a pass nor a ray line but a
            // KEPT block holds light (a cell whose lines reach the pass by a margin the
            // centres miss), lines are drawn over the in-entries that hold KEPT light, in
            // the order of their KEPT value, and the row fails only when the passes and
            // ray lines they are EXPECTED to give (the sum over the lines of the entry's
            // KEPT value, which is at most the chance of a pass: a pass's weight is at
            // most 1) reach numerics().kept_witness_expected with none seen. One seen is
            // the witness.
            const bool from_field = cell.declaration.gives == Gives::FIELD_ONLY;
            bool can_keep = (cell.rays.present() && (saw_pass || saw_lines)) || from_field;
            std::string witness = can_keep ? "the probes at the centres" : "";
            long drawn = 0, passed = 0;
            Real expected = 0.0;
            bool undecided = false;
            if (!can_keep && g.kept_nonzero && cell.rays.present() &&
                !g.kept_in.empty()) {
                std::vector<std::pair<Real, int>> order;
                for (const auto& [e, v] : g.kept_in) {
                    order.push_back({-v, e});
                }
                std::sort(order.begin(), order.end());
                const Real wanted = numerics().kept_witness_expected;
                Record discard;
                for (const auto& [neg, e] : order) {
                    const Real value = -neg;
                    const std::uint64_t stream =
                        mix64(0x6b657074ULL ^ static_cast<std::uint64_t>(e));
                    for (std::uint64_t k = 0; expected < wanted && !can_keep &&
                                              drawn < options.kept_witness_lines;
                         ++k) {
                        const Answer a =
                            cell.rays.answer(drawn_line(cell.geometry, entries, e, stream, k),
                                             discard);
                        drawn += 1;
                        expected += value;
                        if (a.kind == Answer::Kind::PASS ||
                            (a.kind == Answer::Kind::EVENT && a.lines > 0)) {
                            passed += 1;
                            can_keep = true;
                        }
                    }
                    if (can_keep || expected >= wanted ||
                        drawn >= options.kept_witness_lines) {
                        break;
                    }
                }
                undecided = !can_keep && expected < wanted;
                witness = "drawn lines: " + std::to_string(drawn) + " drawn, " +
                          std::to_string(passed) + " passed or branched, expected from the KEPT values " +
                          std::to_string(expected) +
                          (undecided ? " (below " + std::to_string(wanted) +
                                           ": not enough to decide, not failed)"
                                     : "");
            } else if (!can_keep) {
                witness = "the probes at the centres (no lines drawn)";
            }
            const bool ok = !g.kept_nonzero || can_keep || undecided;
            report.rows.push_back(row("kept_block", ok, g.kept_nonzero ? 1.0 : 0.0, 0.0,
                                      std::string("a KEPT block holds light: ") +
                                          (g.kept_nonzero ? "yes" : "no") +
                                          "; the cell has a pass or a ray line: " +
                                          (can_keep ? "yes" : undecided ? "undecided" : "no") +
                                          " (witness: " + witness + ")"));
        }
        // 9. A source's two forms agree: the field form (the cell's `express_source` on
        // these entries, else its `source.field`) equals what the ray form's lines lay
        // on the out-entries, within the sampling error of those lines. A line that
        // starts on a face going outward leaves there; any other is followed by the
        // cell's ray part to the pass that takes it out.
        {
            std::vector<SourceVector> forms;
            if (cell.callbacks.express_source) {
                forms = cell.callbacks.express_source(entries);
            } else {
                forms = cell.source.field;
            }
            if (forms.empty() || !cell.source.emit || options.source_lines < 1) {
                report.rows.push_back(
                    row("source_forms", true, 0.0, 1.0,
                        "the cell has no field form of its source (or "
                        "no lines to compare it with)"));
            } else {
                const int of = options.source_lines;
                const EntryLocator locator(cell.geometry, entries);
                const std::size_t n_out = static_cast<std::size_t>(entries.out_count());
                std::vector<Colour> form(n_out), laid(n_out), weight_sq(n_out);
                Real power = 0.0;
                bool placed = true;
                for (const SourceVector& v : forms) {
                    if (v.set.kind != SetKind::OUT || v.values.size() != n_out) {
                        placed = false;
                        continue;
                    }
                    for (std::size_t o = 0; o < n_out; ++o) {
                        form[o] = form[o] + v.values[o];
                    }
                }
                Record discard;
                for (int k = 0; k < of; ++k) {
                    const Vec2 u{keyed_uniform(77, k, 0, 1),
                                 keyed_uniform(77, k, 0, 2)};
                    const Vec2 w{keyed_uniform(77, k, 0, 3),
                                 keyed_uniform(77, k, 0, 4)};
                    const Line l = cell.source.emit(k, of, u, w);
                    int out = -1;
                    Colour lands = l.weight;
                    const bool on_face =
                        l.face >= 0 &&
                        static_cast<std::size_t>(l.face) < cell.geometry.faces.size();
                    if (on_face &&
                        dot(l.direction,
                            cell.geometry.faces[static_cast<std::size_t>(l.face)]
                                .normal()) > 0.0) {
                        out = locator.find(l.face, l.st, l.direction);
                    } else {
                        const Answer a = cell.rays.answer(l, discard);
                        if (a.kind == Answer::Kind::PASS) {
                            out = locator.find(a.face, a.st, a.direction);
                            lands = a.weight;
                        }
                    }
                    power += largest(l.weight);
                    if (out >= 0) {
                        laid[static_cast<std::size_t>(out)] =
                            laid[static_cast<std::size_t>(out)] + lands;
                        weight_sq[static_cast<std::size_t>(out)] =
                            weight_sq[static_cast<std::size_t>(out)] + lands * lands;
                    }
                }
                // The error of an entry's tally: the root of the squares of the weights
                // that landed there, or, where none did, of the form's own value times
                // the mean line weight (what a line would have laid).
                const Real mean_line = power / of;
                Real worst = 0.0;
                Colour total_form{}, total_laid{}, total_sq{};
                for (std::size_t o = 0; o < n_out; ++o) {
                    total_form = total_form + form[o];
                    total_laid = total_laid + laid[o];
                    total_sq = total_sq + weight_sq[o];
                    for (int c = 0; c < 3; ++c) {
                        const Real sd = std::sqrt(std::max(
                            channel(weight_sq[o], c), channel(form[o], c) * mean_line));
                        const Real bound =
                            tol * channel(form[o], c) + options.standard_errors * sd;
                        const Real dev =
                            std::abs(channel(form[o], c) - channel(laid[o], c));
                        if (dev > 0.0) {
                            worst = std::max(
                                worst, bound > 0.0
                                           ? dev / bound
                                           : std::numeric_limits<Real>::infinity());
                        }
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    const Real bound =
                        tol * channel(total_form, c) +
                        options.standard_errors * std::sqrt(channel(total_sq, c));
                    const Real dev =
                        std::abs(channel(total_form, c) - channel(total_laid, c));
                    if (dev > 0.0) {
                        worst = std::max(
                            worst, bound > 0.0 ? dev / bound
                                               : std::numeric_limits<Real>::infinity());
                    }
                }
                report.rows.push_back(
                    row("source_forms", placed && worst <= 1.0,
                        placed ? worst : std::numeric_limits<Real>::infinity(), 1.0,
                        std::to_string(of) +
                            " lines against the field form on the out-entries, worst "
                            "|difference| over its allowance (rounding and the "
                            "standard errors "
                            "of the lines' tally)"));
            }
        }
        // 7. The premise of a cell that gives one part. A cell that gives the field
        // only states that its ray part is zero or small: its own test measures what a
        // ray part would add, against the bound. A cell that gives the rays only has
        // nothing to bound (the framework builds the field part); a cell that gives the
        // field only with no test records its bound and is not evaluated.
        if (cell.declaration.gives == Gives::BOTH) {
            report.rows.push_back(
                row("premise", true, 0.0, 0.0, "the cell gives both parts"));
        } else if (cell.declaration.gives == Gives::RAYS_ONLY) {
            report.rows.push_back(row(
                "premise", true, 0.0, 0.0,
                "rays only: the framework builds the field part, nothing to bound"));
        } else if (!cell.declaration.premise_measure) {
            report.rows.push_back(
                row("premise", true, 0.0, cell.declaration.premise_bound,
                    "field only: no test given, the bound is recorded, not "
                    "evaluated"));
        } else {
            const Real size = cell.declaration.premise_measure();
            report.rows.push_back(row(
                "premise", size <= cell.declaration.premise_bound + tol, size,
                cell.declaration.premise_bound,
                "field only: what a ray part would add (the cell's own test) against "
                "the premise's bound"));
        }

        // The in-plane footprint of every face lies in the face's polygon: the area of
        // what lies outside, relative to the face's polygon.
        {
            Real outside = 0.0;
            for (const FaceGeometry& f : cell.geometry.faces) {
                if (f.footprint.empty()) {
                    continue;
                }
                const Real whole = area(ConvexSet{f.polygon});
                if (!(whole > 0.0)) {
                    outside = std::numeric_limits<Real>::infinity();
                    continue;
                }
                outside = std::max(
                    outside, area(minus(f.footprint, ConvexSet{f.polygon})) / whole);
            }
            report.rows.push_back(
                row("footprint", outside <= tol, outside, tol,
                    "the area of a face's in-plane footprint outside the face's polygon, "
                    "relative to the polygon"));
        }
        return report;
    }

}  // namespace bolt
