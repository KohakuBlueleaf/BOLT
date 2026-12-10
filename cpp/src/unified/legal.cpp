#include "bolt/unified/legal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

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

        Real binomial_variance(Real t, int n) {
            if (n <= 0) {
                return 0.0;
            }
            const Real tc = std::min<Real>(1.0, std::max<Real>(0.0, t));
            return tc * (1.0 - tc) / n;
        }

        // The field part's blocks from the in-entries to the out-entries as one table;
        // the column sums of every block from every set; whether a format could not be
        // read.
        struct Gathered {
            Table in_out;
            std::map<std::tuple<int, int, int>, Colour> column_sum;
            Real smallest = std::numeric_limits<Real>::infinity();
            bool unsupported = false;
        };

        Gathered gather(const FieldPart& field) {
            Gathered g;
            for (const Block& b : field.blocks) {
                const bool in_out =
                    b.from.kind == SetKind::IN && b.to.kind == SetKind::OUT;
                const auto put = [&](int row, int col, Colour v) {
                    g.smallest = std::min(g.smallest, least(v));
                    Colour& s = g.column_sum[{static_cast<int>(b.from.kind),
                                              b.from.index, col}];
                    s = s + v;
                    if (in_out) {
                        Colour& t = g.in_out[{row, col}];
                        t = t + v;
                    }
                };
                switch (b.format()) {
                case BlockFormat::SPARSE: {
                    const SparseBlock& s = std::get<SparseBlock>(b.payload);
                    for (std::size_t k = 0; k < s.vals.size(); ++k) {
                        put(s.rows[k], s.cols[k], s.vals[k]);
                    }
                    break;
                }
                case BlockFormat::DENSE:
                    for (const DenseGroup& d : std::get<DenseBlock>(b.payload).groups) {
                        for (std::size_t i = 0; i < d.rows.size(); ++i) {
                            for (std::size_t j = 0; j < d.cols.size(); ++j) {
                                put(d.rows[i], d.cols[j],
                                    d.values[i * d.cols.size() + j]);
                            }
                        }
                    }
                    break;
                default:
                    g.unsupported = true;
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
            const Vec2 s{Real((ref.square % K + 0.5) / K), Real((ref.square / K + 0.5) / K)};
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

    }  // namespace

    LegalReport legal(const UnifiedCell& cell, const CellEntries& entries,
                      const LegalOptions& options) {
        LegalReport report;
        const Real tol = numerics().check_legal_round;
        // A cell with a ray part and no field part has the framework's: the operator
        // its rays induce is what is checked (its lines are the sampling).
        const bool induced = cell.field.blocks.empty() && cell.rays.present();
        BuiltFieldPart induced_part;
        if (induced) {
            induced_part = build_field_part(cell, entries, options.build);
        }
        const Gathered g = gather(induced ? induced_part.part : cell.field);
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
        if (cell.rays.present()) {
            for (int e = 0; e < entries.in_count(); ++e) {
                Line line = probe_line(cell.geometry, entries, e);
                line.weight = {1.0, 1.0, 1.0};
                const Observed one = observe(cell.rays, line);
                Line twice = line;
                twice.weight = {2.0, 2.0, 2.0};
                compare_observed(observe(cell.rays, twice), one, 2.0, tol,
                                 &linear_worst);
                // Channels apart: each alone, off-channel parts zero, the three add up.
                Observed sum;
                for (int c = 0; c < 3; ++c) {
                    Line one_channel = line;
                    one_channel.weight = {Real(c == 0 ? 1.0 : 0.0), Real(c == 1 ? 1.0 : 0.0),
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
            "non_negative", smallest >= -tol, smallest, -tol,
            "the least value of the field part, the probes' weights and the source"));

        // 2. Column sums: every column of every set sums to at most 1 (the rest is
        // lost).
        Real excess = -std::numeric_limits<Real>::infinity();
        for (const auto& [k, s] : g.column_sum) {
            excess = std::max(excess, Real(largest(s) - 1.0));
        }
        report.rows.push_back(row(
            "column_sums", excess <= tol || g.column_sum.empty(),
            g.column_sum.empty() ? 0.0 : excess, tol,
            std::string("the largest (column sum - 1)") +
                (g.unsupported ? "; a block of a format not built was not read" : "")));

        // 3. Reciprocity of the in -> out table in the entries' measure:
        // T(o <- i) nu(i) = T(i' <- o') nu(o'), i' the out-entry of i's piece in the
        // reversed square, o' the in-entry of o's piece in the reversed square.
        {
            Real worst = 0.0;
            long pairs = 0;
            Blocks blocks[3];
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
                    const Real sa = nu_i * noise(channel(t, c), rays_of(i));
                    const Real sb = nu_o * noise(channel(tb, c), rays_of(orr));
                    const Real bound =
                        tol * (channel(a, c) + channel(b, c)) +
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
                    blocks[c].add(
                        face_of_in(i), face_of_out(o), channel(a, c) - channel(b, c),
                        nu_i * nu_i * binomial_variance(channel(t, c), rays_of(i)) +
                            nu_o * nu_o *
                                binomial_variance(channel(tb, c), rays_of(orr)));
                    scale += channel(a, c);
                }
            }
            for (const Blocks& bl : blocks) {
                worst =
                    std::max(worst, bl.worst_z(tol * scale) / options.standard_errors);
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
            !cell.field.blocks.empty() && !g.unsupported) {
            const BuiltFieldPart built = build_field_part(cell, entries, options.build);
            const Gathered b = gather(built.part);
            Real worst = 0.0;
            Blocks blocks[3];
            Real scale = 0.0;
            std::map<std::pair<int, int>, bool> seen;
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
                        tol * (channel(x, c) + channel(y, c)) +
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
                    blocks[c].add(fi, fo, nu * (channel(x, c) - channel(y, c)),
                                  nu * nu *
                                      (binomial_variance(channel(x, c), rays_of(i)) +
                                       binomial_variance(
                                           channel(x, c),
                                           built.rays[static_cast<std::size_t>(i)])));
                    scale += nu * channel(x, c);
                }
            };
            for (const auto& [rc, v] : g.in_out) {
                visit(rc.first, rc.second);
            }
            for (const auto& [rc, v] : b.in_out) {
                visit(rc.first, rc.second);
            }
            for (const Blocks& bl : blocks) {
                worst =
                    std::max(worst, bl.worst_z(tol * scale) / options.standard_errors);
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
        return report;
    }

}  // namespace bolt
