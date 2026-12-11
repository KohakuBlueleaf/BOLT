#include "bolt/backend/carry/rays_from_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace {

        // What a number of the draw decides.
        enum Draw : std::uint64_t {
            DRAW_OUT_ENTRY = 1,
            DRAW_POLYGON,
            DRAW_TRIANGLE,
            DRAW_POINT_A,
            DRAW_POINT_B,
            DRAW_SQUARE_A,
            DRAW_SQUARE_B
        };

        struct Column {
            std::vector<int> out;
            std::vector<Colour> value;
            // The cumulative of the values' channel means, and the channel means' sum.
            std::vector<Real> cumulative;
            Real total = 0.0;
        };

        // A convex polygon as a fan of triangles with the cumulative area.
        struct Fan {
            std::vector<std::array<Vec2, 3>> triangles;
            std::vector<Real> cumulative;
        };

        struct Table {
            CellGeometry geometry;
            CellEntries entries;
            EntryLocator locator;
            std::vector<Frame> frames;
            std::vector<Column> columns;
            // By piece: its polygons' fans and their cumulative area.
            std::vector<std::vector<Fan>> fans;
            std::vector<std::vector<Real>> polygon_cumulative;

            Table(const CellGeometry& g, const CellEntries& e)
                : geometry(g), entries(e), locator(geometry, entries) {}
        };

        Real mean_of(Colour c) {
            return (c.x + c.y + c.z) / 3.0;
        }

        // The columns of every block from the in-entries to the out-entries.
        void read_columns(const FieldPart& part, Table* t) {
            const int in_count = t->entries.in_count();
            const int out_count = t->entries.out_count();
            std::vector<std::vector<std::pair<int, Colour>>> cols(
                static_cast<std::size_t>(in_count));
            const auto add = [&](int row, int col, Colour v) {
                if (row < 0 || row >= out_count || col < 0 || col >= in_count) {
                    throw std::invalid_argument(
                        "rays_from_field: an index of the field part is outside the "
                        "entries");
                }
                cols[static_cast<std::size_t>(col)].push_back({row, v});
            };
            for (const Block& b : part.blocks) {
                if (!(b.from == SetId{SetKind::IN, 0}) ||
                    !(b.to == SetId{SetKind::OUT, 0})) {
                    throw std::invalid_argument(
                        "rays_from_field: a block that is not from the in-entries to "
                        "the out-entries");
                }
                switch (b.format()) {
                    case BlockFormat::SPARSE: {
                        const SparseBlock& s = std::get<SparseBlock>(b.payload);
                        for (std::size_t k = 0; k < s.vals.size(); ++k) {
                            add(s.rows[k], s.cols[k], s.vals[k]);
                        }
                        break;
                    }
                    case BlockFormat::DENSE: {
                        const DenseBlock& dense = std::get<DenseBlock>(b.payload);
                        for (const DenseGroup& g : dense.groups) {
                            for (std::size_t i = 0; i < g.rows.size(); ++i) {
                                for (std::size_t j = 0; j < g.cols.size(); ++j) {
                                    add(g.rows[i], g.cols[j],
                                        g.values[i * g.cols.size() + j]);
                                }
                            }
                        }
                        break;
                    }
                    case BlockFormat::LOW_RANK: {
                        for (const LowRankGroup& g :
                             std::get<LowRankBlock>(b.payload).groups) {
                            const std::size_t rank = static_cast<std::size_t>(g.rank);
                            for (std::size_t i = 0; i < g.rows.size(); ++i) {
                                for (std::size_t j = 0; j < g.cols.size(); ++j) {
                                    Colour v{};
                                    for (std::size_t r = 0; r < rank; ++r) {
                                        v = v + g.left[i * rank + r] *
                                                    g.right[j * rank + r];
                                    }
                                    add(g.rows[i], g.cols[j], v);
                                }
                            }
                        }
                        break;
                    }
                    case BlockFormat::APPLY: {
                        // The block applied to each unit vector gives that column.
                        const ApplyBlock& a = std::get<ApplyBlock>(b.payload);
                        for (int j = 0; j < in_count; ++j) {
                            std::vector<Colour> x(static_cast<std::size_t>(in_count)),
                                y(static_cast<std::size_t>(out_count));
                            x[static_cast<std::size_t>(j)] = {1.0, 1.0, 1.0};
                            a.apply(x, y);
                            for (int o = 0; o < out_count; ++o) {
                                const Colour v = y[static_cast<std::size_t>(o)];
                                if (v.x != 0.0 || v.y != 0.0 || v.z != 0.0) {
                                    add(o, j, v);
                                }
                            }
                        }
                        break;
                    }
                }
            }
            t->columns.resize(cols.size());
            for (std::size_t j = 0; j < cols.size(); ++j) {
                Column& c = t->columns[j];
                std::sort(cols[j].begin(), cols[j].end(),
                          [](const auto& a, const auto& b) {
                              return a.first < b.first;
                          });
                Real sum = 0.0;
                for (const auto& [o, v] : cols[j]) {
                    c.out.push_back(o);
                    c.value.push_back(v);
                    sum += mean_of(v);
                    c.cumulative.push_back(sum);
                }
                c.total = sum;
            }
        }

        void read_fans(Table* t) {
            for (const EntryPiece& piece : t->entries.pieces) {
                std::vector<Fan> fans;
                std::vector<Real> cumulative;
                Real sum = 0.0;
                for (const Polygon& poly : piece.polygons) {
                    Fan fan;
                    Real a = 0.0;
                    for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                        const std::array<Vec2, 3> tri{poly[0], poly[k], poly[k + 1]};
                        fan.triangles.push_back(tri);
                        a += 0.5 * std::fabs(cross(tri[1] - tri[0], tri[2] - tri[0]));
                        fan.cumulative.push_back(a);
                    }
                    sum += a;
                    cumulative.push_back(sum);
                    fans.push_back(std::move(fan));
                }
                t->fans.push_back(std::move(fans));
                t->polygon_cumulative.push_back(std::move(cumulative));
            }
        }

        // The index of the first cumulative value above x (the last if none).
        std::size_t pick(const std::vector<Real>& cumulative, Real x) {
            const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), x);
            const std::size_t k = static_cast<std::size_t>(it - cumulative.begin());
            return std::min<std::size_t>(k, cumulative.size() - 1);
        }

        Answer ended_at_entry() {
            Answer a;
            a.kind = Answer::Kind::ENDED;
            return a;
        }

    }  // namespace

    RayPart rays_from_field(const UnifiedCell& cell, const CellEntries& entries) {
        auto table = std::make_shared<Table>(cell.geometry, entries);
        for (const FaceGeometry& f : table->geometry.faces) {
            table->frames.push_back(f.frame());
        }
        read_columns(cell.field, table.get());
        read_fans(table.get());
        RayPart r;
        r.answer = [table](const Line& line, Receiver&) {
            const Table& t = *table;
            if (line.start != Line::Start::ENTER) {
                return ended_at_entry();
            }
            bool leaving = false;
            const int in = t.locator.find(line.face, line.st, line.direction, &leaving);
            if (in < 0 || leaving) {
                return ended_at_entry();
            }
            const Column& col = t.columns[static_cast<std::size_t>(in)];
            if (!(col.total > 0.0)) {
                return ended_at_entry();
            }
            const auto u = [&](Draw d) { return keyed_uniform(line.key, 0, 0, d); };
            const std::size_t k = pick(col.cumulative, u(DRAW_OUT_ENTRY) * col.total);
            const Real p_k = mean_of(col.value[k]) / col.total;
            const int o = col.out[k];
            const EntryRef ref = t.entries.out_ref[static_cast<std::size_t>(o)];
            const std::size_t pc_index = static_cast<std::size_t>(ref.piece);
            const EntryPiece& piece = t.entries.pieces[pc_index];
            // A point uniform in the piece: a polygon by area, a triangle of its fan by
            // area, a point of the triangle.
            const std::vector<Real>& pc = t.polygon_cumulative[pc_index];
            const std::size_t pi = pick(pc, u(DRAW_POLYGON) * pc.back());
            const Fan& fan = t.fans[pc_index][pi];
            const std::size_t ti =
                pick(fan.cumulative, u(DRAW_TRIANGLE) * fan.cumulative.back());
            const auto& tri = fan.triangles[ti];
            Real a = u(DRAW_POINT_A), b = u(DRAW_POINT_B);
            if (a + b > 1.0) {
                a = 1.0 - a;
                b = 1.0 - b;
            }
            const Vec2 st = tri[0] + (a * (tri[1] - tri[0]) + b * (tri[2] - tri[0]));
            // A direction uniform in the square of the out-entry.
            const int K = t.geometry.K;
            const Vec2 s{(ref.square % K + u(DRAW_SQUARE_A)) / K,
                         (ref.square / K + u(DRAW_SQUARE_B)) / K};
            const std::size_t face_index = static_cast<std::size_t>(piece.face);
            const FaceGeometry& face = t.geometry.faces[face_index];
            Answer ans;
            ans.kind = Answer::Kind::PASS;
            ans.distance = 0.0;
            ans.face = piece.face;
            ans.st = st;
            ans.point = face.point(st);
            ans.direction = face_square_direction(t.frames[face_index], s, true);
            ans.weight = (1.0 / p_k) * (line.weight * col.value[k]);
            return ans;
        };
        r.transmit = [](const LineSegment&) { return Colour{0.0, 0.0, 0.0}; };
        return r;
    }

}  // namespace bolt
