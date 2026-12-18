#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "direct/atlas.hpp"
#include "direct/replay.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace bolt::observation {
    namespace {
        void require(bool ok, const char* message) {
            if (!ok)
                throw std::runtime_error(std::string("direct observation: ") + message);
        }

        bool identical(Colour a, Colour b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }

        // Only a PRIVATE source with an equivalent connection law can be
        // removed from the first flight. S itself must be that source.
        void verify_source(const FrameResult& f, const Field& rhs) {
            const auto& laid = f.products.get<Field>(product::LAID_IN);
            const auto carriers = source_carriers(f.carrier(), SOURCES_AS_DECLARED);
            Field emitted(rhs.size());
            for (int c = 0; c < f.carrier().count(); ++c) {
                require(!carries_rays(carriers.at(c)), "ray sources are not supported");
                const auto& source = f.carrier().cell(c).source;
                require(!source.present() || (source.toward && source.toward_complete), "incomplete source law");
                for (const auto& lamp : source.field) {
                    require(carries_field(carriers[c]) && lamp.set.kind == SetKind::PRIVATE,
                            "not a private field source");
                    const int first = f.scene().numbering.private_first.at(c).at(lamp.set.index);
                    for (size_t j = 0; j < lamp.values.size(); ++j)
                        emitted.at(first + j) = emitted.at(first + j) + lamp.values[j];
                }
            }
            require(std::equal(emitted.begin(), emitted.end(), rhs.begin(), identical), "unattributed source");
            require(laid.empty() || laid.size() == rhs.size(), "incomplete deposit vector");
            for (const auto& v : laid)
                require(identical(v, {}), "unattributed deposit");
        }

        // Largest constant common to all outgoing bins, also bounded by the
        // actually received transfers. This does not modify the solved field.
        Field common_field(const Interface& faces, const EmptyTable& t, const Field& rest, const Field& values) {
            Field common(faces.pieces.size());
            for (size_t p = 0; p < common.size(); ++p) {
                const auto& piece = faces.pieces[p];
                if (faces.parts[piece.part].shared)
                    continue;
                const int K = faces.K_of(piece.cell);
                auto base = rest.at(faces.entry(p, SIDE_OUT, 0));
                for (int k = 0; k < K * K; ++k) {
                    const int e = faces.entry(p, SIDE_OUT, k);
                    if ((!t.retained.empty() && t.retained[e] != 1) || (!t.lines.empty() && t.lines[e] != 0)) {
                        base = {};
                        break;
                    }
                    base = {std::min(base.x, rest[e].x), std::min(base.y, rest[e].y), std::min(base.z, rest[e].z)};
                }
                common[p] = base;
            }
            for (size_t j = 0; j < t.G.vals.size(); ++j) {
                auto& base = common[faces.entry_piece(t.G.cols[j])];
                const Real h = t.G.vals[j];
                for (int ch = 0; ch < 3; ++ch) {
                    auto& v = ch == 0 ? base.x : ch == 1 ? base.y : base.z;
                    if (h * v <= values[j][ch])
                        continue;
                    v = std::nextafter(values[j][ch] / h, Real(0));
                    require(v >= 0 && h * v <= values[j][ch], "invalid common component");
                }
            }
            return common;
        }
    }  // namespace

    class Prediction final : public DirectObservation {
        const FrameResult& frame;
        Atlas atlas;

    public:
        explicit Prediction(const FrameResult& f) : frame(f) {
            const auto start = std::chrono::steady_clock::now();
            const auto& sc = f.scene();
            const auto& s = f.solution();
            const auto& faces = sc.faces;
            const auto& table = sc.table;
            const auto& r = f.products.get<EntryRelation>(product::KEPT_RELATION);
            const auto& rhs = f.products.get<Field>(product::S);
            // In the corrected equation the accepted donor moments are those
            // of the total field. They are not moments of the remainder.
            require(f.accepted_slopes.empty(), "corrected source split unavailable; specify order=0 explicitly");
            verify_source(f, rhs);
            require(same_crossings(r, faces), "missing or inconsistent transit history");
            require(table.cover.size() == faces.pieces.size(), "missing receiver support");
            for (const auto& cv : table.cover)
                require(!cv.invalid, "invalid receiver support");

            const auto direct = apply_blocks(f.operators(), sc, rhs, FORMAT_ALL, &r);
            atlas.cost.source_blocks = s.blocks_multiply_adds - s.relation_count;
            Field first = rhs, via, rest(rhs.size());
            for (const auto& group : sc.numbering.out_global)
                for (int e : group) {
                    first[e] = direct[e];
                    rest[e] = s.u[e] - first[e];
                    require(valid(rest[e]) && valid(first[e]), "nonphysical outgoing split");
                }
            // make_transport builds each CSR row in hand-over then G order.
            // Replay those same triplets directly; do not rebuild a second H.
            // A converted H would not certify the individual G coefficients.
            require(f.operators().mode.format == BlockFormat::SPARSE, "requires sparse transport");
            via.assign(rhs.size(), Colour{});
            for (const auto* t : {&sc.handover, &table.G}) {
                atlas.cost.source_transport += t->vals.size();
                for (size_t j = 0; j < t->vals.size(); ++j) {
                    auto& a = via.at(t->rows.at(j));
                    a = a + t->vals[j] * direct.at(t->cols.at(j));
                }
            }
            for (const auto& group : sc.numbering.in_global)
                for (int e : group) {
                    first[e] = via[e];
                    require(valid(s.in_field[e] - first[e]), "nonphysical incoming split");
                }
            Field mean(faces.pieces.size());
            std::vector<Packet> packets;
            for (const auto& path : *r.paths)
                for (const auto& hit : path.visits) {
                    const int e = hit.entry;
                    if (faces.entry_side(e) != SIDE_IN)
                        continue;
                    const int p = faces.entry_piece(e), g = path.origin;
                    const auto x = g < r.entries && faces.entry_side(g) == SIDE_IN ? s.in_field.at(g) : s.u.at(g);
                    ++atlas.cost.packets;
                    const Colour v = hit.weight * (hit.history == PathHistory::CHANGED ? x : x - first.at(g));
                    require(valid(v), "nonphysical packet");
                    if (faces.parts[faces.pieces[p].part].shared || !length(v))
                        continue;
                    packets.push_back({hit.preceding, e, v});
                    mean[p] = mean[p] + v;
                }
            const auto& G = table.G;
            atlas.cost.transfers = G.vals.size() + sc.handover.vals.size();
            Field values(G.vals.size()), sum(rhs.size());
            std::vector<size_t> terms(rhs.size());
            for (size_t j = 0; j < G.vals.size(); ++j) {
                const int o = G.cols[j], e = G.rows[j], p = faces.entry_piece(e);
                const Colour v = G.vals[j] * rest[o];
                require(valid(v), "nonphysical edge");
                values[j] = v;
                sum[e] = sum[e] + v;
                mean[p] = mean[p] + v;
                ++terms[e];
            }
            for (size_t j = 0; j < sc.handover.vals.size(); ++j) {
                const int e = sc.handover.rows[j];
                sum[e] = sum[e] + sc.handover.vals[j] * rest[sc.handover.cols[j]];
                ++terms[e];
            }
            Real peak = 0;
            for (const auto& group : sc.numbering.in_global)
                for (int e : group) {
                    const auto rebuilt = sum[e] + via[e];
                    require(same_sum(rebuilt, s.in_field[e], terms[e] + 3) && identical(s.xu[e], s.in_field[e]),
                            "transport replay disagrees with retained field");
                    peak = std::max(peak, length(rebuilt - s.in_field[e]));
                }
            for (size_t p = 0; p < mean.size(); ++p) {
                const auto& piece = faces.pieces[p];
                if (faces.parts[piece.part].shared)
                    continue;
                require(piece.area > 0, "invalid receiver area");
                mean[p] = (1 / (PI * piece.area)) * mean[p];
            }
            const auto common = common_field(faces, table, rest, values);
            constexpr size_t chart_budget = 64u << 20;
            require(atlas.build(faces, table, mean, packets, values, common, chart_budget) && atlas.terms,
                    "receiver projection failed");
            atlas.cost.seconds = std::chrono::duration<Real>(std::chrono::steady_clock::now() - start).count();
            std::printf("MATERIALIZE charts=%zu terms=%zu packets=%zu unmatched=%zu common_pairs=%zu IN_peak=%.12g\n",
                        atlas.accepted, atlas.terms, packets.size(), atlas.unmatched, atlas.common_pairs,
                        static_cast<double>(peak));
        }

        ObservationBuild build_cost() const override { return atlas.cost; }

        bool matches(const Carrier& c, const ReadInputs& input) const override {
            return &c == &frame.carrier() && input.scene == &frame.scene() && input.solution == &frame.solution();
        }

        bool evaluate(const FirstMeeting& m, int cell, Vec3 point, const DiffuseSurfacePoint& d, Colour& answer,
                      ObservationQuery& work) const override {
            if (!m.entered || m.cell != cell ||
                !(length(point - m.point) <= 64 * std::numeric_limits<Real>::epsilon()) ||
                !(length(d.geometric_normal - d.law_normal) <= Real(1e-5)))
                return false;
            const auto& sc = frame.scene();
            const auto& faces = sc.faces;
            const int c = sc.face_cell_of.at(cell);
            if (c < 0)
                return false;
            bool settled = false;
            ++work.entries;
            const int e = find_entry(faces, c, m.face, m.st, m.direction, &settled);
            if (settled || e < 0 || faces.entry_side(e) != SIDE_IN)
                return false;
            const int p = faces.entry_piece(e);
            Colour incident{};
            if (faces.parts[faces.pieces[p].part].shared || !atlas.query(p, m.st, incident, work))
                return false;
            answer = d.reflectance * incident;
            return valid(answer);
        }
    };
}  // namespace bolt::observation

namespace bolt {
    std::shared_ptr<const DirectObservation> make_observation(const FrameResult& frame) {
        return std::make_shared<observation::Prediction>(frame);
    }
}  // namespace bolt
