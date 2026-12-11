#include "bolt/backend/refine/loop.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>

namespace bolt {

    namespace {

        Real median(std::vector<Real> v) {
            if (v.empty()) {
                return 0.0;
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        }

        // The rule's view of each face, in the cells' own numbering.
        std::vector<FaceRound> face_rounds(const FrameResult& frame, const RuleLight& light,
                                           const RuleRound& judged, Real e, Real T) {
            const AssembledScene& scene = frame.scene();
            const Interface& itf = scene.faces;
            struct Acc {
                FaceRound f;
                std::vector<Real> r, d;
            };
            std::map<std::pair<int, int>, Acc> faces;
            for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
                const PositionPiece& pc = itf.pieces[p];
                Acc& a = faces[{scene.cell_of_face_cell[static_cast<std::size_t>(pc.cell)],
                                pc.face}];
                const int squares = itf.squares_of(pc.cell);
                if (a.f.squares_above.empty()) {
                    a.f.cell = scene.cell_of_face_cell[static_cast<std::size_t>(pc.cell)];
                    a.f.face = pc.face;
                    a.f.squares_above.assign(static_cast<std::size_t>(squares), 0);
                }
                a.f.pieces += 1;
                if (judged.r[p] < 0.0) {
                    continue;
                }
                a.f.lit += 1;
                a.r.push_back(judged.r[p]);
                a.d.push_back(judged.d[p]);
                if (!(e - judged.d[p] > 0.0)) {
                    a.f.held += 1;
                } else if (judged.r[p] > TAU_FACTOR * T * T * (e - judged.d[p])) {
                    a.f.above += 1;
                    int arg = 0;
                    Real most = -1.0;
                    for (int k = 0; k < squares; ++k) {
                        const Colour& dp = (*light.d_pos)[static_cast<std::size_t>(
                            itf.entry(static_cast<int>(p), SIDE_OUT, k))];
                        const Real v = dp.x + dp.y + dp.z;
                        if (v > most) {
                            most = v;
                            arg = k;
                        }
                    }
                    a.f.squares_above[static_cast<std::size_t>(arg)] += 1;
                }
            }
            for (const LeafSplit& s : judged.splits) {
                faces[{scene.cell_of_face_cell[static_cast<std::size_t>(s.cell)], s.face}]
                    .f.split += 1;
            }
            std::vector<FaceRound> out;
            for (auto& [key, a] : faces) {
                a.f.r_median = median(a.r);
                a.f.d_median = median(a.d);
                a.f.r_max = a.r.empty() ? 0.0 : *std::max_element(a.r.begin(), a.r.end());
                out.push_back(std::move(a.f));
            }
            return out;
        }

    }  // namespace

    Refinement refine(const std::vector<UnifiedCell>& cells, const RefineCounts& c,
                      const std::function<void(const RefineRound&)>& report) {
        if (c.rounds < 0 || !(c.e > 0.0) || !(c.T > 0.0)) {
            throw std::invalid_argument("refine: rounds not negative, e and T positive");
        }
        std::vector<Stage> stages = standard_stages(c.lamp);
        stages.push_back(scatter_stage(c.lamp, c.frame.solve));
        Refinement out;
        RuleMemory memory;
        for (int round = 0;; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            FrameCounts fc = c.frame;
            fc.splits = out.splits;
            out.frame = run_frame(cells, fc, stages);
            const Interface& itf = out.frame.scene().faces;
            const FieldSolution& solution = out.frame.solution();
            const RuleLight light{&solution.u, &solution.d_pos, &solution.d_dir,
                                  &out.scatter().d_pos};
            RuleRound judged = judge(itf, light, c.e, c.T, memory);

            RefineRound rep;
            rep.round = round;
            rep.pieces = itf.pieces.size();
            rep.entries = itf.entry_count();
            rep.edges_found = static_cast<int>(judged.edges.size());
            rep.edge_held = judged.edge_held;
            rep.edge_waiting = judged.edge_waiting;
            rep.leaves_settled = judged.leaves_settled;
            rep.leaves_above = judged.leaves_above;
            rep.pieces_held_by_direction = judged.pieces_held_by_direction;
            rep.faces = face_rounds(out.frame, light, judged, c.e, c.T);
            rep.costs = out.frame.costs;
            for (std::size_t k = 0; k < judged.edges.size(); ++k) {
                out.edges.push_back(judged.edges[k]);
                out.edge_ratios.push_back(judged.edge_ratios[k]);
            }
            out.r = std::move(judged.r);
            out.d = std::move(judged.d);
            out.r_raw = std::move(judged.raw);
            out.ended = judged.splits.empty();
            const bool last = round >= c.rounds;
            if (!out.ended && !last) {
                rep.split = static_cast<int>(judged.splits.size());
                rep.edge_split = judged.edge_split;
                out.splits.insert(out.splits.end(), judged.splits.begin(), judged.splits.end());
            }
            rep.seconds =
                std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
            out.rounds.push_back(rep);
            if (report) {
                report(rep);
            }
            if (out.ended || last) {
                break;
            }
        }
        return out;
    }

}  // namespace bolt
