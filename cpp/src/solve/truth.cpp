#include "bolt/solve/truth.hpp"

#include <cmath>
#include <cstdio>

#include <omp.h>

#include <stdexcept>

#include "bolt/cells/ownership.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/read/particles.hpp"

namespace bolt {

    ParticleCounts count_particles(const Scene& scene, const Interface& itf, long per_batch,
                                   int batches, int first_batch, Particles source) {
        for (const Triangle& t : scene.triangles) {
            const Colour le = scene.materials[static_cast<std::size_t>(t.material)].emitted;
            if (le.x + le.y + le.z == 0.0) {
                continue;
            }
            bool in_face = false;
            for (const Region& r : scene.regions) {
                in_face = in_face || face_lying_in(r, t.p) >= 0;
            }
            if (!in_face) {
                throw std::invalid_argument(
                    "count_particles: an emitter not lying in a face (the lamp end's tally "
                    "needs each particle's start)");
            }
        }
        const std::size_t n = static_cast<std::size_t>(itf.entry_count());
        const int threads = omp_get_max_threads();
        // Per batch the three quantities (S, u, xu); sums of the batches and their squares.
        constexpr int Q = 3;
        std::vector<std::vector<Colour>> sum(Q, std::vector<Colour>(n)), sq = sum;
        double unbinned = 0.0, emitted = 0.0;
        std::vector<std::vector<double>> totals(Q);
        for (int b = 0; b < batches; ++b) {
            std::vector<std::vector<std::vector<Colour>>> local(
                static_cast<std::size_t>(threads),
                std::vector<std::vector<Colour>>(Q, std::vector<Colour>(n)));
            std::vector<double> lost(static_cast<std::size_t>(threads), 0.0);
            // Per thread: whether the current particle has left a cell since its first
            // surface event.
            std::vector<char> exited(static_cast<std::size_t>(threads), 0);
            const auto tally = [&](int t, const Crossing& c) {
                const std::size_t th = static_cast<std::size_t>(t);
                if (!c.scattered) {
                    exited[th] = 0;
                    return;
                }
                const int e = find_entry(itf, c.region, c.face, c.st, c.direction);
                const bool first = !c.into && !exited[th];
                if (!c.into) {
                    exited[th] = 1;
                }
                if (e < 0) {
                    lost[th] += c.flux.x + c.flux.y + c.flux.z;
                    return;
                }
                auto& L = local[th];
                const std::size_t i = static_cast<std::size_t>(e);
                if (c.into) {
                    L[2][i] = L[2][i] + c.flux;
                } else {
                    L[1][i] = L[1][i] + c.flux;
                    if (first) {
                        L[0][i] = L[0][i] + c.flux;
                    }
                }
            };
            const long first = static_cast<long>(first_batch + b) * per_batch;
            const ParticleLedger led =
                source == Particles::LAMPS
                    ? trace_particles(scene, per_batch, first, tally)
                    : trace_environment_particles(scene, per_batch, first, tally);
            emitted += led.emitted.x + led.emitted.y + led.emitted.z + led.entered.x +
                       led.entered.y + led.entered.z;
            for (int k = 0; k < Q; ++k) {
                double total = 0.0;
                for (std::size_t e = 0; e < n; ++e) {
                    Colour v{};
                    for (int t = 0; t < threads; ++t) {
                        v = v + local[static_cast<std::size_t>(t)][static_cast<std::size_t>(k)][e];
                    }
                    sum[static_cast<std::size_t>(k)][e] = sum[static_cast<std::size_t>(k)][e] + v;
                    sq[static_cast<std::size_t>(k)][e] = sq[static_cast<std::size_t>(k)][e] + v * v;
                    total += v.x + v.y + v.z;
                }
                totals[static_cast<std::size_t>(k)].push_back(total);
            }
            for (double l : lost) {
                unbinned += l;
            }
        }
        ParticleCounts c;
        c.particles = per_batch * batches;
        c.batches = batches;
        c.batch_totals = totals;
        c.unbinned = emitted > 0.0 ? unbinned / emitted : 0.0;
        std::vector<Colour>* means[Q] = {&c.S, &c.u, &c.xu};
        std::vector<Colour>* errors[Q] = {&c.S_error, &c.u_error, &c.xu_error};
        const double B = batches;
        for (int k = 0; k < Q; ++k) {
            means[k]->assign(n, {});
            errors[k]->assign(n, {});
            for (std::size_t e = 0; e < n; ++e) {
                const Colour m = (1.0 / B) * sum[static_cast<std::size_t>(k)][e];
                Colour se{};
                for (int ch = 0; ch < 3; ++ch) {
                    const double var =
                        std::max(0.0, sq[static_cast<std::size_t>(k)][e][ch] / B - m[ch] * m[ch]) *
                        B / (B - 1.0);
                    (ch == 0 ? se.x : ch == 1 ? se.y : se.z) = std::sqrt(var / B);
                }
                (*means[k])[e] = m;
                (*errors[k])[e] = se;
            }
        }
        return c;
    }

    double beyond_three(int dof) {
        // P(|t| > 3) for Student's t with dof degrees of freedom, by Simpson's rule on
        // [0, 3] of its density (the standard error is estimated from dof + 1 batches).
        const double nu = dof;
        const double c = std::exp(std::lgamma((nu + 1.0) / 2.0) - std::lgamma(nu / 2.0)) /
                         std::sqrt(nu * PI);
        auto f = [&](double t) { return c * std::pow(1.0 + t * t / nu, -(nu + 1.0) / 2.0); };
        const int steps = 3000;
        const double h = 3.0 / steps;
        double sum = f(0.0) + f(3.0);
        for (int i = 1; i < steps; ++i) {
            sum += (i % 2 == 1 ? 4.0 : 2.0) * f(i * h);
        }
        return 1.0 - 2.0 * sum * h / 3.0;
    }

    Agreement agree(const Interface& itf, const std::vector<Colour>& solved,
                    const std::vector<Colour>& counted, const std::vector<Colour>& error,
                    int side, int batches) {
        Agreement a;
        double diff = 0.0;
        for (int e = 0; e < itf.entry_count(); ++e) {
            if (itf.entry_side(e) != side) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(e);
            for (int ch = 0; ch < 3; ++ch) {
                a.solved_total += solved[i][ch];
                a.counted_total += counted[i][ch];
                diff += std::abs(solved[i][ch] - counted[i][ch]);
            }
            if (counted[i].x + counted[i].y + counted[i].z > 0.0) {
                a.entries += 1;
                bool out = false;
                for (int ch = 0; ch < 3; ++ch) {
                    const double se = error[i][ch];
                    out = out || (se > 0.0 && std::abs(solved[i][ch] - counted[i][ch]) > 3.0 * se);
                }
                a.beyond += out ? 1 : 0;
            }
        }
        a.mean_relative = a.counted_total > 0.0 ? diff / a.counted_total : 0.0;
        // Three channels a test: the chance that any of three lies beyond 3 se, the se
        // estimated from `batches` batches.
        a.allowed = a.entries * (1.0 - std::pow(1.0 - beyond_three(batches - 1), 3));
        return a;
    }

    std::vector<Agreement> report_against_particles(const Interface& itf,
                                                    const std::vector<Colour>& S,
                                                    const Solution* s, const ParticleCounts& c,
                                                    bool by_face) {
        // Without a solution only S is held.
        const int Q = s ? 3 : 1;
        const char* names[3] = {"S", "u", "xu"};
        const std::vector<Colour>* solved[3] = {&S, s ? &s->u : nullptr, s ? &s->xu : nullptr};
        const std::vector<Colour>* counted[3] = {&c.S, &c.u, &c.xu};
        const std::vector<Colour>* errors[3] = {&c.S_error, &c.u_error, &c.xu_error};
        std::vector<Agreement> out;
        std::printf("  particles %ld in %d batches; crossings on no entry %.3e of the power\n",
                    c.particles, c.batches, c.unbinned);
        for (int k = 0; k < Q; ++k) {
            const int side = k < 2 ? SIDE_OUT : SIDE_IN;
            const Agreement a = agree(itf, *solved[k], *counted[k], *errors[k], side, c.batches);
            double tse = 0.0;
            if (c.batches > 1) {
                const std::vector<double>& t = c.batch_totals[static_cast<std::size_t>(k)];
                double m = 0.0, q = 0.0;
                for (double v : t) {
                    m += v;
                    q += v * v;
                }
                m /= c.batches;
                tse = std::sqrt(std::max(0.0, q / c.batches - m * m) / (c.batches - 1.0));
            }
            std::printf("  %-2s: total solved %.6f counted %.6f +- %.6f (%+.3e, %+.1f se); "
                        "flux-weighted mean |solved - counted| / counted %.3e; beyond 3 se %d "
                        "of %d entries (chance %.1f)\n",
                        names[k], a.solved_total, a.counted_total, tse,
                        a.solved_total / a.counted_total - 1.0,
                        tse > 0.0 ? (a.solved_total - a.counted_total) / tse : 0.0,
                        a.mean_relative, a.beyond, a.entries, a.allowed);
            out.push_back(a);
        }
        if (by_face) {
            const int faces = itf.face_total();
            // The cell and face of each face index.
            std::vector<std::pair<int, int>> face_of(static_cast<std::size_t>(faces));
            for (int c = 0; c < static_cast<int>(itf.regions.size()); ++c) {
                for (int g = 0; g < itf.face_count(c); ++g) {
                    face_of[static_cast<std::size_t>(itf.face_index(c, g))] = {c, g};
                }
            }
            for (int k = 0; k < Q; ++k) {
                std::vector<double> sv(static_cast<std::size_t>(faces)), cv = sv, ev = sv;
                for (int e = 0; e < itf.entry_count(); ++e) {
                    if (itf.entry_side(e) != (k < 2 ? SIDE_OUT : SIDE_IN)) {
                        continue;
                    }
                    const PositionPiece& pc =
                        itf.pieces[static_cast<std::size_t>(itf.entry_piece(e))];
                    const std::size_t f =
                        static_cast<std::size_t>(itf.face_index(pc.cell, pc.face));
                    const std::size_t i = static_cast<std::size_t>(e);
                    sv[f] += (*solved[k])[i].x + (*solved[k])[i].y + (*solved[k])[i].z;
                    cv[f] += (*counted[k])[i].x + (*counted[k])[i].y + (*counted[k])[i].z;
                    const Colour se = (*errors[k])[i];
                    ev[f] += se.x * se.x + se.y * se.y + se.z * se.z;
                }
                std::printf("  %s by face (region.face: solved / counted, difference in "
                            "standard errors of the face's sum, entries' errors added as if "
                            "independent):\n   ",
                            names[k]);
                int shown = 0;
                for (int f = 0; f < faces; ++f) {
                    if (cv[static_cast<std::size_t>(f)] == 0.0 &&
                        sv[static_cast<std::size_t>(f)] == 0.0) {
                        continue;
                    }
                    const double se = std::sqrt(ev[static_cast<std::size_t>(f)]);
                    std::printf(" %s.%d %.4f/%.4f (%+.1f)",
                                itf.regions[static_cast<std::size_t>(
                                                face_of[static_cast<std::size_t>(f)].first)]
                                    .name.c_str(),
                                face_of[static_cast<std::size_t>(f)].second, sv[static_cast<std::size_t>(f)],
                                cv[static_cast<std::size_t>(f)],
                                se > 0.0 ? (sv[static_cast<std::size_t>(f)] -
                                            cv[static_cast<std::size_t>(f)]) /
                                               se
                                         : 0.0);
                    if (++shown % 4 == 0) {
                        std::printf("\n   ");
                    }
                }
                std::printf("\n");
            }
        }
        return out;
    }

}  // namespace bolt
