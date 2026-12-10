#include "bolt/solve/truth.hpp"

#include <cmath>
#include <cstdio>

#include <omp.h>

#include "bolt/read/particles.hpp"

namespace bolt {

    ParticleCounts count_particles(const Scene& scene, const Interface& itf, long per_batch,
                                   int batches, int first_batch) {
        const std::size_t n = static_cast<std::size_t>(itf.entry_count());
        const int threads = omp_get_max_threads();
        // Per batch the four quantities (y0, u, x0, xu); sums of the batches and their
        // squares.
        std::vector<std::vector<Colour>> sum(4, std::vector<Colour>(n)), sq = sum;
        double unbinned = 0.0, emitted = 0.0;
        std::vector<std::vector<double>> totals(4);
        for (int b = 0; b < batches; ++b) {
            std::vector<std::vector<std::vector<Colour>>> local(
                static_cast<std::size_t>(threads),
                std::vector<std::vector<Colour>>(4, std::vector<Colour>(n)));
            std::vector<double> lost(static_cast<std::size_t>(threads), 0.0);
            const ParticleLedger led = trace_particles(
                scene, per_batch, static_cast<long>(first_batch + b) * per_batch,
                [&](int t, const Crossing& c) {
                    const int e = find_entry(itf, c.region, c.face, c.st, c.direction);
                    if (e < 0) {
                        lost[static_cast<std::size_t>(t)] += c.flux.x + c.flux.y + c.flux.z;
                        return;
                    }
                    const int k = (c.into ? 2 : 0) + (c.scattered ? 1 : 0);
                    auto& v = local[static_cast<std::size_t>(t)][static_cast<std::size_t>(k)]
                                   [static_cast<std::size_t>(e)];
                    v = v + c.flux;
                });
            emitted += led.emitted.x + led.emitted.y + led.emitted.z;
            for (int k = 0; k < 4; ++k) {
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
        std::vector<Colour>* means[4] = {&c.y0, &c.u, &c.x0, &c.xu};
        std::vector<Colour>* errors[4] = {&c.y0_error, &c.u_error, &c.x0_error, &c.xu_error};
        const double B = batches;
        for (int k = 0; k < 4; ++k) {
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

    Agreement agree(const Interface& itf, const std::vector<Colour>& solved,
                    const std::vector<Colour>& counted, const std::vector<Colour>& error,
                    int side) {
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
        // Three channels a test: the chance that any of three lies beyond 3 se.
        a.allowed = a.entries * (1.0 - std::pow(1.0 - 0.0027, 3));
        return a;
    }

    std::vector<Agreement> report_against_particles(const Interface& itf, const Solution& s,
                                                    const ParticleCounts& c, bool by_face) {
        const char* names[4] = {"y0", "u", "x0", "xu"};
        const std::vector<Colour>* solved[4] = {&s.y0, &s.u, &s.x0, &s.xu};
        const std::vector<Colour>* counted[4] = {&c.y0, &c.u, &c.x0, &c.xu};
        const std::vector<Colour>* errors[4] = {&c.y0_error, &c.u_error, &c.x0_error,
                                                &c.xu_error};
        std::vector<Agreement> out;
        std::printf("  particles %ld in %d batches; crossings on no entry %.3e of the power\n",
                    c.particles, c.batches, c.unbinned);
        for (int k = 0; k < 4; ++k) {
            const int side = k < 2 ? SIDE_OUT : SIDE_IN;
            const Agreement a = agree(itf, *solved[k], *counted[k], *errors[k], side);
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
            const int faces = static_cast<int>(itf.regions.size()) * Region::FACES;
            for (int k = 0; k < 4; ++k) {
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
                                itf.regions[static_cast<std::size_t>(f / Region::FACES)]
                                    .name.c_str(),
                                f % Region::FACES, sv[static_cast<std::size_t>(f)],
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
