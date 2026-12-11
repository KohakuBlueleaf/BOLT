#include "bolt/earlier/solve/truth.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <omp.h>

#include <stdexcept>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/read/particles.hpp"

namespace bolt {

    // ---- the tally of S, u and xu by entry ----

    namespace {
        constexpr int Q = 3;  // S, u, xu
    }

    EntryTally::EntryTally(const Interface& itf)
        : itf_(itf),
          n_(static_cast<std::size_t>(itf.entry_count())),
          threads_(omp_get_max_threads()) {
        sum_.assign(Q, std::vector<std::vector<Colour>>(1, std::vector<Colour>(n_)));
        sq_ = sum_;
        totals_.resize(Q);
    }

    void EntryTally::begin_batch() {
        local_.assign(static_cast<std::size_t>(threads_),
                      std::vector<std::vector<Colour>>(Q, std::vector<Colour>(n_)));
        exited_.assign(static_cast<std::size_t>(threads_), 0);
        lost_.assign(static_cast<std::size_t>(threads_), 0.0);
    }

    void EntryTally::add(int t, const Crossing& c) {
        const std::size_t th = static_cast<std::size_t>(t);
        // A particle's first crossing starts it, wherever it was emitted.
        if (c.ordinal == 0) {
            exited_[th] = 0;
        }
        if (!c.scattered) {
            return;
        }
        const int e = find_entry(itf_, c.region, c.face, c.st, c.direction);
        const bool first = !c.into && !exited_[th];
        if (!c.into) {
            exited_[th] = 1;
        }
        if (e < 0) {
            lost_[th] += c.flux.x + c.flux.y + c.flux.z;
            return;
        }
        auto& L = local_[th];
        const std::size_t i = static_cast<std::size_t>(e);
        if (c.into) {
            L[2][i] = L[2][i] + c.flux;
        } else {
            L[1][i] = L[1][i] + c.flux;
            if (first) {
                L[0][i] = L[0][i] + c.flux;
            }
        }
    }

    void EntryTally::add_chunk(const Crossing* c, std::size_t n) {
        // The threads' pieces start at a particle's first crossing.
        std::vector<std::size_t> start(static_cast<std::size_t>(threads_) + 1, n);
        start[0] = 0;
        for (int t = 1; t < threads_; ++t) {
            std::size_t at = n * static_cast<std::size_t>(t) / static_cast<std::size_t>(threads_);
            while (at < n && c[at].ordinal != 0) {
                ++at;
            }
            start[static_cast<std::size_t>(t)] = std::max(at, start[static_cast<std::size_t>(t) - 1]);
        }
#pragma omp parallel num_threads(threads_)
        {
            const int t = omp_get_thread_num();
            for (std::size_t i = start[static_cast<std::size_t>(t)];
                 i < start[static_cast<std::size_t>(t) + 1]; ++i) {
                add(t, c[i]);
            }
        }
    }

    void EntryTally::end_batch(Real emitted) {
        for (int k = 0; k < Q; ++k) {
            Real total = 0.0;
            std::vector<Colour>& s = sum_[static_cast<std::size_t>(k)][0];
            std::vector<Colour>& q = sq_[static_cast<std::size_t>(k)][0];
            for (std::size_t e = 0; e < n_; ++e) {
                Colour v{};
                for (int t = 0; t < threads_; ++t) {
                    v = v + local_[static_cast<std::size_t>(t)][static_cast<std::size_t>(k)][e];
                }
                s[e] = s[e] + v;
                q[e] = q[e] + v * v;
                total += v.x + v.y + v.z;
            }
            totals_[static_cast<std::size_t>(k)].push_back(total);
        }
        for (Real l : lost_) {
            unbinned_ += l;
        }
        emitted_ += emitted;
        batches_ += 1;
    }

    ParticleCounts EntryTally::finish(long per_batch) {
        ParticleCounts c;
        c.particles = per_batch * batches_;
        c.batches = batches_;
        c.batch_totals = totals_;
        c.unbinned = emitted_ > 0.0 ? unbinned_ / emitted_ : 0.0;
        std::vector<Colour>* means[Q] = {&c.S, &c.u, &c.xu};
        std::vector<Colour>* errors[Q] = {&c.S_error, &c.u_error, &c.xu_error};
        const Real B = batches_;
        for (int k = 0; k < Q; ++k) {
            means[k]->assign(n_, {});
            errors[k]->assign(n_, {});
            for (std::size_t e = 0; e < n_; ++e) {
                const Colour m = (1.0 / B) * sum_[static_cast<std::size_t>(k)][0][e];
                Colour se{};
                for (int ch = 0; ch < 3; ++ch) {
                    const Real var =
                        std::max(0.0, sq_[static_cast<std::size_t>(k)][0][e][ch] / B -
                                          m[ch] * m[ch]) *
                        B / (B - 1.0);
                    (ch == 0 ? se.x : ch == 1 ? se.y : se.z) = std::sqrt(var / B);
                }
                (*means[k])[e] = m;
                (*errors[k])[e] = se;
            }
        }
        return c;
    }

    ParticleCounts count_particles(const Scene& scene, const Interface& itf, long per_batch,
                                   int batches, int first_batch, Particles source) {
        EntryTally tally(itf);
        for (int b = 0; b < batches; ++b) {
            tally.begin_batch();
            const auto on = [&](int t, const Crossing& c) { tally.add(t, c); };
            const long first = static_cast<long>(first_batch + b) * per_batch;
            const ParticleLedger led =
                source == Particles::LAMPS
                    ? trace_particles(scene, per_batch, first, on)
                    : trace_environment_particles(scene, per_batch, first, on);
            tally.end_batch(led.emitted.x + led.emitted.y + led.emitted.z + led.entered.x +
                            led.entered.y + led.entered.z);
        }
        return tally.finish(per_batch);
    }

    ParticleCounts count_particles_from_store(const ReferenceReader& store,
                                              const Interface& itf, Particles source) {
        const std::uint32_t kind =
            source == Particles::LAMPS ? REFERENCE_LAMPS : REFERENCE_ENVIRONMENT;
        if (!store.has(kind)) {
            throw std::invalid_argument(
                std::string("the reference store holds no particles of the ") +
                (source == Particles::LAMPS ? "lamps" : "environment") +
                ": make it again with reference_store");
        }
        EntryTally tally(itf);
        long per_batch = 0;
        store.read(
            kind,
            [&](const StoredBatch&) { tally.begin_batch(); },
            [&](const Crossing* c, std::size_t n) { tally.add_chunk(c, n); },
            [&](const StoredBatch& b) {
                per_batch = static_cast<long>(b.particles);
                tally.end_batch(b.emitted.x + b.emitted.y + b.emitted.z + b.entered.x +
                                b.entered.y + b.entered.z);
            });
        return tally.finish(per_batch);
    }

    Real beyond_three(int dof) {
        // P(|t| > 3) for Student's t with dof degrees of freedom, by Simpson's rule on
        // [0, 3] of its density (the standard error is estimated from dof + 1 batches).
        const Real nu = dof;
        const Real c = std::exp(std::lgamma((nu + 1.0) / 2.0) - std::lgamma(nu / 2.0)) /
                         std::sqrt(nu * PI);
        auto f = [&](Real t) { return c * std::pow(1.0 + t * t / nu, -(nu + 1.0) / 2.0); };
        const int steps = 3000;
        const Real h = 3.0 / steps;
        Real sum = f(0.0) + f(3.0);
        for (int i = 1; i < steps; ++i) {
            sum += (i % 2 == 1 ? 4.0 : 2.0) * f(i * h);
        }
        return 1.0 - 2.0 * sum * h / 3.0;
    }

    Agreement agree(const Interface& itf, const std::vector<Colour>& solved,
                    const std::vector<Colour>& counted, const std::vector<Colour>& error,
                    int side, int batches) {
        Agreement a;
        Real diff = 0.0;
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
                    const Real se = error[i][ch];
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
            Real tse = 0.0;
            if (c.batches > 1) {
                const std::vector<Real>& t = c.batch_totals[static_cast<std::size_t>(k)];
                Real m = 0.0, q = 0.0;
                for (Real v : t) {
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
                std::vector<Real> sv(static_cast<std::size_t>(faces)), cv = sv, ev = sv;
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
                    const Real se = std::sqrt(ev[static_cast<std::size_t>(f)]);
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
