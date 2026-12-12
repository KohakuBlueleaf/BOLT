#include "bolt/earlier/read/entry_tally.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <omp.h>

#include <stdexcept>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/core/squares.hpp"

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
                        std::max(Real(0), sq_[static_cast<std::size_t>(k)][0][e][ch] / B -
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

}  // namespace bolt
