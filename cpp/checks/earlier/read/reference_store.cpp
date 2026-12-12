// Check: the reference store (read/reference_store.hpp) holds the cell-free particles'
// crossings and the tally made from the file is the tally made from the live particles.
// On `room` (4 batches of 2000 particles of the lamp, an interface of n 4, K 4; the file's
// groups are 1000 records and a read 4000, so the edges of both are met many times):
// (1) with ONE thread, the counts S, u, xu (their means, their errors, the batches' totals,
//     the flux placed on no entry) built by count_particles_from_store equal, bit for bit,
//     those built by the same tally (EntryTally) from the live crossings of the same
//     stream passed through the store's 32-bit records (quantised);
// (2) with every thread, the same two agree to rounding of the order of the sums (numerics'
//     check_ledger of the flux);
// (3) the store's own numbers: a batch's crossings and ledger as written (the ledger's
//     emitted power equals the live ledger's), the records' round trip of a crossing (the
//     flux to 32-bit rounding), and the file's size = header + blocks + 40 bytes a crossing;
// (4) the refusals: a store of another scene (room against box) says so by a sentence; a
//     file that is no store; no reference given.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/reference_store.hpp"
#include "bolt/earlier/read/entry_tally.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    constexpr int BATCHES = 4;
    constexpr long PER_BATCH = 2000;
    // Small groups and small reads, so that the file's group edges and a read's cut of a
    // particle (its carry) are met many times in a store this small.
    constexpr std::size_t FLUSH = 1000, READ = 4000;

    Real total(Colour c) {
        return c.x + c.y + c.z;
    }

    // The worst difference of two counts, over the largest flux of either, and whether
    // they are equal to the bit.
    struct Gap {
        Real worst = 0.0;
        bool exact = true;
    };

    void compare(const std::vector<Colour>& a, const std::vector<Colour>& b, Real scale, Gap* g) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            for (int ch = 0; ch < 3; ++ch) {
                g->exact = g->exact && a[i][ch] == b[i][ch];
                g->worst = std::max(g->worst, std::fabs(a[i][ch] - b[i][ch]) / scale);
            }
        }
    }

    Gap compare_counts(const ParticleCounts& a, const ParticleCounts& b, Real scale) {
        Gap g;
        compare(a.S, b.S, scale, &g);
        compare(a.u, b.u, scale, &g);
        compare(a.xu, b.xu, scale, &g);
        compare(a.S_error, b.S_error, scale, &g);
        compare(a.u_error, b.u_error, scale, &g);
        compare(a.xu_error, b.xu_error, scale, &g);
        for (std::size_t k = 0; k < a.batch_totals.size(); ++k) {
            for (std::size_t j = 0; j < a.batch_totals[k].size(); ++j) {
                g.exact = g.exact && a.batch_totals[k][j] == b.batch_totals[k][j];
                g.worst = std::max(g.worst, std::fabs(a.batch_totals[k][j] - b.batch_totals[k][j]) / scale);
            }
        }
        g.exact = g.exact && a.unbinned == b.unbinned;
        return g;
    }

    // Makes the store of `scene` on `path` and counts the same live crossings (quantised).
    ParticleCounts store_and_count_live(const Scene& scene, const Interface& itf,
                                        const std::string& path, ParticleLedger* ledger,
                                        std::uint64_t* crossings, std::uint64_t* bytes) {
        ReferenceWriter writer(path, "room", scene, FLUSH);
        EntryTally tally(itf);
        for (int b = 0; b < BATCHES; ++b) {
            writer.begin_batch(REFERENCE_LAMPS, static_cast<std::uint64_t>(b), PER_BATCH);
            tally.begin_batch();
            const ParticleLedger led = trace_particles(
                scene, PER_BATCH, static_cast<long>(b) * PER_BATCH, [&](int t, const Crossing& c) {
                    writer.add(t, c);
                    tally.add(t, quantised(c));
                });
            writer.end_batch(led);
            tally.end_batch(total(led.emitted) + total(led.entered));
            if (b == 0) {
                *ledger = led;
            }
        }
        *crossings = writer.crossings();
        *bytes = writer.bytes();
        return tally.finish(PER_BATCH);
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const Scene scene = scene_by_name("room", 16, 9);
    const Interface itf = build_interface(scene, 4, 4);
    const std::string path =
        (std::filesystem::temp_directory_path() / "bolt_check_reference_store.bref").string();
    bool ok = true;
    const int threads = omp_get_max_threads();
    for (const int use : {1, threads}) {
        omp_set_num_threads(use);
        ParticleLedger first_ledger;
        std::uint64_t crossings = 0, bytes = 0;
        const ParticleCounts live =
            store_and_count_live(scene, itf, path, &first_ledger, &crossings, &bytes);
        const ReferenceReader reader(path, READ);
        reader.require_scene(scene);
        const ParticleCounts stored = count_particles_from_store(reader, itf);
        Real power = 0.0;
        for (const Colour& c : live.xu) {
            power += total(c);
        }
        const Gap g = compare_counts(live, stored, std::max<Real>(power, 1.0));
        const bool pass = use == 1 ? g.exact : g.worst <= numerics().check_ledger;
        std::printf("%d thread%s: S, u, xu, their errors and totals from the store against "
                    "the live crossings through the 32-bit records: %s, worst difference "
                    "%.2e of the xu flux (%.6g); %llu crossings in %llu bytes  %s\n",
                    use, use == 1 ? "" : "s", g.exact ? "equal to the bit" : "not equal to the bit",
                    g.worst, power, static_cast<unsigned long long>(crossings),
                    static_cast<unsigned long long>(bytes), pass ? "ok" : "FAIL");
        ok = pass && ok;
        // The store's own numbers.
        const std::vector<StoredBatch> batches = reader.batches(REFERENCE_LAMPS);
        std::uint64_t held = 0;
        for (const StoredBatch& b : batches) {
            held += b.crossings;
        }
        const Real emitted_gap = std::fabs(total(batches[0].emitted) - total(first_ledger.emitted)) /
                                 total(first_ledger.emitted);
        const std::uintmax_t size = std::filesystem::file_size(path);
        const std::uintmax_t expect = 104 + BATCHES * 152 + held * 40;
        const bool own = batches.size() == BATCHES && held == crossings && size == expect &&
                         emitted_gap <= numerics().check_ledger;
        std::printf("  the file: %zu batches, %llu crossings, size %ju (header + blocks + 40 a "
                    "crossing = %ju), the batch's emitted power %.6g against the live ledger's "
                    "(%.1e)  %s\n",
                    batches.size(), static_cast<unsigned long long>(held), size, expect,
                    total(batches[0].emitted), emitted_gap, own ? "ok" : "FAIL");
        ok = own && ok;
    }
    omp_set_num_threads(threads);
    // The records' round trip.
    {
        Crossing c;
        c.region = 3;
        c.face = 5;
        c.into = true;
        c.st = {0.123456789, 0.987654321};
        c.direction = {0.267261241912, -0.534522483825, 0.801783725737};
        c.flux = {0.3333333333, 12.345678901, 1.0e-6};
        c.ordinal = 7;
        c.scattered = true;
        const Crossing r = quantised(c);
        Real worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(r.flux[ch] - c.flux[ch]) / c.flux[ch]);
            worst = std::max(worst, std::fabs(r.direction[ch] - c.direction[ch]));
        }
        const bool pass = r.region == 3 && r.face == 5 && r.into && r.scattered && r.ordinal == 7 &&
                          worst < 1.0e-7;
        std::printf("a record's round trip: the largest relative flux and absolute direction "
                    "difference %.2e (32-bit reals)  %s\n",
                    worst, pass ? "ok" : "FAIL");
        ok = pass && ok;
    }
    // The refusals.
    {
        const ReferenceReader reader(path);
        std::string said;
        try {
            reader.require_scene(scene_by_name("box", 16, 9));
        } catch (const std::invalid_argument& e) {
            said = e.what();
        }
        const bool refused = said.find("another scene") != std::string::npos;
        std::printf("a store of room against box: \"%s\"  %s\n", said.substr(0, 90).c_str(),
                    refused ? "ok" : "FAIL");
        ok = refused && ok;
        std::string junk;
        const std::string bad =
            (std::filesystem::temp_directory_path() / "bolt_check_not_a_store.bref").string();
        {
            std::FILE* f = std::fopen(bad.c_str(), "wb");
            std::fputs("this is not a reference store, only text long enough to fill a header, "
                       "padded to more than a header's size so the magic is what is wrong..........",
                       f);
            std::fclose(f);
        }
        try {
            const ReferenceReader nonsense(bad);
        } catch (const std::runtime_error& e) {
            junk = e.what();
        }
        std::filesystem::remove(bad);
        const bool no_store = junk.find("is not a store") != std::string::npos;
        std::printf("a file that is no store: \"%s\"  %s\n", junk.substr(0, 80).c_str(),
                    no_store ? "ok" : "FAIL");
        ok = no_store && ok;
        std::string none;
        try {
            (void)reference_path("", "room");
        } catch (const std::runtime_error& e) {
            none = e.what();
        }
        const bool how = none.find("reference_store room OUT") != std::string::npos ||
                         std::getenv("BOLT_REFERENCE") != nullptr;
        std::printf("no reference given: \"%s\"  %s\n", none.substr(0, 90).c_str(),
                    how ? "ok" : "FAIL");
        ok = how && ok;
    }
    std::filesystem::remove(path);
    return ok ? 0 : 1;
}
