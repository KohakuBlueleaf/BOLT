// Check (docs/implementation.md 6, the frame of the back end): ONCE BEFORE THE LOOP, THE LOOP,
// ONCE AFTER THE LOOP, with every other operation a stage.
// (a) The frame's solution against the hand-written chain of calls (assemble, bind, the
//     carrier, the lamp side, the solve, the differences, as the programs make it): the
//     right-hand side, u, xu, the in-field, d_pos and d_dir bit for bit, on the room and the
//     mirror wall, from the unified cells and from cells bound before.
// (b) The refusals, by name and before anything runs: a need nobody makes; two makers of one
//     name; a stage that makes what the frame makes; a stage before the loop that needs the
//     solution or the product of a stage after it; stages that need each other; a loop with
//     no right-hand side; two stages of one name; and that a refused list runs no stage.
// (c) The order: a stage listed before the stage that makes what it needs runs after it; a
//     stage after the loop reads the solution; the registry answers by name and type.
// (d) The optional truth stage (the particle tally) and a stage of a user, after the loop.
// (e) No stage includes the frame.
// (f) The cost table by stage on the room, the mirror wall and the glass room at n 4, K 2.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    ArrangementCounts arrangement_counts(int n, int K) {
        ArrangementCounts c;
        c.n = n;
        c.K = K;
        c.passage = {3, 3, 64, 1};
        c.handover_m = 8;
        c.table_q = 4;
        c.table_s = 4;
        return c;
    }

    LampCounts lamp_counts(long lines) {
        LampCounts c;
        c.lines = lines;
        c.direction_side = 8;
        c.max_events = 64;
        c.max_steps = 4096;
        c.stream = 5;
        return c;
    }

    FrameCounts frame_counts(const ArrangementCounts& a) {
        FrameCounts f;
        f.handover_m = a.handover_m;
        f.table_q = a.table_q;
        f.table_s = a.table_s;
        f.builder = a.passage;
        f.solve.max_rounds = 400;
        return f;
    }

    std::vector<UnifiedCell> cells_of(Arrangement a) {
        std::vector<UnifiedCell> cells;
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        return cells;
    }

    bool same(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t k = 0; k < a.size(); ++k) {
            if (a[k].x != b[k].x || a[k].y != b[k].y || a[k].z != b[k].z) {
                return false;
            }
        }
        return true;
    }

    // (a)
    void check_same_as_the_chain(const std::string& name) {
        std::printf("%s: the frame against the chain of calls\n", name.c_str());
        const ArrangementCounts counts = arrangement_counts(4, 2);
        const LampCounts lamp = lamp_counts(100000);
        // The chain as a program writes it.
        BoundArrangement b = bind(make_arrangement(name, 8, 8, counts), counts);
        const Carrier carrier(b.pointers());
        const LampSide side = lamp_side(carrier, b.scene, lamp);
        // The unmixed light of every cell with a ray part goes by lines (the entry relation).
        std::vector<char> chosen(b.cells.size(), 0);
        for (std::size_t c = 0; c < b.cells.size(); ++c) {
            chosen[c] = b.cells[c].geometry.has_region() && b.cells[c].rays.present() ? 1 : 0;
        }
        KeptCounts kept;
        kept.l_p = counts.passage.l_p;
        kept.l_d = counts.passage.l_d;
        kept.max_events = counts.passage.max_events;
        kept.max_steps = 64 * counts.passage.max_events;
        kept.stream = counts.passage.stream + 2000;
        const EntryRelation relation = kept_relation(carrier, b.scene, chosen, kept, nullptr);
        FieldSolution chain = solve(b.cells, b.operators, b.scene, side.S, side.laid_in,
                                    frame_counts(counts).solve, &relation);
        make_differences(b.scene, b.operators, chain, nullptr, &relation);
        // The frame, from the unified cells.
        FrameResult frame = run_frame(cells_of(make_arrangement(name, 8, 8, counts)),
                                      frame_counts(counts), standard_stages(lamp));
        const FieldSolution& f = frame.solution();
        const std::vector<Colour>& S = frame.products.get<std::vector<Colour>>(product::S);
        expect(same(S, side.S) && same(frame.products.get<std::vector<Colour>>(product::LAID_IN),
                                       side.laid_in),
               "the right-hand side S and laid_in are the chain's, bit for bit");
        expect(same(f.u, chain.u) && same(f.xu, chain.xu) && same(f.in_field, chain.in_field),
               "u, xu and the in-field are the chain's, bit for bit (rounds " +
                   std::to_string(f.rounds) + " and " + std::to_string(chain.rounds) + ")");
        expect(same(f.d_pos, chain.d_pos) && same(f.d_dir, chain.d_dir) && !f.d_pos.empty(),
               "d_pos and d_dir are the chain's, bit for bit");
        expect(frame.products.has(product::LAMP_LEDGER) && frame.products.has(product::DIFFERENCES) &&
                   frame.products.has(product::LAMP_SEQUENCES) &&
                   frame.products.has(product::SOURCE_CARRIERS),
               "the stages' products are in the registry (the lamp end's channels and carriers too)");
        // From cells bound before.
        BoundArrangement again = bind(make_arrangement(name, 8, 8, counts), counts);
        FrameResult from_bound =
            run_frame_bound(std::move(again.cells), std::move(again.scene),
                            std::move(again.operators), frame_counts(counts), standard_stages(lamp));
        expect(same(from_bound.solution().u, chain.u) &&
                   same(from_bound.solution().d_dir, chain.d_dir),
               "from cells bound before: the same, bit for bit");
        std::printf("  stages ran: ");
        for (const StageCost& c : frame.costs) {
            std::printf("%s%s", c.name.c_str(), &c == &frame.costs.back() ? "\n" : ", ");
        }
    }

    // A stage that makes `makes` from `needs` and counts how often it ran.
    Stage tagged(const std::string& name, When when, std::vector<std::string> needs,
                 std::vector<std::string> makes, std::vector<std::string>* log) {
        Stage s;
        s.name = name;
        s.when = when;
        s.needs = needs;
        s.makes = makes;
        s.run = [name, makes, log](StageContext& ctx, StageCost&) {
            log->push_back(name);
            for (const std::string& m : makes) {
                ctx.products.make<int>(m, 1, name);
            }
        };
        return s;
    }

    std::string refusal(const std::vector<Stage>& stages) {
        try {
            order_stages(stages);
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "";
    }

    // (b), (c)
    void check_order_and_refusals() {
        std::printf("the order and the refusals\n");
        std::vector<std::string> log;
        const Stage lamp = lamp_end_stage(lamp_counts(1000));
        const auto word = [](const std::string& said, const char* piece) {
            return said.find(piece) != std::string::npos;
        };
        std::string said = refusal({lamp, tagged("ghost reader", When::BEFORE_LOOP, {"ghost"}, {"x"}, &log)});
        expect(word(said, "ghost reader") && word(said, "'ghost'") && word(said, "nobody"),
               "a need nobody makes is refused by name: " + said);
        said = refusal({lamp, tagged("one", When::BEFORE_LOOP, {}, {"x"}, &log),
                        tagged("two", When::AFTER_LOOP, {}, {"x"}, &log)});
        expect(word(said, "'x'") && word(said, "'one'") && word(said, "'two'"),
               "two makers of one name are refused: " + said);
        said = refusal({lamp, tagged("thief", When::BEFORE_LOOP, {}, {product::SCENE}, &log)});
        expect(word(said, "thief") && word(said, "frame makes"),
               "a stage that makes what the frame makes is refused: " + said);
        said = refusal({lamp, tagged("early", When::BEFORE_LOOP, {product::SOLUTION}, {"x"}, &log)});
        expect(word(said, "early") && word(said, "solution") && word(said, "after this stage"),
               "a stage before the loop that needs the solution is refused: " + said);
        said = refusal({lamp, tagged("late", When::AFTER_LOOP, {}, {"y"}, &log),
                        tagged("early", When::BEFORE_LOOP, {"y"}, {"x"}, &log)});
        expect(word(said, "early") && word(said, "'y'") && word(said, "after the loop"),
               "a stage before the loop that needs a product made after it is refused: " + said);
        said = refusal({lamp, tagged("a", When::BEFORE_LOOP, {"q"}, {"p"}, &log),
                        tagged("b", When::BEFORE_LOOP, {"p"}, {"q"}, &log)});
        expect(word(said, "need each other"), "stages that need each other are refused: " + said);
        said = refusal({tagged("only", When::BEFORE_LOOP, {}, {"x"}, &log)});
        expect(word(said, "the loop needs 'S'"), "a loop with no right-hand side is refused: " + said);
        said = refusal({lamp, lamp});
        expect(word(said, "two stages are named"), "two stages of one name are refused: " + said);
        // Refused before anything runs: the first stage of a refused list does not run.
        log.clear();
        const ArrangementCounts counts = arrangement_counts(2, 2);
        bool threw = false;
        try {
            run_frame(cells_of(make_arrangement("room", 8, 8, counts)), frame_counts(counts),
                      {lamp_end_stage(lamp_counts(1000)),
                       tagged("runs first", When::BEFORE_LOOP, {}, {"x"}, &log),
                       tagged("ghost reader", When::BEFORE_LOOP, {"ghost"}, {"z"}, &log)});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw && log.empty(), "a refused list runs no stage");
        // The order: a stage listed first that needs what a later one makes runs second,
        // and a stage after the loop reads the solution.
        log.clear();
        Stage reader = tagged("needs S", When::BEFORE_LOOP, {product::S}, {"seen S"}, &log);
        Stage after = tagged("after reads solution", When::AFTER_LOOP, {product::SOLUTION, "seen S"},
                             {"final"}, &log);
        after.run = [&log](StageContext& ctx, StageCost&) {
            log.push_back("after reads solution");
            ctx.products.make<int>("final", ctx.products.get<FieldSolution>(product::SOLUTION).rounds,
                                   "after reads solution");
        };
        FrameResult r = run_frame(cells_of(make_arrangement("room", 8, 8, counts)),
                                  frame_counts(counts), {reader, after, lamp_end_stage(lamp_counts(1000))});
        expect(log.size() == 2 && log[0] == "needs S" && log[1] == "after reads solution",
               "a stage listed before the stage that makes what it needs runs after it");
        expect(r.products.get<int>("final") == r.solution().rounds && r.solution().rounds > 0,
               "a stage after the loop reads the solution from the registry");
        std::string type_said;
        try {
            r.products.get<double>("final");
        } catch (const std::logic_error& error) {
            type_said = error.what();
        }
        std::string name_said;
        try {
            r.products.get<int>("nothing");
        } catch (const std::out_of_range& error) {
            name_said = error.what();
        }
        expect(!type_said.empty() && name_said.find("'nothing' was not made") != std::string::npos,
               "the registry refuses a wrong type and a name nobody made: " + name_said);
        // A stage that does not make what it declares.
        Stage liar = tagged("liar", When::BEFORE_LOOP, {}, {"promised"}, &log);
        liar.run = [](StageContext&, StageCost&) {};
        std::string runtime_said;
        try {
            run_frame(cells_of(make_arrangement("room", 8, 8, counts)), frame_counts(counts),
                      {lamp_end_stage(lamp_counts(1000)), liar});
        } catch (const std::runtime_error& error) {
            runtime_said = error.what();
        }
        expect(runtime_said.find("did not make its product 'promised'") != std::string::npos,
               "a stage that does not make its product is refused: " + runtime_said);
    }

    // (d)
    void check_tally_stage() {
        std::printf("the optional truth stage\n");
        const ArrangementCounts counts = arrangement_counts(4, 2);
        TallyCounts t;
        t.batches = 4;
        t.particles = 20000;
        t.max_events = 64;
        t.max_steps = 4096;
        t.stream = 3;
        std::vector<Stage> stages = standard_stages(lamp_counts(100000));
        stages.push_back(particle_tally_stage(t));
        FrameResult r = run_frame(cells_of(make_arrangement("room", 8, 8, counts)),
                                  frame_counts(counts), stages);
        const ParticleTally& tally = r.products.get<ParticleTally>(product::PARTICLE_TALLY);
        std::printf("  tally: %d batches, %ld lines in the ledger\n", tally.batches, tally.ledger.lines);
        expect(tally.batches == 4 && !tally.after.mean.empty() && r.costs.back().name == "particle tally",
               "the particle tally runs once after the loop and is in the registry");
    }

    // (e)
    void check_no_stage_includes_the_frame() {
        namespace fs = std::filesystem;
        const fs::path root = BOLT_SOURCE_DIR;
        long files = 0, faults = 0;
        for (const char* stage : {"assembly", "carry", "empty", "interface", "lamp", "read", "solve"}) {
            for (const char* top : {"include/bolt/backend", "src/backend"}) {
                const fs::path dir = root / top / stage;
                if (!fs::exists(dir)) {
                    continue;
                }
                for (const auto& entry : fs::directory_iterator(dir)) {
                    if (!entry.is_regular_file()) {
                        continue;
                    }
                    ++files;
                    std::ifstream in(entry.path());
                    std::string line;
                    while (std::getline(in, line)) {
                        if (line.find("#include") != std::string::npos &&
                            line.find("bolt/backend/frame/") != std::string::npos) {
                            ++faults;
                            std::printf("  %s includes the frame\n", entry.path().string().c_str());
                        }
                    }
                }
            }
        }
        std::printf("no stage includes the frame: %ld files, %ld faults\n", files, faults);
        expect(files > 0 && faults == 0, "no stage includes the frame");
    }

    // (f)
    void print_costs(const std::string& name) {
        std::printf("\ncost by stage: %s, n 4, K 2\n", name.c_str());
        const ArrangementCounts counts = arrangement_counts(4, 2);
        Arrangement arrangement = make_arrangement(name, 24, 24, counts);
        const CarryCamera camera = arrangement.camera;
        FrameResult r = run_frame(cells_of(std::move(arrangement)), frame_counts(counts),
                                  standard_stages(lamp_counts(100000)));
        // The read is its own call on the result: a picture of 24 x 24 pixels, 2 samples,
        // e = 0.02, lattices of 4 x 4, and its stats go to the table.
        ReadInputs inputs;
        inputs.scene = &r.scene();
        inputs.solution = &r.solution();
        ReadOptions options;
        options.e = 0.02;
        options.g = 4;
        options.g_direct = 4;
        options.max_events = 128;
        options.max_steps = 512;
        options.stream = 11;
        const auto t0 = std::chrono::steady_clock::now();
        const Reader reader(r.carrier(), inputs, options);
        const ReadPicture picture = read_render(reader, camera, 2);
        ReadCost read;
        read.stats = picture.stats;
        read.primary_lines = 24L * 24 * 2;
        read.seconds = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
        print_cost_table(stdout, r, &read);
        expect(r.costs.size() == 6 && r.costs[0].name == "assembly" && r.costs[2].name == "lamp end" &&
                   r.costs[3].name == "kept relation" && r.costs[4].name == "loop" &&
                   r.costs[5].name == "differences",
               name + ": the cost rows are the stages in the order they ran");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_same_as_the_chain("room");
    check_same_as_the_chain("mirror_wall");
    check_order_and_refusals();
    check_tally_stage();
    check_no_stage_includes_the_frame();
    for (const char* name : {"room", "mirror_wall", "room_glass"}) {
        print_costs(name);
    }
    std::printf("backend_frame: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
