// Property: the ledger of the whole source's energy into the field (docs/implementation.md 6). What the sources emitted
// is what the lamp side sent to the sink, absorbed, cut or lost before the field (or left unresolved: a line a cell's
// work budget ended), plus what the field absorbed in the cells (by the builders' losses, or by the cell's own sum),
// sent to the sink, lost in transport or left unresolved. The field's input is the lamp side's S and laid_in. Each
// line below says the scene, what was measured (every term as a share of the emitted power), the theoretical value
// (the shares add to 1) and the error; nothing is judged.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/cells.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    // The counts of the assembly of this check (arguments, no default elsewhere).
    constexpr int HANDOVER_M = 4, TABLE_S = 4;

    struct Built {
        std::vector<UnifiedCell> cells;
        AssembledScene scene;
        Operators ops;
        // The carrier of the cells bound to the assembly's entries (the lamp side's).
        std::unique_ptr<Carrier> carrier;
    };

    std::unique_ptr<Built> build(std::vector<UnifiedCell> cells, const FieldBuildCounts& counts) {
        auto b = std::make_unique<Built>();
        b->cells = std::move(cells);
        b->scene = assemble(b->cells, HANDOVER_M, TABLE_S);
        b->ops = prepare_operators(b->cells, b->scene, counts);
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : b->cells) {
            pointers.push_back(&c);
        }
        b->carrier = std::make_unique<Carrier>(pointers);
        return b;
    }

    // The lamp side of a scene: lines of the sources to their first meeting of a surface
    // (the counts of this run, arguments).
    LampSide lamp_of(const Built& b, long lines, std::uint64_t stream) {
        LampCounts c;
        c.lines = lines;
        c.direction_side = 8;
        c.max_events = 64;
        c.max_steps = 4096;
        c.stream = stream;
        return lamp_side(*b.carrier, b.scene, c);
    }

    std::vector<UnifiedCell> cells_of(const Arrangement& a) {
        std::vector<UnifiedCell> cells;
        for (const HandmadeCell& h : a.cells) {
            cells.push_back(h.cell);
        }
        return cells;
    }

    FieldSolution run(const Built& b, const std::vector<Colour>& S, int coarse, const std::vector<Colour>& laid = {}) {
        SolveOptions o;
        o.max_rounds = 400;
        o.coarse_block = coarse;
        return solve(b.cells, b.ops, b.scene, S, laid, o);
    }

    ArrangementCounts room_counts(int n, int K, int l) {
        ArrangementCounts c;
        c.n = n;
        c.K = K;
        c.passage = {l, l, 64, 1};
        return c;
    }

    const Colour PANEL_L{12.0, 11.0, 9.5};

    // The room with a glossy floor, a scattering box and a glass ball standing on it.
    std::vector<UnifiedCell> mixed_room(const ArrangementCounts& c) {
        const Arrangement a = make_arrangement("room", 8, 8, c);
        std::vector<UnifiedCell> cells = cells_of(a);
        HandmadeCell floor_cell =
            glossy_slab({2.2, 0.1, 2.6}, c.n, c.K, 3, {0.40, 0.36, 0.32}, {0.15, 0.15, 0.15}, 50.0, c.passage);
        floor_cell.cell.placement.origin = {2.0, -0.1, 2.5};
        cells[0] = floor_cell.cell;
        HandmadeCell fog = scattering_box({0.5, 0.4, 0.5}, c.n, c.K, 2.0, {0.8, 0.8, 0.8});
        fog.cell.placement.origin = {1.0, 0.4, 1.2};
        cells.push_back(fog.cell);
        HandmadeCell ball = glass_ball({0.5, 0.5, 0.5}, c.n, c.K, 0.4, 1.5);
        ball.cell.placement.origin = {3.0, 0.5, 3.0};
        cells.push_back(ball.cell);
        return cells;
    }

    FieldBuildCounts build_counts(int l, std::uint64_t stream) {
        FieldBuildCounts f;
        f.l_p = l;
        f.l_d = l;
        f.max_events = 64;
        f.stream = stream;
        return f;
    }

    // Isolate the boundary tags from transport and from the sky. Supply a
    // typed source through normal binding; test every slot, not just totals.
    void check_flight_sources(const Arrangement& a) {
        auto cells = cells_of(a);
        int emitter = -1;
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i].source.present()) {
                if (emitter != -1)
                    throw std::logic_error("fixture needs one emitter");
                emitter = int(i);
            }
        }
        if (emitter < 0)
            throw std::logic_error("missing handmade source");
        auto& lamp = cells[emitter];
        lamp.abilities.set(Ability::SOURCE_FIELD);
        lamp.declaration.source = SourceAsks::FIELD;
        lamp.callbacks.express_source = [](const CellEntries& e) {
            SourceVector in, out;
            in.set = {SetKind::IN, 0};
            out.set = {SetKind::OUT, 0};
            in.values.resize(e.in_count());
            out.values.resize(e.out_count());
            in.values.at(0) = Colour{2, 3, 5};
            out.values.at(0) = Colour{7, 11, 13};
            return std::vector<SourceVector>{in, out};
        };
        auto b = build(std::move(cells), build_counts(3, 1));
        LampCounts c{};
        c.lines = 1;
        c.direction_side = 1;
        c.max_events = 64;
        c.max_steps = 4096;
        c.stream = 1;
        c.field_sources = SOURCES_FIELD;
        c.want_flight = true;
        const auto light = lamp_side(*b->carrier, b->scene, c);
        const auto& num = b->scene.numbering;
        const auto i = size_t(num.in_global.at(emitter).at(0));
        const auto o = size_t(num.out_global.at(emitter).at(0));
        const auto same = [](Colour actual, Colour expected) {
            if (actual.x != expected.x || actual.y != expected.y || actual.z != expected.z)
                throw std::logic_error("Flight IN/OUT source deposit mismatch");
        };
        for (size_t k = 0; k < size_t(num.unknown_count); ++k) {
            const Colour in = k == i ? Colour{2, 3, 5} : Colour{};
            const Colour out = k == o ? Colour{7, 11, 13} : Colour{};
            same(light.laid_in.at(k), in);
            same(light.first_boundary.at(k), in);
            same(light.S.at(k), out);
            same(light.first_exit.at(k), out);
            same(light.after_first.at(k), {});
        }
        same(light.ledger.laid_in, {2, 3, 5});
        same(light.ledger.s_field, {7, 11, 13});
        same(light.ledger.emitted, {9, 14, 18});
        std::printf("Flight IN/OUT: checked %d slots, no duplicated deposits\n", num.unknown_count);
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    void total_ledger(const std::string& name, const Built& b, long lines) {
        const LampSide lamp = lamp_of(b, lines, 1);
        const FieldSolution f = run(b, lamp.S, COARSE_BY_COUNTS, lamp.laid_in);
        const LampLedger& m = lamp.ledger;
        const FieldLedger& l = f.ledger;
        const Colour before = m.sink + m.absorbed + m.cut + m.lost + m.unresolved;
        const Colour inside =
            l.absorbed + l.cut + l.lost_in_cell + l.taken + l.sink + l.lost_in_transport + l.unresolved;
        const Colour out = before + inside;
        Real worst = 0.0, link = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(m.emitted[ch] - out[ch]) / m.emitted[ch]);
            link = std::max(link, std::fabs(l.S[ch] - m.s_power()[ch]) / m.emitted[ch]);
            link = std::max(link, std::fabs(l.laid_in[ch] - m.laid_in[ch]) / m.emitted[ch]);
        }
        const Real e = mean3(m.emitted);
        property_line(
            "the emitted power is the sum of its fates, before the field and in it",
            name + ", " + std::to_string(lines) + " lamp lines, solve with the coarse level by counts, " +
                std::to_string(f.rounds) + " rounds",
            "of the emitted " + num(e) + ": before the field: sink " + num(mean3(m.sink) / e) + ", absorbed " +
                num(mean3(m.absorbed) / e) + ", cut " + sci(mean3(m.cut) / e) + ", lost " + sci(mean3(m.lost) / e) +
                ", unresolved " + sci(mean3(m.unresolved) / e) + "; in the field: absorbed in cells " +
                num(mean3(l.absorbed) / e) + ", taken " + num(mean3(l.taken) / e) + ", sink " + num(mean3(l.sink) / e) +
                ", cut " + sci(mean3(l.cut) / e) + ", lost in cells " + sci(mean3(l.lost_in_cell) / e) +
                ", lost in transport " + sci(mean3(l.lost_in_transport) / e) + ", unresolved " +
                sci(mean3(l.unresolved) / e) + "; the field's input against the lamp side's S and laid_in " + sci(link),
            "the shares add to 1", sci(worst));
        const Colour in = l.S + l.laid_in;
        Real residual = 0.0, gap = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            residual = std::max(residual, std::fabs(l.residual[ch]) / in[ch]);
            gap = std::max(gap, std::fabs(l.builder_gap[ch]) / in[ch]);
        }
        property_line("what is put into the solve is absorbed, sunk or lost in it",
                      name + ", solve with the coarse level by counts",
                      "put in (S " + num(mean3(l.S)) + ", laid " + num(mean3(l.laid_in)) +
                          "); the solve's own residual " + sci(residual) + " and the builders' gap " + sci(gap) +
                          " (of the input, worst channel)",
                      "0", sci(residual));
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    {
        const ArrangementCounts counts = room_counts(6, 2, 2);
        const Arrangement a = make_arrangement("room", 8, 8, counts);
        const std::unique_ptr<Built> b = build(cells_of(a), build_counts(3, 1));
        total_ledger("room (n 6, K 2)", *b, 400000);
        check_flight_sources(a);
    }
    {
        const ArrangementCounts counts = room_counts(4, 2, 2);
        const Arrangement a = make_arrangement("mirror_wall", 8, 8, counts);
        const std::unique_ptr<Built> b = build(cells_of(a), build_counts(3, 1));
        total_ledger("mirror_wall (n 4, K 2)", *b, 400000);
    }
    {
        const ArrangementCounts counts = room_counts(4, 2, 2);
        const std::unique_ptr<Built> b = build(mixed_room(counts), build_counts(3, 1));
        total_ledger("room with a glossy floor, a scattering box and a glass ball (n 4, K 2)", *b, 400000);
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
