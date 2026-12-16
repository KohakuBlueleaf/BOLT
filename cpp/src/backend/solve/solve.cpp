#include "bolt/backend/solve/solve.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/backend/solve/coarse.hpp"
#include "bolt/backend/solve/dark.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "response.hpp"

namespace bolt {

    namespace {

        std::string cell_name(std::size_t u) {
            return "cell " + std::to_string(u);
        }

        // The sum of a vector over the unknowns.
        Colour sum_of(const std::vector<Colour>& v) {
            Colour s{};
            for (const Colour& c : v) {
                s = s + c;
            }
            return s;
        }

        // The cell's vectors one callback is given, by what it declared it takes.
        struct Gathered {
            std::vector<Colour> out_field, in_field, no_landing, no_incident;
            std::vector<char> dark_in;
        };

        void run_callbacks(CallbackWhen when, const std::vector<UnifiedCell>& cells, const Operators& ops,
                           const EntryNumbering& num, const std::vector<Colour>& u, const std::vector<Colour>& in_field,
                           const std::vector<Colour>& rhs, const std::vector<Colour>& landed,
                           const std::vector<char>& dark, FieldSolution& out) {
            for (std::size_t c = 0; c < cells.size(); ++c) {
                for (const auto& [name, item] : cells[c].callbacks.items) {
                    if (item.when != when) {
                        continue;
                    }
                    Gathered g;
                    CellVectors v;
                    v.products = &out.products[c];
                    const std::size_t sets = ops.parts[c] ? ops.parts[c]->sets.size() : 0;
                    for (const CallbackTakes t : item.takes) {
                        if (when == CallbackWhen::BEFORE_SOLVE && t != CallbackTakes::RIGHT_HAND_SIDES &&
                            t != CallbackTakes::DARK) {
                            throw std::invalid_argument("solve: callback '" + name + "' of " + cell_name(c) +
                                                        " runs before the solve and takes a vector that "
                                                        "exists only after it");
                        }
                        const auto set_spans = [&](const std::vector<Colour>& from) {
                            std::vector<std::span<const Colour>> spans;
                            for (std::size_t k = 0; k < sets; ++k) {
                                spans.emplace_back(from.data() + num.private_first[c][k],
                                                   static_cast<std::size_t>(ops.parts[c]->sets[k].count));
                            }
                            return spans;
                        };
                        switch (t) {
                            case CallbackTakes::OUT_FIELD:
                                for (const int e : num.out_global[c]) {
                                    g.out_field.push_back(u[static_cast<std::size_t>(e)]);
                                }
                                v.out_field = g.out_field;
                                break;
                            case CallbackTakes::IN_FIELD:
                                for (const int e : num.in_global[c]) {
                                    g.in_field.push_back(in_field[static_cast<std::size_t>(e)]);
                                }
                                v.in_field = g.in_field;
                                break;
                            case CallbackTakes::PRIVATE_SOLUTIONS:
                                v.private_solutions = set_spans(u);
                                break;
                            case CallbackTakes::RIGHT_HAND_SIDES:
                                v.right_hand_sides = set_spans(rhs);
                                break;
                            case CallbackTakes::DARK:
                                for (const int e : num.in_global[c]) {
                                    g.dark_in.push_back(dark[static_cast<std::size_t>(e)]);
                                }
                                v.dark_in = g.dark_in;
                                for (std::size_t k = 0; k < sets; ++k) {
                                    v.dark_private.emplace_back(dark.data() + num.private_first[c][k],
                                                                static_cast<std::size_t>(ops.parts[c]->sets[k].count));
                                }
                                break;
                            case CallbackTakes::RELATION_LANDED:
                                // Where the relation has no value on a private unknown nothing
                                // landed: zeros.
                                if (landed.empty()) {
                                    g.no_landing.assign(u.size(), Colour{});
                                }
                                v.relation_landed = set_spans(landed.empty() ? g.no_landing : landed);
                                break;
                            case CallbackTakes::INCIDENT:
                                // Where the lamp wrote no incident light nothing arrived: zeros.
                                if (out.incident.empty()) {
                                    g.no_incident.assign(u.size(), Colour{});
                                }
                                if (!out.after_first.empty() && c < out.flight_local.size() && out.flight_local[c]) {
                                    v.after_first = set_spans(out.after_first);
                                    v.first_z = set_spans(out.first_z);
                                    v.first_rel = set_spans(out.first_rel);
                                    for (int i : num.in_global[c])
                                        v.first_in.push_back(out.first_in[i]);
                                }
                                v.incident = set_spans(out.incident.empty() ? g.no_incident : out.incident);
                                break;
                            case CallbackTakes::RELATION_INCIDENT:
                                if (out.relation_incident.empty()) {
                                    g.no_incident.assign(u.size(), Colour{});
                                }
                                v.relation_incident =
                                    set_spans(out.relation_incident.empty() ? g.no_incident : out.relation_incident);
                                break;
                        }
                    }
                    item.run(v);
                    for (const std::string& product : item.products) {
                        if (!out.products[c].count(product)) {
                            throw std::runtime_error("solve: callback '" + name + "' of " + cell_name(c) +
                                                     " did not make its "
                                                     "product '" +
                                                     product + "'");
                        }
                    }
                }
            }
        }

        // Rows that must be zero: S on the in-entries, laid_in off them.
        void expect_places(const std::vector<Colour>& v, const EntryNumbering& num, bool on_in_entries,
                           const char* name) {
            if (v.size() != static_cast<std::size_t>(num.unknown_count)) {
                throw std::invalid_argument(std::string("solve: ") + name + " has " + std::to_string(v.size()) +
                                            " places, the scene " + std::to_string(num.unknown_count) + " unknowns");
            }
            for (std::size_t cell = 0; cell < num.in_global.size(); ++cell) {
                const std::vector<int>& wrong = on_in_entries ? num.out_global[cell] : num.in_global[cell];
                for (const int g : wrong) {
                    const Colour& c = v[static_cast<std::size_t>(g)];
                    if (c.x != 0.0 || c.y != 0.0 || c.z != 0.0) {
                        throw std::invalid_argument(std::string("solve: ") + name + " has a value on " +
                                                    (on_in_entries ? "an out-entry" : "an in-entry") + " of " +
                                                    cell_name(cell));
                    }
                }
            }
        }

    }  // namespace

    FieldSolution solve(const std::vector<UnifiedCell>& cells, const Operators& ops, const AssembledScene& scene,
                        const std::vector<Colour>& S, const std::vector<Colour>& laid_in_given,
                        const SolveOptions& options, const EntryRelation* relation) {
        const EntryNumbering& num = scene.numbering;
        const std::size_t N = static_cast<std::size_t>(num.unknown_count);
        if (options.max_rounds < 1) {
            throw std::invalid_argument("solve: max_rounds must be given (at least 1)");
        }
        if (relation && (relation->entries != num.entry_count || relation->unknowns != num.unknown_count ||
                         relation->by_lines.size() != cells.size())) {
            throw std::invalid_argument("solve: the relation is not of this scene");
        }
        if (cells.size() != ops.parts.size()) {
            throw std::invalid_argument("solve: the cells of the operators");
        }
        if (options.compressed && ops.mode.format != BlockFormat::SPARSE) {
            throw std::invalid_argument("compressed solve needs sparse H");
        }
        expect_places(S, num, false, "S");
        const std::vector<Colour> laid_in = laid_in_given.empty() ? std::vector<Colour>(N) : laid_in_given;
        expect_places(laid_in, num, true, "laid_in");
        // laid_in on in-entries only: nothing on private unknowns either.
        for (int g = num.entry_count; g < num.unknown_count; ++g) {
            const Colour& c = laid_in[static_cast<std::size_t>(g)];
            if (c.x != 0.0 || c.y != 0.0 || c.z != 0.0) {
                throw std::invalid_argument("solve: laid_in has a value on a private unknown");
            }
        }

        FieldSolution fs;
        fs.products.assign(cells.size(), {});
        // H in the cells' blocks' storage mode.
        const Transport transport = make_transport(scene, ops.mode);

        // The right-hand side b = S + F laid_in, including the relation's IN targets.
        std::vector<Colour> b = S;
        {
            const std::vector<Colour> deposit = apply(ops, scene, laid_in, FORMAT_ALL, relation);
            for (std::size_t k = 0; k < N; ++k) {
                b[k] = b[k] + deposit[k];
            }
        }
        // The unknowns nothing can ever put light on, made once from the operators' structure and the
        // sources (a pass over the non-zeros): the cells that take them are given them, the read keeps them.
        {
            if (options.dark != nullptr && options.dark->size() == N) {
                fs.dark = *options.dark;
                for (std::size_t k = 0; k < N; ++k) {
                    (k < static_cast<std::size_t>(num.entry_count) ? fs.dark_entries : fs.dark_private) +=
                        fs.dark[k] != 0 ? 1 : 0;
                }
            } else {
                DarkSet dark = dark_unknowns(ops, scene, b, laid_in, relation);
                fs.dark = std::move(dark.dark);
                fs.dark_edges = static_cast<OpCount>(dark.edges);
                fs.dark_entries = dark.dark_entries;
                fs.dark_private = dark.dark_private;
            }
        }
        run_callbacks(CallbackWhen::BEFORE_SOLVE, cells, ops, num, {}, {}, b, {}, fs.dark, fs);

        // The coarse level.
        const BlockCost h_cost = transport_cost(transport);
        fs.blocks_stored = static_cast<OpCount>(stored_count(ops, relation));
        fs.blocks_multiply_adds = static_cast<OpCount>(apply_count(ops, relation));
        fs.transport_stored = static_cast<OpCount>(h_cost.stored);
        fs.transport_multiply_adds = static_cast<OpCount>(h_cost.multiply_adds);
        const OpCount values = fs.blocks_multiply_adds + fs.transport_multiply_adds + static_cast<OpCount>(N);
        fs.t_count = values;
        fs.relation_count = relation ? static_cast<OpCount>(relation->multiply_adds()) : 0;
        int coarse_unknowns = 0;
        int block = options.compressed ? COARSE_NONE : options.coarse_block;
        if (block == COARSE_BY_COUNTS) {
            block = coarse_block_size(scene, static_cast<Real>(values), &coarse_unknowns);
        } else if (block >= 0) {
            coarse_blocks(scene, block, &coarse_unknowns);
        }
        std::unique_ptr<CoarseLevel> coarse;
        if (block != COARSE_NONE && coarse_unknowns > 0) {
            coarse = std::make_unique<CoarseLevel>(ops, scene, transport, block, relation, &fs.dark);
            fs.coarse_block = block;
            fs.coarse_unknowns = coarse->unknowns();
            fs.coarse_build_count = coarse->build_count();
            fs.coarse_correction_count = coarse->correction_count();
            fs.coarse_row_values = static_cast<OpCount>(coarse->row_values());
            fs.apply_passes += coarse->apply_passes();
        }

        // The iterate holds the relation's IN deposits alongside OUT and private values.
        // On IN, x = u + H u feeds those deposits to the receiver in the next round.
        std::vector<Colour> u, x(N);
        const Real stop = numerics().solve_stop;
        if (options.compressed) {
            u = response::iterate(ops, scene, relation, transport, options, b, fs, stop);
        } else {
        u = options.initial != nullptr && options.initial->size() == N ? *options.initial : b;
        std::vector<Colour> hu, next, d(N);
        for (int it = 1;; ++it) {
            apply_transport(transport, u, hu);
            for (std::size_t k = 0; k < N; ++k) {
                x[k] = u[k] + hu[k];
            }
            next = apply(ops, scene, x, FORMAT_ALL, relation);
            ++fs.t_applications;
            for (std::size_t k = 0; k < N; ++k) {
                next[k] = next[k] + b[k];
            }
            Real worst = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                Real change = 0.0, total = 0.0;
                for (std::size_t k = 0; k < N; ++k) {
                    const Real v = next[k][ch];
                    if (!std::isfinite(v) || !std::isfinite(u[k][ch])) {
                        throw std::runtime_error("solve: nonfinite iterate at round " + std::to_string(it) +
                                                 ", unknown " + std::to_string(k) + ", channel " + std::to_string(ch));
                    }
                    change += std::fabs(v - u[k][ch]);
                    total += std::fabs(v);
                }
                if (!std::isfinite(change) || !std::isfinite(total)) {
                    throw std::runtime_error("solve: nonfinite convergence norm at round " + std::to_string(it));
                }
                worst = std::max(worst, total > 0.0 ? change / total : Real(0));
            }
            for (std::size_t k = 0; k < N; ++k) {
                d[k] = next[k] - u[k];
            }
            u.swap(next);
            fs.rounds = it;
            fs.last_change = worst;
            if (worst <= stop) {
                break;
            }
            if (it >= options.max_rounds) {
                throw std::runtime_error("solve: not converged in " + std::to_string(it) +
                                         " rounds (the last round changed the solution by " + std::to_string(worst) +
                                         ")");
            }
            if (coarse) {
                coarse->correct(d, u);
                ++fs.corrections;
                fs.apply_passes += coarse->has_apply() ? 1 : 0;
                fs.coarse_h_calls += coarse->has_apply() ? 1 : 0;
            }
        }
        }
        fs.u = u;
        apply_transport(transport, u, fs.xu);
        fs.in_field.resize(N);
        for (std::size_t k = 0; k < N; ++k) {
            fs.in_field[k] = fs.xu[k] + laid_in[k];
        }
        // A relation line on IN is an internal transfer, not a second lamp source.
        // Publish only OUT and private values in fs.u (docs/field_in.md).
        if (relation) {
            for (const auto& entries : num.in_global) {
                for (const int e : entries) {
                    const std::size_t g = static_cast<std::size_t>(e);
                    fs.in_field[g] = fs.in_field[g] + u[g];
                    fs.ledger.relation_in = fs.ledger.relation_in + u[g];
                    fs.u[g] = Colour{};
                }
            }
        }

        // The ledger: what was put in and where it went.
        {
            FieldLedger& l = fs.ledger;
            std::vector<Colour> xtot(N);
            for (std::size_t k = 0; k < N; ++k) {
                xtot[k] = k < static_cast<std::size_t>(num.entry_count) ? fs.in_field[k] : u[k];
            }
            // The cells' own output (the chosen cells' KEPT blocks skipped): what each cell
            // sends on itself; G's output is booked as it is made (the unmixed light
            // that left a chosen cell by lines, less what never landed).
            const std::vector<Colour> y = apply_blocks(ops, scene, xtot, FORMAT_ALL, relation);
            l.correction = options.correction;
            l.S = sum_of(S);
            l.laid_in = sum_of(laid_in);
            for (std::size_t c = 0; c < cells.size(); ++c) {
                if (!ops.parts[c]) {
                    continue;
                }
                Colour input{}, output{};
                for (const int e : num.in_global[c]) {
                    input = input + xtot[static_cast<std::size_t>(e)];
                }
                for (const int e : num.out_global[c]) {
                    output = output + y[static_cast<std::size_t>(e)];
                }
                for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                    for (int i = 0; i < ops.parts[c]->sets[k].count; ++i) {
                        const std::size_t g = static_cast<std::size_t>(num.private_first[c][k] + i);
                        input = input + xtot[g];
                        output = output + y[g];
                    }
                }
                Colour by_lines{};
                if (relation && relation->chosen(c)) {
                    // The unmixed light of the cell's in-entries: it left by lines.
                    for (const int e : num.in_global[c]) {
                        by_lines =
                            by_lines + relation->kept[static_cast<std::size_t>(e)] * xtot[static_cast<std::size_t>(e)];
                    }
                    // The share of a private unknown's exit that goes on as lines (H).
                    for (std::size_t k = 0; k < ops.parts[c]->sets.size(); ++k) {
                        for (int i = 0; i < ops.parts[c]->sets[k].count; ++i) {
                            const std::size_t g = static_cast<std::size_t>(num.private_first[c][k] + i);
                            by_lines = by_lines + relation->kept[g] * xtot[g];
                        }
                    }
                }
                const Colour gone = input - output - by_lines;
                if (ops.losses[c]) {
                    const FieldLosses& L = *ops.losses[c];
                    // For a cell whose unmixed light goes by a relation made by lines, the
                    // `kept` share of the relation and the builder's own losses are two
                    // estimates of one thing (different lines): the cell's own sum
                    // (input less output less what left by lines) is booked as `taken`, and
                    // their difference is the gap (the noise between the two).
                    const bool own_sum = relation && relation->chosen(c);
                    Colour booked{};
                    for (std::size_t i = 0; i < num.in_global[c].size(); ++i) {
                        const Colour w = xtot[static_cast<std::size_t>(num.in_global[c][i])];
                        if (!own_sum) {
                            l.absorbed = l.absorbed + L.absorbed[i] * w;
                            l.cut = l.cut + L.cut[i] * w;
                            l.lost_in_cell = l.lost_in_cell + L.lost[i] * w;
                            if (i < L.unresolved.size()) {
                                l.unresolved = l.unresolved + L.unresolved[i] * w;
                            }
                        }
                        booked = booked + (L.absorbed[i] + L.cut[i] + L.lost[i] +
                                           (i < L.unresolved.size() ? L.unresolved[i] : Colour{})) *
                                              w;
                    }
                    if (own_sum) {
                        l.taken = l.taken + gone;
                    }
                    l.builder_gap = l.builder_gap + (gone - booked);
                } else {
                    l.taken = l.taken + gone;
                }
            }
            for (int e = 0; e < num.entry_count; ++e) {
                if (scene.faces.entry_side(e) != SIDE_OUT) {
                    continue;
                }
                const std::size_t i = static_cast<std::size_t>(e);
                l.sink = l.sink + transport.sink[i] * u[i];
                l.lost_in_transport = l.lost_in_transport + transport.lost[i] * u[i];
                l.to_lines = l.to_lines + transport.lines[i] * u[i];
            }
            if (relation) {
                for (int e = 0; e < num.unknown_count; ++e) {
                    l.lost_by_lines = l.lost_by_lines +
                                      relation->lost[static_cast<std::size_t>(e)] * xtot[static_cast<std::size_t>(e)];
                }
            }
            // The four blocks' fluxes at the solution (a channel mean each).
            {
                const auto mean = [](const Colour& c) { return (c.x + c.y + c.z) / 3.0; };
                Real ff = 0.0, fr = 0.0, landed = 0.0, crossings = 0.0;
                for (int e = 0; e < num.entry_count; ++e) {
                    if (scene.faces.entry_side(e) == SIDE_OUT) {
                        ff += mean(y[static_cast<std::size_t>(e)]);
                    }
                }
                if (relation) {
                    for (int g = 0; g < num.unknown_count; ++g) {
                        const Colour k = relation->kept[static_cast<std::size_t>(g)];
                        const Colour lost = relation->lost[static_cast<std::size_t>(g)];
                        fr += mean(k * xtot[static_cast<std::size_t>(g)]);
                        landed += mean((k - lost) * xtot[static_cast<std::size_t>(g)]);
                        if (!relation->cross_start.empty()) {
                            for (int j = relation->cross_start[static_cast<std::size_t>(g)];
                                 j < relation->cross_start[static_cast<std::size_t>(g) + 1]; ++j) {
                                crossings += mean(relation->cross_weight[static_cast<std::size_t>(j)] *
                                                  xtot[static_cast<std::size_t>(g)]);
                            }
                        }
                    }
                }
                fs.block_ff = ff;
                fs.block_fr = fr;
                // Rays in -> field: the lamp end's S, its light laid on the in-entries of cells with
                // no ray part, and what the relation landed.
                Real laid = 0.0;
                for (const Colour& v : laid_in) {
                    laid += mean(v);
                }
                fs.block_rf = mean(l.S) + laid + landed;
                fs.block_rr = crossings;
            }
            // S and laid_in hold the correction's light; the residual is taken against the sources WITHOUT it,
            // so that a correction that makes or takes energy (its moments do not add to zero over all
            // its targets, the sink included) shows as the residual, not as put-in light.
            l.residual = l.S + l.laid_in - l.correction - l.absorbed - l.cut - l.lost_in_cell - l.unresolved - l.taken -
                         l.sink - l.lost_in_transport - l.to_lines - l.lost_by_lines;
        }

        // What the relation landed on the private unknowns from the solved light, made once for the
        // callbacks that take it (a pass over G's values on private unknowns, no pass of the loop).
        bool wants_landed = false, wants_incident = false;
        for (const UnifiedCell& cell : cells) {
            for (const auto& [name, item] : cell.callbacks.items) {
                for (const CallbackTakes t : item.takes) {
                    wants_landed = wants_landed || t == CallbackTakes::RELATION_LANDED;
                    wants_incident = wants_incident || t == CallbackTakes::RELATION_INCIDENT;
                }
            }
        }
        if (options.incident) {
            // The lamp's incident light, as the lamp side made it: no correction in it.
            fs.incident = *options.incident;
        }
        if ((wants_landed || wants_incident) && relation && relation->unknowns > relation->entries) {
            // The sources of the relation's rows at the solution: the in-field on the in-entries (G) and
            // the private solution on the private unknowns (H).
            for (std::size_t k = 0; k < N; ++k) {
                x[k] = u[k] + fs.xu[k];
            }
            if (wants_landed) {
                fs.relation_landed.assign(N, Colour{});
                fs.relation_landed_count =
                    static_cast<OpCount>(apply_relation_private(*relation, x, fs.relation_landed));
            }
            if (wants_incident && !relation->inc_start.empty()) {
                // The private RHS already includes G(laid_in) after response. Its
                // incident twin has no RHS counterpart: evaluate it on the full
                // incoming field, including external IN, only after the landing.
                for (const auto& group : num.in_global)
                    for (int j : group)
                        x[j] = fs.in_field[j];
                fs.relation_incident.assign(N, Colour{});
                fs.relation_landed_count +=
                    static_cast<OpCount>(apply_relation_incident(*relation, x, fs.relation_incident));
            }
        }
        // The right-hand side the callbacks are handed: this solve's own, or in a corrected solve the
        // one of the sources without the correction (SolveOptions::uncorrected_S).
        std::vector<Colour> b_uncorrected;
        if (options.uncorrected_S != nullptr && options.uncorrected_S->size() == N) {
            b_uncorrected = *options.uncorrected_S;
            if (options.uncorrected_laid_in != nullptr && options.uncorrected_laid_in->size() == N) {
                const std::vector<Colour> deposit =
                    apply(ops, scene, *options.uncorrected_laid_in, FORMAT_ALL, relation);
                ++fs.callback_rhs_calls;
                for (std::size_t k = 0; k < N; ++k) {
                    b_uncorrected[k] = b_uncorrected[k] + deposit[k];
                }
            }
        }
        // Observation products only. No new source is fed to the solver.
        // Zero-response transfer: carried through exits but stopped BEFORE the first scattering response.
        if (options.emit && options.after_first && relation && relation->tagged) {
            const auto& e = *options.emit;
            std::vector<Colour> frontier = e, next(N), flight(N), out0(N), arrived(N);
            fs.flight_local = options.flight_local ? *options.flight_local : std::vector<char>(cells.size(), 0);
            // An external IN is part of a cell's arrival and drives its straight exits.
            // It is not a second incidence of the solved relation (see x = u + xu above).
            if (options.first_boundary) {
                for (const auto& group : num.in_global)
                    for (int j : group) {
                        flight[j] = frontier[j] = (*options.first_boundary)[j];
                    }
            }
            auto relation_input = e;
            bool done = false;
            long passes = 0;
            long long pushes = 0;
            for (int iteration = 0; iteration < options.max_rounds; iteration++) {
                auto send = apply_blocks(ops, scene, frontier, FORMAT_ALL, relation);
                for (size_t j = num.entry_count; j < N; ++j)
                    send[j] = {};  // discard every post-response private value
                if (iteration == 0 && options.lamp_exit) {
                    for (const auto& group : num.out_global)
                        for (int j : group)
                            send[j] = send[j] + (*options.lamp_exit)[j];
                }
                if (iteration == 0 && options.first_out_delta) {
                    for (const auto& group : num.out_global)
                        for (int j : group)
                            send[j] = send[j] + (*options.first_out_delta)[j];
                }
                for (const auto& t : relation->straight_out) {
                    send[t.out] = send[t.out] + t.weight * frontier[t.in];
                    ++pushes;
                }
                // Directional post-response landing excludes external IN, already in the RHS.
                for (const auto& group : num.out_global)
                    for (int j : group)
                        out0[j] = out0[j] + send[j];
                apply_transport(transport, send, next);
                for (const auto& group : num.in_global)
                    for (int j : group)
                        relation_input[j] = relation_input[j] + next[j];
                if (iteration == 0 && options.first_in_delta) {
                    for (const auto& group : num.in_global)
                        for (int j : group)
                            next[j] = next[j] + (*options.first_in_delta)[j];
                }
                std::fill(frontier.begin(), frontier.end(), Colour{});
                done = true;
                ++passes;
                for (const auto& group : num.in_global)
                    for (int j : group) {
                        const Colour a = next[j];
                        flight[j] = flight[j] + a;
                        frontier[j] = a;
                        if (a.x != 0 || a.y != 0 || a.z != 0)
                            done = false;
                    }
                if (done)
                    break;
            }
            if (done) {
                // Pre-response rows instead include external IN and its first-flight correction.
                auto incidence = e;
                for (const auto& group : num.in_global)
                    for (int j : group)
                        incidence[j] = flight[j];
                for (const auto& t : relation->straight_inc) {
                    arrived[t.out] = arrived[t.out] + t.weight * incidence[t.in];
                    ++pushes;
                }
                fs.first_relation_input = std::move(relation_input);
                fs.first_in = std::move(flight);
                fs.first_out = std::move(out0);
                fs.first_z = e;
                fs.first_rel = std::move(arrived);
                fs.after_first = *options.after_first;
            }
            std::printf("FLIGHT_LANE active=%d passes=%ld straight_out=%zu straight_inc=%zu pushes=%lld "
                        "extra_RGB_MAC_upper=%lld\n",
                        int(done), passes, relation->straight_out.size(), relation->straight_inc.size(), pushes,
                        pushes + passes * (long long)(fs.blocks_multiply_adds + fs.transport_multiply_adds));
        }

        const std::vector<Colour>& b_callbacks = b_uncorrected.empty() ? b : b_uncorrected;
        run_callbacks(CallbackWhen::AFTER_SOLVE, cells, ops, num, fs.u, fs.in_field, b_callbacks, fs.relation_landed,
                      fs.dark, fs);
        return fs;
    }

}  // namespace bolt
