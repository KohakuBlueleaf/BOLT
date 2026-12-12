#include "bolt/backend/carry/walk.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/backend/carry/goes_on.hpp"
#include "bolt/backend/carry/transmittance.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    void Ledger::add(const Ledger& o) {
        in = in + o.in;
        absorbed = absorbed + o.absorbed;
        emitted = emitted + o.emitted;
        cut = cut + o.cut;
        left = left + o.left;
        unresolved = unresolved + o.unresolved;
        sampled_out = sampled_out + o.sampled_out;
        branch_trials += o.branch_trials;
        branch_skips += o.branch_skips;
        unresolved_lines += o.unresolved_lines;
        paths += o.paths;
        events += o.events;
        steps += o.steps;
        connections += o.connections;
        blocked += o.blocked;
        cut_by_weight += o.cut_by_weight;
        cut_by_count += o.cut_by_count;
    }

    namespace {

        // What a number of the walk decides (with the event's key).
        constexpr std::uint64_t PURPOSE_LINE = 100;        // + 2 i, + 2 i + 1
        constexpr std::uint64_t PURPOSE_CONNECTION = 1000; // + 2 s, + 2 s + 1
        constexpr std::uint64_t PURPOSE_LATTICE_PICK = 3100;  // which line of a lobe's lattice goes on
        // What the step and the lines of an event add to a line's key.
        constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;
        constexpr std::uint64_t KEY_LINE = 0x2545f4914f6cdd1dULL;

        // A line of the walk, in the world: where it is, how it goes on, what it
        // carries.
        struct Packet {
            // EMPTY: travelling through the empty space from `point` (`cell` is the one
            // it has just left, or -1); ENTER: entering `cell` through `face` at `st`;
            // INSIDE: starting inside `cell`; LEAVE: leaving the event `handle` of
            // `cell`.
            enum class At { EMPTY, ENTER, INSIDE, LEAVE } at = At::EMPTY;
            Vec3 point{}, direction{};
            int cell = -1;
            int face = -1;
            Vec2 st;
            Handle handle;
            Colour weight{1.0, 1.0, 1.0};
            Real gain = 1;
            // The line's last smooth event took the direct light by connection and no
            // event or turn has come since.
            bool connected = false;
            int events = 0, steps = 0;
            std::uint64_t key = 0;
        };

        // A receiver that discards the row: the walk reads no unknown.
        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        class Walk {
        public:
            Walk(const Carrier& carrier, const WalkOptions& options)
                : carrier_(carrier), options_(options) {
                if (options.max_events < 1 || options.max_steps < 1) {
                    throw std::invalid_argument(
                        "walk: max_events and max_steps are counts of 1 or more");
                }
                for (int c = 0; c < carrier.count(); ++c) {
                    if (carrier.cell(c).source.toward) {
                        sources_.push_back(c);
                    }
                    if (carrier.cell(c).abilities.has(Ability::EMPTY)) {
                        empty_ = c;
                    }
                }
            }

            Colour sample(const CarryCamera& camera, int i, int j, int s,
                          Ledger* ledger) const {
                const std::uint64_t pixel =
                    static_cast<std::uint64_t>(j) *
                        static_cast<std::uint64_t>(camera.width) +
                    static_cast<std::uint64_t>(i);
                stream_ = mix64(pixel ^ mix64(options_.stream));
                sample_ = static_cast<std::uint64_t>(s);
                Packet p;
                p.point = camera.position;
                p.direction = camera.direction(i, j);
                p.key = mix64(stream_ ^ mix64(sample_ + 1));
                const int inside = carrier_.inside(camera.position);
                if (inside >= 0) {
                    p.at = Packet::At::INSIDE;
                    p.cell = inside;
                }
                ledger->paths += 1;
                ledger->in = ledger->in + Colour{1.0, 1.0, 1.0};
                std::vector<Packet>& stack = stack_;
                stack.clear();
                stack.push_back(p);
                Colour L{};
                while (!stack.empty()) {
                    Packet next = stack.back();
                    stack.pop_back();
                    L = L + next.gain * run(next, &stack, ledger);
                }
                return L;
            }

        private:
            Real uniform(const Packet& p, std::uint64_t purpose) const {
                return keyed_uniform(stream_, sample_, p.key, purpose);
            }

            // The direct light at the event `a` of cell `e` at the world point xw, for
            // a line of weight p.weight.
            Colour connect(int e, const Answer& a, Vec3 xw, const Packet& p,
                           Ledger* ledger) const {
                const UnifiedCell& E = carrier_.cell(e);
                Colour sum{};
                if (!E.rays.kernel) {
                    return sum;
                }
                for (std::size_t k = 0; k < sources_.size(); ++k) {
                    const int s = sources_[k];
                    const UnifiedCell& S = carrier_.cell(s);
                    const std::uint64_t purpose = PURPOSE_CONNECTION + 2 * k;
                    const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                    const SourceToward t = S.source.toward(S.placement.to_local(xw), u);
                    if (!(t.density > 0.0)) {
                        continue;
                    }
                    const Vec3 pw = S.placement.to_world(t.point);
                    const Vec3 nw = S.placement.to_world_direction(t.normal);
                    const Vec3 to_light = pw - xw;
                    const Real r2 = dot(to_light, to_light);
                    if (!(r2 > 0.0)) {
                        continue;
                    }
                    const Vec3 dir = (1.0 / std::sqrt(r2)) * to_light;
                    // From the density's measure to what the radiance is counted per.
                    // A source that no line reaches (a point light) is a delta: its
                    // `radiance` is the irradiance it gives, so there is no cosine and
                    // no 1 / r^2 left; a source over a solid angle needs none either.
                    Real jacobian = 1.0 / t.density;
                    if (t.measure == DensityMeasure::AREA && t.reachable) {
                        const Real cosine = -dot(nw, dir);
                        if (!(cosine > 0.0)) {
                            continue;
                        }
                        jacobian = cosine / (r2 * t.density);
                    }
                    const KernelValue kv =
                        E.rays.kernel(a.handle, Toward{true, E.placement.to_local(pw)});
                    if (kv.value.x <= 0.0 && kv.value.y <= 0.0 && kv.value.z <= 0.0) {
                        continue;
                    }
                    ledger->connections += 1;
                    const Colour T =
                        segment_transmittance(carrier_, e, kv.leaving, pw, s, p.key);
                    if (largest(T) <= 0.0) {
                        ledger->blocked += 1;
                        continue;
                    }
                    sum = sum + jacobian * (p.weight * kv.value * T * t.radiance);
                }
                return sum;
            }

            // Whether the emission that `cell` gives a line is counted by the line: not
            // when the last smooth event took it by connection.
            bool counted(const Packet& p, int cell) const {
                return !(p.connected &&
                         static_cast<bool>(carrier_.cell(cell).source.toward));
            }

            // Carries the line until it ends; the lines an event gives are pushed.
            Colour run(Packet p, std::vector<Packet>* stack, Ledger* ledger) const {
                Colour L{};
                Discard row;
                for (;;) {
                    if (p.at == Packet::At::EMPTY) {
                        CarrierHit h;
                        if (!carrier_.first_region(p.point, p.direction, p.cell, p.key,
                                                   &h)) {
                            // A line that has left every region is the empty space's:
                            // its ray part is asked (start INSIDE); with no empty
                            // space in the arrangement the line ends.
                            if (empty_ >= 0 && carrier_.cell(empty_).rays.present()) {
                                const UnifiedCell& e = carrier_.cell(empty_);
                                Line out;
                                out.start = Line::Start::INSIDE;
                                out.carries = Line::Carries::RADIANCE;
                                out.weight = p.weight;
                                out.key = p.key;
                                out.rows = false;
                                out.origin = e.placement.to_local(p.point);
                                out.direction =
                                    e.placement.to_local_direction(p.direction);
                                const Answer a = e.rays.answer(out, row);
                                if (a.kind == Answer::Kind::EMIT) {
                                    if (counted(p, empty_)) {
                                        L = L + a.radiance;
                                    }
                                    ledger->emitted = ledger->emitted + p.weight;
                                    return L;
                                }
                            }
                            ledger->left = ledger->left + p.weight;
                            return L;
                        }
                        p.at = Packet::At::ENTER;
                        p.cell = h.cell;
                        p.face = h.face;
                        p.st = h.st;
                        p.point = h.point;
                    }
                    if (!(largest(p.weight) > 0.0)) {
                        return L;
                    }
                    if (largest(p.weight) <= numerics().walk_cut_weight) {
                        ledger->cut = ledger->cut + p.weight;
                        ledger->cut_by_weight += 1;
                        return L;
                    }
                    if (p.events >= options_.max_events ||
                        p.steps >= options_.max_steps) {
                        ledger->cut = ledger->cut + p.weight;
                        ledger->cut_by_count += 1;
                        return L;
                    }
                    p.steps += 1;
                    p.key = mix64(p.key ^ KEY_STEP);
                    ledger->steps += 1;
                    const UnifiedCell& c = carrier_.cell(p.cell);
                    if (!c.rays.present()) {
                        // A cell with no ray part gives no answer: the line ends.
                        ledger->absorbed = ledger->absorbed + p.weight;
                        return L;
                    }
                    Line line;
                    line.carries = Line::Carries::RADIANCE;
                    line.weight = p.weight;
                    line.key = p.key;
                    line.rows = false;
                    line.direction = c.placement.to_local_direction(p.direction);
                    switch (p.at) {
                        case Packet::At::ENTER:
                            line.start = Line::Start::ENTER;
                            line.face = p.face;
                            line.st = p.st;
                            break;
                        case Packet::At::INSIDE:
                            line.start = Line::Start::INSIDE;
                            line.origin = c.placement.to_local(p.point);
                            break;
                        case Packet::At::LEAVE:
                            line.start = Line::Start::LEAVE;
                            line.handle = p.handle;
                            line.origin = c.placement.to_local(p.point);
                            break;
                        case Packet::At::EMPTY:
                            break;
                    }
                    const Answer a = c.rays.answer(line, row);
                    switch (a.kind) {
                        case Answer::Kind::ENDED:
                            // What a cell ended by its work budget is its own entry.
                            if (a.unresolved.x > 0.0 || a.unresolved.y > 0.0 ||
                                a.unresolved.z > 0.0) {
                                ledger->unresolved = ledger->unresolved + a.unresolved;
                                ledger->unresolved_lines += 1;
                                ledger->absorbed =
                                    ledger->absorbed + (p.weight - a.unresolved);
                                return L;
                            }
                            ledger->absorbed = ledger->absorbed + p.weight;
                            return L;
                        case Answer::Kind::EMIT:
                            if (counted(p, p.cell)) {
                                L = L + a.radiance;
                            }
                            ledger->emitted = ledger->emitted + p.weight;
                            return L;
                        case Answer::Kind::PASS: {
                            ledger->absorbed = ledger->absorbed + (p.weight - a.weight);
                            if (!continues_straight(line, a.direction)) {
                                p.connected = false;
                                p.direction = c.placement.to_world_direction(a.direction);
                            }
                            p.point = c.placement.to_world(a.point);
                            p.weight = a.weight;
                            const Across x =
                                carrier_.across(p.cell, a.face, p.point, p.key);
                            if (x.cell >= 0) {
                                p.at = Packet::At::ENTER;
                                p.cell = x.cell;
                                p.face = x.face;
                                p.st = x.st;
                            } else {
                                p.at = Packet::At::EMPTY;
                            }
                            continue;
                        }
                        case Answer::Kind::EVENT:
                            break;
                    }
                    // An event.
                    p.events += 1;
                    ledger->events += 1;
                    const Vec3 xw = c.placement.to_world(a.point);
                    if (a.value && counted(p, p.cell)) {
                        L = L + *a.value;
                    }
                    L = L + connect(p.cell, a, xw, p, ledger);
                    Colour carried{};
                    if (c.rays.line) {
                        // The lines that go on, by the rule of the read (goes_on.hpp): every branch, ONE line of a
                        // lobe's lattice (with the lattice's count as its factor), and the field-law line.
                        std::vector<GoesOn> on = lines_that_go_on(a.lines, a.handle.lattice, true,
                                                                  uniform(p, PURPOSE_LATTICE_PICK));
                        on.push_back({a.lines, 1.0, false});
                        for (const GoesOn& g : on) {
                            const int i = g.index;
                            const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                            const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                            const LineDraw d = c.rays.line(a.handle, i, u);
                            Packet child = p;
                            child.at = Packet::At::LEAVE;
                            // The line starts at the draw's origin (a glass ball's
                            // exit point, a scatterer's point, else the event's).
                            child.point = c.placement.to_world(d.origin);
                            const bool straight = i < a.lines && continues_straight(line, d.direction);
                            child.direction = straight ? p.direction : c.placement.to_world_direction(d.direction);
                            child.handle = a.handle;
                            child.weight = g.factor * (p.weight * d.weight);
                            // The smooth line (i = n) is what the connection stood for (a cell that gives
                            // no kernel made none). A line that passes the surface straight (a partly
                            // covered surface's pass line, weight 1 - a) is the line that arrived, still
                            // unturned: it keeps the flag it had (implementation 13.5).
                            child.connected = (i == a.lines && static_cast<bool>(c.rays.kernel)) ||
                                              (straight && p.connected);
                            child.key = mix64(p.key ^ (KEY_LINE * (i + 1)));
                            carried = carried + child.weight;
                            if (sharp_split(a.lines, a.handle.lattice, i)) {
                                const Real prob = branch_survival(largest(child.weight), child.gain,
                                                                  options_.branch_target, numerics().walk_cut_weight);
                                if (prob < 1) {
                                    ++ledger->branch_trials;
                                    if (uniform(child, BRANCH_DRAW) >= prob) {
                                        ++ledger->branch_skips;
                                        ledger->sampled_out = ledger->sampled_out + child.weight;
                                        continue;
                                    }
                                    child.gain /= prob;
                                }
                            }
                            stack->push_back(child);
                        }
                    }
                    ledger->absorbed = ledger->absorbed + (p.weight - carried);
                    return L;
                }
            }

            const Carrier& carrier_;
            WalkOptions options_;
            std::vector<int> sources_;
            // The empty space's cell, or -1: it takes a line that has left every
            // region.
            int empty_ = -1;
            // The state of the sample in hand: this object is made once a thread.
            mutable std::uint64_t stream_ = 0, sample_ = 0;
            mutable std::vector<Packet> stack_;
        };

    }  // namespace

    Colour carry_sample(const Carrier& carrier, const CarryCamera& camera, int i, int j,
                        int s, const WalkOptions& options, Ledger* ledger) {
        return Walk(carrier, options).sample(camera, i, j, s, ledger);
    }

    CarryPicture carry_render(const Carrier& carrier, const CarryCamera& camera,
                              int samples, const WalkOptions& options) {
        CarryPicture out;
        out.width = camera.width;
        out.height = camera.height;
        out.samples = samples;
        const int n = camera.width * camera.height;
        out.mean.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.error.assign(static_cast<std::size_t>(3 * n), 0.0);
#pragma omp parallel
        {
            const Walk walk(carrier, options);
            Ledger local;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                const int i = p % camera.width, j = p / camera.width;
                Colour sum{}, sq{};
                for (int s = 0; s < samples; ++s) {
                    const Colour c = walk.sample(camera, i, j, s, &local);
                    sum = sum + c;
                    sq = sq + c * c;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const Real m = sum[ch] / samples;
                    const Real var =
                        samples > 1 ? std::max<Real>(0.0, sq[ch] / samples - m * m) *
                                          samples / (samples - 1)
                                    : 0.0;
                    out.mean[static_cast<std::size_t>(3 * p + ch)] = m;
                    out.error[static_cast<std::size_t>(3 * p + ch)] =
                        std::sqrt(var / samples);
                }
            }
#pragma omp critical
            out.ledger.add(local);
        }
        return out;
    }

}  // namespace bolt
