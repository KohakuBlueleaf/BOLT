#include "bolt/backend/read/reader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/backend/read/rule.hpp"

namespace bolt {

    namespace {

        // What a number of the read decides (with the line's key).
        constexpr std::uint64_t PURPOSE_LINE = 100;         // + 2 i
        constexpr std::uint64_t PURPOSE_CONNECTION = 1000;  // + 2 k
        constexpr std::uint64_t PURPOSE_POINTS = 2000;      // + 2 k
        constexpr std::uint64_t PURPOSE_LATTICE = 3000;     // + 0, 1
        constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;
        constexpr std::uint64_t KEY_LINE = 0x2545f4914f6cdd1dULL;
        constexpr std::uint64_t KEY_LATTICE = 0x9e6c63d0876a9a99ULL;

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // num / den per channel, 0 where den is 0: a weight relative to another.
        Colour ratio(Colour num, Colour den) {
            return {den.x > 0.0 ? num.x / den.x : Real(0.0),
                    den.y > 0.0 ? num.y / den.y : Real(0.0),
                    den.z > 0.0 ? num.z / den.z : Real(0.0)};
        }

        // The lattice point a of g, shifted by the offset o (wrapped into [0, 1)).
        Real shifted(int a, int g, Real o) {
            const Real x = (static_cast<Real>(a) + 0.5) / static_cast<Real>(g) + o;
            return x - std::floor(x);
        }

        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

    }  // namespace

    // A line of the read, in the world: where it is, how it goes on, what it carries.
    struct Reader::Packet {
        // EMPTY: travelling through the empty space from `point` (`cell` is the one it
        // has just left, or -1); ENTER: entering `cell` through `face` at `st`; INSIDE:
        // starting inside `cell`; LEAVE: leaving the event `handle` of `cell`.
        enum class At { EMPTY, ENTER, INSIDE, LEAVE } at = At::EMPTY;
        Vec3 point{}, direction{};
        int cell = -1;
        int face = -1;
        Vec2 st;
        Handle handle;
        Colour weight{1.0, 1.0, 1.0};
        // The line's last event took the direct light by connection and nothing has
        // turned it since (the classical rule's flag).
        bool connected = false;
        int events = 0, steps = 0;
        std::uint64_t key = 0;
        // The share of the pixel this line's whole subtree stands for (1 over the
        // lattice's lines for a line of a lattice).
        Real share = 1.0;
        // A line of a lattice (and of the draws that continue it): it may read.
        bool reader = false;
        // The weight the reader's event received, and the reader's own light per unit
        // weight there (section 7: the thing the bias is a fraction of).
        Colour origin_weight{1.0, 1.0, 1.0};
        Colour lref{};
        // The path length since the last event (the last segment of the rule).
        Real since = 0.0;
        // The line has read the field and goes on as a ray-only line (7.1): through passes
        // and the ray lines of its events, counting the emission of a source it meets by
        // the classical rule, taking nothing from a field law. `tail_entry` is the global
        // in-entry it read (for the statistics of what the ray-only line found).
        bool ray_only = false;
        int tail_entry = -1;
    };

    // The state of the sample in hand.
    struct Reader::Run {
        std::uint64_t stream = 0, sample = 0;
        ReadStats* stats = nullptr;
        ReadStats scratch;
        std::vector<Packet> stack;
    };

    // The receiver that sums a row times the solution: weight x the solution of the
    // unknown.
    class Reader::RowSum : public Receiver {
    public:
        RowSum(const Reader& reader, int cell) : reader_(reader), cell_(cell) {}
        void add(const Unknown& unknown, Colour weight) override {
            const FieldSolution& sol = *reader_.in_.solution;
            const EntryNumbering& num = reader_.in_.scene->numbering;
            const std::size_t c = static_cast<std::size_t>(cell_);
            ++count;
            switch (unknown.set.kind) {
                case SetKind::IN:
                    entries = true;
                    value = value + weight * sol.xu[static_cast<std::size_t>(
                                         num.in_global[c][static_cast<std::size_t>(
                                             unknown.index)])];
                    break;
                case SetKind::OUT:
                    entries = true;
                    value = value + weight * sol.u[static_cast<std::size_t>(
                                         num.out_global[c][static_cast<std::size_t>(
                                             unknown.index)])];
                    break;
                case SetKind::PRIVATE:
                    value = value +
                            weight *
                                sol.u[static_cast<std::size_t>(
                                    num.private_first[c][static_cast<std::size_t>(
                                        unknown.set.index)] +
                                    unknown.index)];
                    break;
                case SetKind::PRODUCT: {
                    const std::string& name =
                        reader_.product_names_[c][static_cast<std::size_t>(
                            unknown.set.index)];
                    value = value + weight * sol.products[c].at(name)
                                                 [static_cast<std::size_t>(unknown.index)];
                    break;
                }
            }
        }
        Colour value{};
        // Unknowns written, and whether any is an entry of the cell.
        int count = 0;
        bool entries = false;

    private:
        const Reader& reader_;
        int cell_;
    };

    Reader::Reader(const Carrier& carrier, const ReadInputs& inputs,
                   const ReadOptions& options)
        : carrier_(carrier), in_(inputs), options_(options), connector_(carrier, inputs.source_in_field) {
        if (!in_.scene || !in_.solution) {
            throw std::invalid_argument("read: the scene and the solution are given");
        }
        if (options.g < 1 || options.g_direct < 1 || options.max_events < 1 ||
            options.max_steps < 1) {
            throw std::invalid_argument(
                "read: g, g_direct, max_events and max_steps are counts of 1 or more");
        }
        const AssembledScene& scene = *in_.scene;
        if (scene.cell_entries.size() != static_cast<std::size_t>(carrier.count())) {
            throw std::invalid_argument("read: the assembly is not of the carrier's cells");
        }
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const std::size_t i = static_cast<std::size_t>(c);
            locators_.push_back(
                cell.geometry.has_region()
                    ? std::make_unique<EntryLocator>(cell.geometry, scene.cell_entries[i])
                    : nullptr);
            product_names_.push_back(cell.callbacks.product_names());
            if (cell.abilities.has(Ability::EMPTY)) {
                empty_ = c;
            }
            if (cell.source.present() && !cell.source.toward && !field_carried(c)) {
                connectable_ = false;
            }
        }
    }

    Colour Reader::radiance(const std::vector<Colour>& field, int cell, bool in,
                            int local) const {
        const AssembledScene& scene = *in_.scene;
        const std::size_t c = static_cast<std::size_t>(cell);
        const int global = in ? scene.numbering.in_global[c][static_cast<std::size_t>(local)]
                              : scene.numbering.out_global[c][static_cast<std::size_t>(local)];
        const CellEntries& e = scene.cell_entries[c];
        const Real nu = in ? e.in_measure[static_cast<std::size_t>(local)]
                           : e.out_measure[static_cast<std::size_t>(local)];
        return (1.0 / nu) * field[static_cast<std::size_t>(global)];
    }

    bool Reader::field_carried(int cell) const {
        return static_cast<std::size_t>(cell) < in_.source_in_field.size() &&
               in_.source_in_field[static_cast<std::size_t>(cell)];
    }

    // Whether the emission a cell gives a line is counted by the line. A RAYS-carried
    // source: not when the line is connected (the connection took it). A FIELD-carried
    // source: its light is in the field from its emission, nothing connects to it, so a
    // line counts it unless the line has read the field (a ray-only line: that light is
    // in what it read); the camera's own line counts it as always.
    bool Reader::counted(const Packet& p, int cell) const {
        if (field_carried(cell)) {
            return !p.ray_only;
        }
        return !(p.connected && static_cast<bool>(carrier_.cell(cell).source.toward));
    }

    Colour Reader::run(Packet p, Run& r, bool bare) const {
        Colour L{};
        Discard discard;
        const Real e = bare ? std::numeric_limits<Real>::infinity() : options_.e;
        ReadStats& st = bare ? r.scratch : *r.stats;
        const std::size_t n_sources = connector_.sources().size();
        const auto uniform = [&](const Packet& q, std::uint64_t purpose) {
            return keyed_uniform(r.stream, r.sample, q.key, purpose);
        };
        // What a ray-only line found, by the entry it read (a statistic for the short cut).
        const auto note = [&](const Packet& q, Colour found) {
            if (q.ray_only && q.tail_entry >= 0 && !bare) {
                st.tail_light.resize(static_cast<std::size_t>(in_.scene->numbering.entry_count),
                                     0.0);
                st.tail_light[static_cast<std::size_t>(q.tail_entry)] +=
                    q.share * (found.x + found.y + found.z);
            }
        };
        for (;;) {
            if (p.at == Packet::At::EMPTY) {
                CarrierHit h;
                if (!carrier_.first_region(p.point, p.direction, p.cell, p.key, &h)) {
                    // A line that has left every region is the empty space's: its ray
                    // part is asked (start INSIDE); with no empty space the line ends.
                    if (empty_ >= 0) {
                        const UnifiedCell& em = carrier_.cell(empty_);
                        Line out;
                        out.start = Line::Start::INSIDE;
                        out.carries = Line::Carries::RADIANCE;
                        out.weight = p.weight;
                        out.key = p.key;
                        out.origin = em.placement.to_local(p.point);
                        out.direction = em.placement.to_local_direction(p.direction);
                        Discard row;
                        const Answer a = em.rays.answer(out, row);
                        if (a.kind == Answer::Kind::EMIT && counted(p, empty_)) {
                            L = L + p.share * a.radiance;
                            note(p, a.radiance);
                        }
                    }
                    return L;
                }
                p.since += h.distance;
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
                st.cut_by_weight += 1;
                return L;
            }
            if (p.events >= options_.max_events || p.steps >= options_.max_steps) {
                st.cut_by_count += 1;
                return L;
            }
            p.steps += 1;
            p.key = mix64(p.key ^ KEY_STEP);
            st.steps += 1;
            st.tail_steps += p.ray_only ? 1 : 0;
            const int cell = p.cell;
            const UnifiedCell& c = carrier_.cell(cell);
            Line line;
            line.carries = Line::Carries::RADIANCE;
            line.weight = p.weight;
            line.key = p.key;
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
            // A cell that gives the field part only has declared that its light is its bins
            // (the stand-in ray part the framework binds to it is for e = 0, the rays-only
            // equivalent): at any finite e a line that meets it is read like a cell with no
            // ray part, the e rule not asked.
            const bool bins_only = e > 0.0 && c.declaration.gives == Gives::FIELD_ONLY;
            if (!c.rays.present() || bins_only) {
                if (p.ray_only) {
                    // A ray-only line ends at a cell with no ray part, or that gives the
                    // field only: it has no never-mixed light, what it would take there
                    // is in the field it has read.
                    return L;
                }
                // A cell with no ray part has no edges: a line that entered it reads its
                // out-field, the radiance leaving by the out-entry that holds the point
                // and the direction back along the line, and ends. Its picture is the
                // bins' mean: constant over an out-entry's piece and square.
                if (p.at == Packet::At::ENTER) {
                    const int local = locators_[static_cast<std::size_t>(cell)]->find(
                        p.face, p.st, -1.0 * line.direction);
                    if (local >= 0) {
                        L = L + p.share * (p.weight * radiance(in_.solution->u, cell, false, local));
                        st.table_reads += 1;
                    }
                }
                return L;
            }
            const bool row_mode =
                static_cast<std::size_t>(cell) < options_.mode.size() &&
                options_.mode[static_cast<std::size_t>(cell)] == ReadMode::ROW;
            RowSum row_sum(*this, cell);
            Receiver& receiver =
                row_mode ? static_cast<Receiver&>(row_sum) : discard;
            const Answer a = c.rays.answer(line, receiver);
            switch (a.kind) {
                case Answer::Kind::ENDED:
                    return L;
                case Answer::Kind::EMIT:
                    if (counted(p, cell)) {
                        L = L + p.share * a.radiance;
                        note(p, a.radiance);
                    }
                    return L;
                case Answer::Kind::PASS: {
                    const Vec3 d = c.placement.to_world_direction(a.direction);
                    const Vec3 pw = c.placement.to_world(a.point);
                    if (length(d - p.direction) > numerics().carry_pass_straight) {
                        p.connected = false;
                    }
                    p.since += length(pw - p.point);
                    p.weight = a.weight;
                    // A line reads the field only while it is connected: its unreflected
                    // light was taken by connection and nothing has turned it since.
                    if (p.reader && !p.ray_only && p.connected && connectable_ && e > 0.0) {
                        const int local = locators_[static_cast<std::size_t>(cell)]->find(
                            a.face, a.st, -1.0 * a.direction);
                        if (local < 0) {
                            st.unreadable += 1;
                        } else {
                            const CellEntries& en =
                                in_.scene->cell_entries[static_cast<std::size_t>(cell)];
                            const std::size_t li = static_cast<std::size_t>(local);
                            const int global =
                                in_.scene->numbering
                                    .in_global[static_cast<std::size_t>(cell)][li];
                            const Real area =
                                en.pieces[static_cast<std::size_t>(en.in_ref[li].piece)]
                                    .area;
                            const std::size_t g = static_cast<std::size_t>(global);
                            const Colour dp = in_.solution->d_pos.empty() ? Colour{} : in_.solution->d_pos[g];
                            const Colour dd = in_.solution->d_dir.empty() ? Colour{} : in_.solution->d_dir[g];
                            const Colour w = ratio(p.weight, p.origin_weight);
                            if (reads_entry(e, w, p.since / std::sqrt(area), dp, dd,
                                            p.lref)) {
                                L = L + p.share * (p.weight * radiance(in_.solution->xu, cell, true,
                                                                       local));
                                st.reads += 1;
                                // The field holds mixed light only: the never-mixed light
                                // that arrives along this line is carried on by the line as
                                // a ray-only line (unless the lamp side's channels say no
                                // such light lands on this entry: the short cut).
                                if (options_.skip_ray_only &&
                                    !in_.never_mixed_landed.empty() &&
                                    !(in_.never_mixed_landed[g] > 0.0)) {
                                    st.tail_skipped += 1;
                                    return L;
                                }
                                p.ray_only = true;
                                p.tail_entry = global;
                            } else {
                                st.refused += 1;
                                std::vector<long>& by_cell =
                                    dir_alone_refuses(e, w, dd, p.lref)
                                        ? st.refused_dir
                                        : st.refused_pos;
                                by_cell.resize(static_cast<std::size_t>(carrier_.count()), 0);
                                by_cell[static_cast<std::size_t>(cell)] += 1;
                            }
                        }
                    }
                    p.point = pw;
                    p.direction = d;
                    const Across x = carrier_.across(cell, a.face, p.point, p.key);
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
            // An event of a ray-only line: it takes the emission the event gives by the
            // classical rule and goes on along the event's ray lines; it takes nothing from
            // a field law (no connection, no lattice, no read: that light is mixed and has
            // been read) and ends where the event has no ray line.
            if (p.ray_only) {
                p.events += 1;
                if (a.value && counted(p, cell)) {
                    L = L + p.share * *a.value;
                    note(p, *a.value);
                }
                for (int i = 0; i < a.lines && c.rays.line; ++i) {
                    const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                    const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                    const LineDraw d = c.rays.line(a.handle, i, u);
                    Packet child = p;
                    child.at = Packet::At::LEAVE;
                    child.point = c.placement.to_world(d.origin);
                    child.direction = c.placement.to_world_direction(d.direction);
                    child.handle = a.handle;
                    child.weight = p.weight * d.weight;
                    child.connected = false;
                    child.since = 0.0;
                    child.key = mix64(p.key ^ (KEY_LINE * (i + 1)));
                    L = L + run(child, r, bare);
                }
                return L;
            }
            // An event.
            p.events += 1;
            const bool camera_event = !p.reader;
            (camera_event ? st.camera_events : st.reader_events) += 1;
            const Vec3 xw = c.placement.to_world(a.point);
            if (a.value && counted(p, cell)) {
                L = L + p.share * *a.value;
            }
            // The direct light by connection: a lattice of points a source at a camera
            // event, one point at an event of a reader's line.
            Colour Dp{};
            if (camera_event) {
                const int gd = options_.g_direct;
                for (std::size_t k = 0; k < n_sources; ++k) {
                    const Real ou = uniform(p, PURPOSE_POINTS + 2 * k),
                               ov = uniform(p, PURPOSE_POINTS + 2 * k + 1);
                    Colour sum{};
                    for (int b = 0; b < gd; ++b) {
                        for (int aa = 0; aa < gd; ++aa) {
                            const Vec2 u{shifted(aa, gd, ou), shifted(b, gd, ov)};
                            sum = sum + connector_.connection(
                                            cell, a, xw, Colour{1.0, 1.0, 1.0}, p.key,
                                            k, u, &st);
                        }
                    }
                    Dp = Dp + (1.0 / (static_cast<Real>(gd) * gd)) * sum;
                }
                L = L + p.share * (p.weight * Dp);
            } else {
                for (std::size_t k = 0; k < n_sources; ++k) {
                    const std::uint64_t purpose = PURPOSE_CONNECTION + 2 * k;
                    const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                    L = L + p.share * connector_.connection(cell, a, xw, p.weight, p.key,
                                                            k, u, &st);
                }
            }
            // The event's ray lines go on as camera lines (the sharp chain).
            if (!bare) {
                for (int i = 0; i < a.lines && c.rays.line; ++i) {
                    const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                    const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                    const LineDraw d = c.rays.line(a.handle, i, u);
                    Packet child = p;
                    child.at = Packet::At::LEAVE;
                    child.point = c.placement.to_world(d.origin);
                    child.direction = c.placement.to_world_direction(d.direction);
                    child.handle = a.handle;
                    child.weight = p.weight * d.weight;
                    // A sharp line of a camera event is a camera line (it gets a lattice
                    // at its next event); one of an event of a reader's line stays in
                    // that reader's tree (one draw an event), or the lattices would
                    // multiply at every such event.
                    child.connected = false;
                    child.since = 0.0;
                    child.key = mix64(p.key ^ (KEY_LINE * (i + 1)));
                    r.stack.push_back(child);
                }
            }
            // The event's field part: its row times the solution, where the cell takes
            // that mode and its row is one it may take.
            if (row_mode && row_sum.count > 0 &&
                (!row_sum.entries || options_.bare_rows)) {
                L = L + p.share * row_sum.value;
                st.row_reads += 1;
                return L;
            }
            if (!c.rays.line) {
                return L;
            }
            const int n = a.lines;
            if (!camera_event) {
                // One draw of the field-law line continues the line; the reader's own
                // light stays the first event's.
                const Vec2 u{uniform(p, PURPOSE_LINE + 2 * n),
                             uniform(p, PURPOSE_LINE + 2 * n + 1)};
                const LineDraw d = c.rays.line(a.handle, n, u);
                p.at = Packet::At::LEAVE;
                p.point = c.placement.to_world(d.origin);
                p.direction = c.placement.to_world_direction(d.direction);
                p.handle = a.handle;
                p.weight = p.weight * d.weight;
                p.connected = static_cast<bool>(c.rays.kernel);
                p.since = 0.0;
                p.key = mix64(p.key ^ (KEY_LINE * (n + 1)));
                continue;
            }
            // A camera event: the lattice of g x g draws of the field-law line, shifted
            // by a keyed offset, each carried on as a line that may read.
            const int g = options_.g;
            const Real ou = uniform(p, PURPOSE_LATTICE), ov = uniform(p, PURPOSE_LATTICE + 1);
            std::vector<Packet> lines;
            lines.reserve(static_cast<std::size_t>(g) * static_cast<std::size_t>(g));
            for (int b = 0; b < g; ++b) {
                for (int aa = 0; aa < g; ++aa) {
                    const Vec2 u{shifted(aa, g, ou), shifted(b, g, ov)};
                    const LineDraw d = c.rays.line(a.handle, n, u);
                    Packet child = p;
                    child.at = Packet::At::LEAVE;
                    child.point = c.placement.to_world(d.origin);
                    child.direction = c.placement.to_world_direction(d.direction);
                    child.handle = a.handle;
                    child.weight = p.weight * d.weight;
                    child.connected = static_cast<bool>(c.rays.kernel);
                    child.reader = true;
                    child.origin_weight = p.weight;
                    child.since = 0.0;
                    child.share = p.share / (static_cast<Real>(g) * g);
                    child.key = mix64(p.key ^ (KEY_LATTICE * (1 + aa + g * b)));
                    lines.push_back(child);
                }
            }
            // A draw of weight 0 carries nothing (an event whose field law has no weight:
            // a glass ball, a forward-peaked medium): it is not carried.
            lines.erase(std::remove_if(lines.begin(), lines.end(),
                                       [](const Packet& q) {
                                           return !(largest(q.weight) > 0.0);
                                       }),
                        lines.end());
            st.lattice_lines += static_cast<long>(lines.size());
            // The reader's own light (section 7), needed only where the boundary is
            // neither end: the direct light and the same lines read at their first face,
            // per unit weight.
            Colour lref{};
            if (!bare && e > 0.0 && !std::isinf(e)) {
                Colour sum{};
                for (const Packet& q : lines) {
                    Packet unit = q;
                    unit.weight = ratio(q.weight, p.weight);
                    unit.origin_weight = Colour{1.0, 1.0, 1.0};
                    unit.share = 1.0;
                    sum = sum + run(unit, r, true);
                }
                lref = Dp + (1.0 / (static_cast<Real>(g) * g)) * sum;
                r.stats->bare_steps += r.scratch.steps;
                r.scratch = ReadStats{};
            }
            for (Packet& q : lines) {
                q.lref = lref;
                r.stack.push_back(q);
            }
            return L;
        }
    }

    Colour Reader::sample(const CarryCamera& camera, int i, int j, int s,
                          ReadStats* stats) const {
        Run r;
        r.stats = stats;
        const std::uint64_t pixel =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(camera.width) +
            static_cast<std::uint64_t>(i);
        r.stream = mix64(pixel ^ mix64(options_.stream));
        r.sample = static_cast<std::uint64_t>(s);
        Packet p;
        p.point = camera.position;
        p.direction = camera.direction(i, j);
        p.key = mix64(r.stream ^ mix64(r.sample + 1));
        const int inside = carrier_.inside(camera.position);
        if (inside >= 0) {
            p.at = Packet::At::INSIDE;
            p.cell = inside;
        }
        r.stack.push_back(p);
        Colour L{};
        while (!r.stack.empty()) {
            Packet next = r.stack.back();
            r.stack.pop_back();
            L = L + run(next, r, false);
        }
        return L;
    }

    ReadPicture read_render(const Reader& reader, const CarryCamera& camera,
                            int samples) {
        ReadPicture out;
        out.width = camera.width;
        out.height = camera.height;
        out.samples = samples;
        const int n = camera.width * camera.height;
        out.mean.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.error.assign(static_cast<std::size_t>(3 * n), 0.0);
#pragma omp parallel
        {
            ReadStats local;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                const int i = p % camera.width, j = p / camera.width;
                Colour sum{}, sq{};
                for (int s = 0; s < samples; ++s) {
                    const Colour c = reader.sample(camera, i, j, s, &local);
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
            out.stats.add(local);
        }
        return out;
    }

}  // namespace bolt
