// Where a light region's out-flux across a face departs from its field part, found by
// the cell
// ALONE and by particles recorded at the cell's own faces (docs/implementation.md 5.1,
// 5.4, 8).
// A cell is held to two measures of the same operator: its field part (the framework's
// builder's
// table on the cell's entries) and the particles' own record of what passes through it.
// The
// program follows the light particles of the scene's sources through the cells' ray
// parts (the
// rays-only walk of the tally: every line of every event, mixed after a field-law line)
// and
// records every visit of the chosen cell: the face, the point and the direction (in the
// cell's
// frame) of the entry, the weight, whether the particle is mixed, and where it left
// (which
// face) or how it ended (the end, or an event). Then:
//   (0) the recorder against the back end's tally (the same walk written there);
//   (1) the visits by in-face and fate, with the standard errors of the batches;
// (2) by pair (in-face, out-face), for the mixed visits (the light solve_truth's row
// (b) puts
// through the field part): the particles' exit, the stored field part applied to the
// visits' entries, and the same operator by lines of the ray part from each visited
// entry
//       (uniform over the entry's piece and square: the measure the builder uses);
// (3) the visits of the thin faces by the position across the thin extent, the joint of
// the
// side of the middle plane and the direction's thin sign, with the share of each that
// left across the thin axis; (3b) the flux inside the direction squares next to the
//       horizon, against the uniform flux the entry's average assumes;
// (4) the field part's own bins changed, the cell alone at other counts n and K: each
// visit
// binned in the entries of that cell and put through the cell's table (the builder), or
//       through lines of the visited entries where the table is too large;
//   (5) the table rebuilt with other streams and more lines an entry;
//   (7) the table against lines on every entry of one face.
// Usage: light_face [--numerics=FILE] SCENE [key=value ...]
// Keys: cell (the region held; default the first with a source), n, K (the scene's
// bins), hm, q,
// s (the assembly's lattices), lp, ld (the builder's), batches, particles (a batch:
// lines over
// all the sources), events, steps (the walks' cuts; 0 the scene's), lines (the least
// lines of a
// visited entry in (2) and (4)), budget (the lines in all, in proportion to the
// entries'
// weights), study (the bins of (4) as n:K,n:K,...), builder_limit (the most in-entries
// for
// which (4) builds the table), rebuild (the rebuilds of (5)), compare, cmp_face,
// cmp_lines
// ((7)), stream, thin (the cell-frame axis the position of (3) is read along; default
// the axis
// of the region's least extent).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/particle_tally.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/locate.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    // An index (an int or a long that is not negative) as a container position.
    std::size_t ix(long v) {
        return static_cast<std::size_t>(v);
    }

    constexpr int MAXF = 8;
    constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;
    constexpr std::uint64_t KEY_LINE = 0x2545f4914f6cdd1dULL;
    constexpr std::uint64_t PURPOSE_LINE = 100;

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }
    Real largest(Colour c) {
        return std::max({c.x, c.y, c.z});
    }
    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    Scene load_scene(const std::string& name) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, 16, 16) : scene_by_name(name, 16, 16);
    }

    // One visit of the held cell by one particle: the entry (face, point, direction in
    // the
    // cell's frame), the weight and whether the particle is mixed, and the fate by the
    // weight: left through each face (and mixed on leaving), ended, absorbed at an
    // event.
    struct Visit {
        int face = -1;
        Vec2 st;
        Vec3 dir{};
        Real w = 0.0;
        bool mixed = false;
        std::array<Real, MAXF> exit{}, exit_mixed{};
        Real ended = 0.0, event = 0.0;
    };

    struct Packet {
        enum class At { EMPTY, ENTER, INSIDE, LEAVE } at = At::EMPTY;
        Vec3 point{}, direction{};
        int cell = -1, face = -1;
        Vec2 st;
        Handle handle;
        Colour weight{};
        Real cut_at = 0.0;
        bool mixed = false;
        int events = 0, steps = 0;
        std::uint64_t key = 0;
        // -1: no visit open; -2: the particle was born in the held cell; else the
        // index.
        int visit = -1;
    };

    class Discard : public Receiver {
    public:
        void add(const Unknown&, Colour) override {}
    };

    // The rays-only walk of one batch of light particles, with the held cell's visits
    // recorded.
    class Walker {
    public:
        Walker(const Carrier& carrier, int held, int max_events, int max_steps,
               std::uint64_t stream)
            : carrier_(carrier), held_(held), max_events_(max_events),
                max_steps_(max_steps),
              stream_(stream) {}

        std::vector<Visit> visits;
        // The weight of the particles born in the held cell, by the face they left by.
        std::array<Real, MAXF> born_exit{};
        Real emitted = 0.0;

        void follow(int cell, const Line& l, std::uint64_t key) {
            emitted += mean3(l.weight);
            const UnifiedCell& c = carrier_.cell(cell);
            Packet p;
            p.weight = l.weight;
            p.key = key;
            p.cut_at = numerics().walk_cut_weight * largest(l.weight);
            p.point = c.placement.to_world(l.origin);
            p.direction = c.placement.to_world_direction(l.direction);
            p.cell = cell;
            p.visit = cell == held_ ? -2 : -1;
            switch (l.start) {
                case Line::Start::ENTER:
                    p.at = Packet::At::ENTER;
                    p.face = l.face;
                    p.st = l.st;
                    p.point = c.placement.to_world(
                        c.geometry.faces[ix(l.face)].point(l.st));
                    p.visit = -1;
                    break;
                case Line::Start::LEAVE:
                    p.at = Packet::At::LEAVE;
                    p.handle = l.handle;
                    break;
                case Line::Start::INSIDE: {
                    if (!c.geometry.has_region()) {
                        p.at = Packet::At::EMPTY;
                        p.cell = -1;
                        p.visit = -1;
                        break;
                    }
                    const bool on_face =
                        l.face >= 0 && ix(l.face) < c.geometry.faces.size();
                    if (on_face &&
                        dot(l.direction,
                            c.geometry.faces[ix(l.face)].normal()) > 0.0) {
                        if (cell == held_) {
                            born_exit[ix(l.face)] += mean3(l.weight);
                        }
                        const Across x = carrier_.across(cell, l.face, p.point, key);
                        p.visit = -1;
                        if (x.cell >= 0) {
                            p.at = Packet::At::ENTER;
                            p.cell = x.cell;
                            p.face = x.face;
                            p.st = x.st;
                        } else {
                            p.at = Packet::At::EMPTY;
                        }
                    } else {
                        p.at = Packet::At::INSIDE;
                    }
                    break;
                }
            }
            run(p);
        }

    private:
        Visit* open(const Packet& p) {
            return p.visit >= 0 ? &visits[ix(p.visit)] : nullptr;
        }

        void run(Packet first) {
            Discard rows;
            std::vector<Packet> stack;
            stack.push_back(first);
            while (!stack.empty()) {
                Packet p = stack.back();
                stack.pop_back();
                for (;;) {
                    if (p.at == Packet::At::EMPTY) {
                        CarrierHit h;
                        if (!carrier_.first_region(p.point, p.direction, p.cell, p.key,
                            &h)) {
                            break;
                        }
                        p.at = Packet::At::ENTER;
                        p.cell = h.cell;
                        p.face = h.face;
                        p.st = h.st;
                        p.point = h.point;
                        p.visit = -1;
                    }
                    if (!(largest(p.weight) > 0.0) || largest(p.weight) <= p.cut_at ||
                        p.events >= max_events_ || p.steps >= max_steps_) {
                        break;
                    }
                    p.steps += 1;
                    p.key = mix64(p.key ^ KEY_STEP);
                    const UnifiedCell& c = carrier_.cell(p.cell);
                    const Vec3 local_direction =
                        c.placement.to_local_direction(p.direction);
                    if (!c.rays.present() || c.declaration.gives == Gives::FIELD_ONLY) {
                        break;
                    }
                    if (p.at == Packet::At::ENTER && p.cell == held_) {
                        Visit v;
                        v.face = p.face;
                        v.st = p.st;
                        v.dir = local_direction;
                        v.w = mean3(p.weight);
                        v.mixed = p.mixed;
                        visits.push_back(v);
                        p.visit = static_cast<int>(visits.size()) - 1;
                    }
                    Line line;
                    line.carries = Line::Carries::LIGHT;
                    line.weight = p.weight;
                    line.key = p.key;
                    line.direction = local_direction;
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
                    const Answer a = c.rays.answer(line, rows);
                    switch (a.kind) {
                        case Answer::Kind::ENDED:
                        case Answer::Kind::EMIT:
                            if (Visit* v = open(p)) {
                                v->ended += mean3(p.weight);
                            }
                            break;
                        case Answer::Kind::PASS: {
                            if (p.cell == held_) {
                                if (Visit* v = open(p)) {
                                    v->exit[ix(a.face)] += mean3(a.weight);
                                    if (p.mixed) {
                                        v->exit_mixed[ix(a.face)] +=
                                            mean3(a.weight);
                                    }
                                } else if (p.visit == -2) {
                                    born_exit[ix(a.face)] +=
                                        mean3(a.weight);
                                }
                            }
                            p.point = c.placement.to_world(a.point);
                            p.direction = c.placement.to_world_direction(a.direction);
                            p.weight = a.weight;
                            p.visit = -1;
                            const Across x = carrier_.across(p.cell, a.face, p.point,
                                p.key);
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
                        case Answer::Kind::EVENT: {
                            Colour carried{};
                            for (int i = 0; i <= a.lines; ++i) {
                                const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                                const Vec2 u{keyed_uniform(stream_, 0, p.key, purpose),
                                             keyed_uniform(stream_, 0, p.key,
                                                 purpose + 1)};
                                const LineDraw d = c.rays.line(a.handle, i, u);
                                if (!(largest(p.weight * d.weight) > 0.0)) {
                                    continue;
                                }
                                Packet child = p;
                                child.at = Packet::At::LEAVE;
                                child.point = c.placement.to_world(d.origin);
                                child.direction =
                                    c.placement.to_world_direction(d.direction);
                                child.handle = a.handle;
                                child.weight = p.weight * d.weight;
                                child.events = p.events + 1;
                                child.key = mix64(p.key ^ (KEY_LINE * (i + 1)));
                                if (i == a.lines) {
                                    child.mixed = true;
                                }
                                carried = carried + child.weight;
                                stack.push_back(child);
                            }
                            if (Visit* v = open(p)) {
                                v->event += mean3(p.weight - carried);
                            } else if (p.visit == -2) {
                                // born in the held cell and met an event: not a
                                // visit's.
                            }
                            break;
                        }
                    }
                    break;
                }
            }
        }

        const Carrier& carrier_;
        int held_;
        int max_events_, max_steps_;
        std::uint64_t stream_;
    };

    // The fate of lines from one entry through the ray part, by face: the weight that
    // left by
    // each face, ended, absorbed, lost to no entry (an exit that no piece holds), cut.
    struct Fate {
        std::array<Real, MAXF> out{};
        Real ended = 0.0, lost = 0.0, count = 0.0;
        Real total() const {
            Real t = ended + lost;
            for (const Real v : out) {
                t += v;
            }
            return t;
        }
    };

    // One line of an entry followed through the cell's ray part (the builder's walk:
    // every line
    // of every event, the field-law line too), its weight added to `fate` by the face
    // it leaves
    // by; what it does not bring to a face is the cell's absorption (counted as
    // `ended`).
    void walk_line(const RayPart& rays, const EntryLocator& locator, const Line& start,
                   int max_events, Fate* fate) {
        Discard row;
        const Real floor = numerics().walk_cut_weight * largest(start.weight);
        struct Pending {
            Line line;
            int events = 0;
        };
        std::vector<Pending> stack;
        stack.push_back({start, 0});
        while (!stack.empty()) {
            const Pending cur = stack.back();
            stack.pop_back();
            const Answer a = rays.answer(cur.line, row);
            switch (a.kind) {
                case Answer::Kind::PASS: {
                    const int out = locator.find(a.face, a.st, a.direction);
                    if (out < 0) {
                        fate->lost += mean3(a.weight);
                    } else {
                        fate->out[ix(a.face)] += mean3(a.weight);
                    }
                    fate->ended += mean3(cur.line.weight - a.weight);
                    break;
                }
                case Answer::Kind::ENDED:
                case Answer::Kind::EMIT:
                    fate->ended += mean3(cur.line.weight);
                    break;
                case Answer::Kind::EVENT: {
                    Colour total{};
                    for (int i = 0; i <= a.lines; ++i) {
                        const std::uint64_t e = static_cast<std::uint64_t>(cur.events);
                        const std::uint64_t key = mix64(cur.line.key ^ (e << 20) ^ i);
                        const LineDraw d =
                            rays.line(a.handle, i,
                                      {keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_U),
                                       keyed_uniform(key, 0, 0, PURPOSE_DIRECTION_V)});
                        const Colour w = cur.line.weight * d.weight;
                        total = total + w;
                        if (largest(w) <= floor || cur.events + 1 >= max_events) {
                            continue;
                        }
                        Line next;
                        next.start = Line::Start::LEAVE;
                        next.carries = cur.line.carries;
                        next.handle = a.handle;
                        next.origin = d.origin;
                        next.direction = d.direction;
                        next.weight = w;
                        next.key = key;
                        stack.push_back({next, cur.events + 1});
                    }
                    fate->ended += mean3(cur.line.weight - total);
                    break;
                }
            }
        }
    }

    // A point of a piece uniform in its area (the polygons by area, each polygon's fan
    // by
    // area, the point of a triangle by the area-preserving map).
    Vec2 piece_point(const EntryPiece& pc, std::uint64_t stream, std::uint64_t ray) {
        Real total = 0.0;
        for (const Polygon& poly : pc.polygons) {
            total += area(poly);
        }
        Real pick = keyed_uniform(stream, ray, 0, 21) * total;
        for (const Polygon& poly : pc.polygons) {
            const Real ap = area(poly);
            if (pick > ap && &poly != &pc.polygons.back()) {
                pick -= ap;
                continue;
            }
            // Triangles of the fan by area.
            Real fan = 0.0;
            for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                fan += 0.5 * std::abs(cross(poly[i] - poly[0], poly[i + 1] - poly[0]));
            }
            Real t = keyed_uniform(stream, ray, 0, 22) * fan;
            for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                const Real at = 0.5 * std::abs(cross(poly[i] - poly[0],
                    poly[i + 1] - poly[0]));
                if (t > at && i + 2 < poly.size()) {
                    t -= at;
                    continue;
                }
                const Real su = std::sqrt(keyed_uniform(stream, ray, 0, 23));
                const Real v = keyed_uniform(stream, ray, 0, 24);
                return (1.0 - su) * poly[0] + (su * (1.0 - v)) * poly[i] +
                       (su * v) * poly[i + 1];
            }
        }
        return pc.polygons.front().front();
    }

    // The entry's fate by `lines` lines uniform over its piece and its square.
    Fate entry_fate(const UnifiedCell& cell, const CellEntries& entries,
                    const EntryLocator& locator, int in_entry, int lines,
                    int max_events, std::uint64_t stream) {
        const EntryRef ref = entries.in_ref[ix(in_entry)];
        const EntryPiece& pc = entries.pieces[ix(ref.piece)];
        const FaceGeometry& face = cell.geometry.faces[ix(pc.face)];
        const Frame frame = face.frame();
        const int K = cell.geometry.K;
        Fate fate;
        for (int r = 0; r < lines; ++r) {
            const std::uint64_t entry_key = static_cast<std::uint64_t>(in_entry);
            const std::uint64_t ray = mix64(stream ^ entry_key) +
                                      static_cast<std::uint64_t>(r);
            Line line;
            line.start = Line::Start::ENTER;
            line.face = pc.face;
            line.st = piece_point(pc, stream ^ static_cast<std::uint64_t>(in_entry),
                ray);
            line.origin = face.point(line.st);
            const Vec2 s{(ref.square % K + keyed_uniform(stream, ray, 1, 31)) / K,
                         (ref.square / K + keyed_uniform(stream, ray, 1, 32)) / K};
            line.direction = face_square_direction(frame, s, false);
            line.weight = {1.0, 1.0, 1.0};
            line.key = mix64(ray);
            walk_line(cell.rays, locator, line, max_events, &fate);
            fate.count += 1.0;
        }
        for (Real& v : fate.out) {
            v /= static_cast<Real>(lines);
        }
        fate.ended /= static_cast<Real>(lines);
        fate.lost /= static_cast<Real>(lines);
        return fate;
    }

    // The lines of the visited entries: an entry's lines in proportion to its weight
    // (at least
    // `least`), `budget` lines in all, and the variance each gives to a sum of weight
    // times
    // fate (by out-face, the entry's weight squared times p (1 - p) over its lines).
    struct EntryFates {
        std::map<int, Fate> fate;
        std::map<int, long> lines;
    };

    EntryFates fates_by_weight(const UnifiedCell& cell, const CellEntries& entries,
                               const EntryLocator& locator, const std::map<int,
                                   Real>& weight,
                               long budget, int least, int max_events,
                                   std::uint64_t stream) {
        Real total = 0.0;
        for (const auto& [e, w] : weight) {
            total += w;
        }
        std::vector<int> list;
        std::vector<long> count;
        for (const auto& [e, w] : weight) {
            list.push_back(e);
            count.push_back(std::max<long>(least, std::lround(budget * (w / total))));
        }
        std::vector<Fate> fates(list.size());
#pragma omp parallel for schedule(dynamic, 8)
        for (std::size_t i = 0; i < list.size(); ++i) {
            fates[i] = entry_fate(cell, entries, locator, list[i],
                static_cast<int>(count[i]),
                                  max_events, stream);
        }
        EntryFates out;
        for (std::size_t i = 0; i < list.size(); ++i) {
            out.fate[list[i]] = fates[i];
            out.lines[list[i]] = count[i];
        }
        return out;
    }

    // The mean and standard error of the mean of per-batch values.
    struct Batched {
        std::vector<std::vector<Real>> v;  // [batch][dimension]
        Batched(int batches, int dims)
            : v(ix(batches),
                std::vector<Real>(ix(dims), 0.0)) {}
        void add(int batch, int d, Real x) {
            v[ix(batch)][ix(d)] += x;
        }
        Real mean(int d) const {
            Real s = 0.0;
            for (const auto& b : v) {
                s += b[ix(d)];
            }
            return s / static_cast<Real>(v.size());
        }
        Real error(int d) const {
            const Real m = mean(d);
            Real q = 0.0;
            for (const auto& b : v) {
                const Real x = b[ix(d)] - m;
                q += x * x;
            }
            const Real B = static_cast<Real>(v.size());
            return std::sqrt(q / (B - 1.0) / B);
        }
    };

    std::map<std::string, std::string> keys_of(int argc, char** argv,
                                               std::vector<std::string>* positional) {
        std::map<std::string, std::string> keys;
        for (int k = 1; k < argc; ++k) {
            if (std::strncmp(argv[k], "--", 2) == 0) {
                continue;
            }
            const char* eq = std::strchr(argv[k], '=');
            if (eq) {
                keys[std::string(argv[k], ix(eq - argv[k]))] = eq + 1;
            } else {
                positional->push_back(argv[k]);
            }
        }
        return keys;
    }

    // What the model puts through the entries visited: for each mixed visit the column
    // of its
    // entry to every face, from `col` (by in-entry).
    struct Model {
        // [in-face][out-face] the particles' mixed exit, the model's, and its sampling
        // variance.
        std::vector<Real> actual, model, variance;
    };

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    const std::map<std::string, std::string> keys = keys_of(argc, argv, &positional);
    if (positional.size() != 1) {
        std::fprintf(stderr, "usage: %s SCENE [key=value ...]\n", argv[0]);
        return 2;
    }
    const auto key = [&](const char* k, long fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atol(it->second.c_str());
    };
    const int n = static_cast<int>(key("n", 8)), K = static_cast<int>(key("K", 4));
    const int hm = static_cast<int>(key("hm", 8)), q = static_cast<int>(key("q", 4)),
              s = static_cast<int>(key("s", 8));
    const int lp = static_cast<int>(key("lp", 3)), ld = static_cast<int>(key("ld", 6));
    const int batches = static_cast<int>(key("batches", 32));
    const long particles = key("particles", 1 << 20);
    const int lines = static_cast<int>(key("lines", 256));
    const std::uint64_t stream = static_cast<std::uint64_t>(key("stream", 11));
    const int thin_given = static_cast<int>(key("thin", -1));

    const std::shared_ptr<const Scene> scene =
        std::make_shared<const Scene>(load_scene(positional[0]));
    const int events = static_cast<int>(key("events", 0)) > 0
                           ? static_cast<int>(key("events", 0))
                           : walk_cut(largest_albedo(*scene));
    const int steps = static_cast<int>(key("steps",
        0)) > 0 ? static_cast<int>(key("steps", 0))
                                                             : 4 * events;
    UnifiedScene unified = unified_scene(scene, n, K);
    std::vector<UnifiedCell>& cells = unified.cells;

    // The held cell: the one named, else the first with a source of its own.
    int held = static_cast<int>(key("cell", -1));
    for (std::size_t c = 0; held < 0 && c < cells.size(); ++c) {
        if (cells[c].geometry.has_region() && cells[c].source.emit) {
            held = static_cast<int>(c);
        }
    }
    if (held < 0 || ix(held) >= cells.size()) {
        std::fprintf(stderr, "no cell with a source: name one with cell=\n");
        return 2;
    }
    std::printf("scene %s: %zu cells; held cell %d; counts n %d K %d, builder lp %d ld "
                "%d, %d batches x %ld lines, cuts %d events %d steps, %d lines an "
                "entry\n",
                scene->name.c_str(), cells.size(), held, n, K, lp, ld, batches,
                    particles, events,
                steps, lines);

    // The assembly and the builder's operators (the cell's field part as the back end
    // holds it).
    auto t0 = Clock::now();
    AssembledScene assembled = assemble(cells, hm, q, s);
    FieldBuildCounts bc;
    bc.l_p = lp;
    bc.l_d = ld;
    bc.max_events = events;
    bc.stream = stream;
    Operators ops = prepare_operators(cells, assembled, bc);
    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);
    const UnifiedCell& cell = cells[ix(held)];
    const CellEntries& entries = assembled.cell_entries[ix(held)];
    const EntryLocator locator(cell.geometry, entries);
    const int faces = static_cast<int>(cell.geometry.faces.size());
    std::printf("assembled and bound: %.1f s\n",
                std::chrono::duration<Real>(Clock::now() - t0).count());

    // The cell's geometry.
    std::printf("\nTHE CELL: %d faces (cell frame; the placement origin %.4f %.4f "
        "%.4f)\n", faces,
                cell.placement.origin.x, cell.placement.origin.y,
                    cell.placement.origin.z);
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (int f = 0; f < faces; ++f) {
        const FaceGeometry& fg = cell.geometry.faces[ix(f)];
        int pieces = 0;
        Real piece_area = 0.0;
        for (const EntryPiece& pc : entries.pieces) {
            if (pc.face == f) {
                pieces += 1;
                piece_area += pc.area;
            }
        }
        std::printf("  face %d: normal (%+.0f %+.0f %+.0f), |eu| %.4f |ev| %.4f, grid "
                    "%d x %d, %d pieces, area %.5f, blocked %zu\n",
                    f, fg.normal().x, fg.normal().y, fg.normal().z, length(fg.eu),
                        length(fg.ev),
                    fg.grid.nu, fg.grid.nv, pieces, piece_area, fg.blocked.size());
        for (const Vec2& st : fg.polygon) {
            const Vec3 x = fg.point(st);
            lo = {std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
            hi = {std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
        }
    }
    std::printf("  region extent in the cell frame: x %.4f..%.4f, y %.4f..%.4f, z "
                "%.4f..%.4f; %zu in-entries, %zu out-entries\n",
                lo.x, hi.x, lo.y, hi.y, lo.z, hi.z, entries.in_ref.size(),
                    entries.out_ref.size());
    int thin = 0;
    {
        const Real ext[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
        thin = ext[1] <= ext[0] && ext[1] <= ext[2] ? 1 : ext[0] <= ext[2] ? 0 : 2;
        if (thin_given >= 0) {
            thin = thin_given;
        }
    }
    const Real thin_lo = thin == 0 ? lo.x : thin == 1 ? lo.y : lo.z;
    const Real thin_hi = thin == 0 ? hi.x : thin == 1 ? hi.y : hi.z;
    const auto thin_of = [&](Vec3 v) {
        return thin == 0 ? v.x : thin == 1 ? v.y : v.z;
    };
    std::printf("  the thin axis %d (%.4f..%.4f)\n", thin, thin_lo, thin_hi);

    // A field part's columns by face: for every in-entry the weight it sends to each
    // out-face
    // (kept and mixed together).
    const auto columns_by_face = [&](const FieldPart& part) {
        std::vector<std::array<Real, MAXF>> col(entries.in_ref.size());
        for (auto& a : col) {
            a.fill(0.0);
        }
        for (const Block& b : part.blocks) {
            if (b.from.kind != SetKind::IN || b.to.kind != SetKind::OUT) {
                continue;
            }
            const SparseBlock t = triplets_of(b);
            for (std::size_t i = 0; i < t.vals.size(); ++i) {
                const int out_face =
                    entries.pieces[ix(
                                       entries.out_ref[ix(t.rows[i])].piece)]
                        .face;
                col[ix(t.cols[i])][ix(out_face)] +=
                    mean3(t.vals[i]);
            }
        }
        return col;
    };
    const std::vector<std::array<Real, MAXF>> stored =
        columns_by_face(*ops.parts[ix(held)]);

    // The particles.
    t0 = Clock::now();
    std::vector<Real> emitters_power;
    std::vector<int> emitters;
    Real total_power = 0.0;
    for (int c = 0; c < static_cast<int>(cells.size()); ++c) {
        if (!cells[ix(c)].source.emit) {
            continue;
        }
        const Colour p = cells[ix(c)].source.bounds.power;
        const Real w = p.x + p.y + p.z;
        if (w > 0.0) {
            emitters.push_back(c);
            emitters_power.push_back(w);
            total_power += w;
        }
    }
    std::vector<std::vector<Visit>> visits(ix(batches));
    std::vector<std::array<Real, MAXF>> born(ix(batches));
    std::vector<Real> emitted(ix(batches), 0.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < batches; ++b) {
        const std::uint64_t bs = mix64(stream ^ (0x9e3779b97f4a7c15ULL *
                                                 static_cast<std::uint64_t>(b + 1)));
        Walker w(carrier, held, events, steps, bs);
        for (std::size_t e = 0; e < emitters.size(); ++e) {
            const int c = emitters[e];
            const long of = std::max<long>(
                1,
                    std::lround(static_cast<Real>(particles) *
                                (emitters_power[e] / total_power)));
            for (long k = 0; k < of; ++k) {
                const auto jitter = [&](std::uint64_t purpose) {
                    return keyed_uniform(bs, static_cast<std::uint64_t>(c),
                                         static_cast<std::uint64_t>(k), purpose);
                };
                const Line l = cells[ix(c)].source.emit(
                    static_cast<int>(k), static_cast<int>(of),
                    {jitter(PURPOSE_EMITTER_U), jitter(PURPOSE_EMITTER_V)},
                    {jitter(PURPOSE_DIRECTION_U), jitter(PURPOSE_DIRECTION_V)});
                w.follow(c, l,
                         mix64(mix64(bs ^ static_cast<std::uint64_t>(c)) ^
                               static_cast<std::uint64_t>(k)));
            }
        }
        visits[ix(b)] = std::move(w.visits);
        born[ix(b)] = w.born_exit;
        emitted[ix(b)] = w.emitted;
    }
    Real power = 0.0;
    std::size_t visit_count = 0, mixed_count = 0;
    for (int b = 0; b < batches; ++b) {
        power += emitted[ix(b)] / batches;
        visit_count += visits[ix(b)].size();
        for (const Visit& v : visits[ix(b)]) {
            mixed_count += v.mixed ? 1 : 0;
        }
    }
    std::printf("particles: %.1f s; the emitted power %.5e; %zu visits of the cell "
                "(%zu mixed)\n",
                std::chrono::duration<Real>(Clock::now() - t0).count(), power,
                    visit_count,
                mixed_count);

    // (0) The recorder against the tally of the back end (backend/lamp: the same walk
    // written
    // there): the mixed flux across each face of the cell, in and out, and the first
    // exit.
    {
        std::vector<std::vector<int>> blocks;
        for (int f = 0; f < faces; ++f) {
            std::vector<int> in_list, out_list;
            for (int e = 0; e < entries.in_count(); ++e) {
                if (entries.pieces[ix(entries.in_ref[ix(e)].piece)].face == f) {
                    in_list.push_back(assembled.numbering.in_global[ix(held)][ix(e)]);
                }
            }
            for (int e = 0; e < entries.out_count(); ++e) {
                if (entries.pieces[ix(entries.out_ref[ix(e)].piece)].face == f) {
                    out_list.push_back(assembled.numbering.out_global[ix(held)][ix(e)]);
                }
            }
            blocks.push_back(in_list);
            blocks.push_back(out_list);
        }
        TallyCounts tc;
        tc.batches = batches;
        tc.particles = particles;
        tc.max_events = events;
        tc.max_steps = steps;
        tc.stream = stream + 1000;
        const ParticleTally tally = particle_tally(carrier, assembled, tc, blocks);
        std::printf("\n(0) THE RECORDER AGAINST THE BACK END'S TALLY (the mixed flux "
                    "across the cell's faces, x1e-6 of the emitted power, with the "
                    "errors of the batches; the tally's first exit of the cell in the "
                    "last column)\n");
        const Real tally_power = [&] {
            Real t = 0.0;
            for (std::size_t c = 0; c < cells.size(); ++c) {
                const Colour pw = cells[c].source.bounds.power;
                t += (pw.x + pw.y + pw.z) / 3.0;
            }
            return t;
        }();
        for (int f = 0; f < faces; ++f) {
            Batched in_rec(batches, 1), out_rec(batches, 1);
            for (int b = 0; b < batches; ++b) {
                for (const Visit& v : visits[ix(b)]) {
                    if (v.mixed && v.face == f) {
                        in_rec.add(b, 0, v.w);
                    }
                    if (v.mixed) {
                        out_rec.add(b, 0, v.exit_mixed[ix(f)]);
                    }
                }
            }
            const std::size_t bi = ix(2 * f), bo = bi + 1;
            std::printf("  face %d: in  recorder %9.3f+-%6.3f tally %9.3f+-%6.3f | out "
                        "recorder %9.3f+-%6.3f tally %9.3f+-%6.3f | first exit %.3f\n",
                        f, 1e6 * in_rec.mean(0) / power, 1e6 * in_rec.error(0) / power,
                        1e6 * mean3(tally.block_after.mean[bi]) / tally_power,
                        1e6 * mean3(tally.block_after.error[bi]) / tally_power,
                        1e6 * out_rec.mean(0) / power, 1e6 * out_rec.error(0) / power,
                        1e6 * mean3(tally.block_after.mean[bo]) / tally_power,
                        1e6 * mean3(tally.block_after.error[bo]) / tally_power,
                        1e6 * mean3(tally.block_first_exit.mean[bo]) / tally_power);
        }
    }

    // (1) The visits by in-face and fate. Dimensions of a row: the weight in, the exit
    // by
    // each face, ended, event, and the rest (lost to a point no piece holds, cut).
    {
        const int D = faces + 4;  // in, exit[0..faces-1], ended, event, rest
        std::vector<Batched> agg_mixed, agg_kept;
        for (int f = 0; f < faces + 1; ++f) {
            agg_mixed.emplace_back(batches, D);
            agg_kept.emplace_back(batches, D);
        }
        for (int b = 0; b < batches; ++b) {
            for (const Visit& v : visits[ix(b)]) {
                Batched& agg = (v.mixed ? agg_mixed : agg_kept)[ix(v.face)];
                agg.add(b, 0, v.w);
                Real sum = 0.0;
                for (int f = 0; f < faces; ++f) {
                    agg.add(b, 1 + f, v.exit[ix(f)]);
                    sum += v.exit[ix(f)];
                }
                agg.add(b, 1 + faces, v.ended);
                agg.add(b, 2 + faces, v.event);
                agg.add(b, 3 + faces, v.w - sum - v.ended - v.event);
            }
        }
        // The born (the source's own light leaving the cell).
        Batched agg_born(batches, faces);
        for (int b = 0; b < batches; ++b) {
            for (int f = 0; f < faces; ++f) {
                agg_born.add(b, f, born[ix(b)][ix(f)]);
            }
        }
        std::printf("\n(1) THE VISITS (flux as a share of the emitted power x 1e-6; "
                    "mean +- error of the batches)\n");
        std::printf("  born in the cell, by the face left: ");
        for (int f = 0; f < faces; ++f) {
            std::printf(" f%d %.1f+-%.1f", f, 1e6 * agg_born.mean(f) / power,
                        1e6 * agg_born.error(f) / power);
        }
        std::printf("\n");
        for (int pass = 0; pass < 2; ++pass) {
            const std::vector<Batched>& agg = pass == 0 ? agg_mixed : agg_kept;
            std::printf("  %s entering light, by in-face -> where it went:\n",
                        pass == 0 ? "MIXED" : "UNMIXED");
            for (int f = 0; f < faces; ++f) {
                const Batched& a = agg[ix(f)];
                if (a.mean(0) == 0.0) {
                    continue;
                }
                std::printf("    in f%d  in %9.2f+-%5.2f |", f, 1e6 * a.mean(0) / power,
                            1e6 * a.error(0) / power);
                for (int o = 0; o < faces; ++o) {
                    std::printf(" out f%d %8.3f+-%6.3f", o, 1e6 * a.mean(1 + o) / power,
                                1e6 * a.error(1 + o) / power);
                }
                std::printf(" | ended %.2f event %.2f rest %.3f\n",
                            1e6 * a.mean(1 + faces) / power,
                                1e6 * a.mean(2 + faces) / power,
                            1e6 * a.mean(3 + faces) / power);
            }
        }
    }

    // The entries the mixed visits fall in (as the tally's in-flux finds them): their
    // weight (a
    // batch's mean), and the fate of each by lines of the ray part (in proportion to
    // its weight).
    std::map<int, Real> entry_weight;
    for (int b = 0; b < batches; ++b) {
        for (const Visit& v : visits[ix(b)]) {
            if (v.mixed) {
                const int e = locator.find(v.face, v.st, v.dir);
                if (e >= 0) {
                    entry_weight[e] += v.w / batches;
                }
            }
        }
    }
    const long budget = key("budget", 20000000);
    const EntryFates fates = fates_by_weight(cell, entries, locator, entry_weight,
        budget, lines,
                                             events, stream + 5);
    const std::map<int, Fate>& by_lines = fates.fate;
    std::printf("\n%zu entries visited by mixed light; lines of the ray part in "
                "proportion to the weight: %ld in all, at least %d an entry\n",
                entry_weight.size(), budget, lines);

    // (2) By pair (in-face, out-face), the mixed visits: the particles' exit, the
    // stored field
    // part's, and the lines' (with the lines' sampling error, from the entries'
    // binomial
    // spread).
    {
        const int P = faces * faces;
        Batched actual(batches, P), stored_m(batches, P), lines_m(batches, P),
            lost_a(batches, 1);
        std::vector<Real> line_var(ix(P), 0.0);
        for (const auto& [e, w] : entry_weight) {
            const int f = entries.pieces[ix(
                                             entries.in_ref[ix(e)].piece)]
                              .face;
            for (int o = 0; o < faces; ++o) {
                const Real p = by_lines.at(e).out[ix(o)];
                line_var[ix(f * faces + o)] +=
                    w * w * p * (1.0 - p) / static_cast<Real>(fates.lines.at(e));
            }
        }
        Real unlocated = 0.0;
        for (int b = 0; b < batches; ++b) {
            for (const Visit& v : visits[ix(b)]) {
                if (!v.mixed) {
                    continue;
                }
                const int e = locator.find(v.face, v.st, v.dir);
                if (e < 0) {
                    unlocated += v.w;
                    continue;
                }
                for (int o = 0; o < faces; ++o) {
                    actual.add(b, v.face * faces + o, v.exit_mixed[ix(o)]);
                    stored_m.add(b, v.face * faces + o,
                                 v.w * stored[ix(e)][ix(o)]);
                    const Fate& fate = by_lines.at(e);
                    lines_m.add(b, v.face * faces + o,
                                v.w * fate.out[ix(o)]);
                }
            }
        }
        std::printf("\n(2) THE MIXED LIGHT BY PAIRS (in-face -> out-face), x 1e-6 of "
                    "the emitted power: particles | stored field part | the same by "
                    "lines of the ray part (its error from the lines) | model - "
                    "particles in errors of the particles' difference\n");
        std::vector<Real> tot_a(ix(faces), 0.0),
            tot_s(ix(faces), 0.0),
            tot_l(ix(faces), 0.0);
        for (int f = 0; f < faces; ++f) {
            for (int o = 0; o < faces; ++o) {
                const int d = f * faces + o;
                if (actual.mean(d) == 0.0 && stored_m.mean(d) == 0.0
                    && lines_m.mean(d) == 0.0) {
                    continue;
                }
                // The difference's error by batches (a visit's difference is one
                // number).
                Batched diff_s(batches, 1), diff_l(batches, 1);
                for (int b = 0; b < batches; ++b) {
                    diff_s.add(b, 0, stored_m.v[ix(b)][ix(d)] -
                                         actual.v[ix(b)][ix(d)]);
                    diff_l.add(b, 0, lines_m.v[ix(b)][ix(d)] -
                                         actual.v[ix(b)][ix(d)]);
                }
                const Real es = diff_s.error(0), el = diff_l.error(0);
                std::printf("    f%d -> f%d: particles %10.3f+-%7.3f | stored %10.3f "
                            "(%+.3f%% of particles, %+.1f errors) | lines "
                            "%10.3f+-%6.3f (%+.3f%%, %+.1f errors)\n",
                            f, o, 1e6 * actual.mean(d) / power,
                                1e6 * actual.error(d) / power,
                            1e6 * stored_m.mean(d) / power,
                            100.0 * (stored_m.mean(d) - actual.mean(d)) /
                                std::max<Real>(1e-300, actual.mean(d)),
                            (stored_m.mean(d) - actual.mean(d)) / std::max<Real>(1e-300,
                                es),
                            1e6 * lines_m.mean(d) / power,
                            1e6 * std::sqrt(line_var[ix(d)]) / power,
                            100.0 * (lines_m.mean(d) - actual.mean(d)) /
                                std::max<Real>(1e-300, actual.mean(d)),
                            (lines_m.mean(d) - actual.mean(d)) / std::max<Real>(1e-300,
                                el));
                tot_a[ix(o)] += actual.mean(d);
                tot_s[ix(o)] += stored_m.mean(d);
                tot_l[ix(o)] += lines_m.mean(d);
            }
        }
        std::printf("  by out-face, all in-faces (the row (b) of solve_truth, without "
                    "the first exit):\n");
        for (int o = 0; o < faces; ++o) {
            Batched diff_s(batches, 1);
            for (int b = 0; b < batches; ++b) {
                Real a = 0.0, m = 0.0;
                for (int f = 0; f < faces; ++f) {
                    a += actual.v[ix(b)][ix(f * faces + o)];
                    m += stored_m.v[ix(b)][ix(f * faces + o)];
                }
                diff_s.add(b, 0, m - a);
            }
            if (tot_a[ix(o)] == 0.0 && tot_s[ix(o)] == 0.0) {
                continue;
            }
            std::printf("    out f%d: particles %10.3f stored %10.3f (%+.3f%%, %+.1f "
                        "errors) lines %10.3f (%+.3f%%)\n",
                        o, 1e6 * tot_a[ix(o)] / power,
                        1e6 * tot_s[ix(o)] / power,
                        100.0 * (tot_s[ix(o)] - tot_a[ix(o)]) /
                            std::max<Real>(1e-300, tot_a[ix(o)]),
                        (tot_s[ix(o)] - tot_a[ix(o)]) /
                            std::max<Real>(1e-300, diff_s.error(0)),
                        1e6 * tot_l[ix(o)] / power,
                        100.0 * (tot_l[ix(o)] - tot_a[ix(o)]) /
                            std::max<Real>(1e-300, tot_a[ix(o)]));
        }
        std::printf("  mixed weight on no entry: %.3e\n", unlocated / batches / power);
    }

    // (3) The thin faces: the mixed visits of each side face by the position across the
    // thin
    // extent (10 strata of the extent) and by the direction's part along the thin axis.
    // The
    // entry's average takes every stratum by its share of the area (a tenth) and the
    // direction
    // square uniformly; what the particles hold is printed beside it, and the share of
    // each
    // stratum's light that went out by each face.
    {
        constexpr int S = 10;
        std::printf("\n(3) THE THIN FACES, mixed light, by position across the thin "
                    "extent (%d strata, from %.4f to %.4f): share of the face's mixed "
                    "flux (the entries' uniform share is %.3f) | the share of that "
                    "stratum's weight that left by each face\n",
                    S, thin_lo, thin_hi, 1.0 / S);
        for (int f = 0; f < faces; ++f) {
            const Vec3 nrm = cell.geometry.faces[ix(f)].normal();
            if (std::abs(thin_of(nrm)) > 0.5) {
                continue;  // a face across the thin axis
            }
            Batched in(batches, S);
            std::vector<Batched> out;
            for (int o = 0; o < faces; ++o) {
                out.emplace_back(batches, S);
            }
            Real down = 0.0, total = 0.0, below = 0.0, sum_slope = 0.0;
            // The joint of the side of the quad's plane (the middle of the thin extent)
            // and
            // the direction's thin sign: [below/above][toward -thin/+thin].
            Real joint[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
            Real joint_exit[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
            for (int b = 0; b < batches; ++b) {
                for (const Visit& v : visits[ix(b)]) {
                    if (!v.mixed || v.face != f) {
                        continue;
                    }
                    const Real x = thin_of(cell.geometry.faces[ix(f)].point(v.st));
                    const int sidx = std::clamp(
                        static_cast<int>((x - thin_lo) / (thin_hi - thin_lo) * S), 0,
                            S - 1);
                    in.add(b, sidx, v.w);
                    for (int o = 0; o < faces; ++o) {
                        out[ix(o)].add(b, sidx, v.exit_mixed[ix(o)]);
                    }
                    total += v.w;
                    down += thin_of(v.dir) < 0.0 ? v.w : 0.0;
                    below += sidx < S / 2 ? v.w : 0.0;
                    sum_slope += v.w * thin_of(v.dir);
                    {
                        const int pos = x > 0.5 * (thin_lo + thin_hi) ? 1 : 0;
                        const int dr = thin_of(v.dir) > 0.0 ? 1 : 0;
                        joint[pos][dr] += v.w;
                        // the weight that left by a face across the thin axis (top or
                        // bottom)
                        for (int o = 0; o < faces; ++o) {
                            const Vec3 nrm_o = cell.geometry.faces[ix(o)].normal();
                            if (std::abs(thin_of(nrm_o)) > 0.5) {
                                joint_exit[pos][dr] += v.exit_mixed[ix(o)];
                            }
                        }
                    }
                }
            }
            if (total == 0.0) {
                continue;
            }
            Real flux = 0.0;
            for (int i = 0; i < S; ++i) {
                flux += in.mean(i);
            }
            std::printf("  face %d (normal %+.0f %+.0f %+.0f): mixed flux %.2f x1e-6; "
                        "below the middle %.3f; direction going toward -thin %.3f; "
                        "flux-weighted mean thin part of the direction %+.4f\n",
                        f, nrm.x, nrm.y, nrm.z, 1e6 * flux / power, below / total,
                            down / total,
                        sum_slope / total);
            std::printf("    joint of (side of the middle, direction) as shares of the "
                        "face's mixed flux [below,-thin] %.3f [below,+thin] %.3f "
                        "[above,-thin] %.3f [above,+thin] %.3f; independent product "
                        "would be %.3f %.3f %.3f %.3f; the share of each that left "
                        "across the thin axis: %.3f %.3f %.3f %.3f\n",
                        joint[0][0] / total, joint[0][1] / total, joint[1][0] / total,
                        joint[1][1] / total,
                        (joint[0][0] + joint[0][1]) *
                            (joint[0][0] + joint[1][0]) / total / total,
                        (joint[0][0] + joint[0][1]) *
                            (joint[0][1] + joint[1][1]) / total / total,
                        (joint[1][0] + joint[1][1]) *
                            (joint[0][0] + joint[1][0]) / total / total,
                        (joint[1][0] + joint[1][1]) *
                            (joint[0][1] + joint[1][1]) / total / total,
                        joint_exit[0][0] / std::max<Real>(1e-300, joint[0][0]),
                        joint_exit[0][1] / std::max<Real>(1e-300, joint[0][1]),
                        joint_exit[1][0] / std::max<Real>(1e-300, joint[1][0]),
                        joint_exit[1][1] / std::max<Real>(1e-300, joint[1][1]));
            for (int i = 0; i < S; ++i) {
                std::printf("    stratum %d: share %.3f+-%.3f |", i, in.mean(i) / flux,
                            in.error(i) / flux);
                for (int o = 0; o < faces; ++o) {
                    if (out[ix(o)].mean(i) > 0.0) {
                        std::printf(" f%d %.4f", o, out[ix(o)].mean(i) / in.mean(i));
                    }
                }
                std::printf("\n");
            }
        }
    }

    // (3b) Inside the direction squares next to the horizon of a thin face: the entry's
    // average
    // takes the flux uniform in a square; here the mixed flux of the squares on each
    // side of
    // the thin axis's zero (the squares whose coordinate along the thin axis is K/2 - 1
    // and
    // K/2), cut into 8 equal strata of that coordinate counted from the zero (the zero
    // is
    // the thin part of the direction 0), as a share of the square's flux (uniform:
    // 0.125).
    {
        std::printf("\n(3b) THE DIRECTION SQUARES NEXT TO THE HORIZON (K = %d), mixed "
                    "flux, the share of each of 8 strata of the thin coordinate "
                    "counted from the horizon (uniform 0.125), then the share of the "
                    "face's mixed flux the two squares hold and of its out-flux to the "
                    "face across the thin axis\n",
                        cell.geometry.K);
        const int Kc = cell.geometry.K;
        for (int f = 0; f < faces; ++f) {
            const FaceGeometry& fg = cell.geometry.faces[ix(f)];
            if (std::abs(thin_of(fg.normal())) > 0.5) {
                continue;
            }
            const Frame fr = fg.frame();
            const bool thin_is_u = length(fg.eu) < length(fg.ev);
            for (int side = 0; side < 2; ++side) {
                const int kt = side == 0 ? Kc / 2 - 1 : Kc / 2;
                Batched strata(batches, 8), all(batches, 1), held_sq(batches, 1),
                    exit_down(batches, 2);
                for (int b = 0; b < batches; ++b) {
                    for (const Visit& v : visits[ix(b)]) {
                        if (!v.mixed || v.face != f) {
                            continue;
                        }
                        all.add(b, 0, v.w);
                        const Vec2 sq = disc_to_square({dot(v.dir, fr.t1), dot(v.dir,
                            fr.t2)});
                        const Real c = thin_is_u ? sq.x : sq.y;
                        if (interval_of(c, Kc) != kt) {
                            continue;
                        }
                        held_sq.add(b, 0, v.w);
                        // counted from the horizon: the square's edge nearest the
                        // coordinate 1/2
                        const Real frac = c * Kc - kt;
                        const Real from_horizon = side == 0 ? 1.0 - frac : frac;
                        strata.add(b, std::clamp(static_cast<int>(from_horizon * 8), 0,
                            7), v.w);
                        exit_down.add(b, 0, v.w * thin_of(v.dir));
                    }
                }
                if (held_sq.mean(0) == 0.0) {
                    continue;
                }
                std::printf("  face %d, squares at thin coordinate %d (mean thin part "
                            "of the direction %+.3f): hold %.3f of the face's mixed "
                            "flux; strata:",
                            f, kt, exit_down.mean(0) / held_sq.mean(0),
                            held_sq.mean(0) / all.mean(0));
                for (int i = 0; i < 8; ++i) {
                    std::printf(" %.3f", strata.mean(i) / held_sq.mean(0));
                }
                std::printf("\n");
            }
        }
    }

    // (4) The bins changed, the cell alone: each mixed visit binned in the entries of
    // the cell made at (n, K) and put through the lines of the visited entries. The
    // model's out-flux by face against the particles' (the same particles).
    {
        std::vector<std::pair<int, int>> study;
        const auto it = keys.find("study");
        const std::string text =
            it == keys.end() ? "8:4,16:4,8:8,32:4,64:4,64:16,64:32" : it->second;
        std::size_t pos = 0;
        while (pos < text.size()) {
            const std::size_t comma = text.find(',', pos);
            int a = 0, c = 0;
            const std::size_t span =
                comma == std::string::npos ? std::string::npos : comma - pos;
            std::sscanf(text.substr(pos, span).c_str(), "%d:%d", &a, &c);
            study.push_back({a, c});
            pos = comma == std::string::npos ? text.size() : comma + 1;
        }
        std::printf("\n(4) THE CELL ALONE AT OTHER BINS: out-flux by face of the mixed "
                    "light, the model (the visits binned in that cell's entries, the "
                    "lines of each visited entry in proportion to its weight, at least "
                    "%d) against the particles' (x 1e-6 of the emitted power; "
                    "deviation of the model in %% of the particles, and in errors of "
                    "the difference)\n",
                    lines);
        std::vector<Real> actual(ix(faces), 0.0);
        for (const auto& bv : visits) {
            for (const Visit& v : bv) {
                if (v.mixed) {
                    for (int o = 0; o < faces; ++o) {
                        actual[ix(o)] += v.exit_mixed[ix(o)];
                    }
                }
            }
        }
        for (const auto& [sn, sK] : study) {
            std::vector<CellCounts> counts(cells.size());
            counts[ix(held)] = {sn, sK};
            UnifiedScene other = unified_scene(scene, n, K, counts);
            std::vector<UnifiedCell> alone;
            alone.push_back(other.cells[ix(held)]);
            AssembledScene as = assemble(alone, hm, q, s);
            const CellEntries& ent = as.cell_entries[0];
            const EntryLocator loc(alone[0].geometry, ent);
            std::map<int, Real> weight;
            for (const auto& bv : visits) {
                for (const Visit& v : bv) {
                    if (v.mixed) {
                        const int e = loc.find(v.face, v.st, v.dir);
                        if (e >= 0) {
                            weight[e] += v.w / batches;
                        }
                    }
                }
            }
            const EntryFates ef = fates_by_weight(alone[0], ent, loc, weight, budget,
                lines,
                                                  events, stream + 9);
            // The cell's own field part (the builder at lp, ld) where it is cheap
            // enough: the
            // model is then the table itself; else the lines of the visited entries.
            const bool built = ent.in_count() <= key("builder_limit", 400000);
            std::vector<std::array<Real, MAXF>> bcol;
            if (built) {
                FieldBuildCounts c3 = bc;
                c3.stream = stream + 4000;
                const BuiltFieldPart bp = build_field_part(alone[0], ent, c3);
                bcol.assign(ix(ent.in_count()), {});
                for (const Block& blk : bp.part.blocks) {
                    const SparseBlock t = triplets_of(blk);
                    for (std::size_t i = 0; i < t.vals.size(); ++i) {
                        const int of = ent.pieces[ix(
                                                      ent.out_ref[ix(t.rows[i])].piece)]
                                           .face;
                        bcol[ix(t.cols[i])][ix(of)] += mean3(t.vals[i]);
                    }
                }
            }
            Batched model(batches, faces), diff(batches, faces);
            std::vector<Real> var(ix(faces), 0.0);
            for (const auto& [e, w] : weight) {
                for (int o = 0; o < faces; ++o) {
                    const Real p = ef.fate.at(e).out[ix(o)];
                    const Real binomial =
                        w * w * p * (1.0 - p) / static_cast<Real>(ef.lines.at(e));
                    var[ix(o)] += built ? 0.0 : binomial;
                }
            }
            for (int b = 0; b < batches; ++b) {
                for (const Visit& v : visits[ix(b)]) {
                    if (!v.mixed) {
                        continue;
                    }
                    const int e = loc.find(v.face, v.st, v.dir);
                    if (e < 0) {
                        continue;
                    }
                    const Fate& fate = ef.fate.at(e);
                    for (int o = 0; o < faces; ++o) {
                        const Real p = built ? bcol[ix(e)][ix(o)]
                                             : fate.out[ix(o)];
                        model.add(b, o, v.w * p);
                        diff.add(b, o, v.w * p - v.exit_mixed[ix(o)]);
                    }
                }
            }
            std::printf("  n %3d K %2d %s (%zu pieces, %zu entries visited):", sn, sK,
                        built ? "table" : "lines", ent.pieces.size(), weight.size());
            for (int o = 0; o < faces; ++o) {
                if (actual[ix(o)] == 0.0 && model.mean(o) == 0.0) {
                    continue;
                }
                const Real a = actual[ix(o)] / batches;
                std::printf(" | f%d: particles %.3f model %.3f (%+.2f%%, %+.1f err)", o,
                            1e6 * a / power, 1e6 * model.mean(o) / power,
                            100.0 * (model.mean(o) - a) / std::max<Real>(1e-300, a),
                            (model.mean(o) - a) /
                                std::max<Real>(1e-300,
                                               std::sqrt(diff.error(o) * diff.error(o) +
                                                         var[ix(o)])));
            }
            std::printf("\n");
        }
    }

    // (5) The builder again: the cell's field part built with other streams and at more
    // lines
    // an entry, its out-flux by face on the mixed visits (the table's own sampling
    // noise, and
    // whether it moves toward the lines' value as its count grows).
    {
        const int R = static_cast<int>(key("rebuild", 3));
        std::printf("\n(5) THE BUILDER'S OWN SCATTER: the stored field part rebuilt "
                    "(x1e-6 of the emitted power: the mixed light's out-flux by face; "
                    "the lines of (2) as the reference)\n");
        const auto totals = [&](const std::vector<std::array<Real, MAXF>>& col) {
            std::vector<Real> t(ix(faces), 0.0);
            for (int b = 0; b < batches; ++b) {
                for (const Visit& v : visits[ix(b)]) {
                    if (!v.mixed) {
                        continue;
                    }
                    const int e = locator.find(v.face, v.st, v.dir);
                    if (e < 0) {
                        continue;
                    }
                    for (int o = 0; o < faces; ++o) {
                        t[ix(o)] +=
                            v.w * col[ix(e)][ix(o)] / batches;
                    }
                }
            }
            return t;
        };
        std::vector<Real> ref(ix(faces), 0.0), act(ix(faces), 0.0);
        for (int b = 0; b < batches; ++b) {
            for (const Visit& v : visits[ix(b)]) {
                if (!v.mixed) {
                    continue;
                }
                const int e = locator.find(v.face, v.st, v.dir);
                if (e < 0) {
                    continue;
                }
                for (int o = 0; o < faces; ++o) {
                    act[ix(o)] += v.exit_mixed[ix(o)] / batches;
                    ref[ix(o)] +=
                        v.w * by_lines.at(e).out[ix(o)] / batches;
                }
            }
        }
        std::printf("  %-26s", "particles");
        for (int o = 0; o < faces; ++o) {
            std::printf(" f%d %8.2f", o, 1e6 * act[ix(o)] / power);
        }
        std::printf("\n  %-26s", "lines of the ray part");
        for (int o = 0; o < faces; ++o) {
            std::printf(" f%d %8.2f", o, 1e6 * ref[ix(o)] / power);
        }
        std::printf("\n");
        const int plan[][3] = {{lp, ld, 0}, {lp, ld, 1}, {lp, ld, 2}, {2 * lp, 2 * ld,
            3},
                               {4 * lp, 2 * ld, 4}};
        for (int i = 0; i < R + 2 && i < 5; ++i) {
            FieldBuildCounts c2 = bc;
            c2.l_p = plan[i][0];
            c2.l_d = plan[i][1];
            c2.stream = stream + 1000 * (1 + plan[i][2]);
            const BuiltFieldPart built = build_field_part(cell, entries, c2);
            const std::vector<Real> t = totals(columns_by_face(built.part));
            char label[64];
            std::snprintf(label, sizeof label, "builder lp %d ld %d (stream +%d)",
                c2.l_p, c2.l_d,
                          1000 * (1 + plan[i][2]));
            std::printf("  %-26s", label);
            for (int o = 0; o < faces; ++o) {
                std::printf(" f%d %8.2f", o, 1e6 * t[ix(o)] / power);
            }
            std::printf("\n");
        }
    }

    // (7) The table against the lines on EVERY entry of one face (no visit, no weight):
    // for the
    // in-face `cmp_face` the builder rebuilt at lp 12, ld 12 against `cmp_lines` lines
    // of the
    // ray part an entry; per out-face the sum over the entries of the difference
    // (builder less
    // lines), its error, and the same by the entry's square.
    if (key("compare", 0) > 0) {
        const int face = static_cast<int>(key("cmp_face", 0));
        const int cmp_lines = static_cast<int>(key("cmp_lines", 4096));
        FieldBuildCounts c2 = bc;
        c2.l_p = 12;
        c2.l_d = 12;
        c2.stream = stream + 8000;
        const BuiltFieldPart big = build_field_part(cell, entries, c2);
        const std::vector<std::array<Real, MAXF>> big_col = columns_by_face(big.part);
        std::vector<int> list;
        for (int e = 0; e < entries.in_count(); ++e) {
            if (entries.pieces[ix(entries.in_ref[ix(e)].piece)].face == face) {
                list.push_back(e);
            }
        }
        std::vector<Fate> fates(list.size());
#pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t i = 0; i < list.size(); ++i) {
            fates[i] = entry_fate(cell, entries, locator, list[i], cmp_lines, events,
                stream + 99);
        }
        const int Kc = cell.geometry.K;
        std::printf("\n(7) EVERY ENTRY OF FACE %d (%zu entries), builder lp 12 ld 12 "
                    "less %d lines, mean over the entries (x1e-3) of the column's "
                    "share to each face, +- its error; "
                    "then by square\n", face, list.size(), cmp_lines);
        for (int o = 0; o < faces; ++o) {
            Real sum = 0.0, var = 0.0, mean_b = 0.0;
            for (std::size_t i = 0; i < list.size(); ++i) {
                const Real b = big_col[ix(list[i])][ix(o)];
                const Real m = fates[i].out[ix(o)];
                sum += b - m;
                mean_b += b;
                var += m * (1.0 - m) / cmp_lines + b * (1.0 - b) / (144.0 * 64.0);
            }
            if (mean_b == 0.0) {
                continue;
            }
            std::printf("  out f%d: builder mean %.4f, builder - lines %+.3f +- %.3f "
                "(x1e-3)\n", o,
                        mean_b / list.size(), 1e3 * sum / list.size(),
                        1e3 * std::sqrt(var) / list.size());
        }
        for (int k = 0; k < Kc * Kc; ++k) {
            std::printf("  square (%d %d):", k % Kc, k / Kc);
            for (int o = 0; o < faces; ++o) {
                Real sum = 0.0, var = 0.0, mean_b = 0.0;
                int count = 0;
                for (std::size_t i = 0; i < list.size(); ++i) {
                    if (entries.in_ref[ix(list[i])].square != k) {
                        continue;
                    }
                    const Real b = big_col[ix(list[i])][ix(o)];
                    const Real m = fates[i].out[ix(o)];
                    sum += b - m;
                    mean_b += b;
                    var += m * (1.0 - m) / cmp_lines + b * (1.0 - b) / (144.0 * 64.0);
                    ++count;
                }
                if (mean_b == 0.0 || count == 0) {
                    continue;
                }
                std::printf(" f%d b %.4f d %+.1f+-%.1f", o, mean_b / count,
                    1e3 * sum / count,
                            1e3 * std::sqrt(var) / count);
            }
            std::printf("\n");
        }
    }

    return 0;
}
