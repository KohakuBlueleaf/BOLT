// The abilities of a unified cell (docs/implementation.md 5.1): a flag exists only
// where a short cut across the cell's boundary equals the general path. Every stage
// that uses a short cut has an identity that it equals the general path and runs the
// general path where the flag is absent. A flag with data says its data's form here;
// the data is valid when the flag is set.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "bolt/unified/ray_part.hpp"

namespace bolt {

    enum class Ability {
        // The content is triangles, lent with their pose.
        LENDS_TRIANGLES,
        // The source has an analytic description (flat polygons of uniform radiance).
        ANALYTIC_SOURCE,
        // The response at an event has an analytic description.
        ANALYTIC_KERNEL,
        // The cell is empty: its operator is geometry alone (the table of section 4).
        EMPTY,
        // Private unknowns stay in the solve.
        PRIVATE_UNKNOWNS,
        // The source has a field part.
        SOURCE_FIELD,
        // The cell is a source only.
        SOURCE_ONLY,
        // A line the cell does not meet leaves its region as it entered: its weight and
        // direction unchanged, nothing taken off it, no crossing but its two faces (a pass
        // that is the identity where the cell is not met). A stage may then cross the cell
        // without asking it (the pencil's map across cells that lend); without the flag the
        // cell is a MEETING AT ITS FACE and answers the line itself.
        PASSES_UNCHANGED,
        // Some pieces of the content are PERFECT FLAT MIRRORS (a plane, one reflected line with
        // no spread and the weight of its reflectance): `Abilities::mirrors` lists them. A stage
        // that carries a regular pencil of lines may then lay what the mirror reflects by the
        // IMAGE pencil (the pencil's image across the plane is a regular pencil too) instead of
        // by the reflected lines one by one; without the flag the cell answers every line.
        FLAT_MIRRORS,
    };

    // A triangle lent for visibility, in the cell's frame.
    struct LentTriangle {
        std::array<Vec3, 3> p;
        // Met from both sides (else only from the side its counter-clockwise normal
        // looks out of).
        bool two_sided = false;
        // The cell's key of it (the key of a Visibility record).
        std::uint64_t key = 0;
        // A PARTLY COVERED surface (docs/implementation.md 13.5): a line that crosses it goes on
        // straight with the share 1 - cover, so the visibility along a segment is the product of
        // (1 - cover) over the surfaces it crosses. `cover` is the constant coverage (1: opaque); a
        // surface whose coverage is not one constant over the triangle (an alpha-tested one, a
        // textured alpha, one that does not pass straight) has `cover_varies`: a map cannot decide
        // it and the one line of the general path does.
        Real cover = 1.0;
        bool cover_varies = false;
    };

    // A perfect flat mirror piece (the cell's frame): the triangle, the weight (a channel
    // each) the reflected line carries, and the cell's key of it (the key of a Visibility
    // record).
    struct FlatMirror {
        std::array<Vec3, 3> p;
        Colour reflectance{};
        std::uint64_t key = 0;
    };

    // An emitter described: a flat polygon of uniform radiance (the cell's frame).
    struct AnalyticEmitter {
        // Its vertices, counter-clockwise about `normal`.
        std::vector<Vec3> vertices;
        Vec3 normal{};
        // The radiance it emits toward the side its normal looks to.
        Colour radiance{};
    };

    struct Abilities {
        // The set flags, one bit an Ability.
        std::uint32_t flags = 0;
        // LENDS_TRIANGLES: the triangles.
        std::vector<LentTriangle> triangles;
        // FLAT_MIRRORS: the perfect flat mirror pieces.
        std::vector<FlatMirror> mirrors;
        // ANALYTIC_SOURCE: the emitters (their number is Source::analytic_count).
        std::vector<AnalyticEmitter> emitters;
        // ANALYTIC_KERNEL: the response at an event is a Lambert law of this albedo (a
        // channel each), by the event's handle.
        std::function<Colour(const Handle&)> albedo;

        bool has(Ability a) const { return (flags >> static_cast<unsigned>(a)) & 1u; }
        void set(Ability a) { flags |= 1u << static_cast<unsigned>(a); }
    };

}  // namespace bolt
