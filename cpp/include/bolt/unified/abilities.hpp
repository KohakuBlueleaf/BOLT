// The abilities of a unified cell (docs/implementation.md 5.1): a flag exists only
// where a short cut across the cell's boundary equals the general path. Every stage
// that uses a short cut has an identity that it equals the general path and runs the
// general path where the flag is absent. A flag with data says its data's form here;
// the data is valid when the flag is set.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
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
        // Some events are CERTIFIED DIFFUSE SURFACE POINTS: `Abilities::diffuse_point` says, by an
        // event's handle, that the event is one opaque Lambert surface by the field and nothing else
        // (the stronger form of ANALYTIC_KERNEL, for a read-out that computes the incident integral once
        // at surface points and interpolates it among the points of one surface). Without the flag a stage
        // never asks; an event the callback answers with nothing carries no promise.
        DIFFUSE_SURFACE_POINT,
        // All met sides of the lent triangles are opaque, purely diffuse by the
        // field with the side's normal and constant albedo per triangle. Their
        // reflected radiance is direction independent; a RADIANCE row on that
        // side reads reflection alone. Surface emission remains separate, even
        // if the side also reflects. No medium or other scattering support.
        // This certifies the response law, NOT spatially constant illumination.
        DIFFUSE_SUPPORT,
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

    // The certificate of a diffuse surface point (Ability::DIFFUSE_SURFACE_POINT). The vectors are unit
    // vectors of the cell's frame toward the side met. THE GUARANTEE: at a certified event the field law's
    // TRUE sampling measure is
    //     reflectance / pi x max(0, law_normal . omega) x 1[geometric_normal . omega > 0] dOmega,
    // NOT renormalised after the cut, the same for every direction the event is seen from on that side
    // (here the two normals are one vector: a certificate is given only where they are); where
    // `RayPart::density` is known its value is that; and the event's answer has `lines == 0`, no `value`
    // and `segment_row_items == 0`. What the event reads is `reflectance / pi x E`, E the integral of the
    // arriving radiance against that measure's angular part; E is the field law's incident term only
    // (emission, direct connections and maps are the read's own and are not in it). `reflectance` is the
    // dimensionless albedo rho (pi belongs to the kernel), a channel may be 0: the reader multiplies by the
    // query point's own albedo once and never divides. `surface` (>= 0) numbers the connected surface the
    // point is on (one side, one material, connected through the edges of its fragments): unique in the
    // cell and valid while the cell's build is, never a patch index; `side` is the Visibility record's
    // (+1 front, -1 back); `point` is the event's point.
    struct DiffuseSurfacePoint {
        int surface = -1;
        int side = 1;
        Vec3 point{};
        Vec3 geometric_normal{};
        Vec3 law_normal{};
        Colour reflectance{};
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
        // DIFFUSE_SURFACE_POINT: the certificate of the event of this handle, or nothing where the cell
        // gives none (never inferred by the asker from `density`, from `lines == 0` or from the normals).
        std::function<std::optional<DiffuseSurfacePoint>(const Handle&)> diffuse_point;

        // DIFFUSE_SUPPORT only, indexed in the public triangles array.
        std::vector<Colour> diffuse_albedo;

        bool has(Ability a) const { return (flags >> static_cast<unsigned>(a)) & 1u; }
        void set(Ability a) { flags |= 1u << static_cast<unsigned>(a); }
    };

}  // namespace bolt
