// The response of a surface point as the triangle kind's own law gives it (private to
// frontend/formula): a measure over the leaving directions made of BRANCHES, a finite set of
// weighted lines whose direction does not depend on the law's numbers (a mirror's reflection, a
// smooth interface's two lines, the straight pass of a hole or of a blended surface), and a part
// WITH A DENSITY (a diffuse term, a rough lobe, scattering through a frosted interface), whose
// lines are drawn by the law's numbers. This is the decomposition of the measure itself: a
// line of the event is a branch when two different numbers give it the same direction.
#pragma once

#include <vector>

#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace detail {

        struct LawLine {
            Vec3 direction{};
            Colour weight{};
        };

        struct LawSplit {
            // The indices (of the ray part's `line`) of the branches, and of the density part
            // (which always holds the field-law line, the index `lines`).
            std::vector<int> branches, density;
        };

        // The split of the event with `lines` ray lines. `drawn`, when given, takes the number
        // of the law's lines drawn (calls of the ray part's `line`) added to it.
        LawSplit split_law(const RayPart& rays, const Handle& handle, int lines,
                           long* drawn = nullptr);

        // The density lines of the split BY SCALE (formulation 9.1): the bits (by the line's
        // index) of those whose lobe is NARROWER than a direction square, in PROJECTED solid angle
        // (the square's own measure is pi / K^2): Omega c < pi / K^2, with Omega the reciprocal of
        // the MEAN density over the regular lattice x lattice of the line's numbers (the draws are
        // distributed by the density, so the mean density is the integral of its square: the solid
        // angle the lobe's mass spreads over, which every draw of the lattice contributes to and no
        // peak between two lattice points is missed) and c the density-weighted mean of the cosine
        // of the draws' directions with `axis`, the unit normal of the side the squares are of (a
        // zero axis: c = 1). The law's own numbers: no length and no tuned number. The rest are
        // wide: the field holds them.
        std::uint32_t narrow_lines(const RayPart& rays, const Handle& handle, const LawSplit& split,
                                   int lattice, int K, Vec3 axis, long* drawn = nullptr);

        // The numbers of the k-th draw of the regular lattice shifted by `shift` (each in [0, 1)).
        Vec2 lattice_numbers(int k, int lattice, Vec2 shift);

        // The response toward the leaving directions: the branches (each once) and the density
        // part's regular lattice of the law's numbers, lattice x lattice draws, each weighed by
        // 1 / lattice^2 (so the sum of the weights toward a set of directions is the response's
        // mass there). Lines of weight 0 are left out.
        // `density` is the WIDE density part (the field's) and `narrow` the draws of the narrow
        // lines (carried by lines): with `narrow` = 0 every density line is wide.
        struct Response {
            std::vector<LawLine> branches, density, narrow;
        };
        Response respond(const RayPart& rays, const Handle& handle, int lines, int lattice,
                         long* drawn = nullptr, std::uint32_t narrow = 0);

        // The same response with the split by scale decided from its own draws (no draw twice):
        // the lines of the response are classed by `narrow_lines`' rule and `*narrow` takes the
        // bits. The draws, and so the response, are those of `respond` after `narrow_lines`.
        Response respond_by_scale(const RayPart& rays, const Handle& handle, int lines, int lattice,
                                  int K, Vec3 axis, long* drawn, std::uint32_t* narrow, int* narrow_count);

    }  // namespace detail

}  // namespace bolt
