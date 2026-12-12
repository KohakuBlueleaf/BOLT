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

        // The response toward the leaving directions: the branches (each once) and the density
        // part's regular lattice of the law's numbers, lattice x lattice draws, each weighed by
        // 1 / lattice^2 (so the sum of the weights toward a set of directions is the response's
        // mass there). Lines of weight 0 are left out.
        struct Response {
            std::vector<LawLine> branches, density;
        };
        Response respond(const RayPart& rays, const Handle& handle, int lines, int lattice,
                         long* drawn = nullptr);

    }  // namespace detail

}  // namespace bolt
