#include "formula_law.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // The shifts of the law's numbers: a fixed irrational part of a cell, regular.
            constexpr Vec2 NUMBER_SHIFT{0.6180339887498949, 0.4142135623730951};

            bool positive(Colour c) {
                return c.x > 0.0 || c.y > 0.0 || c.z > 0.0;
            }

        }  // namespace

        LawSplit split_law(const RayPart& rays, const Handle& handle, int lines, long* drawn) {
            LawSplit split;
            if (drawn != nullptr) {
                *drawn += 2 * static_cast<long>(lines);
            }
            for (int i = 0; i < lines; ++i) {
                const LineDraw a = rays.line(handle, i, {0.3, 0.7});
                const LineDraw b = rays.line(handle, i, {0.8, 0.2});
                if (a.direction.x == b.direction.x && a.direction.y == b.direction.y &&
                    a.direction.z == b.direction.z) {
                    split.branches.push_back(i);
                } else {
                    split.density.push_back(i);
                }
            }
            split.density.push_back(lines);
            return split;
        }

        Response respond(const RayPart& rays, const Handle& handle, int lines, int lattice,
                         long* drawn) {
            const LawSplit split = split_law(rays, handle, lines, drawn);
            Response r;
            if (drawn != nullptr) {
                *drawn += static_cast<long>(split.branches.size()) +
                          static_cast<long>(split.density.size()) * lattice * lattice;
            }
            for (const int i : split.branches) {
                const LineDraw d = rays.line(handle, i, {0.5, 0.5});
                if (positive(d.weight)) {
                    r.branches.push_back({d.direction, d.weight});
                }
            }
            const Real each = 1.0 / (static_cast<Real>(lattice) * lattice);
            for (const int i : split.density) {
                for (int b = 0; b < lattice; ++b) {
                    for (int a = 0; a < lattice; ++a) {
                        const LineDraw d = rays.line(
                            handle, i, {(a + NUMBER_SHIFT.x) / lattice, (b + NUMBER_SHIFT.y) / lattice});
                        if (positive(d.weight)) {
                            r.density.push_back({d.direction, each * d.weight});
                        }
                    }
                }
            }
            return r;
        }

    }  // namespace detail

}  // namespace bolt
