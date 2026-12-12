#include "formula_law.hpp"

#include <algorithm>

#include "bolt/core/squares.hpp"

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

        std::uint32_t narrow_lines(const RayPart& rays, const Handle& handle, const LawSplit& split,
                                   int lattice, int K, long* drawn) {
            std::uint32_t mask = 0;
            const Real square = PI / static_cast<Real>(K * K);
            for (const int i : split.density) {
                Real peak = 0.0;
                for (int k = 0; k < lattice * lattice; ++k) {
                    const LineDraw d = rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                    peak = std::max(peak, d.density);
                }
                if (drawn != nullptr) {
                    *drawn += static_cast<long>(lattice) * lattice;
                }
                if (peak > 0.0 && 1.0 / peak < square && i < 32) {
                    mask |= std::uint32_t(1) << i;
                }
            }
            return mask;
        }

        Vec2 lattice_numbers(int k, int lattice, Vec2 shift) {
            const int a = k % lattice, b = k / lattice;
            return {(a + shift.x) / lattice, (b + shift.y) / lattice};
        }

        Response respond(const RayPart& rays, const Handle& handle, int lines, int lattice,
                         long* drawn, std::uint32_t narrow) {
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
                const bool is_narrow = i < 32 && ((narrow >> i) & 1u) != 0;
                for (int k = 0; k < lattice * lattice; ++k) {
                    const LineDraw d = rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                    if (positive(d.weight)) {
                        (is_narrow ? r.narrow : r.density).push_back({d.direction, each * d.weight});
                    }
                }
            }
            return r;
        }

        Response respond_by_scale(const RayPart& rays, const Handle& handle, int lines, int lattice,
                                  int K, long* drawn, std::uint32_t* narrow, int* narrow_count) {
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
            const Real square = PI / static_cast<Real>(K * K);
            std::uint32_t mask = 0;
            int count = 0;
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                Real peak = 0.0;
                for (int k = 0; k < lattice * lattice; ++k) {
                    draws[static_cast<std::size_t>(k)] =
                        rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                    peak = std::max(peak, draws[static_cast<std::size_t>(k)].density);
                }
                const bool is_narrow = peak > 0.0 && 1.0 / peak < square && i < 32;
                if (is_narrow) {
                    mask |= std::uint32_t(1) << i;
                    ++count;
                }
                for (const LineDraw& d : draws) {
                    if (positive(d.weight)) {
                        (is_narrow ? r.narrow : r.density).push_back({d.direction, each * d.weight});
                    }
                }
            }
            *narrow = mask;
            if (narrow_count != nullptr) {
                *narrow_count = count;
            }
            return r;
        }

    }  // namespace detail

}  // namespace bolt
