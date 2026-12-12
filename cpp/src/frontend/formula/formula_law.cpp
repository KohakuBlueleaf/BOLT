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

            // The projected solid angle of a lobe from the draws of its lattice (narrow_lines): the
            // reciprocal of the mean density times the density-weighted mean cosine to `axis`; 0 where
            // no draw has a density (a lobe the law does not put anywhere: not narrow).
            Real lobe_projected_angle(const std::vector<LineDraw>& draws, Vec3 axis) {
                Real sum = 0.0, weighted_cosine = 0.0;
                int count = 0;
                const bool along = dot(axis, axis) > 0.0;
                for (const LineDraw& d : draws) {
                    if (!(d.density > 0.0)) {
                        continue;
                    }
                    sum += d.density;
                    weighted_cosine += d.density * (along ? std::max<Real>(0.0, dot(d.direction, axis)) : Real(1.0));
                    ++count;
                }
                if (count == 0 || !(sum > 0.0)) {
                    return 0.0;
                }
                const Real solid_angle = static_cast<Real>(count) / sum;
                return solid_angle * (weighted_cosine / sum);
            }

            // What a lobe's lattice of draws is stored with (formula_law.hpp, THE BUDGETS).
            struct LobeAccount {
                bool known = false;
                Colour budget{}, loss{}, excess{}, shortfall{}, dropped{};
            };

            std::vector<Colour> stored_weights(const std::vector<LineDraw>& draws, const LobeBudgetFn* lobe,
                                               const Handle& handle, int line, int lattice, Vec2 shift,
                                               LobeAccount* account) {
                const std::size_t count = draws.size();
                std::vector<Colour> stored(count, Colour{});
                Colour budget{}, total{};
                bool known = false;
                std::vector<Colour> raw;
                if (lobe != nullptr && *lobe) {
                    std::vector<Vec2> numbers(count);
                    for (std::size_t k = 0; k < count; ++k) {
                        numbers[k] = lattice_numbers(static_cast<int>(k), lattice, shift);
                    }
                    // The budget and the raw weights of the whole lattice in one call: the budget depends
                    // on the material and the arrival only.
                    known = (*lobe)(handle, line, numbers, &budget, &raw) && raw.size() == count;
                    if (known) {
                        for (std::size_t k = 0; k < count; ++k) {
                            total = total + raw[k];
                        }
                    }
                }
                if (!known) {
                    const Real each = 1.0 / static_cast<Real>(count);
                    for (std::size_t k = 0; k < count; ++k) {
                        stored[k] = each * draws[k].weight;
                    }
                    return stored;
                }
                account->known = true;
                account->budget = budget;
                const Real n = static_cast<Real>(count);
                const Real a[3] = {budget.x, budget.y, budget.z}, t[3] = {total.x, total.y, total.z};
                Real loss[3] = {0.0, 0.0, 0.0}, excess[3] = {0.0, 0.0, 0.0}, shortfall[3] = {0.0, 0.0, 0.0};
                Real scale[3] = {0.0, 0.0, 0.0}, dropped[3] = {0.0, 0.0, 0.0};
                Colour kept{};
                for (std::size_t k = 0; k < count; ++k) {
                    kept = kept + draws[k].weight;
                }
                const Real w_total[3] = {kept.x, kept.y, kept.z};
                for (int c = 0; c < 3; ++c) {
                    const Real mean_raw = t[c] / n;
                    excess[c] = std::max<Real>(0.0, mean_raw - a[c]);
                    shortfall[c] = std::max<Real>(0.0, a[c] - mean_raw);
                    if (a[c] > 0.0) {
                        if (t[c] > 0.0) {
                            scale[c] = a[c] / t[c];
                            // The draws the law drops (a direction the shading normal puts on the other
                            // side of the geometric surface) keep their share of the sum: it is flux the
                            // law absorbs.
                            dropped[c] = std::max<Real>(0.0, a[c] * (1.0 - w_total[c] / t[c]));
                        } else {
                            loss[c] = a[c];  // a budget no draw can carry: nothing on an arbitrary direction
                        }
                    }
                }
                for (std::size_t k = 0; k < count; ++k) {
                    stored[k] = Colour{draws[k].weight.x * scale[0], draws[k].weight.y * scale[1],
                                       draws[k].weight.z * scale[2]};
                }
                account->loss = Colour{loss[0], loss[1], loss[2]};
                account->dropped = Colour{dropped[0], dropped[1], dropped[2]};
                account->excess = Colour{excess[0], excess[1], excess[2]};
                account->shortfall = Colour{shortfall[0], shortfall[1], shortfall[2]};
                return stored;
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
                                   int lattice, int K, Vec3 axis, long* drawn) {
            std::uint32_t mask = 0;
            const Real square = PI / static_cast<Real>(K * K);
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                for (int k = 0; k < lattice * lattice; ++k) {
                    draws[static_cast<std::size_t>(k)] =
                        rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                }
                if (drawn != nullptr) {
                    *drawn += static_cast<long>(lattice) * lattice;
                }
                const Real projected = lobe_projected_angle(draws, axis);
                // (a bit mask holds 32 lines: a line of a higher index is wide, however narrow; the
                // law's events have a handful of lines)
                if (projected > 0.0 && projected < square && i < 32) {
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
                         long* drawn, std::uint32_t narrow, const LobeBudgetFn* lobe) {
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
                    r.branch_sum = r.branch_sum + d.weight;
                }
            }
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                const bool is_narrow = i < 32 && ((narrow >> i) & 1u) != 0;
                for (int k = 0; k < lattice * lattice; ++k) {
                    draws[static_cast<std::size_t>(k)] =
                        rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                }
                LobeAccount account;
                const std::vector<Colour> stored = stored_weights(draws, lobe, handle, i, lattice, NUMBER_SHIFT, &account);
                if (account.known) {
                    r.budget = r.budget + account.budget;
                    r.loss = r.loss + account.loss;
                    r.excess = r.excess + account.excess;
                    r.shortfall = r.shortfall + account.shortfall;
                    r.dropped = r.dropped + account.dropped;
                } else {
                    r.all_known = false;
                }
                for (int k = 0; k < lattice * lattice; ++k) {
                    if (positive(stored[static_cast<std::size_t>(k)])) {
                        (is_narrow ? r.narrow : r.density)
                            .push_back({draws[static_cast<std::size_t>(k)].direction, stored[static_cast<std::size_t>(k)]});
                    }
                }
            }
            return r;
        }

        Response respond_by_scale(const RayPart& rays, const Handle& handle, int lines, int lattice,
                                  int K, Vec3 axis, long* drawn, std::uint32_t* narrow, int* narrow_count,
                                  const LobeBudgetFn* lobe) {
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
                    r.branch_sum = r.branch_sum + d.weight;
                }
            }
            const Real square = PI / static_cast<Real>(K * K);
            std::uint32_t mask = 0;
            int count = 0;
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (const int i : split.density) {
                for (int k = 0; k < lattice * lattice; ++k) {
                    draws[static_cast<std::size_t>(k)] =
                        rays.line(handle, i, lattice_numbers(k, lattice, NUMBER_SHIFT));
                }
                const Real projected = lobe_projected_angle(draws, axis);
                const bool is_narrow = projected > 0.0 && projected < square && i < 32;
                if (is_narrow) {
                    mask |= std::uint32_t(1) << i;
                    ++count;
                }
                LobeAccount account;
                const std::vector<Colour> stored = stored_weights(draws, lobe, handle, i, lattice, NUMBER_SHIFT, &account);
                if (account.known) {
                    r.budget = r.budget + account.budget;
                    r.loss = r.loss + account.loss;
                    r.excess = r.excess + account.excess;
                    r.shortfall = r.shortfall + account.shortfall;
                    r.dropped = r.dropped + account.dropped;
                } else {
                    r.all_known = false;
                }
                for (std::size_t k = 0; k < draws.size(); ++k) {
                    if (positive(stored[k])) {
                        (is_narrow ? r.narrow : r.density).push_back({draws[k].direction, stored[k]});
                    }
                }
            }
            if (narrow != nullptr) {
                *narrow = mask;
            }
            if (narrow_count != nullptr) {
                *narrow_count = count;
            }
            return r;
        }

        LineDraw lattice_line(const RayPart& rays, const LobeBudgetFn* lobe, const Handle& handle, int line,
                              int lattice, Vec2 shift, int k) {
            std::vector<LineDraw> draws(static_cast<std::size_t>(lattice) * lattice);
            for (int j = 0; j < lattice * lattice; ++j) {
                draws[static_cast<std::size_t>(j)] = rays.line(handle, line, lattice_numbers(j, lattice, shift));
            }
            LobeAccount account;
            const std::vector<Colour> stored = stored_weights(draws, lobe, handle, line, lattice, shift, &account);
            LineDraw out = draws[static_cast<std::size_t>(k)];
            out.weight = stored[static_cast<std::size_t>(k)];
            return out;
        }

    }  // namespace detail

}  // namespace bolt
