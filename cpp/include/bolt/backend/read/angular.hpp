// Frame-owned bindings of public field rows for finite-domain observations (§7.1.1).
#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {
    struct ReadStats;
    struct AngularProjection {
        virtual ~AngularProjection() = default;
        virtual bool matches(const FieldSolution&) const = 0;
        virtual bool read(Vec3 point, Vec3 normal, Colour reflectance, Colour& result, ReadStats& stats) const = 0;
    };
    struct SplitDomain;
    // Partial integral and its complementary direction domain always travel together.
    struct SplitProjection {
        virtual ~SplitProjection() = default;
        const FieldSolution* owner = nullptr;
        virtual bool read(Vec3 x, Vec3 normal, Colour rho, Colour& out, SplitDomain& domain,
                          ReadStats& stats) const = 0;
    };
    void append_projection_stages(std::vector<Stage>& stages, int budget, bool split = false);
    struct AngularPlan {
        std::vector<std::vector<std::string>> names;
    };

    struct AngularField {
        const FieldSolution* solution = nullptr;
        const Carrier* carrier = nullptr;
        std::vector<std::vector<std::span<const Colour>>> products;
    };

    inline void append_angular_stages(std::vector<Stage>& stages) {
        stages.push_back({"angular plan",
                          When::BEFORE_LOOP,
                          {product::CELLS},
                          {"angular_plan"},
                          [](StageContext& ctx, StageCost& cost) {
                              AngularPlan plan;
                              for (const auto& cell : ctx.cells) {
                                  plan.names.push_back(cell.callbacks.product_names());
                                  cost.entries += plan.names.back().size();
                              }
                              ctx.products.make("angular_plan", std::move(plan), cost.name);
                          }});
        stages.push_back({"angular field",
                          When::AFTER_LOOP,
                          {"angular_plan", product::SOLUTION, product::CARRIER},
                          {"angular_field"},
                          [](StageContext& ctx, StageCost& cost) {
                              const auto& plan = ctx.products.get<AngularPlan>("angular_plan");
                              const auto& sol = ctx.products.get<FieldSolution>(product::SOLUTION);
                              AngularField result;
                              result.carrier = &ctx.carrier;
                              result.solution = &sol;
                              result.products.resize(ctx.cells.size());
                              for (std::size_t c = 0; c < ctx.cells.size(); ++c) {
                                  for (const auto& name : plan.names[c]) {
                                      const auto& values = sol.products.at(c);
                                      const auto it = values.find(name);
                                      result.products[c].push_back(it == values.end()
                                                                       ? std::span<const Colour>{}
                                                                       : std::span<const Colour>(it->second));
                                      ++cost.entries;
                                  }
                              }
                              ctx.products.make("angular_field", std::move(result), cost.name);
                          }});
    }
}  // namespace bolt
