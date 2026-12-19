// The geometry's tables of a formula cell, (TAU) of the formulation, and the material's matrix
// B of (MATFORM), both from ONE set of lines for the whole cell (private to frontend/formula).
//
// Lines are made on the cell's in-entries (the regular lattice l_p x l_p positions on a
// piece x l_d x l_d directions of its square; a line's weight is the entry's measure over its
// lines) and, for a patch state no in-entry line reaches, on that state itself (its exact
// measure over the lattice of its fragments' centroids and its squares' directions). Each is
// carried STRAIGHT through the whole cell with ALL its crossings of the
// content. Every gap of the line in which light can travel (free space, or the inside of a
// transmitting solid; never the inside of opaque matter) is ONE segment joining two states, and
// counts for both its ends. The states: the in-entries and out-entries; of a patch side, the
// ARRIVING states (light that reaches it) and the LEAVING states (light it sends), one each for
// a side whose response is uniform in direction, a square each otherwise; the SINK (the back
// of a one-sided surface, a surface lying in a face seen from inside, a direction a square of
// the patch does not hold). A segment from s to d adds its weight to G[d, s] and, reversed, to
// G[s', d'] (an arriving state and the leaving state of its square are each other's reverse).
// Then nu_hat(s) = sum over d of G[d, s] (the sink included) and tau[d <- s] = G[d, s] /
// nu_hat(s): every column sums to 1, the table is exactly reciprocal in nu_hat.
//
// B is the bin average of the whole response (branches and density), made at the lines' own
// crossings: each arrival (point, arriving square, the line's weight) asks the triangle kind's
// own law at the point for its leaving lines on a regular lattice of the law's numbers; every
// leaving line adds its weight to the leaving state of its side and square; divided by the
// weight that arrived in that square. A uniform (Lambert) side's B is the albedo at the points
// the lines met.
#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "formula_patches.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    namespace detail {

        // The FIRST MOMENT of a table value (formulation 9.2, the first-moment form): the sum over
        // the lines of the value of w (x - x_E), x the place of the line's source end on its
        // element E, x_E the mean of the places of ALL the element's lines (so the moments of all
        // its destinations and the sink sum to zero): the two axes of a patch's surface (position)
        // for a leaving state; for an in-entry also the two axes of its square (direction), in
        // the face's coordinates of the squares (the whole face's [0, 1]^2, relative to the
        // square's centre). An in-entry's components are 0 to 3 (position, direction); the
        // position is in the face's own scaled coordinates (s |eu|, t |ev|: lengths along the
        // face's two orthogonal axes), the frame the correction's widths and spacings are in. A
        // leaving state's are the slots of the product `neighbours` (PatchSet::AXES): 0, 1 the
        // patch's surface axes (a medium box: the cell frame's x, y), 2 a box's z, 3, 4 the two axes
        // of the direction square of a state of a side or box of squares (0 for a state that holds
        // the whole hemisphere or the whole sphere).
        constexpr std::size_t MOMENT_COMPONENTS = 5;
        using Moment = std::array<Real, MOMENT_COMPONENTS>;

        // The destinations of one source state with the fractions tau of its measure that land
        // there: arriving states and out-entries.
        struct Column {
            std::vector<int> arrive, out;
            std::vector<Real> arrive_tau, out_tau;
            // The moments of the same entries, and of the sink.
            std::vector<Moment> arrive_mom, out_mom;
            Moment sink_mom{};
            // The mean place of ALL the element's lines (the moments before they are centred, over
            // the weights that include the sink), and the element's own exact mean place (the
            // piece's area centroid for an in-entry's position, the centre of its square for a
            // direction, 0 for a leaving state: its places are taken about its centroid and its
            // squares' centres): their difference, against the element's width, is the lines'
            // error of the first moment (Correction::energy_residual).
            Moment mean{}, exact_mean{};
            // The measure nu_hat of the state (every segment that leaves it, the sink's
            // included) and the part of it that ended in the sink.
            // Now nu is the element's EXACT measure e (what every transfer is a share of), `sink` the
            // share that goes to the geometric sink and `loss` the share the quadrature could not
            // pair (the refused part of the two directions' estimates; the whole measure of an
            // element with no line): transfers + sink + loss = 1. `loss_mom` is the moments of the
            // refused part.
            Real nu = 0.0, sink = 0.0, loss = 0.0;
            Moment loss_mom{};
        };

        // The material's accounts of one lobe, in arrival weight: the weight, and the weighted sums of the
        // budget, the draws' raw mean, the stored total, the flux the law drops, the budget no draw carried.
        struct LobeAccounts {
            Real weight = 0.0, budget = 0.0, raw = 0.0, stored = 0.0, dropped = 0.0, loss = 0.0;
            // The arrivals that have the fine reference of `bfine`: their weight and the weighted sums of the budget
            // and of the law's integral by the fine quadrature (the same arrivals).
            Real reference_weight = 0.0, reference_budget = 0.0, reference_value = 0.0;
        };

        struct Tau {
            // By in-entry: S_x (arrive, arrive_tau) and E_x (out, out_tau); by leaving state:
            // S_z and E_z.
            std::vector<Column> in_columns, leave_columns;
            // By arriving state: the leaving states its light goes to and the weights (a colour
            // each): a column of B. B is applied to two kinds of arrival: `matrix_x` to the light
            // that comes from the in-entries (S_x): only the response's DENSITY part, since what
            // the cell does to that light as branches (a mirror's reflection, a pass) is the entry
            // relation's, by lines; `matrix_z` to the light that comes from inside the cell (S_z,
            // the boxes too): the whole response, for the relation does not start there.
            std::vector<std::vector<std::pair<int, Colour>>> matrix_x, matrix_z;
            std::vector<Real> arrived;
            // Where the lines of the arrivals' responses go (arrival weight, a channel mean): from inside to leaving
            // states, lost; from the in-entries (the wide density, the rest being R) to leaving states, lost.
            Real z_to_states = 0.0, z_lost = 0.0, x_to_states = 0.0, x_lost = 0.0;
            std::vector<Colour> first_rays;  // Branch/narrow sum by arriving state from IN.
            // The first rays' accounts (breport): R, the mass that leaves by ray lines at the first event, as the mean
            // over the arrivals from the in-entries of the response's branches and narrow lines (a channel mean), the
            // largest R an in-entry sends, and the largest D + M + R of an in-entry (D the passage, M the wide
            // density through B_x, R the first rays; a channel each, at most 1).
            Real rays_mean = 0.0, rays_worst = 0.0, sent_worst = 0.0;
            // The ledger: lines made, their crossings of the content, the segments added, the
            // ends no state holds (booked to the sink), the arrivals the law was asked about,
            // and the law's leaving lines whose direction no square of the patch holds.
            // `law_draws`: the lines the law was asked to draw (its calls of `line`).
            long lines = 0, probes = 0, crossings = 0, segments = 0, unplaced = 0, arrivals = 0, law_lost = 0,
                 law_draws = 0;
            // The response's mass by part: branches (lines), the wide density (the field's) and the
            // narrow density (lines), summed over the arrivals the law was asked at; their sum is the
            // law's mass at them.
            Real mass_branches = 0.0, mass_wide = 0.0, mass_narrow = 0.0;
            // The balance of the tables (formula_tau.cpp): the sweeps, the largest relative
            // residual of a row sum against the element's exact measure before and after, the
            // factors' range, and the elements with no line at all (no row to scale).
            // `balance_stop`: why the sweeps ended, 0 every row within rounding of its exact measure,
            // 1 settled (a sweep moved no factor by more than the solve's own stop: the rest is the
            // residual, an element infeasible against the lines, `balance_residual`), 2 FLAT (the
            // residual changed by no more than that stop while the sweeps doubled; the factors reached
            // stand and the residual is reported), 3 NO SOLUTION (the scaling diverges: the residual is
            // not below the one the sweeps began with, or a factor is not a finite positive number;
            // the factors are all 1, the tables as the lines made them, and `balance_note` says why).
            // `balance_unscaled_*` count the elements with a target and no line (no row: they take no
            // part); `balance_unmatched_mass` is the absolute sum of the active rows' distances from
            // their targets.
            int balance_sweeps = 0, balance_stop = 0;
            // Why the cell has no solution (balance_stop 3), said once for the cell.
            std::string balance_note;
            // The measurement of the tables as they are handed out (FormulaCounts::report).
            std::string report;
            // The first fault of the kind's own hard tests of the tables (empty when it has none).
            std::string table_fault;
            // THE MATERIAL'S THREE ACCOUNTS over the arrivals whose lobes all have budgets (their total
            // arrival weight is `material_weight`): the lattice's EXCESS and SHORTFALL of the raw
            // estimate against the budget (a diagnostic of the quadrature, not light), the
            // quadrature LOSS (a legal budget no representable direction carried), and the largest
            // sum of branches and budgets of an arrival (at most 1 by construction).
            // Of the material loss the part (in arrival weight) of the lines that leave to a side with no
            // patch at their point, and of those that fall in no square of their patch.
            Real unrepresented_no_patch = 0.0, unrepresented_no_square = 0.0;
            // The first rays R (arrival weight) whose leaving side holds no patch, and the part whose direction no
            // square holds.
            Real first_rays_no_patch = 0.0, first_rays_no_square = 0.0;
            // The meetings of a state's own line with its own plane, found by the test at a rounding distance and
            // excluded.
            long own_plane_hits = 0;
            // By material * 16 + the lobe's line index (printed under breport).
            std::map<int, LobeAccounts> by_lobe;
            Real material_weight = 0.0, material_excess = 0.0, material_shortfall = 0.0, material_loss = 0.0,
                 response_top = 0.0;
            // By in-entry, the largest channel of what the cell hands over as MIXED (the wide share
            // the matrix B_x makes of the entry's arrivals: sum over its arriving states of
            // S_x * (the column sum of B_x)): the number the entry relation's `kept` is added to.
            std::vector<Real> in_mixed;
            // The worst sum of a column of B_x and of B_z (largest channel).
            Real b_x_worst = 0.0, b_z_worst = 0.0;
            // The components of the support graph the balance declared (no solution) and the elements
            // in them: they keep the tables as the lines made them.
            // The components of the support graph, those that kept the raw table as their candidate
            // (no sweep lowered their loss) and those PROVEN to have no exact scaling (no sink, no
            // odd cycle, the targets of the two sides differ); the quadrature loss, in measure,
            // its total, the largest share of an element's measure and the measure it is of.
            long balance_components = 0, balance_components_raw = 0, balance_components_unequal = 0;
            Real quad_loss = 0.0, quad_loss_worst = 0.0, quad_measure = 0.0;
            Real balance_residual_weighted = 0.0;
            Real balance_residual_before = 0.0, balance_residual = 0.0, balance_factor_min = 1.0,
                 balance_factor_max = 1.0;
            long balance_unscaled_entries = 0, balance_unscaled_states = 0;
            Real balance_unmatched_mass = 0.0;
            // The uniform patch states no in-entry line reached, which made lines of their own.
            long unreached_states = 0;
            // The weight of the lines that end in opaque matter (a closed mesh clipped by a face:
            // the rest of the line is inside it, no gap, no state: its gaps before were booked) and
            // that of the lines that meet no face (rounding): the first is named here, the second
            // is booked to the sink; and the weight of the lines of a state's own measure whose
            // direction lies below the plane of the fragment they start on (booked to the sink).
            long matter_ends = 0, open_ends = 0;
            Real matter_weight = 0.0, open_weight = 0.0, below_weight = 0.0;
        };

        // `lines` is the line-built cell (its ray part is the law), `scene` and `world_origin`
        // the scene and the world point of the cell's frame (the albedo at a point).
        Tau compute_tau(const UnifiedCell& lines, const Scene& scene, Vec3 world_origin, const PatchSet& patches,
                        const std::vector<Piece>& pieces, const CellEntries& entries, const FormulaCounts& counts,
                        const LobeBudgetFn* lobe = nullptr, const EventStartFn* start = nullptr,
                        const LobeLatticeFn* joint = nullptr);

        // compute_tau's tables of the cell `name` on `entries` through the snapshot store (bolt/core/snapshot.hpp):
        // `compute()` itself, unless the test pipeline records or replays them.
        Tau recall_tau(const std::string& name, const CellEntries& entries, int leaving,
                       const std::function<Tau()>& compute);

    }  // namespace detail

}  // namespace bolt
