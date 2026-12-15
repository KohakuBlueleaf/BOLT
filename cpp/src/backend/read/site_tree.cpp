#include "site_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace bolt {

    namespace {

        constexpr std::size_t LEAF_SIZE = 8;
        constexpr std::size_t NEIGHBOURS = 24;
        constexpr std::size_t RADIUS_RANK = 7;
        constexpr Real RADIUS_FACTOR = Real(1.5);
        constexpr Real NORMAL_COSINE = Real(0.8);
        constexpr Real OFFSET_SLOPE = Real(0.01);

    }  // namespace

    SiteTree::SiteTree(std::vector<SharedSite> sites) : sites_(std::move(sites)) {
        nodes_.reserve(sites_.size());
        for (std::size_t i = 0; i < sites_.size(); ++i) {
            nodes_.push_back({sites_[i].key.point, 0, i});
        }
        build(nodes_);
    }

    // Split the longest extent so a planar set does not keep splitting in its flat dimension.
    void SiteTree::build(std::span<Node> nodes) {
        if (nodes.size() <= LEAF_SIZE) {
            return;
        }
        Vec3 lo = nodes.front().point, hi = lo;
        for (const Node& node : nodes) {
            const Vec3 p = node.point;
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const Vec3 extent = hi - lo;
        const int xy = extent.x >= extent.y ? 0 : 1;
        const int axis = extent[xy] >= extent.z ? xy : 2;
        const std::size_t mid = nodes.size() / 2;
        std::nth_element(nodes.begin(), nodes.begin() + static_cast<std::ptrdiff_t>(mid), nodes.end(),
                         [axis](const Node& a, const Node& b) {
                             const Real x = a.point[axis], y = b.point[axis];
                             return x == y ? a.site < b.site : x < y;
                         });
        nodes[mid].axis = axis;
        build(nodes.first(mid));
        build(nodes.subspan(mid + 1));
    }

    // Keep the short list ordered by squared distance, breaking ties by input order.
    struct SiteTree::Nearest {
        std::array<std::pair<Real, std::size_t>, NEIGHBOURS> entries;
        std::size_t count = 0;
        long visited = 0;

        // The seventh distance is nonincreasing. Keep ties, including coincident sites.
        bool within_support(Real d2) const {
            return count < RADIUS_RANK || d2 <= RADIUS_FACTOR * RADIUS_FACTOR * entries[RADIUS_RANK - 1].first;
        }

        void consider(const Node& node, Vec3 point) {
            ++visited;
            const Vec3 delta = node.point - point;
            const std::pair candidate{dot(delta, delta), node.site};
            if (!within_support(candidate.first) || (count == NEIGHBOURS && candidate >= entries.back())) {
                return;
            }
            if (count < NEIGHBOURS) {
                ++count;
            }
            std::size_t i = count - 1;
            while (i > 0 && candidate < entries[i - 1]) {
                entries[i] = entries[i - 1];
                --i;
            }
            entries[i] = candidate;
        }
    };

    void SiteTree::search(std::span<const Node> nodes, Vec3 point, Nearest& nearest) {
        if (nodes.size() <= LEAF_SIZE) {
            for (const Node& node : nodes) {
                nearest.consider(node, point);
            }
            return;
        }
        const std::size_t mid = nodes.size() / 2;
        const Node& split = nodes[mid];
        const Real gap = point[split.axis] - split.point[split.axis];
        auto near = nodes.first(mid), far = nodes.subspan(mid + 1);
        if (gap > 0) {
            std::swap(near, far);
        }
        search(near, point, nearest);
        if (nearest.within_support(gap * gap) &&
            (nearest.count < NEIGHBOURS || gap * gap <= nearest.entries.back().first)) {
            nearest.consider(split, point);
            search(far, point, nearest);
        }
    }

    struct SiteTree::Graph {
        struct Edge {
            std::size_t i, j;
            Real weight;
        };
        struct State {
            Real radius = 0, degree = 0, mean = 0, background = 0, mass = 0;
            Colour far{}, value{}, next{}, average{};
        };
        std::vector<Edge> edges;
        std::vector<State> state;
        std::size_t current = 0;
    };

    std::optional<Colour> SiteTree::estimate(const SiteKey& key, long& visited, long& used) const {
        return gather(key, visited, used, nullptr);
    }

    std::optional<Colour> SiteTree::gather(const SiteKey& key, long& visited, long& used, Graph* graph) const {
        Nearest nearest;
        search(nodes_, key.point, nearest);
        visited += nearest.visited;
        if (nearest.count == 0) {
            return std::nullopt;
        }

        // Set the radius before applying the masks: missing support must not extend the search.
        const std::size_t rank = std::min(RADIUS_RANK, nearest.count);
        const Real h2 = RADIUS_FACTOR * RADIUS_FACTOR * nearest.entries[rank - 1].first;
        if (graph)
            graph->state[graph->current].radius = std::sqrt(nearest.entries[rank - 1].first);
        Colour sum{};
        Real total = 0;
        for (std::size_t i = 0; i < nearest.count; ++i) {
            const auto [d2, index] = nearest.entries[i];
            if (d2 > 0 && d2 >= h2) {
                break;
            }
            const SharedSite& site = sites_[index];
            const SiteKey& other = site.key;
            // Do not mix different surface colours on the same plane. Compare the cell's
            // public normal response, never a material identifier or a product index.
            constexpr Real MIN_RESPONSE_RATIO = Real(0.9);
            bool compatible = true;
            for (int c = 0; c < 3; ++c) {
                const Real a = key.response[c], b = other.response[c];
                compatible &= std::min(a, b) >= MIN_RESPONSE_RATIO * std::max(a, b);
            }
            if (!compatible || key.cell != other.cell || key.side != other.side) {
                continue;
            }
            const Real cosine = dot(key.normal, other.normal);
            if (cosine <= NORMAL_COSINE) {
                continue;
            }
            // A chord of a convex or concave sheet projects with opposite signs at its ends.
            // For like signs, limit the normal offset relative to the chord to reject parallel layers.
            const Vec3 delta = other.point - key.point;
            if (dot(delta, key.normal) * dot(delta, other.normal) > OFFSET_SLOPE * OFFSET_SLOPE * d2) {
                continue;
            }
            const Real radial = d2 == 0 ? Real(1) : Real(1) - d2 / h2;
            const Real kernel = radial * (cosine - NORMAL_COSINE) / (Real(1) - NORMAL_COSINE);
            const Real weight = kernel * kernel;
            if (graph && graph->current != index && weight > 0) {
                graph->edges.push_back({graph->current, index, weight});
                graph->state[graph->current].degree += weight;
                graph->state[index].degree += weight;
            }
            sum = sum + weight * site.value;
            total += weight;
            ++used;
        }
        if (total == 0) {
            return std::nullopt;
        }
        return (Real(1) / total) * sum;
    }

    ExchangeCounts SiteTree::exchange(std::span<const std::span<const SiteDraw>> samples) {
        const auto n = sites_.size();
        if (samples.size() != n)
            throw std::invalid_argument("one sample range required per site");
        ExchangeCounts counts;
        Graph graph;
        auto& state = graph.state;
        state.resize(n);
        const auto intensity = [](Colour v) { return (v[0] + v[1] + v[2]) / Real(3); };
        for (std::size_t i = 0; i < n; ++i) {
            graph.current = i;
            gather(sites_[i].key, counts.visited, counts.used, &graph);
            counts.draws += samples[i].size();
            if (!samples[i].empty())
                state[i].mean = state[i].background =
                    std::max(Real(0), intensity(sites_[i].value)) / static_cast<Real>(samples[i].size());
        }
        // Use a common symmetric conductance in both directions, even for one-sided neighbourhoods.
        for (auto& e : graph.edges) {
            auto& a = state[e.i];
            auto& b = state[e.j];
            e.weight *= Real(.9) / std::max(a.degree, b.degree);
            const Real change = e.weight * (b.mean - a.mean);
            a.background += change;
            b.background -= change;
        }
        for (std::size_t i = 0; i < n; ++i) {
            auto& a = state[i];
            if (!(a.radius > 0))
                continue;
            for (const auto& draw : samples[i]) {
                const Real far = std::clamp((draw.distance / a.radius - Real(2)) / Real(4), Real(0), Real(1));
                a.mass += far;
                const Real level = intensity(draw.value);
                if (level > 0) {
                    const Real fraction = std::clamp(Real(1) - Real(1.5) * a.background / level, Real(0), Real(1));
                    a.far = a.far + (far * fraction) * draw.value;
                }
            }
            a.value = a.far;
        }
        for (auto& e : graph.edges) {
            const auto& a = state[e.i];
            const auto& b = state[e.j];
            const Real sum = a.background + b.background;
            const Real contrast = sum > 0 ? (a.background - b.background) / sum : 0;
            e.weight *= std::exp(-Real(40) * contrast * contrast) * std::min(a.mass, b.mass);
        }
        for (int step = 0; step < 8; ++step) {
            for (auto& a : state) {
                a.next = a.value;
                if (a.mass > 0)
                    a.average = (Real(1) / a.mass) * a.value;
            }
            for (const auto& e : graph.edges) {
                auto& a = state[e.i];
                auto& b = state[e.j];
                const Colour change = e.weight * (b.average - a.average);
                a.next = a.next + change;
                b.next = b.next - change;
            }
            for (auto& a : state)
                a.value = a.next;
        }
        // Only replace the exchanged component. The local remainder was never discarded.
        for (std::size_t i = 0; i < n; ++i)
            sites_[i].value = sites_[i].value + (state[i].value - state[i].far);
        counts.edges = graph.edges.size();
        counts.scratch_bytes = state.capacity() * sizeof(Graph::State) + graph.edges.capacity() * sizeof(Graph::Edge);
        return counts;
    }

}  // namespace bolt
