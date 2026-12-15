// Shared indirect observations for one repetition of the read (section 7).
#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    struct SiteKey {
        Vec3 point, normal;
        int cell, side;
        Colour response{};
    };

    struct SharedSite {
        SiteKey key;
        Colour value;
    };

    struct SiteDraw {
        Colour value{};
        Real distance = 0;
    };
    struct ExchangeCounts {
        long visited = 0, used = 0;
        std::size_t edges = 0, draws = 0, scratch_bytes = 0;
    };

    class SiteTree {
    public:
        explicit SiteTree(std::vector<SharedSite> sites);

        // Normalized indirect observation, or none if the kernel has no support.
        // Add the sites tested to visited and the sites with positive weight to used.
        std::optional<Colour> estimate(const SiteKey& key, long& visited, long& used) const;

        ExchangeCounts exchange(std::span<const std::span<const SiteDraw>> samples);

    private:
        struct Graph;
        std::optional<Colour> gather(const SiteKey& key, long& visited, long& used, Graph* graph) const;
        struct Node {
            Vec3 point;
            int axis;
            std::size_t site;
        };
        struct Nearest;
        static void build(std::span<Node> nodes);
        static void search(std::span<const Node> nodes, Vec3 point, Nearest& nearest);

        std::vector<SharedSite> sites_;
        std::vector<Node> nodes_;
    };

}  // namespace bolt
