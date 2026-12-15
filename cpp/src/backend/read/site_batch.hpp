// One camera pixel's deferred field terms and the indirect observations it generated.
#pragma once

#include "site_tree.hpp"
#include <memory>
#include <vector>

namespace bolt {
    struct SiteRequest {
        SiteKey key;
        Colour weight, direct, fallback;
        bool secondary;
    };

    struct SitePixel {
        std::vector<SiteRequest> requests;
        std::vector<SharedSite> sites;
        // Only exchange-enabled pixels with at least one site need this buffer.
        std::unique_ptr<std::vector<SiteDraw>> draws;
    };

    struct SiteBatch {
        SitePixel& pixel;
        bool primary_site = false;
    };
}  // namespace bolt
