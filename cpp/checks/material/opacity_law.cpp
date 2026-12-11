// Check: the opacity law (docs/implementation.md 13.5) as pure functions: the coverage of
// OPAQUE, MASK and BLEND by alpha, the alpha of a factor and a texture's alpha, and that the
// covered and the empty part of a point sum to 1 (a + (1 - a) = 1 for every mode).
// Arguments: none.
#include <cstdio>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/material/opacity.hpp"

using namespace bolt;

namespace {
    int failures = 0;
    void expect(bool ok, const std::string& what) {
        std::printf("  %-80s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }
}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    OpacityLaw opaque, mask, blend;
    mask.mode = AlphaMode::MASK;
    mask.cutoff = 0.4;
    blend.mode = AlphaMode::BLEND;
    expect(!opaque.partial() && mask.partial() && blend.partial(), "only MASK and BLEND are partial");
    bool sums = true, mask_ok = true, blend_ok = true, opaque_ok = true;
    for (int k = -4; k <= 24; ++k) {
        const Real alpha = 0.05 * k;
        opaque_ok = opaque_ok && coverage(opaque, alpha) == 1.0;
        mask_ok = mask_ok && coverage(mask, alpha) == (alpha >= 0.4 ? 1.0 : 0.0);
        const Real b = coverage(blend, alpha);
        blend_ok = blend_ok && b >= 0.0 && b <= 1.0 && (alpha < 0.0 || alpha > 1.0 || b == alpha);
        sums = sums && coverage(blend, alpha) + (1.0 - coverage(blend, alpha)) == 1.0 &&
               coverage(mask, alpha) + (1.0 - coverage(mask, alpha)) == 1.0;
    }
    expect(opaque_ok, "OPAQUE: coverage 1 at every alpha");
    expect(mask_ok, "MASK: 1 where alpha >= the cutoff, else 0");
    expect(blend_ok, "BLEND: the alpha, clamped to [0, 1]");
    expect(sums, "the covered and the empty part sum to 1");
    OpacityLaw l;
    l.factor = 0.5;
    expect(surface_alpha(l, 0.6) == 0.3, "alpha = factor x the texture's alpha");
    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
