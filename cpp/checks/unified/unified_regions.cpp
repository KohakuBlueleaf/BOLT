// Check (docs/implementation.md 3, the cell's declaration of regions; 5.1, legality): the row
// `regions` of the legality rule. A face's regions lie inside its polygon and overlap no
// area (one region with another, the polygons of one region with each other), within
// numerics().piece_sliver; a geometry that declares nothing, regions that share an edge, a
// region that is the whole face and a region of two separate polygons are legal; a region
// that leaves the face, two regions that overlap, the polygons of one region that overlap and
// a region of no area are refused, by name.
#include <cstdio>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/unified/legal.hpp"
#include "bolt/unified/unified_cell.hpp"

using namespace bolt;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Polygon rect(Real x0, Real y0, Real x1, Real y1) {
        return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    }

    // One face, the unit square, with the regions given.
    CellGeometry face_with(const std::vector<ConvexSet>& regions) {
        CellGeometry g;
        g.K = 1;
        FaceGeometry f;
        f.eu = {1.0, 0.0, 0.0};
        f.ev = {0.0, 1.0, 0.0};
        f.polygon = rect(0.0, 0.0, 1.0, 1.0);
        f.regions = regions;
        g.faces.push_back(f);
        return g;
    }

    void legal_case(const std::string& name, const std::vector<ConvexSet>& regions, bool legal) {
        const LegalRow r = regions_row(face_with(regions));
        std::printf("    %s: worst %.3e of the allowance %.1e: %s\n", name.c_str(), r.worst,
                    r.bound, r.note.c_str());
        expect(r.ok == legal, name + (legal ? ": legal" : ": refused"));
    }

}  // namespace

int main() {
    std::printf("the row `regions` of the legality rule\n");
    legal_case("nothing declared", {}, true);
    legal_case("two halves sharing an edge", {{rect(0.0, 0.0, 0.5, 1.0)}, {rect(0.5, 0.0, 1.0, 1.0)}},
               true);
    legal_case("one region inside the face (the complement is the other)",
               {{rect(0.25, 0.25, 0.75, 0.75)}}, true);
    legal_case("a region that is the whole face", {{rect(0.0, 0.0, 1.0, 1.0)}}, true);
    legal_case("a region of two separate polygons",
               {{rect(0.0, 0.0, 0.25, 0.25), rect(0.75, 0.75, 1.0, 1.0)}}, true);
    legal_case("a region that leaves the face", {{rect(0.5, 0.5, 1.5, 1.5)}}, false);
    legal_case("two regions that overlap", {{rect(0.0, 0.0, 0.6, 1.0)}, {rect(0.4, 0.0, 1.0, 1.0)}},
               false);
    legal_case("the polygons of one region overlap",
               {{rect(0.0, 0.0, 0.6, 0.6), rect(0.4, 0.4, 1.0, 1.0)}}, false);
    legal_case("a region of no area", {{rect(0.5, 0.5, 0.5, 0.9)}}, false);
    // Two regions overlapping by a sliver below the allowance are legal (rounding).
    {
        const Real sliver = 0.1 * numerics().piece_sliver;
        legal_case("overlap below the allowance",
                   {{rect(0.0, 0.0, 0.5 + sliver, 1.0)}, {rect(0.5, 0.0, 1.0, 1.0)}}, true);
    }
    std::printf("%s\n", bad == 0 ? "all ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
