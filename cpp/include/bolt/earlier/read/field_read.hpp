// The field read (docs/implementation.md 7; READ, EIND): a camera ray to its first surface
// event p; L = Le(p) + (rho / pi) (E_dir + E_ind), E_dir by a lattice of points on every
// emitter with shadow rays through the cells, E_ind by a g x g lattice of directions about
// the normal (shifted for each pixel by a keyed offset), each walked by the contract and reading the solved field u where it crosses
// a face where the boundary between field and rays lets it (section 7: w (b_pos(t) D_pos +
// D_dir) <= e L(p), channel by channel), and going on as a ray otherwise. Under an environment (4.1) a line
// that reaches the sink brings L_env back, and after a read the line goes on to its first
// surface event or the sink.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/geometry/region_index.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/read/world.hpp"

namespace bolt {

    struct FieldReadStats {
        long reads = 0, unreadable = 0, sinks = 0, cuts = 0, absorbed = 0;
        long shadow_rays = 0;
        // Surface events met by the read's walks (p not counted).
        long events = 0;
        // Candidate reads refused, by the entry's cell: by the direction term alone
        // (w D_dir > e L(p) in a channel) and otherwise by the position term.
        std::vector<long> refused_dir, refused_pos;
        // The pass that makes L(p) (each lattice line read at its first face): its own
        // segments, surface events and shadow rays, a cost beside the read's.
        long bare_segments = 0, bare_events = 0, bare_shadow_rays = 0;
        // Straight segments walked: the camera ray, every gather direction and every new
        // direction after a surface event (a segment that crosses faces is one segment).
        long segments = 0;
        // Face crossings walked after a read to find the environment (only where the scene
        // has one).
        long env_crossings = 0;
    };

    class FieldReader {
    public:
        // The cells twice (one set for the world's camera and shadow rays, one walked
        // here); u and xu by entry and what each entry cannot hold of them (D_dir, D_pos,
        // radiances, a channel: the solve's products, 6.2); g; e (0: never read; infinity:
        // read at the first face).
        FieldReader(const Scene& scene, const Interface& itf,
                    std::vector<std::unique_ptr<Cell>> world_cells,
                    std::vector<std::unique_ptr<Cell>> cells, std::vector<Colour> u,
                    std::vector<Colour> xu, std::vector<Colour> D_dir,
                    std::vector<Colour> D_pos, int g, Real e);

        // The fall of a point reader's density over a square piece seen head-on at t sides:
        // b_pos(t) = 1 - (t^2 / (t^2 + 1/2))^(3/2) (section 7).
        static Real b_pos(Real t);

        // The pixel (i, j): its value, and the standard error of the E_ind lattice's mean
        // taken as independent samples (a guide to its noise).
        Colour pixel(int i, int j, Colour* error, FieldReadStats& stats) const;

        // For checks: the traced estimator's own estimate of pixel (i, j), the mean of
        // `samples` paths, written on this read's walk with e as given: at p one emitter
        // point and one direction drawn by the numbers the traced estimator draws (keyed by
        // pixel, sample, event, purpose), the walk as in E_ind. With e = 0 it must equal
        // render(World) on the same scene path by path, to rounding.
        Colour pixel_paths(int i, int j, int samples, FieldReadStats& stats) const;

    private:
        // E_dir at a surface event by a g x g lattice on every emitter, jittered by numbers
        // keyed by the pixel.
        Colour direct_lattice(const PathEvent& at, std::uint64_t pixel,
                              FieldReadStats& stats) const;
        // E_dir at a surface event by one emitter point drawn by area (keyed).
        Colour direct_one(const PathEvent& at, std::uint64_t stream, std::uint64_t sample,
                          int event, FieldReadStats& stats) const;
        // The radiance arriving at p from direction d, carried by light that has met a
        // surface: the walk from p (an event of cell c) along d, reading by the boundary
        // with the number e and the reader's light Lp.
        Colour indirect(const PathEvent& from, Vec3 d, std::uint64_t stream,
                        std::uint64_t sample, Real e, Colour Lp,
                        FieldReadStats& stats) const;
        // L(p) = (E_dir + E_ind of the bare field) / pi for the lines of directions ds:
        // each read at its first face (e = inf); its cost in the stats' bare counts.
        Colour reader_light(const PathEvent& p, Colour E_dir, const std::vector<Vec3>& ds,
                            std::uint64_t stream, FieldReadStats& stats) const;
        // The mean radiance of the field at an entry: flux / measure.
        Colour radiance(const std::vector<Colour>& field, int entry) const;

        const Scene& scene_;
        const Interface& itf_;
        World world_;
        std::vector<std::unique_ptr<Cell>> cells_;
        FacesAcross across_;
        // The regions' tree: the first region a line enters, the region across a face.
        std::unique_ptr<RegionIndex> index_;
        std::vector<Colour> u_, xu_;
        std::vector<Colour> D_dir_, D_pos_;
        int g_;
        Real e_;
    };

}  // namespace bolt
