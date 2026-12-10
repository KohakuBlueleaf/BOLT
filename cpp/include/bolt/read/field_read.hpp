// The field read (docs/implementation.md 7; READ, EIND): a camera ray to its first surface
// event p; L = Le(p) + (rho / pi) (E_dir + E_ind), E_dir by a lattice of points on every
// emitter with shadow rays through the cells, E_ind by a g x g lattice of directions about
// the normal, each walked by the contract and reading the solved field u where it crosses
// a face, unless the near rule sends it on as a ray. Under an environment (4.1) a line
// that reaches the sink brings L_env back, and after a read the line goes on to its first
// surface event or the sink.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/cells/cell.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/interface/interface.hpp"
#include "bolt/read/world.hpp"

namespace bolt {

    struct FieldReadStats {
        long reads = 0, near_passes = 0, unreadable = 0, sinks = 0, cuts = 0, absorbed = 0;
        long shadow_rays = 0;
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
        // here); u and xu by entry (the solve's products); g; c_near (infinity: never
        // read).
        FieldReader(const Scene& scene, const Interface& itf,
                    std::vector<std::unique_ptr<Cell>> world_cells,
                    std::vector<std::unique_ptr<Cell>> cells, std::vector<Colour> u,
                    std::vector<Colour> xu, int g, double c_near);

        // The pixel (i, j): its value, and the standard error of the E_ind lattice's mean
        // taken as independent samples (a guide to its noise).
        Colour pixel(int i, int j, Colour* error, FieldReadStats& stats) const;

        // For checks: the traced estimator's own estimate of pixel (i, j), the mean of
        // `samples` paths, written on this read's walk with c_near as given: at p one
        // emitter point and one direction drawn by the numbers the traced estimator draws
        // (keyed by pixel, sample, event, purpose), the walk as in E_ind. With c_near = inf it
        // must equal render(World) on the same scene path by path, to rounding.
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
        // surface: the walk from p (an event of cell c) along d.
        Colour indirect(const PathEvent& from, Vec3 d, std::uint64_t stream,
                        std::uint64_t sample, FieldReadStats& stats) const;
        // The mean radiance of the field at an entry: flux / measure.
        Colour radiance(const std::vector<Colour>& field, int entry) const;

        const Scene& scene_;
        const Interface& itf_;
        World world_;
        std::vector<std::unique_ptr<Cell>> cells_;
        FacesAcross across_;
        std::vector<Colour> u_, xu_;
        int g_;
        double c_near_;
    };

}  // namespace bolt
