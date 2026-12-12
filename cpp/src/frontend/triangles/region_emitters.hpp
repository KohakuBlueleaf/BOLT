// The emitters of a triangle region and its source (private to frontend/triangles): the
// pieces whose material emits and does not reflect by a sharp branch, in the forms
// docs/implementation.md 5.1 asks of a source.
//   emit(k, of, u, v)  a line carrying light: an emitter chosen by its power, a point on
//                      it uniform in area, a direction with density cos / pi about the
//                      normal of the side it emits from (a two-sided emitter is two, one
//                      a side, each with the radiance and the power of its own); weight power / (of p), p the emitter's share of the
//                      power. A piece that lies in a face starts on it (Line::face), any
//                      other leaves its own surface (start LEAVE, the handle of the
//                      emitter's event: no ray is moved off it).
//   toward(x, u)       the emitter chosen by its power, a point on it uniform in the
//                      solid angle it subtends at x (Arvo's map), density in solid angle:
//                      bounded however close the emitter is. An emitter that x is not in
//                      front of has density 0.
// A mirror that emits is met by lines only (docs/implementation.md 11): it is no source
// here, its emission is the value of its event. A sharp emitter is never drawn by a
// connection.
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "region_content.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/abilities.hpp"
#include "bolt/unified/source.hpp"

namespace bolt {

    namespace detail {

        struct Emitter {
            int piece = -1;
            // The emitter's coverage at a point (13.5): a partly covered emitter emits a Le.
            std::function<Real(Vec3)> cover;
            // The piece in the cell's frame, its radiance, and its power over pi
            // (area x radiance, a channel each).
            Piece pc;
            Colour radiance{};
            Real area = 0.0;
            // The side it emits from: the front (false) or, for a two-sided surface (a
            // surface of a two-sided triangle that lies in no face), the back, which is an
            // emitter of its own with the corners 1 and 2 swapped and the normal turned.
            // `p` the corners counter-clockwise about `normal`.
            bool back = false;
            std::array<Vec3, 3> p;
            Vec3 normal{};
        };

        class EmitterSet {
        public:
            EmitterSet(const Scene& scene, const RegionContent& content);

            bool empty() const { return list_.empty(); }
            const std::vector<Emitter>& list() const { return list_; }

            // The source of the cell and what it says of its emitters (the abilities'
            // data).
            Source source(std::shared_ptr<const EmitterSet> self) const;
            void describe(Abilities* abilities) const;

        private:
            // The emitter chosen by the number x (cumulative power) and the number
            // remapped to [0, 1) within it.
            int pick(Real x, Real* within) const;

            std::vector<Emitter> list_;
            // The cumulative power (the sum of the channels), by emitter, over the total.
            std::vector<Real> cumulative_;
            Real total_ = 0.0;
        };

    }  // namespace detail

}  // namespace bolt
