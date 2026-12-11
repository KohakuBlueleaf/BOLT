// What the opacity, the clear coat and the normal map of a scene's materials must satisfy
// (docs/implementation.md 1.2, 13.5, 13.6), and the sentence a stage that does not read them yet refuses with.
#pragma once

#include <string>

#include "bolt/scene/types.hpp"

namespace bolt {

    // Throws std::invalid_argument naming the material and the fault: an alpha factor or a
    // cutoff outside [0, 1]; a coat factor or roughness outside [0, 1]; a normal scale that is not finite;
    // a texture index (of the base colour, the
    // opacity, the coat's factor or roughness, the normal map) that is not a texture of the
    // scene. What a stage can build over what (a coat over a mirror or a dielectric) is that
    // stage's refusal, not this rule's.
    void validate_materials(const Scene& scene);

    // "" when no material a triangle uses carries what the asking stage does not read; else one
    // sentence naming the materials ("scene S: materials 3, 4 have an alpha mode MASK or BLEND,
    // materials 7 a clear coat, materials 8 a normal texture: not read yet by this stage"). The
    // flags say what the asking stage reads: a stage that reads none passes false, false, false and
    // is refused by any material that has one of them.
    std::string unread_materials(const Scene& scene, bool reads_opacity, bool reads_coat,
                                 bool reads_normal);

}  // namespace bolt
