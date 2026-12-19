#pragma once
namespace bolt {
    class Carrier;
    class Channels;
    struct AssembledScene;
    struct Operators;
    struct KeptCounts;
}  // namespace bolt
#include "bolt/unified/kept_arena.hpp"

namespace bolt::resident {
    // One scene binding. Its immutable image is assembled before the clock;
    // only submit copies it. Channel geometry arrives separately after submit.
    struct SceneTables;
    std::shared_ptr<SceneTables> prepare(const Carrier&, const AssembledScene&, const Operators&,
                                         const std::vector<char>&, const KeptCounts&, int device,
                                         std::shared_ptr<SceneImage> image = {});
    std::shared_ptr<KeptArena> workspace(SceneTables&);
    CUevent_st* submit(SceneTables&, CUstream_st* stream = nullptr);
    void start_pilot(SceneTables&, const Carrier&, const Channels&, CUevent_st*);
    inline thread_local SceneTables* scene_binding = nullptr;
    struct SceneScope {
        SceneTables* previous;
        explicit SceneScope(SceneTables* scene) : previous(std::exchange(scene_binding, scene)) {}
        ~SceneScope() { scene_binding = previous; }
    };
}  // namespace bolt::resident
