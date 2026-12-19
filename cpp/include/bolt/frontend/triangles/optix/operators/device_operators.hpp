// prepare_operators' spreads, ray shares and sparse blocks made on an NVIDIA GPU (CUDA) from the builds that
// device_fields left there (backend/solve/operator_maker.hpp). Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once
#include <functional>
#include <memory>
#include <vector>

#include "bolt/backend/solve/operator_maker.hpp"
#include "bolt/frontend/triangles/optix/post/device_fields.hpp"

namespace bolt {

    // The maker over `kept`, whose run's builds are `walked` (in device_fields' order); `complete` returns once the
    // builds hold their exits (bring_exits' thread joined).
    std::unique_ptr<OperatorMaker> device_operator_maker(std::shared_ptr<DeviceProduct> kept,
                                                         std::vector<const BuiltFieldPart*> walked,
                                                         std::function<void()> complete);

}  // namespace bolt
