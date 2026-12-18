# pathtracer/optix: the second realisation of the reference tracer, on NVIDIA OptiX (docs/implementation.md 7):
# optional (BOLT_WITH_OPTIX), built on the single-precision libraries (Real is float on the host and the device alike). It needs a CUDA toolkit and the OptiX
# SDK's headers at OptiX_INSTALL_DIR (given by the user; no SDK file is in this repository).
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT OptiX_INSTALL_DIR)
    message(FATAL_ERROR "BOLT_WITH_OPTIX needs OptiX_INSTALL_DIR (the directory that holds include/optix.h)")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

set(CMAKE_CUDA_STANDARD 17)
# The device programs, to PTX, one module for each variant of the features (device_programs.cu F_*): a variant is the set of
# features whose code it holds (bits: 1 law, 2 textures, 4 sharp events, 8 partial coverage, 16 lamps, 32 plane-mates); the host
# loads the first variant that holds the scene's features. Listed from the smallest; 63 holds everything. (A variant of 55, without
# partial coverage, ran 10 % slower than 63 on the scenes it would serve, so it is not listed: a measured choice, not a rule.)
set(BOLT_OPTIX_VARIANT_MASKS 0 32 33 37 63)
set(BOLT_OPTIX_VARIANTS "")
foreach(mask IN LISTS BOLT_OPTIX_VARIANT_MASKS)
    set(tgt bolt_optix_programs_${mask})
    add_library(${tgt} OBJECT ${BOLT_ROOT}/src/pathtracer/optix/device_programs.cu)
    set_property(TARGET ${tgt} PROPERTY CUDA_PTX_COMPILATION ON)
    target_include_directories(${tgt} PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
    target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false>)
    set(bit 1)
    foreach(feature LAW TEX SHARP COVER LAMPS MATES)
        math(EXPR held "${mask} & ${bit}")
        if(held EQUAL 0)
            target_compile_definitions(${tgt} PRIVATE BOLT_NO_${feature})
        endif()
        math(EXPR bit "${bit} * 2")
    endforeach()
    string(APPEND BOLT_OPTIX_VARIANTS "${mask}:$<TARGET_OBJECTS:${tgt}>|")
endforeach()

# The host side.
add_library(bolt_pathtracer_optix STATIC ${BOLT_ROOT}/src/pathtracer/optix/optix_control.cpp
            ${BOLT_ROOT}/src/pathtracer/optix/merge_partials.cu)
target_include_directories(bolt_pathtracer_optix PRIVATE ${BOLT_ROOT}/include)
# Single precision is single everywhere: a literal without a suffix is a float, and no product is fused into a sum (the compensated
# sums rely on every rounding being made).
target_compile_options(bolt_pathtracer_optix PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsingle-precision-constant -ffp-contract=off>
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xcompiler=-Wno-pedantic>)
target_include_directories(bolt_pathtracer_optix PUBLIC ${OptiX_INSTALL_DIR}/include)
target_compile_definitions(bolt_pathtracer_optix PRIVATE BOLT_OPTIX_VARIANTS="${BOLT_OPTIX_VARIANTS}")
target_link_libraries(bolt_pathtracer_optix PUBLIC bolt_pathtracer_fp32 CUDA::cudart)
foreach(mask IN LISTS BOLT_OPTIX_VARIANT_MASKS)
    add_dependencies(bolt_pathtracer_optix bolt_optix_programs_${mask})
endforeach()

add_executable(render_control_optix ${BOLT_ROOT}/apps/pathtracer/render_control_optix.cpp)
set_target_properties(render_control_optix PROPERTIES OUTPUT_NAME render_control_optix)
target_compile_options(render_control_optix PRIVATE -fsingle-precision-constant -ffp-contract=off)
target_link_libraries(render_control_optix PRIVATE bolt_pathtracer_optix bolt_io_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(render_control_optix PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
