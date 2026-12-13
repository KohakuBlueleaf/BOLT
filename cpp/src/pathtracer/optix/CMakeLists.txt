# pathtracer/optix: the second realisation of the reference tracer, on NVIDIA OptiX (docs/implementation.md 7):
# optional (BOLT_WITH_OPTIX), its host side is built with the double-precision real type (the scene is made in double, as the control reads it, and converted to single
# precision for the device). It needs a CUDA toolkit and the OptiX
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
# The device programs, to PTX.
add_library(bolt_optix_programs OBJECT ${BOLT_ROOT}/src/pathtracer/optix/device_programs.cu)
set_property(TARGET bolt_optix_programs PROPERTY CUDA_PTX_COMPILATION ON)
target_include_directories(bolt_optix_programs PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
target_compile_options(bolt_optix_programs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false>)

# The host side.
add_library(bolt_pathtracer_optix STATIC ${BOLT_ROOT}/src/pathtracer/optix/optix_control.cpp)
target_include_directories(bolt_pathtracer_optix PUBLIC ${OptiX_INSTALL_DIR}/include)
target_compile_definitions(bolt_pathtracer_optix PRIVATE BOLT_OPTIX_PTX="$<TARGET_OBJECTS:bolt_optix_programs>")
target_link_libraries(bolt_pathtracer_optix PUBLIC bolt_pathtracer_fp64 CUDA::cudart)
add_dependencies(bolt_pathtracer_optix bolt_optix_programs)

add_executable(render_control_optix ${BOLT_ROOT}/apps/pathtracer/render_control_optix.cpp)
set_target_properties(render_control_optix PROPERTIES OUTPUT_NAME render_control_optix)
target_link_libraries(render_control_optix PRIVATE bolt_pathtracer_optix bolt_io_fp64 bolt_scene_fp64 bolt_core_fp64)
target_compile_definitions(render_control_optix PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
