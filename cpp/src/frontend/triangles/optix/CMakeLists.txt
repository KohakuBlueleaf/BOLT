# frontend/triangles/optix: the builder's walks of the line-built cells on NVIDIA GPUs (BOLT_WITH_GPU_BUILDER),
# single precision, the same walks as the host's (device_walks.hpp), the nearest piece traced by OptiX. It needs a
# CUDA toolkit and the OptiX SDK's headers (OptiX_INSTALL_DIR, the directory that holds include/optix.h);
# CMAKE_CUDA_ARCHITECTURES is the user's (89 when not given).
if(NOT OptiX_INSTALL_DIR)
    message(FATAL_ERROR "BOLT_WITH_GPU_BUILDER needs OptiX_INSTALL_DIR (the OptiX SDK, holding include/optix.h)")
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
set(CMAKE_CUDA_STANDARD 17)

# The walks' OptiX programs, compiled to PTX and loaded by walk_structures.cpp.
add_library(bolt_optix_walk_programs OBJECT ${BOLT_ROOT}/src/frontend/triangles/optix/walk_programs.cu)
set_property(TARGET bolt_optix_walk_programs PROPERTY CUDA_PTX_COMPILATION ON)
target_include_directories(bolt_optix_walk_programs PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
target_compile_definitions(bolt_optix_walk_programs PRIVATE BOLT_REAL=float)
target_compile_options(bolt_optix_walk_programs PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false --expt-relaxed-constexpr>)

add_library(bolt_frontend_triangles_optix_fp32 STATIC ${BOLT_ROOT}/src/frontend/triangles/optix/walk_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk_structures.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/in_face_grid.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/post_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/piece_grids.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/post_host.cpp)
target_include_directories(bolt_frontend_triangles_optix_fp32 PUBLIC ${BOLT_ROOT}/include)
target_include_directories(bolt_frontend_triangles_optix_fp32 PRIVATE ${OptiX_INSTALL_DIR}/include)
# The project's warnings for the host sources (nvcc's own host pass writes line markers -Wpedantic refuses).
set_property(TARGET bolt_frontend_triangles_optix_fp32 PROPERTY COMPILE_OPTIONS
             "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# No contraction into fused multiply-adds: the device rounds each product as the host does.
target_compile_options(bolt_frontend_triangles_optix_fp32 PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr>)
target_compile_definitions(bolt_frontend_triangles_optix_fp32 PRIVATE
                           BOLT_OPTIX_WALK_PTX="$<TARGET_OBJECTS:bolt_optix_walk_programs>")
add_dependencies(bolt_frontend_triangles_optix_fp32 bolt_optix_walk_programs)
target_link_libraries(bolt_frontend_triangles_optix_fp32 PUBLIC bolt_frontend_triangles_fp32 CUDA::cudart)

add_executable(build_field_gpu ${BOLT_ROOT}/apps/frontend/triangles/build_field_gpu.cpp)
target_link_libraries(build_field_gpu PRIVATE bolt_frontend_triangles_optix_fp32 bolt_backend_assembly_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(build_field_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
