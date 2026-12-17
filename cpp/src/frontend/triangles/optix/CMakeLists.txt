# frontend/triangles/optix: the builder's walks of the line-built cells on NVIDIA GPUs (BOLT_WITH_GPU_BUILDER),
# single precision, the same walks as the host's (device_walks.hpp). It needs a CUDA toolkit; CMAKE_CUDA_ARCHITECTURES
# is the user's (89 when not given).
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
set(CMAKE_CUDA_STANDARD 17)

add_library(bolt_frontend_triangles_optix_fp32 STATIC ${BOLT_ROOT}/src/frontend/triangles/optix/walk_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/in_face_grid.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/post_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/piece_grids.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/post_host.cpp)
target_include_directories(bolt_frontend_triangles_optix_fp32 PUBLIC ${BOLT_ROOT}/include)
# The project's warnings for the host sources (nvcc's own host pass writes line markers -Wpedantic refuses).
set_property(TARGET bolt_frontend_triangles_optix_fp32 PROPERTY COMPILE_OPTIONS
             "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# No contraction into fused multiply-adds: the device rounds each product as the host does.
target_compile_options(bolt_frontend_triangles_optix_fp32 PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr>)
target_link_libraries(bolt_frontend_triangles_optix_fp32 PUBLIC bolt_frontend_triangles_fp32 CUDA::cudart)

add_executable(build_field_gpu ${BOLT_ROOT}/apps/frontend/triangles/build_field_gpu.cpp)
target_link_libraries(build_field_gpu PRIVATE bolt_frontend_triangles_optix_fp32 bolt_backend_assembly_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(build_field_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")

# The nearest-hit batch on OptiX's traversal (optix_nearest.hpp), its comparison with the CUDA search
# (compare_nearest), and the walks on OptiX (build_field_gpu walker=optix, a temporary comparison with the CUDA
# kernel's), when the OptiX SDK's headers are given (OptiX_INSTALL_DIR, the directory that holds include/optix.h).
if(OptiX_INSTALL_DIR)
    add_library(bolt_optix_nearest_programs OBJECT ${BOLT_ROOT}/src/frontend/triangles/optix/optix_nearest_programs.cu)
    add_library(bolt_optix_walk_programs OBJECT ${BOLT_ROOT}/src/frontend/triangles/optix/optix_walk_programs.cu)
    foreach(programs bolt_optix_nearest_programs bolt_optix_walk_programs)
        set_property(TARGET ${programs} PROPERTY CUDA_PTX_COMPILATION ON)
        target_include_directories(${programs} PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
        target_compile_definitions(${programs} PRIVATE BOLT_REAL=float)
        target_compile_options(${programs} PRIVATE
                               $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false --expt-relaxed-constexpr>)
    endforeach()

    target_sources(bolt_frontend_triangles_optix_fp32 PRIVATE
                   ${BOLT_ROOT}/src/frontend/triangles/optix/optix_nearest.cpp
                   ${BOLT_ROOT}/src/frontend/triangles/optix/optix_nearest_kernels.cu)
    target_include_directories(bolt_frontend_triangles_optix_fp32 PUBLIC ${OptiX_INSTALL_DIR}/include)
    target_compile_definitions(bolt_frontend_triangles_optix_fp32 PRIVATE BOLT_OPTIX_WALKER
                               BOLT_OPTIX_NEAREST_PTX="$<TARGET_OBJECTS:bolt_optix_nearest_programs>"
                               BOLT_OPTIX_WALK_PTX="$<TARGET_OBJECTS:bolt_optix_walk_programs>")
    target_compile_definitions(build_field_gpu PRIVATE BOLT_OPTIX_WALKER)
    add_dependencies(bolt_frontend_triangles_optix_fp32 bolt_optix_nearest_programs bolt_optix_walk_programs)

    add_library(bolt_frontend_triangles_optix_nearest_fp32 STATIC
                ${BOLT_ROOT}/src/frontend/triangles/optix/nearest_compare.cu)
    target_compile_options(bolt_frontend_triangles_optix_nearest_fp32 PRIVATE
                           $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr>)
    target_link_libraries(bolt_frontend_triangles_optix_nearest_fp32 PUBLIC bolt_frontend_triangles_optix_fp32)
    set_property(TARGET bolt_frontend_triangles_optix_nearest_fp32 PROPERTY CUDA_STANDARD 20)

    add_executable(compare_nearest ${BOLT_ROOT}/apps/frontend/triangles/compare_nearest.cpp)
    target_link_libraries(compare_nearest PRIVATE bolt_frontend_triangles_optix_nearest_fp32 bolt_backend_assembly_fp32
                          bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
endif()
