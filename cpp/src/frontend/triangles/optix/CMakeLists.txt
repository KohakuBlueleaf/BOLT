# frontend/triangles/optix: the builder's walks of the line-built cells on NVIDIA GPUs (BOLT_WITH_GPU_BUILDER),
# single precision, the same walks as the host's (device_walks.hpp), the nearest piece traced by OptiX. It needs a
# CUDA toolkit and the OptiX SDK's headers (OptiX_INSTALL_DIR, the directory that holds include/optix.h);
# CMAKE_CUDA_ARCHITECTURES is the user's (89 when not given).
# walk/: the walks (their arrays, the OptiX programs and structures, the in-face grids, the scene's inputs held on the
# device, the starting lines drawn on the device); post/: the field parts made from the walked runs on the device;
# operators/: the operators' ray shares and sparse blocks made from the post's product on the device;
# empty/: the empty space's table (backend/empty's) made on the device; device_memory.hpp: the device blocks all use.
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
add_library(bolt_optix_walk_programs OBJECT ${BOLT_ROOT}/src/frontend/triangles/optix/walk/walk_programs.cu)
set_property(TARGET bolt_optix_walk_programs PROPERTY CUDA_PTX_COMPILATION ON)
target_include_directories(bolt_optix_walk_programs PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
target_compile_definitions(bolt_optix_walk_programs PRIVATE BOLT_REAL=float)
target_compile_options(bolt_optix_walk_programs PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false --expt-relaxed-constexpr>)

# The empty space's table's, loaded by table_rays.cpp.
add_library(bolt_optix_table_programs OBJECT ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_rays.cu)
set_property(TARGET bolt_optix_table_programs PROPERTY CUDA_PTX_COMPILATION ON)
target_include_directories(bolt_optix_table_programs PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
target_compile_definitions(bolt_optix_table_programs PRIVATE BOLT_REAL=float)
target_compile_options(bolt_optix_table_programs PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false --expt-relaxed-constexpr>)

# The landing rule's lines', loaded by operators/land_rays.cpp.
add_library(bolt_optix_land_programs OBJECT ${BOLT_ROOT}/src/frontend/triangles/optix/operators/land_rays.cu)
set_property(TARGET bolt_optix_land_programs PROPERTY CUDA_PTX_COMPILATION ON)
target_include_directories(bolt_optix_land_programs PRIVATE ${BOLT_ROOT}/include ${OptiX_INSTALL_DIR}/include)
target_compile_definitions(bolt_optix_land_programs PRIVATE BOLT_REAL=float)
target_compile_options(bolt_optix_land_programs PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --fmad=false --expt-relaxed-constexpr>)

add_library(bolt_frontend_triangles_optix_fp32 STATIC ${BOLT_ROOT}/src/frontend/triangles/optix/walk/walk_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk/walk_structures.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk/walk_inputs.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk/start_lines.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk/in_face_grid.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/walk/walk_order.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/post/post_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/post/piece_grids.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/post/post_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/operators/operator_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/operators/operator_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/operators/bundle_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/operators/land_rays.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/neighbours/neighbours.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/neighbours/neighbours_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/group_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/group_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/cut_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/cut_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/kept_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/kept_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/marks_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/section_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/section_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/polygons_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/polygons_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/triangles_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/twice_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/own/twice_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/supports/merge_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/supports/merge_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/pieces/piece_items.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/pieces/piece_fragments.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/pieces/piece_joins.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/pieces/piece_order.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/pieces/pieces_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/pieces/pieces_hold.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/handover/handover_kernel.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/handover/handover_host.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/device_steps.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_reach.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_nodes.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_sums.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_surfaces.cu
            ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_rays.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/optix_context.cpp
            ${BOLT_ROOT}/src/frontend/triangles/optix/empty/table_host.cpp)
target_include_directories(bolt_frontend_triangles_optix_fp32 PUBLIC ${BOLT_ROOT}/include)
target_include_directories(bolt_frontend_triangles_optix_fp32 PRIVATE ${OptiX_INSTALL_DIR}/include)
# The project's warnings for the host sources (nvcc's own host pass writes line markers -Wpedantic refuses).
set_property(TARGET bolt_frontend_triangles_optix_fp32 PROPERTY COMPILE_OPTIONS
             "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# No contraction into fused multiply-adds: the device rounds each product as the host does.
target_compile_options(bolt_frontend_triangles_optix_fp32 PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -lineinfo --expt-relaxed-constexpr>)
target_compile_definitions(bolt_frontend_triangles_optix_fp32 PRIVATE
                           BOLT_OPTIX_WALK_PTX="$<TARGET_OBJECTS:bolt_optix_walk_programs>"
                           BOLT_OPTIX_TABLE_PTX="$<TARGET_OBJECTS:bolt_optix_table_programs>"
                           BOLT_OPTIX_LAND_PTX="$<TARGET_OBJECTS:bolt_optix_land_programs>")
add_dependencies(bolt_frontend_triangles_optix_fp32 bolt_optix_walk_programs bolt_optix_table_programs
                 bolt_optix_land_programs)
target_link_libraries(bolt_frontend_triangles_optix_fp32 PUBLIC bolt_frontend_triangles_fp32 bolt_backend_empty_fp32 CUDA::cudart)

add_executable(build_field_gpu ${BOLT_ROOT}/apps/frontend/triangles/build_field_gpu.cpp)
target_link_libraries(build_field_gpu PRIVATE bolt_frontend_triangles_optix_fp32 bolt_backend_assembly_fp32
                      bolt_backend_solve_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(build_field_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")

add_executable(empty_table_gpu ${BOLT_ROOT}/apps/frontend/triangles/empty_table_gpu.cpp)
target_link_libraries(empty_table_gpu PRIVATE bolt_frontend_triangles_optix_fp32 bolt_backend_assembly_fp32
                      bolt_unified_fp32 bolt_scene_fp32 bolt_core_fp32)
target_compile_definitions(empty_table_gpu PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
