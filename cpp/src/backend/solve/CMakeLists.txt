# backend/solve: the cells' operators on the assembly's entries and the solve of the field.
bolt_module(backend/solve bolt_backend_assembly bolt_backend_channels bolt_unified)

# The solve's loop on an NVIDIA GPU (single precision only): src/backend/solve/cuda/.
if(BOLT_WITH_CUDA_SOLVE)
    add_library(bolt_backend_solve_cuda STATIC ${BOLT_ROOT}/src/backend/solve/cuda/cuda_solver.cu
                ${BOLT_ROOT}/src/backend/solve/cuda/setup_gpu.cu)
    target_include_directories(bolt_backend_solve_cuda PUBLIC ${BOLT_ROOT}/include)
    target_compile_options(bolt_backend_solve_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
    set_target_properties(bolt_backend_solve_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON
                          CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(bolt_backend_solve_cuda PUBLIC CUDA::cudart CUDA::cublas)
    target_compile_definitions(bolt_backend_solve_fp32 PUBLIC BOLT_CUDA_SOLVE)
    target_link_libraries(bolt_backend_solve_fp32 PUBLIC bolt_backend_solve_cuda)
    # The replay of a snapshot of the GPU solve (BOLT_GPU_DUMP), without the frame.
    add_executable(solve_replay apps/backend/solve/solve_replay.cpp)
    target_link_libraries(solve_replay PRIVATE bolt_backend_solve_cuda)
endif()

# The property programs (apps/backend/solve/properties/).
bolt_property(backend/solve/properties source_ledger bolt_backend_frame bolt_backend_solve bolt_backend_lamp
               bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade)
