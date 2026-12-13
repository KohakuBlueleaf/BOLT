# pathtracer: the reference path tracer: the control path tracer (path tracing over all surfaces), the traced
# estimator through the cells, the light particles and their count by entry, the stored reference of a scene.
bolt_module(pathtracer bolt_frontend_triangles bolt_backend_interface bolt_material bolt_scene)

bolt_property(pathtracer/properties invariance bolt_pathtracer)
bolt_property(pathtracer/properties particles_ledger bolt_pathtracer)
bolt_property(pathtracer/properties furnace bolt_pathtracer)
bolt_property(pathtracer/properties furnace_crossings bolt_pathtracer bolt_scene)
bolt_property(pathtracer/properties direct_forms bolt_pathtracer)
bolt_property(pathtracer/properties environment bolt_pathtracer)
bolt_property(pathtracer/properties medium bolt_pathtracer bolt_material bolt_scene)
bolt_property(pathtracer/properties rough_control bolt_pathtracer)

bolt_app(pathtracer render_control bolt_pathtracer bolt_io)
bolt_app(pathtracer render_traced bolt_pathtracer bolt_io)
bolt_app(pathtracer control_segments bolt_pathtracer bolt_scene)
bolt_app(pathtracer stage_times bolt_pathtracer bolt_scene)
bolt_app(pathtracer render_reference bolt_pathtracer bolt_io bolt_scene)
bolt_app(pathtracer render_reference_caustic bolt_pathtracer bolt_io bolt_scene)
bolt_property(pathtracer/properties glass_control bolt_pathtracer)
bolt_property(pathtracer/properties frosted_control bolt_pathtracer)
bolt_property(pathtracer/properties particles_laws bolt_pathtracer bolt_scene)
bolt_property(pathtracer/properties particles_ledger_rough bolt_pathtracer bolt_scene)
bolt_property(pathtracer/properties particles_ledger_glass bolt_pathtracer bolt_scene)
bolt_app(pathtracer rough_entry_truth bolt_pathtracer bolt_scene bolt_backend_assembly
         bolt_frontend_triangles)
bolt_property(pathtracer/properties shading_control bolt_pathtracer)
bolt_app(pathtracer reference_store bolt_pathtracer)

# The OptiX realisation of the control (optional: needs a CUDA toolkit and the OptiX SDK's headers).
option(BOLT_WITH_OPTIX "Build the OptiX realisation of the reference tracer" OFF)
if(BOLT_WITH_OPTIX)
    if(NOT BOLT_RESEARCH_FP64)
        message(FATAL_ERROR "BOLT_WITH_OPTIX is built on the double-precision libraries: it needs -DBOLT_RESEARCH_FP64=ON")
    endif()
    include(${BOLT_ROOT}/src/pathtracer/optix/CMakeLists.txt)
endif()
