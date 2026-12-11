# frontend/medium: the kind of cell made of a homogeneous medium filling a convex region.
bolt_module(frontend/medium bolt_unified bolt_geometry bolt_material bolt_scene)

bolt_check(frontend/medium medium_cell bolt_frontend_medium bolt_backend_assembly)

bolt_app(frontend/medium fog_kind bolt_frontend_medium bolt_frontend_handmade bolt_backend_frame
         bolt_backend_carry bolt_backend_assembly bolt_backend_solve bolt_backend_lamp
         bolt_backend_read bolt_earlier_read bolt_io bolt_scene)
foreach(T ${BOLT_TYPES})
    target_include_directories(fog_kind_${T} PRIVATE ${BOLT_ROOT}/checks)
endforeach()

bolt_check(frontend/medium medium_room bolt_frontend_medium bolt_frontend_handmade bolt_backend_frame
           bolt_backend_carry bolt_backend_assembly bolt_backend_solve bolt_backend_read
           bolt_earlier_read bolt_scene)
