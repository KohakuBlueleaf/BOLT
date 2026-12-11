# frontend/empty: the empty space as a cell, with its sources.
bolt_module(frontend/empty bolt_unified bolt_scene)

bolt_check(frontend/empty empty_sources bolt_frontend_empty bolt_frontend_handmade
           bolt_backend_carry bolt_backend_lamp bolt_backend_read)

bolt_check(frontend/empty scene_lamps bolt_frontend_empty bolt_frontend_triangles bolt_scene)

bolt_app(frontend/empty render_sources bolt_backend_frame bolt_frontend_empty bolt_frontend_handmade
         bolt_backend_carry bolt_backend_lamp bolt_backend_read bolt_backend_solve bolt_io)
foreach(T ${BOLT_TYPES})
    target_include_directories(render_sources_${T} PRIVATE ${BOLT_ROOT}/checks)
endforeach()
