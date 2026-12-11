# frontend/analytic: surfaces given by a formula, traced exactly.
bolt_module(frontend/analytic bolt_frontend_common bolt_material)

bolt_check(frontend/analytic analytic_cells bolt_frontend_analytic bolt_frontend_empty
           bolt_frontend_handmade bolt_backend_assembly)
bolt_check(frontend/analytic analytic_pictures bolt_frontend_analytic bolt_frontend_empty
           bolt_frontend_handmade bolt_backend_carry bolt_backend_read)

bolt_app(frontend/analytic render_analytic bolt_backend_frame bolt_frontend_analytic bolt_frontend_empty
         bolt_frontend_handmade bolt_backend_carry bolt_backend_lamp bolt_backend_read
         bolt_backend_solve bolt_io)
foreach(T ${BOLT_TYPES})
    target_include_directories(render_analytic_${T} PRIVATE ${BOLT_ROOT}/checks)
endforeach()
