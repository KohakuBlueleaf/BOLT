# frontend/emitter: the kind of cell that is only a source.
bolt_module(frontend/emitter bolt_frontend_common)

bolt_check(frontend/emitter emitter_cells bolt_frontend_emitter bolt_frontend_handmade
           bolt_backend_assembly)
bolt_check(frontend/emitter emitter_pictures bolt_backend_frame bolt_frontend_emitter
           bolt_frontend_handmade bolt_backend_carry bolt_backend_lamp bolt_backend_read
           bolt_backend_solve bolt_io)
target_compile_definitions(check_emitter_pictures PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")

bolt_app(frontend/emitter render_emitter bolt_backend_frame bolt_frontend_emitter bolt_frontend_handmade
         bolt_backend_carry bolt_backend_lamp bolt_backend_read bolt_backend_solve bolt_io)
foreach(T ${BOLT_TYPES})
    target_include_directories(render_emitter_${T} PRIVATE ${BOLT_ROOT}/checks)
endforeach()
