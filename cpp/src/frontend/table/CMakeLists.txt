# frontend/table: the kind of cell that is only a table.
bolt_module(frontend/table bolt_frontend_common bolt_backend_assembly)

bolt_check(frontend/table table_cells bolt_frontend_table bolt_frontend_handmade)

bolt_app(frontend/table render_table bolt_backend_frame bolt_frontend_table bolt_frontend_handmade
         bolt_backend_carry bolt_backend_lamp bolt_backend_read bolt_backend_solve
         bolt_backend_assembly bolt_io)
foreach(T ${BOLT_TYPES})
    target_include_directories(render_table_${T} PRIVATE ${BOLT_ROOT}/checks)
endforeach()

bolt_check(frontend/table table_room bolt_backend_frame bolt_frontend_table bolt_frontend_handmade
           bolt_backend_carry bolt_backend_lamp bolt_backend_read bolt_backend_solve
           bolt_backend_assembly bolt_io)
target_compile_definitions(check_table_room PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
