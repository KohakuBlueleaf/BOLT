# frontend/table: the kind of cell that is only a table.
bolt_module(frontend/table bolt_frontend_common bolt_backend_assembly)

bolt_app(frontend/table render_table bolt_backend_frame bolt_frontend_table bolt_frontend_handmade
         bolt_backend_carry bolt_backend_lamp bolt_backend_read bolt_backend_solve
         bolt_backend_assembly bolt_io)

