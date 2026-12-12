# backend/solve: the cells' operators on the assembly's entries and the solve of the field.
bolt_module(backend/solve bolt_backend_assembly bolt_backend_channels bolt_unified)

bolt_check(backend/solve fieldsolve_operators bolt_backend_solve bolt_frontend_handmade)
bolt_check(backend/solve fieldsolve_solve bolt_backend_frame bolt_backend_solve bolt_backend_lamp
           bolt_backend_carry bolt_frontend_handmade)
bolt_check(backend/solve fieldsolve_differences bolt_backend_solve bolt_backend_lamp
           bolt_backend_carry bolt_frontend_handmade)
bolt_check(backend/solve fieldsolve_source bolt_backend_solve bolt_backend_lamp
           bolt_backend_carry bolt_frontend_handmade)
