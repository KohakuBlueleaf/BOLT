# backend/lamp: the lamp side, the right-hand side of the field equation by lines.
bolt_module(backend/lamp bolt_backend_carry bolt_backend_assembly bolt_unified)

bolt_check(backend/lamp lamp_side bolt_backend_lamp bolt_backend_solve
           bolt_frontend_handmade)
