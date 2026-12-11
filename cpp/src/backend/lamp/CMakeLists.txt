# backend/lamp: the lamp side, the right-hand side of the field equation by lines.
bolt_module(backend/lamp bolt_backend_carry bolt_backend_assembly bolt_backend_solve
            bolt_unified)

bolt_check(backend/lamp lamp_side bolt_backend_lamp bolt_backend_solve
           bolt_frontend_handmade)

bolt_check(backend/lamp lamp_kept bolt_backend_lamp bolt_backend_solve bolt_frontend_handmade)

# The solve against lamp particles on a scene, with no read.
bolt_app(backend/lamp solve_truth bolt_backend_frame bolt_backend_lamp bolt_backend_solve
         bolt_backend_assembly bolt_backend_carry bolt_backend_read bolt_frontend_triangles
         bolt_frontend_handmade bolt_scene bolt_io)
