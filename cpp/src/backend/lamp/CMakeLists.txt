# backend/lamp: the lamp side, the right-hand side of the field equation by lines.
bolt_module(backend/lamp bolt_backend_carry bolt_backend_channels bolt_backend_assembly
            bolt_backend_solve
            bolt_backend_pencil
            bolt_unified)

# The solve against lamp particles on a scene, with no read.
bolt_app(backend/lamp solve_truth bolt_backend_frame bolt_backend_lamp bolt_backend_solve
         bolt_backend_assembly bolt_backend_carry bolt_backend_read bolt_frontend_triangles
         bolt_frontend_handmade bolt_frontend_empty bolt_frontend_table
         bolt_frontend_emitter bolt_frontend_analytic bolt_frontend_common
         bolt_frontend_medium bolt_scene bolt_io)

# The property programs (apps/backend/lamp/properties/).
bolt_property(backend/lamp/properties lamp_side bolt_backend_lamp bolt_backend_solve bolt_frontend_handmade)
