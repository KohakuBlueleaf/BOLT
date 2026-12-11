# backend/refine: which leaves a cell splits, and the loop that refines the faces' grids.
bolt_module(backend/refine bolt_backend_lamp bolt_backend_solve bolt_backend_carry
            bolt_backend_assembly bolt_unified)

bolt_app(backend/refine refine_unified bolt_backend_refine bolt_backend_read
         bolt_backend_solve bolt_backend_lamp bolt_backend_carry bolt_backend_assembly
         bolt_frontend_handmade bolt_io)

bolt_check(backend/refine refine_loop bolt_backend_refine bolt_backend_lamp
           bolt_backend_solve bolt_backend_carry bolt_backend_assembly
           bolt_frontend_handmade)
