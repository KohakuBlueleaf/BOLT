# backend/refine: which leaves a cell splits, the scatter of the lamp side's estimate (a stage
# of the frame) and the loop that refines the faces' grids.
bolt_module(backend/refine bolt_backend_frame bolt_backend_lamp bolt_backend_solve
            bolt_backend_carry bolt_backend_assembly bolt_unified)

bolt_check(backend/refine refine_loop bolt_backend_refine bolt_backend_frame bolt_backend_lamp
           bolt_backend_solve bolt_backend_carry bolt_backend_assembly
           bolt_frontend_handmade)

bolt_app(backend/refine refine_truth bolt_backend_refine bolt_backend_frame bolt_backend_lamp
         bolt_backend_solve bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade
         bolt_frontend_triangles bolt_scene bolt_io)
