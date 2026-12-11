# backend/frame: the back end's frame (once before the loop, the loop, once after it) and its
# one entry, over every stage below it.
bolt_module(backend/frame bolt_backend_solve bolt_backend_lamp bolt_backend_carry
            bolt_backend_channels
            bolt_backend_assembly bolt_unified)

bolt_check(backend/frame backend_frame bolt_backend_frame bolt_backend_read bolt_backend_solve
           bolt_backend_lamp bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade)
bolt_check(backend/frame backend_formats bolt_backend_frame bolt_backend_solve bolt_backend_lamp
           bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade)
bolt_check(backend/frame backend_relation bolt_backend_frame bolt_backend_solve bolt_backend_lamp
           bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade bolt_frontend_triangles
           bolt_scene)
target_compile_definitions(check_backend_frame PRIVATE BOLT_SOURCE_DIR="${BOLT_ROOT}")
