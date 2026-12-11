# backend/carry: the carrier, the rays-only walk, the table-only ray part.
bolt_module(backend/carry bolt_unified bolt_geometry)

bolt_check(backend/carry carry bolt_backend_carry bolt_frontend_handmade bolt_earlier_read
           bolt_scene bolt_io)
target_compile_definitions(check_carry PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")

bolt_app(backend/carry trace_handmade bolt_backend_carry bolt_frontend_handmade bolt_io)
bolt_app(backend/carry arrangement_legal bolt_backend_carry bolt_frontend_handmade)
bolt_app(backend/carry reference_variants bolt_earlier_read bolt_scene bolt_io)
bolt_app(backend/carry ray_form_truth bolt_backend_carry bolt_backend_lamp
         bolt_backend_assembly bolt_backend_solve bolt_frontend_triangles
         bolt_frontend_handmade bolt_earlier_read bolt_scene)
