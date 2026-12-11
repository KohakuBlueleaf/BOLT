# backend/carry: the carrier, the rays-only walk, the table-only ray part.
bolt_module(backend/carry bolt_unified bolt_geometry)

bolt_check(backend/carry carry bolt_backend_carry bolt_frontend_handmade bolt_earlier_read
           bolt_scene bolt_io)
target_compile_definitions(check_carry PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")

bolt_app(backend/carry trace_handmade bolt_backend_carry bolt_frontend_handmade bolt_io)
