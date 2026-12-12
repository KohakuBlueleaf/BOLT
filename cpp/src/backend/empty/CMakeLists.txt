# backend/empty: the empty space's table by geometry.
bolt_module(backend/empty bolt_backend_interface bolt_unified)

bolt_check(backend/empty empty_table bolt_backend_empty bolt_scene bolt_frontend_triangles)

bolt_app(backend/empty empty_table bolt_backend_empty)
