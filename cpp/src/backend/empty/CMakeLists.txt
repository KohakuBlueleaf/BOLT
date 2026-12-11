# backend/empty: the empty space's table by geometry.
bolt_module(backend/empty bolt_backend_interface)

bolt_check(backend/empty empty_table bolt_backend_empty bolt_scene bolt_frontend_triangles)
# The sections that take minutes: ctest -L long runs them, ctest -LE long leaves them out.
bolt_check(backend/empty empty_table_long bolt_backend_empty bolt_scene
           bolt_frontend_triangles)
set_tests_properties(empty_table_long PROPERTIES LABELS long)

bolt_app(backend/empty empty_table bolt_backend_empty)
bolt_app(backend/empty scale_counts bolt_backend_empty bolt_scene bolt_frontend_triangles)
