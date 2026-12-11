# frontend/triangles: the cell contract and the kind of cell made of triangles.
bolt_module(frontend/triangles bolt_geometry bolt_scene bolt_backend_interface)

bolt_check(frontend/triangles ownership bolt_frontend_triangles)
bolt_check(frontend/triangles emitters bolt_frontend_triangles)
bolt_check(frontend/triangles solid_angle bolt_frontend_triangles)
bolt_check(frontend/triangles sharp_contained)
target_compile_definitions(check_sharp_contained PRIVATE BOLT_SOURCE_DIR="${BOLT_ROOT}")
