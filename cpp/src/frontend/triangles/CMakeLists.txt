# frontend/triangles: the cell contract and the kind of cell made of triangles.
bolt_module(frontend/triangles bolt_geometry bolt_scene bolt_material
            bolt_backend_interface bolt_backend_carry bolt_unified bolt_frontend_handmade
            bolt_frontend_empty)

bolt_check(frontend/triangles ownership bolt_frontend_triangles)
bolt_check(frontend/triangles emitters bolt_frontend_triangles)
bolt_check(frontend/triangles solid_angle bolt_frontend_triangles)

bolt_app(frontend/triangles render_scene bolt_frontend_triangles bolt_backend_read
         bolt_backend_solve bolt_backend_lamp bolt_backend_carry bolt_backend_assembly
         bolt_io)

bolt_check(frontend/triangles unified_kind bolt_frontend_triangles bolt_backend_read
           bolt_backend_assembly bolt_backend_carry bolt_backend_solve bolt_earlier_read)

bolt_app(frontend/triangles legal_scene bolt_frontend_triangles bolt_backend_assembly
         bolt_unified)

bolt_app(frontend/triangles furnace_faces bolt_frontend_triangles bolt_backend_lamp
         bolt_backend_carry bolt_backend_assembly)

bolt_app(frontend/triangles light_face bolt_frontend_triangles bolt_backend_assembly
         bolt_backend_carry bolt_backend_solve bolt_backend_lamp bolt_unified)

# The programs that take the kind's own scenes (checks/common/triangle_scenes.hpp).
foreach(T ${BOLT_TYPES})
    target_include_directories(legal_scene_${T} PRIVATE ${BOLT_ROOT}/checks)
    target_include_directories(furnace_faces_${T} PRIVATE ${BOLT_ROOT}/checks)
endforeach()
