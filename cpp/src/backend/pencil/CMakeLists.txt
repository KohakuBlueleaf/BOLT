# backend/pencil: a pencil of regular lines and its visibility map, by lines and by
# raster.
bolt_module(backend/pencil bolt_backend_carry bolt_unified bolt_geometry)

bolt_check(backend/pencil pencil_map bolt_backend_pencil bolt_backend_carry
           bolt_frontend_triangles bolt_frontend_handmade bolt_scene bolt_io)

# The programs: the three uses (the camera's pencil, a light's pencil with the shadows
# at the camera's first hits, the light's lattice as the lamp end's first segment).
foreach(app pencil_camera pencil_light pencil_lamp_end)
    bolt_app(backend/pencil ${app} bolt_backend_pencil bolt_backend_carry
             bolt_frontend_triangles bolt_frontend_handmade bolt_scene bolt_io)
    foreach(T ${BOLT_TYPES})
        target_include_directories(${app}_${T} PRIVATE ${BOLT_ROOT}/checks)
    endforeach()
endforeach()
