# backend/read: the read, from the solved field to the picture.
bolt_module(backend/read bolt_backend_carry bolt_backend_assembly bolt_backend_solve
            bolt_backend_pencil bolt_backend_frame bolt_backend_channels bolt_unified)

foreach(T ${BOLT_TYPES})
    target_sources(bolt_backend_read_${T} PRIVATE
                   ${BOLT_ROOT}/src/backend/read/spatial/fit.cpp
                   ${BOLT_ROOT}/src/backend/read/spatial/transport.cpp)
endforeach()

bolt_app(backend/read render_unified bolt_backend_read bolt_backend_frame bolt_backend_solve bolt_backend_lamp
         bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade bolt_io)

bolt_app(backend/read read_scene bolt_backend_read bolt_backend_pencil bolt_backend_frame bolt_backend_solve
         bolt_backend_lamp bolt_backend_carry bolt_backend_assembly bolt_frontend_triangles bolt_frontend_handmade
         bolt_scene bolt_io)

bolt_app(backend/read read_bench bolt_backend_read bolt_backend_pencil bolt_backend_frame bolt_backend_solve
         bolt_backend_lamp bolt_backend_carry bolt_backend_assembly bolt_frontend_triangles bolt_frontend_handmade
         bolt_scene bolt_io)

bolt_app(backend/read read_combine bolt_io)

bolt_app(backend/read read_stats bolt_io)

bolt_app(backend/read read_table bolt_io)

bolt_check(backend/read spatial_fit bolt_backend_read)

# The property programs (apps/backend/read/properties/).
bolt_property(backend/read/properties closed_room bolt_backend_read bolt_backend_solve bolt_backend_lamp bolt_backend_carry
               bolt_backend_assembly bolt_frontend_handmade bolt_io)
