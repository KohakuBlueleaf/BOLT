# backend/lamp: the lamp side, the right-hand side of the field equation by lines.
bolt_module(backend/lamp bolt_backend_carry bolt_backend_channels bolt_backend_assembly
            bolt_backend_solve
            bolt_backend_pencil
            bolt_unified)

bolt_check(backend/lamp lamp_side bolt_backend_lamp bolt_backend_solve
           bolt_frontend_handmade)

bolt_check(backend/lamp lamp_kept bolt_backend_lamp bolt_backend_solve bolt_frontend_handmade)

# The solve against lamp particles on a scene, with no read.
bolt_app(backend/lamp solve_truth bolt_backend_frame bolt_backend_lamp bolt_backend_solve
         bolt_backend_assembly bolt_backend_carry bolt_backend_read bolt_frontend_triangles
         bolt_frontend_handmade bolt_frontend_empty bolt_frontend_table
         bolt_frontend_emitter bolt_frontend_analytic bolt_frontend_common
         bolt_frontend_medium bolt_scene bolt_io)
foreach(T ${BOLT_TYPES})
    if(TARGET solve_truth_${T})
        target_include_directories(solve_truth_${T} PRIVATE ${BOLT_ROOT}/checks)
    endif()
endforeach()

bolt_check(backend/lamp lamp_pencil bolt_backend_frame bolt_backend_lamp bolt_backend_solve
           bolt_backend_read bolt_backend_pencil
           bolt_frontend_handmade bolt_frontend_empty bolt_frontend_triangles bolt_scene bolt_io)
target_include_directories(check_lamp_pencil PRIVATE ${BOLT_ROOT}/checks)
