# backend/assembly: the assembled scene (cells' entries, global numbering, hand-over, table).
bolt_module(backend/assembly bolt_backend_interface bolt_backend_empty bolt_unified)

bolt_check(backend/assembly assembly_scene bolt_backend_assembly bolt_frontend_handmade)
bolt_check(backend/assembly assembly_evidence bolt_backend_assembly bolt_frontend_handmade
           bolt_scene bolt_frontend_triangles)

# The transport (hand-over and the empty space's table) against lines, by pairs of faces.
bolt_app(backend/assembly assembly_transport_truth bolt_backend_frame bolt_backend_lamp
         bolt_backend_assembly bolt_backend_carry bolt_backend_solve bolt_backend_read
         bolt_frontend_triangles bolt_frontend_handmade bolt_frontend_empty bolt_frontend_table
         bolt_frontend_emitter bolt_frontend_analytic bolt_frontend_common bolt_frontend_medium
         bolt_scene bolt_io)
foreach(T ${BOLT_TYPES})
    if(TARGET assembly_transport_truth_${T})
        target_include_directories(assembly_transport_truth_${T} PRIVATE ${BOLT_ROOT}/checks)
    endif()
endforeach()
