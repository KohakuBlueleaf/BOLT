# backend/assembly: the assembled scene (cells' entries, global numbering, hand-over, table).
bolt_module(backend/assembly bolt_backend_interface bolt_backend_empty bolt_unified)

bolt_check(backend/assembly assembly_scene bolt_backend_assembly bolt_frontend_handmade)
bolt_check(backend/assembly assembly_evidence bolt_backend_assembly bolt_frontend_handmade
           bolt_scene bolt_frontend_triangles)

# The transport (hand-over and the empty space's table) against lines, by pairs of faces.
bolt_app(backend/assembly assembly_transport_truth bolt_backend_frame bolt_backend_lamp
         bolt_backend_assembly bolt_backend_carry bolt_backend_solve bolt_backend_read
         bolt_frontend_triangles bolt_frontend_handmade bolt_scene bolt_io)
