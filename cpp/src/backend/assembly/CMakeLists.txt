# backend/assembly: the assembled scene (cells' entries, global numbering, hand-over, table).
bolt_module(backend/assembly bolt_backend_interface bolt_backend_empty bolt_unified)

bolt_check(backend/assembly assembly_scene bolt_backend_assembly bolt_frontend_handmade)
bolt_check(backend/assembly assembly_evidence bolt_backend_assembly bolt_frontend_handmade
           bolt_scene bolt_frontend_triangles)
