# backend/assembly: the assembled scene (cells' entries, global numbering, hand-over, table).
bolt_module(backend/assembly bolt_backend_interface bolt_backend_empty bolt_unified)

# The property programs (apps/backend/assembly/properties/).
bolt_property(backend/assembly/properties hand_over bolt_backend_assembly bolt_frontend_handmade bolt_scene
               bolt_frontend_triangles)
