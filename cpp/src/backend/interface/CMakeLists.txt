# backend/interface: faces, parts, open supports, position pieces, entries, the hand-over.
bolt_module(backend/interface bolt_geometry bolt_io)

bolt_check(backend/interface interface_parts bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface polyhedra bolt_earlier_read bolt_backend_interface)

bolt_app(backend/interface interface_dump bolt_backend_interface bolt_scene
         bolt_frontend_triangles)
