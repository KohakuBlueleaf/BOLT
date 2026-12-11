# backend/interface: faces, parts, open supports, position pieces, entries, the hand-over.
bolt_module(backend/interface bolt_geometry bolt_io)

# One identity (or one family on one set-up) a program; they replace the one program
# interface_parts: bookkeeping (parts, pieces, entries, hand-over columns), rigid_motion (a
# moved scene and cells each in its own frame), cut_lines (the cut by the touching cells'
# planes, connected pieces), box_by_planes (a box given by planes), leaves (refined grids).
bolt_check(backend/interface interface_bookkeeping bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface interface_rigid_motion bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface interface_cut_lines bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface interface_box_by_planes bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface interface_leaves bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface interface_common_pieces bolt_backend_interface bolt_scene
           bolt_backend_empty bolt_frontend_triangles)
bolt_check(backend/interface polyhedra bolt_earlier_read bolt_backend_interface)

bolt_app(backend/interface interface_dump bolt_backend_interface bolt_scene
         bolt_frontend_triangles)

# What common pieces change, scene by scene.
bolt_app(backend/interface common_pieces_report bolt_backend_assembly bolt_backend_interface
         bolt_frontend_triangles bolt_frontend_handmade bolt_frontend_empty bolt_frontend_table
         bolt_frontend_emitter bolt_frontend_analytic bolt_frontend_common bolt_scene bolt_io)
