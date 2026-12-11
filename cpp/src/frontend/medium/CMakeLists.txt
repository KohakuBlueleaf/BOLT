# frontend/medium: the kind of cell made of a homogeneous medium filling a convex region.
bolt_module(frontend/medium bolt_unified bolt_geometry bolt_material bolt_scene)

bolt_check(frontend/medium medium_cell bolt_frontend_medium bolt_backend_assembly)
