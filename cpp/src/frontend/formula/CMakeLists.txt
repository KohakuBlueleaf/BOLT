# frontend/formula: the cell in its mathematical form (docs/implementation.md 5.5).
bolt_module(frontend/formula bolt_unified bolt_geometry bolt_material bolt_scene)

bolt_app(frontend/formula law_bench bolt_frontend_triangles bolt_backend_frame bolt_backend_lamp
         bolt_backend_solve bolt_backend_assembly bolt_scene)

# The property program of the reconstruction (apps/frontend/formula/properties/): identities with an exit code.
bolt_property(frontend/formula/properties patch_reconstruction bolt_frontend_formula bolt_frontend_triangles
              bolt_backend_assembly bolt_scene)

