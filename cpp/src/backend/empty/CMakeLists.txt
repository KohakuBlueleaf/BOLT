# backend/empty: the empty space's table by geometry.
bolt_module(backend/empty bolt_backend_interface bolt_unified)

bolt_app(backend/empty empty_table bolt_backend_empty)

# The property programs (apps/backend/empty/properties/).
bolt_property(backend/empty/properties empty_table_properties bolt_backend_empty bolt_scene bolt_frontend_triangles)
bolt_property(backend/empty/properties landing_properties bolt_backend_empty)
