# unified: the boundary type between the front end and the back end, and the services on it.
bolt_module(unified bolt_geometry bolt_io)

# The programs (apps/unified/).
bolt_app(unified compare_field bolt_unified bolt_io)
