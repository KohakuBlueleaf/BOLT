# backend/solve: the cells' operators on the assembly's entries and the solve of the field.
bolt_module(backend/solve bolt_backend_assembly bolt_backend_channels bolt_unified)

# The property programs (apps/backend/solve/properties/).
bolt_property(backend/solve/properties source_ledger bolt_backend_frame bolt_backend_solve bolt_backend_lamp
               bolt_backend_carry bolt_backend_assembly bolt_frontend_handmade)
