# frontend/handmade: the hand-written unified cells, operators by formulas on a box.
bolt_module(frontend/handmade bolt_unified bolt_backend_carry bolt_backend_assembly
            bolt_backend_solve)

bolt_check(frontend/handmade unified_legal bolt_frontend_handmade)
bolt_check(frontend/handmade unified_convergence bolt_frontend_handmade)
bolt_check(frontend/handmade handmade bolt_frontend_handmade)
bolt_check(frontend/handmade unified_storage bolt_frontend_handmade)
