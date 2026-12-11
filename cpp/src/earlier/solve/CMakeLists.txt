# earlier/solve: the two linear systems and the ledger (the earlier chain).
bolt_module(earlier/solve bolt_earlier_field bolt_backend_empty bolt_earlier_read)

bolt_check(earlier/solve field_solve bolt_earlier_solve bolt_scene)
bolt_check(earlier/solve lamp_end bolt_earlier_solve bolt_scene)
bolt_check(earlier/solve field_read bolt_earlier_read bolt_earlier_solve bolt_scene)
bolt_check(earlier/solve refine_field bolt_earlier_solve bolt_scene)

bolt_app(earlier/solve solve_field bolt_earlier_solve bolt_scene)
bolt_app(earlier/solve field_truth bolt_earlier_solve bolt_scene)
bolt_app(earlier/solve render_field bolt_earlier_read bolt_earlier_solve bolt_scene)
bolt_app(earlier/solve refine_field bolt_earlier_solve bolt_scene)
bolt_check(earlier/solve particles_scenes bolt_earlier_solve bolt_scene)
bolt_check(earlier/solve reference_store bolt_earlier_solve bolt_scene)
