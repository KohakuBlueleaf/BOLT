# earlier/read: the camera: the control path tracer, the traced estimator, the field read
# (the earlier chain).
bolt_module(earlier/read bolt_frontend_triangles bolt_material)

bolt_check(earlier/read traced_control bolt_earlier_read)
bolt_check(earlier/read invariance bolt_earlier_read)
bolt_check(earlier/read particles_ledger bolt_earlier_read)
bolt_check(earlier/read furnace bolt_earlier_read)
bolt_check(earlier/read direct_forms bolt_earlier_read)
bolt_check(earlier/read environment bolt_earlier_read)
bolt_check(earlier/read walk_cut bolt_earlier_read)
bolt_check(earlier/read plane_ties bolt_earlier_read)
bolt_check(earlier/read particle_visits bolt_earlier_read)
bolt_check(earlier/read gltf_scene bolt_earlier_read bolt_scene)
bolt_check(earlier/read mirrors bolt_earlier_read)
bolt_check(earlier/read medium bolt_earlier_read bolt_material bolt_scene)
bolt_check(earlier/read caustic bolt_earlier_read)

bolt_app(earlier/read render_control bolt_earlier_read bolt_io)
bolt_app(earlier/read render_traced bolt_earlier_read bolt_io)
bolt_app(earlier/read control_segments bolt_earlier_read bolt_scene)
bolt_app(earlier/read stage_times bolt_earlier_read bolt_scene)
bolt_app(earlier/read render_reference bolt_earlier_read bolt_io bolt_scene)
bolt_app(earlier/read render_reference_caustic bolt_earlier_read bolt_io bolt_scene)
