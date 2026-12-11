# scene: surfaces, materials, the camera, the regions; the scenes themselves.
bolt_module(scene bolt_material)

bolt_check(scene scene_build bolt_scene)
bolt_check(scene image_decode bolt_scene)
bolt_app(scene base_colour_view bolt_scene bolt_io)
bolt_check(scene lamps bolt_scene)
bolt_check(scene gltf_materials bolt_scene)
