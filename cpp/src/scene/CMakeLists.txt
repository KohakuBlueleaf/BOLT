# scene: surfaces, materials, the camera, the regions; the scenes themselves.
bolt_module(scene bolt_material)

# The module's sub-folders: rooms/ (the scenes of scenes.hpp), kit/ (the scene kit), gltf/ (the glTF loader, its
# JSON reader and its regions file), image/ (the picture decoders). Their sources join the module's library; a
# private header is found beside its sources, and kit/ is on the library's private include path because
# toy_scenes.cpp includes kit.hpp.
foreach(T ${BOLT_TYPES})
    file(GLOB_RECURSE scene_sub_sources_${T} CONFIGURE_DEPENDS ${BOLT_ROOT}/src/scene/*/*.cpp)
    target_sources(bolt_scene_${T} PRIVATE ${scene_sub_sources_${T}})
    target_include_directories(bolt_scene_${T} PRIVATE ${BOLT_ROOT}/src/scene/kit)
endforeach()

bolt_check(scene scene_build bolt_scene)
bolt_check(scene image_decode bolt_scene)
bolt_app(scene base_colour_view bolt_scene bolt_io)
bolt_check(scene lamps bolt_scene)
bolt_check(scene gltf_materials bolt_scene)
