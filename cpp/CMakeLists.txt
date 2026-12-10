cmake_minimum_required(VERSION 3.22)
project(bolt_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(OpenMP REQUIRED)

# One static library a module (src/<module>/*.cpp), headers under include/bolt/<module>/.
add_library(bolt_core INTERFACE)
target_include_directories(bolt_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

function(bolt_module name)
    file(GLOB sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/${name}/*.cpp)
    if(sources)
        add_library(bolt_${name} STATIC ${sources})
        target_link_libraries(bolt_${name} PUBLIC bolt_core OpenMP::OpenMP_CXX ${ARGN})
    endif()
endfunction()

# A check is one program that returns 0 when its identity holds.
enable_testing()
function(bolt_check name)
    add_executable(check_${name} checks/${name}.cpp)
    target_link_libraries(check_${name} PRIVATE bolt_core ${ARGN})
    add_test(NAME ${name} COMMAND check_${name})
endfunction()

bolt_check(core_squares)

# The modules (src/<module>/*.cpp).
bolt_module(io)
bolt_module(geometry)
bolt_module(scene)
bolt_module(interface bolt_geometry bolt_io)
bolt_module(empty bolt_interface)
bolt_module(cells bolt_geometry bolt_scene)
bolt_module(read bolt_cells)
bolt_module(field bolt_interface bolt_cells bolt_io)
bolt_module(solve bolt_field bolt_empty bolt_read)

bolt_check(geometry_polygons bolt_geometry)
bolt_check(scene_build bolt_scene)
bolt_check(interface_parts bolt_interface bolt_scene)
bolt_check(empty_table bolt_empty)
bolt_check(ownership bolt_cells)
bolt_check(emitters bolt_cells)
bolt_check(traced_control bolt_read)
bolt_check(invariance bolt_read)
bolt_check(particles_ledger bolt_read)
bolt_check(furnace bolt_read)
bolt_check(direct_forms bolt_read)
bolt_check(field_form bolt_field bolt_scene)
bolt_check(field_solve bolt_solve bolt_scene)

# The programs, one a stage; they write under cpp/out/.
function(bolt_app name)
    add_executable(${name} apps/${name}.cpp)
    target_link_libraries(${name} PRIVATE bolt_core ${ARGN})
    target_compile_definitions(${name} PRIVATE
                               BOLT_OUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/out")
endfunction()
bolt_app(render_control bolt_read bolt_io)
bolt_app(render_traced bolt_read bolt_io)
bolt_app(interface_dump bolt_interface bolt_scene)
bolt_app(empty_table bolt_empty)
bolt_app(field_build bolt_field bolt_scene)
bolt_app(solve_field bolt_solve bolt_scene)
bolt_app(field_truth bolt_solve bolt_scene)
