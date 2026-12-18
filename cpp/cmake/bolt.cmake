# The functions every build list uses. A module is a folder PATH (for example
# backend/carry) holding include/bolt/PATH/ and src/PATH/; its libraries are named
# bolt_<PATH with / as _>_<type>, and a dependency is named without the suffix.

# Appends _<type> to each name of a list.
function(bolt_suffixed out type)
    set(result "")
    foreach(n ${ARGN})
        list(APPEND result ${n}_${type})
    endforeach()
    set(${out} ${result} PARENT_SCOPE)
endfunction()

# Single precision is single everywhere in a program of the algorithm: a literal without a suffix is a float, and no
# product is fused into a sum (the compensated sums rely on every rounding being made). The programs that add up
# pictures in double by intent (apps/common/accum.hpp) do not call it.
function(bolt_precision target type)
    if(type STREQUAL fp32)
        target_compile_options(${target} PRIVATE -fsingle-precision-constant -ffp-contract=off)
    endif()
endfunction()

# One static library a module (src/<PATH>/*.cpp), once for each real type.
function(bolt_module path)
    file(GLOB sources CONFIGURE_DEPENDS ${BOLT_ROOT}/src/${path}/*.cpp)
    if(sources)
        string(REPLACE "/" "_" id ${path})
        foreach(T ${BOLT_TYPES})
            bolt_suffixed(deps ${T} ${ARGN})
            add_library(bolt_${id}_${T} STATIC ${sources})
            bolt_precision(bolt_${id}_${T} ${T})
            target_link_libraries(bolt_${id}_${T} PUBLIC bolt_core_${T}
                                  OpenMP::OpenMP_CXX ${deps})
        endforeach()
    endif()
endfunction()

# A check is one program (checks/<PATH>/<name>.cpp, executable check_<name>, test <name>)
# that returns 0 when its identity holds (an implementation check: the material laws, registered in CTest).
# A check is a double-precision program: it exists only with BOLT_RESEARCH_FP64=ON.
function(bolt_check path name)
    if(NOT BOLT_RESEARCH_FP64)
        return()
    endif()
    add_executable(check_${name} checks/${path}/${name}.cpp)
    bolt_suffixed(deps fp64 ${ARGN})
    target_include_directories(check_${name} PRIVATE ${BOLT_ROOT}/checks)
    target_link_libraries(check_${name} PRIVATE bolt_core_fp64 ${deps})
    add_test(NAME ${name} COMMAND check_${name})
endfunction()

# A program, one a stage (apps/<PATH>/<name>.cpp); it writes under cpp/out/. Built for
# each type of BOLT_TYPES (<name>.fp32, and <name>.fp64 with BOLT_RESEARCH_FP64=ON); <name>
# is the launcher (apps/common/launcher.cpp).
function(bolt_app path name)
    foreach(T ${BOLT_TYPES})
        bolt_suffixed(deps ${T} ${ARGN})
        add_executable(${name}_${T} apps/${path}/${name}.cpp)
        if(NOT name IN_LIST BOLT_DOUBLE_APPS)
            bolt_precision(${name}_${T} ${T})
        endif()
        set_target_properties(${name}_${T} PROPERTIES OUTPUT_NAME ${name}.${T})
        target_link_libraries(${name}_${T} PRIVATE bolt_core_${T} ${deps})
        target_compile_definitions(${name}_${T} PRIVATE
                                   BOLT_OUT_DIR="${BOLT_ROOT}/out")
    endforeach()
    add_executable(${name} apps/common/launcher.cpp)
    target_compile_definitions(${name} PRIVATE BOLT_APP_NAME="${name}")
    foreach(T ${BOLT_TYPES})
        add_dependencies(${name} ${name}_${T})
    endforeach()
endfunction()

# A property program (apps/<PATH>/properties/<name>.cpp): it measures and prints a property of the algorithm or of
# the reference, ends with status 0 when it ran and is not a test. It is built for double precision only (its numbers
# are those of the double type), as <name>, with no launcher; it writes under cpp/out/. It exists only with
# BOLT_RESEARCH_FP64=ON.
function(bolt_property path name)
    if(NOT BOLT_RESEARCH_FP64)
        return()
    endif()
    add_executable(${name} apps/${path}/${name}.cpp)
    bolt_suffixed(deps fp64 ${ARGN})
    target_link_libraries(${name} PRIVATE bolt_core_fp64 ${deps})
    target_compile_definitions(${name} PRIVATE BOLT_OUT_DIR="${BOLT_ROOT}/out")
endfunction()
