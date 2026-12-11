# core: vectors, the frame of a plane, the direction squares, the numerics table.
foreach(T ${BOLT_TYPES})
    add_library(bolt_core_${T} STATIC ${BOLT_ROOT}/src/core/numerics.cpp)
    target_include_directories(bolt_core_${T} PUBLIC ${BOLT_ROOT}/include)
    target_compile_definitions(bolt_core_${T} PUBLIC BOLT_REAL=${BOLT_REAL_${T}})
endforeach()

bolt_check(core core_squares)
bolt_check(core numerics)
target_compile_definitions(check_numerics PRIVATE BOLT_SOURCE_DIR="${BOLT_ROOT}")
