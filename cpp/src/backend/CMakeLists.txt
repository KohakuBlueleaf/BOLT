# backend: the checks of the whole back end (checks/backend/).
bolt_check(backend backend_includes)
target_compile_definitions(check_backend_includes PRIVATE BOLT_SOURCE_DIR="${BOLT_ROOT}")
