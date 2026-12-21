set(reduce_versions v0 v1 v2 v3 v4 v6)
set(reduce_programs)
foreach(version IN LISTS reduce_versions)
    add_executable(${version} benchmark.cu reduce_${version}.cu)
    target_compile_definitions(${version} PRIVATE VERSION_NAME="${version}")
    list(APPEND reduce_programs "$<TARGET_FILE:${version}>")
endforeach()

# CMake Tools 的启动列表需要可执行目标。
set(driver "${CMAKE_CURRENT_BINARY_DIR}/run_reduce-$<CONFIG>.cmake")
file(GENERATE OUTPUT "${driver}" CONTENT
"set(programs [==[${reduce_programs}]==])
include([==[${CMAKE_CURRENT_SOURCE_DIR}/run_reduce.cmake]==])
")
add_executable(run_reduce run_reduce.cpp)
target_compile_definitions(run_reduce PRIVATE
    CMAKE_BIN="${CMAKE_COMMAND}" REDUCE_DRIVER="${driver}")
add_dependencies(run_reduce ${reduce_versions})

add_custom_target(check_reduce
    COMMAND run_reduce
    DEPENDS run_reduce
    USES_TERMINAL VERBATIM)
