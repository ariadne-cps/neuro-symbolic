cmake_minimum_required(VERSION 3.15)

project(AriadneNeuroSymbolic VERSION 3.0)

option(WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)

if(NOT TARGET ariadne-build)
    find_package(Git REQUIRED)
    # Keep the initial Build checkout output in English.
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "LC_ALL=C"
                "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}"
                submodule update --init -- ss/bui
        RESULT_VARIABLE _result)
    if(_result)
        message(FATAL_ERROR "Cannot initialize build submodule")
    endif()
    include("${CMAKE_CURRENT_SOURCE_DIR}/ss/bui/cmake/ProjectOptions.cmake")
endif()


require_same_dependency_commit(Build CHAINS
    "build" "neural-function|build" "expression-set|build")
require_same_dependency_commit(Function CHAINS
    "neural-function|function"
    "expression-set|symbolic|function"
    "expression-set|set|constraint-solving|nonlinear-programming|function")
require_same_dependency_commit(PythonCommon CHAINS
    "neural-function|ann|python-common"
    "expression-set|symbolic|function|geometry|algebra|interval|numeric|foundation|python-common")
require_same_dependency_commit(Logging CHAINS
    "neural-function|ann|threading|logging"
    "expression-set|set|linear-programming|logging"
    "expression-set|set|constraint-solving|nonlinear-programming|logging")

ariadne_setup_module(neuro-symbolic)
