include_directories(${Python3_INCLUDE_DIRS})
get_target_property(PYTHON_COMMON_SOURCE_DIR pyariadne-python-common SOURCE_DIR)

add_library(pyariadne-neuro_symbolic-submodule-obj OBJECT neuro_symbolic_submodule.cpp)
target_include_directories(pyariadne-neuro_symbolic-submodule-obj PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PYTHON_COMMON_SOURCE_DIR}/include"
)
target_link_libraries(pyariadne-neuro_symbolic-submodule-obj PRIVATE
    pyariadne-python-common
    pybind11::module
    neuro_symbolic
)
set_target_properties(pyariadne-neuro_symbolic-submodule-obj
    PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pyariadne-neuro_symbolic INTERFACE)
target_sources(pyariadne-neuro_symbolic INTERFACE
    $<TARGET_OBJECTS:pyariadne-neuro_symbolic-submodule-obj>
)
target_include_directories(pyariadne-neuro_symbolic INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)
target_link_libraries(pyariadne-neuro_symbolic INTERFACE
    pyariadne-neural_function
    pyariadne-expression_set
)

ariadne_add_python_module(NAME neuro_symbolic MODULE_IMPORT_NAME pyariadne_neuro_symbolic MODULE_SOURCE neuro_symbolic_module.cpp)
