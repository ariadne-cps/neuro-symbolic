add_library(NEURO_SYMBOLIC_SRC OBJECT
    neuro_symbolic.cpp
    taylor.cpp
    expression.cpp
)
target_include_directories(NEURO_SYMBOLIC_SRC PRIVATE
    "${PROJECT_SOURCE_DIR}/include/neuro-symbolic"
)
