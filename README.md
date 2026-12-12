# Ariadne Neuro-Symbolic

[![Format Status](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/format.yml/badge.svg)](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/format.yml)
[![macOS Status](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/macos.yml/badge.svg)](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/macos.yml)
[![Ubuntu Status](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/ubuntu.yml)
[![Windows Status](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/win.yml/badge.svg)](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/win.yml)
[![Sanitizers Status](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/sanitizers.yml)
[![Coverage Status](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/coverage.yml/badge.svg)](https://github.com/ariadne-cps/neuro-symbolic/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/gh/ariadne-cps/neuro-symbolic/branch/main/graph/badge.svg)](https://codecov.io/gh/ariadne-cps/neuro-symbolic)

Ariadne Neuro-Symbolic constructs set-valued neural representations from immutable ANN snapshots. Numerical evaluation is owned by Neural Function; expression-defined sets are supplied by Expression Set.

## Dependencies

```text
neuro-symbolic
  +-- neural-function
  |    +-- ann
  |    +-- function
  +-- expression-set
       +-- symbolic
       +-- set
```

The two direct production dependencies are Neural Function and Expression Set.
The common Function, Build, Logging and Python Common revisions are checked by CMake.

## Validated representations

`NeuroSymbolicEvaluator` retains an immutable `NeuralParameterSnapshot`.
It provides:

- `constrained_taylor(inputs)`: one validated constrained image set on an
  extended parameter domain, with explicit input remainder constraints and
  exact ReLU complementarity.
- `branched_taylor(inputs, max_branches)`: a list of validated constrained
  image sets on the original Taylor parameter domain, with explicit activation
  branches and a configurable branch limit.

Shared affine-layer traversal and activation definitions come from Neural Function.
Point, interval, ball and direct Taylor evaluation are available through that
module's `NeuralValidatedEvaluator`; Neuro-Symbolic does not redefine it.

All five ANN activations are supported. Binary64 parameters denote exact dyadic
real coefficients. No solver is invoked automatically; callers may explicitly
refine the constrained sets via `reduce()`.

```cpp
NeuralValidatedEvaluator numerical(snapshot);
auto direct = numerical.taylor(taylor_inputs);
NeuroSymbolicEvaluator evaluator(snapshot);
auto graph = evaluator.constrained_taylor(taylor_inputs);
auto branches = evaluator.branched_taylor(taylor_inputs, 1024u);
```

## Explicit symbolic expansion

`make_expression(snapshot, space)` converts a frozen network over an ordered
`Space<Real>` into a vector of scalar `Expression<Real>` DAGs. It preserves
exact dyadic coefficients and all five activation definitions; the argument
space defines the order of the input coordinates. The result supports
ordinary Symbolic evaluation, simplification and differentiation where defined.
Expansion may be large and is not the native Function evaluation path.
The same API is exported in Python. Shared affine traversal and activation
dispatch are supplied by Neural Function.

## Build and test

```sh
git clone --recurse-submodules https://github.com/ariadne-cps/neuro-symbolic.git
cd neuro-symbolic
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_PYTHON_BINDINGS=ON -DWARNINGS_AS_ERRORS=ON
cmake --build build --target tests
ctest --test-dir build --output-on-failure
```

The C++ umbrella header is `ariadne-neuro-symbolic.hpp`; the installed library
is `ariadne-neuro-symbolic`, the interface target is `neuro_symbolic`, and the
standalone Python module is `pyariadne_neuro_symbolic`.
See [tutorial/](tutorial/README.md) and the [design journal](doc/neuro_symbolic_design.md).
