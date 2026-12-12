/***************************************************************************
 *            neuro_symbolic_submodule.cpp
 *
 *  Copyright  2026  Luca Geretti
 *
 ****************************************************************************/

/*
 *  This file is part of Ariadne Neuro-Symbolic.
 *
 *  Ariadne Neuro-Symbolic is free software: you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License as published
 *  by the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Neuro-Symbolic is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Neuro-Symbolic. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file python/bindings/neuro_symbolic_submodule.cpp
 *  @brief Expose validated neural evaluation and Taylor models to Python.
 */

#include <stdexcept>
#include <vector>

#include "pybind11.hpp"

#include "neuro-symbolic/neuro_symbolic.hpp"
#include "neuro-symbolic/constrained.hpp"
#include "neuro-symbolic/expression.hpp"

using namespace Ariadne;

namespace {

// Function already exposes the scalar ValidatedTaylorModelDP class to Python,
// but not Vector<ValidatedTaylorModelDP>. Cross this boundary using ordinary
// Python lists instead of defining a second, incompatible vector class.
Vector<ValidatedTaylorModelDP> taylor_models_from_python(const pybind11::list& items) {
    if (pybind11::len(items) == 0)
        throw std::invalid_argument("At least one neural Taylor input is required");
    const auto first = items[0].cast<ValidatedTaylorModelDP>();
    Vector<ValidatedTaylorModelDP> result(static_cast<SizeType>(pybind11::len(items)), first);
    for (SizeType i = 1u; i < result.size(); ++i)
        result[i] = items[i].cast<ValidatedTaylorModelDP>();
    return result;
}

pybind11::list constrained_sets_to_python(const List<ValidatedConstrainedImageSet>& sets) {
    pybind11::list result;
    for (const auto& set: sets)
        result.append(pybind11::cast(set));
    return result;
}

} // namespace

void neuro_symbolic_submodule(pybind11::module& module) {
    module.def("neuro_symbolic_version", &neuro_symbolic_version);
    module.def("make_expression", [](const NeuralParameterSnapshot& snapshot, const Space<Real>& space) { return make_expression(snapshot, space); }, pybind11::arg("snapshot"), pybind11::arg("space"));

    pybind11::class_<NeuroSymbolicEvaluator>(module, "NeuroSymbolicEvaluator")
        .def(pybind11::init<NeuralParameterSnapshot>(), pybind11::arg("snapshot"))
        .def("snapshot", &NeuroSymbolicEvaluator::snapshot, pybind11::return_value_policy::reference_internal)
        .def("constrained_taylor", [](const NeuroSymbolicEvaluator& evaluator, const pybind11::list& inputs) { return evaluator.constrained_taylor(taylor_models_from_python(inputs)); }, pybind11::arg("inputs"))
        .def("branched_taylor", [](const NeuroSymbolicEvaluator& evaluator, const pybind11::list& inputs, SizeType max_branches) { return constrained_sets_to_python(
                                                                                                                                         evaluator.branched_taylor(taylor_models_from_python(inputs), max_branches)); }, pybind11::arg("inputs"), pybind11::arg("max_branches") = 1024u);

}
