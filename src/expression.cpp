/***************************************************************************
 *            expression.cpp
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

/** @file src/expression.cpp
 *  @brief Implement symbolic expansion of frozen neural networks.
 */

#include "neuro-symbolic/expression.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

#include "numeric/builtin.hpp"
#include "numeric/real.hpp"

#include "neural-function/layers.hpp"

namespace Ariadne {
namespace {

RealExpression exact_real(double x) {
    // Real(double) is intentionally deleted: the binary64 payload must
    // explicitly be interpreted as its exact dyadic real number.
    return RealExpression(Real(ExactDouble(x)));
}

RealExpression activate(const RealExpression& value, NeuralActivation activation) {
    return neural_activate(
        value, activation,
        [](const RealExpression&, double c) { return exact_real(c); },
        [](const RealExpression& x) { return sigmoid(x); },
        [](const RealExpression& x) { return softplus(x); });
}

} // namespace

std::vector<Expression<Real>> make_expression(
    const NeuralParameterSnapshot& snapshot,
    const Space<Real>& space) {
    const auto& network = snapshot.network();
    if (space.size() != network.input_dimension())
        throw std::invalid_argument("Wrong dimension of neural input space");

    std::vector<RealExpression> state;
    state.reserve(space.size());
    for (SizeType i = 0; i < space.size(); ++i)
        state.emplace_back(space.variable(i));

    return neural_evaluate_layers(
        snapshot, std::move(state),
        [](const RealExpression&, double c) { return exact_real(c); },
        [](RealExpression& sum, double w, const RealExpression& x) {
            sum += exact_real(w) * x;
        },
        activate);
}

} // namespace Ariadne
