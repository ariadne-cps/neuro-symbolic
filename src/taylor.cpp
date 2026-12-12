/***************************************************************************
 *            taylor.cpp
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

/** @file src/taylor.cpp
 *  @brief Implement constrained and branched neural Taylor representations.
 */

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "function/taylor_function.hpp"
#include "numeric/builtin.hpp"

#include "neural-function/layers.hpp"
#include "neuro-symbolic/constrained.hpp"

namespace Ariadne {
namespace {

FloatDPBounds exact_taylor_parameter(double value) {
    // A stored binary64 coefficient denotes an exact dyadic real.
    return FloatDPBounds(ExactDouble(value), dp);
}

void check_finite_taylor(const ValidatedTaylorModelDP& model) {
    const auto enclosure = model.range();
    if (!std::isfinite(enclosure.lower_bound().raw().get_d()) ||
        !std::isfinite(enclosure.upper_bound().raw().get_d()))
        throw std::overflow_error("Nonfinite validated neural Taylor enclosure");
}

ValidatedTaylorModelDP activate_taylor(
    const ValidatedTaylorModelDP& value, NeuralActivation activation) {
    return neural_activate_elementary(
        value, activation,
        [](const ValidatedTaylorModelDP& x, double c) { return x.create_constant(exact_taylor_parameter(c)); },
        [](const ValidatedTaylorModelDP& x) { return 1 + x; });
}

} // namespace

NeuroSymbolicEvaluator::NeuroSymbolicEvaluator(NeuralParameterSnapshot snapshot)
    : snapshot_(std::move(snapshot)) {}

const NeuralParameterSnapshot& NeuroSymbolicEvaluator::snapshot() const noexcept {
    return snapshot_;
}

namespace {

// Temporary algorithm state only; the public mathematical result is a list
// of existing ValidatedConstrainedImageSet objects.
struct TaylorActivationBranch {
    std::vector<ValidatedTaylorModelDP> state;
    std::vector<ValidatedTaylorModelDP> outputs;
    List<ValidatedConstraint> constraints;
};

ValidatedConstraint relu_parameter_guard(
    const ValidatedTaylorModelDP& preactivation,
    const ExactBoxType& parameter_domain,
    bool active) {
    // If the true preactivation z(s) lies in p(s) +/- e, its sign implies:
    //   z(s) >= 0  => p(s) >= -e
    //   z(s) <= 0  => p(s) <= +e.
    // Use p as a separate, exact polynomial guard; clobber() is deliberately
    // applied only to the guard's polynomial copy, never to a propagated map.
    auto polynomial = preactivation;
    const auto error = preactivation.error().raw().get_d();
    polynomial.clobber();
    ValidatedScalarMultivariateTaylorFunctionModelDP patch(parameter_domain, polynomial);
    ValidatedScalarMultivariateFunctionModelDP model(patch);
    ValidatedScalarMultivariateFunction function(model.raw_pointer()->_clone());
    const ValidatedNumber e(exact_taylor_parameter(error));
    return active ? ((-e) <= function) : (function <= e);
}

} // namespace

List<ValidatedConstrainedImageSet>
    NeuroSymbolicEvaluator::branched_taylor(
        const Vector<ValidatedTaylorModelDP>& input,
        SizeType max_branches) const {
    const auto& network = snapshot_.network();
    if (input.size() != network.input_dimension())
        throw std::invalid_argument("Wrong number of neural Taylor inputs");
    if (max_branches == 0u)
        throw std::invalid_argument("Neural Taylor branch limit must be positive");

    const SizeType parameter_dimension = input[0].argument_size();
    const ExactBoxType parameter_domain = ExactBoxType::unit_box(parameter_dimension);

    TaylorActivationBranch initial;
    initial.state.reserve(input.size());
    for (SizeType i = 0u; i < input.size(); ++i) {
        if (input[i].argument_size() != parameter_dimension)
            throw std::invalid_argument("Incompatible neural Taylor parameter dimensions");
        check_finite_taylor(input[i]);
        initial.state.push_back(input[i]);
    }
    std::vector<TaylorActivationBranch> branches;
    branches.push_back(std::move(initial));

    const auto& layers = network.layers();
    for (SizeType l = 0u; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        for (SizeType o = 0u; o < layer.outputs; ++o) {
            std::vector<TaylorActivationBranch> advanced;
            for (auto& branch: branches) {
                const auto pre = neural_affine_neuron(
                    snapshot_, l, o, branch.state,
                    [](const ValidatedTaylorModelDP& x, double c) {
                        return x.create_constant(exact_taylor_parameter(c));
                    },
                    [](ValidatedTaylorModelDP& sum, double w, const ValidatedTaylorModelDP& x) {
                        sum += x * exact_taylor_parameter(w);
                        check_finite_taylor(sum);
                    });

                if (layer.activation == NeuralActivation::Relu) {
                    const auto range = pre.range();
                    if (range.lower_bound().raw().get_d() >= 0.0) {
                        branch.outputs.push_back(pre);
                    } else if (range.upper_bound().raw().get_d() <= 0.0) {
                        branch.outputs.push_back(pre.create_zero());
                    } else {
                        // Two branches cover all realisations represented by
                        // the Taylor remainder; neither assumes its sign.
                        if (advanced.size() >= max_branches - 1u)
                            throw std::length_error("Neural ReLU branch limit exceeded");
                        auto inactive = branch;
                        inactive.outputs.push_back(pre.create_zero());
                        inactive.constraints.append(
                            relu_parameter_guard(pre, parameter_domain, false));
                        advanced.push_back(std::move(inactive));
                        branch.outputs.push_back(pre);
                        branch.constraints.append(
                            relu_parameter_guard(pre, parameter_domain, true));
                    }
                } else {
                    branch.outputs.push_back(activate_taylor(pre, layer.activation));
                }

                check_finite_taylor(branch.outputs.back());
                if (advanced.size() >= max_branches)
                    throw std::length_error("Neural ReLU branch limit exceeded");
                advanced.push_back(std::move(branch));
            }
            branches.swap(advanced);
        }

        for (auto& branch: branches) {
            branch.state.swap(branch.outputs);
            branch.outputs.clear();
        }
    }

    List<ValidatedConstrainedImageSet> result;
    for (const auto& branch: branches) {
        Vector<ValidatedTaylorModelDP> models(branch.state.size(), branch.state[0]);
        for (SizeType i = 0u; i < branch.state.size(); ++i)
            models[i] = branch.state[i];
        ValidatedVectorMultivariateTaylorFunctionModelDP patch(parameter_domain, models);
        ValidatedConstrainedImageSet image(
            parameter_domain, ValidatedVectorMultivariateFunctionModelDP(patch));
        for (const auto& constraint: branch.constraints)
            image.new_parameter_constraint(constraint);
        result.append(std::move(image));
    }
    return result;
}

namespace {

// Every outward-rounded interval is a box of exact binary64 endpoints.
ExactIntervalType exact_interval_from_bounds(const FloatDPBounds& bounds) {
    const double lo = bounds.lower_raw().get_d();
    const double hi = bounds.upper_raw().get_d();
    // Interval arithmetic on validated, ordered inputs preserves ordering.
    if (!std::isfinite(lo) || !std::isfinite(hi))
        throw std::overflow_error("Nonfinite neural graph enclosure");
    return ExactIntervalType(ExactDouble(lo), ExactDouble(hi));
}

FloatDPBounds bounds_from_taylor(const ValidatedTaylorModelDP& input) {
    check_finite_taylor(input);
    const auto range = input.range();
    return FloatDPBounds(
        ExactDouble(range.lower_bound().raw().get_d()),
        ExactDouble(range.upper_bound().raw().get_d()), dp);
}

ValidatedNumber exact_graph_parameter(double value) {
    return ValidatedNumber(exact_taylor_parameter(value));
}

ValidatedScalarMultivariateFunction polynomial_of_taylor(
    const ValidatedTaylorModelDP& model, SizeType full_parameter_count) {
    const SizeType n = model.argument_size();
    auto polynomial = model;
    polynomial.clobber(); // Only the polynomial copy loses the remainder.
    const ExactBoxType unit = ExactBoxType::unit_box(n);
    ValidatedScalarMultivariateTaylorFunctionModelDP patch(unit, polynomial);
    ValidatedScalarMultivariateFunctionModelDP fm(patch);
    ValidatedScalarMultivariateFunction scalar(fm.raw_pointer()->_clone());
    // The first n parameters are the original Taylor variables.
    ValidatedVectorMultivariateFunction projection(n, full_parameter_count);
    for (SizeType i = 0u; i < n; ++i)
        projection.set(i,
                       ValidatedScalarMultivariateFunction::coordinate(full_parameter_count, i));
    return compose(scalar, projection);
}

} // namespace

ValidatedConstrainedImageSet NeuroSymbolicEvaluator::constrained_taylor(
    const Vector<ValidatedTaylorModelDP>& input) const {
    const auto& network = snapshot_.network();
    const SizeType input_count = input.size();
    if (input_count == 0u || input_count != network.input_dimension())
        throw std::invalid_argument("Wrong number of neural Taylor inputs");
    const SizeType n = input[0].argument_size();
    for (SizeType i = 0u; i < input_count; ++i) {
        if (input[i].argument_size() != n)
            throw std::invalid_argument("Incompatible neural Taylor parameter dimensions");
        check_finite_taylor(input[i]);
    }

    // Bound each auxiliary ReLU output using independent, directed-rounded
    // interval propagation. Constraints may later reduce these coarse bounds.
    std::vector<ExactIntervalType> auxiliary_intervals;
    auxiliary_intervals.reserve(input_count);
    std::vector<FloatDPBounds> interval_state;
    interval_state.reserve(input_count);
    for (SizeType i = 0u; i < input_count; ++i) {
        const auto bounds = bounds_from_taylor(input[i]);
        auxiliary_intervals.push_back(exact_interval_from_bounds(bounds));
        interval_state.push_back(bounds);
    }
    const auto& layers = network.layers();
    SizeType relu_count = 0u;
    for (SizeType l = 0u; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        std::vector<FloatDPBounds> interval_output;
        interval_output.reserve(layer.outputs);
        for (SizeType j = 0u; j < layer.outputs; ++j) {
            const auto z = neural_affine_neuron(
                snapshot_, l, j, interval_state,
                [](const FloatDPBounds&, double c) { return exact_taylor_parameter(c); },
                [](FloatDPBounds& sum, double w, const FloatDPBounds& x) {
                    sum = sum + exact_taylor_parameter(w) * x;
                    exact_interval_from_bounds(sum);
                });
            const auto y = neural_activate(
                z, layer.activation,
                [](const FloatDPBounds&, double c) { return exact_taylor_parameter(c); },
                [](const FloatDPBounds& x) { return sigmoid(x); },
                [](const FloatDPBounds& x) { return softplus(x); });
            if (layer.activation == NeuralActivation::Relu) {
                auxiliary_intervals.push_back(exact_interval_from_bounds(y));
                ++relu_count;
            }
            exact_interval_from_bounds(y);
            interval_output.push_back(y);
        }
        interval_state.swap(interval_output);
    }

    const SizeType total_count = n + input_count + relu_count;
    ExactBoxType domain(total_count);
    for (SizeType i = 0u; i < n; ++i)
        domain[i] = ExactIntervalType(-1, 1);
    for (SizeType i = 0u; i < auxiliary_intervals.size(); ++i)
        domain[n + i] = auxiliary_intervals[i];

    List<ValidatedConstraint> constraints;
    std::vector<ValidatedScalarMultivariateFunction> state;
    state.reserve(input_count);
    for (SizeType i = 0u; i < input_count; ++i) {
        const auto x = ValidatedScalarMultivariateFunction::coordinate(
            total_count, n + i);
        const auto p = polynomial_of_taylor(input[i], total_count);
        const auto remainder = exact_graph_parameter(
            input[i].error().raw().get_d());
        // True x_i(s) belongs to p_i(s) +/- remainder.
        constraints.append(ValidatedConstraint(-remainder, x - p, remainder));
        state.push_back(x);
    }

    SizeType next_relu = n + input_count;
    for (SizeType l = 0u; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        std::vector<ValidatedScalarMultivariateFunction> next;
        next.reserve(layer.outputs);
        for (SizeType j = 0u; j < layer.outputs; ++j) {
            const auto z = neural_affine_neuron(
                snapshot_, l, j, state,
                [total_count](const ValidatedScalarMultivariateFunction&, double c) {
                    return ValidatedScalarMultivariateFunction::constant(total_count, exact_graph_parameter(c));
                },
                [](ValidatedScalarMultivariateFunction& sum, double w, const ValidatedScalarMultivariateFunction& x) {
                    sum = sum + x * exact_graph_parameter(w);
                });
            if (layer.activation == NeuralActivation::Relu) {
                const auto y = ValidatedScalarMultivariateFunction::coordinate(
                    total_count, next_relu++);
                constraints.append(exact_graph_parameter(0.0) <= y);
                constraints.append((z - y) <= exact_graph_parameter(0.0));
                constraints.append(ValidatedConstraint(
                    exact_graph_parameter(0.0), y * (y - z),
                    exact_graph_parameter(0.0)));
                next.push_back(y);
            } else {
                next.push_back(neural_activate_elementary(
                    z, layer.activation,
                    [total_count](const ValidatedScalarMultivariateFunction&, double c) {
                        return ValidatedScalarMultivariateFunction::constant(total_count, exact_graph_parameter(c));
                    },
                    [](const ValidatedScalarMultivariateFunction& x) { return 1 + x; }));
            }
        }
        state.swap(next);
    }

    List<ValidatedScalarMultivariateFunction> outputs;
    for (const auto& fn: state)
        outputs.append(fn);
    ValidatedConstrainedImageSet result(
        domain, ValidatedVectorMultivariateFunction(outputs));
    for (const auto& constraint: constraints)
        result.new_parameter_constraint(constraint);
    return result;
}

} // namespace Ariadne
