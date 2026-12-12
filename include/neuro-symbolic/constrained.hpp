/***************************************************************************
 *            validated.hpp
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

/** @file neuro-symbolic/constrained.hpp
 *  @brief Specialist validated neural constrained and branched image sets.
 */
#ifndef ARIADNE_NEURO_SYMBOLIC_CONSTRAINED_HPP
#define ARIADNE_NEURO_SYMBOLIC_CONSTRAINED_HPP

#include "set/function_set.hpp"

#include "neural-function/validated.hpp"

namespace Ariadne {

/** @brief Set-valued representations of a frozen neural network.
 *
 * Point, interval and direct Taylor evaluation belong to Neural Function.
 * This adapter retains the immutable snapshot and constructs constrained
 * image sets without invoking a solver.
 */
class NeuroSymbolicEvaluator {
  public:
    /** @brief Construct from an immutable network snapshot. */
    explicit NeuroSymbolicEvaluator(NeuralParameterSnapshot snapshot);

    /** @brief Return the immutable parameters used by this adapter. */
    const NeuralParameterSnapshot& snapshot() const noexcept;

    /** @brief Implicit neural graph as one validated constrained image set.
     *  Original Taylor parameters, uncertain inputs and ReLU outputs share
     *  an extended domain. ReLU uses exact complementarity constraints.
     */
    ValidatedConstrainedImageSet constrained_taylor(
        const Vector<ValidatedTaylorModelDP>& input) const;

    /** @brief Explicit activation branches on the original Taylor parameter box.
     *  @throws std::length_error if max_branches would be exceeded.
     */
    List<ValidatedConstrainedImageSet> branched_taylor(
        const Vector<ValidatedTaylorModelDP>& input,
        SizeType max_branches = 1024u) const;

  private:
    NeuralParameterSnapshot snapshot_;
};

} // namespace Ariadne

#endif // ARIADNE_NEURO_SYMBOLIC_CONSTRAINED_HPP
