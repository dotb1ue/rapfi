/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2024  Rapfi developers
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "../core/platform.h"
#include "mixevaluator.h"

#include <filesystem>

namespace Evaluation::mix10 {

template <int FeatureDim, bool VQ, int ConvDim = 32, int ValueDim = 64>
struct Weight;
template <int FeatureDim, int ConvDim = 32, int ValueDim = 64>
class Accumulator;

template <int FeatureDim, bool VQ, int ConvDim = 32, int ValueDim = 64>
class TypedEvaluator
    : public mixnet::GroupedEvaluator<TypedEvaluator<FeatureDim, VQ, ConvDim, ValueDim>,
                                      Weight<FeatureDim, VQ, ConvDim, ValueDim>,
                                      Accumulator<FeatureDim, ConvDim, ValueDim>>
{
    using Base = mixnet::GroupedEvaluator<TypedEvaluator,
                                          Weight<FeatureDim, VQ, ConvDim, ValueDim>,
                                          Accumulator<FeatureDim, ConvDim, ValueDim>>;

public:
    TypedEvaluator(int                          boardSize,
                   Rule                         rule,
                   Numa::NumaNodeId             numaId,
                   const std::filesystem::path &black,
                   const std::filesystem::path &white);
    ~TypedEvaluator() override;

    int getNumPolicyAccLevel() const override
    {
        return this->rule == FREESTYLE && (this->boardSize == 15 || this->boardSize == 20) ? 2 : 1;
    }

    ValueType evaluateValue(const Board &board, AccLevel level) override;
    void evaluatePolicy(const Board &board, PolicyBuffer &policyBuffer, AccLevel level) override;
};

using Evaluator = TypedEvaluator<64, false>;

std::unique_ptr<Evaluation::Evaluator> makeEvaluator(int                          boardSize,
                                                     Rule                         rule,
                                                     Numa::NumaNodeId             numaId,
                                                     const std::filesystem::path &black,
                                                     const std::filesystem::path &white,
                                                     bool                         vq);

}  // namespace Evaluation::mix10
