/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2022  Rapfi developers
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
#include <memory>

namespace Evaluation::mix9svq {

// Weight layout and the incremental accumulator are implementation details
// (see mix9svqnnue.cpp); only the Evaluator plugin surface is public.
struct VQMapping;
template <class Mapping>
struct Weight;
class Accumulator;

template <class Mapping>
class MixEvaluator
    : public mixnet::GroupedEvaluator<MixEvaluator<Mapping>, Weight<Mapping>, Accumulator>
{
    using Base = mixnet::GroupedEvaluator<MixEvaluator<Mapping>, Weight<Mapping>, Accumulator>;

public:
    MixEvaluator(int                          boardSize,
                 Rule                         rule,
                 Numa::NumaNodeId             numaNodeId,
                 const std::filesystem::path &blackWeightPath,
                 const std::filesystem::path &whiteWeightPath);
    ~MixEvaluator() override;
    bool reproduciblePolicy() const override { return true; }

    ValueType evaluateValue(const Board &board, AccLevel level) override;
    void      evaluatePolicy(const Board &board, PolicyBuffer &policyBuffer, AccLevel level) override;
};

extern template class MixEvaluator<VQMapping>;
using Evaluator = MixEvaluator<VQMapping>;

std::unique_ptr<Evaluation::Evaluator> makeDenseEvaluator(int                          boardSize,
                                                          Rule                         rule,
                                                          Numa::NumaNodeId             numaId,
                                                          const std::filesystem::path &black,
                                                          const std::filesystem::path &white);

}  // namespace Evaluation::mix9svq
