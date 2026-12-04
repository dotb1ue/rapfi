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

#include "evaluator.h"

#include <memory>
#include <vector>

namespace Evaluation::mixnet {

/// A pending change can cancel the preceding change before the next evaluation.
struct MoveCache
{
    Color  oldColor, newColor;
    int8_t x, y;

    friend bool isContraryMove(MoveCache a, MoveCache b)
    {
        bool isSameCoord = a.x == b.x && a.y == b.y;
        bool isContrary  = a.oldColor == b.newColor && a.newColor == b.oldColor;
        return isSameCoord && isContrary;
    }
};

/// Each reference releases one acquisition from its model's registry.
template <class Weight>
using WeightReference = std::unique_ptr<Weight, void (*)(Weight *)>;

/// Board replay and per-perspective queues shared by grouped mix networks.
template <class Concrete, class Weight, class Accumulator>
class GroupedEvaluator : public Evaluation::Evaluator
{
public:
    void initEmptyBoard() override;
    void syncWithBoard(const Board &board) override;
    bool tryContinueRoot(const Board &previous, const Board &next) override;
    void beforeMove(const Board &board, Pos pos) override;
    void afterUndo(const Board &board, Pos pos) override;

protected:
    GroupedEvaluator(int boardSize, Rule rule, void (*release)(Weight *))
        : Evaluation::Evaluator(boardSize, rule)
        , weight {{nullptr, release}, {nullptr, release}}
    {}

    void initializeAccumulators();
    void flushMoveCache(Color side);

    WeightReference<Weight>      weight[2];
    std::unique_ptr<Accumulator> accumulator[2];

private:
    std::vector<MoveCache> moveCache[2];
    std::vector<Pos>       rootHistory;
};

}  // namespace Evaluation::mixnet
