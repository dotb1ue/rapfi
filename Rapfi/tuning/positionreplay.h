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

#include "../game/board.h"

#include <optional>
#include <vector>

namespace Tuning {

/// Owns a replay cursor for one conversion or preparation job. Callers may extend
/// the returned board with game moves before requesting the next position.
class PositionReplay
{
public:
    Board &set(int size, Rule rule, const std::vector<Pos> &moves)
    {
        if (!board || board->size() != size) {
            board.emplace(size);
            currentRule = RULE_NB;
        }

        // Reset unrelated games directly instead of undoing every move.
        if (currentRule != rule
            || (board->ply() && (moves.empty() || board->getHistoryMove(0) != moves.front()))) {
            currentRule = rule;
            board->newGame(rule);
        }
        board->setMoveSuffix(rule, 0, moves.data(), int(moves.size()));
        return *board;
    }

private:
    std::optional<Board> board;
    Rule                 currentRule = RULE_NB;
};

}  // namespace Tuning
