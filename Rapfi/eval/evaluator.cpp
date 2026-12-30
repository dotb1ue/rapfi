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

#include "evaluator.h"

#include "../game/board.h"
#include "scoretables.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace Evaluation {

ValueType::ValueType(float winLogits, float lossLogits, float drawLogits, bool applySoftmax)
    : winProb(winLogits)
    , lossProb(lossLogits)
    , drawProb(drawLogits)
{
    if (applySoftmax) {
        float maxValue = std::max(std::max(winLogits, lossLogits), drawLogits);
        winProb        = std::exp(winLogits - maxValue);
        lossProb       = std::exp(lossLogits - maxValue);
        drawProb       = std::exp(drawLogits - maxValue);
        float invSum   = 1.0f / (winProb + lossProb + drawProb);
        winProb *= invSum;
        lossProb *= invSum;
        drawProb *= invSum;
    }

    // Keep invalid network outputs out of the float-to-integer conversion.
    float rate = winningRate();
    if (UNLIKELY(!(rate >= 0.0f && rate <= 1.0f))) {
        winProb = lossProb = rate = 0.5f;
        drawProb = 0.0f;
    }
    val = Evaluation::winRateToValue(rate);
}

ValueType ValueType::valueOfDrawWinRate(float drawWinRate, float newdrawProb)
{
    assert(0 <= drawWinRate && drawWinRate <= 1);
    assert(newdrawProb <= drawProb);

    float extraDrawRate = drawProb - newdrawProb;
    float drawWinProb   = extraDrawRate * drawWinRate;
    float drawLossProb  = extraDrawRate * (1.0f - drawWinRate);

    return ValueType(winProb + drawWinProb, lossProb + drawLossProb, newdrawProb, false);
}

PolicyBuffer::PolicyBuffer(int boardWidth, int boardHeight)
    : boardWidth(boardWidth)
    , bufferSize(boardWidth * boardHeight)
    , scoreBias(0)
{
    assert(boardWidth > 0 && boardWidth <= MAX_BOARD_SIZE);
    assert(boardHeight > 0 && boardHeight <= MAX_BOARD_SIZE);
}

void PolicyBuffer::setComputeFlagForAllCell(const Board &board, bool enabled)
{
    FOR_EVERY_POSITION(&board, pos)
    {
        setComputeFlag(pos, enabled);
    }
}

void PolicyBuffer::setComputeFlagForAllEmptyCell(const Board &board, bool enabled)
{
    FOR_EVERY_EMPTY_POS(&board, pos)
    {
        setComputeFlag(pos, enabled);
    }
}

void PolicyBuffer::setComputeFlagForAllCandidateCell(const Board &board, bool enabled)
{
    const Bitboard candidates = board.candidateIterSet();
    // The padded bitboard packs two 32-bit rows in each word. Wall bits
    // are already zero because candidateIterSet intersects empty cells.
    for (int y = 0; y < board.size(); ++y) {
        const int      row   = y + BOARD_BOUNDARY;
        const int      shift = (row & 1) * FULL_BOARD_SIZE;
        const uint32_t mask  = uint32_t(candidates.words[row / 2] >> shift) >> BOARD_BOUNDARY;
        computeRows[y]       = enabled ? computeRows[y] | mask : computeRows[y] & ~mask;
    }
}

void PolicyBuffer::applySoftmax(PolicyType temp)
{
    // Visit each requested spatial logit once in the original row-major reduction order.
    auto forEachLogit = [&](auto visit) {
        for (int y = 0, base = 0; base < bufferSize; ++y, base += boardWidth) {
            uint64_t bits = computeRow(y);
            while (bits)
                visit(policy[base + pop_lsb(bits)]);
        }
    };

    PolicyType maxPolicy = std::numeric_limits<PolicyType>::lowest();
    forEachLogit([&](PolicyType p) { maxPolicy = std::max(maxPolicy, p); });

    PolicyType       sumPolicy = 0;
    const PolicyType invTemp   = 1.0f / temp;
    forEachLogit([&](PolicyType &p) { sumPolicy += p = std::exp((p - maxPolicy) * invTemp); });
    if (sumPolicy == 0)
        return;

    const PolicyType invSumPolicy = 1 / sumPolicy;
    forEachLogit([&](PolicyType &p) { p *= invSumPolicy; });
}

Evaluator::Evaluator(int boardSize, Rule rule) : boardSize(boardSize), rule(rule) {}

void Evaluator::syncWithBoard(const Board &board)
{
    initEmptyBoard();

    // Clone an empty board for replay moves.
    Board boardClone {board.size()};
    boardClone.newGame(rule);

    for (int i = 0; i < board.ply(); i++) {
        Pos pos = board.getHistoryMove(i);

        if (pos == Pos::PASS) {
            boardClone.move(rule, Pos::PASS);
            afterPass(boardClone);
        }
        else {
            beforeMove(boardClone, pos);
            boardClone.move(rule, pos);
            afterMove(boardClone, pos);
        }
    }
}

}  // namespace Evaluation
