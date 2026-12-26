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

#include "timecontrol.h"

#include "searchconfig.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>

using Search::TimeCfg;

namespace {

// Cap before narrowing. Even the unlimited sentinel rounds up to 2^63 in floating point.
Time clockBudget(double ms, Time cap = std::numeric_limits<Time>::max())
{
    return ms >= double(cap) ? cap : Time(ms);
}

/// Move importance regarding to game ply.
/// The curve is made from pure experience, better to be tuned with statistical data.
float moveImportance(int ply)
{
    constexpr float XScale = 8;
    constexpr float XShift = 50;
    constexpr float Skew   = 0.08;
    constexpr float OCoeff = 0.1;
    constexpr float OScale = 0.04;

    float basic        = std::pow(1 + std::exp((ply - XShift) / XScale), -Skew);
    float openingBonus = OCoeff * std::exp(-OScale * ply);

    return std::max(basic + openingBonus, 0.01f);
}

/// Divisor for max turn time. We generally risk less time on higher depth as search
/// time grows exponentially with the serach depth.
float timeDivisor(int depth)
{
    return TimeCfg.timeDivisorBias
           + TimeCfg.timeDivisorScale * std::pow(float(depth), TimeCfg.timeDivisorDepthPow);
}

}  // namespace

namespace Search {

void TimeControl::init(Time turnTime, Time matchTime, Time matchTimeLeft, MoveParams params)
{
    startTime      = now();
    iterationShare = 0;
    if (matchTime == 0)  // unlimited match time
        matchTimeLeft = std::numeric_limits<Time>::max();

    float movesToGo = std::max(params.movesLeft, 1);
    maximumTime     = clockBudget(matchTimeLeft / std::min(TimeCfg.matchSpaceMin, movesToGo));
    maximumTime     = std::max(std::min(turnTime, maximumTime) - TimeCfg.turnTimeReserved, (Time)0);
    optimumTime     = clockBudget(maximumTime * TimeCfg.advancedStopRatio);

    // Compare turnTime * horizon < matchTimeLeft without overflowing a large turn limit.
    const int horizon = std::min(params.movesLeft, TimeCfg.moveHorizon);
    ampleMatchTime =
        matchTimeLeft > 0 && (horizon <= 0 || turnTime <= (matchTimeLeft - 1) / horizon);

    if (!ampleMatchTime) {
        Time match = clockBudget(matchTimeLeft / std::min(TimeCfg.matchSpace, movesToGo));
        Time turn =
            clockBudget(maximumTime / TimeCfg.averageBranchFactor * moveImportance(params.ply));
        optimumTime = std::min(optimumTime, std::min(turn, match));
    }

    assert(optimum() <= maximum());
}

void TimeControl::planIncrement(Rule rule, Time turnTime, Time bank, Time inc, MoveParams params)
{
    const Time available = std::min(turnTime, bank);
    const Time reserve   = std::max(TimeCfg.turnTimeReserved, 0);
    if (ampleMatchTime || available <= reserve || params.movesLeft <= 2)
        return;

    // Forecast only future credits that fit before the board or move limit.
    constexpr Time Overhead  = 10;
    const bool     freestyle = rule == Rule::FREESTYLE;
    const int      turns     = freestyle ? 19 : 20;
    const int      credits   = std::min(turns - 1, (params.movesLeft - 1) / 2);

    const double pool  = double(bank) + double(inc) * credits - Overhead * (turns + 2);
    const double phase = 0.75 + 0.80 / (1.0 + std::exp((params.ply - 52.0) / 14.0));
    const double target =
        std::max(1.0, std::floor(pool * (freestyle ? 106 : 100) * phase / (100.0 * turns)));

    // Only the current balance can pay for this move. Compute 4/5 without overflowing.
    const Time bankCap = bank / 5 * 4 + bank % 5 * 4 / 5 - Overhead;
    Time       cap     = std::min(available - reserve, std::max<Time>(1, bankCap));

    // Accumulated credits can lift the balance above the original match limit.
    if (turnTime < bank)
        cap = std::min(cap, std::max<Time>(turnTime - Overhead, 0));

    cap            = std::min(cap, bank - 1);
    optimumTime    = clockBudget(target, cap);
    maximumTime    = clockBudget(target * (freestyle ? 409 : 400) / 100.0, cap);
    iterationShare = freestyle ? 0.756 : 0.720;
}

bool TimeControl::checkStop(IterParams params, float &timeReduction) const
{
    // If given ample match time, just see if we have used all optimum time
    if (ampleMatchTime)
        return elapsed() >= optimum();

    if (iterationShare > 0) {
        // Missing or decisive scores carry no evidence of a falling evaluation.
        double falling = 1.0;
        if (std::abs(params.prevBestValue) < VALUE_MATE_IN_MAX_PLY
            && std::abs(params.bestValue) < VALUE_MATE_IN_MAX_PLY) {
            const int drop = params.prevBestValue - params.bestValue;
            falling = std::clamp(1.0 + 0.006 * drop, 0.55, 1.65);
        }

        const int stable = std::clamp(params.depth - params.lastBestMoveChangeDepth, 0, 12);
        timeReduction    = 1.0f + 0.03f * stable;

        const double reduction = std::clamp(
            std::sqrt(std::max(1.0, double(params.prevTimeReduction))) / timeReduction, 0.72, 1.35);
        const double changes = std::clamp(1.0 + 1.5 * params.averageBestMoveChanges, 1.0, 2.5);
        const bool dominant  = params.depth >= 6 && stable >= 4 && params.totalNodes
                               && params.leaderNodes > 0.88 * params.totalNodes;
        const double scale = falling * changes * reduction * (dominant ? 0.85 : 1.0);
        return elapsed() >= clockBudget(optimum() * iterationShare * scale, maximum());
    }

    // Calculate a optimum turn time scale factor based on bestmove changes,
    // bestmove stability and eval oscillation
    float valueDropped  = params.prevBestValue - params.bestValue;
    float fallingFactor = TimeCfg.fallingFactorScale * valueDropped + TimeCfg.fallingFactorBias;
    fallingFactor       = std::clamp(fallingFactor, 0.5f, 1.5f);

    // If the bestMove is stable over several iterations, reduce time accordingly
    int bestMoveStablePly = params.depth - params.lastBestMoveChangeDepth;
    timeReduction         = 1.0 + TimeCfg.bestmoveStableReductionScale * bestMoveStablePly;
    float reduction =
        std::pow(params.prevTimeReduction, TimeCfg.bestmoveStablePrevReductionPow) / timeReduction;

    // Use part of the gained time from a previous stable move for the current move
    float bestMoveInstability = 1 + 2 * params.averageBestMoveChanges;

    // Calculate tweaked max turn time and optimum turn time
    Time maxTurn  = clockBudget(maximum() / timeDivisor(params.depth));
    Time optiTurn = clockBudget(optimum() * bestMoveInstability * reduction * fallingFactor);
    Time turnTime = std::min(optiTurn, maxTurn);

    return elapsed() >= turnTime;
}

bool TimeControl::checkStop() const
{
    return elapsed() >= optimum();
}

}  // namespace Search
