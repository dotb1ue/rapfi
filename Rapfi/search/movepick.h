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

#include "../game/bitboard.h"
#include "../game/movegen.h"
#include "history.h"

#include <memory>
#include <utility>

#ifdef POLICY_TRAINING
    #include "../tuning/policytrace.h"
#endif

namespace Search {

/// Direct-mapped raw policy scores for one worker and one root search.
struct MainPolicyCache
{
    static constexpr size_t Capacity = 1024;  // Shared budget across all workers.
    static constexpr int    MaxMoves = 256;

    struct Entry
    {
        HashKey  key;
        uint16_t count = 0;  // Empty lists bypass the cache.
        Color    side;
        uint64_t rows[MAX_BOARD_SIZE];
        Bitboard candidates;
        Score    scores[MaxMoves];

        bool matches(const Board &board, int length) const;
        void store(const Board &board, const ScoredMove *moves, int length);
    };

    void allocate(size_t workers);

    std::unique_ptr<Entry[]> entries;
    size_t                   mask = 0;
};

/// MovePicker class is used to pick one legal move at a time from the current
/// position. In order to improve the efficiency of the alpha beta algorithm,
/// it attempts to return the moves which are most likely to get a cut-off first.
class MovePicker
{
public:
    enum SearchType {
        ROOT,
        MAIN,
        QVCF,
    };
    template <SearchType ST>
    struct ExtraArgs
    {};

    /// Construct a MovePicker object with arguments used to decide which
    /// generation phase to set and provide information for move ordering.
    template <SearchType ST>
    MovePicker(Rule rule, const Board &board, ExtraArgs<ST> args);
    MovePicker(const MovePicker &)            = delete;
    MovePicker &operator=(const MovePicker &) = delete;

    /// Gets the next move in the sorted move list.
    /// Allow deferred sorting when the caller can skip a count-pruned tail.
    [[nodiscard]] Pos operator()(bool allowPrefix = false);

    /// Consume the remaining normalized moves as a range owned by this picker.
    /// With replayPrefix > 0 the full count is still returned. For replayable
    /// lists longer than that prefix, consume only the first replayPrefix entries.
    std::pair<const ScoredMove *, const ScoredMove *>
    takeNormalizedMoves(unsigned replayPrefix = 0);

    /// Ordinary lists scored by a position-only model can
    /// be replayed from the scoring mask before Renju legality filtering.
    bool            canReplayPolicy() const { return replayable; }
    static unsigned policyMaskSize(bool wide) { return wide ? 3 * MAX_BOARD_SIZE : 2 * 15; }
    void            savePolicyMask(unsigned char *mask) const;
    static void
    replayPolicy(const Board &board, const unsigned char *mask, ScoredMove *moves, unsigned prefix);

    /// Skip to the last eligible move once the picker has prepared its final list.
    void skipToLast(Pos excluded);

    /// Whether evaluator-policy search heuristics may use this picker's scores.
    /// Only a score from the policy evaluator enables these heuristics.
    bool hasPolicyScore() const { return hasPolicy; }
    /// Whether this movepicker computes normalized policy score.
    bool hasNormalizedPolicy() const { return useNormalizedPolicy; }
    /// Normalized prior of the last generated move, when normalization was requested.
    float curMoveNormalizePolicy() const
    {
        assert(useNormalizedPolicy && lastMove);
        return lastMove->policy;
    }
    /// Keep pruning and reductions independent of the history weight used for sorting.
    Score curMoveScore() const
    {
        if (!lastMove)
            return 0;
        return hasPolicy && !useNormalizedPolicy ? lastMove->scores.search : lastMove->score;
    }
#ifdef POLICY_TRAINING
    Tuning::PolicyTraceEvent     *policyTraceEvent() { return traceEvent.get(); }
    Tuning::PolicyTraceCandidate *policyTraceCandidate(Pos move);
    void                          commitPolicyTrace();
    void                          discardPolicyTrace() { traceEvent.reset(); }
#endif

private:
    enum PickType { Next, Heap };
    enum ScoreType {
        CLASSICAL_ONLY = 0,
        POLICY         = 0b001,
        MAIN_HISTORY   = 0b010,
        COUNTER_MOVE   = 0b100,
    };

    template <PickType T, typename Pred>
    Pos pickNextMove(ScoredMove *stop, Pred);
    template <ScoreType T>
    auto orderingScorer(Color self, bool trace);
    ScoredMove *generateClassicalMain();
    void        preparePolicyMain(unsigned replayPrefix);
    template <ScoreType T>
    void scoreAllMoves();
    /// Score all generated moves and partial-sort them best-first: by policy when
    /// normalized policy is enabled, otherwise by source scores plus the extra
    /// heuristic terms in `ExtraFlags`. The source is evaluator policy when available,
    /// with Classical scoring as the fallback. Normalized priors omit history terms.
    template <ScoreType ExtraFlags>
    void scoreAndSortMoves();
#ifdef POLICY_TRAINING
    void beginPolicyTrace();
    void recordPolicyTraceCandidate(const ScoredMove &move, int historyBonus, int counterMoveBonus);
    void capturePolicyTraceOrder();
#endif
    ScoredMove *begin() { return curMove; }
    ScoredMove *end() { return endMove; }

    const Board       &board;
    MoveHistoryScoring historyScoring;
    int8_t             stage;
    Rule               rule;
    Pos                ttMove;
    bool               allowPlainB4InVCF;
    bool               hasPolicy;
    bool               replayable = false;
    bool               useNormalizedPolicy;
    // BUG: stored but not yet applied - scoreAllMoves() calls applySoftmax() at the
    // default temperature 1.0. Keep the plumbing; wiring it is a pending (SPRT-gated) fix.
    float             normalizedPolicyTemp;
    MainPolicyCache  *policyCache = nullptr;
    const ScoredMove *lastMove    = nullptr;
    ScoredMove       *curMove, *endMove;
    ScoredMove  moves[MAX_MOVES];
#ifdef POLICY_TRAINING
    bool                                      traceEligible;
    uint16_t                                  tracePolicyOrdinal = 0;
    std::unique_ptr<Tuning::PolicyTraceEvent> traceEvent;
#endif
};

template <>
struct MovePicker::ExtraArgs<MovePicker::ROOT>
{
    bool  useNormalizedPolicy  = false;
    float normalizedPolicyTemp = 1.0f;
};

template <>
struct MovePicker::ExtraArgs<MovePicker::MAIN>
{
    Pos                ttMove;
    MoveHistoryScoring historyScoring;
    bool               useNormalizedPolicy  = false;
    float              normalizedPolicyTemp = 1.0f;
    MainPolicyCache   *policyCache          = nullptr;
};

template <>
struct MovePicker::ExtraArgs<MovePicker::QVCF>
{
    Pos      ttMove;
    Depth    depth;  // negative depth in qvcf search
    Pattern4 previousSelfP4[2];

    bool allowPlainB4() const
    {
        return depth >= DEPTH_QVCF_FULL
               || (previousSelfP4[0] >= D_BLOCK4_PLUS && previousSelfP4[1] >= D_BLOCK4_PLUS);
    }
};

#ifdef POLICY_TRAINING
using MctsVcfPicker = MovePicker;  // Preserve the full policy trace.
#else
/// SimpleVCF never plays a TT move. Its list is either one forced reply
/// or a subset of the fixed QVCF neighborhood, even on the largest board.
class MctsVcfPicker
{
public:
    MctsVcfPicker(Rule rule, const Board &board, MovePicker::ExtraArgs<MovePicker::QVCF> args);
    MctsVcfPicker(const MctsVcfPicker &)               = delete;
    MctsVcfPicker    &operator=(const MctsVcfPicker &) = delete;
    [[nodiscard]] Pos operator()();

private:
    const Board &board;
    bool         checkForbidden;
    ScoredMove   moves[RANGE_SQUARE2_LINE4.size()];
    ScoredMove  *next, *end;
};
#endif

}  // namespace Search
