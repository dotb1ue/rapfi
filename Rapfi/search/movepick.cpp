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

#include "movepick.h"

#include "../eval/classicalpolicy.h"
#include "../eval/evaluator.h"
#include "../eval/scoretables.h"
#include "../game/board.h"
#include "../game/movegen.h"
#include "searchthread.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>

namespace {

/// Move picking stages.
/// Usual procedure: X_TT -> X_MOVES -> ALLMOVES.
enum Stages {
    MAIN_TT,
    MAIN_MOVES,
    DEFENDFIVE_TT,
    DEFENDFIVE_MOVES,
    DEFENDFOUR_TT,
    DEFENDFOUR_MOVES,
    DEFENDB4F3_TT,
    DEFENDB4F3_MOVES,
    QVCF_TT,
    QVCF_MOVES,
    MAIN_REMAINDER,
    MAIN_PREFIX,
    MAIN_HEAP,
    ALLMOVES,
};

/// Append VCF moves using the rule-correct variant of the generator.
ScoredMove *generateVCFMoves(Rule rule, const Board &board, ScoredMove *moveList)
{
    return (rule == RENJU ? generate<VCF | RULE_RENJU> : generate<VCF>)(board, moveList);
}

/// Append defence moves against an opponent B4F3 threat using the rule-correct
/// variant of the generator.
ScoredMove *generateDefendB4F3Moves(Rule rule, const Board &board, ScoredMove *moveList)
{
    switch (rule) {
    default:
    case FREESTYLE: return generate<DEFEND_B4F3 | RULE_FREESTYLE>(board, moveList);
    case STANDARD: return generate<DEFEND_B4F3 | RULE_STANDARD>(board, moveList);
    case RENJU: return generate<DEFEND_B4F3 | RULE_RENJU>(board, moveList);
    }
}

constexpr size_t InsertionSortLimit = MAX_MOVES / 4;
constexpr size_t SortLimit          = MAX_MOVES * 2 / 3;
constexpr size_t MainPrefix         = 4;

// A heap exposes its greatest element. Reverse the entire ordering, including position ties.
constexpr auto HeapOrder = [](const ScoredMove &a, const ScoredMove &b) {
    return ScoredMove::ScoreComparator {}(b, a);
};

/// Partial sort the move list up to the score limit. It dynamiclly decides
/// which sorting algorithm to use based on how many moves are in the list.
template <typename Comparator>
void fastPartialSort(ScoredMove *begin, ScoredMove *end, Score limit, Comparator comp)
{
    size_t nMoves = end - begin;
    if (nMoves <= InsertionSortLimit) {
        // Sorts moves in descending order up to and including a given limit.
        // The order of moves smaller than the limit is left unspecified.
        for (ScoredMove *sortedEnd = begin, *p = begin + 1; p < end; ++p)
            if (p->score >= limit) {
                ScoredMove tmp = *p, *q;
                *p             = *++sortedEnd;
                for (q = sortedEnd; q != begin && comp(tmp, *(q - 1)); --q)
                    *q = *(q - 1);
                *q = tmp;
            }
    }
    else if (nMoves <= SortLimit) {
        std::sort(begin, end, comp);
    }
    else {
        std::partial_sort(begin, begin + SortLimit, end, comp);
    }
}

/// Make the first current move to have policy = 1.0f and the rest to have policy = 0.0f.
void markFirstMoveOneHot(ScoredMove *curMove, ScoredMove *endMove)
{
    for (auto *m = curMove; m != endMove; ++m)
        m->policy = m == curMove ? 1.0f : 0.0f;
}

}  // namespace

namespace Search {

/// MovePicker constructor at the root node.
/// Generate all legal moves for current side to move.
template <>
MovePicker::MovePicker(Rule rule, const Board &board, ExtraArgs<MovePicker::ROOT> args)
    : board(board)
    , historyScoring()
    , stage(ALLMOVES)
    , rule(rule)
    , ttMove(Pos::NONE)
    , allowPlainB4InVCF(false)
    , hasPolicy(false)
    , useNormalizedPolicy(args.useNormalizedPolicy)
    , normalizedPolicyTemp(args.normalizedPolicyTemp)
#ifdef POLICY_TRAINING
    , traceEligible(false)
#endif
{
    Color self = board.sideToMove(), oppo = ~self;
    curMove = moves;

    if (board.p4Count(self, A_FIVE)) {
        endMove = generate<WINNING>(board, curMove);
        if (useNormalizedPolicy)
            markFirstMoveOneHot(curMove, endMove);
    }
    else if (board.p4Count(oppo, A_FIVE)) {
        endMove = generate<DEFEND_FIVE>(board, curMove);
        if (useNormalizedPolicy)
            markFirstMoveOneHot(curMove, endMove);
    }
    else if (board.p4Count(self, B_FLEX4)) {
        endMove = generate<WINNING>(board, curMove);
        if (useNormalizedPolicy)
            markFirstMoveOneHot(curMove, endMove);
    }
    else if (board.p4Count(oppo, B_FLEX4)) {
        endMove = generate<DEFEND_FOUR | ALL>(board, curMove);
        endMove = generateVCFMoves(rule, board, endMove);
        if (useNormalizedPolicy)
            scoreAllMoves<POLICY>();
    }
    else if (board.p4Count(oppo, C_BLOCK4_FLEX3)
             && (rule != Rule::RENJU || validateOpponentCMove(board))) {
        endMove = generateDefendB4F3Moves(rule, board, curMove);

        if (endMove == curMove)
            endMove = generate<ALL>(board, curMove);
        else
            endMove = generateVCFMoves(rule, board, endMove);

        if (useNormalizedPolicy)
            scoreAllMoves<POLICY>();
    }
    else {
        endMove = generate<ALL>(board, curMove);
        if (useNormalizedPolicy)
            scoreAllMoves<POLICY>();
    }

    if (useNormalizedPolicy)
        fastPartialSort(curMove, endMove, 0, ScoredMove::PolicyComparator {});
}

/// MovePicker constructor for the main search.
template <>
MovePicker::MovePicker(Rule rule, const Board &board, ExtraArgs<MovePicker::MAIN> args)
    : board(board)
    , historyScoring(args.historyScoring)
    , rule(rule)
    , allowPlainB4InVCF(false)
    , hasPolicy(false)
    , useNormalizedPolicy(args.useNormalizedPolicy)
    , normalizedPolicyTemp(args.normalizedPolicyTemp)
#ifdef POLICY_TRAINING
    , traceEligible(true)
#endif
{
    Color self = board.sideToMove(), oppo = ~self;
    bool  ttmValid;

    // A TT probe can decode Pos::PASS from an aliased empty entry. PASS does
    // not address a board cell, so normalize it to NONE before any pattern
    // lookup (isLegal alone would accept it as a passable move).
    // A normalized pick must come from the generated list to receive its prior.
    if (args.useNormalizedPolicy || args.ttMove == Pos::PASS)
        args.ttMove = Pos::NONE;

    if (board.p4Count(oppo, A_FIVE)) {
        stage    = DEFENDFIVE_TT;
        ttmValid = board.pattern4(args.ttMove, oppo) == A_FIVE;
    }
    else if (board.p4Count(oppo, B_FLEX4)) {
        stage = DEFENDFOUR_TT;

        ttmValid = board.pattern4(args.ttMove, BLACK) >= E_BLOCK4
                   || board.pattern4(args.ttMove, BLACK) == FORBID
                   || board.pattern4(args.ttMove, WHITE) >= E_BLOCK4;
    }
    else if (board.p4Count(oppo, C_BLOCK4_FLEX3)
             && (rule != Rule::RENJU || validateOpponentCMove(board))) {
        stage    = DEFENDB4F3_TT;
        ttmValid = true;
    }
    else {
        stage    = MAIN_TT;
        ttmValid = true;
    }

    // check legality for defence ttmove
    ttmValid = ttmValid && board.isLegal(args.ttMove);

    stage += !ttmValid;
    ttMove = ttmValid ? args.ttMove : Pos::NONE;
}

/// MovePicker constructor for quick vcf search.
template <>
MovePicker::MovePicker(Rule rule, const Board &board, ExtraArgs<MovePicker::QVCF> args)
    : board(board)
    , historyScoring()
    , rule(rule)
    , allowPlainB4InVCF(
          args.depth >= DEPTH_QVCF_FULL
          || (args.previousSelfP4[0] >= D_BLOCK4_PLUS && args.previousSelfP4[1] >= D_BLOCK4_PLUS))
    , hasPolicy(false)
    , useNormalizedPolicy(false)
    , normalizedPolicyTemp(1.0f)
#ifdef POLICY_TRAINING
    , traceEligible(true)
#endif
{
    Color self = board.sideToMove(), oppo = ~self;
    bool  ttmValid;

    // A TT probe can decode Pos::PASS from an aliased empty entry. PASS does
    // not address a board cell, so normalize it to NONE before any pattern
    // lookup (isLegal alone would accept it as a passable move).
    if (args.ttMove == Pos::PASS)
        args.ttMove = Pos::NONE;

    if (board.p4Count(oppo, A_FIVE)) {
        stage    = DEFENDFIVE_TT;
        ttmValid = board.pattern4(args.ttMove, oppo) == A_FIVE;
    }
    else {
        stage    = QVCF_TT;
        ttmValid = board.pattern4(args.ttMove, self) >= E_BLOCK4;
    }

    // check legality for defence ttmove
    ttmValid = ttmValid && board.isLegal(args.ttMove);

    stage += !ttmValid;
    ttMove = ttmValid ? args.ttMove : Pos::NONE;
}

/// Return the next move satisfying a predicate function.
/// Selected move is recorded in curMoves. It never returns the TT move.
/// If there is no move left, it returns Pos::NONE.
template <MovePicker::PickType T, typename Pred>
Pos MovePicker::pickNextMove(ScoredMove *stop, Pred filter)
{
    bool forbidden = rule == Rule::RENJU && board.sideToMove() == BLACK;

    while (curMove < stop) {
        if constexpr (T == Heap)
            std::pop_heap(std::make_reverse_iterator(stop),
                          std::make_reverse_iterator(curMove),
                          HeapOrder);

        const bool isTtMove    = curMove->pos == ttMove;
        const bool isForbidden = forbidden && board.checkForbiddenPoint(curMove->pos);
        const bool accepted    = !isTtMove && !isForbidden && filter();
#ifdef POLICY_TRAINING
        if (Tuning::PolicyTraceCandidate *candidate = policyTraceCandidate(curMove->pos)) {
            if (candidate->disposition == Tuning::PolicyTraceDisposition::Pending) {
                if (isTtMove) {
                    candidate->filter      = Tuning::PolicyTraceFilter::TtMove;
                    candidate->disposition = Tuning::PolicyTraceDisposition::Filtered;
                }
                else if (isForbidden) {
                    candidate->filter      = Tuning::PolicyTraceFilter::Forbidden;
                    candidate->disposition = Tuning::PolicyTraceDisposition::Filtered;
                }
                else if (accepted) {
                    if (candidate->policyOrdinal == std::numeric_limits<uint16_t>::max())
                        candidate->policyOrdinal = tracePolicyOrdinal++;
                }
                else {
                    candidate->filter      = Tuning::PolicyTraceFilter::RootExcluded;
                    candidate->disposition = Tuning::PolicyTraceDisposition::Filtered;
                }
            }
        }
#endif
        if (accepted) {
            lastMove = curMove;
            return *curMove++;
        }

        curMove++;
    }

    return Pos::NONE;
}

/// Compute the raw policy score before applying history and countermove bonuses.
static Score classicalMoveScore(const Evaluation::ClassicalPolicyScorer &scorer,
                                const Board                             &board,
                                Color                                    self,
                                Pos                                      pos)
{
    const auto [black, white] = board.pcodePair(pos);
    return scorer.score(black, white, board.pattern4(pos, self), board.pattern4(pos, ~self));
}

/// Bind the previous move's reply once for this candidate list.
template <MovePicker::ScoreType Type>
auto MovePicker::orderingScorer(Color self, [[maybe_unused]] bool trace)
{
    Pos      counterMove   = Pos::NONE;
    Pattern4 counterMoveP4 = NONE;
    if constexpr (bool(Type & COUNTER_MOVE)) {
        if (historyScoring.counterMoveHistory) {
            Pos lastMove = board.getLastMove();
            if (board.isInBoard(lastMove)) {
                const auto entry =
                    (*historyScoring.counterMoveHistory)[~self][lastMove.moveIndex()].get();
                counterMove   = entry.first;
                counterMoveP4 = entry.second;
            }
        }
    }
    MainHistory::Rows rows {};
    if (bool(Type & MAIN_HISTORY) && historyScoring.mainHistory)
        rows = historyScoring.mainHistory->continuationRows(board);

    return [=](ScoredMove &m) {
        int historyBonus = 0;
        if (bool(Type & MAIN_HISTORY) && historyScoring.mainHistory) {
            auto type    = board.pattern4(m.pos, self) >= H_FLEX3 ? HIST_ATTACK : HIST_QUIET;
            historyBonus = historyScoring.mainHistory->orderingBonus(self, m.pos, type, rows);
        }

        int counterMoveBonus = 0;
        if constexpr (bool(Type & COUNTER_MOVE)) {
            if (m.pos == counterMove && counterMoveP4 <= board.pattern4(m.pos, self))
                counterMoveBonus = historyScoring.counterMoveBonus;
        }

        m.score = Evaluation::clampMoveScore(m.rawScore + historyBonus + counterMoveBonus);
#ifdef POLICY_TRAINING
        if (trace)
            recordPolicyTraceCandidate(m, historyBonus, counterMoveBonus);
#endif
    };
}

/// Score ordinary classical candidates during generation. Keep their order for the tail sort.
ScoredMove *MovePicker::generateClassicalMain()
{
    const Color                       self = board.sideToMove();
    Evaluation::ClassicalPolicyScorer scorer(rule, board);
    auto        scoreMove = orderingScorer<ScoreType(MAIN_HISTORY | COUNTER_MOVE)>(self, false);
    ScoredMove *best      = moves;
    ScoredMove *out       = moves;
    Score       bestScore = std::numeric_limits<Score>::lowest();
    FOR_EVERY_CAND_POS(&board, pos)
    {
        ScoredMove &m = *out++;
        m.pos         = pos;
        m.rawScore    = classicalMoveScore(scorer, board, self, pos);
        scoreMove(m);
        // Candidates arrive in ascending Pos order, so the first equal score wins.
        if (m.score > bestScore) {
            bestScore = m.score;
            best      = &m;
        }
    }
    endMove = out;
    // A short insertion sort keeps the original first move if no score reaches zero.
    if (size_t(out - moves) <= InsertionSortLimit && bestScore < 0)
        return moves;
    return best;
}

/// Score all remaining moves according to score type.
template <MovePicker::ScoreType Type>
void MovePicker::scoreAllMoves()
{
    using Evaluation::Evaluator;
    using Evaluation::PolicyBuffer;
    const Color self      = board.sideToMove();
    auto        scoreMove = orderingScorer<Type>(self, true);

    if constexpr (Type & POLICY) {
        Evaluator *evaluator = board.thisThread() ? board.thisThread()->evaluator.get() : nullptr;
        if (evaluator) {
            PolicyBuffer policy(board.size());
            for (auto &m : *this)
                policy.setComputeFlag(m.pos);
            evaluator->evaluatePolicy(board, policy);
            hasPolicy = true;
            for (auto &m : *this) {
                m.rawScore = policy.score(m.pos);
                scoreMove(m);
            }
            if (useNormalizedPolicy) {
                policy.applySoftmax();
                for (auto &m : *this)
                    m.policy = policy[m.pos];
            }
            return;
        }
    }

    Evaluation::ClassicalPolicyScorer scorer(rule, board);
#ifdef POLICY_TRAINING
    beginPolicyTrace();
#endif
    for (auto &m : *this) {
        m.rawScore = classicalMoveScore(scorer, board, self, m.pos);
        scoreMove(m);
    }
    if (useNormalizedPolicy && begin() != end()) {
        Score maxPolicyScore = begin()->rawScore;
        for (const auto &m : *this)
            maxPolicyScore = std::max(maxPolicyScore, m.rawScore);

        const float scale     = 1.0f / PolicyBuffer::ScoreScale;
        float       sumPolicy = 0;
        for (auto &m : *this)
            sumPolicy += m.policy = std::exp((m.rawScore - maxPolicyScore) * scale);
        float invSumPolicy = 1.0f / sumPolicy;
        for (auto &m : *this)
            m.policy *= invSumPolicy;
    }
}

template <MovePicker::ScoreType ExtraFlags>
void MovePicker::scoreAndSortMoves()
{
    if (useNormalizedPolicy) {
        scoreAllMoves<POLICY>();
        fastPartialSort(curMove, endMove, 0, ScoredMove::PolicyComparator {});
    }
    else {
        scoreAllMoves<ScoreType(POLICY | ExtraFlags)>();
        fastPartialSort(curMove, endMove, 0, ScoredMove::ScoreComparator {});
    }
#ifdef POLICY_TRAINING
    capturePolicyTraceOrder();
#endif
}

void MovePicker::skipToLast(Pos excluded)
{
    if (stage != ALLMOVES && stage != MAIN_PREFIX && stage != MAIN_HEAP)
        return;

    const bool forbidden = rule == Rule::RENJU && board.sideToMove() == BLACK;
    auto eligible = [&](Pos move) {
        return move != ttMove && move != excluded
               && !(forbidden && board.checkForbiddenPoint(move));
    };

    if (stage != ALLMOVES && curMove != endMove) {
        // In the reverse heap only the leaves can be worst. They precede the internal nodes.
        auto *stop = endMove;
        if (stage == MAIN_HEAP)
            stop -= (endMove - curMove) / 2;

        stage       = ALLMOVES;
        auto *worst = std::max_element(curMove, stop, ScoredMove::ScoreComparator {});
        if (eligible(worst->pos)) {
            curMove = worst;
            endMove = worst + 1;
            return;
        }
        std::sort(curMove, endMove, ScoredMove::ScoreComparator {});
        --endMove;  // The sorted last record already failed the eligibility check.
    }

    while (curMove != endMove) {
        if (eligible(endMove[-1].pos)) {
            curMove = endMove - 1;
            return;
        }
        --endMove;
    }
}

/// Pick the next legal move until there is no legal move left.
/// @return Next legal move, or Pos::NONE if there is no legal move left.
Pos MovePicker::operator()(bool allowPrefix)
{
top:
    switch (stage) {
    case MAIN_TT:
    case DEFENDFIVE_TT:
    case DEFENDFOUR_TT:
    case DEFENDB4F3_TT:
    case QVCF_TT: ++stage; return ttMove;

    case MAIN_MOVES:
        assert(!board.p4Count(~board.sideToMove(), A_FIVE));
        assert(!board.p4Count(~board.sideToMove(), B_FLEX4));

        curMove = moves;
        if (!useNormalizedPolicy
            && (!board.thisThread() || !board.thisThread()->evaluator)
#ifdef POLICY_TRAINING
            && (!board.thisThread() || !board.thisThread()->engine.policyTraceSession())
#endif
        ) {
            // Keep generation order intact so a second inspection can reproduce the entire tail.
            curMove = generateClassicalMain();
            if (endMove - moves <= 1) {
                stage = ALLMOVES;
                goto top;
            }
            stage = MAIN_REMAINDER;
            if (Pos move = pickNextMove<Next>(curMove + 1, []() { return true; }))
                return move;
            goto top;
        }
        endMove = generate<ALL>(board, curMove);
        if (useNormalizedPolicy) {
            scoreAndSortMoves<ScoreType(MAIN_HISTORY | COUNTER_MOVE)>();
            stage = ALLMOVES;
            goto top;
        }
        scoreAllMoves<ScoreType(POLICY | MAIN_HISTORY | COUNTER_MOVE)>();
        [[fallthrough]];

    case MAIN_REMAINDER:
        // Classical generation has already inspected the best move.
        curMove = moves + (stage == MAIN_REMAINDER);
#ifndef POLICY_TRAINING
        // Only the full-sort range orders every move by the same comparator.
        if (allowPrefix && size_t(endMove - moves) > InsertionSortLimit
            && size_t(endMove - moves) <= SortLimit) {
            std::partial_sort(moves, moves + MainPrefix, endMove, ScoredMove::ScoreComparator {});
            stage = MAIN_PREFIX;
            goto top;
        }
#endif
        fastPartialSort(moves, endMove, 0, ScoredMove::ScoreComparator {});
#ifdef POLICY_TRAINING
        if (stage == MAIN_MOVES)
            capturePolicyTraceOrder();
#endif
        stage = ALLMOVES;
        goto top;

    case MAIN_PREFIX:
        if (Pos move = pickNextMove<Next>(moves + MainPrefix, []() { return true; }))
            return move;
        if (!hasPolicy) {
            std::sort(curMove, endMove, ScoredMove::ScoreComparator {});
            stage = ALLMOVES;
            goto top;
        }

        // Heapify only on demand. Reverse iterators put each popped record at curMove,
        // leaving the unread suffix ready for the next pick or a jump to the last move.
        std::make_heap(std::make_reverse_iterator(endMove),
                       std::make_reverse_iterator(curMove),
                       HeapOrder);
        stage = MAIN_HEAP;
        [[fallthrough]];

    case MAIN_HEAP: return pickNextMove<Heap>(endMove, []() { return true; });

    case DEFENDFIVE_MOVES:
        assert(board.p4Count(~board.sideToMove(), A_FIVE));

        curMove = moves;
        endMove = !ttMove ? generate<DEFEND_FIVE>(board, moves) : moves;
        if (useNormalizedPolicy)
            markFirstMoveOneHot(curMove, endMove);

        stage = ALLMOVES;
        goto top;

    case DEFENDFOUR_MOVES:
        assert(board.p4Count(~board.sideToMove(), B_FLEX4));

        curMove = moves;
        endMove = generate<DEFEND_FOUR>(board, curMove);
        endMove = generateVCFMoves(rule, board, endMove);
        scoreAndSortMoves<MAIN_HISTORY>();

        stage = ALLMOVES;
        goto top;

    case DEFENDB4F3_MOVES:
        assert(board.p4Count(~board.sideToMove(), C_BLOCK4_FLEX3));

        curMove = moves;
        endMove = generateDefendB4F3Moves(rule, board, curMove);

        if (endMove == curMove) {
            stage = MAIN_MOVES;
            goto top;
        }

        endMove = generateVCFMoves(rule, board, endMove);
        scoreAndSortMoves<MAIN_HISTORY>();

        stage = ALLMOVES;
        goto top;

    case QVCF_MOVES:
        curMove = moves;
        {
            Pos selfLast = board.getLastActualMoveOfSide(board.sideToMove());
            endMove =
                (allowPlainB4InVCF ? generateNeighbors<VCF>
                                   : generateNeighbors<VCF | COMB>)(board,
                                                                    curMove,
                                                                    selfLast,
                                                                    RANGE_SQUARE2_LINE4.data(),
                                                                    RANGE_SQUARE2_LINE4.size());
        }

        scoreAllMoves<CLASSICAL_ONLY>();
        fastPartialSort(curMove, endMove, 0, ScoredMove::ScoreComparator {});
#ifdef POLICY_TRAINING
        capturePolicyTraceOrder();
#endif

        stage = ALLMOVES;
        [[fallthrough]];

    case ALLMOVES: return pickNextMove<Next>(endMove, []() { return true; });
    }

    // This should never be reached, unless a bug occurs
    assert(false && "unknown MovePicker stage occurred");
    return Pos::NONE;
}

#ifdef POLICY_TRAINING
void MovePicker::beginPolicyTrace()
{
    if (!traceEligible || curMove == endMove || traceEvent || !board.thisThread())
        return;
    Tuning::PolicyTraceSession *session = board.thisThread()->engine.policyTraceSession();
    if (!session)
        return;

    // Trace the actual context even when zero residual tables let the scorer skip it.
    const Evaluation::PolicyContext context = Evaluation::classifyPolicyContext(board);
    const bool                      p3Active =
        Evaluation::policyCrossActiveMask(rule, board.sideToMove()) & uint8_t(1U << context);
    const Tuning::PolicyTraceEventContext eventContext =
        session->beginEvent(board.thisThread()->id);
    traceEvent                = std::make_unique<Tuning::PolicyTraceEvent>();
    traceEvent->identity      = eventContext.identity;
    traceEvent->openingFamily = eventContext.openingFamily;
    traceEvent->split         = eventContext.split;
    traceEvent->rule          = rule;
    traceEvent->boardSize     = static_cast<uint8_t>(board.size());
    traceEvent->sideToMove    = board.sideToMove();
    traceEvent->policyContext = context;
    traceEvent->p3Active      = p3Active;
    traceEvent->positionKey   = board.zobristKey();
    traceEvent->ttMove        = ttMove;
    traceEvent->bestMove      = Pos::NONE;
    traceEvent->bestValue     = VALUE_NONE;
    traceEvent->bestBound     = BOUND_NONE;
    traceEvent->completion    = Tuning::PolicyTraceCompletion::Terminated;
    traceEvent->domain        = stage == DEFENDFOUR_MOVES   ? Tuning::PolicyTraceDomain::DefendFour
                                : stage == DEFENDB4F3_MOVES ? Tuning::PolicyTraceDomain::DefendB4F3
                                : stage == QVCF_MOVES       ? Tuning::PolicyTraceDomain::Qvcf
                                                            : Tuning::PolicyTraceDomain::Main;
    traceEvent->history.reserve(board.ply());
    for (int i = 0; i < board.ply(); i++)
        traceEvent->history.push_back(board.getHistoryMove(i));
}

void MovePicker::recordPolicyTraceCandidate(const ScoredMove &move,
                                            int               historyBonus,
                                            int               counterMoveBonus)
{
    if (!traceEvent || policyTraceCandidate(move.pos))
        return;

    const Color self                    = board.sideToMove();
    const auto [pcodeBlack, pcodeWhite] = board.pcodePair(move.pos);
    const int baseScore = Evaluation::classicalPolicyBaseScore(rule, self, pcodeBlack, pcodeWhite);
    Tuning::PolicyTraceCandidate candidate {};
    candidate.move             = move.pos;
    candidate.generatedOrdinal = static_cast<uint16_t>(traceEvent->candidates.size());
    candidate.selectionOrdinal = std::numeric_limits<uint16_t>::max();
    candidate.policyOrdinal    = std::numeric_limits<uint16_t>::max();
    candidate.filter           = Tuning::PolicyTraceFilter::None;
    candidate.disposition      = Tuning::PolicyTraceDisposition::Pending;
    candidate.selfPattern      = board.pattern4(move.pos, self);
    candidate.opponentPattern  = board.pattern4(move.pos, ~self);
    candidate.positionScore    = baseScore;
    candidate.p3Residual       = int(move.rawScore) - baseScore;
    candidate.mainHistory      = historyBonus;
    candidate.counterMove      = counterMoveBonus;
    candidate.finalScore       = move.score;
    candidate.teacherLogit     = move.rawScore;
    candidate.bound            = BOUND_NONE;
    traceEvent->candidates.push_back(candidate);
}

void MovePicker::capturePolicyTraceOrder()
{
    for (uint16_t ordinal = 0; ordinal < uint16_t(endMove - curMove); ordinal++) {
        if (traceEvent) {
            if (Tuning::PolicyTraceCandidate *candidate = policyTraceCandidate(curMove[ordinal].pos);
                candidate
                && candidate->selectionOrdinal == std::numeric_limits<uint16_t>::max())
                candidate->selectionOrdinal = ordinal;
        }
    }
}

Tuning::PolicyTraceCandidate *MovePicker::policyTraceCandidate(Pos move)
{
    if (!traceEvent)
        return nullptr;
    auto candidate = std::find_if(
        traceEvent->candidates.begin(),
        traceEvent->candidates.end(),
        [move](const Tuning::PolicyTraceCandidate &entry) { return entry.move == move; });
    return candidate == traceEvent->candidates.end() ? nullptr : &*candidate;
}

void MovePicker::commitPolicyTrace()
{
    if (!traceEvent)
        return;
    Tuning::PolicyTraceSession *session =
        board.thisThread() ? board.thisThread()->engine.policyTraceSession() : nullptr;
    if (!session)
        throw std::logic_error("policy trace session detached before event commit");
    session->commit(std::move(*traceEvent));
    traceEvent.reset();
}

#endif

}  // namespace Search
