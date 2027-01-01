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
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <type_traits>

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

ScoredMove *generateQvcfMoves(const Board &board, ScoredMove *moves, bool allowPlainB4)
{
    auto generateMoves = allowPlainB4 ? generateNeighbors<VCF> : generateNeighbors<VCF | COMB>;
    return generateMoves(board,
                         moves,
                         board.getLastActualMoveOfSide(board.sideToMove()),
                         RANGE_SQUARE2_LINE4.data(),
                         RANGE_SQUARE2_LINE4.size());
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

constexpr unsigned PolicyBins = 128;

unsigned policyBin(float policy)
{
    uint32_t bits;
    static_assert(sizeof(bits) == sizeof(policy));
    // Group [0, 1] in descending order, using one bit of the significand.
    std::memcpy(&bits, &policy, sizeof(bits));
    return std::min((0x3f800000u - bits) >> 22, PolicyBins - 1);
}

/// Bin nonnegative priors by exponent and high mantissa bits, then insertion-sort
/// the nearly ordered list. Only the regular comparator determines the final order.
void sortPolicies(ScoredMove *begin, ScoredMove *end)
{
    unsigned offsets[PolicyBins] {};
    for (auto *p = begin; p != end; ++p)
        ++offsets[policyBin(p->policy)];

    unsigned total = 0;
    for (auto &offset : offsets) {
        // Avoid quadratic work for clustered distributions.
        if (offset > 64) {
            std::sort(begin, end, ScoredMove::PolicyComparator {});
            return;
        }
        unsigned count = offset;
        offset         = total;
        total += count;
    }

    ScoredMove tmp[SortLimit];
    for (auto *p = begin; p != end; ++p)
        tmp[offsets[policyBin(p->policy)]++] = *p;

    ScoredMove::PolicyComparator comp;
    for (auto *p = begin; p != end; ++p) {
        ScoredMove move = tmp[p - begin];
        auto      *q    = p;
        for (; q != begin && comp(move, q[-1]); --q)
            *q = q[-1];
        *q = move;
    }
}

// Ordinary lists arrive in position order. Select complete bins, including
// every tie across the prefix boundary, then stably order the shortlist.
// Return false without touching the input if full ordering is needed.
bool sortPolicyPrefix(ScoredMove *begin, ScoredMove *end, unsigned prefix)
{
    assert(prefix && prefix < end - begin);
    unsigned counts[PolicyBins] {};
    for (auto *p = begin; p != end; ++p)
        ++counts[policyBin(p->policy)];

    unsigned bins = 0, total = 0;
    while (total < prefix)
        total += counts[bins++];

    // Flat distributions can place most candidates in the same bin.
    constexpr unsigned MaxShortlist = 48;
    if (total > MaxShortlist)
        return false;

    ScoredMove shortlist[MaxShortlist + 1];
    unsigned   n = 0;
    for (auto *p = begin; p != end; ++p) {
        shortlist[n] = *p;
        n += policyBin(p->policy) < bins;
    }
    assert(n == total);

    for (unsigned i = 1; i < n; ++i) {
        ScoredMove move = shortlist[i];
        unsigned   j    = i;
        while (j && move.policy > shortlist[j - 1].policy) {
            shortlist[j] = shortlist[j - 1];
            --j;
        }
        shortlist[j] = move;
    }

    // On short lists fastPartialSort always admits the first cell and
    // skips negative scores after it. Fall back if that affects this prefix.
    if (end - begin <= InsertionSortLimit)
        for (unsigned i = 0; i < prefix; ++i)
            if (shortlist[i].score < 0 && shortlist[i].pos != begin->pos)
                return false;

    std::copy_n(shortlist, prefix, begin);
    return true;
}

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
        // Only this range fully orders the list. Preserve the exact tail order
        // of both the score-filtered insertion sort and the large partial sort.
        if constexpr (std::is_same_v<Comparator, ScoredMove::PolicyComparator>)
            sortPolicies(begin, end);
        else
            std::sort(begin, end, comp);
    }
    else {
        std::partial_sort(begin, begin + SortLimit, end, comp);
    }
}

/// Ordinary normalized lists use every candidate once in row-major order.
/// Gather the logits and original scores directly into the move list so the
/// softmax reduction visits exactly the same cells as PolicyBuffer::applySoftmax.
ScoredMove *generatePolicyMain(const Board           &board,
                               Evaluation::Evaluator &evaluator,
                               ScoredMove            *moves,
                               const unsigned char   *mask = nullptr)
{
    Evaluation::PolicyBuffer policy(board.size());
    if (mask) {
        // Preserve the original row-major reduction order. In particular,
        // opening rules can enlarge the candidate area on root promotion.
        for (int y = 0; y < board.size(); ++y) {
            uint64_t row = mask[0] | (mask[1] << 8);
            if (board.size() > 15)
                row |= mask[2] << 16;
            mask += board.size() > 15 ? 3 : 2;
            while (row)
                policy.setComputeFlag(Pos(pop_lsb(row), y));
        }
    }
    else
        policy.setComputeFlagForAllCandidateCell(board);
    evaluator.evaluatePolicy(board, policy);

    ScoredMove *end = moves;
    float       maxPolicy = std::numeric_limits<float>::lowest();
    for (int y = 0; y < board.size(); ++y) {
        uint64_t row = policy.computeRow(y);
        while (row) {
            Pos pos {pop_lsb(row), y};
            end->pos    = pos;
            end->score  = policy.score(pos);
            end->policy = policy[pos];
            maxPolicy   = std::max(maxPolicy, end->policy);
            ++end;
        }
    }

    float sum = 0;
    for (auto *p = moves; p != end; ++p)
        sum += p->policy = std::exp(p->policy - maxPolicy);
    if (sum != 0) {
        float scale = 1.0f / sum;
        for (auto *p = moves; p != end; ++p)
            p->policy *= scale;
    }
    return end;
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
    , policyCache(args.policyCache)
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
    , allowPlainB4InVCF(args.allowPlainB4())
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

#ifndef POLICY_TRAINING
MctsVcfPicker::MctsVcfPicker(Rule                                    rule,
                             const Board                            &board,
                             MovePicker::ExtraArgs<MovePicker::QVCF> args)
    : board(board)
    , checkForbidden(rule == RENJU && board.sideToMove() == BLACK)
    , next(moves)
{
    assert(args.ttMove == Pos::NONE);
    const Color self = board.sideToMove();
    end              = board.p4Count(~self, A_FIVE) ? generate<DEFEND_FIVE>(board, moves)
                                                    : generateQvcfMoves(board, moves, args.allowPlainB4());
    assert(end <= moves + std::size(moves));

    // Only ordering is observable. A single candidate still needs the
    // ordinary Renju legality check, but no score or sort.
    if (end - moves > 1) {
        Evaluation::ClassicalPolicyScorer scorer(rule, board);
        for (auto *m = moves; m != end; ++m) {
            m->scores.raw = classicalMoveScore(scorer, board, self, m->pos);
            m->score      = Evaluation::clampMoveScore(m->scores.raw);
        }
        fastPartialSort(moves, end, 0, ScoredMove::ScoreComparator {});
    }
}

Pos MctsVcfPicker::operator()()
{
    while (next != end) {
        Pos move = (next++)->pos;
        if (!checkForbidden || !board.checkForbiddenPoint(move))
            return move;
    }
    return Pos::NONE;
}
#endif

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

        const int base = m.scores.raw + counterMoveBonus;
        m.score        = Evaluation::clampMoveScore(base + historyBonus);
        if (hasPolicy) {
            m.scores.search = m.score;
            // The same cutoff can reward the square and both continuation histories.
            if (historyScoring.temperPositiveHistory && historyBonus > 0)
                m.score = Evaluation::clampMoveScore(base + historyBonus / 2);
        }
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
        m.scores.raw  = classicalMoveScore(scorer, board, self, pos);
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

void MainPolicyCache::allocate(size_t workers)
{
    if (!workers || workers > Capacity)
        return;

    // Round down to a power of two so every worker can use a mask for indexing.
    size_t slots = Capacity;
    while (slots > Capacity / workers)
        slots /= 2;
    entries.reset(new (std::nothrow) Entry[slots]);
    mask = slots - 1;
}

bool MainPolicyCache::Entry::matches(const Board &board, int length) const
{
    if (count != length || key != board.zobristKey() || side != board.sideToMove())
        return false;
    if (std::memcmp(rows, board.horizontalRows(), board.size() * sizeof(rows[0])))
        return false;

    // generate<ALL> emits every bit in this clipped set once in ascending Pos order.
    const Bitboard live = board.candidateIterSet();
    return std::memcmp(candidates.words, live.words, sizeof(live.words)) == 0;
}

void MainPolicyCache::Entry::store(const Board &board, const ScoredMove *moves, int length)
{
    key        = board.zobristKey();
    count      = uint16_t(length);
    side       = board.sideToMove();
    candidates = board.candidateIterSet();
    std::copy_n(board.horizontalRows(), board.size(), rows);
    for (int i = 0; i < length; ++i)
        scores[i] = moves[i].scores.raw;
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
            MainPolicyCache::Entry *entry = nullptr;
            const int length = int(end() - begin());
            if (policyCache && policyCache->entries && stage == MAIN_MOVES && !useNormalizedPolicy
                && length > 0 && length <= MainPolicyCache::MaxMoves) {
                entry = &policyCache->entries[board.zobristKey() & policyCache->mask];
                if (entry->matches(board, length)) {
                    // Leave pending Mix updates queued for the next value or policy read.
                    hasPolicy = true;
                    for (int i = 0; i < length; ++i) {
                        begin()[i].scores.raw = entry->scores[i];
                        scoreMove(begin()[i]);
                    }
                    return;
                }
            }

            PolicyBuffer policy(board.size());
            for (auto &m : *this)
                policy.setComputeFlag(m.pos);
            evaluator->evaluatePolicy(board, policy);
            hasPolicy = true;
            for (auto &m : *this) {
                m.scores.raw = policy.score(m.pos);
                scoreMove(m);
            }
            if (entry)
                entry->store(board, begin(), length);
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
        m.scores.raw = classicalMoveScore(scorer, board, self, m.pos);
        scoreMove(m);
    }
    if (useNormalizedPolicy && begin() != end()) {
        Score maxPolicyScore = begin()->scores.raw;
        for (const auto &m : *this)
            maxPolicyScore = std::max(maxPolicyScore, m.scores.raw);

        const float scale     = 1.0f / PolicyBuffer::ScoreScale;
        float       sumPolicy = 0;
        for (auto &m : *this)
            sumPolicy += m.policy = std::exp((m.scores.raw - maxPolicyScore) * scale);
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

void MovePicker::savePolicyMask(unsigned char *mask) const
{
    static_assert(MAX_BOARD_SIZE <= 24);
    assert(replayable);
    Evaluation::PolicyBuffer policy(board.size());
    policy.setComputeFlagForAllCandidateCell(board);
    for (int y = 0; y < board.size(); ++y) {
        uint32_t row = policy.computeRow(y);
        *mask++      = uint8_t(row);
        *mask++      = uint8_t(row >> 8);
        if (board.size() > 15)
            *mask++ = uint8_t(row >> 16);
    }
}

// Renju legality is deterministic for the same position. Keep every
// candidate in the softmax and discard forbidden moves only after sorting.
static ScoredMove *filterForbidden(const Board &board, ScoredMove *first, ScoredMove *last)
{
    return std::remove_if(first, last, [&](const ScoredMove &m) {
        return board.pattern4(m.pos, BLACK) == FORBID && board.checkForbiddenPoint(m.pos);
    });
}

void MovePicker::replayPolicy(const Board         &board,
                              const unsigned char *mask,
                              ScoredMove          *moves,
                              unsigned             prefix)
{
    auto *end = generatePolicyMain(board, *board.thisThread()->evaluator, moves, mask);
    // A forbidden move may precede any legal prefix. Use the original
    // full ordering in this case, including its short-list score filter.
    const bool filter = board.sideToMove() == BLACK && board.p4Count(BLACK, FORBID)
                        && board.thisThread()->options().rule == RENJU;
    if (!filter && prefix && prefix < end - moves && sortPolicyPrefix(moves, end, prefix))
        return;
    fastPartialSort(moves, end, 0, ScoredMove::PolicyComparator {});
    if (filter) {
        auto *legalEnd = filterForbidden(board, moves, end);
        assert(legalEnd - moves >= prefix);
        (void)legalEnd;
    }
}

void MovePicker::preparePolicyMain(unsigned replayPrefix)
{
    auto &evaluator  = *board.thisThread()->evaluator;
    curMove          = moves;
    endMove          = generatePolicyMain(board, evaluator, moves);
    hasPolicy        = true;
    stage            = ALLMOVES;
    replayable       = evaluator.reproduciblePolicy();
    const unsigned n = endMove - moves;
    if (replayPrefix && replayable && replayPrefix < n
        && n - replayPrefix > policyMaskSize(board.size() > 15) / 3
        && sortPolicyPrefix(moves, endMove, replayPrefix))
        return;

    fastPartialSort(moves, endMove, 0, ScoredMove::PolicyComparator {});
    // A partially sorted list can have a higher raw prior in its tail.
    // In that case keep all priors for PV extraction during the first visit.
    if (n <= InsertionSortLimit && replayable)
        replayable = std::none_of(moves, endMove, [&](const ScoredMove &m) {
            return m.policy > moves->policy;
        });
}

std::pair<const ScoredMove *, const ScoredMove *>
MovePicker::takeNormalizedMoves(unsigned replayPrefix)
{
    assert(useNormalizedPolicy && ttMove == Pos::NONE);
    if (stage == MAIN_MOVES && board.thisThread() && board.thisThread()->evaluator
        && !(rule == RENJU && board.sideToMove() == BLACK && board.p4Count(BLACK, FORBID))) {
        preparePolicyMain(replayPrefix);
        curMove  = endMove;
        lastMove = endMove > moves ? endMove - 1 : nullptr;
        return {moves, endMove};
    }
    // The first pick completes generation, scoring and sorting. Only Renju
    // forbidden points can still exclude a move from the normalized list.
    if (!(*this)())
        return {moves, moves};
    assert(stage == ALLMOVES && lastMove == curMove - 1);
    const ScoredMove *first = lastMove;
    if (rule == RENJU && board.sideToMove() == BLACK) {
        endMove = filterForbidden(board, curMove, endMove);
        // The first legal move may no longer have the largest prior on
        // a partially ordered list. Preserve the initial PV scan then.
        if (replayable && first != moves)
            replayable = std::none_of(curMove, endMove, [&](const ScoredMove &m) {
                return m.policy > first->policy;
            });
    }
    curMove  = endMove;
    lastMove = endMove - 1;
    return {first, endMove};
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
        if (useNormalizedPolicy && board.thisThread() && board.thisThread()->evaluator) {
            preparePolicyMain(0);
            goto top;
        }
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
        scoreAndSortMoves<ScoreType(MAIN_HISTORY | COUNTER_MOVE)>();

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
        scoreAndSortMoves<ScoreType(MAIN_HISTORY | COUNTER_MOVE)>();

        stage = ALLMOVES;
        goto top;

    case QVCF_MOVES:
        curMove = moves;
        endMove = generateQvcfMoves(board, moves, allowPlainB4InVCF);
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
    candidate.p3Residual       = int(move.scores.raw) - baseScore;
    candidate.mainHistory      = historyBonus;
    candidate.counterMove      = counterMoveBonus;
    candidate.finalScore       = move.score;
    candidate.teacherLogit     = move.scores.raw;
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
