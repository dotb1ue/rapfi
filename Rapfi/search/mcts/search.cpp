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

#include "../../core/iohelper.h"
#include "../../eval/eval.h"
#include "../../eval/evalconfig.h"
#include "../../eval/evaluator.h"
#include "../../eval/mix9svqnnue.h"
#include "../../game/wincheck.h"
#include "../hashtable.h"
#include "../opening.h"
#include "../searchcommon.h"
#include "../searchconfig.h"
#include "parameter.h"
#include "searcher.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <typeinfo>

using namespace Search;
using namespace Search::MCTS;

namespace SimpleVCF {

// The shared TT also writes generation bits on a hit. Serialize access
// to the same physical bucket for MCTS workers, never across recursion.
struct alignas(64) BucketLock
{
    std::mutex mutex;
};

static BucketLock bucketLocks[64];

// Each attack is followed by exactly one reply before another attack.
// Only the attacker's two previous patterns affect QVCF move generation.
struct AttackHistory
{
    Pattern4 last;
    Pattern4 previous;
};

// forward declaration
template <Rule Rule>
Value vcfsearch(Board &board, AttackHistory history, int ply, Value alpha, Value beta, Depth depth);
template <Rule Rule>
Value vcfdefend(Board &board, AttackHistory history, int ply, Value alpha, Value beta, Depth depth);

Value vcf(Rule rule, Board &board, int ply)
{
    Value alpha = -VALUE_EVAL_MAX;
    Value beta  = VALUE_EVAL_MAX;
    Depth depth = 0;

    if (board.p4Count(~board.sideToMove(), A_FIVE)) {
        switch (rule) {
        case FREESTYLE: return vcfdefend<FREESTYLE>(board, {}, ply, alpha, beta, depth);
        case STANDARD: return vcfdefend<STANDARD>(board, {}, ply, alpha, beta, depth);
        case RENJU: return vcfdefend<RENJU>(board, {}, ply, alpha, beta, depth);
        default: break;
        }
    }
    else {
        switch (rule) {
        case FREESTYLE: return vcfsearch<FREESTYLE>(board, {}, ply, alpha, beta, depth);
        case STANDARD: return vcfsearch<STANDARD>(board, {}, ply, alpha, beta, depth);
        case RENJU: return vcfsearch<RENJU>(board, {}, ply, alpha, beta, depth);
        default: break;
        }
    }

    return VALUE_ZERO;
}

template <Rule Rule>
Value vcfsearch(Board &board, AttackHistory history, int ply, Value alpha, Value beta, Depth depth)
{
    Color                self = board.sideToMove();
    SearchThread        *thisThread = board.thisThread();
    const SearchOptions &options    = thisThread->options();
    Value                bestValue  = -VALUE_INFINITE;
    Value                oldAlpha   = alpha;  // Flag BOUND_EXACT when value above alpha in PVNode
    Pos                  bestMove   = Pos::NONE;
    if (ply > thisThread->selDepth)
        thisThread->selDepth = ply;

    // Check if the board has been filled or we have reached the max game ply.
    if (board.movesLeft() == 0 || board.nonPassMoveCount() >= options.maxMoves)
        return getDrawValue(board, options, board.ply());

    // Check for immediate winning
    if (Value value = quickWinCheck(options.rule, board, board.ply()); value != VALUE_ZERO) {
        // Do not return mate that longer than maxMoves option
        if (mate_step(value, 0) > options.maxMoves)
            value = getDrawValue(board, options, board.ply());

        return value;
    }

    // Mate distance pruning
    alpha = std::max(mated_in(board.ply()), alpha);
    beta  = std::min(mate_in(board.ply() + 1), beta);
    if (alpha >= beta)
        return alpha;

    // Step 4. Transposition table lookup
    HashKey posKey  = board.zobristKey();
    Value   ttValue = VALUE_NONE;
    Value   ttEval  = VALUE_NONE;
    bool    ttIsPv  = false;
    Bound   ttBound = BOUND_NONE;
    Pos     ttMove  = Pos::NONE;
    int     ttDepth = (int)DEPTH_LOWER_BOUND;
    std::mutex *mutex      = thisThread->engine.size() > 1
                                 ? &bucketLocks[TT.bucketIndex(posKey) % std::size(bucketLocks)].mutex
                                 : nullptr;
    auto        withBucket = [mutex](auto operation) {
        if (!mutex)
            return operation();
        std::lock_guard guard(*mutex);
        return operation();
    };
    bool ttHit = withBucket(
        [&] { return TT.probe(posKey, ttValue, ttEval, ttIsPv, ttBound, ttMove, ttDepth, 0); });

    // Check for an early TT cutoff (for all types of nodes)
    if (ttHit && ttDepth >= depth) {
        if (ttBound & BOUND_LOWER)
            alpha = std::max(alpha, ttValue);
        if (ttBound & BOUND_UPPER)
            beta = std::min(beta, ttValue);
        if (alpha >= beta)
            return ttValue;
    }

    // Stand pat for the situation that we do not find a mate
    bestValue = VALUE_ZERO;
    if (bestValue > alpha)
        alpha = bestValue;

    MctsVcfPicker mp(Rule,
                     board,
                     MovePicker::ExtraArgs<MovePicker::QVCF> {Pos::NONE,
                                                              depth,
                                                              {history.last, history.previous}});

    while (Pos move = mp()) {
        assert(board.isLegal(move));
        AttackHistory next {board.pattern4(move, self), history.last};

        // Make and search the move
        board.move<Rule, Board::MoveType::NO_EVAL>(move);

        // Call defence-side vcf search
        Value value = -vcfdefend<Rule>(board, next, ply + 1, -beta, -alpha, depth - 1);

        board.undo<Rule, Board::MoveType::NO_EVAL>();

        // Check for a new best move
        if (value > bestValue) {
            bestValue = value;

            if (value > alpha) {
                bestMove = move;

                if (value < beta)  // Update alpha
                    alpha = value;
                else  // Fail high
                    break;
            }
        }
    }

    // Save TT entry for this position
    withBucket([&] {
        TT.store(posKey,
                 bestValue,
                 VALUE_NONE,
                 true,
                 bestValue >= beta      ? BOUND_LOWER
                 : bestValue > oldAlpha ? BOUND_EXACT
                                        : BOUND_UPPER,
                 bestMove,
                 (int)std::max(depth, DEPTH_QVCF),
                 0);
    });

    assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);
    return bestValue;
}

template <Rule Rule>
Value vcfdefend(Board &board, AttackHistory history, int ply, Value alpha, Value beta, Depth depth)
{
    Color                self = board.sideToMove(), oppo = ~self;
    SearchThread        *thisThread = board.thisThread();
    const SearchOptions &options    = thisThread->options();
    if (ply > thisThread->selDepth)
        thisThread->selDepth = ply;

    // Return evaluation immediately if there is no vcf threat
    if (!board.p4Count(oppo, A_FIVE))
        return VALUE_ZERO;

    // Check if the board has been filled or we have reached the max game ply.
    if (board.movesLeft() == 0 || board.nonPassMoveCount() >= options.maxMoves)
        return getDrawValue(board, options, board.ply());

    // Search the only defence move
    Pos move = board.stateInfo().lastPattern4(oppo, A_FIVE);
    assert(board.pattern4(move, oppo) == A_FIVE);

    Value value;
    if (options.rule == Rule::RENJU && self == BLACK && board.checkForbiddenPoint(move)) {
        // For renju, if black's defence move is a forbidden point, black loses in two steps.
        value = mated_in(board.ply() + 2);
    }
    else {
        TT.prefetch(board.zobristKeyAfter(move));  // pre-make, overlaps the board update
        board.move<Rule, Board::MoveType::NO_EVAL>(move);

        // Call attack-side vcf search
        // Note that we do not reduce depth for vcf defence move.
        value = -vcfsearch<Rule>(board, history, ply + 1, -beta, -alpha, depth);

        board.undo<Rule, Board::MoveType::NO_EVAL>();
    }

    assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);
    return value;
}

}  // namespace SimpleVCF

namespace {

/// Compute the Cpuct exploration factor for the given parent node visits.
inline float cpuctExplorationFactor(uint32_t parentVisits)
{
    float cpuct = CpuctExploration;
    if (CpuctExplorationLog != 0)
        cpuct += CpuctExplorationLog * std::log(1.0f + parentVisits / CpuctExplorationBase);
    return cpuct * std::sqrt(parentVisits + 1e-2f);
}

// The base term depends only on visits. Keep the same floating-point
// operations as the fallback and apply the live variance correction below.
const auto explorationFactors = [] {
    std::array<float, 1024> factors;
    for (uint32_t i = 0; i < factors.size(); ++i)
        factors[i] = cpuctExplorationFactor(i);
    return factors;
}();

// Revisiting the same expanded prefix repeats the power with the same policy sum.
// Each worker keeps its own table and checks the full input before reusing a result.
struct FpuBlends
{
    struct Entry
    {
        float sum = -1.0f;
        float weight;
    } entries[256] {};

    float weight(float sum)
    {
        uint32_t bits;
        std::memcpy(&bits, &sum, sizeof(bits));
        // Edge policies discard the low 12 mantissa bits.
        Entry &entry = entries[uint8_t(bits >> 12)];
        if (entry.sum != sum)
            entry = {sum, std::min(1.0f, std::pow(sum, FpuUtilityBlendPow))};
        return entry.weight;
    }
};

/// Compute the initial utility value for unexplored children, considering first play urgency.
template <bool Root>
inline float
fpuValue(float parentAvgUtility, float parentRawUtility, float exploredPolicySum, FpuBlends &blends)
{
    const float fpuReductionMax = Root ? RootFpuReductionMax : FpuReductionMax;
    const float fpuLossRatio    = Root ? RootFpuLossProp : FpuLossProp;

    float blendWeight      = blends.weight(exploredPolicySum);
    float parentUtilityFPU = blendWeight * parentAvgUtility + (1 - blendWeight) * parentRawUtility;
    float fpu              = parentUtilityFPU - fpuReductionMax * std::sqrt(exploredPolicySum);
    fpu -= (1 + fpu) * fpuLossRatio;
    return fpu;
}

/// Compute PUCT selection value with the given child statistics.
inline float puctSelectionValue(float    childUtility,
                                float    childDraw,
                                float    parentDraw,
                                float    childPolicy,
                                uint32_t childVisits,
                                uint32_t childVirtualVisits,
                                float    cpuctExploration)
{
    float U = cpuctExploration * childPolicy / (1 + childVisits);
    float Q = childUtility;

    // Reduce utility value for drawish child nodes for PUCT selection
    // Encourage exploration for less drawish child nodes
    if (SearchCfg.drawUtilityPenalty != 0)
        Q -= SearchCfg.drawUtilityPenalty * childDraw * (1 - parentDraw);

    // Account for virtual losses
    if (childVirtualVisits > 0)
        Q = (Q * childVisits - childVirtualVisits) / (childVisits + childVirtualVisits);

    return Q + U;
}

/// Admitted edges in the policy order of the root's published array.
struct AdmittedRootEdges
{
    Edge    *edges[MAX_MOVES];
    uint32_t count = 0;

    AdmittedRootEdges(EdgeArray &published, const RootMoves &moves)
    {
        assert(published.numEdges() <= MAX_MOVES);
        for (uint32_t i = 0; i < published.numEdges(); ++i)
            if (std::find(moves.begin(), moves.end(), published[i].getMove()) != moves.end())
                edges[count++] = &published[i];
    }
};

// The graph can reach one node through different move orders. Reuse only the
// ordered prefix of the selected history that is already on the worker board.
struct BoardPath
{
    Board          &board;
    Rule            rule;
    int             rootPly;
    Pos             moves[MAX_MOVES];
    FpuBlends       blends;
    EdgePool::Batch batch;
    bool            checkBudget = false;

    // Only the stock Mix9svq implementation is known to ignore the running
    // classical value. Other evaluators, including subclasses, get full updates.
    const bool skipClassical = canSkipClassical(board.evaluator());

    static bool canSkipClassical(const Evaluation::Evaluator *ev)
    {
        return ev && typeid(*ev) == typeid(Evaluation::mix9svq::Evaluator);
    }

    Board &materialize(int ply)
    {
        if (skipClassical)
            board.setMoveSuffix<Board::MoveType::NO_CLASSICAL>(rule, rootPly, moves, ply);
        else
            board.setMoveSuffix(rule, rootPly, moves, ply);
        return board;
    }
};

/// Choose an edge from an expanded node. Its child is null until linked.
/// A restricted root can also return a null edge if no move is admitted.
template <bool Parallel, bool Root, bool Restricted>
std::pair<Edge *, Node *> selectChild(Node                    &node,
                                      const AdmittedRootEdges *rootEdges,
                                      BoardPath               &path,
                                      int                      ply,
                                      EdgePool                &pool)
{
    assert(!node.isLeaf());

    EdgeArray &edges            = *node.getEdges();
    uint32_t   parentVisits     = edges.getVisits();
    float      parentDraw       = edges.d.load(std::memory_order_relaxed);
    float      parentQ          = edges.q.load(std::memory_order_relaxed);
    float      cpuctExploration = parentVisits < explorationFactors.size()
                                      ? explorationFactors[parentVisits]
                                      : cpuctExplorationFactor(parentVisits);

    // Apply dynamic cpuct scaling based on parent utility variance if needed
    if (CpuctUtilityStdevScale > 0) {
        float parentUtilityVar       = edges.utilityVariance(parentVisits,
                                                       parentQ,
                                                       CpuctUtilityVarPrior,
                                                       CpuctUtilityVarPriorWeight);
        float parentUtilityStdevProp = std::sqrt(parentUtilityVar / CpuctUtilityVarPrior);
        float parentUtilityStdevFactor =
            1.0f + CpuctUtilityStdevScale * (parentUtilityStdevProp - 1.0f);
        cpuctExploration *= parentUtilityStdevFactor;
    }

    float bestSelectionValue = -std::numeric_limits<float>::infinity();
    Edge *bestEdge           = nullptr;
    Node *bestNode           = nullptr;
    float exploredPolicySum  = 0.0f;

    // Iterate through all expanded children to find the best selection value
    const uint32_t numEdges   = Restricted ? rootEdges->count : edges.numEdges();
    EdgeBlock     *block      = &edges;
    Edge          *unexplored = nullptr;
    uint32_t       edgeIndex  = 0;
    for (;;) {
        const auto     slots = block->slots();
        const uint32_t limit = Restricted ? numEdges : slots.end;
        for (; edgeIndex < limit; ++edgeIndex) {
            Edge &childEdge = Restricted ? *rootEdges->edges[edgeIndex] : slots[edgeIndex];

            auto  view      = childEdge.read();
            Node *childNode = view.child;
            // Only the first unlinked move competes with the explored prefix.
            if (!childNode) {
                unexplored = &childEdge;
                break;
            }

            float childPolicy = view.policy;
            exploredPolicySum += childPolicy;

            uint32_t childVisits        = view.visits;
            uint32_t childVirtualVisits = 0;
            auto [childQ, childDraw]    = childNode->selectionMeans<Parallel>(childVirtualVisits);
            float childUtility          = -childQ;
            float selectionValue        = puctSelectionValue(childUtility,
                                                      childDraw,
                                                      parentDraw,
                                                      childPolicy,
                                                      childVisits,
                                                      childVirtualVisits,
                                                      cpuctExploration);
            if (selectionValue > bestSelectionValue) {
                bestSelectionValue = selectionValue;
                bestEdge           = &childEdge;
                bestNode           = childNode;
            }
        }

        if (unexplored || edgeIndex == numEdges)
            break;
        auto *next = block->following();
        if (!next)
            break;
        block = next;
    }

    // A new move has no visits or virtual losses. Allocate a slot only if it wins.
    if (edgeIndex < numEdges) {
        float fpuUtility = fpuValue<Root>(parentQ, edges.utility, exploredPolicySum, path.blends);

        float childPolicy = unexplored ? unexplored->getP() : edges.tailPolicy(edgeIndex, *block);
        uint32_t childVisits        = 0;
        uint32_t childVirtualVisits = 0;
        float    selectionValue     = puctSelectionValue(fpuUtility,
                                                  parentDraw,
                                                  parentDraw,
                                                  childPolicy,
                                                  childVisits,
                                                  childVirtualVisits,
                                                  cpuctExploration);
        if (selectionValue > bestSelectionValue) {
            bestSelectionValue = selectionValue;
            if (!unexplored) {
                const Board *replay =
                    edges.needsReplay(edgeIndex) ? &path.materialize(ply) : nullptr;
                if constexpr (Parallel)
                    unexplored =
                        &edges.extend(*block, pool, replay, false, &path.batch)->slot(edgeIndex);
                else
                    unexplored = &node.growExclusive(edgeIndex, pool, replay);
            }
            bestEdge = unexplored;
            bestNode = nullptr;
        }
    }

    assert(Root || bestEdge);
    return {bestEdge, bestNode};
}

/// Publish the policy and return true if there is no legal move.
template <bool Root = false>
bool expandNode(Node                &node,
                const SearchOptions &options,
                const Board         &board,
                EdgePool::Batch     *batch = nullptr)
{
    MCTSSearcher &searcher = static_cast<MCTSSearcher &>(*board.thisThread()->engine.searcher());

    if constexpr (Root) {
        MovePicker mp(options.rule,
                      board,
                      MovePicker::ExtraArgs<MovePicker::ROOT> {
                          true,
                          RootPolicyTemperature,
                      });
        bool       noValidMove = node.createEdges(mp, searcher.edgePool, Root, board);
        assert(!node.isLeaf());
        assert(!noValidMove);
        return false;
    }
    else {
        MovePicker mp(options.rule,
                      board,
                      MovePicker::ExtraArgs<MovePicker::MAIN> {
                          Pos::NONE,
                          {},
                          true,
                          PolicyTemperature,
                      });

        bool noValidMove = node.createEdges(mp, searcher.edgePool, Root, board, batch);
        if (noValidMove) {
            Value terminalValue = board.p4Count(~board.sideToMove(), A_FIVE)
                                      ? mated_in(board.ply() + 2)
                                      : mated_in(board.ply() + 4);

            // Do not return mate that longer than maxMoves option
            if (std::abs(terminalValue) >= VALUE_MATE_IN_MAX_PLY) {
                if (mate_step(terminalValue, 0) > options.maxMoves)
                    terminalValue = getDrawValue(board, options, board.ply());
            }

            // Multiple threads may concurrently discover that this leaf has
            // no valid move; the transition to a terminal node is one-shot
            // and preserves the visits the node has already accumulated.
            node.tryMarkTerminal(terminalValue);
        }
        else {
            assert(!node.isLeaf());
        }
        return noValidMove;
    }
}

/// Evaluate a newly allocated node and record its first visit.
template <bool Root = false>
void evaluateNode(Node &node, const SearchOptions &options, Board &board, int ply)
{
    SearchThread *thisThread = board.thisThread();

    if (!Root) {
        if (ply > thisThread->selDepth)
            thisThread->selDepth = ply;

        // Check if the board has been filled or we have reached the max game ply.
        if (board.movesLeft() == 0 || board.nonPassMoveCount() >= options.maxMoves) {
            Value value = getDrawValue(board, options, board.ply());
            node.setTerminal(value);
            return;
        }

        // Check for immediate winning
        if (Value value = quickWinCheck(options.rule, board, board.ply()); value != VALUE_ZERO) {
            // Do not return mate that longer than maxMoves option
            if (mate_step(value, 0) > options.maxMoves)
                value = getDrawValue(board, options, board.ply());

            node.setTerminal(value);
            return;
        }

        // Search VCF
        if (Value value = SimpleVCF::vcf(options.rule, board, ply); value != VALUE_ZERO) {
            node.setTerminal(value);
            return;
        }
    }

    // Evaluate value for new node that has not been visited
    Evaluation::ValueType v = Evaluation::computeEvaluatorValue(board);
    node.setNonTerminal(v.winLossRate(), v.draw());

    // If ExpandWhenFirstEvaluate mode is enabled, we expand the node immediately
    if (SearchCfg.expandWhenFirstEvaluate)
        expandNode<Root>(node, options, board);
}

/// Complete up to newVisits playouts and back up their statistics.
/// The selected moves in path can be ahead of its materialized board.
/// Only a restricted root supplies rootEdges. The return value excludes
/// visits interrupted by another worker evaluating the same leaf.
template <bool Parallel, bool Root = false, bool Restricted = false>
uint32_t searchNode(Node                    &node,
                    BoardPath               &path,
                    int                      ply,
                    uint32_t                 newVisits,
                    const AdmittedRootEdges *rootEdges = nullptr)
{
    SearchThread  *thisThread = path.board.thisThread();
    SearchOptions &options    = thisThread->options();
    MCTSSearcher  &searcher   = static_cast<MCTSSearcher &>(*thisThread->engine.searcher());

    // A linked node can still be waiting for its first evaluation.
    auto [parentVisits, terminal, leaf] = node.visitState();
    if (parentVisits == 0)
        return 0;

    if (Root)
        thisThread->selDepth = 0;

    // Cap each batch relative to the visits already completed at this node.
    newVisits = std::min(newVisits, uint32_t(parentVisits * MaxNewVisitsProp) + 1);

    if (!Root && terminal) {
        node.incrementVisits<Parallel>(newVisits);
        return newVisits;
    }

    if (leaf) {
        Board &board = path.materialize(ply);
        assert(node.getHash() == board.zobristKey());
        bool noValidMove = expandNode<Root>(node, options, board, Parallel ? &path.batch : nullptr);

        // Expansion marks a leaf without legal moves as terminal.
        if (noValidMove) {
            node.incrementVisits<Parallel>(newVisits);
            return newVisits;
        }
    }

    bool     stopThisPlayout = false;
    uint32_t actualNewVisits = 0;
    while (!stopThisPlayout && newVisits > 0) {
        // Near the memory limit, stop between visits even inside a batch.
        // Other workers can still finish an in-flight expansion.
        if (actualNewVisits && path.checkBudget
            && searcher.graphBytes() >= searcher.graphMemoryLimit)
            break;

        // A newly expanded private node has no linked children, so
        // only the first prior can win. Subsequent visits use PUCT.
        auto [childEdge, childNode] =
            !Parallel && !Root && leaf && !actualNewVisits
                ? std::pair<Edge *, Node *> {&node.getEdges()->slot(0), nullptr}
                : selectChild<Parallel, Root, Restricted>(node,
                                                          rootEdges,
                                                          path,
                                                          ply,
                                                          searcher.edgePool);

        // When no root edge is in the root move list, no playout can make
        // any progress, so stop the search gracefully and let the bestmove
        // selection fall back to the root move list.
        if constexpr (Root) {
            if (!childEdge) {
                path.materialize(0);
                thisThread->engine.stopThinking();
                break;
            }
        }

        Pos move = childEdge->getMove();
        assert(ply < MAX_MOVES);
        path.moves[ply] = move;

        // Reaching a leaf node, expand it
        bool allocatedNode = false;
        if (!childNode) {
            HashKey hash = path.materialize(ply + 1).zobristKey();
            // Most lookups create a leaf. Overlap the first VCF bucket
            // load with the graph lookup and the immediate win check.
            TT.prefetch(hash);
            std::tie(childNode, allocatedNode) = searcher.nodeTable->tryEmplaceNode<Parallel>(hash);

            if constexpr (!Parallel && !Root)
                if (!childEdge->canLink(childNode))
                    childEdge = &node.widen(*childEdge, searcher.edgePool);
            // Remember this child node in the edge
            childEdge->setChild(childNode, &searcher.edgePool);
        }

        // Only a parent reads its child's virtual losses, so the root never
        // needs one. A transposition with enough samples needs no descent.
        constexpr bool VirtualLoss = Parallel && !Root;
        uint32_t       reserved    = 0;
        uint32_t       completed   = 1;
        if (allocatedNode) {
            reserved = 1;
            node.beginVisit<VirtualLoss>(reserved);
            evaluateNode(*childNode, options, path.board, ply + 1);
        }
        else {
            const uint32_t edgeVisits  = childEdge->getVisits();
            const uint32_t childVisits = childNode->getVisits();
            // Widen before descent, while no caller can hold the old slot.
            if constexpr (!Parallel && !Root)
                if (childEdge->compact() && newVisits > Edge::MaxVisits - edgeVisits)
                    childEdge = &node.widen(*childEdge, searcher.edgePool);

            if (edgeVisits >= childVisits || childVisits < MinTranspositionSkipVisits) {
                reserved = newVisits;
                node.beginVisit<VirtualLoss>(reserved);
                completed = searchNode<Parallel>(*childNode, path, ply + 1, reserved);
                assert(completed <= reserved);
            }
        }

        if (completed) {
            childEdge->template addVisits<Parallel>(completed, &searcher.edgePool);
            node.updateStats<Parallel>(searcher.edgePool, completed);
            actualNewVisits += completed;
            newVisits -= completed;
        }
        else
            stopThisPlayout = true;  // Another worker is evaluating this leaf.
        if (reserved)
            node.finishVisit<VirtualLoss>(reserved);

        // Record root move's seldepth
        if constexpr (Root) {
            auto rmIt = std::find(thisThread->rootMoves.begin(), thisThread->rootMoves.end(), move);
            if (rmIt != thisThread->rootMoves.end()) {
                RootMove &rm = *rmIt;
                rm.selDepth  = std::max(rm.selDepth, thisThread->selDepth);
            }
        }
    }

    return actualNewVisits;
}

// Reporting scratch only. Keep each score with its original policy index:
// a previously restricted root can have holes in its linked children.
struct RankedChild
{
    uint32_t index;
    float    value;
    float    lcb    = std::numeric_limits<float>::quiet_NaN();
    float    radius = 0.0f;
};

using ChildSelection = std::vector<RankedChild>;

/// Give the most promising lower confidence bound a bonus. Compare against
/// the original visit scores and retain the first child on a tie.
unsigned applyLCBSelection(const EdgeArray &edges, ChildSelection &selection, unsigned best)
{
    const float threshold = LCBMinVisitProp * selection[best].value;
    float       bestLCB   = std::numeric_limits<float>::lowest();
    unsigned    bestSlot  = selection.size();

    for (unsigned i = 0; i < selection.size(); ++i) {
        auto       &entry = selection[i];
        const Node *child = edges[entry.index].getChild();
        assert(child);

        const float    mean   = -child->getQ();
        const uint32_t visits = child->getVisits();
        if (visits < 2) {
            entry.lcb    = mean - 1e5f;
            entry.radius = 1e4f;
            continue;
        }

        entry.radius = LCBStdevs * std::sqrt(child->getQVar() / visits);
        entry.lcb    = mean - entry.radius;
        if (entry.value > 0 && entry.value >= threshold && entry.lcb > bestLCB) {
            bestLCB  = entry.lcb;
            bestSlot = i;
        }
    }

    if (bestSlot == selection.size())
        return best;

    // Scale the bonus by each competitor's confidence radius.
    auto &winner = selection[bestSlot];
    for (const auto &entry : selection) {
        const float bonus = bestLCB - entry.lcb;
        if (bonus <= 0)
            continue;
        const float gain = std::min(bonus / entry.radius + 1.0f, 5.0f);
        winner.value     = std::max(winner.value, gain * gain * entry.value);
    }
    return bestSlot;
}

/// Prefer the shortest proven mate over visit scores and LCB bonuses.
unsigned
overrideBestByMateBounds(const EdgeArray &edges, ValueBound maxBound, ChildSelection &selection)
{
    unsigned best = 0;
    for (unsigned i = 0; i < selection.size(); ++i) {
        auto       &entry = selection[i];
        const Node *child = edges[entry.index].getChild();
        assert(child);
        const Value lower = child->getBound().childLowerBound();
        if (lower < VALUE_MATE_IN_MAX_PLY)
            entry.value *= 1e-9f;
        else if (lower < maxBound.lower)
            entry.value *= 1e-3f * (1 + maxBound.lower - lower);

        if (entry.value > selection[best].value)
            best = i;
    }
    return best;
}

/// Rank linked children in policy order. An empty result calls for raw priors.
const RankedChild *rankChildren(const EdgeArray &edges, ChildSelection &selection)
{
    selection.clear();
    unsigned   best = 0;
    ValueBound maxBound {-VALUE_INFINITE};
    for (const EdgeBlock *block = &edges; block; block = block->following()) {
        for (unsigned i = block->begin(); i < block->end(); ++i) {
            const auto view = block->slot(i).read();
            if (!view.child)
                continue;

            // A child can be published before its first visit completes.
            // Preserve the original floating-point visit discount.
            float value = 2.0f * view.policy;
            if (view.visits)
                value += view.visits * float(view.visits - 1) / float(view.visits);

            if (selection.empty() || value > selection[best].value)
                best = selection.size();
            selection.push_back({i, value});
            maxBound |= view.child->getBound();
        }
    }

    if (selection.empty())
        return nullptr;
    if (UseLCBForBestmoveSelection)
        best = applyLCBSelection(edges, selection, best);
    if (maxBound.lower >= VALUE_MATE_IN_MAX_PLY)
        best = overrideBestByMateBounds(edges, maxBound, selection);
    return &selection[best];
}

/// A replayable prefix starts with a highest-prior move. Other lists can
/// be partially ordered, so compare every prior without materializing edges.
unsigned bestPolicyIndex(const EdgeArray &edges)
{
    if (edges.cached())
        return 0;

    unsigned best    = 0;
    float    highest = edges.prior(0).getP();
    for (unsigned i = 1; i < edges.numEdges(); ++i) {
        const float policy = edges.prior(i).getP();
        if (policy > highest) {
            highest = policy;
            best    = i;
        }
    }
    return best;
}

/// Append the principal variation using scratch shared across this root's child lines.
void extractPVOfChildNode(const Node       &node,
                          std::vector<Pos> &pv,
                          ChildSelection   &selection,
                          int               maxDepth = 100)
{
    const Node *current = &node;
    for (int depth = 0; depth < maxDepth && current; ++depth) {
        const EdgeArray *edges = current->getEdges();
        if (!edges)
            break;
        const RankedChild *best  = rankChildren(*edges, selection);
        const unsigned     index = best ? best->index : bestPolicyIndex(*edges);
        pv.push_back(edges->prior(index).move);
        const Edge *edge = edges->find(index);
        current          = edge ? edge->getChild() : nullptr;
    }
}

/// Process all node-table shards cooperatively: each calling thread repeatedly
/// grabs the next unprocessed shard index until none remain. Must be called
/// from a task running on every thread, sharing one counter across threads.
/// The shard's lock is held while f runs.
template <typename F>
void processAllShards(NodeTable &nodeTable, std::atomic<size_t> &nextShardIndex, F &&f)
{
    for (;;) {
        size_t shardIdx = nextShardIndex.fetch_add(1, std::memory_order_relaxed);
        if (shardIdx >= nodeTable.getNumShards())
            return;

        auto            &shard = nodeTable.getShardByShardIndex(shardIdx);
        std::unique_lock lock(shard.mutex);
        f(shard);
    }
}

// Trace a bounded group at each depth. Issue independent loads for the
// heads and then the next group of nodes, without a graph-sized work list.
// Small groups also bound the stack cost on a deep forced line.
constexpr unsigned MarkBatchSize = 16;

template <bool Parallel>
size_t markReachable(Node *const *nodes, unsigned count, unsigned trimVisits, size_t &freed)
{
    assert(count <= MarkBatchSize);
    EdgeArray *heads[MarkBatchSize];
    unsigned   expanded = 0;
    size_t     marked   = 0;
    for (unsigned i = 0; i < count; ++i) {
        Node &node = *nodes[i];
        if (!node.mark<Parallel>())
            continue;
        ++marked;
        // Only the successful marker can trim the expansion or follow it.
        if (trimVisits && node.getVisits() <= trimVisits)
            freed += node.trimExpansion();
        if (auto *head = node.getEdges()) {
            prefetch(head);
            heads[expanded++] = head;
        }
    }

    // A restricted root retained in the graph can have holes. Inspect
    // every materialized slot, even after a null child.
    Node    *children[MarkBatchSize];
    unsigned pending = 0;
    for (unsigned i = 0; i < expanded; ++i)
        for (EdgeBlock *b = heads[i]; b; b = b->following()) {
            const auto slots = b->slots();
            for (unsigned j = slots.first; j < slots.end; ++j)
                if (Node *child = slots[j].getChild()) {
                    prefetch(child);
                    children[pending++] = child;
                    if (pending == MarkBatchSize) {
                        marked += markReachable<Parallel>(children, pending, trimVisits, freed);
                        pending = 0;
                    }
                }
        }
    if (pending)
        marked += markReachable<Parallel>(children, pending, trimVisits, freed);
    return marked;
}

// Keep small budgets usable. Each additional shard can retain a partially
// occupied page, a hash index and its lock even after the graph is swept.
unsigned shardPower(size_t memoryKB)
{
    unsigned power = SearchCfg.numNodeTableShardsPowerOfTwo;
    while (memoryKB && power && NodeTable::shardCount(power) > memoryKB / 32)
        --power;
    return power;
}

}  // namespace

MCTSSearcher::MCTSSearcher() : Searcher(false)
{
    nodeTable = std::make_unique<NodeTable>(shardPower(memoryLimitKB));
}

void MCTSSearcher::setMemoryLimit(size_t memorySizeKB)
{
    // The argument is the total MCTS search-memory budget: a small capped
    // slice goes to the (shared) VCF TT, the rest becomes the graph budget.
    size_t vcfTTMaxKB   = static_cast<size_t>(std::max(SearchCfg.mctsVCFTTMaxSizeKB, 1));
    size_t vcfTTDivisor = static_cast<size_t>(std::max(SearchCfg.mctsVCFTTBudgetDivisor, 1));

    memoryLimitKB = memorySizeKB;
    size_t vcfTTSizeKB;
    if (memorySizeKB == 0) {
        // No budget set: graph unbounded (keyed off memoryLimitKB == 0),
        // VCF TT at its default maximum.
        vcfTTSizeKB      = vcfTTMaxKB;
        graphMemoryLimit = 0;
    }
    else {
        vcfTTSizeKB    = std::clamp<size_t>(memorySizeKB / vcfTTDivisor, 1, vcfTTMaxKB);
        vcfTTSizeKB    = std::min(vcfTTSizeKB, memorySizeKB);
        size_t graphKB = memorySizeKB - vcfTTSizeKB;
        // Saturate instead of wrapping on absurd budgets (> 2^54 KiB)
        graphMemoryLimit = graphKB <= std::numeric_limits<size_t>::max() / 1024
                               ? graphKB * 1024
                               : std::numeric_limits<size_t>::max();
    }
    TT.resize(vcfTTSizeKB);
    if (!graph.populated
        && nodeTable->getNumShards() != NodeTable::shardCount(shardPower(memoryLimitKB)))
        nodeTable = std::make_unique<NodeTable>(shardPower(memoryLimitKB));
}

size_t MCTSSearcher::getMemoryLimit() const
{
    return memoryLimitKB;
}

void MCTSSearcher::clear(SearchEngine &pool, bool clearAllMemory)
{
    graph.root = nullptr;
    if (!clearAllMemory)
        return;

    TT.clear();  // The VCF search also caches bounds outside the graph.
    pool.main()->runTask([this](SearchThread &th) { clearGraph(th); });
    pool.waitForIdle();
}

void MCTSSearcher::clearGraph(SearchThread &th)
{
    graph.root         = nullptr;
    graph.populated    = false;
    graph.coveringRoot = nullptr;
    graph.previousPosition.clear();
    std::atomic<size_t> numShardsProcessed = 0;
    th.engine.runOnAllThreads(
        [this, &numShardsProcessed](SearchThread &) {
            processAllShards(*nodeTable, numShardsProcessed, [](NodeTable::Shard &shard) {
                shard.table.clear();
            });
        },
        true);
    edgePool.clear();

    // Reset node table num shards if needed
    if (nodeTable->getNumShards() != NodeTable::shardCount(shardPower(memoryLimitKB)))
        nodeTable = std::make_unique<NodeTable>(shardPower(memoryLimitKB));
}

const RootMove *MCTSSearcher::searchMain(SearchThread &th)
{
    SearchContext &ctx   = th.engine.ctx;
    Board         &board = *th.board;

    // Evaluator must be enabled for MCTS search
    if (!board.evaluator()) {
        FOR_EVERY_EMPTY_POS(th.board, pos)
        {
            ctx.bestMove     = pos;
            ctx.resultAction = ActionType::Move;
            ERRORL("Evaluator is not enabled, cannot use mcts search.");
            ctx.printer.printBestmoveWithoutSearch(th, pos, mated_in(0), 0, nullptr);
            return nullptr;
        }
    }

    // Initialize per-search scratch state
    scratch.unclaimedVisits.store(th.options().maxNodes, std::memory_order_relaxed);
    scratch.numSelectableRootMoves = 0;
    scratch.lastOutputNodes        = 0;
    scratch.lastOutputTime         = now();

    // Starts worker threads, then starts main thread.
    // Root setup happens-before the workers read graph.root: runOnAllThreads
    // dispatches the tasks only after setupRootNode returns (on this thread),
    // and the task hand-off synchronizes through the thread mutex/condvar.
    ctx.printer.printSearchStarts(th, ctx.timectl);
    setupRootNode(th);
    th.engine.runOnAllThreads([this](SearchThread &t) { search(t); }, true);

    // The main worker may have exhausted its share before another worker
    // completed the final batch. Preserve the normal handoff to pondering.
    if (th.options().maxNodes && th.engine.size() > 1 && !th.engine.isTerminating()
        && th.engine.nodesSearched() >= th.options().maxNodes)
        ctx.checkExit(std::numeric_limits<uint32_t>::max());

    // Rank root moves and record best move
    updateRootMovesData(th);
    ctx.printer.printRootMoves(th, ctx.timectl, scratch.numSelectableRootMoves);

    return &th.rootMoves[0];
}

// Reserve visits before entering a batch. The counter only apportions work,
// so it need not synchronize accesses to the graph or to individual nodes.
static uint32_t reserveVisits(std::atomic<uint64_t> &remaining, uint32_t requested)
{
    uint64_t left = remaining.load(std::memory_order_relaxed);
    while (left) {
        uint64_t claim = std::min<uint64_t>(requested, left);
        if (remaining.compare_exchange_weak(left, left - claim, std::memory_order_relaxed))
            return uint32_t(claim);
    }
    return 0;
}

void MCTSSearcher::search(SearchThread &th)
{
    SearchOptions &options = th.options();
    Board         &board   = *th.board;
    assert(!graph.root->isLeaf());

    // Root setup has published every edge. Reporting can reorder rootMoves but
    // preserves each first PV move, so the worker can reuse these indices until exit.
    EdgeArray        &edges = *graph.root->getEdges();
    AdmittedRootEdges admitted(edges, th.rootMoves);
    const bool        restricted = admitted.count < edges.numEdges();

    // Main search loop
    BoardPath path {board, options.rule, board.ply(), {}, {}, EdgePool::Batch(edgePool)};
    // An empty batch would spin forever without a time limit, or end a
    // parallel search before a single worker has reserved a visit.
    const uint32_t batchSize   = std::max(1, SearchCfg.maxNumVisitsPerPlayout);
    const uint64_t checkWindow = uint64_t(batchSize) * 1024 * th.engine.size();
    // The engine changes its worker count only when idle.
    const bool parallel = th.engine.size() > 1;
    while (!th.engine.isTerminating()) {
        if (memoryLimitKB) {
            size_t used = graphBytes();
            if (used >= graphMemoryLimit)
                break;
            path.checkBudget = graphMemoryLimit - used <= checkWindow;
            // Consume existing reserves near the limit without claiming more.
            if (parallel && path.checkBudget)
                path.batch.stopRefilling();
        }

        uint32_t newNumPlayouts = batchSize;

        if (options.maxNodes) {
            if (parallel) {
                // Avoid tying up the entire allowance in one fresh root's
                // first visit. searchNode also applies this cap at each ply.
                uint32_t cap = uint32_t(graph.root->getVisits() * MaxNewVisitsProp) + 1;
                newNumPlayouts =
                    reserveVisits(scratch.unclaimedVisits, std::min(newNumPlayouts, cap));
                if (!newNumPlayouts)
                    break;
            }
            else {
                uint64_t completed = th.numNodes.load(std::memory_order_relaxed);
                if (completed >= options.maxNodes)
                    break;
                newNumPlayouts =
                    uint32_t(std::min<uint64_t>(newNumPlayouts, options.maxNodes - completed));
            }
        }

        auto playout = [&](auto mode) {
            constexpr bool Parallel = decltype(mode)::value;
            return restricted ? searchNode<Parallel, true, true>(*graph.root,
                                                                 path,
                                                                 0,
                                                                 newNumPlayouts,
                                                                 &admitted)
                              : searchNode<Parallel, true>(*graph.root, path, 0, newNumPlayouts);
        };
        uint32_t newNumNodes = parallel ? playout(std::true_type {}) : playout(std::false_type {});
        th.numNodes.fetch_add(newNumNodes, std::memory_order_relaxed);

        // An in-flight evaluation may stop this batch early. The worker
        // returning unused visits can claim them again even if all others left.
        if (parallel && options.maxNodes && newNumNodes < newNumPlayouts)
            scratch.unclaimedVisits.fetch_add(newNumPlayouts - newNumNodes,
                                              std::memory_order_relaxed);

        if (th.isMainThread()) {
            th.engine.ctx.checkExit(std::max(newNumNodes, 64u));

            bool printRootMoves = false;
            if (SearchCfg.nodesToPrintMCTSRootmoves > 0) {
                uint64_t currentNumNodes = th.engine.nodesSearched();
                uint64_t numElapsedNodes = currentNumNodes - scratch.lastOutputNodes;

                if (numElapsedNodes >= SearchCfg.nodesToPrintMCTSRootmoves) {
                    scratch.lastOutputNodes = currentNumNodes;
                    printRootMoves          = true;
                }
            }
            if (SearchCfg.timeToPrintMCTSRootmoves > 0) {
                Time currentTime = now();
                Time elapsedTime = currentTime - scratch.lastOutputTime;
                if (elapsedTime >= SearchCfg.timeToPrintMCTSRootmoves) {
                    scratch.lastOutputTime = currentTime;
                    printRootMoves         = true;
                }
            }

            if (printRootMoves) {
                path.materialize(0);
                updateRootMovesData(th);
                th.engine.ctx.printer.printRootMoves(th,
                                                     th.engine.ctx.timectl,
                                                     scratch.numSelectableRootMoves);
            }

            if (SearchCfg.numNodesAfterSingularRoot > 0 && th.rootMoves.size() == 1
                && th.engine.nodesSearched() >= uint64_t(SearchCfg.numNodesAfterSingularRoot))
                th.engine.stopThinking();
        }
    }
    // Final reporting and the next search both observe the worker at its root.
    path.materialize(0);
}

bool MCTSSearcher::checkTimeupCondition(const TimeControl &timectl)
{
    if (timectl.elapsed() >= timectl.maximum())
        return true;
    if (timectl.checkStop())
        return true;
    return false;
}

void MCTSSearcher::setupRootNode(SearchThread &th)
{
    // Stored values include the draw adjustment. The protocol can change it
    // without reloading the model. At ratio one the win rate is unused.
    const auto &eval = Evaluation::EvalCfg;
    if (graph.populated
        && (graph.evaluatorVersion != th.engine.evaluatorGeneration()
            || graph.boardSize != th.board->size() || graph.rule != th.options().rule
            || graph.candidateRange != th.board->getCandidateRange()
            || graph.drawRatio != eval.drawRatio
            || (eval.drawRatio < 1.0f && graph.drawBlackWinRate != eval.drawBlackWinRate)))
        clearGraph(th);
    graph.evaluatorVersion = th.engine.evaluatorGeneration();
    graph.boardSize        = th.board->size();
    graph.rule             = th.options().rule;
    graph.candidateRange   = th.board->getCandidateRange();
    graph.drawRatio        = eval.drawRatio;
    graph.drawBlackWinRate = eval.drawBlackWinRate;

    // Keep old pages usable during collection. In particular, never
    // promote an entire obsolete graph just to discard it on a budget cut.
    const bool parallel = th.engine.size() > 1;
    const bool migrate  = parallel && !edgePool.parallel && edgePool.hasPages();
    edgePool.enabled    = edgePool.hasPages() || !memoryLimitKB || memoryLimitKB >= 1024;
    edgePool.parallel   = parallel;

    // Get the current root position
    std::vector<Pos> rootPosition;
    for (int moveIndex = 0; moveIndex < th.board->ply(); moveIndex++) {
        Pos move = th.board->getHistoryMove(moveIndex);
        rootPosition.push_back(move);
    }

    // Recycling must run whenever the graph memory budget is exceeded -
    // clear(false) keeps the table and the counter, so a new/backward/
    // unchanged position must still be able to reclaim the budget below.
    bool overBudget = memoryLimitKB && graphBytes() >= graphMemoryLimit;

    // If the root position has not changed, we do not need to update the root node
    if (graph.root && rootPosition == graph.previousPosition && !overBudget && !migrate)
        return;

    SearchOptions &opts = th.options();

    auto prepareRoot = [&] {
        // Initialize the root node to expanded state
        std::tie(graph.root, std::ignore) =
            nodeTable->tryEmplaceNode<false>(th.board->zobristKey());
        if (graph.root->getVisits() == 0)
            evaluateNode<true>(*graph.root, opts, *th.board, 0);
        if (graph.root->isLeaf())
            expandNode<true>(*graph.root, opts, *th.board);
        // A former internal node can become a restricted root with holes in the
        // visited prefix. Materialize all slots before workers cache their addresses.
        EdgeArray *head = graph.root->getEdges();
        if (head->isPrivate()) {
            graph.root->moveHead(edgePool, Node::HeadMove::Promote);
            head = graph.root->getEdges();
        }
        EdgeBlock *last = head;
        while (last->following())
            last = last->following();
        if (last->end() < head->numEdges())
            head->extend(*last, edgePool, head->cached() ? th.board.get() : nullptr, true);
    };
    prepareRoot();

    // Garbage collect old nodes (only when we go forward, and not with
    // singular root), or whenever the graph memory budget is exceeded.
    // Re-sample the budget here: root setup above may have allocated the
    // new root and its edges, crossing the limit after the first check.
    overBudget = overBudget || (memoryLimitKB && graphBytes() >= graphMemoryLimit);
    if ((graph.populated && rootPosition.size() >= graph.previousPosition.size()
         && th.rootMoves.size() > 1)
        || overBudget)
        recycleOldNodes(th);
    else if (graph.coveringRoot != graph.root)
        graph.coveringRoot = nullptr;

    // Shared workers need stable, append-only chains. Convert just the
    // retained heads and recheck the budget including their new overhead.
    // A graph twice the new limit will be reset by the recovery path below.
    if (migrate && (!memoryLimitKB || graphBytes() / 2 < graphMemoryLimit)) {
        edgePool.promote(*nodeTable);
    }

    // A saturated graph may be entirely reachable, especially on a repeated
    // request at the same root. First keep the principal branches and their
    // incoming visit counts. If even these do not fit after a budget cut,
    // rebuild once. A budget smaller than the root still gets a legal fallback.
    if (memoryLimitKB && graphBytes() >= graphMemoryLimit
        && (migrate || graph.root->getVisits() > 1
            || nodeTable->getNumShards() > NodeTable::shardCount(shardPower(memoryLimitKB)))) {
        if (graphBytes() / 2 < graphMemoryLimit) {
            recycleOldNodes(th, 3);
            // Repeated requests eventually fill all the low-visit leaves.
            // Make one deeper cut if less than 1/16 of the budget was freed.
            if (graphBytes() > graphMemoryLimit - graphMemoryLimit / 16)
                recycleOldNodes(th, 12);
        }
        if (graphBytes() >= graphMemoryLimit) {
            clearGraph(th);
            edgePool.enabled = memoryLimitKB >= 1024;
            prepareRoot();
        }
    }

    if (!graph.populated)
        graph.coveringRoot = graph.root;
    graph.populated = true;

    // Update previous Position
    graph.previousPosition = std::move(rootPosition);
}

void MCTSSearcher::recycleOldNodes(SearchThread &th, unsigned trimVisits)
{
    auto finish = [&](size_t reachable, size_t recycled) {
        graph.coveringRoot = graph.root;
        MESSAGEL("Reachable nodes: " << reachable << ", Recycled nodes: " << recycled
                                     << ", Root visit: " << graph.root->getVisits());
    };

    // During playouts every new node is linked from its parent before
    // returning. A request at the same covering root cannot have garbage.
    // Still pack freed edge slots before deciding whether to prune.
    if (!trimVisits && graph.root == graph.coveringRoot) {
        edgePool.compact(*nodeTable);
        finish(nodeTable->nodeCount(), 0);
        return;
    }

    // Shards can be swept independently. Marking follows a few hot
    // branches, so batching siblings without atomic marks pays off over
    // a wider range. Both phases start with all workers stopped.
    constexpr size_t SerialSweepBytes = 128 * 1024;
    constexpr size_t SerialMarkBytes  = 4 * 1024 * 1024;
    const size_t     bytes            = graphBytes();
    const bool       parallel         = th.engine.size() > 1 && bytes > SerialSweepBytes;

    graph.root->mark<false>();

    Node    *children[MAX_MOVES];
    unsigned count = 0;
    for (EdgeBlock *b = graph.root->getEdges(); b; b = b->following())
        for (unsigned i = b->begin(); i < b->end(); ++i)
            if (Node *child = b->slot(i).getChild())
                children[count++] = child;

    std::atomic<unsigned> next {0};
    std::atomic<size_t>   numReachableNodes {1};
    std::atomic<size_t>   numRecycledNodes {0};
    if (count) {
        // Workers share root branches one at a time. A single worker can
        // batch siblings immediately and has exclusive access to all marks.
        const bool     parallelMark = parallel && count > 1 && bytes > SerialMarkBytes;
        const unsigned stride       = parallelMark ? 1 : MarkBatchSize;
        auto           markBranches = [&](SearchThread &) {
            size_t marked = 0, freed = 0;
            for (;;) {
                unsigned i = next.fetch_add(stride, std::memory_order_relaxed);
                if (i >= count)
                    break;
                unsigned n = std::min(stride, count - i);
                marked += parallelMark ? markReachable<true>(children + i, n, trimVisits, freed)
                                                 : markReachable<false>(children + i, n, trimVisits, freed);
            }
            if (freed)
                edgePool.heapBytes.fetch_sub(freed, std::memory_order_relaxed);
            numReachableNodes.fetch_add(marked, std::memory_order_relaxed);
        };
        if (parallelMark)
            th.engine.runOnAllThreads(markBranches, true);
        else
            markBranches(th);
    }

    // Return from each phase is the barrier for all cross-shard pointers.
    auto forEachShard = [&](auto visit) {
        if (parallel) {
            std::atomic<size_t> nextShard {0};
            th.engine.runOnAllThreads(
                [&](SearchThread &) { processAllShards(*nodeTable, nextShard, visit); },
                true);
        }
        else {
            for (size_t i = 0; i < nodeTable->getNumShards(); ++i)
                visit(nodeTable->getShardByShardIndex(i));
        }
    };

    std::atomic<bool> moved {false};
    // Remove all unreachable nodes.
    forEachShard([&](NodeTable::Shard &shard) {
        size_t freed     = 0;
        bool   relocated = false;
        size_t erased =
            shard.table.eraseIf([&](Node &node) { return node.sweep(freed); }, &relocated);
        if (relocated)
            moved.store(true, std::memory_order_relaxed);
        if (freed)
            edgePool.heapBytes.fetch_sub(freed, std::memory_order_relaxed);
        if (erased)
            numRecycledNodes.fetch_add(erased, std::memory_order_relaxed);
    });

    const size_t reachable = numReachableNodes.load(std::memory_order_relaxed);
    const size_t recycled  = numRecycledNodes.load(std::memory_order_relaxed);
    const bool   redirect  = moved.load(std::memory_order_relaxed) && reachable > 1;
    if (recycled)
        graph.root = graph.root->resolve();

    // Serial repair and compaction can share one scan of the surviving
    // heads. Parallel repair must finish before the pool can move a block.
    if (parallel && redirect)
        forEachShard(
            [&](NodeTable::Shard &shard) { nodeTable->redirectChildren(shard.table, edgePool); });
    edgePool.compact(*nodeTable, !parallel && redirect);

    // The last possible reader of a forwarding address has now returned.
    if (recycled)
        forEachShard([](NodeTable::Shard &shard) { shard.table.finishSweep(); });
    finish(reachable, recycled);
}

void MCTSSearcher::updateRootMovesData(SearchThread &th)
{
    assert(graph.root != nullptr);
    assert(!graph.root->isLeaf());

    ChildSelection   rootSelection, pvSelection;
    const EdgeArray &edges = *graph.root->getEdges();
    rankChildren(edges, rootSelection);
    uint32_t maxNumRootMovesToPrint =
        std::max<uint32_t>(th.options().multiPV, SearchCfg.maxNonPVRootmovesToPrint);

    for (RootMove &rm : th.rootMoves) {
        rm.selectionValue = std::numeric_limits<float>::lowest();
        rm.previousValue  = rm.value;
        rm.previousPv     = rm.pv;
        rm.pv.resize(1);
    }

    // An unvisited root publishes every move. Report its priors directly.
    const bool     policyOnly      = rootSelection.empty();
    const unsigned count           = policyOnly ? edges.numEdges() : rootSelection.size();
    scratch.numSelectableRootMoves = 0;
    for (unsigned i = 0; i < count; ++i) {
        const Edge &childEdge = edges[policyOnly ? i : rootSelection[i].index];
        Pos         move      = childEdge.getMove();

        // Skip edges that are not in the root move list
        auto rm = std::find(th.rootMoves.begin(), th.rootMoves.end(), move);
        if (rm == th.rootMoves.end())
            continue;

        // Record the root move's value for explored children
        Node *childNode = childEdge.getChild();
        if (childNode) {
            ValueBound childBound = childNode->getBound();
            if (childNode->getVisits() > 0) {
                float childUtility = -childNode->getQ();

                rm->winRate  = childUtility * 0.5f + 0.5f;
                rm->drawRate = childNode->getD();
                if (Value lo = childBound.childLowerBound(); lo >= VALUE_MATE_IN_MAX_PLY)
                    rm->value = mate_in(std::max(mate_step(lo, 0) - th.board->ply(), 0));
                else if (Value up = childBound.childUpperBound(); up <= VALUE_MATED_IN_MAX_PLY)
                    rm->value = mated_in(std::max(mate_step(up, 0) - th.board->ply(), 0));
                else
                    rm->value = Evaluation::winRateToValue(rm->winRate);
                rm->utilityStdev = std::sqrt(childNode->getQVar());
                scratch.numSelectableRootMoves++;
            }
            rm->numNodes = childEdge.getVisits();
            extractPVOfChildNode(*childNode, rm->pv, pvSelection);
        }
        else {
            rm->numNodes = 0;
        }
        rm->policyPrior = childEdge.getP();
        rm->lcbValue = policyOnly ? std::numeric_limits<float>::quiet_NaN() : rootSelection[i].lcb;
        rm->selectionValue = policyOnly ? rm->policyPrior : rootSelection[i].value;
    }

    // If we do not have any visited children, display all of them to show policy
    if (scratch.numSelectableRootMoves == 0)
        scratch.numSelectableRootMoves = th.rootMoves.size();
    scratch.numSelectableRootMoves =
        std::min(scratch.numSelectableRootMoves, maxNumRootMovesToPrint);

    // Sort the root moves in descending order by selection value
    std::stable_sort(th.rootMoves.begin(),
                     th.rootMoves.end(),
                     [](const RootMove &m1, const RootMove &m2) {
                         return m1.selectionValue > m2.selectionValue;
                     });
}
