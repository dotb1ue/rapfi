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

#include "node.h"

#include "../../eval/scoretables.h"
#include "../../game/board.h"
#include "../searchconfig.h"

#include <type_traits>

namespace Search::MCTS {

namespace {

    // Cumulative capacities. Clip each allocation to the actual number of moves.
    constexpr unsigned SharedPrefix       = 6;
    constexpr unsigned SharedCapacities[] = {3, 5, 9, 16, 24, 40, 64, MAX_MOVES};
    static_assert(SharedPrefix > SharedCapacities[0] && SharedPrefix < EdgeArray::MaskFlag);

    unsigned packedBytes(unsigned n, bool wide, uint8_t cached)
    {
        assert(!EdgeArray::scoreOnly(cached, wide) || n);
        return 3 * n + (wide ? (n + 7) / 8 : 0) - EdgeArray::scoreOnly(cached, wide);
    }

    size_t continuationSize(unsigned first, unsigned end)
    {
        assert(first && first < end);
        return sizeof(EdgeBlock) + (end - first) * sizeof(Edge);
    }

    size_t tailBytes(unsigned count, unsigned end, bool wide, uint8_t cached)
    {
        unsigned stored = EdgeArray::storedCount(count, cached);
        return packedBytes(stored - end, wide, cached)
               + ((cached & EdgeArray::MaskFlag) ? MovePicker::policyMaskSize(wide) : 0);
    }

    size_t allocationSize(unsigned count, unsigned begin, unsigned end, bool wide, uint8_t cached)
    {
        if (begin)
            return continuationSize(begin, end);
        return sizeof(EdgeArray) + end * sizeof(Edge) + tailBytes(count, end, wide, cached);
    }

    constexpr size_t HeapOverhead = EdgeArrayAllocOverhead + sizeof(EdgeArray::Link);

    EdgeArray *allocateBlock(unsigned count, unsigned end, bool wide, uint8_t cached)
    {
        using Link = EdgeArray::Link;
        static_assert(sizeof(Link) % alignof(EdgeArray) == 0);
        const size_t size = allocationSize(count, 0, end, wide, cached);
        auto        *link = new (::operator new(sizeof(Link) + size)) Link(nullptr);
        return new (link + 1) EdgeArray {count, end, wide, cached};
    }

    EdgeBlock *allocateContinuation(unsigned first, unsigned end, bool wide)
    {
        using Link        = EdgeBlock::Link;
        size_t size       = sizeof(Link) + continuationSize(first, end);
        auto  *link       = new (::operator new(size)) Link(nullptr);
        auto  *block      = new (link + 1) EdgeBlock {first, end, wide, EdgeBlock::MaskFlag, {0}};
        block->nextPolicy = 0;
        return block;
    }

    unsigned char *tail(EdgeArray *head)
    {
        return const_cast<unsigned char *>(head->tailData());
    }

    unsigned char *replayMask(EdgeArray &head)
    {
        return tail(&head) + packedBytes(head.stored() - head.end(), head.wide, head.cached());
    }

    // Keep every prior bit. Moves fit in one byte on 15x15. Larger boards
    // use an extra bit plane. The all-ones code in either format means pass.
    static_assert(MAX_BOARD_SIZE * MAX_BOARD_SIZE < 511);
    void storeTail(EdgeArray *head, const Prior *values)
    {
        unsigned n        = head->stored() - head->end();
        auto    *policies = tail(head);
        auto    *moves    = policies + 2 * n;
        auto    *high     = head->wide ? moves + n : nullptr;
        if (head->wide)
            std::memset(high, 0, (n + 7) / 8);
        if (EdgeArray::scoreOnly(head->cached(), head->wide)) {
            assert(n);
            --n;
            std::memcpy(policies + 2 * n, &values[n].policy, 2);
        }
        for (unsigned i = 0; i < n; ++i) {
            std::memcpy(policies + 2 * i, &values[i].policy, 2);
            Pos      m = values[i].move;
            unsigned code =
                m == Pos::PASS ? 511 : m.y() * (head->wide ? MAX_BOARD_SIZE : 16) + m.x();
            moves[i] = uint8_t(code);
            if (head->wide)
                high[i / 8] |= uint8_t((code >> 8) << (i % 8));
        }
    }

}  // namespace

size_t EdgeBlock::heapBytes() const
{
    return allocationSize(countOrFirst, begin(), end(), wide, cached()) + HeapOverhead;
}

void Node::redirectChildren()
{
    for (EdgeBlock *b = getEdges(); b; b = b->following()) {
        auto view = b->slots();
        for (unsigned i = view.first; i < view.end; ++i) {
            Edge &edge = view[i];
            if (Node *child = edge.getChild()) {
                Node *moved = child->resolve();
                if (child != moved)
                    edge.setChild(moved);
            }
        }
    }
}

Prior EdgeArray::prior(uint32_t index) const
{
    assert(begin() == 0 && index < numEdges());
    if (index < end())
        return slot(index).getPrior();
    if (index >= stored())
        return (*this)[index].getPrior();
    unsigned    n        = stored() - end();
    unsigned    i        = index - end();
    const auto *policies = tailData();
    const auto *moves    = policies + 2 * n;
    Prior       p;
    std::memcpy(&p.policy, policies + 2 * i, 2);
    if (scoreOnly(index)) {
        // Only a materialized edge has the complete move.
        const Edge *edge = find(index);
        p.move           = edge ? edge->getMove() : Pos::NONE;
        return p;
    }
    unsigned code = moves[i];
    if (wide) {
        code |= ((moves[n + i / 8] >> (i % 8)) & 1u) << 8;
        p.move = code == 511 ? Pos::PASS : Pos(code % MAX_BOARD_SIZE, code / MAX_BOARD_SIZE);
    }
    else
        p.move = code == 255 ? Pos::PASS : Pos(code % 16, code / 16);
    return p;
}

size_t EdgeArray::destroy()
{
    size_t freed = 0;
    static_assert(std::is_trivially_destructible_v<Edge>
                  && std::is_trivially_destructible_v<EdgeArray>);
    for (EdgeBlock *b = this; b;) {
        auto *nextBlock = b->following();
        freed += b->heapBytes();
        ::operator delete(&b->link());
        b = nextBlock;
    }
    return freed;
}

// Do not rerun tactical generation here. The original set of ordinary
// candidates can differ from the current one even at the same board key.
static void replayTail(const Board &board, EdgeArray &head, ScoredMove *moves, unsigned prefix = 0)
{
    const unsigned char *mask = nullptr;
    unsigned char        rebuilt[3 * MAX_BOARD_SIZE];
    if (head.cached() & EdgeArray::MaskFlag)
        mask = replayMask(head);
    else if (board.stateInfo().expandedCandidates) {
        // An ordinary node may have been retained across a root promotion
        // that added opening candidates. Replay its original stencil only.
        static_assert(MAX_BOARD_SIZE <= 24);
        std::memset(rebuilt, 0, sizeof(rebuilt));
        const Bitboard candidates = board.stencilCandidates();
        for (Bitboard::Cursor it(candidates); Pos p = it.next();)
            rebuilt[p.y() * (head.wide ? 3 : 2) + p.x() / 8] |= uint8_t(1u << (p.x() % 8));
        mask = rebuilt;
    }
    MovePicker::replayPolicy(board, mask, moves, prefix);
#ifndef NDEBUG
    for (unsigned i = 0; i < head.stored(); ++i) {
        Prior p(moves[i].pos, moves[i].policy);
        assert((head.scoreOnly(i) || p.move == head.prior(i).move)
               && p.policy == head.prior(i).policy);
    }
#endif
}

template <size_t N>
static unsigned nextCapacity(unsigned end, unsigned limit, const unsigned (&capacities)[N])
{
    for (unsigned capacity : capacities)
        if (capacity > end)
            return std::min(limit, capacity);
    return limit;
}

// Append without moving slots that another worker may still be updating.
// A losing publisher uses the winning block, never its own private slots.
EdgeBlock *EdgeArray::extend(EdgeBlock &last, EdgePool &pool, const Board *replay, bool all)
{
    assert(begin() == 0 && last.end() < numEdges());
    unsigned limit = all ? numEdges()
                         : nextCapacity(last.end(),
                                        cached() && !replay ? stored() - 1 : numEdges(),
                                        SharedCapacities);
    auto    *block = allocateContinuation(last.end(), limit, wide);
    if (replay) {
        ScoredMove moves[MAX_MOVES];
        replayTail(*replay, *this, moves, std::min<unsigned>(numEdges(), limit + 1));
        if (limit < numEdges())
            block->nextPolicy = Prior(moves[limit].pos, moves[limit].policy).getP();
        for (unsigned i = last.end(); i < limit; ++i)
            block->init(i, Prior(moves[i].pos, moves[i].policy));
    }
    else
        for (unsigned i = last.end(); i < limit; ++i)
            block->init(i, prior(i));

    EdgeBlock *winner = nullptr;
    if (!last.link().compare_exchange_strong(winner, block, std::memory_order_acq_rel)) {
        ::operator delete(&block->link());
        return winner;
    }
    pool.heapBytes.fetch_add(block->heapBytes(), std::memory_order_relaxed);
    return block;
}

Node::Node(HashKey hash) : hash(hash), edges(uint64_t(Empty) << 32) {}

void Node::relocateTo(void *destination)
{
    static_assert(alignof(Node) >= 16);
    assert(resolve() == this);
    Node *moved = new (destination) Node(hash);
    moved->edges.store(edges.load(std::memory_order_relaxed), std::memory_order_relaxed);
    edges.store(address(moved) | Mark, std::memory_order_relaxed);
}

Node::~Node()
{
    auto state = edges.load(std::memory_order_relaxed);
    // During the sweep the marked word belongs to a forwarding record.
    if (state & Mark)
        return;
    if (auto *head = headOf(state))
        head->destroy();
}

std::pair<float, float> Node::terminalMeans(Value value)
{
    float utility, drawRate;
    if (value >= VALUE_MATE_IN_MAX_PLY) {
        utility  = 1.0;
        drawRate = 0.0f;
    }
    else if (value <= VALUE_MATED_IN_MAX_PLY) {
        utility  = -1.0;
        drawRate = 0.0f;
    }
    else {
        utility  = Evaluation::valueToWinRate(value) * 2 - 1.0f;
        drawRate = 1.0f;
    }

    assert(utility >= -1.0f && utility <= 1.0f);
    assert(drawRate >= 0.0f && drawRate <= 1.0f);

    return {utility, drawRate};
}

void Node::setTerminal(Value value)
{
    assert(value != VALUE_NONE);
    assert(-VALUE_INFINITE <= value && value <= VALUE_INFINITE);
    // This publication path is reserved for the single evaluating thread:
    // other threads discard their visits until the release store below.
    assert(getVisits() == 0);
    edges.store(terminal(value), std::memory_order_release);
}

bool Node::tryMarkTerminal(Value value)
{
    assert(value != VALUE_NONE);
    assert(-VALUE_INFINITE <= value && value <= VALUE_INFINITE);

    // Claim only an unexpanded, non-terminal leaf, preserving every visit.
    auto state = edges.load(std::memory_order_acquire);
    return leafCode(state) < Empty
           && edges.compare_exchange_strong(state, terminal(value), std::memory_order_acq_rel);
}

void Node::setNonTerminal(float utility, float drawRate)
{
    // Invalid model output must never turn into an expansion tag. Preserve
    // both signs of zero and every bit of an in-range evaluation.
    if (UNLIKELY(!(utility >= -1.0f && utility <= 1.0f && drawRate >= 0.0f && drawRate <= 1.0f))) {
        utility = drawRate = 0.0f;
    }

    uint32_t low, high;
    std::memcpy(&low, &utility, sizeof(low));
    std::memcpy(&high, &drawRate, sizeof(high));
    if (high == 0x80000000u)
        high = NegZero;
    auto mark = edges.load(std::memory_order_relaxed) & Mark;
    edges.store(mark | (uint64_t(high) << 32) | low, std::memory_order_release);
}

bool Node::createEdges(MovePicker &movePicker, EdgePool &pool, bool root, const Board &board)
{
    const bool     wide     = board.size() > 15;
    const bool     saveMask = board.stateInfo().expandedCandidates;
    const unsigned prefix =
        pool.parallel || wide || saveMask ? SharedPrefix : EdgeArray::FirstPrefix;
    const auto [moves, finish] =
        movePicker.takeNormalizedMoves(!root && !SearchCfg.expandWhenFirstEvaluate ? prefix : 0);
    const unsigned count = finish - moves;
    if (!count)
        return true;

    uint8_t cached = 0;
    if (!root && !SearchCfg.expandWhenFirstEvaluate && movePicker.canReplayPolicy()
        && count > prefix + (saveMask ? MovePicker::policyMaskSize(wide) / 3 : 0))
        cached = prefix | (saveMask ? EdgeArray::MaskFlag : 0);
    Prior candidates[MAX_MOVES];
    for (unsigned i = 0; i < EdgeArray::storedCount(count, cached); ++i)
        candidates[i] = Prior(moves[i].pos, moves[i].policy);

    unsigned end  = root ? count : std::min(count, pool.parallel ? SharedCapacities[0] : 1u);
    auto    *head = allocateBlock(count, end, wide, cached);
    for (unsigned i = 0; i < end; ++i)
        head->init(i, candidates[i]);
    if (end < count)
        storeTail(head, candidates + end);
    if (cached & EdgeArray::MaskFlag)
        movePicker.savePolicyMask(replayMask(*head));
#ifndef NDEBUG
    for (unsigned i = 0; i < head->stored(); ++i) {
        assert(head->scoreOnly(i) || head->prior(i).move == candidates[i].move);
        assert(head->prior(i).policy == candidates[i].policy);
    }
#endif

    // Until publication the means are immutable. A racing publisher may
    // see newer stats, but then its CAS loses and the copy is discarded.
    std::tie(head->utility, head->drawRate) = means();
    head->q.store(head->utility, std::memory_order_relaxed);
    head->d.store(head->drawRate, std::memory_order_relaxed);
    head->qSqr.store(head->utility * head->utility, std::memory_order_relaxed);
    auto state = edges.load(std::memory_order_acquire);
    // An evaluated leaf cannot accumulate visits until it is terminal or
    // expanded. A promoted terminal root is expanded with workers stopped.
    if (!(state & Expanded) && (root || leafCode(state) < Empty)) {
        head->initializeStats(leafVisits(state), rawBound(state));
        if (edges.compare_exchange_strong(state, address(head), std::memory_order_acq_rel)) {
            pool.heapBytes.fetch_add(head->heapBytes(), std::memory_order_relaxed);
            return false;
        }
    }
    head->destroy();
    return !(state & Expanded);
}

float Node::getQVar() const
{
    const auto state = edges.load(std::memory_order_acquire);
    if (const auto *head = headOf(state))
        return head->utilityVariance(head->getVisits(),
                                     head->q.load(std::memory_order_relaxed),
                                     1.0f,
                                     1.0f);
    // All samples at an unexpanded terminal leaf have the same utility.
    uint32_t visits = leafVisits(state);
    return visits < 2 ? 1.0f : 1.0f / (float(visits) + 1.0f - 1.0f);
}

template <bool Parallel>
void Node::updateStats(uint32_t completed)
{
    // Concurrency note: child visit counts and values are read with relaxed
    // atomics while other threads may be updating them. The aggregation is
    // statistically tolerant by design - a slightly stale or torn-across-
    // children snapshot only perturbs this node's running averages, which the
    // next updateStats() call recomputes from scratch.
    EdgeArray *edgeArray = getEdges();
    assert(edgeArray && completed);

    uint32_t   nSum     = 1;
    float      qSum     = edgeArray->utility;
    float      qSqrSum  = qSum * qSum;
    float      dSum     = edgeArray->drawRate;
    ValueBound maxBound = ValueBound {-VALUE_INFINITE};
    for (EdgeBlock *block = edgeArray; block;) {
        const auto slots = block->slots();
        for (uint32_t i = slots.first; i < slots.end; ++i) {
            const Edge &edge   = slots[i];
            auto        view   = edge.read();
            uint32_t    childN = view.visits;

            // No need to read from child node if it has zero edge visits
            if (childN == 0) {
                // All unvisited children all have uninitialized bound (-inf, inf)
                maxBound |= ValueBound {};
                goto finish;
            }

            Node *childNode = view.child;
            assert(childNode);  // child node should be guaranteed to be non-null

            auto        childState = childNode->edges.load(std::memory_order_acquire);
            const auto *child      = headOf(childState);
            auto [childQ, childD]  = meansOf(childState);
            float childQSqr = child ? child->qSqr.load(std::memory_order_relaxed) : childQ * childQ;
            nSum += childN;
            qSum += childN * (-childQ);  // Flip side for child's utility
            qSqrSum += childN * childQSqr;
            dSum += childN * childD;
            maxBound |= boundOf(childState);
        }

        // A missing block is also an unvisited child with unconstrained bounds.
        if (slots.end == edgeArray->numEdges())
            break;
        block = block->following();
        if (!block) {
            maxBound |= ValueBound {};
            break;
        }
    }
finish:
    float norm = 1.0f / nSum;
    edgeArray->q.store(qSum * norm, std::memory_order_relaxed);
    edgeArray->qSqr.store(qSqrSum * norm, std::memory_order_relaxed);
    edgeArray->d.store(dSum * norm, std::memory_order_relaxed);

    auto &stats = *edgeArray;
    if (stats.bound.load(std::memory_order_relaxed).lower != VALUE_NONE)
        stats.bound.store(maxBound, std::memory_order_relaxed);
    if constexpr (Parallel)
        stats.visits.fetch_add(completed, std::memory_order_acq_rel);
    else
        stats.visits.store(stats.visits.load(std::memory_order_relaxed) + completed,
                           std::memory_order_relaxed);
}
template void Node::updateStats<false>(uint32_t);
template void Node::updateStats<true>(uint32_t);

}  // namespace Search::MCTS
