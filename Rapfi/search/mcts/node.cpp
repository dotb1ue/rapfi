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

#include "../../core/platform.h"
#include "../../eval/scoretables.h"

#include <tuple>
#include <type_traits>

namespace Search::MCTS {

namespace {

    // Cumulative capacities. Clip each allocation to the actual number of moves.
    constexpr unsigned SharedCapacities[] = {3, 5, 9, 16, 24, 40, 64, MAX_MOVES};

    size_t continuationSize(unsigned first, unsigned end)
    {
        assert(first && first < end);
        return sizeof(EdgeBlock) + (end - first) * sizeof(Edge);
    }

    size_t allocationSize(unsigned count, unsigned end)
    {
        return sizeof(EdgeArray) + end * sizeof(Edge) + (count - end) * sizeof(Prior);
    }

    constexpr size_t HeapOverhead = EdgeArrayAllocOverhead + sizeof(EdgeArray::Link);

    EdgeArray *allocateBlock(unsigned count, unsigned end)
    {
        using Link = EdgeArray::Link;
        static_assert(sizeof(Link) % alignof(EdgeArray) == 0);
        const size_t size = allocationSize(count, end);
        auto        *link = new (::operator new(sizeof(Link) + size)) Link(nullptr);
        return new (link + 1) EdgeArray {count, end};
    }

    EdgeBlock *allocateContinuation(unsigned first, unsigned end)
    {
        using Link  = EdgeBlock::Link;
        size_t size = sizeof(Link) + continuationSize(first, end);
        auto  *link = new (::operator new(size)) Link(nullptr);
        return new (link + 1) EdgeBlock {first, end};
    }

}  // namespace

size_t EdgeBlock::heapBytes() const
{
    if (begin())
        return continuationSize(begin(), end()) + HeapOverhead;
    return allocationSize(static_cast<const EdgeArray *>(this)->numEdges(), end()) + HeapOverhead;
}

Prior EdgeArray::prior(uint32_t index) const
{
    assert(begin() == 0 && index < numEdges());
    if (index < end())
        return slot(index).getPrior();
    auto *slot = const_cast<EdgeArray *>(this)->tailSlot(index);
    return *std::launder(reinterpret_cast<const Prior *>(slot));
}

size_t EdgeArray::destroy()
{
    size_t freed = 0;
    static_assert(std::is_trivially_destructible_v<Prior>
                  && std::is_trivially_destructible_v<Edge>
                  && std::is_trivially_destructible_v<EdgeArray>);
    for (EdgeBlock *b = this; b;) {
        auto *nextBlock = b->following();
        freed += b->heapBytes();
        ::operator delete(&b->link());
        b = nextBlock;
    }
    return freed;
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
EdgeBlock *EdgeArray::extend(EdgeBlock &last, EdgePool &pool, bool all)
{
    assert(begin() == 0 && last.end() < numEdges());
    unsigned limit = all ? numEdges() : nextCapacity(last.end(), numEdges(), SharedCapacities);
    auto    *block = allocateContinuation(last.end(), limit);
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

Node::~Node()
{
    auto state = edges.load(std::memory_order_relaxed);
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

bool Node::createEdges(MovePicker &movePicker, EdgePool &pool, bool root)
{
    const auto [moves, finish] = movePicker.takeNormalizedMoves();
    const unsigned count       = finish - moves;
    if (!count)
        return true;

    // The root exposes every slot. Internal nodes keep only immutable priors
    // after the initial block until those moves are selected.
    unsigned end  = root ? count : std::min(count, pool.parallel ? SharedCapacities[0] : 1u);
    auto    *head = allocateBlock(count, end);
    for (unsigned i = 0; i < end; ++i)
        head->init(i, Prior(moves[i].pos, moves[i].policy));
    for (unsigned i = end; i < count; ++i)
        new (head->tailSlot(i)) Prior(moves[i].pos, moves[i].policy);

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
