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

size_t EdgeArray::destroy()
{
    static_assert(std::is_trivially_destructible_v<Edge>
                  && std::is_trivially_destructible_v<EdgeArray>);
    const size_t bytes = heapBytes();
    ::operator delete(this);
    return bytes;
}

Node::Node(HashKey hash) : hash(hash), edges(uint64_t(Empty) << 32) {}

Node::~Node()
{
    if (auto *head = getEdges())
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
    edges.store((uint64_t(high) << 32) | low, std::memory_order_release);
}

bool Node::createEdges(MovePicker &movePicker, EdgePool &pool, bool root)
{
    Prior    candidates[MAX_MOVES];
    unsigned count = 0;
    while (Pos move = movePicker()) {
        assert(movePicker.hasNormalizedPolicy());
        candidates[count++] = Prior(move, movePicker.curMoveNormalizePolicy());
    }
    if (!count)
        return true;

    auto *head = new (::operator new(EdgeArray::allocationSize(count))) EdgeArray(count);
    for (unsigned i = 0; i < count; ++i)
        head->init(i, candidates[i]);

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
    for (uint32_t i = 0; i < edgeArray->numEdges(); ++i) {
        const Edge &edge   = (*edgeArray)[i];
        auto        view   = edge.read();
        uint32_t    childN = view.visits;

        // No need to read from child node if it has zero edge visits
        if (childN == 0) {
            // All unvisited children all have uninitialized bound (-inf, inf)
            maxBound |= ValueBound {};
            break;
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
