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

#pragma once

#include "../../core/pos.h"
#include "../../core/types.h"
#include "../movepick.h"
#include "edge.h"
#include "parameter.h"

#include <atomic>
#include <cassert>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>

namespace Search::MCTS {

struct EdgeArray;

// Only the winner of a publication race charges its allocation to the graph.
class EdgePool
{
public:
    std::atomic<size_t> heapBytes {0};
    bool                parallel = false;
    size_t              memoryBytes() const { return heapBytes.load(std::memory_order_relaxed); }
    void                clear() { heapBytes.store(0, std::memory_order_relaxed); }
};

/// Represents the value bound of a node.
struct alignas(uint32_t) ValueBound
{
    Eval lower, upper;

    ValueBound() : lower(-VALUE_INFINITE), upper(VALUE_INFINITE) {}
    ValueBound(Value terminalValue) : lower(terminalValue), upper(terminalValue) {}

    /// Returns whether this bound is terminal.
    bool isTerminal() const { return lower == upper; }
    /// Returns the lower bound of this child node's bound.
    Value childLowerBound() const { return static_cast<Value>(-upper); }
    /// Returns the upper bound of this child node's bound.
    Value childUpperBound() const { return static_cast<Value>(-lower); }
    /// Add a child node's bound to this parent node's bound.
    ValueBound &operator|=(ValueBound childBound)
    {
        lower = std::max<Eval>(lower, -childBound.upper);
        upper = std::max<Eval>(upper, -childBound.lower);
        return *this;
    }
};

static_assert(std::atomic<ValueBound>::is_always_lock_free,
              "std::atomic<ValueBound> should be a lock free atomic variable");

// A continuation needs just its range and the next unexplored policy.
// Only heads have a candidate count, statistics and a packed policy tail.
struct alignas(Edge) EdgeBlock
{
    static_assert(MAX_MOVES < 512);
    // A zero-length masked prefix is invalid. Use this code for continuations.
    static constexpr uint8_t MaskFlag = 0x40;

    uint32_t countOrFirst : 9;
    uint32_t extent : 9;
    uint32_t wide : 1;
    uint32_t tag : 7;
    union {
        float utility;
        float nextPolicy;
    };

    unsigned begin() const { return tag == MaskFlag ? countOrFirst : 0; }
    unsigned end() const { return extent; }
    uint8_t  cached() const { return tag; }

    // The atomic link precedes each block, including the head.
    using Link = std::atomic<EdgeBlock *>;
    Link      &link() const;
    EdgeBlock *following() const { return link().load(std::memory_order_acquire); }

    struct Slots
    {
        unsigned char *data;
        unsigned       first, end;

        void *storage(unsigned index) const
        {
            assert(first <= index && index < end);
            return data + (index - first) * sizeof(Edge);
        }
        Edge &operator[](unsigned index) const
        {
            return *std::launder(static_cast<Edge *>(storage(index)));
        }
    };
    Slots       slots();
    size_t      heapBytes() const;
    Edge       &init(unsigned index, Prior p) { return *new (slots().storage(index)) Edge(p); }
    Edge       &slot(uint32_t index) { return slots()[index]; }
    const Edge &slot(uint32_t index) const { return const_cast<EdgeBlock *>(this)->slot(index); }
};

/// A chain of non-moving blocks. The head also owns the immutable policy tail,
/// following its Edge slots. Indices always refer to the original policy order.
struct EdgeArray : EdgeBlock
{
    unsigned                numEdges() const { return countOrFirst; }
    float                   drawRate = 0;
    std::atomic<float>      qSqr {0};
    std::atomic<float>      q {0}, d {0};
    std::atomic<uint32_t>   visits {0}, virtualVisits {0};
    std::atomic<ValueBound> bound {};

    uint32_t   getVisits() const { return visits.load(std::memory_order_acquire); }
    ValueBound getBound() const { return bound.load(std::memory_order_relaxed); }
    void       initializeStats(uint32_t n, ValueBound b)
    {
        visits.store(n, std::memory_order_relaxed);
        bound.store(b, std::memory_order_relaxed);
    }

    float utilityVariance(uint32_t n, float mean, float priorVar, float priorWeight) const
    {
        if (n < 2)
            return priorVar;
        float weight = n;
        float sample = std::max(qSqr.load(std::memory_order_relaxed) - mean * mean, 0.0f);
        return (sample * weight + priorVar * priorWeight) / (weight + priorWeight - 1.0f);
    }

    EdgeArray(unsigned count, unsigned limit, bool large, uint8_t prefix)
        : EdgeBlock {count, limit, large, prefix, {0}}
    {
        assert(prefix != MaskFlag);
    }
    unsigned char       *firstSlot() { return reinterpret_cast<unsigned char *>(this + 1); }
    const unsigned char *tailData() const
    {
        return reinterpret_cast<const unsigned char *>(this + 1) + end() * sizeof(Edge);
    }

    // For position-only networks cache a prefix including the next FPU
    // candidate. Rebuild the rest only if that last candidate is chosen.
    // The high bit records a path-dependent candidate mask after the prefix.
    static unsigned storedCount(unsigned count, uint8_t cached)
    {
        return cached ? (cached & (MaskFlag - 1)) : count;
    }
    unsigned                  stored() const { return storedCount(numEdges(), cached()); }
    static constexpr unsigned FirstPrefix = 4;
    // The first narrow window ends in a policy-only candidate. Choosing
    // it (or promoting this node to root) always replays its move before
    // creating the slot. No other cached window uses this representation.
    static bool scoreOnly(uint8_t prefix, bool wide) { return prefix == FirstPrefix && !wide; }
    bool        scoreOnly(unsigned index) const
    {
        return index + 1 == FirstPrefix && scoreOnly(cached(), wide);
    }
    bool needsReplay(unsigned index) const { return cached() && index + 1 >= stored(); }

    const Edge *find(uint32_t index) const
    {
        assert(index < numEdges());
        const EdgeBlock *block = this;
        while (index >= block->end()) {
            block = block->following();
            if (!block)
                return nullptr;
        }
        return &block->slot(index);
    }

    const Edge &operator[](uint32_t index) const
    {
        const Edge *edge = find(index);
        assert(edge);
        return *edge;
    }
    Edge &operator[](uint32_t index) { return const_cast<Edge &>(std::as_const(*this)[index]); }

    Prior prior(uint32_t index) const;
    float tailPolicy(uint32_t index, const EdgeBlock &last) const
    {
        assert(!begin() && index == last.end());
        if (index >= stored())
            return last.nextPolicy;
        uint16_t policy;
        auto    *data = tailData();
        std::memcpy(&policy, data + 2 * (index - end()), sizeof(policy));
        return Prior::decode(policy);
    }
    EdgeBlock *extend(EdgeBlock &last, EdgePool &pool, const Board *replay, bool all = false);
    size_t     destroy();
};

inline EdgeBlock::Link &EdgeBlock::link() const
{
    auto *block = const_cast<EdgeBlock *>(this);
    void *allocation =
        begin() ? static_cast<void *>(block) : static_cast<void *>(static_cast<EdgeArray *>(block));
    return *std::launder(
        reinterpret_cast<Link *>(static_cast<unsigned char *>(allocation) - sizeof(Link)));
}

inline EdgeBlock::Slots EdgeBlock::slots()
{
    unsigned first = begin();
    void    *data  = first ? static_cast<void *>(this + 1)
                           : static_cast<void *>(static_cast<EdgeArray *>(this)->firstSlot());
    return {static_cast<unsigned char *>(data), first, end()};
}

/// A node in the MCTS graph.
/// It contains the edges, children, and statistics of this node.
class alignas(16) Node
{
public:
    /// Constructs a new unevaluated node with no children edges.
    /// @param hash The graph hash key of this node.
    explicit Node(HashKey hash);
    ~Node();

    // Disallow copy and move. Only the collector can relocate a node.
    Node(const Node &rhs)            = delete;
    Node &operator=(const Node &rhs) = delete;
    Node(Node &&rhs)                 = delete;
    Node &operator=(Node &&rhs)      = delete;

    /// Set this node to be a terminal node and set num visits to 1.
    /// Must only be called by the evaluating thread on a node that has not
    /// been published yet (num visits is still zero); use tryMarkTerminal()
    /// for a node that may already have accumulated visits.
    /// @param value The terminal value of this node.
    void setTerminal(Value value);

    /// One-shot leaf-to-terminal transition for an already-published node.
    /// Several threads may discover concurrently that this node has no valid
    /// move; only the thread that wins the claim on the terminal value writes
    /// the terminal statistics, and the visit count is left untouched so that
    /// visits accumulated by concurrent threads are preserved.
    /// @param value The terminal value of this node.
    /// @return Whether this thread won the transition.
    bool tryMarkTerminal(Value value);

    /// Set this node to be a non-terminal node and set num visits to 1.
    /// @param utility The raw utility value of this node.
    /// @param drawRate The raw draw probability of this node.
    void setNonTerminal(float utility, float drawRate);

    void redirectChildren();

    /// Publish an expansion or return true if the node has no legal move.
    bool createEdges(MovePicker &movePicker, EdgePool &pool, bool root, const Board &board);

    /// Returns the graph hash key of this node.
    HashKey getHash() const { return hash; }

    /// Returns whether this node has no children.
    /// Acquire pairs with the release CAS in createEdges() so that a non-null
    /// edge array is always observed fully constructed before being dereferenced.
    bool isLeaf() const { return !getEdges(); }

    // Inspect a single publication when entering the node. A concurrent
    // expansion can be handled by the same publication CAS as a new leaf.
    struct VisitState
    {
        uint32_t visits;
        bool     terminal, leaf;
    };
    VisitState visitState() const
    {
        auto state = edges.load(std::memory_order_acquire);
        if (auto *head = headOf(state))
            return {head->getVisits(), head->getBound().lower == VALUE_NONE, false};
        return {leafVisits(state), leafCode(state) > Empty, true};
    }

    EdgeArray *getEdges() const { return headOf(edges.load(std::memory_order_acquire)); }

    /// Read utility and draw rate from the same leaf or expansion.
    std::pair<float, float> means() const { return meansOf(edges.load(std::memory_order_acquire)); }
    template <bool Parallel>
    std::pair<float, float> selectionMeans(uint32_t &virtualVisits) const
    {
        virtualVisits = 0;
        auto state    = edges.load(std::memory_order_acquire);
        if constexpr (Parallel) {
            if (auto *h = headOf(state)) {
                virtualVisits = h->virtualVisits.load(std::memory_order_acquire);
            }
        }
        return meansOf(state);
    }
    float getQ() const { return means().first; }

    /// Returns the estimated sample variance of utility value.
    float getQVar() const;

    /// Returns the average draw rate of this node.
    float getD() const { return means().second; }

    /// Returns the total visits of this node.
    uint32_t getVisits() const
    {
        uint64_t state = edges.load(std::memory_order_acquire);
        if (auto *head = headOf(state))
            return head->getVisits();
        return leafVisits(state);
    }

    /// Returns the total virtual visits of this node.
    uint32_t getVirtualVisits() const
    {
        const auto *head = getEdges();
        return head ? head->virtualVisits.load(std::memory_order_acquire) : 0;
    }

    // Only the collector uses the top bit of the state word.
    // Workers are stopped. Only the winning marker may prune the expansion.
    template <bool Parallel>
    bool mark()
    {
        if constexpr (Parallel)
            return !(edges.fetch_or(Mark, std::memory_order_relaxed) & Mark);
        auto link = edges.load(std::memory_order_relaxed);
        if (link & Mark)
            return false;
        edges.store(link | Mark, std::memory_order_relaxed);
        return true;
    }
    // No worker can touch a discarded expansion after marking. Release
    // it even if the retired Node still shares a page with forwarding records.
    bool sweep(size_t &freed)
    {
        auto value = edges.load(std::memory_order_relaxed);
        if (value & Mark) {
            edges.store(value & ~Mark, std::memory_order_relaxed);
            return false;
        }
        if (auto *head = getEdges()) {
            freed += head->destroy();
            edges.store(uint64_t(Empty) << 32, std::memory_order_relaxed);
        }
        return true;
    }

    // Quiescent sweep only. The evacuated slot remains alive until every
    // incoming pointer has been repaired, even in other shards.
    void  relocateTo(void *destination);
    Node *resolve()
    {
        uint64_t state = edges.load(std::memory_order_relaxed);
        // All marks have been consumed by the sweep before resolution.
        return (state & Mark) ? reinterpret_cast<Node *>(uintptr_t(state << 2)) : this;
    }

    ValueBound getBound() const { return boundOf(edges.load(std::memory_order_acquire)); }

    bool isTerminal() const
    {
        return rawBound(edges.load(std::memory_order_acquire)).lower == VALUE_NONE;
    }

    /// Back up the evaluation and the visited children in policy order.
    template <bool Parallel>
    void updateStats(uint32_t completed);

    // A worker cannot revisit a position on its own path. Virtual losses
    // only influence concurrent playouts.
    template <bool Parallel>
    void beginVisit(uint32_t count)
    {
        if constexpr (Parallel)
            getEdges()->virtualVisits.fetch_add(count, std::memory_order_acq_rel);
    }

    template <bool Parallel>
    void finishVisit(uint32_t count)
    {
        if constexpr (Parallel)
            getEdges()->virtualVisits.fetch_sub(count, std::memory_order_release);
    }

    template <bool Parallel>
    void incrementVisits(uint32_t delta)
    {
        auto state = edges.load(std::memory_order_acquire);
        while (!(state & Expanded)) {
            // A terminal leaf can keep accumulating visits. Never add to
            // a pointer if another worker published an expansion first.
            assert(isTerminal());
            uint64_t next = (state & 0xffffffff00000000ull) | uint32_t(state + delta);
            if constexpr (!Parallel) {
                edges.store(next, std::memory_order_relaxed);
                return;
            }
            if (edges.compare_exchange_weak(state, next, std::memory_order_acq_rel))
                return;
        }
        auto &n = headOf(state)->visits;
        if constexpr (Parallel)
            n.fetch_add(delta, std::memory_order_acq_rel);
        else
            n.store(n.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
    }

private:
    const HashKey hash;

    // A non-terminal evaluated leaf has one visit. Pack the two unmodified
    // binary32 outputs together. Draw probabilities are in [0,1], so their
    // unused encodings above 1 can distinguish unevaluated and terminal leaves.
    // The two high bits also fit above any four-byte aligned pointer.
    static_assert(alignof(EdgeArray) >= 4 && sizeof(uintptr_t) <= sizeof(uint64_t));
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    static constexpr uint64_t Mark = 1ull << 63, Expanded = 1ull << 62;
    // In an ordinary leaf the upper word holds the draw probability and
    // the lower word holds utility. Remap negative zero just above 1.0f.
    // Empty marks an unevaluated leaf. Larger codes store the terminal
    // value offset from VALUE_NONE, freeing the lower word for visits.
    static constexpr uint32_t NegZero = 0x3f800001u, Empty = NegZero + 1;
    static_assert(VALUE_NONE < -VALUE_INFINITE
                  && Empty + (VALUE_INFINITE - VALUE_NONE) < (Expanded >> 32));
    std::atomic<uint64_t> edges;

    static uint64_t address(const void *p)
    {
        assert((reinterpret_cast<uintptr_t>(p) & 3) == 0);
        return Expanded | (reinterpret_cast<uintptr_t>(p) >> 2);
    }
    static EdgeArray *headOf(uint64_t state)
    {
        return (state & Expanded) ? reinterpret_cast<EdgeArray *>(uintptr_t(state << 2)) : nullptr;
    }

    static uint32_t leafCode(uint64_t state) { return uint32_t((state & ~Mark) >> 32); }
    static uint32_t leafVisits(uint64_t state)
    {
        auto k = leafCode(state);
        return k < Empty ? 1u : (k == Empty ? 0u : uint32_t(state));
    }
    static uint64_t terminal(Value v) { return (uint64_t(Empty + (v - VALUE_NONE)) << 32) | 1; }
    static Value    leafValue(uint64_t state)
    {
        return Value(int(leafCode(state) - Empty) + VALUE_NONE);
    }
    static std::pair<float, float> terminalMeans(Value v);
    static std::pair<float, float> meansOf(uint64_t state)
    {
        if (const auto *h = headOf(state))
            return {h->q.load(std::memory_order_relaxed), h->d.load(std::memory_order_relaxed)};
        uint32_t high = leafCode(state);
        if (high >= Empty)
            return high == Empty ? std::pair<float, float> {1, 0} : terminalMeans(leafValue(state));
        float    q, d;
        uint32_t low = uint32_t(state);
        if (high == NegZero)
            high = 0x80000000u;
        std::memcpy(&q, &low, sizeof(q));
        std::memcpy(&d, &high, sizeof(d));
        return {q, d};
    }

    static ValueBound rawBound(uint64_t state)
    {
        if (auto *head = headOf(state))
            return head->getBound();
        ValueBound b;
        if (leafCode(state) > Empty) {
            b.lower = VALUE_NONE;
            b.upper = Eval(leafValue(state));
        }
        return b;
    }

    // VALUE_NONE marks a terminal evaluation, distinct from a proof
    // obtained by backing up child bounds.
    static ValueBound boundOf(uint64_t state)
    {
        auto b = rawBound(state);
        if (b.lower == VALUE_NONE)
            b.lower = b.upper;
        return b;
    }
};

}  // namespace Search::MCTS
