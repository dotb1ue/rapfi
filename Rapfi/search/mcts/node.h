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

// Only the winner of a publication race charges its allocation to the graph.
class EdgePool
{
public:
    std::atomic<size_t> heapBytes {0};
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

/// An expansion owns the statistics and all edges in policy order. Leaf
/// evaluations live in Node until this allocation is ready to publish.
struct alignas(Edge) EdgeArray
{
    unsigned                count;
    unsigned                numEdges() const { return count; }
    float                   utility  = 0;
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

    explicit EdgeArray(unsigned count) : count(count) {}
    static size_t allocationSize(unsigned n) { return sizeof(EdgeArray) + n * sizeof(Edge); }
    size_t        heapBytes() const { return allocationSize(count) + EdgeArrayAllocOverhead; }
    void         *storage(unsigned index)
    {
        assert(index < count);
        return reinterpret_cast<unsigned char *>(this + 1) + index * sizeof(Edge);
    }
    Edge &init(unsigned index, Prior p) { return *new (storage(index)) Edge(p); }
    Edge &operator[](unsigned index) { return *std::launder(static_cast<Edge *>(storage(index))); }
    const Edge &operator[](unsigned index) const { return (*const_cast<EdgeArray *>(this))[index]; }
    size_t      destroy();
};

/// A node in the MCTS graph.
/// It contains the edges, children, and statistics of this node.
class alignas(16) Node
{
public:
    /// Constructs a new unevaluated node with no children edges.
    /// @param hash The graph hash key of this node.
    explicit Node(HashKey hash);
    ~Node();

    // Disallow copy and move.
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

    /// Publish an expansion or return true if the node has no legal move.
    bool createEdges(MovePicker &movePicker, EdgePool &pool, bool root);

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
    // Workers are stopped during marking and sweeping.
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
    // Consume a mark or release the storage of an unreachable node.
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
