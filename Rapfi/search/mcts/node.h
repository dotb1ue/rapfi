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
#include <mutex>
#include <new>
#include <utility>

namespace Search::MCTS {

class Node;
class NodeTable;
struct EdgeArray;
struct EdgeBlock;

// Small edge heads and continuations share size-segregated pages.
// Only large blocks use individual allocations. Charge reserved
// space (including empty slots) to the graph in both cases.
class EdgePool
{
    struct Page;
    struct Bin
    {
        Page *pages = nullptr, *available = nullptr;
    };
    static constexpr unsigned MaxBytes  = 232;
    static constexpr unsigned Alignment = 8;
    Bin                       bins[MaxBytes / Alignment] {};
    std::atomic<size_t>       reserved {0};
    std::mutex                mutex;

public:
    std::atomic<size_t> heapBytes {0};
    bool                enabled = false, parallel = false;
    ~EdgePool() { clear(); }
    bool   hasPages() const { return reserved.load(std::memory_order_relaxed) != 0; }
    size_t memoryBytes() const
    {
        return reserved.load(std::memory_order_relaxed) + heapBytes.load(std::memory_order_relaxed);
    }

    // Reserve small shared heads and continuations by size class. The
    // bitmap of each charged page includes the worker's unused slots.
    class Batch
    {
        friend class EdgePool;
        static constexpr unsigned MinStride = 32, MaxStride = 80;
        struct Reserve
        {
            Page    *page = nullptr;
            uint32_t bits = 0;
        };

        EdgePool &pool;
        Reserve   slots[(MaxStride - MinStride) / Alignment + 1];
        bool      allowRefill = true;

        Reserve *forSize(size_t stride)
        {
            return stride >= MinStride && stride <= MaxStride
                       ? &slots[(stride - MinStride) / Alignment]
                       : nullptr;
        }

    public:
        explicit Batch(EdgePool &pool) : pool(pool) {}
        ~Batch();
        void stopRefilling() { allowRefill = false; }
        Batch(const Batch &)            = delete;
        Batch &operator=(const Batch &) = delete;
    };

    void          clear();
    void          compact(NodeTable &table, bool redirect = false);
    void         *allocate(size_t size, uint8_t &slot, bool shared, Batch *batch);
    void          promote(NodeTable &table);
    void          discard(EdgeBlock &block);
    static size_t release(EdgeBlock &block, bool exclusive);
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
    static constexpr uint8_t  MaskFlag   = 0x40;
    static constexpr unsigned SharedSlot = 32;

    uint32_t countOrFirst : 9;
    // Private heads fit at most 26 slots in a pool allocation. Use
    // the other four bits for a replay window and its mask flag. This
    // leaves seven bits for a visit count (zero selects full stats).
    uint32_t extent : 9;
    uint32_t wide : 1;
    uint32_t poolSlot : 6;
    uint32_t tag : 7;
    union {
        float utility;
        float nextPolicy;
    };

    static constexpr unsigned MaxSmallVisits = 127;
    static constexpr unsigned Windows[]      = {0, 4, 6, 11, 20, 33, 53};
    static constexpr unsigned NumWindows     = sizeof(Windows) / sizeof(*Windows);
    static_assert(NumWindows <= 8 && Windows[NumWindows - 1] < MaskFlag);
    static constexpr unsigned windowCode(uint8_t prefix)
    {
        for (unsigned i = 0; i < NumWindows; ++i)
            if (Windows[i] == (prefix & (MaskFlag - 1)))
                return i | (prefix & MaskFlag ? 8 : 0);
        return 16;
    }

    unsigned begin() const { return !isPrivate() && tag == MaskFlag ? countOrFirst : 0; }
    unsigned end() const { return isPrivate() ? extent & 31 : extent; }
    uint8_t  cached() const
    {
        if (!isPrivate())
            return tag;
        return Windows[(extent >> 5) & 7] | (extent & 256 ? MaskFlag : 0);
    }
    bool     small() const { return isPrivate() && tag != 0; }
    bool     isPrivate() const { return poolSlot && !(poolSlot & SharedSlot); }
    unsigned slotNumber() const { return poolSlot & (SharedSlot - 1); }

    // The optional link precedes a shared block. Private heads are promoted
    // before they can be accessed by more than one worker.
    // Before the first extension this word can hold two immutable priors.
    // Publishing their slots and replacing the priors is a single atomic
    // transition. A reader can use either representation until the sweep.
    struct alignas(Edge) Link
    {
    private:
        // An aligned pointer is even, a pair of encoded priors is odd.
        static constexpr unsigned PriorBits = 64 - Edge::MoveShift;
        static_assert(1 + 2 * PriorBits <= 64);
        std::atomic<uint64_t> bits {0};
        static EdgeBlock     *next(uint64_t value)
        {
            return value & 1 ? nullptr : reinterpret_cast<EdgeBlock *>(uintptr_t(value));
        }

    public:
        EdgeBlock *load() const { return next(bits.load(std::memory_order_acquire)); }
        // Only before publication or with all workers stopped.
        void store(EdgeBlock *p) { bits.store(uintptr_t(p), std::memory_order_relaxed); }
        void take(Link &old)
        {
            bits.store(old.bits.load(std::memory_order_relaxed), std::memory_order_relaxed);
            old.store(nullptr);
        }
        void setPriors(const Prior *values)
        {
            uint64_t a = Edge::initial(values[0]) >> Edge::MoveShift;
            uint64_t b = Edge::initial(values[1]) >> Edge::MoveShift;
            bits.store(1 | (a << 1) | (b << (1 + PriorBits)), std::memory_order_relaxed);
        }
        Prior prior(unsigned index, unsigned first) const
        {
            assert(index >= first && index < first + 2);
            auto word = bits.load(std::memory_order_acquire);
            if (auto *block = next(word))
                return block->slot(index).getPrior();
            assert(word & 1);
            word >>= 1 + PriorBits * (index - first);
            return Edge::unpackPrior(word << Edge::MoveShift);
        }
        // Return the other publisher's continuation if it won the race.
        EdgeBlock *publish(EdgeBlock *block)
        {
            auto old = bits.load(std::memory_order_acquire);
            if (!next(old)
                && bits.compare_exchange_strong(old, uintptr_t(block), std::memory_order_acq_rel))
                return nullptr;
            return next(old);
        }
    };
    // A pooled head with all its slots already materialized cannot
    // have a continuation. Heap blocks retain their allocation prefix.
    bool hasLink() const
    {
        return !poolSlot || (!isPrivate() && (begin() || countOrFirst != end()));
    }
    Link      &link() const;
    EdgeBlock *following() const { return hasLink() ? link().load() : nullptr; }

    // During a scan the layout of this block cannot change. Keep its
    // bounds and addressing separate from the atomic edge loads.
    struct Slots
    {
        unsigned char *data;
        unsigned       first, end;
        bool           pooled;

        void *storage(unsigned index) const
        {
            assert(first <= index && index < end);
            const size_t stride = pooled ? sizeof(Edge) : sizeof(FullEdge);
            return data + (index - first) * stride;
        }
        Edge &operator[](unsigned index) const
        {
            // The slots are individually constructed. Recover the complete
            // object with its actual type before converting to its base.
            void *ptr = storage(index);
            if (pooled)
                return *std::launder(static_cast<Edge *>(ptr));
            return *std::launder(static_cast<FullEdge *>(ptr));
        }
    };
    Slots slots();
    void *storage(uint32_t index) { return slots().storage(index); }
    // The heap charge for this block alone, excluding pages and successors.
    size_t heapBytes() const;
    size_t stride() const { return poolSlot ? sizeof(Edge) : sizeof(FullEdge); }
    Edge  &init(unsigned index, Prior p)
    {
        void *ptr = storage(index);
        if (poolSlot)
            return *new (ptr) Edge(p, !isPrivate());
        return *new (ptr) FullEdge(p);
    }
    Edge       &slot(uint32_t index) { return slots()[index]; }
    const Edge &slot(uint32_t index) const { return const_cast<EdgeBlock *>(this)->slot(index); }
};

/// A contiguous array for a sole worker, a chain of non-moving blocks for shared search. The head
/// also owns the immutable policy tail, following its Edge slots. Indices always refer to the
/// original order. No block moves while concurrent readers can hold references to it.
struct EdgeArray : EdgeBlock
{
    unsigned           numEdges() const { return countOrFirst; }
    float              drawRate = 0;
    std::atomic<float> qSqr {0};
    std::atomic<float> q {0}, d {0};
    // Large, proven and shared heads have these fields immediately
    // before the slots. A small private head has unconstrained bounds.
    struct Extra
    {
        std::atomic<uint32_t>   visits {0};
        std::atomic<ValueBound> bound {};
    };
    static_assert(sizeof(Extra) % alignof(Edge) == 0);
    Extra &extra()
    {
        assert(!small());
        return *std::launder(reinterpret_cast<Extra *>(this + 1));
    }
    const Extra &extra() const { return const_cast<EdgeArray *>(this)->extra(); }
    uint32_t     getVisits() const
    {
        return small() ? tag : extra().visits.load(std::memory_order_acquire);
    }
    ValueBound getBound() const
    {
        return small() ? ValueBound {} : extra().bound.load(std::memory_order_relaxed);
    }
    static bool fits(uint32_t n, ValueBound b)
    {
        return n && n <= MaxSmallVisits && b.lower == -VALUE_INFINITE && b.upper == VALUE_INFINITE;
    }
    void initializeStats(uint32_t n, ValueBound b)
    {
        if (small()) {
            assert(fits(n, b));
            tag = n;
        }
        else {
            extra().visits.store(n, std::memory_order_relaxed);
            extra().bound.store(b, std::memory_order_relaxed);
        }
    }

    float utilityVariance(uint32_t n, float mean, float priorVar, float priorWeight) const
    {
        if (n < 2)
            return priorVar;
        float weight = n;
        float sample = std::max(qSqr.load(std::memory_order_relaxed) - mean * mean, 0.0f);
        return (sample * weight + priorVar * priorWeight) / (weight + priorWeight - 1.0f);
    }

    void copyStats(const EdgeArray &src)
    {
        q.store(src.q.load(std::memory_order_relaxed), std::memory_order_relaxed);
        d.store(src.d.load(std::memory_order_relaxed), std::memory_order_relaxed);
        utility  = src.utility;
        drawRate = src.drawRate;
        qSqr.store(src.qSqr.load(std::memory_order_relaxed), std::memory_order_relaxed);
        initializeStats(src.getVisits(), src.getBound());
    }

    // Only a shared head needs an atomic virtual counter. Store it after the last slot so a
    // private head can use all remaining bytes for its candidate tail.
    using Counter = std::atomic<uint32_t>;
    EdgeArray(unsigned count,
              unsigned limit,
              bool     large,
              uint8_t  slot,
              uint8_t  prefix,
              bool     compactStats)
        : EdgeBlock {count, limit, large, slot, prefix, {0}}
    {
        assert(prefix != MaskFlag);
        if (isPrivate()) {
            assert(limit < 32 && windowCode(prefix) < 16);
            extent = limit | (windowCode(prefix) << 5);
            tag    = compactStats ? 1 : 0;
        }
        if (!small())
            new (this + 1) Extra;
        if (!isPrivate())
            new (afterSlots()) Counter(0);
    }
    unsigned char *firstSlot()
    {
        return reinterpret_cast<unsigned char *>(this + 1) + (small() ? 0 : sizeof(Extra));
    }
    unsigned char *afterSlots() { return firstSlot() + end() * stride(); }
    Counter       &virtualVisits()
    {
        assert(!isPrivate());
        return *std::launder(reinterpret_cast<Counter *>(afterSlots()));
    }
    const Counter &virtualVisits() const { return const_cast<EdgeArray *>(this)->virtualVisits(); }
    const unsigned char *tailData() const
    {
        return const_cast<EdgeArray *>(this)->afterSlots() + (isPrivate() ? 0 : sizeof(Counter));
    }

    // For position-only networks cache a prefix including the next FPU
    // candidate. Rebuild the rest only if that last candidate is chosen.
    // The high bit records a path-dependent candidate mask after the prefix.
    static unsigned storedCount(unsigned count, uint8_t cached)
    {
        return cached ? (cached & (MaskFlag - 1)) : count;
    }
    unsigned        stored() const { return storedCount(numEdges(), cached()); }
    static unsigned tailBegin(unsigned end, unsigned stored, bool sharedPool)
    {
        // Leave one candidate for FPU even at the end of a replay prefix.
        return sharedPool && stored >= end + 3 ? end + 2 : end;
    }
    unsigned tailBegin() const { return tailBegin(end(), stored(), poolSlot & SharedSlot); }
    // The first narrow window ends in a policy-only candidate. Choosing
    // it (or promoting this node to root) always replays its move before
    // creating the slot. No other cached window uses this representation.
    static bool scoreOnly(uint8_t prefix, bool wide) { return prefix == Windows[1] && !wide; }
    bool        scoreOnly(unsigned index) const
    {
        return index + 1 == Windows[1] && scoreOnly(cached(), wide);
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
        if (index < tailBegin())
            return link().prior(index, end()).getP();
        uint16_t policy;
        auto    *data = tailData();
        std::memcpy(&policy, data + 2 * (index - tailBegin()), sizeof(policy));
        return Prior::decode(policy);
    }
    EdgeBlock *extend(EdgeBlock       &last,
                      EdgePool        &pool,
                      const Board     *replay,
                      bool             all   = false,
                      EdgePool::Batch *batch = nullptr);
    size_t     footprint() const;
    size_t     destroy(bool exclusive = false);
};

inline EdgeBlock::Link &EdgeBlock::link() const
{
    assert(hasLink());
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
    return {static_cast<unsigned char *>(data), first, end(), poolSlot != 0};
}

/// A node in the MCTS graph.
/// It contains the edges, children, and statistics of this node.
class alignas(16) Node
{
    friend class EdgePool;
    friend class MCTSSearcher;
    enum class HeadMove { Relocate, Promote, Sweep, ExpandStats };
    void moveHead(EdgePool &pool, HeadMove mode);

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

    Edge &widen(Edge &edge, EdgePool &pool);
    void  redirectChildren(EdgePool &pool, bool exclusive = false);
    Edge &growExclusive(unsigned index, EdgePool &pool, const Board *board);

    /// Publish an expansion or return true if the node has no legal move.
    /// Losing publishers release their slots. Only the winner charges heap
    /// storage, since the pool accounts for its pages at allocation time.
    bool createEdges(MovePicker      &movePicker,
                     EdgePool        &pool,
                     bool             root,
                     const Board     &board,
                     EdgePool::Batch *batch = nullptr);

    /// Between searches only. Collapse a lightly searched, unproven subtree
    /// to a single evaluated leaf. Incoming edge counts remain historical.
    size_t trimExpansion();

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
                assert(!h->isPrivate());
                virtualVisits = h->virtualVisits().load(std::memory_order_acquire);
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
        return head && !head->isPrivate() ? head->virtualVisits().load(std::memory_order_acquire)
                                          : 0;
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
    // it here so that compaction can use its slots immediately, even if
    // the retired Node still shares a page with forwarding records.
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
    void updateStats(EdgePool &pool, uint32_t completed);

    // A worker cannot revisit a position on its own path. Virtual losses
    // only influence concurrent playouts.
    template <bool Parallel>
    void beginVisit(uint32_t count)
    {
        if constexpr (Parallel)
            getEdges()->virtualVisits().fetch_add(count, std::memory_order_acq_rel);
    }

    template <bool Parallel>
    void finishVisit(uint32_t count)
    {
        if constexpr (Parallel)
            getEdges()->virtualVisits().fetch_sub(count, std::memory_order_release);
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
        // Only terminal nodes skip backup. Expanded terminal roots
        // always have full stats.
        assert(!headOf(state)->small());
        auto &n = headOf(state)->extra().visits;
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
