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

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <new>

namespace Search::MCTS {

class Node;
class EdgePool;

/// A candidate has a fixed position in policy order even before it has a child.
struct Prior
{
    Pos      move;
    uint16_t policy;

    Prior() = default;
    Prior(Pos move, float p) : move(move) { setP(p); }

    /// Converts a float32 policy in [0, 1] to a quantized 16bit policy.
    /// @see
    /// https://github.com/LeelaChessZero/lc0/blob/51f93b7c49720ee100d24aac54193a88ba98219a/src/mcts/node.cc#L130-L167
    void setP(float p)
    {
        assert(0.0f <= p && p <= 1.0f);
        // Compare before subtracting. The signed representation of -0.0f
        // is INT32_MIN, and must quantize to the same code as +0.0f.
        constexpr int32_t bias = (3 << 28) - (1 << 11);
        int32_t           bits;
        std::memcpy(&bits, &p, sizeof(float));
        policy = bits < bias ? 0 : static_cast<uint16_t>((bits - bias) >> 12);
    }

    /// Get the normalized policy of this edge.
    float        getP() const { return decode(policy); }
    static float decode(uint16_t policy)
    {
        uint32_t bits = (static_cast<uint32_t>(policy) << 12) | (3 << 28);
        float    p;  // TODO: change to std::bit_cast in C++20
        std::memcpy(&p, &bits, sizeof(uint32_t));
        return p;
    }
};

// A pooled edge remains at a stable address. Its one-word publication is a
// private slot, an inline shared slot, or a tagged pointer to a FullEdge.
// Heap blocks always contain FullEdge objects directly. No concurrent reader
// has to follow a replaced head or dereference an unaligned pointer.
class FullEdge;
class alignas(8) Edge
{
    friend class FullEdge;
    friend struct EdgeBlock;
    // Low bits identify the representation. An inline slot keeps the exact
    // move and policy, a 30-bit offset and nine bits for mode and visits.
    //       0    private, eight visit bits
    //      01    shared, seven visit bits
    //     011    FullEdge, 32-bit count in the upper half of the word
    //     111    pointer to a separately owned FullEdge
    using Word                       = uint64_t;
    static constexpr Word     Shared = 1, Full = 3, Indirect = 7;
    static constexpr unsigned OffsetShift = 9, OffsetBits = 30, MoveBits = 9;
    static constexpr unsigned MoveShift   = OffsetShift + OffsetBits;
    static constexpr unsigned PolicyShift = MoveShift + MoveBits;
    static constexpr unsigned MoveMask    = (1u << MoveBits) - 1;
    static constexpr Word     OffsetMask  = (Word(1) << OffsetBits) - 1;
    static_assert(PolicyShift + 16 == 64);
    static constexpr unsigned InlineLimit = 127;
    static unsigned           lowBits(Word s) { return unsigned(s) & ((1u << OffsetShift) - 1); }
    std::atomic<Word>         state;

    static constexpr bool isFull(Word s) { return (s & Full) == Full; }
    static constexpr bool isIndirect(Word s) { return (s & Indirect) == Indirect; }
    static constexpr bool isPrivate(Word s) { return !(s & Shared); }
    static FullEdge      *external(Word s)
    {
        return reinterpret_cast<FullEdge *>(uintptr_t(s & ~Indirect));
    }
    static Word initial(Prior p)
    {
        static_assert(MAX_BOARD_SIZE * MAX_BOARD_SIZE <= MoveMask);
        assert(p.move == Pos::PASS || p.move.isInBoard(MAX_BOARD_SIZE, MAX_BOARD_SIZE));
        unsigned move = p.move == Pos::PASS ? MoveMask : p.move.moveIndex();
        return (Word(p.policy) << PolicyShift) | (Word(move) << MoveShift);
    }
    static Pos unpackMove(Word s)
    {
        unsigned index = unsigned(s >> MoveShift) & MoveMask;
        return index == MoveMask ? Pos::PASS : Pos(index % MAX_BOARD_SIZE, index / MAX_BOARD_SIZE);
    }
    static Prior unpackPrior(Word s)
    {
        Prior p;
        p.move   = unpackMove(s);
        p.policy = uint16_t(s >> PolicyShift);
        return p;
    }
    // Each node occupies an aligned 16-byte slot. Measure displacements
    // from the preceding 16-byte boundary to retain the +/-8 GiB range.
    // Arithmetic is unsigned, including on 32-bit builds. Check before use.
    uintptr_t origin() const { return uintptr_t(this) & ~uintptr_t(15); }
    Word encode(const Node *node) const { return ((uintptr_t(node) - origin()) / 16) & OffsetMask; }
    uintptr_t decode(Word offset) const
    {
        constexpr Word sign = Word(1) << (OffsetBits - 1);
        return origin() + uintptr_t((offset ^ sign) - sign) * 16;
    }
    Node *relativeChild(Word s) const
    {
        auto offset = (s >> OffsetShift) & OffsetMask;
        return offset ? reinterpret_cast<Node *>(decode(offset)) : nullptr;
    }
    bool fits(const Node *node) const
    {
        return !node || (encode(node) && decode(encode(node)) == uintptr_t(node));
    }

    // Update only the displacement. The destination edge supplies the
    // origin, including when rebasing a private copy during collection.
    Word withChild(Word s, const Node *node) const
    {
        assert(!isFull(s) && fits(node));
        const Word offset = node ? encode(node) : 0;
        return (s & ~(OffsetMask << OffsetShift)) | (offset << OffsetShift);
    }
    static uint32_t inlineVisits(Word s)
    {
        assert(!isFull(s));
        return lowBits(s) >> (isPrivate(s) ? 1 : 2);
    }

    explicit Edge(Word word) : state(word) {}
    struct FullTag
    {};
    Edge(Prior p, FullTag) : state((initial(p) >> 32) | Full) {}
    Word loadWord() const;
    Word priorWord() const
    {
        Word s = loadWord();
        return isFull(s) ? s << 32 : s;
    }
    FullEdge       *fullRecord(Word s);
    const FullEdge *fullRecord(Word s) const;
    bool            publish(Word &old, Node *child, uint32_t count, EdgePool *pool);
    void            addShared(Word s, uint32_t delta, EdgePool *pool);
    void            linkShared(Word s, Node *node, EdgePool *pool);

public:
    static constexpr unsigned MaxVisits = 254;
    explicit Edge(Prior p, bool shared) : state(initial(p) | (shared ? Shared : 0)) {}

    // The move, prior and visit bits are unchanged. Only the checked
    // displacement needs to be rebased in this unpublished private copy.
    bool copyPrivate(void *destination) const
    {
        Word s = state.load(std::memory_order_relaxed);
        assert(isPrivate(s));
        auto *other = new (destination) Edge(s);
        if (Node *child = relativeChild(s)) {
            if (!other->fits(child))
                return false;
            other->state.store(other->withChild(s, child), std::memory_order_relaxed);
        }
        return true;
    }

    bool     compact() const { return isPrivate(state.load(std::memory_order_relaxed)); }
    bool     spilled() const { return isIndirect(state.load(std::memory_order_relaxed)); }
    size_t   dispose();
    Pos      getMove() const { return unpackMove(priorWord()); }
    float    getP() const { return Prior::decode(uint16_t(priorWord() >> PolicyShift)); }
    Prior    getPrior() const { return unpackPrior(priorWord()); }
    uint32_t getVisits() const;
    // Pass the pool on a published edge. An unpublished copy accounts for
    // the complete block only when it replaces its source.
    template <bool Parallel>
    void addVisits(uint32_t delta, EdgePool *pool = nullptr)
    {
        Word s = state.load(std::memory_order_acquire);
        if constexpr (!Parallel) {
            if (isPrivate(s)) {
                assert(delta <= MaxVisits - inlineVisits(s));
                state.store(s + 2 * delta, std::memory_order_relaxed);
                return;
            }
        }
        assert(!isPrivate(s));
        addShared(s, delta, pool);
    }
    bool  canLink(const Node *node) const { return !compact() || fits(node); }
    Node *getChild() const;
    void  setChild(Node *node, EdgePool *pool = nullptr)
    {
        Word s = state.load(std::memory_order_acquire);
        if (!isPrivate(s)) {
            linkShared(s, node, pool);
            return;
        }
        state.store(withChild(s, node), std::memory_order_relaxed);
    }
    struct View
    {
        Node    *child;
        uint32_t visits;
        float    policy;
    };
    View read() const;
};

class FullEdge : public Edge
{
    friend class Edge;
    std::atomic<Node *> child {nullptr};

public:
    explicit FullEdge(Prior p) : Edge(p, FullTag {}) {}
};

static_assert(sizeof(Edge) == 8 && sizeof(FullEdge) == 16);
static_assert(alignof(Edge) == alignof(FullEdge));
static_assert(alignof(FullEdge) >= 8);

inline const FullEdge *Edge::fullRecord(Word s) const
{
    assert(isFull(s));
    return isIndirect(s) ? external(s) : static_cast<const FullEdge *>(this);
}

inline FullEdge *Edge::fullRecord(Word s)
{
    return const_cast<FullEdge *>(static_cast<const Edge *>(this)->fullRecord(s));
}

inline Edge::Word Edge::loadWord() const
{
    Word s = state.load(std::memory_order_acquire);
    return isIndirect(s) ? external(s)->state.load(std::memory_order_acquire) : s;
}

inline uint32_t Edge::getVisits() const
{
    Word s = loadWord();
    if (isFull(s))
        return uint32_t(s >> 32);
    return inlineVisits(s);
}

inline Node *Edge::getChild() const
{
    Word s = state.load(std::memory_order_acquire);
    if (!isFull(s))
        return relativeChild(s);
    auto *full = fullRecord(s);
    return full->child.load(std::memory_order_acquire);
}

inline Edge::View Edge::read() const
{
    Word s = state.load(std::memory_order_acquire);
    if (!isFull(s))
        return {relativeChild(s), inlineVisits(s), Prior::decode(uint16_t(s >> PolicyShift))};
    auto *full = fullRecord(s);
    if (isIndirect(s))
        s = full->state.load(std::memory_order_acquire);
    return {full->child.load(std::memory_order_acquire),
            uint32_t(s >> 32),
            Prior::decode(uint16_t(s >> 16))};
}

}  // namespace Search::MCTS
