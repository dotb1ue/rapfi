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

namespace Search::MCTS {

class Node;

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

/// A materialized candidate owns a visit count and a link to its child.
class alignas(8) Edge
{
    Prior                   prior;
    std::atomic<uint32_t>   edgeVisits {0};
    std::atomic<Node *>     child {nullptr};

public:
    explicit Edge(Prior p) : prior(p) {}

    Pos      getMove() const { return prior.move; }
    float    getP() const { return prior.getP(); }
    Prior    getPrior() const { return prior; }
    uint32_t getVisits() const { return edgeVisits.load(std::memory_order_acquire); }

    template <bool Parallel>
    void addVisits(uint32_t delta)
    {
        if constexpr (Parallel)
            edgeVisits.fetch_add(delta, std::memory_order_acq_rel);
        else
            edgeVisits.store(edgeVisits.load(std::memory_order_relaxed) + delta,
                             std::memory_order_relaxed);
    }

    Node *getChild() const { return child.load(std::memory_order_acquire); }
    void  setChild(Node *node) { child.store(node, std::memory_order_release); }

    struct View
    {
        Node    *child;
        uint32_t visits;
        float    policy;
    };
    View read() const
    {
        // A completed visit implies the child has already been published.
        uint32_t visits = getVisits();
        return {getChild(), visits, getP()};
    }
};

}  // namespace Search::MCTS
