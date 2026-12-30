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

#include "../../core/platform.h"
#include "../../core/types.h"
#include "node.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace Search::MCTS {

/// Each shard owns an open-addressed index and a collection of small, stable pages.
/// A shard lock protects the index and allocation. Returned Node pointers remain
/// valid outside the lock until the next stop-the-world sweep or clear.
class NodeTable
{
    static constexpr size_t AllocationOverhead = 16;

public:
    class Table
    {
        friend class NodeTable;

        // Each shard occupies a dense prefix. Only the last page can have
        // spare capacity. During collection, retired slots follow that prefix.
        // Start each shard in small pages. After the first 64 slots the
        // boundaries coincide with regular pages, so no node has to move.
        static constexpr uint32_t FirstSize  = 8;
        static constexpr uint32_t PageSize   = 64;
        static constexpr uint32_t FirstPages = PageSize / FirstSize;
        static_assert(PageSize % FirstSize == 0);

        struct alignas(Node) Slot
        {
            std::byte data[sizeof(Node)];

            // Placement construction is repeated when filling a sweep hole.
            Node *node() { return std::launder(reinterpret_cast<Node *>(data)); }
        };

        std::vector<std::unique_ptr<Slot[]>> pages;
        std::vector<uint8_t>                 index;
        size_t                               buckets = 0;
        uint32_t                             count   = 0;
        uint32_t                             retired = 0;
        std::atomic<size_t>                 *total   = nullptr;

        static uint32_t pageIndex(uint32_t id)
        {
            return id < PageSize ? id / FirstSize : id / PageSize + FirstPages - 1;
        }

        size_t slotCapacity() const
        {
            size_t n = pages.size();
            return n <= FirstPages ? n * FirstSize : (n - FirstPages + 1) * PageSize;
        }

        Slot &slot(uint32_t id) const
        {
            uint32_t offset = id < PageSize ? id % FirstSize : id % PageSize;
            return pages[pageIndex(id)][offset];
        }
        Node *at(uint32_t id) const { return slot(id).node(); }

        void destroyFrom(uint32_t first)
        {
            for (uint32_t id = first; id < count + retired; ++id)
                at(id)->~Node();
        }

        void accountChange(size_t before)
        {
            size_t after = memoryBytes();
            if (after > before)
                total->fetch_add(after - before, std::memory_order_relaxed);
            else if (after < before)
                total->fetch_sub(before - after, std::memory_order_relaxed);
        }

        // Low bits of the board key already select the shard. Inside the shard
        // use the high bits of a multiplicative hash, including for small tables.
        static uint32_t mix(HashKey key) { return uint32_t((key * 0x9e3779b97f4a7c15ULL) >> 32); }

        // The nominal capacity is a power of two. At most 3/4 of it is
        // used for one-based slot numbers, so zero denotes an empty bucket.
        // Spare bits filter probes. A hit still requires the full board key.
        static constexpr size_t maxLoad(size_t n) { return n / 4 * 3; }

        // Pick the width once per probe or rebuild, outside the probe loop.
        // Adjacent packed buckets share bytes. The shard lock protects
        // the read-modify-write of a partially occupied byte.
        template <typename F>
        static auto withWidth(size_t n, F f)
        {
            if (n <= (1u << 10))
                return f(std::integral_constant<unsigned, 10> {});
            if (n <= (1u << 11))
                return f(std::integral_constant<unsigned, 11> {});
            if (n <= (1u << 12))
                return f(std::integral_constant<unsigned, 12> {});
            if (n <= (1u << 14))
                return f(std::integral_constant<unsigned, 14> {});
            if (n <= (1u << 16))
                return f(std::integral_constant<unsigned, 16> {});
            if (n <= (1u << 20))
                return f(std::integral_constant<unsigned, 20> {});
            if (n <= (1u << 24))
                return f(std::integral_constant<unsigned, 24> {});
            return f(std::integral_constant<unsigned, 32> {});
        }

        template <unsigned Bits>
        static constexpr uint32_t EntryMask = UINT32_MAX >> (32 - Bits);

        // The 14-bit budget fits seven native 16-bit entries per eight
        // nominal buckets. Even at maxLoad, one slot in seven is free.
        // Use the extra bits for filtering instead of reading packed triples.
        // Growth and shrink use the nominal capacity in both layouts.
        template <unsigned Bits>
        struct Probe
        {
            static constexpr unsigned Width = Bits == 14 ? 16 : Bits;

            uint32_t index, tag, end;
            uint32_t step = 0;

            Probe(uint32_t hash, uint32_t mask)
                : tag(hash & ~mask & EntryMask<Width>)
                , end(mask + 1)
            {
                if constexpr (Bits == 14) {
                    // Map the high bits into a non-power-of-two range.
                    end   = end / 8 * 7;
                    index = uint32_t((uint64_t(hash) * end) >> 32);
                    // The range is 7 times a power of two. A stride
                    // congruent to 1 modulo 14 visits every bucket.
                    step = 14 * (hash & 255) + 1;
                    assert(step < end);
                }
                else
                    index = hash & mask;
            }

            void next()
            {
                if constexpr (Bits == 14) {
                    index += step;
                    if (index >= end)
                        index -= end;
                }
                else
                    index = (index + 1) & (end - 1);
            }
        };

        // A packed 11-bit probe reads three bytes, including one charged
        // guard byte when reading the last bucket.
        static constexpr bool needsPadding(unsigned bits) { return bits == 11; }

        template <unsigned Bits>
        uint32_t read(uint32_t i) const
        {
            if constexpr (Bits == 16 || Bits == 32) {
                using Word = std::conditional_t<Bits == 16, uint16_t, uint32_t>;
                Word value;
                std::memcpy(&value, index.data() + sizeof(Word) * i, sizeof(Word));
                return value;
            }
            else {
                const auto *p    = index.data() + size_t(i) * Bits / 8;
                uint32_t    word = p[0] | (uint32_t(p[1]) << 8);
                if constexpr (needsPadding(Bits) || Bits > 16)
                    word |= uint32_t(p[2]) << 16;
                return (word >> (i * Bits % 8)) & EntryMask<Bits>;
            }
        }

        template <unsigned Bits>
        void fillBucket(uint32_t i, uint32_t value)
        {
            assert(!read<Bits>(i));
            if constexpr (Bits == 16 || Bits == 32) {
                using Word = std::conditional_t<Bits == 16, uint16_t, uint32_t>;
                Word v     = Word(value);
                std::memcpy(index.data() + sizeof(Word) * i, &v, sizeof(Word));
            }
            else {
                // Filling an empty bucket under the shard lock preserves its neighbor.
                auto *p = index.data() + size_t(i) * Bits / 8;
                value   = (value & EntryMask<Bits>) << (i * Bits % 8);
                p[0] |= uint8_t(value);
                p[1] |= uint8_t(value >> 8);
                if constexpr (needsPadding(Bits) || Bits > 16)
                    p[2] |= uint8_t(value >> 16);
            }
        }

        template <unsigned Bits>
        void rebuild()
        {
            const uint32_t mask = uint32_t(buckets - 1);
            uint32_t       id   = 0;
            forEach([&](const Node &node) {
                Probe<Bits> probe(mix(node.getHash()), mask);
                while (read<Probe<Bits>::Width>(probe.index))
                    probe.next();
                fillBucket<Probe<Bits>::Width>(probe.index, probe.tag | ++id);
            });
        }

        // Rebuild without tombstones after growth or relocation. Allocate
        // before replacing a live index. A failed shrink can reuse the old
        // allocation, but all entries must still be rebuilt after a sweep.
        void rehash(size_t capacity)
        {
            if (!capacity || capacity > 0x80000000ULL || capacity > index.max_size() / 4)
                throw std::bad_alloc {};
            assert(capacity >= slotCapacity());
            if (capacity != buckets) {
                try {
                    const size_t bytes = withWidth(capacity, [&](auto bits) {
                        return capacity / 8 * bits + needsPadding(bits);
                    });
                    std::vector<uint8_t>(bytes).swap(index);
                    buckets = capacity;
                }
                catch (const std::bad_alloc &) {
                    if (capacity > buckets)
                        throw;
                    std::fill(index.begin(), index.end(), 0);
                }
            }
            else
                std::fill(index.begin(), index.end(), 0);
            withWidth(buckets, [&](auto bits) { rebuild<decltype(bits)::value>(); });
        }

        void grow()
        {
            size_t before = memoryBytes();
            rehash(buckets ? 2 * buckets : FirstSize);
            accountChange(before);
        }

        template <unsigned Bits>
        std::pair<Node *, bool> insert(HashKey key)
        {
            const uint32_t mask = uint32_t(buckets - 1);
            Probe<Bits>    probe(mix(key), mask);
            while (uint32_t entry = read<Probe<Bits>::Width>(probe.index)) {
                if ((entry & ~mask) == probe.tag) {
                    Node *node = at((entry & mask) - 1);
                    if (node->getHash() == key)
                        return {node, false};
                }
                probe.next();
            }

            if (count >= maxLoad(buckets)) {
                grow();
                return emplace(key);  // Re-probe with the new mask and entry width.
            }
            if (pageIndex(count) == pages.size()) {
                size_t before = memoryBytes();
                size_t slots  = count < PageSize ? FirstSize : PageSize;
                pages.push_back(std::unique_ptr<Slot[]>(new Slot[slots]));
                accountChange(before);
            }
            Node *node = new (slot(count).data) Node(key);
            fillBucket<Probe<Bits>::Width>(probe.index, probe.tag | ++count);
            return {node, true};
        }

        std::pair<Node *, bool> emplace(HashKey key)
        {
            assert(!retired);
            if (!buckets)
                grow();
            return withWidth(buckets,
                             [&](auto bits) { return insert<decltype(bits)::value>(key); });
        }

    public:
        ~Table() { destroyFrom(0); }

        /// Dynamic bytes retained by this shard, including unused slots and
        /// reserved vector capacity. Call under the shard lock or between searches.
        size_t memoryBytes() const
        {
            return slotCapacity() * sizeof(Slot) + pages.size() * AllocationOverhead
                   + pages.capacity() * sizeof(pages[0]) + index.capacity()
                   + (pages.capacity() ? AllocationOverhead : 0)
                   + (index.capacity() ? AllocationOverhead : 0);
        }

        template <bool PrefetchHeads = false, typename F>
        void forEach(F &&f) const
        {
            uint32_t left = count;
            for (size_t page = 0; left; ++page) {
                uint32_t n     = std::min(left, page < FirstPages ? FirstSize : PageSize);
                Slot    *slots = pages[page].get();
                // The quiescent collector visits heads in hash shard
                // order. Overlap their first cache misses within a page.
                if constexpr (PrefetchHeads)
                    for (uint32_t i = 0; i < n; ++i)
                        prefetch(slots[i].node()->getEdges());
                for (uint32_t i = 0; i < n; ++i)
                    f(*slots[i].node());
                left -= n;
            }
        }

        // Only with workers stopped. Each hole is filled with the last
        // surviving node, so no forwarding record can itself be moved.
        template <typename F>
        size_t eraseIf(F &&remove, bool *moved = nullptr)
        {
            assert(!retired);
            const uint32_t previous = count;
            for (uint32_t id = 0; id < count; ++id) {
                Node *node = at(id);
                if (!remove(*node))
                    continue;
                do {
                    --count;
                } while (count > id && remove(*at(count)));
                if (id == count)
                    break;
                node->~Node();
                at(count)->relocateTo(node);
                if (moved)
                    *moved = true;
            }
            retired = previous - count;
            return retired;
        }

        // Called after all incoming edges, including cross-shard references,
        // have been redirected. Retired nodes own no reachable edge blocks.
        void finishSweep()
        {
            if (!retired)
                return;
            if (!count) {
                clear();
                return;
            }
            size_t before = memoryBytes();
            destroyFrom(count);
            retired = 0;
            pages.resize(pageIndex(count - 1) + 1);
            if (pages.size() < pages.capacity() / 2) {
                try {
                    pages.shrink_to_fit();
                }
                catch (const std::bad_alloc &) {
                    // Shrinking is optional. Rebuilding the index below is mandatory.
                }
            }
            size_t capacity = buckets;
            while (capacity / 2 >= slotCapacity() && count <= maxLoad(capacity / 2))
                capacity /= 2;
            rehash(capacity);
            accountChange(before);
        }

        void clear()
        {
            size_t before = memoryBytes();
            destroyFrom(0);
            decltype(pages)().swap(pages);
            decltype(index)().swap(index);
            buckets = 0;
            count = retired = 0;
            accountChange(before);
        }
    };

    struct alignas(64) Shard
    {
        Table      table;
        std::mutex mutex;
    };

    static size_t shardCount(size_t exponent)
    {
        if (exponent >= std::numeric_limits<size_t>::digits)
            throw std::bad_alloc {};
        return size_t(1) << exponent;
    }

    explicit NodeTable(size_t numShardsPowerOfTwo)
        : numShards(shardCount(numShardsPowerOfTwo))
        , shards(std::make_unique<Shard[]>(numShards))
        , total(sizeof(NodeTable) + sizeof(Shard) * numShards + 2 * AllocationOverhead)
    {
        for (size_t i = 0; i < numShards; ++i)
            shards[i].table.total = &total;
    }

    // Only at a collection barrier, for reporting a skipped sweep.
    size_t nodeCount() const
    {
        size_t count = 0;
        for (size_t i = 0; i < numShards; ++i)
            count += shards[i].table.count;
        return count;
    }

    size_t getNumShards() const { return numShards; }
    size_t memoryBytes() const { return total.load(std::memory_order_relaxed); }

    Shard &getShardByShardIndex(size_t index) const { return shards[index]; }

    // A collection barrier separates all writes to the forwarding records
    // from all reads. Neither page arrays nor records change in this phase.
    void redirectChildren(const Table &table, EdgePool &pool) const
    {
        table.forEach<true>([&](Node &node) { node.redirectChildren(pool); });
    }

    template <bool Parallel>
    std::pair<Node *, bool> tryEmplaceNode(HashKey hash)
    {
        auto            &shard = shards[hash & (numShards - 1)];
        std::unique_lock lock(shard.mutex, std::defer_lock);
        if constexpr (Parallel)
            lock.lock();
        return shard.table.emplace(hash);
    }

private:
    size_t                   numShards;
    std::unique_ptr<Shard[]> shards;
    std::atomic<size_t>      total;
};

}  // namespace Search::MCTS
