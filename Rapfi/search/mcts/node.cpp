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
#include "nodetable.h"

#include <type_traits>

namespace Search::MCTS {

namespace {

    // Cumulative capacities. Clip each allocation to the actual number of moves.
    // A small private head on a narrow board fits in 40 bytes with one
    // slot, two complete priors and the next selection score.
    constexpr unsigned FirstPrefix        = EdgeArray::Windows[1];
    constexpr unsigned FullPrefix         = EdgeArray::Windows[2];
    constexpr unsigned SharedPrefix       = 6;
    constexpr unsigned SharedCapacities[] = {3, 5, 9, 16, 24, 40, 64, MAX_MOVES};
    constexpr unsigned Capacities[]       = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,  12,
                                             15, 18, 21, 24, 30, 36, 42, 48, 64, 96, 160, MAX_MOVES};
    static_assert(SharedPrefix >= SharedCapacities[0] + 3 && SharedPrefix < EdgeArray::MaskFlag);
    static_assert(FirstPrefix == 4 && FullPrefix == 6);

    unsigned packedBytes(unsigned n, bool wide, uint8_t cached)
    {
        assert(!EdgeArray::scoreOnly(cached, wide) || n);
        return 3 * n + (wide ? (n + 7) / 8 : 0) - EdgeArray::scoreOnly(cached, wide);
    }

    size_t continuationSize(unsigned first, unsigned end, bool pooled = false)
    {
        assert(first && first < end);
        return sizeof(EdgeBlock) + (end - first) * (pooled ? sizeof(Edge) : sizeof(FullEdge));
    }

    size_t
    tailBytes(unsigned count, unsigned end, bool wide, uint8_t cached, bool sharedPool = false)
    {
        unsigned stored = EdgeArray::storedCount(count, cached);
        return packedBytes(stored - EdgeArray::tailBegin(end, stored, sharedPool), wide, cached)
               + ((cached & EdgeArray::MaskFlag) ? MovePicker::policyMaskSize(wide) : 0);
    }

    size_t
    allocationSize(unsigned count, unsigned begin, unsigned end, bool wide, uint8_t cached = 0)
    {
        if (begin)
            return continuationSize(begin, end);
        return sizeof(EdgeArray) + sizeof(EdgeArray::Extra) + end * sizeof(FullEdge)
               + sizeof(EdgeArray::Counter) + tailBytes(count, end, wide, cached);
    }

    size_t pooledSize(unsigned count,
                      unsigned end,
                      bool     wide,
                      uint8_t  cached,
                      bool     shared,
                      bool     small = true)
    {
        size_t extra = shared ? sizeof(EdgeArray::Counter) : 0;
        if (shared && end != count)
            extra += sizeof(EdgeArray::Link);
        if (shared || !small)
            extra += sizeof(EdgeArray::Extra);
        return sizeof(EdgeArray) + end * sizeof(Edge) + tailBytes(count, end, wide, cached, shared)
               + extra;
    }

    constexpr size_t HeapOverhead = EdgeArrayAllocOverhead + sizeof(EdgeArray::Link);

    EdgeArray *allocateBlock(unsigned         count,
                             unsigned         end,
                             bool             wide,
                             uint8_t          cached = 0,
                             EdgePool        *pool   = nullptr,
                             bool             shared = false,
                             bool             small  = true,
                             EdgePool::Batch *batch  = nullptr)
    {
        uint8_t slot = 0;
        using Link   = EdgeArray::Link;
        void *mem    = nullptr;
        if (pool && (shared || (end < 32 && EdgeArray::windowCode(cached) < 16))) {
            size_t bytes = pooledSize(count, end, wide, cached, shared, small);
            mem          = pool->allocate(bytes, slot, shared, batch);
            if (mem && shared && count != end)
                mem = new (mem) Link() + 1;
        }
        if (!mem) {
            static_assert(sizeof(Link) % alignof(EdgeArray) == 0);
            const size_t size = allocationSize(count, 0, end, wide, cached);
            auto        *link = new (::operator new(sizeof(Link) + size)) Link();
            mem               = link + 1;
        }
        return new (mem) EdgeArray {uint16_t(count), uint16_t(end), wide, slot, cached, small};
    }

    EdgeBlock *allocateContinuation(EdgePool        &pool,
                                    unsigned         first,
                                    unsigned         end,
                                    bool             wide,
                                    EdgePool::Batch *batch = nullptr)
    {
        using Link   = EdgeBlock::Link;
        size_t  size = sizeof(Link) + continuationSize(first, end);
        uint8_t slot = 0;
        void   *mem =
            pool.allocate(sizeof(Link) + continuationSize(first, end, true), slot, true, batch);
        auto *link  = new (mem ? mem : ::operator new(size)) Link();
        auto *block = new (link + 1) EdgeBlock {first, end, wide, slot, EdgeBlock::MaskFlag, {0}};
        block->nextPolicy = 0;
        return block;
    }

    void copySlots(EdgeBlock &dst, const EdgeBlock &src)
    {
        for (unsigned i = src.begin(); i < src.end(); ++i) {
            auto &old  = src.slot(i);
            auto &edge = dst.init(i, old.getPrior());
            edge.setChild(old.getChild());
            edge.addVisits<false>(old.getVisits());
        }
    }

    unsigned char *tail(EdgeArray *head)
    {
        return const_cast<unsigned char *>(head->tailData());
    }

    unsigned char *replayMask(EdgeArray &head)
    {
        return tail(&head)
               + packedBytes(head.stored() - head.tailBegin(), head.wide, head.cached());
    }

    // Keep every prior bit. Moves fit in one byte on 15x15. Larger boards
    // use an extra bit plane. The all-ones code in either format means pass.
    static_assert(MAX_BOARD_SIZE * MAX_BOARD_SIZE < 511);
    void storeTail(EdgeArray *head, const Prior *values)
    {
        if (head->tailBegin() != head->end()) {
            head->link().setPriors(values);
            values += 2;
        }
        unsigned n        = head->stored() - head->tailBegin();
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

// A reader may still hold a copy of the inline state. Only a successful CAS
// transfers ownership of the record. Its address is stable until a collection
// barrier. A racing writer retries with the winner's complete state.
bool Edge::publish(Word &old, Node *child, uint32_t count, EdgePool *pool)
{
    auto *record = new FullEdge(unpackPrior(old));
    record->child.store(child, std::memory_order_relaxed);
    record->state.store(record->state.load(std::memory_order_relaxed) | (Word(count) << 32),
                        std::memory_order_relaxed);
    Word next = Word(uintptr_t(record)) | Indirect;
    if (!state.compare_exchange_strong(old, next, std::memory_order_acq_rel)) {
        delete record;
        return false;
    }
    // Unpublished copies are accounted for as a unit by their caller.
    if (pool)
        pool->heapBytes.fetch_add(sizeof(FullEdge) + EdgeArrayAllocOverhead,
                                  std::memory_order_relaxed);
    return true;
}

size_t Edge::dispose()
{
    Word s = state.load(std::memory_order_relaxed);
    if (!isIndirect(s))
        return 0;
    delete external(s);
    return sizeof(FullEdge) + EdgeArrayAllocOverhead;
}

void Edge::linkShared(Word s, Node *node, EdgePool *pool)
{
    for (;;) {
        if (isFull(s)) {
            fullRecord(s)->child.store(node, std::memory_order_release);
            return;
        }
        if (fits(node)) {
            if (state.compare_exchange_weak(s, withChild(s, node), std::memory_order_acq_rel))
                return;
        }
        else if (publish(s, node, lowBits(s) >> 2, pool))
            return;
    }
}

void Edge::addShared(Word s, uint32_t delta, EdgePool *pool)
{
    for (;;) {
        if (isFull(s)) {
            fullRecord(s)->state.fetch_add(Word(delta) << 32, std::memory_order_acq_rel);
            return;
        }
        unsigned count = lowBits(s) >> 2;
        if (delta <= InlineLimit - count) {
            if (state.compare_exchange_weak(s, s + delta * 4, std::memory_order_acq_rel))
                return;
        }
        else if (publish(s, relativeChild(s), count + delta, pool))
            return;
    }
}

size_t EdgeBlock::heapBytes() const
{
    if (!poolSlot)
        return allocationSize(countOrFirst, begin(), end(), wide, cached()) + HeapOverhead;
    size_t bytes = 0;
    if (poolSlot & SharedSlot) {
        const auto view = const_cast<EdgeBlock *>(this)->slots();
        for (unsigned i = view.first; i < view.end; ++i)
            if (view[i].spilled())
                bytes += sizeof(FullEdge) + EdgeArrayAllocOverhead;
    }
    return bytes;
}

// A slot number and the allocation's own shape identify its page, so the
// common case pays neither a per-head allocator header nor a next pointer.
struct alignas(EdgeArray) EdgePool::Page
{
    // Most size classes are rare on a small search graph. Allocate four
    // slots first, then use the full bitmap for subsequent pages.
    static constexpr unsigned First = 4, Slots = EdgeArray::SharedSlot - 1;
    Page                     *next, *available;
    Bin                      *bin;
    std::atomic<uint32_t>     used {0};
    uint8_t                   slots;
    bool                      evacuate = false;
    uint32_t                  full() const { return UINT32_MAX >> (32 - slots); }

    static size_t stride(size_t size) { return (size + Alignment - 1) / Alignment * Alignment; }
    static size_t bytes(size_t stride, unsigned slots) { return sizeof(Page) + slots * stride; }
    static Page  *owner(EdgeBlock &block)
    {
        assert(block.poolSlot);
        size_t size;
        if (block.begin())
            size = sizeof(EdgeBlock::Link) + continuationSize(block.begin(), block.end(), true);
        else
            size = pooledSize(block.countOrFirst,
                              block.end(),
                              block.wide,
                              block.cached(),
                              !block.isPrivate(),
                              block.small());
        auto *data = !block.hasLink()
                         ? reinterpret_cast<unsigned char *>(static_cast<EdgeArray *>(&block))
                         : reinterpret_cast<unsigned char *>(&block.link());
        return std::launder(reinterpret_cast<Page *>(data - (block.slotNumber() - 1) * stride(size)
                                                     - sizeof(Page)));
    }

    // The pool lock or a sole worker owns the free list. A page joins
    // it only on the transition from full to partially occupied.
    void giveBack(uint32_t bits)
    {
        auto before = used.load(std::memory_order_relaxed);
        assert((before & bits) == bits);
        used.store(before & ~bits, std::memory_order_relaxed);
        if (before == full() && !evacuate)
            offer();
    }

    void offer()
    {
        available      = bin->available;
        bin->available = this;
    }
};

EdgePool::Batch::~Batch()
{
    std::unique_lock lock(pool.mutex, std::defer_lock);
    for (auto &slot : slots) {
        if (!slot.bits)
            continue;
        if (!lock.owns_lock())
            lock.lock();
        slot.page->giveBack(slot.bits);
    }
}

void *EdgePool::allocate(size_t size, uint8_t &slot, bool shared, Batch *batch)
{
    static_assert(Alignment % alignof(EdgeArray) == 0);
    if (!enabled || size > MaxBytes)
        return nullptr;
    const size_t stride  = Page::stride(size);
    auto        *reserve = shared && batch ? batch->forSize(stride) : nullptr;
    assert(!batch || &batch->pool == this);
    if (reserve && reserve->bits) {
        unsigned i = lsb(reserve->bits);
        reserve->bits &= reserve->bits - 1;
        slot = (i + 1) | EdgeArray::SharedSlot;
        return reinterpret_cast<unsigned char *>(reserve->page + 1) + i * stride;
    }
    std::unique_lock lock(mutex, std::defer_lock);
    if (parallel)
        lock.lock();
    Bin  &bin  = bins[stride / Alignment - 1];
    Page *page = bin.available;
    if (!page) {
        uint8_t slots = bin.pages ? Page::Slots : Page::First;
        size_t  bytes = Page::bytes(stride, slots);
        page          = new (::operator new(bytes)) Page {bin.pages, nullptr, &bin, {0}, slots};
        bin.pages = bin.available = page;
        reserved.fetch_add(bytes + EdgeArrayAllocOverhead, std::memory_order_relaxed);
    }
    uint32_t used = page->used.load(std::memory_order_relaxed);
    unsigned i    = lsb(~used);
    assert(i < page->slots);
    used |= 1u << i;
    if (reserve && batch->allowRefill && page->slots == Page::Slots) {
        // Reserve at most seven further slots in this already charged page.
        uint32_t           available = page->full() & ~used;
        auto               rest      = available;
        constexpr unsigned BatchSize = 8;
        for (unsigned j = 1; j < BatchSize; ++j)
            rest &= rest - 1;
        reserve->page = page;
        reserve->bits = available ^ rest;
        used |= reserve->bits;
    }
    page->used.store(used, std::memory_order_relaxed);
    if (used == page->full())
        bin.available = page->available;
    slot = (i + 1) | (shared ? EdgeArray::SharedSlot : 0);
    return reinterpret_cast<unsigned char *>(page + 1) + i * stride;
}

void EdgePool::discard(EdgeBlock &block)
{
    // The publisher lost the race. Synchronize all writes to its unpublished
    // slot with the next allocator, including reuse in the same search.
    assert(!block.following());
    if (block.poolSlot) {
        std::lock_guard lock(mutex);
        release(block, true);
    }
    else
        ::operator delete(&block.link());
}

size_t EdgePool::release(EdgeBlock &block, bool exclusive)
{
    size_t freed = 0;
    if (block.poolSlot & EdgeBlock::SharedSlot) {
        const auto view = block.slots();
        for (unsigned i = view.first; i < view.end; ++i)
            freed += view[i].dispose();
    }
    Page      *page = Page::owner(block);
    const auto bit  = 1u << (block.slotNumber() - 1);
    // Multiple shards can destroy blocks in the same page during a clear.
    // A sole growing worker can immediately reuse a newly freed slot.
    if (exclusive)
        page->giveBack(bit);
    else {
        [[maybe_unused]] auto before = page->used.fetch_and(~bit, std::memory_order_relaxed);
        assert(before & bit);
    }
    return freed;
}

void EdgePool::clear()
{
    for (auto &bin : bins) {
        while (auto *page = bin.pages) {
            bin.pages = page->next;
            ::operator delete(page);
        }
        bin.available = nullptr;
    }
    reserved = 0;
    heapBytes.store(0, std::memory_order_relaxed);
}

// Between searches only. A private head has neither a link nor a
// virtual visit counter. Retain all existing shared chains unchanged.
void EdgePool::promote(NodeTable &table)
{
    for (size_t i = 0; i < table.getNumShards(); ++i)
        table.getShardByShardIndex(i).table.forEach([&](Node &node) {
            if (auto *head = node.getEdges(); head && head->isPrivate())
                node.moveHead(*this, Node::HeadMove::Promote);
        });
    compact(table);
}

void EdgePool::compact(NodeTable &table, bool redirect)
{
    if (!reserved && !redirect)
        return;
    // Reserve just enough old pages to hold the live slots. Copy only the
    // remaining blocks, using holes in those pages. No second arena is needed.
    bool move = false;
    for (auto &bin : bins) {
        if (!bin.pages)
            continue;
        // A bin has at most one short starter page. Prefer it when the
        // last few live slots would otherwise require another full page.
        // Of the full-size pages keep those with the most occupied slots.
        size_t occupancy[Page::Slots + 1] {};
        size_t live    = 0;
        Page  *starter = nullptr;
        for (auto *p = bin.pages; p; p = p->next) {
            unsigned used = popcount(p->used.load(std::memory_order_relaxed));
            live += used;
            if (p->slots == Page::Slots)
                ++occupancy[used];
            else
                starter = p;
        }

        const size_t remainder   = live % Page::Slots;
        const bool   keepStarter = starter && remainder && remainder <= Page::First;
        size_t       quota       = live / Page::Slots + (remainder && !keepStarter);
        unsigned     cutoff      = Page::Slots;
        while (cutoff && quota > occupancy[cutoff]) {
            quota -= occupancy[cutoff];
            --cutoff;
        }
        // Only pages tied at the cutoff need a quota. Rebuild the free
        // list before evacuating anything, including an empty starter.
        bin.available = nullptr;
        for (auto *p = bin.pages; p; p = p->next) {
            auto     used   = p->used.load(std::memory_order_relaxed);
            unsigned n      = popcount(used);
            bool     retain = p == starter ? keepStarter : n > cutoff || (n == cutoff && quota);
            if (retain) {
                if (p != starter && n == cutoff)
                    --quota;
                if (used != p->full())
                    p->offer();
            }
            else {
                p->evacuate = true;
                move |= used != 0;
            }
        }
        assert(!quota);
    }
    if (move || redirect)
        for (size_t i = 0; i < table.getNumShards(); ++i)
            table.getShardByShardIndex(i).table.forEach<true>([&](Node &node) {
                // During serial collection, resolve children while the head
                // is hot. Forwarding records outlive this entire pass.
                if (redirect)
                    node.redirectChildren(*this, true);
                auto *head = node.getEdges();
                if (!move || !head)
                    return;
                if (head->poolSlot && Page::owner(*head)->evacuate) {
                    node.moveHead(*this, Node::HeadMove::Relocate);
                    head = node.getEdges();
                }
                // A chain may mix heap blocks with pooled blocks. Each
                // continuation has exactly one predecessor to repair.
                EdgeBlock *prev = head;
                while (auto *old = prev->following()) {
                    if (old->poolSlot && Page::owner(*old)->evacuate) {
                        auto *block =
                            allocateContinuation(*this, old->begin(), old->end(), old->wide);
                        assert(block->poolSlot);
                        copySlots(*block, *old);
                        block->nextPolicy = old->nextPolicy;
                        block->link().store(old->following());
                        prev->link().store(block);
                        size_t newBytes = block->heapBytes(), oldBytes = release(*old, true);
                        if (newBytes != oldBytes)
                            heapBytes.fetch_add(newBytes - oldBytes, std::memory_order_relaxed);
                        prev = block;
                    }
                    else
                        prev = old;
                }
            });

    for (auto &bin : bins) {
        const size_t stride = (&bin - bins + 1) * Alignment;
        auto       **link   = &bin.pages;
        while (auto *page = *link) {
            if (page->evacuate) {
                assert(!page->used.load(std::memory_order_relaxed));
                *link = page->next;
                reserved -= Page::bytes(stride, page->slots) + EdgeArrayAllocOverhead;
                ::operator delete(page);
            }
            else
                link = &page->next;
        }
    }
}

// Copy into an unpublished head. Both the displacement and visit count
// must fit every slot. A different page can change the available range.
static EdgeArray *copyPrefix(EdgeArray &old,
                             unsigned   n,
                             unsigned   end,
                             uint8_t    cached,
                             EdgePool  *pool,
                             bool       shared,
                             bool       fullStats = false)
{
    for (;;) {
        auto *head = allocateBlock(old.numEdges(),
                                   end,
                                   old.wide,
                                   cached,
                                   pool,
                                   shared,
                                   old.small() && !fullStats);
        // A promoted head may still have shared continuations. Walk each
        // source block once, including when merging a chain for one worker.
        EdgeBlock *block  = &old;
        auto       source = block->slots();
        unsigned   i      = 0;
        if (old.isPrivate() && head->isPrivate()) {
            auto dest = head->slots();
            assert(n <= source.end);
            while (i < n && source[i].copyPrivate(dest.storage(i)))
                ++i;
        }
        else {
            for (; i < n; ++i) {
                if (i == source.end) {
                    block = block->following();
                    assert(block);
                    source = block->slots();
                }
                auto &src    = source[i];
                auto &dst    = head->init(i, src.getPrior());
                auto *child  = src.getChild();
                auto  visits = src.getVisits();
                if (head->isPrivate() && (!dst.canLink(child) || visits > Edge::MaxVisits))
                    break;
                dst.setChild(child);
                dst.addVisits<false>(visits);
            }
        }
        if (i == n)
            return head;
        head->destroy(true);
        shared = true;
    }
}

void Node::moveHead(EdgePool &pool, HeadMove mode)
{
    const bool sweep   = mode == HeadMove::Sweep;
    const bool promote = sweep || mode == HeadMove::Promote;
    EdgeArray *old     = getEdges();
    assert(old->poolSlot && !old->begin());
    auto *head = copyPrefix(*old,
                            old->end(),
                            old->end(),
                            old->cached(),
                            sweep ? nullptr : &pool,
                            promote || !old->isPrivate(),
                            mode == HeadMove::ExpandStats);
    head->copyStats(*old);
    // A promotion can move priors into the link, and a heap fallback
    // can move them back into the ordinary packed tail.
    const bool sameLayout = old->tailBegin() == head->tailBegin();
    if (!sameLayout) {
        Prior values[MAX_MOVES];
        for (unsigned i = old->end(); i < old->stored(); ++i)
            values[i - old->end()] = old->prior(i);
        storeTail(head, values);
        if (old->cached() & EdgeArray::MaskFlag)
            std::memcpy(replayMask(*head), replayMask(*old), MovePicker::policyMaskSize(old->wide));
    }
    else {
        std::memcpy(tail(head),
                    tail(old),
                    tailBytes(old->numEdges(),
                              old->end(),
                              old->wide,
                              old->cached(),
                              old->poolSlot & EdgeBlock::SharedSlot));
    }
    if (old->hasLink() && (sameLayout || old->following()))
        head->link().take(old->link());
    // Only the head changes ownership. Its continuation chain is unchanged.
    size_t newBytes = head->heapBytes();
    edges.store(address(head), std::memory_order_relaxed);
    size_t oldBytes = old->destroy(!sweep);
    if (newBytes != oldBytes)
        pool.heapBytes.fetch_add(newBytes - oldBytes, std::memory_order_relaxed);
}

// The caller is the only worker and has not descended through this edge.
// No ancestor can refer to the same head.
Edge &Node::widen(Edge &edge, EdgePool &pool)
{
    assert(edge.compact());
    unsigned index = (uintptr_t(&edge) - uintptr_t(getEdges()->firstSlot())) / sizeof(Edge);
    moveHead(pool, HeadMove::Promote);
    return getEdges()->slot(index);
}

void Node::redirectChildren(EdgePool &pool, bool exclusive)
{
    for (EdgeBlock *b = getEdges(); b; b = b->following()) {
        auto view = b->slots();
        for (unsigned i = view.first; i < view.end; ++i) {
            Edge &edge = view[i];
            if (Node *child = edge.getChild()) {
                Node *moved = child->resolve();
                if (child == moved)
                    continue;
                if (edge.canLink(moved))
                    edge.setChild(moved, &pool);
                else {
                    // Only the serial collector has rebuilt the free lists
                    // and can return the private slot immediately.
                    moveHead(pool, exclusive ? HeadMove::Promote : HeadMove::Sweep);
                    b    = getEdges();
                    view = b->slots();
                    view[i].setChild(moved, &pool);
                }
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
    if (index < tailBegin())
        return link().prior(index, end());
    unsigned    n        = stored() - tailBegin();
    unsigned    i        = index - tailBegin();
    const auto *policies = tailData();
    const auto *moves    = policies + 2 * n;
    Prior       p;
    std::memcpy(&p.policy, policies + 2 * i, 2);
    if (scoreOnly(index)) {
        // A materialized edge still has the complete move. During
        // exclusive growth only the policy of the frontier is copied.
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

size_t EdgeArray::footprint() const
{
    size_t bytes = 0;
    // The pool already charges complete pages, including empty slots.
    for (const EdgeBlock *b = this; b; b = b->following())
        bytes += b->heapBytes();
    return bytes;
}

size_t EdgeArray::destroy(bool exclusive)
{
    size_t freed = 0;
    static_assert(std::is_trivially_destructible_v<FullEdge>
                  && std::is_trivially_destructible_v<EdgeArray>);
    for (EdgeBlock *b = this; b;) {
        auto *nextBlock = b->following();
        if (b->poolSlot)
            freed += EdgePool::release(*b, exclusive);
        else {
            freed += b->heapBytes();
            ::operator delete(&b->link());
        }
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
EdgeBlock *EdgeArray::extend(EdgeBlock       &last,
                             EdgePool        &pool,
                             const Board     *replay,
                             bool             all,
                             EdgePool::Batch *batch)
{
    assert(begin() == 0 && last.end() < numEdges());
    unsigned limit = all ? numEdges()
                         : nextCapacity(last.end(),
                                        cached() && !replay ? stored() - 1 : numEdges(),
                                        SharedCapacities);
    // Even a promoted private head can start between capacity steps.
    limit       = std::max(limit, tailBegin());
    auto *block = allocateContinuation(pool, last.end(), limit, wide, batch);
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

    if (auto *winner = last.link().publish(block)) {
        pool.discard(*block);
        return winner;
    }
    if (!block->poolSlot)
        pool.heapBytes.fetch_add(block->heapBytes(), std::memory_order_relaxed);
    return block;
}

// Only a sole worker may move existing edges. A playout strictly adds stones,
// so no ancestor has cached a slot in this node. Root slots are always fully
// materialized before workers start, including after root promotion.
Edge &Node::growExclusive(unsigned index, EdgePool &pool, const Board *board)
{
    EdgeArray *old   = getEdges();
    unsigned   count = old->numEdges();
    assert(index < count && !old->find(index));
    uint8_t cached = old->cached();
    Prior   candidates[MAX_MOVES];
    if (board) {
        // Keep the next frontier packed as well. Do not materialize hundreds
        // of slots the first time a prefix is exhausted.
        ScoredMove moves[MAX_MOVES];
        unsigned   prefix = nextCapacity(index + 1, count, EdgeArray::Windows);
        cached            = prefix < count ? prefix | (cached & EdgeArray::MaskFlag) : 0;
        replayTail(*board, *old, moves, prefix);
        for (unsigned i = index; i < EdgeArray::storedCount(count, cached); ++i)
            candidates[i] = Prior(moves[i].pos, moves[i].policy);
    }
    else
        for (unsigned i = index; i < old->stored(); ++i)
            candidates[i] = old->prior(i);

    unsigned end =
        nextCapacity(index, cached ? EdgeArray::storedCount(count, cached) - 1 : count, Capacities);
    // With six cached candidates both three and four active slots fit
    // the same size class. Skip a copy on the next growth.
    if (old->isPrivate() && cached == FullPrefix && end == 3)
        end = 4;
    auto *head = copyPrefix(*old, index, end, cached, &pool, !old->isPrivate());
    for (unsigned i = index; i < end; ++i)
        head->init(i, candidates[i]);
    if (end < head->stored())
        storeTail(head, candidates + end);
    if (cached & EdgeArray::MaskFlag)
        std::memcpy(replayMask(*head), replayMask(*old), MovePicker::policyMaskSize(old->wide));
    head->copyStats(*old);
    edges.store(address(head), std::memory_order_release);
    size_t released = old->destroy(true);
    if (released || !head->isPrivate())
        pool.heapBytes.fetch_add(head->footprint() - released, std::memory_order_relaxed);
    return head->slot(index);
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

bool Node::createEdges(MovePicker      &movePicker,
                       EdgePool        &pool,
                       bool             root,
                       const Board     &board,
                       EdgePool::Batch *batch)
{
    const bool     parallel = pool.parallel;
    const bool     wide     = board.size() > 15;
    const bool     saveMask = board.stateInfo().expandedCandidates;
    const unsigned prefix = parallel ? SharedPrefix : (wide || saveMask ? FullPrefix : FirstPrefix);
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

    unsigned end = root ? count : std::min(count, parallel ? SharedCapacities[0] : Capacities[0]);
    auto *head =
        allocateBlock(count, end, wide, cached, root ? nullptr : &pool, parallel, true, batch);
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
            if (!head->poolSlot)
                pool.heapBytes.fetch_add(head->heapBytes(), std::memory_order_relaxed);
            return false;
        }
    }
    pool.discard(*head);
    return !(state & Expanded);
}

size_t Node::trimExpansion()
{
    assert((edges.load(std::memory_order_relaxed) & Mark) && !getVirtualVisits());
    const ValueBound proof = getBound();
    auto            *head  = getEdges();
    if (!head || isTerminal() || proof.lower != -VALUE_INFINITE || proof.upper != VALUE_INFINITE)
        return 0;

    // With the outgoing visits gone the only remaining sample is the
    // original NN evaluation. Keep the mark until the sweep observes it.
    setNonTerminal(head->utility, head->drawRate);
    return head->destroy();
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
void Node::updateStats(EdgePool &pool, uint32_t completed)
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

    // All slot references have been consumed. A sole worker can now
    // upgrade the head without invalidating a caller's in-flight edge.
    if constexpr (!Parallel) {
        if (edgeArray->small()) {
            uint32_t n = edgeArray->tag + completed;
            if (EdgeArray::fits(n, maxBound)) {
                edgeArray->tag = n;
                return;
            }
            moveHead(pool, HeadMove::ExpandStats);
            edgeArray = getEdges();
        }
    }
    auto &stats = edgeArray->extra();
    if (stats.bound.load(std::memory_order_relaxed).lower != VALUE_NONE)
        stats.bound.store(maxBound, std::memory_order_relaxed);
    if constexpr (Parallel)
        stats.visits.fetch_add(completed, std::memory_order_acq_rel);
    else
        stats.visits.store(stats.visits.load(std::memory_order_relaxed) + completed,
                           std::memory_order_relaxed);
}
template void Node::updateStats<false>(EdgePool &, uint32_t);
template void Node::updateStats<true>(EdgePool &, uint32_t);

}  // namespace Search::MCTS
