/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2022  Rapfi developers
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

#include "dbarena.h"

#include "../core/platform.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <limits>
#if defined(USE_AVX2)
    #include <simde/x86/avx2.h>
#elif defined(USE_SSE) || defined(USE_NEON) || defined(USE_WASM_SIMD)
    #include <simde/x86/sse2.h>
#endif

namespace {

/// Longest common prefix of a[0..n) and b[0..n), with bounded SIMD loads.
inline uint32_t lcpBytes(const uint8_t *a, const uint8_t *b, uint32_t n)
{
    uint32_t i = 0;
#if defined(USE_AVX2)
    while (i + 32 <= n) {
        auto x = simde_mm256_loadu_si256(a + i);
        auto y = simde_mm256_loadu_si256(b + i);
        uint32_t mismatch = ~(uint32_t)simde_mm256_movemask_epi8(simde_mm256_cmpeq_epi8(x, y));
        if (mismatch)
            return i + (uint32_t)lsb(mismatch);
        i += 32;
    }
#endif
#if defined(USE_AVX2) || defined(USE_SSE) || defined(USE_NEON) || defined(USE_WASM_SIMD)
    while (i + 16 <= n) {
        auto x = simde_mm_loadu_si128(a + i);
        auto y = simde_mm_loadu_si128(b + i);
        uint32_t mismatch = (uint32_t)simde_mm_movemask_epi8(simde_mm_cmpeq_epi8(x, y)) ^ 0xFFFFu;
        if (mismatch)
            return i + (uint32_t)lsb(mismatch);
        i += 16;
    }
#endif
    while (i + 8 <= n) {
        uint64_t x, y;
        std::memcpy(&x, a + i, 8);
        std::memcpy(&y, b + i, 8);
        if (x != y)
            return i + (uint32_t)(lsb(x ^ y) >> 3);
        i += 8;
    }
    while (i < n && a[i] == b[i])
        i++;
    return i;
}

/// Compare a vs b over n bytes; returns (lcp, sign) with sign in {-1,0,1}.
inline std::pair<uint32_t, int> cmpWithLcp(const uint8_t *a, const uint8_t *b, uint32_t n)
{
    uint32_t k = lcpBytes(a, b, n);
    if (k == n)
        return {n, 0};
    return {k, a[k] < b[k] ? -1 : 1};
}

/// Decode a LEB128 varint of at most two bytes (shared prefix lengths fit).
inline uint32_t decodeVarint(const uint8_t *&p)
{
    uint32_t v = *p++;
    if (v & 0x80)
        v = (v & 0x7F) | ((uint32_t)*p++ << 7);
    return v;
}

/// Decode the big-endian black count at the start of an ordered key suffix.
inline uint16_t decodeBlackCount(const uint8_t *suffix)
{
    return (uint16_t)((uint16_t)suffix[0] << 8 | suffix[1]);
}

}  // namespace

namespace Database {

// ------------------------------------------------------------ ByteArena

uint8_t *ByteArena::alloc(size_t n, uint64_t &offset)
{
    if (chunks.empty() || used + n > chunks.back().capacity) {
        size_t capacity = std::max(nextChunkSize, n);
        // Allocated bytes are initialized by the caller before they are exposed.
        chunks.push_back(Chunk {std::unique_ptr<uint8_t[]>(new uint8_t[capacity]), capacity});
        used = 0;
        if (nextChunkSize < MaxChunkSize)
            nextChunkSize = std::min(nextChunkSize * 2, MaxChunkSize);
    }
    offset     = ((uint64_t)(chunks.size() - 1) << OffsetShift) | (uint64_t)used;
    uint8_t *p = chunks.back().data.get() + used;
    used += n;
    return p;
}

// ------------------------------------------------------------ DBArena

bool DBArena::canJoin(size_t additionalLeaves) const noexcept
{
    return sealed && numEntries != 0 && additionalLeaves != 0
           && additionalLeaves <= MaxLeaves - leafCount();
}

std::shared_ptr<const DBArena> DBArena::concatenate(std::shared_ptr<const DBArena> left,
                                                  std::shared_ptr<const DBArena> right)
{
    if (!left || !right || !right->sealed || !right->numEntries
        || !left->canJoin(right->leafCount()))
        return nullptr;

    const uint64_t maxEntries =
        std::min<uint64_t>(std::numeric_limits<size_t>::max(), std::numeric_limits<int64_t>::max());
    if (right->numEntries > maxEntries || left->numEntries > maxEntries - right->numEntries)
        return nullptr;

    Iterator last, first;
    last.seekIndex(*left, left->numEntries - 1);
    first.seekFirst(*right);
    if (databaseKeyCompare(last.keyView(), first.keyView()) >= 0)
        return nullptr;

    auto result = std::make_shared<DBArena>();
    result->leaves.reserve(left->leafCount() + right->leafCount());
    auto append = [&](const std::shared_ptr<const DBArena> &source) {
        if (source->leaves.empty()) {
            Iterator it;
            it.seekFirst(*source);
            result->leaves.push_back(
                Leaf {source, 0, source->numEntries, result->numEntries, DBKey(it.keyView())});
            result->numEntries += source->numEntries;
        }
        else {
            for (const Leaf &leaf : source->leaves) {
                result->leaves.push_back(
                    Leaf {leaf.owner, leaf.begin, leaf.end, result->numEntries, leaf.firstKey});
                result->numEntries += leaf.end - leaf.begin;
            }
        }
    };
    append(left);
    append(right);
    return result;
}

std::shared_ptr<const DBArena> DBArena::composeRanges(const std::vector<Range> &ranges)
{
    if (ranges.empty())
        return nullptr;

    const uint64_t maxEntries =
        std::min<uint64_t>(std::numeric_limits<size_t>::max(), std::numeric_limits<int64_t>::max());
    auto result = std::make_shared<DBArena>();
    result->leaves.reserve(MaxLeaves);
    std::array<const DBArena *, MaxLeaves> owners;
    std::array<uint64_t, MaxLeaves>        covered;
    size_t                               numOwners = 0;
    DBKey                                previousLast;

    auto append = [&](const std::shared_ptr<const DBArena> &owner, uint64_t begin, uint64_t end) {
        if (!owner || !owner->sealed || !owner->leaves.empty() || owner->groups.empty() || begin >= end
            || end > owner->numEntries)
            return false;
        const uint64_t count = end - begin;
        if (count > maxEntries || result->numEntries > maxEntries - count)
            return false;
        const bool coalesce = !result->leaves.empty() && result->leaves.back().owner == owner
                              && result->leaves.back().end == begin;
        if (!coalesce && result->leaves.size() == MaxLeaves)
            return false;

        size_t oi = 0;
        while (oi < numOwners && owners[oi] != owner.get())
            ++oi;
        if (oi == numOwners) {
            owners[oi]  = owner.get();
            covered[oi] = 0;
            ++numOwners;
        }
        // Complete physical coverage prevents a small range from pinning an
        // otherwise obsolete owner. Key order also fixes each owner's order.
        if (begin != covered[oi])
            return false;
        covered[oi] = end;

        Iterator first, last;
        first.seekIndex(*owner, begin);
        last.seekIndex(*owner, end - 1);
        if (!result->leaves.empty()
            && databaseKeyCompare(previousLast, first.keyView()) >= 0)
            return false;
        if (coalesce)
            result->leaves.back().end = end;
        else
            result->leaves.push_back(
                Leaf {owner, begin, end, result->numEntries, DBKey(first.keyView())});
        previousLast = DBKey(last.keyView());
        result->numEntries += count;
        return true;
    };

    for (const Range &range : ranges) {
        if (!range.owner || !range.owner->sealed || range.begin >= range.end
            || range.end > range.owner->numEntries)
            return nullptr;
        if (range.owner->leaves.empty()) {
            if (!append(range.owner, range.begin, range.end))
                return nullptr;
        }
        else {
            for (const Leaf &leaf : range.owner->leaves) {
                const uint64_t begin = std::max(range.begin, leaf.entryBase);
                const uint64_t end =
                    std::min(range.end, leaf.entryBase + (leaf.end - leaf.begin));
                if (begin < end
                    && !append(leaf.owner,
                               leaf.begin + (begin - leaf.entryBase),
                               leaf.begin + (end - leaf.entryBase)))
                    return nullptr;
                if (range.end <= leaf.entryBase + (leaf.end - leaf.begin))
                    break;
            }
        }
    }
    for (size_t oi = 0; oi < numOwners; ++oi)
        if (covered[oi] != owners[oi]->numEntries)
            return nullptr;
    if (result->leaves.size() == 1) {
        const Leaf &leaf = result->leaves.front();
        if (leaf.begin == 0 && leaf.end == leaf.owner->numEntries)
            return leaf.owner;
    }
    return result;
}

size_t DBArena::leafForKey(const DBKey &key) const noexcept
{
    size_t lo = 0, hi = leaves.size();
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (databaseKeyCompare(leaves[mid].firstKey, key) <= 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo ? lo - 1 : 0;
}

size_t DBArena::leafForIndex(uint64_t index) const noexcept
{
    size_t lo = 0, hi = leaves.size();
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (leaves[mid].entryBase <= index)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo - 1;
}

DBArena::Query DBArena::makeQuery(const DBKey &key, uint8_t *streamBuf)
{
    Query q;
    q.rwh[0]     = (uint8_t)key.rule;
    q.rwh[1]     = (uint8_t)key.boardWidth;
    q.rwh[2]     = (uint8_t)key.boardHeight;
    q.stoneBytes = (uint16_t)(2 * key.numStones());
    std::memcpy(streamBuf, key.stones, q.stoneBytes);
    streamBuf[q.stoneBytes]                      = (uint8_t)(key.numBlackStones >> 8);
    streamBuf[q.stoneBytes + 1]                  = (uint8_t)key.numBlackStones;
    streamBuf[q.stoneBytes + KeySuffixBytes - 1] = (uint8_t)key.sideToMove;
    q.stream                                    = streamBuf;
    return q;
}

int64_t DBArena::find(const DBKey &key) const noexcept
{
    if (!leaves.empty()) {
        const Leaf &leaf  = leaves[leafForKey(key)];
        int64_t     index = leaf.owner->find(key);
        return index < 0 || (uint64_t)index < leaf.begin || (uint64_t)index >= leaf.end
                   ? -1
                   : (int64_t)(leaf.entryBase + ((uint64_t)index - leaf.begin));
    }

    if (groups.empty())
        return -1;

    uint8_t streamBuf[sizeof(Iterator::keyBuf)];
    Query   q = makeQuery(key, streamBuf);

    // 1. Binary search the group directory on (rule, w, h, stone byte count).
    size_t       lo = 0, hi = groups.size();
    const Group *g = nullptr;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int    c   = compareGroupKey(groups[mid], q);
        if (c < 0)
            lo = mid + 1;
        else if (c > 0)
            hi = mid;
        else {
            g = &groups[mid];
            break;
        }
    }
    if (!g)
        return -1;

    // 2. Binary search restarts for the last block whose first key <= query.
    const uint32_t keyLen = (uint32_t)g->stoneBytes + KeySuffixBytes;
    uint32_t       rlo = g->restartBegin, rhi = g->restartEnd;
    while (rlo < rhi) {
        uint32_t mid = rlo + (rhi - rlo) / 2;
        if (std::memcmp(keyArena.at(restarts[mid]), q.stream, keyLen) <= 0)
            rlo = mid + 1;
        else
            rhi = mid;
    }
    if (rlo == g->restartBegin)
        return -1;  // query precedes the group's first key
    uint32_t block    = rlo - 1;
    uint64_t blockOrd = block - g->restartBegin;
    uint64_t base     = g->entryBase + blockOrd * RestartInterval;
    uint32_t inBlock =
        (uint32_t)std::min<uint64_t>(RestartInterval, g->count - blockOrd * RestartInterval);

    // 3. Linear block decode with lcp skipping: while the decoded key still
    //    diverges below the query's matched prefix it must order before the
    //    query, so its suffix bytes never need comparing.
    uint8_t        cur[sizeof(Iterator::keyBuf)];
    const uint8_t *p = keyArena.at(restarts[block]);
    std::memcpy(cur, p, keyLen);
    p += keyLen;
    auto [l, c] = cmpWithLcp(cur, q.stream, keyLen);
    if (c == 0)
        return (int64_t)base;
    if (c > 0)
        return -1;
    uint32_t qlcp = l;
    for (uint32_t j = 1; j < inBlock; j++) {
        uint32_t shared = decodeVarint(p);
        uint32_t suffix = keyLen - shared;
        if (shared < qlcp)  // diverges above the query's match point: key > query
            return -1;
        std::memcpy(cur + shared, p, suffix);
        p += suffix;
        if (shared > qlcp)
            continue;  // still < query, no byte comparison needed
        auto [l2, c2] = cmpWithLcp(cur + qlcp, q.stream + qlcp, keyLen - qlcp);
        if (c2 == 0)
            return (int64_t)(base + j);
        if (c2 > 0)
            return -1;
        qlcp += l2;
    }
    return -1;
}

void DBArena::readRecord(uint64_t entryIdx, DBRecord &record, bool withText) const noexcept
{
    assert(entryIdx < numEntries);
    if (!leaves.empty()) {
        const Leaf &leaf = leaves[leafForIndex(entryIdx)];
        leaf.owner->readRecord(leaf.begin + (entryIdx - leaf.entryBase), record, withText);
        return;
    }

    const uint8_t *row = &records[entryIdx * RecordStride];
    record.label       = (DBLabel)(int8_t)row[0];
    int16_t v;
    std::memcpy(&v, row + 1, sizeof(v));
    record.value = v;
    std::memcpy(&v, row + 3, sizeof(v));
    record.depthbound = v;
    if (withText) {
        if (row[5] & TextFlag) {
            if (const std::string *text = findText(entryIdx))
                record.text = *text;
            else
                record.text.clear();
        }
        else
            record.text.clear();
    }
}

const std::string *DBArena::findText(uint64_t entryIdx) const noexcept
{
    auto it = std::lower_bound(texts.begin(),
                               texts.end(),
                               entryIdx,
                               [](const auto &pair, uint64_t idx) { return pair.first < idx; });
    if (it != texts.end() && it->first == entryIdx)
        return &it->second;
    return nullptr;
}

// ------------------------------------------------------------ Iterator

void DBArena::Iterator::selectLeaf(size_t li)
{
    leafIdx = li;
    if (li >= composition->leaves.size()) {
        arena      = nullptr;
        groupIdx   = 0;
        entryIdx   = 0;
        entryBase  = composition->numEntries;
        entryBegin = entryEnd = 0;
        return;
    }
    const Leaf &leaf = composition->leaves[li];
    arena            = leaf.owner.get();
    entryBase        = leaf.entryBase;
    entryBegin       = leaf.begin;
    entryEnd         = leaf.end;
}

void DBArena::Iterator::positionAtGroupStart(size_t gi)
{
    groupIdx = gi;
    if (gi >= arena->groups.size()) {
        entryIdx = arena->numEntries;
        return;
    }
    const Group &g = arena->groups[gi];
    entryIdx       = g.entryBase;
    idxInGroup     = 0;
    encPtr         = arena->keyArena.at(arena->restarts[g.restartBegin]);
    decodeRestartKey();
}

void DBArena::Iterator::decodeRestartKey()
{
    const uint32_t keyLen = (uint32_t)arena->groups[groupIdx].stoneBytes + KeySuffixBytes;
    std::memcpy(keyBuf, encPtr, keyLen);
    encPtr += keyLen;
}

void DBArena::Iterator::decodeNextKey()
{
    const uint32_t keyLen = (uint32_t)arena->groups[groupIdx].stoneBytes + KeySuffixBytes;
    uint32_t       shared = decodeVarint(encPtr);
    uint32_t       suffix = keyLen - shared;
    std::memcpy(keyBuf + shared, encPtr, suffix);
    encPtr += suffix;
}

void DBArena::Iterator::seekFirst(const DBArena &a)
{
    resetRange(a);
    if (composition) {
        selectLeaf(0);
        seekLeafIndex(entryBegin);
    }
    else {
        arena = &a;
        positionAtGroupStart(0);
    }
}

void DBArena::Iterator::seekIndex(const DBArena &a, uint64_t index)
{
    resetRange(a);
    if (composition) {
        if (index >= a.numEntries) {
            selectLeaf(a.leaves.size());
            return;
        }
        selectLeaf(a.leafForIndex(index));
        index = entryBegin + (index - entryBase);
    }
    else
        arena = &a;
    seekLeafIndex(index);
}

void DBArena::Iterator::seekLeafIndex(uint64_t index)
{
    const DBArena &a = *arena;
    if (index >= a.numEntries) {
        groupIdx = a.groups.size();
        entryIdx = a.numEntries;
        return;
    }

    // Last group whose first entry does not exceed the requested index.
    size_t lo = 0, hi = a.groups.size();
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (a.groups[mid].entryBase <= index)
            lo = mid + 1;
        else
            hi = mid;
    }
    groupIdx       = lo - 1;
    const Group &g = a.groups[groupIdx];
    idxInGroup     = (index - g.entryBase) / RestartInterval * RestartInterval;
    entryIdx       = g.entryBase + idxInGroup;
    encPtr         = a.keyArena.at(a.restarts[g.restartBegin + idxInGroup / RestartInterval]);
    decodeRestartKey();
    while (entryIdx < index)
        nextInLeaf();
}

void DBArena::Iterator::next()
{
    nextInLeaf();
    if (composition && !valid()) {
        selectLeaf(leafIdx + 1);
        if (arena)
            seekLeafIndex(entryBegin);
    }
}

FORCE_INLINE void DBArena::Iterator::nextInLeaf()
{
    const Group &g = arena->groups[groupIdx];
    idxInGroup++;
    entryIdx++;
    if (idxInGroup >= g.count)
        positionAtGroupStart(groupIdx + 1);
    else if (idxInGroup % RestartInterval == 0) {
        encPtr = arena->keyArena.at(
            arena->restarts[g.restartBegin + (uint32_t)(idxInGroup / RestartInterval)]);
        decodeRestartKey();
    }
    else
        decodeNextKey();
}

void DBArena::Iterator::seekLowerBound(const DBArena &a, const DBKey &key)
{
    resetRange(a);
    if (composition)
        selectLeaf(a.leafForKey(key));
    else
        arena = &a;
    seekLeafLowerBound(key);
    if (composition && entryIdx < entryBegin)
        seekLeafIndex(entryBegin);
    if (composition && !valid()) {
        selectLeaf(leafIdx + 1);
        if (arena)
            seekLeafIndex(entryBegin);
    }
}

void DBArena::Iterator::seekLeafLowerBound(const DBKey &key)
{
    const DBArena &a = *arena;
    if (a.groups.empty()) {
        groupIdx = 0;
        entryIdx = a.numEntries;
        return;
    }

    uint8_t streamBuf[sizeof(keyBuf)];
    Query   q = makeQuery(key, streamBuf);

    // First group with (rule, w, h, count) >= query
    size_t lo = 0, hi = a.groups.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (compareGroupKey(a.groups[mid], q) < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo >= a.groups.size()) {
        groupIdx = lo;  // end
        entryIdx = a.numEntries;
        return;
    }
    if (compareGroupKey(a.groups[lo], q) > 0) {
        positionAtGroupStart(lo);
        return;
    }

    // Exact group: find the last restart block whose first key <= query, then
    // decode forward to the first entry >= query.
    const Group   &g      = a.groups[lo];
    const uint32_t keyLen = (uint32_t)g.stoneBytes + KeySuffixBytes;
    uint32_t       rlo = g.restartBegin, rhi = g.restartEnd;
    while (rlo < rhi) {
        uint32_t mid = rlo + (rhi - rlo) / 2;
        if (std::memcmp(a.keyArena.at(a.restarts[mid]), q.stream, keyLen) <= 0)
            rlo = mid + 1;
        else
            rhi = mid;
    }
    if (rlo == g.restartBegin) {
        positionAtGroupStart(lo);  // query precedes the group's first key
        return;
    }
    uint32_t block = rlo - 1;
    groupIdx       = lo;
    idxInGroup     = (uint64_t)(block - g.restartBegin) * RestartInterval;
    entryIdx       = g.entryBase + idxInGroup;
    encPtr         = a.keyArena.at(a.restarts[block]);
    decodeRestartKey();

    while (valid() && groupIdx == lo && std::memcmp(keyBuf, q.stream, keyLen) < 0)
        nextInLeaf();
}

void DBArena::Iterator::seekUpperBound(const DBArena &a, const DBKey &key)
{
    seekLowerBound(a, key);
    if (!valid())
        return;
    // Advance once when positioned exactly on the key.
    uint8_t streamBuf[sizeof(keyBuf)];
    Query   q = makeQuery(key, streamBuf);
    const Group &g = arena->groups[groupIdx];
    if (compareGroupKey(g, q) == 0
        && std::memcmp(keyBuf, q.stream, (size_t)g.stoneBytes + KeySuffixBytes) == 0)
        next();
}

DBKeyView DBArena::Iterator::keyView() const
{
    const Group &g  = arena->groups[groupIdx];
    uint16_t     nb = decodeBlackCount(keyBuf + g.stoneBytes);
    uint16_t     n  = g.stoneBytes / 2;
    assert(nb <= n);
    return DBKeyView {(Rule)g.rwh[0],
                      (int8_t)g.rwh[1],
                      (int8_t)g.rwh[2],
                      (Color)keyBuf[g.stoneBytes + KeySuffixBytes - 1],
                      nb,
                      (uint16_t)(n - nb),
                      reinterpret_cast<const StonePos *>(keyBuf)};
}

DBArenaEntry DBArena::Iterator::entryView() const noexcept
{
    DBKeyView      key = keyView();
    const uint8_t *row = &arena->records[entryIdx * RecordStride];
    DBValue        value;
    DBDepthBound   depthbound;
    std::memcpy(&value, row + 1, sizeof(value));
    std::memcpy(&depthbound, row + 3, sizeof(depthbound));
    const std::string *text = row[5] & TextFlag ? arena->findText(entryIdx) : nullptr;
    return DBArenaEntry {key.rule,
                          key.boardWidth,
                          key.boardHeight,
                          key.sideToMove,
                          key.numBlackStones,
                          key.numWhiteStones,
                          key.stones,
                          (DBLabel)(int8_t)row[0],
                          value,
                          depthbound,
                          text ? text->data() : nullptr,
                          text ? (uint32_t)text->size() : 0};
}

// ------------------------------------------------------------ DBArenaBuilder

DBArenaBuilder::DBArenaBuilder(DBArena &arena) : arena(arena)
{
    assert(arena.numEntries == 0 && arena.groups.empty() && arena.leaves.empty() && arena.sealed);
    arena.sealed = false;
    blockBuf.reserve((size_t)DBArena::RestartInterval * 64);
}

void DBArenaBuilder::reserve(size_t expectedEntries)
{
    arena.records.reserve(expectedEntries * DBArena::RecordStride);
    arena.restarts.reserve(expectedEntries / DBArena::RestartInterval + 16);
}

void DBArenaBuilder::flushBlock()
{
    if (blockBuf.empty())
        return;
    uint64_t offset;
    uint8_t *p = arena.keyArena.alloc(blockBuf.size(), offset);
    std::memcpy(p, blockBuf.data(), blockBuf.size());
    arena.restarts.push_back(offset);
    blockBuf.clear();
    blockEntries = 0;
}

void DBArenaBuilder::closeGroup()
{
    if (!haveGroup)
        return;
    flushBlock();
    DBArena::Group &g = arena.groups.back();
    g.count           = arena.numEntries - g.entryBase;
    g.restartEnd      = (uint32_t)arena.restarts.size();
}

bool DBArenaBuilder::add(const DBArenaEntry &entry)
{
    assert(!arena.sealed);
    const uint8_t  rwh[3]     = {(uint8_t)entry.rule,
                                 (uint8_t)entry.boardWidth,
                                 (uint8_t)entry.boardHeight};
    const uint32_t numStones  = (uint32_t)entry.numBlackStones + entry.numWhiteStones;
    const uint16_t stoneBytes = (uint16_t)(2 * numStones);
    const uint8_t *stones     = reinterpret_cast<const uint8_t *>(entry.stones);

    const uint8_t keySuffix[DBArena::KeySuffixBytes] = {
        (uint8_t)(entry.numBlackStones >> 8),
        (uint8_t)entry.numBlackStones,
        (uint8_t)entry.sideToMove};
    uint32_t shared = 0;

    // Enforce ascending order against the previous key; equal keys are
    // deduplicated with first-occurrence-wins semantics.
    if (haveGroup) {
        int c = std::memcmp(rwh, curRwh, 3);
        if (c == 0)
            c = (int)stoneBytes - (int)curStoneBytes;
        if (c < 0)
            return false;
        if (c == 0) {
            auto [lcp, sc] = cmpWithLcp(stones, prevKey, stoneBytes);
            shared         = lcp;
            if (sc == 0) {
                auto [suffixLcp, suffixCmp] =
                    cmpWithLcp(keySuffix, prevKey + stoneBytes, sizeof(keySuffix));
                shared += suffixLcp;
                sc = suffixCmp;
            }
            if (sc < 0)
                return false;
            if (sc == 0)
                return true;  // duplicate key: keep the first occurrence
        }
        else {
            closeGroup();
            haveGroup = false;
        }
    }

    if (!haveGroup) {
        DBArena::Group g;
        std::memcpy(g.rwh, rwh, 3);
        g.stoneBytes   = stoneBytes;
        g.entryBase    = arena.numEntries;
        g.count        = 0;
        g.restartBegin = (uint32_t)arena.restarts.size();
        g.restartEnd   = 0;
        arena.groups.push_back(g);
        std::memcpy(curRwh, rwh, 3);
        curStoneBytes = stoneBytes;
        haveGroup     = true;
    }

    // Append the key stream (front-coded within the block)
    if (blockEntries == DBArena::RestartInterval)
        flushBlock();
    if (blockEntries == 0)
        shared = 0;
    else {
        // Lookup's LCP skipping requires the full shared prefix, including the suffix.
        if (shared < 0x80)
            blockBuf.push_back((uint8_t)shared);
        else {
            blockBuf.push_back((uint8_t)(shared | 0x80));
            blockBuf.push_back((uint8_t)(shared >> 7));
        }
    }
    if (shared < stoneBytes)
        blockBuf.insert(blockBuf.end(), stones + shared, stones + stoneBytes);
    const uint32_t sharedSuffix = shared > stoneBytes ? shared - stoneBytes : 0;
    blockBuf.insert(blockBuf.end(), keySuffix + sharedSuffix, keySuffix + sizeof(keySuffix));
    blockEntries++;
    std::memcpy(prevKey, stones, stoneBytes);
    std::memcpy(prevKey + stoneBytes, keySuffix, sizeof(keySuffix));

    // Append the flat record row
    if (entry.textLen > 0)
        arena.texts.emplace_back(arena.numEntries, std::string(entry.text, entry.textLen));
    uint8_t row[DBArena::RecordStride];
    row[0] = (uint8_t)entry.label;
    std::memcpy(row + 1, &entry.value, sizeof(int16_t));
    std::memcpy(row + 3, &entry.depthbound, sizeof(int16_t));
    row[5] = entry.textLen > 0 ? DBArena::TextFlag : 0;
    arena.records.insert(arena.records.end(), row, row + DBArena::RecordStride);

    arena.numEntries++;
    return true;
}

void DBArenaBuilder::finish()
{
    closeGroup();
    haveGroup = false;
    arena.sealed = true;
}

}  // namespace Database
