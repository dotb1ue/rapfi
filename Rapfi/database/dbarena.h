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

#pragma once

#include "dbstorage.h"
#include "dbtypes.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Database {

/// One normalized database entry exchanged with the arena. The key identity
/// under databaseKeyCompare is (rule, width, height, total stone count, stone
/// bytes, black stone count, side to move). All pointers are borrowed for the
/// duration of the call.
struct DBArenaEntry
{
    Rule            rule;
    int8_t          boardWidth;
    int8_t          boardHeight;
    Color           sideToMove;
    uint16_t        numBlackStones;
    uint16_t        numWhiteStones;
    const StonePos *stones;  ///< black block then white block, 2*(nb+nw) bytes
    DBLabel         label;
    DBValue         value;
    DBDepthBound    depthbound;
    const char     *text;  ///< may be nullptr when textLen == 0
    uint32_t        textLen;

    /// Borrow the key fields without copying the stone array.
    DBKeyView keyView() const noexcept
    {
        return {rule,
                boardWidth,
                boardHeight,
                sideToMove,
                numBlackStones,
                numWhiteStones,
                stones};
    }
};

/// ByteArena is a chunked bump allocator with stable addresses: chunks are
/// never reallocated or freed until the arena is destroyed, so byte offsets
/// handed out by alloc() stay valid for the arena's lifetime. Chunk sizes grow
/// geometrically so small databases stay small while large ones amortize
/// allocation to O(chunks).
class ByteArena
{
public:
    /// Allocate n contiguous bytes; returns the pointer and its stable offset.
    uint8_t *alloc(size_t n, uint64_t &offset);
    /// Translate an offset returned by alloc() back into a pointer.
    const uint8_t *at(uint64_t offset) const
    {
        return chunks[offset >> OffsetShift].data.get() + (offset & OffsetMask);
    }

private:
    static constexpr int      OffsetShift  = 40;
    static constexpr uint64_t OffsetMask   = (uint64_t(1) << OffsetShift) - 1;
    static constexpr size_t   MinChunkSize = size_t(64) << 10;
    static constexpr size_t   MaxChunkSize = size_t(128) << 20;

    struct Chunk
    {
        std::unique_ptr<uint8_t[]> data;
        size_t                     capacity;
    };
    std::vector<Chunk> chunks;
    size_t             used          = 0;  ///< bytes used in the last chunk
    size_t             nextChunkSize = MinChunkSize;
};

/// DBArena is an immutable, sorted, front-coded in-memory database base.
///
/// Entries are grouped by (rule, width, height, stone byte count) — the
/// leading components of databaseKeyCompare — and each group stores its key
/// stream (stone bytes, big-endian uint16 black count, side-to-move byte)
/// front-coded in blocks of RestartInterval keys: the first key is stored whole,
/// every following key as (varint shared-prefix length, suffix). Offsets are
/// kept for restart blocks only, and per-entry record fields live in a flat
/// fixed-stride array; texts (rare) live in a sorted side table. Point lookups
/// use group and restart binary searches followed by bounded block decoding.
///
/// The structure is immutable once built: writes and deletes are the
/// responsibility of an overlay maintained by the storage on top of it.
class DBArena
{
    static constexpr uint32_t KeySuffixBytes = 3;  ///< big-endian black count(2) + STM(1)

public:
    static constexpr size_t MaxLeaves = 8;

    DBArena()                           = default;
    DBArena(DBArena &&)                 = default;
    DBArena &operator=(DBArena &&)      = default;
    DBArena(const DBArena &)            = delete;
    DBArena &operator=(const DBArena &) = delete;

    /// Number of entries in the arena.
    size_t count() const { return numEntries; }

    /// Nonempty ordinary arenas have one leaf; empty arenas have none.
    size_t leafCount() const noexcept { return leaves.empty() ? (numEntries != 0) : leaves.size(); }
    /// Check capacity before building additional whole leaves. Their order and
    /// combined entry count are checked by concatenate() after construction.
    bool canJoin(size_t additionalLeaves = 1) const noexcept;
    /// Concatenate nonempty sealed arenas in strictly ascending key order.
    /// Existing compositions are flattened to at most MaxLeaves ordinary leaf
    /// ranges. Returns nullptr for invalid order, ownership state or capacity.
    static std::shared_ptr<const DBArena> concatenate(std::shared_ptr<const DBArena> left,
                                                    std::shared_ptr<const DBArena> right);

    /// A nonempty half-open range of global ordinals in an immutable owner.
    struct Range
    {
        std::shared_ptr<const DBArena> owner;
        uint64_t                       begin, end;
    };

    /// Compose ordered ranges, flattening them to at most MaxLeaves ordinary
    /// owners and coalescing adjacent contiguous ranges of the same owner.
    /// Every retained ordinary owner must contribute all its entries exactly
    /// once. Returns nullptr for incomplete coverage, invalid bounds, order,
    /// ownership state, capacity or combined entry count. A single complete
    /// ordinary owner is returned directly after validation.
    static std::shared_ptr<const DBArena> composeRanges(const std::vector<Range> &ranges);

    /// Point lookup. Returns the entry index, or -1 if the key is absent.
    int64_t find(const DBKey &key) const noexcept;

    /// Read the record fields of an entry. Text is only materialized when
    /// withText is set (the record's text member is left untouched otherwise).
    void readRecord(uint64_t entryIdx, DBRecord &record, bool withText) const noexcept;

    /// Iterator decodes entries in ascending databaseKeyCompare order. The
    /// current key is materialized into an internal buffer; views returned by
    /// keyView() are invalidated by any repositioning of the iterator or by
    /// destroying the enclosing arena, which retains all borrowed leaves.
    class Iterator
    {
    public:
        Iterator() = default;

        bool valid() const { return arena && entryIdx < entryEnd; }
        /// Global index of the current entry (valid iterators only).
        uint64_t index() const { return entryBase + (entryIdx - entryBegin); }

        void seekFirst(const DBArena &a);
        /// Seek by immutable entry index, decoding at most one restart block.
        /// An index at or beyond count() positions the iterator at the end.
        void seekIndex(const DBArena &a, uint64_t index);
        /// Position at the first entry whose key is >= / > the given key.
        void seekLowerBound(const DBArena &a, const DBKey &key);
        void seekUpperBound(const DBArena &a, const DBKey &key);
        void next();

        /// View of the current key; stones point into the iterator's buffer.
        DBKeyView keyView() const;
        /// Borrow the complete entry without allocating. Its key and text
        /// pointers have the same lifetime as the current keyView().
        DBArenaEntry entryView() const noexcept;
        void      readRecord(DBRecord &record, bool withText) const
        {
            arena->readRecord(entryIdx, record, withText);
        }

    private:
        friend class DBArena;
        void resetRange(const DBArena &source)
        {
            composition = source.leaves.empty() ? nullptr : &source;
            leafIdx     = 0;
            entryBase   = 0;
            entryBegin  = 0;
            entryEnd    = source.numEntries;
        }
        void selectLeaf(size_t li);
        void positionAtGroupStart(size_t gi);
        void seekLeafIndex(uint64_t index);
        void seekLeafLowerBound(const DBKey &key);
        void nextInLeaf();
        void decodeRestartKey();
        void decodeNextKey();

        const DBArena *arena       = nullptr;  ///< current ordinary leaf
        const DBArena *composition = nullptr;
        size_t         leafIdx     = 0;
        uint64_t       entryBase   = 0;  ///< current leaf's global ordinal
        uint64_t       entryBegin  = 0;  ///< first owner-local ordinal in the range
        uint64_t       entryEnd    = 0;  ///< exclusive owner-local range end
        size_t         groupIdx    = 0;
        uint64_t       entryIdx    = 0;  ///< leaf-local entry index
        uint64_t       idxInGroup  = 0;
        const uint8_t *encPtr      = nullptr;  ///< next encoded byte in the current block
        uint8_t        keyBuf[2 * MAX_MOVES + KeySuffixBytes];  ///< decoded stones + key suffix
    };

private:
    friend class DBArenaBuilder;

    static constexpr uint32_t RestartInterval = 32;
    static constexpr size_t   RecordStride    = 6;  ///< label(1) value(2) depthbound(2) hasText(1)
    static constexpr uint8_t  TextFlag        = 0x01;

    /// One (rule, width, height, stone byte count) group of entries.
    struct Group
    {
        uint8_t  rwh[3];  ///< rule, board width, board height as raw bytes
        uint16_t stoneBytes;
        uint64_t entryBase;  ///< global index of the group's first entry
        uint64_t count;
        uint32_t restartBegin, restartEnd;  ///< range in restarts[]
    };

    /// Borrowed normalized query: rwh bytes, stone byte count and the
    /// contiguous (stone bytes + big-endian black count + stm) key stream.
    struct Query
    {
        uint8_t        rwh[3];
        uint16_t       stoneBytes;
        const uint8_t *stream;  ///< stoneBytes + 3 bytes
    };

    /// An owner-local range retained by a flat composition.
    struct Leaf
    {
        std::shared_ptr<const DBArena> owner;
        uint64_t                       begin, end;
        uint64_t                       entryBase;
        DBKey                          firstKey;
    };

    static int  compareGroupKey(const Group &g, const Query &q)
    {
        if (int c = std::memcmp(g.rwh, q.rwh, 3); c != 0)
            return c;
        return (int)g.stoneBytes - (int)q.stoneBytes;
    }
    /// Fill query from a DBKey using the caller's stream buffer, which must
    /// hold at least 2 * numStones + 3 bytes.
    static Query makeQuery(const DBKey &key, uint8_t *streamBuf);

    const std::string *findText(uint64_t entryIdx) const noexcept;
    size_t             leafForKey(const DBKey &key) const noexcept;
    size_t             leafForIndex(uint64_t index) const noexcept;

    ByteArena             keyArena;
    std::vector<uint64_t> restarts;  ///< key-arena offset of each restart block
    std::vector<uint8_t>  records;   ///< RecordStride bytes per entry
    std::vector<Group>    groups;
    /// (entry index, text) pairs sorted by entry index; texts are rare.
    std::vector<std::pair<uint64_t, std::string>> texts;
    uint64_t                                      numEntries = 0;
    std::vector<Leaf>                              leaves;  ///< empty for an ordinary arena
    bool                                          sealed = true;
};

/// DBArenaBuilder appends entries to an empty DBArena in ascending
/// databaseKeyCompare order (the streaming fast path for sorted input).
class DBArenaBuilder
{
public:
    /// The target arena must be empty and must outlive the builder.
    explicit DBArenaBuilder(DBArena &arena);

    /// Hint the expected number of entries to reserve index space upfront.
    void reserve(size_t expectedEntries);

    /// Append one entry. Returns false (and adds nothing) when the key orders
    /// before the previously added key: the input is not sorted and the
    /// caller must fall back to sorting. A key equal to the previous one is
    /// skipped and returns true — the first occurrence wins.
    bool add(const DBArenaEntry &entry);

    /// Seal the arena (closes the trailing block and group). The arena must
    /// not be read before finish() has been called.
    void finish();

private:
    void flushBlock();
    void closeGroup();

    DBArena             &arena;
    std::vector<uint8_t> blockBuf;
    uint32_t             blockEntries = 0;
    uint8_t              prevKey[2 * MAX_MOVES + DBArena::KeySuffixBytes];  ///< previous key stream
    bool                 haveGroup = false;
    uint8_t              curRwh[3];
    uint16_t             curStoneBytes = 0;
};

}  // namespace Database
