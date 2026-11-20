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

#include "../core/utils.h"
#include "cache.h"
#include "dbstorage.h"
#include "dbtypes.h"

#include <functional>
#include <memory>
#include <vector>

class Board;  // forward declaration

namespace Database {

/// Creates a DBKey from the given board and rule. This removes symmetry redundancy
/// of the board and generates the key with lowest representation.
/// @param transType The pointer to acquire the applied transform type.
DBKey constructDBKey(const Board &board, Rule rule, TransformType *transType = nullptr);

/// Transform a DBKey to its smallest equivalent key.
/// @param transType The pointer to acquire the applied transform type.
void toSmallestDBKey(DBKey &key, TransformType *transType = nullptr);

namespace Detail {

/// Reuse each sorted square-board symmetry when removing last-mover stones.
class ParentKeyGenerator
{
public:
    explicit ParentKeyGenerator(const DBKey &key);
    TransformType makeParent(const StonePos *excludePos, DBKey &parentKey) const;

private:
    const DBKey &key;
    StonePos     transformedStones[TRANS_NB - 1][MAX_MOVES];
};

}  // namespace Detail

/// @brief Iterate all game-tree parent keys of a DBKey: remove one stone of the
///     last-mover color and canonicalize the remainder. Pass moves are not
///     considered, matching the board-walk operations built on top of this.
/// @tparam F the function to receive each parent key, the excluded stone pos and
///     the child to parent transform. Returns true to terminate the iteration in
///     advance. Signature is `bool(const DBKey&, const StonePos&, TransformType)`.
template <typename F>
void iterateParentKeys(const DBKey &key, const F &f)
{
    DBKey parentKey;
    parentKey.rule           = key.rule;
    parentKey.boardWidth     = key.boardWidth;
    parentKey.boardHeight    = key.boardHeight;
    parentKey.sideToMove     = ~key.sideToMove;
    parentKey.numBlackStones = key.numBlackStones;
    parentKey.numWhiteStones = key.numWhiteStones;

    const StonePos *excludesBegin, *excludesEnd;
    if (parentKey.sideToMove == BLACK) {
        excludesBegin = key.blackStonesBegin();
        excludesEnd   = key.blackStonesEnd();
        if (parentKey.numBlackStones == 0)
            return;
        parentKey.numBlackStones--;
    }
    else {
        excludesBegin = key.whiteStonesBegin();
        excludesEnd   = key.whiteStonesEnd();
        if (parentKey.numWhiteStones == 0)
            return;
        parentKey.numWhiteStones--;
    }

    // Preserve the existing per-parent transform behavior for rectangular keys.
    // An excluded stone need not be transformable when its remaining parent is.
    if (key.boardWidth != key.boardHeight) {
        TransformType parentTransform;
        for (const StonePos *excludePos = excludesBegin; excludePos < excludesEnd; excludePos++) {
            auto it = std::copy(key.blackStonesBegin(), excludePos, parentKey.stones);
            std::copy(excludePos + 1, key.whiteStonesEnd(), it);
            toSmallestDBKey(parentKey, &parentTransform);
            if (f(parentKey, *excludePos, parentTransform))
                return;
        }
        return;
    }

    Detail::ParentKeyGenerator generator(key);
    for (const StonePos *excludePos = excludesBegin; excludePos < excludesEnd; excludePos++) {
        TransformType parentTransform = generator.makeParent(excludePos, parentKey);
        if (f(parentKey, *excludePos, parentTransform))
            return;
    }
}

/// Whether the actual Board history permits a database PASS child: no consecutive
/// PASS and fewer PASS moves than board cells. Board::isLegal has a broader contract.
bool canPlayDatabasePass(const Board &board);

/// Checks whether new record satisfy the overwrite condition
/// Both oldRecord and newRecord should have valid label, value, depth, bound.
bool checkOverwrite(const DBRecord &oldRecord,
                    const DBRecord &newRecord,
                    OverwriteRule   owRule,
                    int             exactBias,
                    int             depthBoundBias);
/// Overload using the configured default biases (DatabaseCfg.search.overwrite*Bias).
bool checkOverwrite(const DBRecord &oldRecord, const DBRecord &newRecord, OverwriteRule owRule);

/// DBClient class is the interface for querying and saving results of positions.
///
/// It exposes a set of lookup functions that takes the Board object as input, which is meant
/// to be used in search or other scenarios that use a board as key to query or save positional
/// results. A conversion from the Board instance to a transposition and symmetry invarant db
/// key is performed in order to lookup the database storage.
/// A database instance can be created from various storage instance, such as an in-memory map
/// or an external (or even remote) kvstore data source. This provides the best scalability from
/// tiny in-mem database to huge database that might take hundreds of gigabytes.
/// Note that all query/save operations are not thread-safe, so it's best to let all threads
/// have their own instance of a database class.
class DBClient
{
public:
    /// Create a database client on top of a database storage instance.
    /// @param recordMask The part of record to be queried or updated.
    DBClient(DBStorage   &storage,
             DBRecordMask recordMask,
             size_t       dbCacheSize       = 0,
             size_t       dbRecordCacheSize = 0);
    /// Writes back all unsaved records before destroying the client.
    ~DBClient();

    /// Returns the underlying database storage instance.
    DBStorage &getStorage() const { return storage; }

    /// Query db record of the current position.
    /// @return Whether current position exists in the database.
    bool query(const Board &board, Rule rule, DBRecord &record);

    /// Query existing ordinary children, optionally including a legal PASS child.
    /// @param includePass Append a PASS child allowed by the actual Board history.
    ///     Defaults to ordinary moves only, including for search consumers.
    /// @return Ordinary (Pos, Record) children in ascending board traversal order,
    ///     followed by the optional PASS child when requested.
    std::vector<std::pair<Pos, DBRecord>>
    queryChildren(const Board &board, Rule rule, bool includePass = false);

    /// Query the utf-8 board text of every legal empty pos on board.
    /// @return The list of all children, in forms of (Pos, Text).
    ///     The list is sorted by Pos's board traversal order (ascending order).
    std::vector<std::pair<Pos, std::string>> queryBoardTexts(const Board &board, Rule rule);

    /// Update the utf-8 board text of an empty pos on board.
    /// PASS and illegal positions are ignored because they have no board-text coordinate.
    /// Throws std::length_error before changing either record if the combined text is too long.
    void setBoardText(const Board &board, Rule rule, Pos pos, std::string text);

    /// Save a new DBRecord of current position into the database.
    /// @param owRule The overwrite rule to use when a overwrite might occur.
    ///     This is only applicable if ((mask & RECORD_MASK_LVDB) == RECORD_MASK_LVDB),
    ///     otherwise, the overwrite is always performed.
    /// @return Whether the save is actually performed.
    bool save(const Board &board, Rule rule, const DBRecord &record, OverwriteRule owRule);

    /// Delete a DBRecord of current position from the database.
    void del(const Board &board, Rule rule);

    /// The deletion type of a node.
    enum class DelType {
        NoDelete,           /// Do not delete any node of this branch
        NoDeleteRecursive,  /// Do not delete this node, but check its children
        DeleteRecursive,    /// Delete all nodes of this branch
    };
    /// Delete all children DBRecords of current position from the database.
    /// @param deleteFilter If not null, only delete children that satisfy the filter.
    /// @note IncludePass filters follow canonical stored ordinary/PASS chains.
    ///     A retained recursive gateway may delete its PASS twin without a reverse
    ///     cascade into itself. See sweepDeleteChildren for callback and parent rules.
    void delChildren(const Board                       &board,
                     Rule                               rule,
                     std::function<DelType(DBRecord &)> deleteFilter = nullptr,
                     BranchScope scope = BranchScope::StrictAlternation);

    /// Sync all recently added records to the database backend.
    /// @param clearCache If true, all old cache will be cleared so records will be refetched.
    void sync(bool clearCache = true);

private:
    DBStorage   &storage;
    DBRecordMask mask;

    /// For speeding up frequent database operations on same db entries, we use a LRUCache
    /// to hold all recent visited DBKey and DBRecord. When a DBRecord is updated, it is
    /// marked as dirty and will be pushed to the dbStorage at the next sync or it is
    /// poped out from cache list by other newer entries.
    struct EntryCache
    {
        DBKey    key;
        DBRecord record;
        bool     dirty;
    };
    LRUCacheTable<HashKey, EntryCache> dbCache;

    /// Write an entry back to the storage backend if it holds unsaved changes.
    void writeBackIfDirty(EntryCache &entryCache)
    {
        if (entryCache.dirty)
            storage.set(entryCache.key, entryCache.record, mask);
    }

    /// Collector for dbCache.put() that writes evicted dirty entries back to storage.
    auto evictedEntryCollector()
    {
        return [this](std::pair<HashKey, EntryCache> &&cache) { writeBackIfDirty(cache.second); };
    }

    /// For read-only operations on db entries, we use a fast lookup table to reduce
    /// redundent database query. This table is index only by hash key.
    struct DBRecordCache
    {
        /// For record with null hash key, the db record is considered invalid.
        static constexpr HashKey NullKey = HashKey(-1);

        using KVType = std::pair<HashKey, DBRecord>;
        /// The size is rounded up to a power of two, as operator[] masks the hash
        /// key with (size - 1). The size is user-settable through the config, so
        /// an assert alone would corrupt lookups in release builds.
        DBRecordCache(size_t size) : table(std::size_t(1) << ceilLog2(std::max<size_t>(size, 1)))
        {
            clear();
        }
        KVType &operator[](HashKey key) { return table[(uint32_t)key & (table.size() - 1)]; }
        void    clear()
        {
            for (auto &[k, v] : table)
                k = NullKey;
        }

    private:
        std::vector<KVType> table;
    } dbRecordCache;
};

}  // namespace Database
