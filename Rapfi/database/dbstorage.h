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

#include "../core/pos.h"
#include "dbtypes.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <functional>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Database {

/// StonePos represents a coordinate in DBKey, which can be sorted.
struct StonePos
{
    int8_t x;
    int8_t y;

    StonePos() = default;
    StonePos(int x, int y) : x(x), y(y) {}
    bool operator==(const StonePos &rhs) const { return x == rhs.x && y == rhs.y; }
    bool operator<(const StonePos &rhs) const
    {
        int lhs_rank = (int)x * FULL_BOARD_SIZE + (int)y;
        int rhs_rank = (int)rhs.x * FULL_BOARD_SIZE + (int)rhs.y;
        return lhs_rank < rhs_rank;
    }
};

/// The three-way comparator of two database keys.
/// DBKey is sorted using an "ascending" lexicographical order, in the following:
///     1. rule
///     2. board width
///     3. board height
///     4. total stone count
///     5. flat stone bytes (black block followed by white block)
///     6. black stone count
///     7. side to move (black=0, white=1)
/// @return Negative if lhs < rhs; 0 if lhs == rhs; Positive if lhs > rhs.
template <typename DBKey1, typename DBKey2>
int databaseKeyCompare(const DBKey1 &lhs, const DBKey2 &rhs)
{
    if (int diff = (int)lhs.rule - (int)rhs.rule; diff != 0)
        return diff;
    if (int diff = (int)lhs.boardWidth - (int)rhs.boardWidth; diff != 0)
        return diff;
    if (int diff = (int)lhs.boardHeight - (int)rhs.boardHeight; diff != 0)
        return diff;

    int numBytesLhs = 2 * ((int)lhs.numBlackStones + (int)lhs.numWhiteStones);
    int numBytesRhs = 2 * ((int)rhs.numBlackStones + (int)rhs.numWhiteStones);
    if (int diff = numBytesLhs - numBytesRhs; diff != 0)
        return diff;
    if (int diff = std::memcmp(lhs.blackStonesBegin(), rhs.blackStonesBegin(), numBytesLhs);
        diff != 0)
        return diff;
    if (int diff = (int)lhs.numBlackStones - (int)rhs.numBlackStones; diff != 0)
        return diff;

    return (int)lhs.sideToMove - (int)rhs.sideToMove;
}

/// DBKey encodes the unique representation of one position, without redundancy of
/// any symmetry and transposition. This is done by storing the positions and color
/// split of stones on board and the current side to move (which deals with pass moves).
struct DBKey
{
    Rule     rule;
    int8_t   boardWidth;
    int8_t   boardHeight;
    Color    sideToMove;
    uint16_t numBlackStones;
    uint16_t numWhiteStones;
    StonePos stones[MAX_MOVES];

    /// Uninitialized dbkey
    explicit DBKey() = default;
    /// Initialize a new database key with empty board.
    template <typename PosIterator>
    DBKey(Rule        rule,
          int         width,
          int         height,
          Color       sideToMove,
          PosIterator blackMovesBegin,
          PosIterator blackMovesEnd,
          PosIterator whiteMovesBegin,
          PosIterator whiteMovesEnd)
        : rule(rule)
        , boardWidth(width)
        , boardHeight(height)
        , sideToMove(sideToMove)
        , numBlackStones(blackMovesEnd - blackMovesBegin)
        , numWhiteStones(whiteMovesEnd - whiteMovesBegin)
    {
        assert(numBlackStones + numWhiteStones <= MAX_MOVES);
        size_t numStones = 0;

        for (PosIterator pos = blackMovesBegin; pos != blackMovesEnd; pos++)
            stones[numStones++] = {pos->x(), pos->y()};
        std::sort(stones, stones + numStones, std::less<StonePos>());

        for (PosIterator pos = whiteMovesBegin; pos != whiteMovesEnd; pos++)
            stones[numStones++] = {pos->x(), pos->y()};
        std::sort(stones + numBlackStones, stones + numStones, std::less<StonePos>());
    }
    DBKey(Rule                    rule,
          int                     width,
          int                     height,
          Color                   sideToMove,
          const std::vector<Pos> &blackMoves,
          const std::vector<Pos> &whiteMoves)
        : DBKey(rule,
                width,
                height,
                sideToMove,
                blackMoves.begin(),
                blackMoves.end(),
                whiteMoves.begin(),
                whiteMoves.end())
    {}
    /// Copy a database key
    DBKey(const DBKey &rhs)
        : rule(rhs.rule)
        , boardWidth(rhs.boardWidth)
        , boardHeight(rhs.boardHeight)
        , sideToMove(rhs.sideToMove)
        , numBlackStones(rhs.numBlackStones)
        , numWhiteStones(rhs.numWhiteStones)
    {
        assert(rhs.numStones() <= MAX_MOVES);
        std::copy(rhs.blackStonesBegin(), rhs.whiteStonesEnd(), stones);
    }

    int             numStones() const { return numBlackStones + numWhiteStones; }
    const StonePos *blackStonesBegin() const { return stones; }
    const StonePos *blackStonesEnd() const { return stones + numBlackStones; }
    const StonePos *whiteStonesBegin() const { return blackStonesEnd(); }
    const StonePos *whiteStonesEnd() const { return stones + numStones(); }

    /// Equal comparator of two database key.
    friend bool operator==(const DBKey &a, const DBKey &b) { return databaseKeyCompare(a, b) == 0; }
    /// Less comparator of two database key.
    friend bool operator<(const DBKey &a, const DBKey &b) { return databaseKeyCompare(a, b) < 0; }
    /// Print a database key.
    friend std::ostream &operator<<(std::ostream &os, const DBKey &key)
    {
        switch (key.rule) {
        case Rule::FREESTYLE: os << 'f'; break;
        case Rule::STANDARD: os << 's'; break;
        case Rule::RENJU: os << 'r'; break;
        default: os << '?'; break;
        }
        os << '-' << int(key.boardWidth) << '-' << int(key.boardHeight) << '-';
        for (const StonePos *s = key.blackStonesBegin(); s != key.blackStonesEnd(); s++)
            os << char('a' + s->x) << int(s->y + 1);
        os << '-';
        for (const StonePos *s = key.whiteStonesBegin(); s != key.whiteStonesEnd(); s++)
            os << char('a' + s->x) << int(s->y + 1);
        os << '-' << (key.sideToMove == BLACK ? 'b' : 'w');
        return os;
    }
};

/// DBKeyView is a non-owning, trivially-copyable view of one database key.
/// Scan visitors receive it instead of a DBKey so that iterating a storage does
/// not materialize the large fixed-capacity DBKey stone array per entry.
struct DBKeyView
{
    Rule            rule;
    int8_t          boardWidth;
    int8_t          boardHeight;
    Color           sideToMove;
    uint16_t        numBlackStones;
    uint16_t        numWhiteStones;
    const StonePos *stones;

    int             numStones() const { return numBlackStones + numWhiteStones; }
    const StonePos *blackStonesBegin() const { return stones; }
    const StonePos *blackStonesEnd() const { return stones + numBlackStones; }
    const StonePos *whiteStonesBegin() const { return blackStonesEnd(); }
    const StonePos *whiteStonesEnd() const { return stones + numStones(); }

    /// Materialize a full DBKey from this view.
    explicit operator DBKey() const
    {
        DBKey key;
        key.rule           = rule;
        key.boardWidth     = boardWidth;
        key.boardHeight    = boardHeight;
        key.sideToMove     = sideToMove;
        key.numBlackStones = numBlackStones;
        key.numWhiteStones = numWhiteStones;
        std::copy(stones, stones + numStones(), key.stones);
        return key;
    }
};

/// View a full DBKey; the key must outlive the returned view.
inline DBKeyView keyView(const DBKey &key) noexcept
{
    return {key.rule,           key.boardWidth,     key.boardHeight, key.sideToMove,
            key.numBlackStones, key.numWhiteStones, key.stones};
}

/// DBStorage class defines the common interface to all database storages.
/// Subclass of DBStorage should implement storage functionaility (read/write/flush).
/// All operations on the db storage instance should be atmoic and thread-safe, so
/// multiple reads/write is allowed for different threads at the same time.
///
/// Error-handling convention of the database module:
///   1. Record operations are noexcept -- they may run on search threads.
///      get/flush report success through their return value; set/del are
///      best-effort and report nothing.
///   2. Construction/loading of a concrete storage throws DBStorageError; the
///      factory boundary (Database::createDBStorage) catches and reports,
///      so a database that fails to open never half-exists.
///   3. Tooling built on top (dbutils, renlib import/export) throws
///      std::runtime_error; the command layer catches and reports.
class DBStorage
{
public:
    /// Close the db storage. Close-time persistence is backend-specific; call
    /// flush() first when durability matters.
    virtual ~DBStorage() = default;

    /// @brief Read a database record with the given key.
    /// @param key The key which uniquely identity one game position.
    /// @param record The record structure to save the queried result.
    /// @param mask The parts of record to be queried.
    /// @return True if read succeeded. False if read failed or there is no such key.
    virtual bool
    get(const DBKey &key, DBRecord &record, DBRecordMask mask = RECORD_MASK_ALL) noexcept = 0;

    /// Presence probes available only during withReadAccess().
    class ReadAccess
    {
    public:
        virtual ~ReadAccess() = default;
        virtual bool contains(const DBKey &key) const noexcept = 0;
    };

    /// Run presence probes while a backend may hold one reader lock. The access
    /// object must not be retained or used after the callback. The callback must
    /// not reenter this storage, nest read access, or mutate it. Exceptions from
    /// the callback propagate after releasing any held lock. Backends without a
    /// scoped reader use ordinary get() calls and provide no snapshot guarantee.
    virtual void withReadAccess(const std::function<void(const ReadAccess &)> &read)
    {
        class Access final : public ReadAccess
        {
        public:
            explicit Access(DBStorage &storage) : storage(storage) {}
            bool contains(const DBKey &key) const noexcept override
            {
                DBRecord record {};
                return storage.get(key, record, RECORD_MASK_NONE);
            }

        private:
            DBStorage &storage;
        };
        Access access(*this);
        read(access);
    }

    /// Write a database record with the given key.
    /// @param key The key which uniquely identity one game position.
    /// @param record The record information to write with this position.
    /// @param mask The parts of record to be updated if it already exists.
    ///     For non existing record, this parameter is ignored.
    virtual void set(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept = 0;

    /// Remove a database record with the given key.
    /// @param key The key which uniquely identity one game position.
    /// @note The key is ignored if it does not exist.
    virtual void del(const DBKey &key) noexcept = 0;

    /// Tell the db storage to push all its queued changes to the storage backend
    /// so the current instance can be closed immediately without further IO ops.
    /// This is useful when we want saving in advance without closing the storage.
    /// return Whether the flush operation succeeded.
    virtual bool flush() noexcept = 0;

    /// Return the number of entries in the database.
    virtual size_t size() noexcept = 0;

    /// Whether the backend has latched an operation failure. Tooling must check
    /// this before treating a failed read or short scan as missing records.
    virtual bool hasError() const noexcept { return false; }

    /// Cursor is an opaque token indicating the current scan position. A
    /// default-constructed cursor starts from the beginning; a cursor returned
    /// by scan() resumes after the last entry of the previous batch, and
    /// converts to false once the whole database has been iterated.
    /// Holding the position as a key (rather than an index) makes resumption
    /// O(log n) and keeps a scan stable under concurrent writes: entries
    /// inserted or deleted behind the cursor are simply not revisited.
    struct Cursor
    {
        Cursor() = default;
        explicit Cursor(const DBKey &lastKey) : lastKey(lastKey), valid(true) {}
        explicit operator bool() const { return valid; }

        /// Key of the last entry returned by the previous batch. Zero-initialized
        /// while inactive so that copying an inactive cursor stays well-defined.
        DBKey lastKey {};
        bool  valid = false;  ///< False marks both the begin and the end sentinel.
    };
    /// Iterate the entire database in an incremental way.
    /// @param cursor The scan position to resume from. A default-constructed
    ///     cursor starts from the beginning of the database.
    /// @param count The number of entries to get in this call.
    /// @param out The container for receiving iterated entries. Previous elements
    ///     in the container will be kept. The actual elements retrieved can be get
    ///     by comparaing the size before and after the scan.
    /// @return Cursor that can be used for the next incremental scan, which
    ///     converts to false once all entries have been iterated.
    virtual Cursor
    scan(Cursor cursor, size_t count, std::vector<std::pair<DBKey, DBRecord>> &out) noexcept = 0;

    /// Visit every entry whose key is not less than startKey, in ascending
    /// databaseKeyCompare order, until the visitor returns false or the end of
    /// the storage is reached. The key view passed to the visitor is only valid
    /// for the duration of that call. The visitor may access other storage
    /// instances, but must not call back into this storage: the storage may
    /// hold its reader lock across the whole iteration.
    /// The default implementation replays the batched scan() interface;
    /// concrete storages should override it with a direct seek.
    virtual void
    scanRange(const DBKey                                                   &startKey,
              const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
    {
        Cursor                                  cursor;
        std::vector<std::pair<DBKey, DBRecord>> batch;
        constexpr size_t                        BatchSize = 1024;
        do {
            batch.clear();
            cursor = scan(cursor, BatchSize, batch);
            for (const auto &[key, record] : batch) {
                if (databaseKeyCompare(key, startKey) < 0)
                    continue;
                if (!visit(keyView(key), record))
                    return;
            }
        } while (cursor);
    }

    /// Result of selecting a key before reading its record during a range scan.
    enum class ScanAction { Skip, Visit, Stop };

    /// Scan a range with key selection and a record mask. Selection runs before
    /// record materialization in backends that override this overload. A skipped
    /// key is not visited. Stop or a false visitor result ends the scan.
    /// Unselected record fields are zero or empty, and RECORD_MASK_NONE visits
    /// keys without reading their contents.
    /// Both callbacks have the same borrowed-view and no-reentry contract as the
    /// full-record scanRange(). The default implementation provides equivalent
    /// results through that interface, but cannot avoid its full-record reads.
    virtual void
    scanRange(const DBKey                                                   &startKey,
              DBRecordMask                                                   mask,
              const std::function<ScanAction(const DBKeyView &)>             &select,
              const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
    {
        scanRange(startKey, [&](const DBKeyView &key, const DBRecord &record) {
            ScanAction action = select(key);
            if (action == ScanAction::Stop)
                return false;
            if (action == ScanAction::Visit) {
                DBRecord selected {};
                selected.copyFrom(record, mask);
                return visit(key, selected);
            }
            return true;
        });
    }

    /// Owning comparator range [lower, upper); a missing upper has no bound.
    /// estimatedEntries estimates physical scan work, including shadowed entries,
    /// rather than the number of visible entries or matches. It may overestimate.
    struct ScanRange
    {
        DBKey                lower;
        std::optional<DBKey> upper;
        size_t               estimatedEntries = 0;
    };

    /// Plan disjoint ascending ranges without enumerating the whole storage.
    /// Bounds are copied into the returned plan and do not borrow storage state.
    /// Backends without efficient seekable partitions retain one serial range.
    /// maxRanges == 0 requests one range. Invalid or empty bounds return none.
    /// Plans do not freeze a snapshot: callers must exclude mutations when a
    /// consistent scan across all ranges is required.
    virtual std::vector<ScanRange>
    partitionScanRange(const DBKey &startKey, const DBKey *endKey, size_t /*maxRanges*/) noexcept
    {
        if (endKey && databaseKeyCompare(startKey, *endKey) >= 0)
            return {};
        return {{startKey, endKey ? std::optional<DBKey>(*endKey) : std::nullopt, size()}};
    }

    /// Bounded masked scan with the same borrowed-view/no-reentry contract.
    /// Stop at the exclusive upper bound before invoking either callback.
    virtual void
    scanRange(const ScanRange                                               &range,
              DBRecordMask                                                   mask,
              const std::function<ScanAction(const DBKeyView &)>             &select,
              const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
    {
        if (range.upper && databaseKeyCompare(range.lower, *range.upper) >= 0)
            return;
        scanRange(range.lower, mask, [&](const DBKeyView &key) {
            return range.upper && databaseKeyCompare(key, *range.upper) >= 0
                       ? ScanAction::Stop
                       : select(key);
        }, visit);
    }

    using SortedRecordSink = std::function<bool(const DBKeyView &, const DBRecord &)>;
    using SortedRecordProducer = std::function<void(const SortedRecordSink &)>;
    /// Resolve a source conflict into a requested destination write. True
    /// accepts the full payload; false applies only text. Accepted overwrites
    /// count even when the resulting payload bytes match.
    /// The resolver must be replayable and must not reenter either storage.
    using SortedRecordConflictResolver = std::function<bool(const DBRecord &, DBRecord &)>;

    enum class SortedMergeSnapshot { CopiedReentrant, BorrowedReadOnly };

    struct SortedMergeOptions
    {
        std::optional<size_t> exactSourceCount;
        SortedMergeSnapshot snapshot = SortedMergeSnapshot::CopiedReentrant;
    };

    /// Optionally populate a logically empty destination from strictly ascending
    /// keys. The producer calls the sink with borrowed keys/records and stops
    /// when it returns false. It may reenter the destination; no destination lock
    /// is held while it runs. The producer and sink must not be retained.
    /// Returns the published count, or nullopt when unsupported, nonempty, invalid
    /// or no longer empty at publication. A decline publishes nothing; callers may
    /// replay the producer through ordinary writes. Exceptions propagate without
    /// partial publication. This tooling operation is deliberately not noexcept.
    virtual std::optional<size_t> tryPopulateEmptySorted(const SortedRecordProducer & /*produce*/)
    {
        return std::nullopt;
    }

    using KeyPredicate = std::function<bool(const DBKeyView &)>;

    /// Optionally populate an empty destination from a distinct source range.
    /// An empty predicate selects every key; otherwise it must be pure,
    /// replayable, and must not reenter either storage or retain borrowed keys.
    /// The caller must exclude source/destination aliases, reciprocal operations,
    /// and reverse lock dependencies. Source reads may stay locked while copying.
    /// A decline publishes nothing; ordinary sorted population remains available.
    /// Publication, exception and count guarantees match tryPopulateEmptySorted().
    virtual std::optional<size_t>
    tryPopulateEmptyFrom(DBStorage & /*source*/, const ScanRange & /*range*/,
                         const KeyPredicate & /*select*/ = {})
    {
        return std::nullopt;
    }

    /// Optionally merge strictly ascending keys into the destination, preserving
    /// every existing destination key representation and full record on conflicts.
    /// The producer has the same borrowed-view, stop and reentry contract as
    /// tryPopulateEmptySorted(). It may be invoked for bounded admission and
    /// again for construction, so each invocation must replay the same stream.
    /// Returns newly inserted source keys, or nullopt
    /// when unsupported, ineligible, invalid or changed before publication.
    /// A decline publishes nothing, so callers may replay through ordinary writes.
    /// Exceptions propagate without partial publication. A zero-insertion success
    /// does not publish a new base or mark the destination dirty.
    virtual std::optional<size_t> tryMergeSorted(const SortedRecordProducer & /*produce*/)
    {
        return std::nullopt;
    }

    /// Conflict-aware form of tryMergeSorted(). The resolver may change the
    /// destination payload; its exact key representation is always preserved,
    /// and an empty resolver keeps target records. Returns inserted keys plus
    /// accepted overwrites. Publication and dirty state depend on actual payload
    /// changes, independently of that count. Admission, replay, decline and
    /// exception guarantees are unchanged.
    /// The options may carry an exact count of the replayable source stream.
    /// An observed count mismatch declines before publication. Unknown counts
    /// retain bounded admission probing.
    /// CopiedReentrant keeps the existing producer reentry contract.
    /// BorrowedReadOnly may hold a destination read lock while producing:
    /// the producer must not access the destination, including through aliases,
    /// or wait for work that needs destination access. The caller must exclude
    /// reciprocal operations and reverse source/destination lock dependencies.
    /// Source and destination must be distinct instances. All other producer,
    /// decline and exception guarantees still apply.
    virtual std::optional<size_t>
    tryMergeSorted(const SortedRecordProducer & /*produce*/,
                   const SortedRecordConflictResolver & /*resolve*/,
                   const SortedMergeOptions & /*options*/)
    {
        return std::nullopt;
    }

    /// Optionally remove every visible key in the half-open comparator range.
    /// A value is the exact published count, equal to expectedCount. Unsupported,
    /// ineligible, stale or count-mismatched requests decline without deletion.
    /// Construction/publication errors throw; callers must not retry after an
    /// exception because the new state may already be authoritative.
    virtual std::optional<size_t>
    tryDeleteRange(const ScanRange & /*range*/, size_t /*expectedCount*/)
    {
        return std::nullopt;
    }

    /// Optionally remove a range only when every visible key passes allMatch.
    /// The predicate may run concurrently, more than once per key, and in
    /// unspecified order. It must be thread-safe, pure, non-reentrant, and must
    /// not retain borrowed keys. The caller must exclude mutations for the full
    /// operation. Returns the exact deleted count, including zero for an empty
    /// range without publication. A nonmatch declines before any deletion.
    /// Unsupported, ineligible and stale requests also decline; construction
    /// and publication exceptions have the same no-retry contract as above.
    virtual std::optional<size_t>
    tryDeleteRangeIfAll(const ScanRange & /*range*/, const KeyPredicate & /*allMatch*/)
    {
        return std::nullopt;
    }

    /// Remove a batch of records under a single lock acquisition. Keys absent
    /// from the storage are ignored.
    /// @return The number of records actually removed.
    virtual size_t delBatch(const DBKey *keys, size_t count) noexcept
    {
        // Base storages get the semantics without the batching win
        size_t sizeBefore = size();
        for (size_t i = 0; i < count; i++)
            del(keys[i]);
        return sizeBefore - size();
    }

    /// Write a batch of records under a single lock acquisition, with the same
    /// per-record semantics as set(). Batches sorted in ascending key order
    /// allow storages to insert with amortized-constant cost.
    virtual void
    setBatch(const std::pair<DBKey, DBRecord> *entries, size_t count, DBRecordMask mask) noexcept
    {
        for (size_t i = 0; i < count; i++)
            set(entries[i].first, entries[i].second, mask);
    }
};

/// The base exception class for a db storage error.
class DBStorageError : public ::std::runtime_error
{
public:
    DBStorageError(::std::string message) : ::std::runtime_error(message) {}
};

class DBStorageCorruptedRecordError : public DBStorageError
{
public:
    DBStorageCorruptedRecordError(::std::string storageName, ::std::string message)
        : DBStorageError(storageName + ": corrupted database record"
                         + (message.empty() ? std::string {} : " (" + message + ")"))
    {}
};

inline void requireHealthy(const DBStorage &storage)
{
    if (storage.hasError())
        throw DBStorageError("Database storage operation failed");
}

}  // namespace Database
