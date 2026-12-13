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

#include "dbarena.h"
#include "dbstorage.h"

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <vector>

namespace Database {

/// CompactDBKey is a compact version of database key, which requires less memory
/// by allocating only the needed stone positions and optional overlay text.
/// The payload is uniquely owned, so keys are move-only.
struct CompactDBKey
{
    Rule     rule;
    int8_t   boardWidth;
    int8_t   boardHeight;
    Color    sideToMove;
    uint16_t numBlackStones;
    uint16_t numWhiteStones;

    explicit CompactDBKey(const DBKey &key, std::string_view text = {});
    CompactDBKey(CompactDBKey &&key) noexcept = default;
    CompactDBKey &operator=(CompactDBKey &&key) noexcept = default;
    explicit CompactDBKey(Rule                        rule,
                          int                         width,
                          int                         height,
                          Color                       sideToMove,
                          uint16_t                    numBlackStones,
                          uint16_t                    numWhiteStones,
                          std::unique_ptr<StonePos[]> stones)
        : rule(rule)
        , boardWidth(width)
        , boardHeight(height)
        , sideToMove(sideToMove)
        , numBlackStones(numBlackStones)
        , numWhiteStones(numWhiteStones)
        , stones(std::move(stones))
    {}
    explicit operator DBKey() const;

    const StonePos *blackStonesBegin() const { return stones.get(); }
    const StonePos *blackStonesEnd() const { return stones.get() + numBlackStones; }
    const StonePos *whiteStonesBegin() const { return stones.get() + numBlackStones; }
    const StonePos *whiteStonesEnd() const
    {
        return stones.get() + numBlackStones + numWhiteStones;
    }

    /// Equal comparator of two database key.
    friend bool operator==(const CompactDBKey &a, const CompactDBKey &b)
    {
        return databaseKeyCompare(a, b) == 0;
    }

private:
    friend class YXDBStorage;

    /// Active overlay text can replace this allocation under the writer lock.
    /// Comparator-visible metadata and stone bytes always remain unchanged.
    mutable std::unique_ptr<StonePos[]> stones;

    static std::unique_ptr<StonePos[]> allocatePayload(size_t stoneCount, size_t textCapacity);
    char *textData() const
    {
        return reinterpret_cast<char *>(stones.get() + numBlackStones + numWhiteStones);
    }
    size_t replaceText(std::string_view text, size_t oldCapacity) const;
    bool   shrinkToKey() const noexcept;
};

struct CompactDBKeyCmp
{
    using is_transparent = void;

    /// Less comparator of two database key.
    bool operator()(const CompactDBKey &a, const CompactDBKey &b) const
    {
        return databaseKeyCompare(a, b) < 0;
    }

    /// Heterogeneous comparasion between compact database key and normal database key.
    bool operator()(const CompactDBKey &a, const DBKey &b) const
    {
        return databaseKeyCompare(a, b) < 0;
    }
    bool operator()(const DBKey &a, const CompactDBKey &b) const
    {
        return databaseKeyCompare(a, b) < 0;
    }
};
#if defined(RAPFI_YXDB_TEST_HOOKS)
namespace YXDBDetail {

void throwOnNextPrimaryPublishForTesting() noexcept;
void setMergePublicationHookForTesting(std::function<void()> hook);

}  // namespace YXDBDetail
#endif

/// YXDBStorage implements DBStorage interface for the Yixin-Database file format.
///
/// In memory the storage is an immutable front-coded arena base (built once at
/// load time or by compaction), compact arena-deletion bits, and ordered mutation
/// overlays: newer entries shadow older entries and tombstones hide them. Reads merge these logically;
/// flush() retains bounded sparse generations or compacts them into a new arena.
/// Record operations share one shared_mutex; flush snapshots under that mutex
/// and serializes outside it while new mutations continue in the active overlay.
class YXDBStorage : public DBStorage
{
public:
    /// Creates a yixin database storage instance by opening the database file.
    /// When neither the file nor its recovery backup exists, the storage starts
    /// empty and the first successful save creates the file.
    /// @param filePath The path of the database.
    /// @param compressedSave Enables LZ4-compressed file saving.
    /// @param saveOnClose Whether to save when YXDB is destroyed.
    /// @param numBackupsOnSave How many previous versions to keep when saving: the
    ///     current file is preserved in a '_bak<N>' rotation chain without removing
    ///     the live primary before its replacement is ready.
    /// @param compressionLevel LZ4 save level in [0, 12]; ignored for uncompressed
    ///     saves. Defaults to 3 (high compression); 0-2 select fast compression.
    /// @note Throws DBStorageError if failed to open the file.
    YXDBStorage(std::filesystem::path filePath,
                bool                  compressedSave,
                bool                  saveOnClose,
                int                   numBackupsOnSave = 1,
                bool                  ignoreCorrupted  = false,
                int                   compressionLevel = 3);
    /// Close the yixin database. With saveOnClose, unsaved records are flushed to
    /// file; a load that only needs repair is not rewritten without an explicit flush.
    virtual ~YXDBStorage();

    /// Returns the current file path.
    std::filesystem::path getOpenedFilePath() const { return filePath; }

    // -------------------------------------------------------------------
    // Implements the DBStorage interface
    bool   get(const DBKey &key, DBRecord &record, DBRecordMask mask) noexcept override;
    void   withReadAccess(const std::function<void(const ReadAccess &)> &read) override;
    void   set(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept override;
    void   del(const DBKey &key) noexcept override;
    bool   flush() noexcept override;
    size_t size() noexcept override;
    Cursor scan(Cursor                                   cursor,
                size_t                                   count,
                std::vector<std::pair<DBKey, DBRecord>> &out) noexcept override;
    void   scanRange(const DBKey &startKey,
                     const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept override;
    void   scanRange(const DBKey                                                   &startKey,
                     DBRecordMask                                                   mask,
                     const std::function<ScanAction(const DBKeyView &)>             &select,
                     const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept override;
    std::vector<ScanRange>
    partitionScanRange(const DBKey &startKey, const DBKey *endKey, size_t maxRanges) noexcept override;
    void   scanRange(const ScanRange                                               &range,
                     DBRecordMask                                                   mask,
                     const std::function<ScanAction(const DBKeyView &)>             &select,
                     const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept override;
    std::optional<size_t> tryPopulateEmptySorted(const SortedRecordProducer &produce) override;
    std::optional<size_t> tryMergeSorted(const SortedRecordProducer &produce) override;
    std::optional<size_t>
    tryMergeSorted(const SortedRecordProducer &produce,
                   const SortedRecordConflictResolver &resolve,
                   const SortedMergeOptions &options) override;
    size_t delBatch(const DBKey *keys, size_t count) noexcept override;
    void   setBatch(const std::pair<DBKey, DBRecord> *entries,
                    size_t                            count,
                    DBRecordMask                      mask) noexcept override;
    // -------------------------------------------------------------------

private:
    /// Monotonic tombstones indexed by the exact immutable arena's ordinals.
    /// Resurrections live in overlays and never clear their old arena bit.
    struct ArenaDeletions
    {
        std::vector<uint64_t> words;
        size_t                count = 0;

        bool test(uint64_t index) const noexcept
        {
            return (words[index / 64] & (uint64_t(1) << (index % 64))) != 0;
        }
    };

    /// One overlay slot: the mutated record, whether the same key also exists
    /// in the lower immutable view (a tombstone always does), and whether it
    /// is a tombstone.
    struct OverlayValue
    {
        DBLabel      label;
        DBValue      value;
        DBDepthBound depthbound;
        bool         inBase;
        bool         tombstone;
        size_t       textSize;
        size_t       textCapacity;

        OverlayValue(const DBRecord &record, bool inBase, bool tombstone);
        /// Paired with a key payload copied at its exact text length.
        OverlayValue(const OverlayValue &other, bool inBase);
        std::string_view text(const CompactDBKey &key) const
        {
            return {key.textData(), textSize};
        }
        void readRecord(const CompactDBKey &key,
                        DBRecord           &record,
                        DBRecordMask        mask) const;
        bool update(const CompactDBKey &key, const DBRecord &record, DBRecordMask mask);
        void eraseRecord(const CompactDBKey &key) noexcept;
    };
    using OverlayMap = std::map<CompactDBKey, OverlayValue, CompactDBKeyCmp>;
    static size_t overlayEntryBytes(const CompactDBKey &key)
    {
        return sizeof(OverlayMap::value_type) + 4 * sizeof(void *)
               + (key.numBlackStones + key.numWhiteStones) * sizeof(StonePos);
    }
    std::vector<const OverlayMap *> overlayViewsLocked() const;
    /// Ascending iteration over the merged (base + overlay) view; defined in
    /// yxdbstorage.cpp.
    class MergeIterator;

    std::filesystem::path filePath;
    std::shared_ptr<const DBArena> base = std::make_shared<DBArena>();
    std::shared_ptr<ArenaDeletions> baseDeletions;
    /// flush() borrows the bitmap without copying it. Concurrent deletions use
    /// keyed overlay tombstones until every snapshot owner has been released.
    bool deletionsFrozenForFlush = false;
    /// Frozen overlay generations are ordered oldest to newest. flush() moves
    /// the active map into a generation in O(1); reads merge all generations,
    /// while new mutations continue in the active map.
    std::vector<std::shared_ptr<const OverlayMap>> frozenOverlays;
    OverlayMap                                    overlay;
    size_t                                        logicalSize = 0;
    /// Reject prepared copies after a mutation or physical layer replacement.
    uint64_t          mutationGeneration = 0;
    std::shared_mutex mutex;
    /// Serializes file replacement while the database mutex is deliberately
    /// released for snapshot encoding and compression.
    std::mutex flushMutex;
    int        numBackupsOnSave;
    int        compressionLevel;
    bool       compressedSave;
    bool       saveOnClose;
    bool       dirty;
    /// Loaded label repairs need an explicit flush, without making open/close save.
    bool pendingLoadRepair = false;
    /// True after D was accepted without a competing permissive-recovery B, was
    /// published with its complete size verified, or was restored from this
    /// instance's exact old replacement backup. A later save must sync D before
    /// this known provenance permits stale artifacts to be retired.
    bool canonicalFileValidated = false;

    size_t sizeLocked() const { return logicalSize; }
    bool   containsLocked(const DBKey &key) const noexcept;
    /// Lookup below the active overlay. arenaIndex is assigned only when the
    /// newest visible record comes from the immutable arena.
    /// A non-null arenaIndexHint supplies only a physical arena lookup result:
    /// -1 means absent; nonnegative values are ordinals in the current base.
    bool lookupLowerLocked(const DBKey &key,
                           DBRecord    *record,
                           DBRecordMask mask,
                           int64_t     *arenaIndex = nullptr,
                           const int64_t *arenaIndexHint = nullptr) const noexcept;
    /// Returns true if a record was inserted or changed.
    bool   setLocked(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept;
    /// Returns true if the key existed and was removed.
    bool   delLocked(const DBKey &key, const int64_t *arenaIndexHint = nullptr) noexcept;
    std::optional<size_t>
    tryMergeSortedImpl(const SortedRecordProducer &produce,
                       const SortedRecordConflictResolver &resolve,
                       const SortedMergeOptions &options);
    /// Physically merge an immutable base and overlay snapshot into a fresh arena.
    static std::shared_ptr<const DBArena>
    buildMergedArena(const DBArena                       &base,
                     const std::vector<const OverlayMap *> &overlays,
                     size_t                               expectedSize,
                     const ArenaDeletions                *deletions);

    /// Loads all data from current stream into memory.
    void load(std::istream &is, bool ignoreCorrupted);
    /// Save one immutable snapshot in V2 using its captured visible-record count.
    void save(std::ostream                         &os,
              const DBArena                       &base,
              const std::vector<const OverlayMap *> &overlays,
              size_t                                snapshotSize,
              bool                                  overlap = false,
              const ArenaDeletions                 *deletions = nullptr,
              size_t                                workerCount = 1);
};

}  // namespace Database
