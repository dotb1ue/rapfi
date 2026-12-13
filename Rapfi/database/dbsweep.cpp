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

#include "dbsweep.h"

#include "dbconfig.h"
#include "rapfidbstorage.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    #include <condition_variable>
    #include <deque>
    #include <mutex>
    #include <thread>
#endif

namespace {

using namespace Database;

DBKeyView passTwin(DBKeyView key)
{
    key.sideToMove = ~key.sideToMove;
    return key;
}

size_t boundWorkerCount(size_t requested)
{
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    return std::min(std::max(size_t(1), requested),
                    size_t(std::max(1u, std::thread::hardware_concurrency())));
#else
    return 1;
#endif
}

/// Reuse a bounded worker group across all plies of one operation. Workers
/// claim small index chunks, and run() joins the layer before the caller may
/// change its candidate list, fate maps, or storage. The caller also does work.
class SweepWorkers
{
public:
    explicit SweepWorkers(size_t maxWorkers) : maxWorkers(boundWorkerCount(maxWorkers)) {}

    ~SweepWorkers()
    {
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto &worker : workers)
            worker.join();
#endif
    }

    size_t limit() const { return maxWorkers; }

    void run(size_t                                     count,
             size_t                                     chunkSize,
             const std::function<void(size_t, size_t)> &work,
             size_t                                     minItemsPerWorker = 256)
    {
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        // Thread launch and wakeup cost more than the smallest sweep layers.
        size_t active = std::min(maxWorkers, count / minItemsPerWorker);
        if (active > 1) {
            while (workers.size() < active - 1) {
                size_t seenGeneration = generation, workerIndex = workers.size();
                workers.emplace_back([this, seenGeneration, workerIndex]() mutable {
                    std::unique_lock<std::mutex> lock(mutex);
                    for (;;) {
                        ready.wait(lock,
                                   [&]() { return stopping || generation != seenGeneration; });
                        if (stopping)
                            return;
                        seenGeneration = generation;
                        lock.unlock();
                        if (workerIndex < activeWorkers)
                            executeChunks();
                        lock.lock();
                        if (--remaining == 0)
                            finished.notify_one();
                    }
                });
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                task          = work;
                itemCount     = count;
                chunk         = chunkSize;
                remaining     = workers.size();
                activeWorkers = active - 1;
                error         = nullptr;
                next.store(0, std::memory_order_relaxed);
                cancelled.store(false, std::memory_order_relaxed);
                generation++;
            }
            ready.notify_all();
            executeChunks();
            {
                std::unique_lock<std::mutex> lock(mutex);
                finished.wait(lock, [&]() { return remaining == 0; });
                task = nullptr;
                if (error)
                    std::rethrow_exception(error);
            }
            return;
        }
#endif
        work(0, count);
    }

private:
    const size_t maxWorkers;
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    std::vector<std::thread>            workers;
    std::mutex                          mutex;
    std::condition_variable             ready, finished;
    std::function<void(size_t, size_t)> task;
    std::atomic<size_t>                 next {0};
    std::atomic<bool>                   cancelled {false};
    size_t                              itemCount = 0, chunk = 1;
    size_t                              generation = 0, remaining = 0;
    size_t                              activeWorkers = 0;
    bool                                stopping      = false;
    std::exception_ptr                  error;

    void executeChunks()
    {
        try {
            while (!cancelled.load(std::memory_order_relaxed)) {
                size_t begin = next.fetch_add(chunk, std::memory_order_relaxed);
                if (begin >= itemCount)
                    break;
                task(begin, std::min(begin + chunk, itemCount));
            }
        }
        catch (...) {
            cancelled.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex);
            if (!error)
                error = std::current_exception();
        }
    }
#endif
};

/// 512-bit board-occupancy set: enough for the largest supported board
/// (22x22 = 484 cells). Cells are indexed with a fixed stride independent of
/// the actual board size, so bitmaps of the same position always compare equal.
struct StoneBitmap
{
    uint64_t bits[8] = {};

    void add(int x, int y)
    {
        unsigned idx = (unsigned)y * MAX_BOARD_SIZE + (unsigned)x;
        bits[idx >> 6] |= uint64_t(1) << (idx & 63);
    }

    /// True if every stone of rhs is also present in this bitmap.
    bool contains(const StoneBitmap &rhs) const
    {
        uint64_t uncovered = 0;
        for (int i = 0; i < 8; i++)
            uncovered |= rhs.bits[i] & ~bits[i];
        return uncovered == 0;
    }
};

/// The branch root's per-color stone sets under one symmetry transform.
struct RootImage
{
    StoneBitmap black, white;
};

/// The default candidate test of one branch sweep: an entry is a descendant of the
/// branch root iff it lies in the root's (rule, w, h) section, its stones are
/// a per-color superset of some symmetry image of the root, and its stone
/// counts and side to move are consistent with strict alternation from the
/// root. This is a no-pass predicate on the resulting key; it does not
/// reconstruct the position's pass history.
class BranchMatcher
{
public:
    explicit BranchMatcher(const DBKey &rootKey,
                           BranchScope scope = BranchScope::StrictAlternation)
        : root(rootKey)
        , scope(scope)
    {
        // Images use the same square-board transform as toSmallestDBKey, so
        // the match set is exactly the canonicalization orbit of the root
        // position. An image with a transformed stone falling outside the
        // board cannot have stored supersets and is dropped.
        for (int trans = IDENTITY; trans < TRANS_NB; trans++) {
            RootImage image;
            bool      valid = true;

            auto addStones = [&](const StonePos *begin, const StonePos *end, StoneBitmap &bitmap) {
                for (const StonePos *stone = begin; stone < end && valid; stone++) {
                    Pos transformed = applyTransform(Pos {stone->x, stone->y},
                                                     rootKey.boardWidth,
                                                     (TransformType)trans);
                    int x = transformed.x(), y = transformed.y();
                    if ((unsigned)x >= (unsigned)rootKey.boardWidth
                        || (unsigned)y >= (unsigned)rootKey.boardHeight)
                        valid = false;
                    else
                        bitmap.add(x, y);
                }
            };

            addStones(rootKey.blackStonesBegin(), rootKey.blackStonesEnd(), image.black);
            addStones(rootKey.whiteStonesBegin(), rootKey.whiteStonesEnd(), image.white);
            if (valid)
                images.push_back(image);
        }
    }

    bool inSection(const DBKeyView &key) const
    {
        return key.rule == root.rule && key.boardWidth == root.boardWidth
               && key.boardHeight == root.boardHeight;
    }

    bool isCandidate(const DBKeyView &key) const
    {
        if (scope == BranchScope::IncludePass) {
            if (key.numStones() < root.numStones() || databaseKeyCompare(key, root) == 0)
                return false;
        }
        else {
            if (key.numStones() <= root.numStones())
                return false;

            // Strict-alternation consistency of the added stones and side to move
            int  addedBlack = (int)key.numBlackStones - (int)root.numBlackStones;
            int  addedWhite = (int)key.numWhiteStones - (int)root.numWhiteStones;
            bool alternates = root.sideToMove == BLACK
                                  ? (addedBlack == addedWhite && key.sideToMove == BLACK)
                                        || (addedBlack == addedWhite + 1 && key.sideToMove == WHITE)
                                  : (addedWhite == addedBlack && key.sideToMove == WHITE)
                                        || (addedWhite == addedBlack + 1 && key.sideToMove == BLACK);
            if (!alternates)
                return false;
        }

        StoneBitmap black, white;
        for (const StonePos *s = key.blackStonesBegin(); s < key.blackStonesEnd(); s++)
            black.add(s->x, s->y);
        for (const StonePos *s = key.whiteStonesBegin(); s < key.whiteStonesEnd(); s++)
            white.add(s->x, s->y);

        for (const RootImage &image : images) {
            if (black.contains(image.black) && white.contains(image.white))
                return true;
        }
        return false;
    }

    /// Synthetic scan start: the smallest possible key of the root's
    /// (rule, w, h) section at the requested stone count. All-zero stone
    /// bytes, a zero black count and BLACK to move are the minimum suffix.
    DBKey scanStartKey(int stoneCount) const
    {
        DBKey startKey;
        startKey.rule           = root.rule;
        startKey.boardWidth     = root.boardWidth;
        startKey.boardHeight    = root.boardHeight;
        startKey.sideToMove     = BLACK;
        startKey.numBlackStones = 0;
        startKey.numWhiteStones = stoneCount;
        std::fill(startKey.stones, startKey.stones + stoneCount, StonePos {0, 0});
        return startKey;
    }

    /// The first possible key of the next (rule, w, h) section.
    DBKey scanEndKey() const
    {
        DBKey endKey = scanStartKey(0);
        endKey.boardHeight++;
        return endKey;
    }

private:
    const DBKey           &root;
    const BranchScope      scope;
    std::vector<RootImage> images;
};

/// Base the serial cutoff on physical scan work, not the number of matches:
/// sparse branches still need to inspect every key in the requested range.
std::vector<DBStorage::ScanRange>
planScanRanges(DBStorage &storage, const DBKey &startKey, const DBKey &endKey, size_t workerLimit)
{
    requireHealthy(storage);
    constexpr size_t MinEntriesPerRange = 8192;
    const size_t     maxRanges          = workerLimit <= std::numeric_limits<size_t>::max() / 4
                                              ? workerLimit * 4
                                              : std::numeric_limits<size_t>::max();
    auto             ranges             = storage.partitionScanRange(startKey, &endKey, 1);
    requireHealthy(storage);
    size_t           work               = 0;
    for (const auto &range : ranges)
        work += std::min(std::numeric_limits<size_t>::max() - work, range.estimatedEntries);
    size_t desired = std::min(maxRanges, std::max(size_t(1), work / MinEntriesPerRange));
    if (desired > 1)
        ranges = storage.partitionScanRange(startKey, &endKey, desired);
    requireHealthy(storage);
    return ranges;
}

/// Limit the scheduling sample to four range starts and 256 visible keys per range;
/// sampling reads keys only and includes nonmatches in its denominator.
bool hasSparseBranchSample(DBStorage                               &storage,
                           const BranchMatcher                     &matcher,
                           const std::vector<DBStorage::ScanRange> &ranges)
{
    requireHealthy(storage);
    const size_t count   = std::min(size_t(4), ranges.size());
    size_t       sampled = 0, matches = 0;
    for (size_t i = 0; i < count; i++) {
        // Quartile starts keep sample ranks stable across partition counts.
        size_t index = i * ranges.size() / count;
        size_t seen  = 0;
        storage.scanRange(
            ranges[index],
            RECORD_MASK_NONE,
            [&](const DBKeyView &key) {
                if (!matcher.inSection(key))
                    return DBStorage::ScanAction::Stop;
                sampled++;
                matches += matcher.isCandidate(key);
                return ++seen >= 256 ? DBStorage::ScanAction::Stop : DBStorage::ScanAction::Skip;
            },
            [](const DBKeyView &, const DBRecord &) { return true; });
        requireHealthy(storage);
    }
    // Empty sampled ranges do not prove that unsampled ranges are empty.
    return sampled && matches * 8 < sampled;
}

/// Matched descendants, stored compactly (all stones in one shared arena):
/// a branch can hold millions of keys and full DBKeys would cost ~1 KB each.
/// The label/value/depthbound fields feed the delete filter of a filtered
/// sweep; the scan visitor must not call back into the storage, so they are
/// captured here.
struct CandidateList
{
    struct Candidate
    {
        size_t       stoneOffset;
        uint16_t     numBlackStones;
        uint16_t     numWhiteStones;
        Color        sideToMove;
        DBLabel      label;
        DBValue      value;
        DBDepthBound depthbound;
        bool         hasPassParent = false;
    };

    std::vector<Candidate> candidates;
    std::vector<StonePos>  stoneArena;
    Rule                   rule;
    int8_t                 boardWidth;
    int8_t                 boardHeight;
    bool                   allEntriesMatched = true;

    explicit CandidateList(const DBKey &sectionKey)
        : rule(sectionKey.rule)
        , boardWidth(sectionKey.boardWidth)
        , boardHeight(sectionKey.boardHeight)
    {}

    void add(const DBKeyView &key, const DBRecord &record, bool hasPassParent = false)
    {
        candidates.push_back({stoneArena.size(),
                              key.numBlackStones,
                              key.numWhiteStones,
                              key.sideToMove,
                              record.label,
                              record.value,
                              record.depthbound,
                              hasPassParent});
        stoneArena.insert(stoneArena.end(), key.blackStonesBegin(), key.whiteStonesEnd());
    }

    void append(CandidateList &&other)
    {
        allEntriesMatched = allEntriesMatched && other.allEntriesMatched;
        for (auto &candidate : other.candidates) {
            candidate.stoneOffset += stoneArena.size();
            candidates.push_back(candidate);
        }
        stoneArena.insert(stoneArena.end(), other.stoneArena.begin(), other.stoneArena.end());
    }

    DBKeyView view(const Candidate &c) const
    {
        return {rule,
                boardWidth,
                boardHeight,
                c.sideToMove,
                c.numBlackStones,
                c.numWhiteStones,
                stoneArena.data() + c.stoneOffset};
    }

    DBKey materialize(const Candidate &c) const { return DBKey(view(c)); }
};

/// Opposite-side keys with identical stone bytes and color split are adjacent,
/// BLACK first. Keep owning bytes and candidate indices across callbacks and arena growth.
class PassParentTracker
{
public:
    explicit PassParentTracker(bool enabled) : enabled(enabled) {}

    void observe(const DBKeyView &key, bool matched, CandidateList &list)
    {
        currentHasPassParent = false;
        if (!enabled)
            return;

        const size_t candidate = matched ? list.candidates.size() : NoCandidate;
        if (!sawVisible && key.sideToMove == WHITE)
            firstWhiteCandidate = candidate;
        sawVisible = true;
        lastBlackCandidate = key.sideToMove == BLACK ? candidate : NoCandidate;

        if (key.sideToMove == BLACK) {
            previousBlack.rule           = key.rule;
            previousBlack.boardWidth     = key.boardWidth;
            previousBlack.boardHeight    = key.boardHeight;
            previousBlack.sideToMove     = BLACK;
            previousBlack.numBlackStones = key.numBlackStones;
            previousBlack.numWhiteStones = key.numWhiteStones;
            std::copy(key.stones, key.stones + key.numStones(), previousBlack.stones);
            previousBlackCandidate = candidate;
            havePreviousBlack      = true;
            return;
        }
        if (havePreviousBlack) {
            DBKeyView twin = passTwin(keyView(previousBlack));
            if (databaseKeyCompare(twin, key) == 0) {
                currentHasPassParent = true;
                if (previousBlackCandidate != NoCandidate)
                    list.candidates[previousBlackCandidate].hasPassParent = true;
            }
        }
        havePreviousBlack = false;
    }

    bool hasPassParent() const { return currentHasPassParent; }

    /// Only a first WHITE or last BLACK visible candidate can have its twin
    /// outside this range. Call after every source scan has released its lock.
    void resolveBoundaries(DBStorage &storage, CandidateList &list) const
    {
        requireHealthy(storage);
        if (!enabled
            || (firstWhiteCandidate == NoCandidate && lastBlackCandidate == NoCandidate))
            return;
        storage.withReadAccess([&](const DBStorage::ReadAccess &reader) {
            for (size_t index : {firstWhiteCandidate, lastBlackCandidate}) {
                if (index == NoCandidate || list.candidates[index].hasPassParent)
                    continue;
                DBKey parent      = list.materialize(list.candidates[index]);
                parent.sideToMove = ~parent.sideToMove;
                if (reader.contains(parent))
                    list.candidates[index].hasPassParent = true;
            }
        });
        requireHealthy(storage);
    }

private:
    static constexpr size_t NoCandidate = std::numeric_limits<size_t>::max();
    const bool              enabled;
    DBKey                   previousBlack {};
    size_t                  previousBlackCandidate = NoCandidate;
    size_t                  firstWhiteCandidate = NoCandidate, lastBlackCandidate = NoCandidate;
    bool                    sawVisible = false, havePreviousBlack = false;
    bool                    currentHasPassParent = false;
};

/// A completed small source stream can serve a later destination fallback
/// without scanning the source again. Partial streams are never replayable.
class CopyReplayCache
{
public:
    explicit CopyReplayCache(const DBKey &rootKey) : keys(rootKey) {}

    template <typename Producer>
    void produce(const Producer &rawProduce, const DBStorage::SortedRecordSink &sink)
    {
        if (state == State::Disabled) {
            rawProduce(sink);
            return;
        }
        try {
            if (state == State::Complete) {
                for (size_t i = 0; i < records.size(); i++)
                    if (!sink(keys.view(keys.candidates[i]), records[i])) {
                        disable();
                        return;
                    }
                return;
            }
            rawProduce([&](const DBKeyView &key, const DBRecord &record) {
                bool accepted = sink(key, record);
                if (!accepted)
                    disable();
                else if (state == State::Recording)
                    capture(key, record);
                return accepted;
            });
            if (state == State::Recording)
                state = State::Complete;
        }
        catch (...) {
            disable();
            throw;
        }
    }

private:
    enum class State { Recording, Complete, Disabled };
    static constexpr size_t MaxBytes = 8 * 1024 * 1024;

    CandidateList         keys;
    std::vector<DBRecord> records;
    size_t                textBytes = 0;
    State                 state     = State::Recording;

    void disable() noexcept
    {
        state = State::Disabled;
        std::vector<CandidateList::Candidate>().swap(keys.candidates);
        std::vector<StonePos>().swap(keys.stoneArena);
        std::vector<DBRecord>().swap(records);
        textBytes = 0;
    }

    bool fits(size_t candidates, size_t stones, size_t recordCount, size_t text) const
    {
        size_t remaining = MaxBytes - sizeof(*this);
        auto   charge    = [&](size_t count, size_t elementSize) {
            if (count > remaining / elementSize)
                return false;
            remaining -= count * elementSize;
            return true;
        };
        return charge(candidates, sizeof(CandidateList::Candidate))
               && charge(stones, sizeof(StonePos)) && charge(recordCount, sizeof(DBRecord))
               && text <= remaining;
    }

    template <typename T>
    static size_t nextCapacity(const std::vector<T> &items, size_t required)
    {
        return required <= items.capacity()
                   ? items.capacity()
                   : std::max(required, std::max(size_t(16), items.capacity() * 2));
    }

    void capture(const DBKeyView &key, const DBRecord &record) noexcept
    {
        // Include string terminators and conservatively charge inline text too.
        // All retained vector capacities are checked before the packed append.
        if (record.text.capacity() >= MaxBytes || textBytes > MaxBytes - record.text.capacity() - 1) {
            disable();
            return;
        }
        const size_t prospectiveText = textBytes + record.text.capacity() + 1;
        const size_t candidateCount  = nextCapacity(keys.candidates, keys.candidates.size() + 1);
        const size_t stoneCount      =
            nextCapacity(keys.stoneArena, keys.stoneArena.size() + key.numStones());
        const size_t recordCount = nextCapacity(records, records.size() + 1);
        if (!fits(candidateCount, stoneCount, recordCount, prospectiveText)) {
            disable();
            return;
        }
        try {
            keys.candidates.reserve(candidateCount);
            keys.stoneArena.reserve(stoneCount);
            records.reserve(recordCount);
            if (!fits(keys.candidates.capacity(),
                      keys.stoneArena.capacity(),
                      records.capacity(),
                      prospectiveText)) {
                disable();
                return;
            }
            DBRecord owned(record);
            if (owned.text.capacity() >= MaxBytes
                || textBytes > MaxBytes - owned.text.capacity() - 1
                || !fits(keys.candidates.capacity(),
                         keys.stoneArena.capacity(),
                         records.capacity(),
                         textBytes + owned.text.capacity() + 1)) {
                disable();
                return;
            }
            const size_t retainedText = owned.text.capacity() + 1;
            keys.add(key, record);
            records.push_back(std::move(owned));
            textBytes += retainedText;
        }
        catch (...) {
            // Cache ownership is optional; its allocation failure must not
            // escape a source scan's noexcept callback or stop the copy.
            disable();
        }
    }
};

/// Scan partitions already follow global key order. Retain their packed
/// storage and index each work chunk once instead of copying a whole ply.
struct CandidateLayer
{
    std::vector<CandidateList> partitions;
    std::vector<size_t>        partitionEnds;
    bool                       allEntriesMatched = true;

    void indexPartitions()
    {
        partitionEnds.reserve(partitions.size());
        size_t count = 0;
        for (const auto &partition : partitions) {
            count += partition.candidates.size();
            partitionEnds.push_back(count);
            allEntriesMatched = allEntriesMatched && partition.allEntriesMatched;
        }
    }

    size_t size() const { return partitionEnds.empty() ? 0 : partitionEnds.back(); }

    struct Entry
    {
        const CandidateList            &list;
        const CandidateList::Candidate &candidate;

        DBKeyView view() const { return list.view(candidate); }
    };

    Entry at(size_t index) const
    {
        size_t partitionIndex =
            std::upper_bound(partitionEnds.begin(), partitionEnds.end(), index)
            - partitionEnds.begin();
        size_t localIndex = index - (partitionIndex ? partitionEnds[partitionIndex - 1] : 0);
        const auto &list  = partitions[partitionIndex];
        return {list, list.candidates[localIndex]};
    }

    template <typename Visitor>
    void forEachRange(size_t begin, size_t end, const Visitor &visit) const
    {
        size_t partitionIndex = std::upper_bound(partitionEnds.begin(), partitionEnds.end(), begin)
                                - partitionEnds.begin();
        while (begin < end) {
            const size_t partitionBegin = partitionIndex ? partitionEnds[partitionIndex - 1] : 0;
            const size_t localBegin     = begin - partitionBegin;
            const size_t rangeEnd       = std::min(end, partitionEnds[partitionIndex]);
            visit(partitions[partitionIndex], localBegin, rangeEnd - partitionBegin, begin);
            begin = rangeEnd;
            partitionIndex++;
        }
    }
};

/// Scan and collect one stone-count group. Keeping only one ply materialized
/// bounds memory and lets filtered sweeps stop before reading unreachable
/// deeper groups.
CandidateLayer collectDescendantsAtCount(DBStorage           &storage,
                                         const BranchMatcher &matcher,
                                         const DBKey         &rootKey,
                                         int                  stoneCount,
                                         DBRecordMask         recordMask,
                                         SweepWorkers        &workers,
                                         bool                 trackPassParents,
                                         bool                 requireProbeableFields = false)
{
    requireHealthy(storage);
    CandidateLayer layer;
    auto select = [&](CandidateList     &selected,
                      PassParentTracker &passParents,
                      const DBKeyView   &key) {
        if (!matcher.inSection(key) || key.numStones() != stoneCount)
            return DBStorage::ScanAction::Stop;
        if (requireProbeableFields) {
            // This filtered path cannot probe invalid fields. Check before
            // bitmap insertion or copying a borrowed key into fixed storage.
            if ((key.sideToMove != BLACK && key.sideToMove != WHITE)
                || key.numStones() > MAX_MOVES)
                return DBStorage::ScanAction::Skip;
            for (const StonePos *stone = key.blackStonesBegin(); stone < key.whiteStonesEnd();
                 stone++)
                if ((unsigned)stone->x >= (unsigned)key.boardWidth
                    || (unsigned)stone->y >= (unsigned)key.boardHeight)
                    return DBStorage::ScanAction::Skip;
        }
        bool matched               = matcher.isCandidate(key);
        selected.allEntriesMatched = selected.allEntriesMatched && matched;
        passParents.observe(key, matched, selected);
        return matched ? DBStorage::ScanAction::Visit : DBStorage::ScanAction::Skip;
    };
    auto scan = [&](const auto &start, CandidateList &list, PassParentTracker &passParents,
                    std::exception_ptr &error) {
        storage.scanRange(
            start,
            recordMask,
            [&](const DBKeyView &key) {
                try {
                    return select(list, passParents, key);
                }
                catch (...) {
                    error = std::current_exception();
                    return DBStorage::ScanAction::Stop;
                }
            },
            [&](const DBKeyView &key, const DBRecord &record) {
                try {
                    list.add(key, record, passParents.hasPassParent());
                }
                catch (...) {
                    error = std::current_exception();
                    return false;
                }
                return true;
            });
    };
    auto scanSerial = [&](const auto &start) {
        auto &list = layer.partitions.emplace_back(rootKey);
        PassParentTracker passParents(trackPassParents);
        std::exception_ptr error;
        scan(start, list, passParents, error);
        if (error)
            std::rethrow_exception(error);
        requireHealthy(storage);
        passParents.resolveBoundaries(storage, list);
    };
    if (workers.limit() == 1) {
        scanSerial(matcher.scanStartKey(stoneCount));
        layer.indexPartitions();
        return layer;
    }

    auto ranges = planScanRanges(storage,
                                 matcher.scanStartKey(stoneCount),
                                 matcher.scanStartKey(stoneCount + 1),
                                 workers.limit());
    if (ranges.size() <= 1) {
        if (!ranges.empty())
            scanSerial(ranges.front());
        layer.indexPartitions();
        return layer;
    }
    auto &partitions = layer.partitions;
    std::vector<PassParentTracker> passParents;
    std::vector<std::exception_ptr> errors(ranges.size());
    partitions.reserve(ranges.size());
    passParents.reserve(ranges.size());
    for (size_t i = 0; i < ranges.size(); i++) {
        partitions.emplace_back(rootKey);
        passParents.emplace_back(trackPassParents);
    }
    workers.run(
        ranges.size(),
        1,
        [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++)
                scan(ranges[i], partitions[i], passParents[i], errors[i]);
        },
        1);
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
    requireHealthy(storage);

    // All scan callbacks and source reader locks have finished before the
    // boundary probes, further parent lookups, or ordered storage mutations.
    for (size_t i = 0; i < partitions.size(); i++)
        passParents[i].resolveBoundaries(storage, partitions[i]);
    layer.indexPartitions();
    return layer;
}

struct SparseDeletePlan
{
    CandidateList        list;
    std::vector<uint8_t> allEntriesMatched;

    explicit SparseDeletePlan(const DBKey &rootKey)
        : list(rootKey)
        , allEntriesMatched(rootKey.boardWidth * rootKey.boardHeight + 1, 1)
    {}
};

/// Sparse unfiltered branches share one section scan. The sample only selects
/// this bounded attempt; every visible key still contributes to its ply's
/// empty-layer proof, and declining the budget happens before any mutation.
std::optional<SparseDeletePlan> collectSparseDescendants(DBStorage           &storage,
                                                         const BranchMatcher &matcher,
                                                         const DBKey         &rootKey,
                                                         SweepWorkers        &workers,
                                                         bool                 trackPassParents)
{
    requireHealthy(storage);
    constexpr size_t MaxCandidates = 65536;
    constexpr size_t MaxStoneBytes = 16 * 1024 * 1024;
    const int        maxCount      = rootKey.boardWidth * rootKey.boardHeight;
    if (rootKey.numStones() >= maxCount)
        return std::nullopt;
    auto ranges = planScanRanges(storage,
                                 matcher.scanStartKey(rootKey.numStones() + 1),
                                 matcher.scanEndKey(),
                                 workers.limit());
    if (!hasSparseBranchSample(storage, matcher, ranges))
        return std::nullopt;

    std::vector<SparseDeletePlan> partitions;
    std::vector<PassParentTracker> passParents;
    partitions.reserve(ranges.size());
    passParents.reserve(ranges.size());
    for (size_t i = 0; i < ranges.size(); i++) {
        partitions.emplace_back(rootKey);
        passParents.emplace_back(trackPassParents);
    }
    std::vector<std::exception_ptr> errors(ranges.size());
    std::atomic<size_t>             candidates {0}, stoneBytes {0};
    std::atomic<bool>               stopped {false};
    workers.run(
        ranges.size(),
        1,
        [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) {
                auto &partition = partitions[i];
                storage.scanRange(
                    ranges[i],
                    RECORD_MASK_NONE,
                    [&](const DBKeyView &key) {
                        if (stopped.load(std::memory_order_relaxed) || !matcher.inSection(key)
                            || key.numStones() > maxCount)
                            return DBStorage::ScanAction::Stop;
                        bool matched = matcher.isCandidate(key);
                        partition.allEntriesMatched[key.numStones()] &= matched;
                        passParents[i].observe(key, matched, partition.list);
                        return matched ? DBStorage::ScanAction::Visit : DBStorage::ScanAction::Skip;
                    },
                    [&](const DBKeyView &key, const DBRecord &record) {
                        try {
                            if (stopped.load(std::memory_order_relaxed))
                                return false;
                            size_t bytes = key.numStones() * sizeof(StonePos);
                            if (candidates.fetch_add(1, std::memory_order_relaxed) >= MaxCandidates
                                || stoneBytes.fetch_add(bytes, std::memory_order_relaxed)
                                       > MaxStoneBytes - bytes) {
                                stopped.store(true, std::memory_order_relaxed);
                                return false;
                            }
                            partition.list.add(key, record, passParents[i].hasPassParent());
                        }
                        catch (...) {
                            // Source scan callbacks are noexcept boundaries.
                            errors[i] = std::current_exception();
                            stopped.store(true, std::memory_order_relaxed);
                            return false;
                        }
                        return true;
                    });
            }
        },
        1);
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
    requireHealthy(storage);
    if (stopped.load(std::memory_order_relaxed))
        return std::nullopt;

    for (size_t i = 0; i < partitions.size(); i++)
        passParents[i].resolveBoundaries(storage, partitions[i].list);

    SparseDeletePlan plan(rootKey);
    plan.list.candidates.reserve(candidates.load(std::memory_order_relaxed));
    plan.list.stoneArena.reserve(stoneBytes.load(std::memory_order_relaxed) / sizeof(StonePos));
    for (auto &partition : partitions) {
        for (size_t i = 0; i < plan.allEntriesMatched.size(); i++)
            plan.allEntriesMatched[i] &= partition.allEntriesMatched[i];
        plan.list.append(std::move(partition.list));
        partition.list = CandidateList(rootKey);
    }
    return plan;
}

/// Resolve a bounded sparse plan before mutation. Candidate identities borrow
/// its stable stone arena and include the color split, following the storage
/// comparator.
std::optional<std::vector<uint8_t>> planSparseDeletions(DBStorage           &storage,
                                                        const CandidateList &list,
                                                        const DBKey         &rootKey,
                                                        SweepWorkers        &workers)
{
    requireHealthy(storage);
    constexpr size_t MaxParentEdges = 262144;
    struct KeyHash
    {
        size_t operator()(const DBKeyView &key) const noexcept
        {
            std::string_view stones(reinterpret_cast<const char *>(key.stones),
                                    key.numStones() * sizeof(StonePos));
            return ((std::hash<std::string_view> {}(stones) * 65599 + key.numBlackStones) << 1)
                   ^ size_t(key.sideToMove);
        }
    };
    struct KeyEqual
    {
        bool operator()(const DBKeyView &a, const DBKeyView &b) const noexcept
        {
            return databaseKeyCompare(a, b) == 0;
        }
    };
    using CandidateIndex = std::unordered_map<DBKeyView, uint32_t, KeyHash, KeyEqual>;
    CandidateIndex index;
    index.reserve(list.candidates.size());
    for (size_t i = 0; i < list.candidates.size(); i++)
        index.emplace(list.view(list.candidates[i]), uint32_t(i));
    const CandidateIndex &candidateIndex = index;

    std::vector<std::vector<uint32_t>> parents(list.candidates.size());
    std::vector<uint8_t>               protectedByOutsideParent(list.candidates.size(), 0);
    std::atomic<size_t>                edges {0};
    std::atomic<bool>                  declined {false};
    workers.run(list.candidates.size(), 32, [&](size_t begin, size_t end) {
        storage.withReadAccess([&](const DBStorage::ReadAccess &reader) {
            for (size_t i = begin; i < end; i++) {
                if (declined.load(std::memory_order_relaxed))
                    break;
                if (list.candidates[i].hasPassParent) {
                    protectedByOutsideParent[i] = 1;
                    continue;
                }
                DBKey key = list.materialize(list.candidates[i]);
                iterateParentKeys(key, [&](const DBKey &parent, const StonePos &, TransformType) {
                    if (declined.load(std::memory_order_relaxed))
                        return true;
                    if (databaseKeyCompare(parent, rootKey) == 0)
                        return false;
                    if (auto found = candidateIndex.find(keyView(parent));
                        found != candidateIndex.end()) {
                        // Repeated canonical parents may repeat an edge;
                        // the shared cap also bounds those foreign keys.
                        if (edges.fetch_add(1, std::memory_order_relaxed) >= MaxParentEdges) {
                            declined.store(true, std::memory_order_relaxed);
                            return true;
                        }
                        parents[i].push_back(found->second);
                        return false;
                    }
                    if (reader.contains(parent)) {
                        protectedByOutsideParent[i] = 1;
                        return true;
                    }
                    return false;
                });
            }
        });
    });
    requireHealthy(storage);
    if (declined.load(std::memory_order_relaxed))
        return std::nullopt;

    // Every dependency has one fewer stone and therefore precedes its child.
    // This is the same logical fate used after a best-effort backend leaves a
    // requested parent physically present; actual removal counts stay separate.
    std::vector<uint8_t> deleted(list.candidates.size(), 1);
    for (size_t i = 0; i < deleted.size(); i++) {
        if (protectedByOutsideParent[i])
            deleted[i] = 0;
        else
            for (uint32_t parent : parents[i])
                if (!deleted[parent]) {
                    deleted[i] = 0;
                    break;
                }
    }
    return deleted;
}

/// Per-entry sweep outcome, as far as the next ply needs to know it. Only
/// fates that change how children are treated are recorded; kept or untouched
/// entries are indistinguishable from any other stored key (they survive and
/// propagate nothing).
enum class EntryFate : uint8_t {
    /// Erased. Children reached through this entry cascade away with the
    /// filter dropped, unless another stored parent survives.
    Deleted,
    /// Kept by a NoDeleteRecursive verdict (filtered sweeps only). The filter
    /// keeps applying to children reached through this entry, and the entry
    /// does not count as the surviving parent of those children.
    KeptRecursive,
};

/// Whether a stored key is one the board walk could ever probe: probe keys are
/// built by constructDBKey, so their coordinates are unique, their per-color
/// blocks are sorted, and the key is the smallest among its symmetry images.
/// Stored keys not in this form are invisible to the walk.
bool isCanonicalKey(const DBKey &key)
{
    if (!std::is_sorted(key.blackStonesBegin(), key.blackStonesEnd())
        || !std::is_sorted(key.whiteStonesBegin(), key.whiteStonesEnd())
        || std::adjacent_find(key.blackStonesBegin(), key.blackStonesEnd()) != key.blackStonesEnd()
        || std::adjacent_find(key.whiteStonesBegin(), key.whiteStonesEnd()) != key.whiteStonesEnd())
        return false;

    // Legacy files may contain repeated coordinates, but a board walk cannot
    // reach them. Keep them outside filtered deletion without rejecting the file.
    auto black = key.blackStonesBegin(), white = key.whiteStonesBegin();
    while (black != key.blackStonesEnd() && white != key.whiteStonesEnd()) {
        if (*black == *white)
            return false;
        if (*black < *white)
            ++black;
        else
            ++white;
    }

    DBKey smallest(key);
    toSmallestDBKey(smallest);
    return databaseKeyCompare(smallest, key) == 0;
}

/// Sweep fates of one stone-count group, keyed by the key's identity bytes
/// within the fixed (rule, w, h) section. Parents of an n-stone key always
/// have n-1 stones, so the liveness pass only ever consults the previous
/// group: a rolling two-group window bounds the memory.
class PlyFateMap
{
public:
    void record(const DBKey &key, EntryFate fate) { current.emplace(identityBytes(key), fate); }

    const EntryFate *lookupInPreviousPly(const DBKey &key) const
    {
        if (previous.empty())
            return nullptr;
        auto it = previous.find(identityBytes(key));
        return it == previous.end() ? nullptr : &it->second;
    }

    /// Advance to a new stone-count group. Groups can be sparse: fates only
    /// carry over as "previous" when the new group is exactly one stone deeper.
    void advanceToCount(int newCount, int previousCount)
    {
        if (newCount == previousCount + 1)
            previous = std::move(current);
        else
            previous.clear();
        current.clear();
    }

    /// Identity of one key inside a fixed (rule, w, h) section, byte-compatible
    /// with the Arena key stream: stone bytes in array order, big-endian
    /// uint16 black count, then the side to move.
    static std::string identityBytes(const DBKey &key)
    {
        std::string bytes(reinterpret_cast<const char *>(key.blackStonesBegin()),
                          2 * key.numStones());
        bytes.push_back((char)(key.numBlackStones >> 8));
        bytes.push_back((char)key.numBlackStones);
        bytes.push_back((char)key.sideToMove);
        return bytes;
    }

private:
    std::unordered_map<std::string, EntryFate> previous, current;
};

enum class DeleteFatePolicy { None, OnShortfall };

class DeleteBatch
{
public:
    DeleteBatch(DBStorage       &storage,
                size_t          &numDeleted,
                PlyFateMap      &fates,
                DeleteFatePolicy fatePolicy)
        : storage(storage)
        , numDeleted(numDeleted)
        , fates(fates)
        , fatePolicy(fatePolicy)
    {
        keys.reserve(FlushThreshold);
    }

    template <typename Key>
    void add(const Key &key)
    {
        keys.emplace_back(key);
        if (keys.size() >= FlushThreshold)
            flush();
    }

    void flush()
    {
        if (keys.empty())
            return;
        requireHealthy(storage);
        size_t removed = storage.delBatch(keys.data(), keys.size());
        requireHealthy(storage);
        numDeleted += removed;
        if (fatePolicy == DeleteFatePolicy::OnShortfall && removed != keys.size())
            for (const DBKey &key : keys)
                fates.record(key, EntryFate::Deleted);
        keys.clear();
    }

private:
    static constexpr size_t FlushThreshold = 1024;
    DBStorage         &storage;
    size_t            &numDeleted;
    PlyFateMap        &fates;
    DeleteFatePolicy   fatePolicy;
    std::vector<DBKey> keys;
};

/// PASS edges connect only same-stone, same-split opposite-side twins. Settle
/// each such component together after the preceding stone-count layer is final.
size_t deletePassInclusiveChildren(DBStorage &storage,
                                  const DBKey &rootKey,
                                  bool         checkParentLiveness)
{
    BranchMatcher matcher(rootKey, BranchScope::IncludePass);
    SweepWorkers  workers(databaseMaintenanceThreads());
    PlyFateMap    fates;
    const int     rootCount     = rootKey.numStones();
    const int     maxCount      = rootKey.boardWidth * rootKey.boardHeight;
    int           previousCount = rootCount - 1;
    size_t        numDeleted    = 0;

    DeleteBatch pendingDeletes(storage, numDeleted, fates, DeleteFatePolicy::OnShortfall);

    for (int stoneCount = rootCount; stoneCount <= maxCount; stoneCount++) {
        CandidateLayer layer = collectDescendantsAtCount(storage,
                                                          matcher,
                                                          rootKey,
                                                          stoneCount,
                                                          RECORD_MASK_NONE,
                                                          workers,
                                                          checkParentLiveness);
        fates.advanceToCount(stoneCount, previousCount);
        previousCount = stoneCount;
        std::vector<uint8_t> deleted(layer.size(), 1);
        if (checkParentLiveness && layer.size()) {
            std::vector<size_t> componentStarts;
            componentStarts.reserve(layer.size() + 1);
            for (size_t i = 0; i < layer.size();) {
                componentStarts.push_back(i);
                DBKeyView twin = passTwin(layer.at(i).view());
                bool paired = i + 1 < layer.size()
                              && databaseKeyCompare(twin, layer.at(i + 1).view()) == 0;
                i += paired ? 2 : 1;
            }
            componentStarts.push_back(layer.size());
            workers.run(componentStarts.size() - 1, 32, [&](size_t begin, size_t end) {
                storage.withReadAccess([&](const DBStorage::ReadAccess &reader) {
                    for (size_t component = begin; component < end; component++) {
                        size_t first = componentStarts[component];
                        size_t last  = componentStarts[component + 1];
                        bool   protectedByParent = false;
                        for (size_t i = first; i < last && !protectedByParent; i++) {
                            auto entry = layer.at(i);
                            if (last - first == 1 && entry.candidate.hasPassParent) {
                                DBKeyView twin = passTwin(entry.view());
                                protectedByParent = databaseKeyCompare(twin, rootKey) != 0;
                            }
                            if (protectedByParent)
                                break;
                            // Twins have the same color split but opposite sides to move.
                            // Enumerate each member's ordinary parents separately.
                            DBKey key(entry.view());
                            iterateParentKeys(
                                key,
                                [&](const DBKey &parent, const StonePos &, TransformType) {
                                    if (databaseKeyCompare(parent, rootKey) == 0
                                        || fates.lookupInPreviousPly(parent))
                                        return false;
                                    protectedByParent = reader.contains(parent);
                                    return protectedByParent;
                                });
                        }
                        for (size_t i = first; i < last; i++)
                            deleted[i] = !protectedByParent;
                    }
                });
            });
        }
        requireHealthy(storage);

        // No component decisions depend on mutation order within this layer.
        layer.forEachRange(0,
                           layer.size(),
                           [&](const CandidateList &list,
                               size_t               localBegin,
                               size_t               localEnd,
                               size_t               layerOffset) {
                               for (size_t i = localBegin; i < localEnd; i++) {
                                   if (!deleted[layerOffset + i - localBegin])
                                       continue;
                                   pendingDeletes.add(list.view(list.candidates[i]));
                               }
                           });
        pendingDeletes.flush();
    }
    return numDeleted;
}

/// Settle filtered PASS twins using only inputs from the preceding stone layer.
/// A filter carried across a retained twin cannot seed a reverse cascade into
/// that same gateway; independently incoming deletions may still remove both.
size_t deleteFilteredPassInclusiveChildren(
    DBStorage                                          &storage,
    const DBKey                                        &rootKey,
    const std::function<DBClient::DelType(DBRecord &)> &deleteFilter)
{
    struct MemberState
    {
        bool                             hasFilterInput          = false;
        bool                             hasCascadeInput         = false;
        size_t                           numSurvivors            = 0;
        bool                             survivorIsKeptRecursive = false;
        std::optional<DBClient::DelType> verdict;
        bool                             deleted = false;

        void addSurvivor(bool keptRecursive)
        {
            if (numSurvivors == 0)
                survivorIsKeptRecursive = keptRecursive;
            numSurvivors++;
        }

        bool isGateway() const
        {
            return verdict && *verdict == DBClient::DelType::NoDeleteRecursive;
        }

        bool hasDeletionSeed() const
        {
            return (hasCascadeInput && numSurvivors == 0)
                   || (hasFilterInput && verdict && *verdict == DBClient::DelType::DeleteRecursive
                       && (numSurvivors == 0 || (numSurvivors == 1 && survivorIsKeptRecursive)));
        }
    };

    BranchMatcher matcher(rootKey, BranchScope::IncludePass);
    SweepWorkers  workers(1);
    PlyFateMap    fates;
    const int     rootCount     = rootKey.numStones();
    const int     maxCount      = rootKey.boardWidth * rootKey.boardHeight;
    int           previousCount = rootCount - 1;
    size_t        numDeleted = 0, fatesThisGroup = 0;

    DeleteBatch pendingDeletes(storage, numDeleted, fates, DeleteFatePolicy::None);
    std::vector<std::string> seenParents;

    for (int stoneCount = rootCount; stoneCount <= maxCount; stoneCount++) {
        // The virtual root also reaches ordinary children directly, even when
        // its stored PASS twin is absent or stopped.
        if (stoneCount > rootCount + 1 && fatesThisGroup == 0)
            break;

        CandidateLayer layer = collectDescendantsAtCount(storage,
                                                         matcher,
                                                         rootKey,
                                                         stoneCount,
                                                         RECORD_MASK_LVDB,
                                                         workers,
                                                         true,
                                                         true);
        fates.advanceToCount(stoneCount, previousCount);
        previousCount  = stoneCount;
        fatesThisGroup = 0;

        for (size_t first = 0; first < layer.size();) {
            DBKeyView twin = passTwin(layer.at(first).view());
            const size_t count =
                first + 1 < layer.size()
                        && databaseKeyCompare(twin, layer.at(first + 1).view()) == 0
                    ? 2
                    : 1;
            DBKey       keys[2];
            MemberState members[2];
            for (size_t i = 0; i < count; i++)
                keys[i] = DBKey(layer.at(first + i).view());

            // True twins share coordinates and color split, hence canonicality.
            if (!isCanonicalKey(keys[0])) {
                first += count;
                continue;
            }

            // Classify both members before calling user code, outside all source
            // scan callbacks. Read access ends before any filter or deletion.
            storage.withReadAccess([&](const DBStorage::ReadAccess &reader) {
                for (size_t i = 0; i < count; i++) {
                    auto &member = members[i];
                    if (count == 1) {
                        DBKeyView passParent = passTwin(layer.at(first + i).view());
                        if (databaseKeyCompare(passParent, rootKey) == 0)
                            member.hasFilterInput = true;
                        else if (layer.at(first + i).candidate.hasPassParent)
                            member.addSurvivor(false);
                    }

                    seenParents.clear();
                    iterateParentKeys(
                        keys[i],
                        [&](const DBKey &parent, const StonePos &, TransformType) {
                            if (databaseKeyCompare(parent, rootKey) == 0) {
                                member.hasFilterInput = true;
                                return false;
                            }
                            std::string identity = PlyFateMap::identityBytes(parent);
                            if (std::find(seenParents.begin(), seenParents.end(), identity)
                                != seenParents.end())
                                return false;
                            seenParents.push_back(std::move(identity));

                            if (const EntryFate *fate = fates.lookupInPreviousPly(parent)) {
                                if (*fate == EntryFate::Deleted)
                                    member.hasCascadeInput = true;
                                else {
                                    member.hasFilterInput = true;
                                    member.addSurvivor(true);
                                }
                            }
                            else if (reader.contains(parent))
                                member.addSurvivor(false);
                            return false;
                        });
                }
            });
            requireHealthy(storage);

            auto callFilter = [&](size_t i) {
                const auto &candidate = layer.at(first + i).candidate;
                DBRecord    record {candidate.label, candidate.value, candidate.depthbound};
                members[i].verdict = deleteFilter(record);
            };
            for (size_t i = 0; i < count; i++)
                if (members[i].hasFilterInput)
                    callFilter(i);

            if (count == 1)
                members[0].deleted = members[0].hasDeletionSeed();
            else {
                const bool seedA      = members[0].hasDeletionSeed();
                const bool seedB      = members[1].hasDeletionSeed();
                const bool deleteBoth = (seedA || seedB) && (seedA || members[0].numSurvivors == 0)
                                        && (seedB || members[1].numSurvivors == 0);
                if (deleteBoth)
                    members[0].deleted = members[1].deleted = true;
                else {
                    // Only retained gateways carry a filter across PASS. A newly
                    // reached member is called once, in deterministic causal order.
                    for (size_t i = 0; i < count; i++)
                        if (members[i].isGateway() && !members[1 - i].verdict)
                            callFilter(1 - i);

                    for (size_t i = 0; i < count; i++)
                        members[i].deleted =
                            members[i].verdict
                            && *members[i].verdict == DBClient::DelType::DeleteRecursive
                            && members[1 - i].isGateway() && members[i].numSurvivors == 0;
                }
            }

            requireHealthy(storage);
            // Publish per-entry logical fates before ordered physical erasure.
            // They also cover a best-effort backend leaving a requested key behind.
            for (size_t i = 0; i < count; i++) {
                if (members[i].deleted) {
                    fates.record(keys[i], EntryFate::Deleted);
                    fatesThisGroup++;
                    pendingDeletes.add(keys[i]);
                }
                else if (members[i].isGateway()) {
                    fates.record(keys[i], EntryFate::KeptRecursive);
                    fatesThisGroup++;
                }
            }
            first += count;
        }
        pendingDeletes.flush();
    }
    return numDeleted;
}

#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
/// Producers own every key stone and payload byte before returning from a
/// source callback. A single consumer drains ranges in comparator order.
/// Each queue holds one bounded batch; claiming ranges in ascending order
/// ensures that the earliest unfinished range always has a producer, even
/// when every later producer is waiting for its queue to be drained.
/// A producer never waits inside a source scan: it ends the scan before the
/// first unvisited key, so no cursor, reader lease or lock is held while it
/// waits, and then resumes from that key.
class OrderedCopyStream
{
public:
    OrderedCopyStream(DBStorage                        &source,
                      const BranchMatcher              &matcher,
                      const DBKey                      &rootKey,
                      std::vector<DBStorage::ScanRange> ranges)
        : source(source)
        , matcher(matcher)
        , rootKey(rootKey)
        , ranges(std::move(ranges))
        , queues(this->ranges.size())
    {}

    ~OrderedCopyStream()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            cancelled.store(true, std::memory_order_relaxed);
        }
        space.notify_all();
        ready.notify_all();
        for (auto &worker : workers)
            worker.join();
    }

    void start(size_t workerCount)
    {
        for (size_t i = 0; i < std::min(workerCount, ranges.size()); i++)
            workers.emplace_back([this]() { produce(); });
    }

    void consume(const DBStorage::SortedRecordSink &visit)
    {
        for (Queue &queue : queues) {
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&]() {
                    return cancelled.load(std::memory_order_relaxed) || !queue.batches.empty()
                           || queue.finished;
                });
                if (error)
                    std::rethrow_exception(error);
                if (queue.batches.empty())
                    break;
                Batch batch = std::move(queue.batches.front());
                queue.batches.pop_front();
                lock.unlock();
                space.notify_all();
                for (size_t i = 0; i < batch.records.size(); i++) {
                    const auto &candidate = batch.keys.candidates[i];
                    DBKeyView   view = batch.keys.view(candidate);
                    if (!visit(view, batch.records[i]))
                        return;
                }
            }
        }
    }

private:
    struct Batch
    {
        CandidateList         keys;
        std::vector<DBRecord> records;
        size_t                bytes = 0;

        explicit Batch(const DBKey &rootKey) : keys(rootKey) {}
    };

    struct Queue
    {
        std::deque<Batch> batches;
        bool              finished = false;
    };

    DBStorage                              &source;
    const BranchMatcher                    &matcher;
    const DBKey                            &rootKey;
    const std::vector<DBStorage::ScanRange> ranges;
    std::vector<Queue>                      queues;
    std::vector<std::thread>                workers;
    std::mutex                              mutex;
    std::condition_variable                 ready, space;
    std::atomic<size_t>                     next {0};
    std::atomic<bool>                       cancelled {false};
    std::exception_ptr                      error;

    void fail()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error)
                error = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
        }
        ready.notify_all();
        space.notify_all();
    }

    void produce()
    {
        try {
            while (!cancelled.load(std::memory_order_relaxed)) {
                size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= ranges.size())
                    break;
                Queue &queue = queues[index];
                Batch  batch(rootKey);
                auto   publish = [&](bool wait) {
                    if (batch.records.empty())
                        return true;
                    std::unique_lock<std::mutex> lock(mutex);
                    auto hasSpace = [&]() {
                        return cancelled.load(std::memory_order_relaxed) || queue.batches.empty();
                    };
                    if (!wait && !hasSpace())
                        return false;
                    space.wait(lock, hasSpace);
                    if (cancelled.load(std::memory_order_relaxed))
                        return true;
                    queue.batches.push_back(std::move(batch));
                    lock.unlock();
                    ready.notify_one();
                    batch = Batch(rootKey);
                    return true;
                };
                const DBStorage::ScanRange         *range = &ranges[index];
                std::optional<DBStorage::ScanRange> rest;
                for (;;) {
                    std::optional<DBKey> pausedAt;
                    requireHealthy(source);
                    source.scanRange(
                        *range,
                        RECORD_MASK_ALL,
                        [&](const DBKeyView &key) {
                            // scanRange is noexcept, so callback failures must
                            // be captured before returning to the backend.
                            try {
                                if (cancelled.load(std::memory_order_relaxed)
                                    || !matcher.inSection(key))
                                    return DBStorage::ScanAction::Stop;
                                // A single oversized payload is kept intact;
                                // all other buffering is bounded per range.
                                if ((batch.records.size() >= 512 || batch.bytes >= 131072)
                                    && !publish(false)) {
                                    pausedAt.emplace(key);
                                    return DBStorage::ScanAction::Stop;
                                }
                                return matcher.isCandidate(key) ? DBStorage::ScanAction::Visit
                                                                : DBStorage::ScanAction::Skip;
                            }
                            catch (...) {
                                fail();
                                return DBStorage::ScanAction::Stop;
                            }
                        },
                        [&](const DBKeyView &key, const DBRecord &record) {
                            try {
                                if (cancelled.load(std::memory_order_relaxed))
                                    return true;
                                batch.keys.add(key, record);
                                batch.records.push_back(record);
                                batch.bytes += sizeof(CandidateList::Candidate) + sizeof(DBRecord)
                                               + key.numStones() * sizeof(StonePos)
                                               + record.text.size();
                            }
                            catch (...) {
                                fail();
                            }
                            return true;
                        });
                    requireHealthy(source);
                    publish(true);
                    if (!pausedAt || cancelled.load(std::memory_order_relaxed))
                        break;
                    rest.emplace(DBStorage::ScanRange {*pausedAt, ranges[index].upper, 0});
                    range = &*rest;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    queue.finished = true;
                }
                ready.notify_one();
            }
        }
        catch (...) {
            fail();
        }
    }
};
#endif

}  // namespace

namespace Database {

size_t sweepDeleteChildren(DBStorage                                          &storage,
                           const DBKey                                        &rootKey,
                           const std::function<DBClient::DelType(DBRecord &)> &deleteFilter,
                           bool                                                checkParentLiveness,
                           BranchScope                                         scope)
{
    requireHealthy(storage);
    if (scope == BranchScope::IncludePass) {
        if (deleteFilter)
            return deleteFilteredPassInclusiveChildren(storage, rootKey, deleteFilter);
        return deletePassInclusiveChildren(storage, rootKey, checkParentLiveness);
    }
    BranchMatcher matcher(rootKey);
    if (!deleteFilter && !rootKey.numStones()) {
        // A wholly matched strict empty-root section is closed under ordinary
        // parents. Any protecting same-stone PASS twin would fail the proof.
        auto removed = storage.tryDeleteRangeIfAll(
            {matcher.scanStartKey(1), matcher.scanEndKey(), 0},
            [&](const DBKeyView &key) { return matcher.inSection(key) && matcher.isCandidate(key); });
        requireHealthy(storage);
        if (removed)
            return *removed;
    }
    SweepWorkers  workers(deleteFilter ? 1 : databaseMaintenanceThreads());

    // Process candidates in scan order (ascending stone count), so the
    // parent-liveness probe of an n-stone key sees the final fate of every
    // (n-1)-stone key: deleted parents are found either in the previous ply's
    // fate map or as already-flushed storage erasures. Deletions are batched;
    // flushing is a pure batching knob since liveness never depends on it.
    PlyFateMap fates;
    size_t     numDeleted = 0;
    auto fatePolicy = deleteFilter ? DeleteFatePolicy::None : DeleteFatePolicy::OnShortfall;
    DeleteBatch pendingDeletes(storage, numDeleted, fates, fatePolicy);

    // Scratch for the filtered pass, hoisted out of the candidate loop.
    std::vector<std::string> seenParents;

    const int rootCount = rootKey.numStones();
    const int maxCount  = rootKey.boardWidth * rootKey.boardHeight;
    auto      sparsePlan = deleteFilter
                               ? std::nullopt
                               : collectSparseDescendants(storage,
                                                          matcher,
                                                          rootKey,
                                                          workers,
                                                          checkParentLiveness);
    auto   sparseDeleted      = sparsePlan && checkParentLiveness
                                    ? planSparseDeletions(storage, sparsePlan->list, rootKey, workers)
                                    : std::nullopt;
    size_t sparseOffset       = 0;
    size_t fatesThisGroup     = 0;
    int    currentCount       = rootCount;
    bool   previousLayerEmpty = false;
    for (int numStones = rootCount + 1; numStones <= maxCount; numStones++) {
        // Filter reachability propagates only through recorded fates. Root
        // edges exist only one stone above the root, so a fateless group ends
        // the operation without scanning or materializing deeper plies.
        if (deleteFilter && numStones > rootCount + 1 && fatesThisGroup == 0)
            break;

        CandidateLayer layer;
        size_t         layerBegin = 0, layerEnd = 0;
        if (sparsePlan) {
            layerBegin             = sparseOffset;
            const auto &candidates = sparsePlan->list.candidates;
            while (sparseOffset < candidates.size()
                   && int(candidates[sparseOffset].numBlackStones
                          + candidates[sparseOffset].numWhiteStones)
                          == numStones)
                sparseOffset++;
            layerEnd = sparseOffset;
        }
        else {
            layer    = collectDescendantsAtCount(storage,
                                              matcher,
                                              rootKey,
                                              numStones,
                                              deleteFilter ? RECORD_MASK_LVDB : RECORD_MASK_NONE,
                                              workers,
                                              deleteFilter || checkParentLiveness);
            layerEnd = layer.size();
        }
        const size_t layerSize = layerEnd - layerBegin;
        const bool   allEntriesMatched =
            sparsePlan ? sparsePlan->allEntriesMatched[numStones] : layer.allEntriesMatched;
        auto forEachRange = [&](size_t begin, size_t end, const auto &visit) {
            if (sparsePlan)
                visit(sparsePlan->list, layerBegin + begin, layerBegin + end, begin);
            else
                layer.forEachRange(begin, end, visit);
        };
        fates.advanceToCount(numStones, currentCount);
        currentCount   = numStones;
        fatesThisGroup = 0;

        if (!deleteFilter) {
            const size_t deletedBeforeLayer = numDeleted;
            // All workers read the same settled previous layer. A byte per
            // candidate avoids packed-bit writes sharing a machine word.
            std::vector<uint8_t> deleted(layerSize, 1);
            if (checkParentLiveness)
                forEachRange(0,
                             layerSize,
                             [&](const CandidateList &list,
                                 size_t               localBegin,
                                 size_t               localEnd,
                                 size_t               layerOffset) {
                                 for (size_t i = localBegin; i < localEnd; i++)
                                     deleted[layerOffset + i - localBegin] =
                                         !list.candidates[i].hasPassParent;
                             });
            // Stone-removal parents have one fewer stone in this section.
            // An empty layer or empty root can rule them out, but same-stone
            // pass-parent protections above remain effective.
            const bool onlyRootParents = rootCount == 0 && numStones == 1;
            if (sparseDeleted)
                std::copy(sparseDeleted->begin() + layerBegin,
                          sparseDeleted->begin() + layerEnd,
                          deleted.begin());
            else if (checkParentLiveness && !onlyRootParents && !previousLayerEmpty) {
                workers.run(layerSize, 32, [&](size_t begin, size_t end) {
                    storage.withReadAccess([&](const DBStorage::ReadAccess &reader) {
                        forEachRange(
                            begin,
                            end,
                            [&](const CandidateList &list,
                                size_t               localBegin,
                                size_t               localEnd,
                                size_t               layerOffset) {
                                for (size_t i = localBegin; i < localEnd; i++) {
                                    if (!deleted[layerOffset + i - localBegin])
                                        continue;
                                    DBKey key = list.materialize(list.candidates[i]);
                                    // Keep the key when some parent still exists in storage, was
                                    // not deleted by this sweep, and is not the branch root.
                                    bool referenced = false;
                                    iterateParentKeys(
                                        key,
                                        [&](const DBKey &parentKey,
                                            const StonePos &,
                                            TransformType) {
                                            if (databaseKeyCompare(parentKey, rootKey) == 0)
                                                return false;
                                            if (fates.lookupInPreviousPly(parentKey))
                                                return false;  // deleted in the previous ply
                                            if (reader.contains(parentKey)) {
                                                referenced = true;
                                                return true;  // terminate iteration
                                            }
                                            return false;
                                        });
                                    deleted[layerOffset + i - localBegin] = !referenced;
                                }
                            });
                    });
                });
            }
            requireHealthy(storage);

            // A complete comparator ply is removable only after every stored
            // entry matched and every final parent/PASS protection was cleared.
            if (layerSize && allEntriesMatched
                && std::all_of(deleted.begin(), deleted.end(), [](uint8_t value) { return value; })) {
                auto removed = storage.tryDeleteRange(
                    {matcher.scanStartKey(numStones), matcher.scanStartKey(numStones + 1), 0},
                    layerSize);
                requireHealthy(storage);
                if (removed) {
                    if (*removed != layerSize)
                        throw DBStorageError("Database range deletion returned an unexpected count");
                    numDeleted += *removed;
                    previousLayerEmpty = true;
                    continue;
                }
            }

            // Publish fates and storage erasures only after every parent probe
            // finishes, retaining the serial key order and layer barrier.
            forEachRange(0,
                         layerSize,
                         [&](const CandidateList &list,
                             size_t               localBegin,
                             size_t               localEnd,
                             size_t               layerOffset) {
                             for (size_t i = localBegin; i < localEnd; i++) {
                                 if (!deleted[layerOffset + i - localBegin])
                                     continue;
                                 pendingDeletes.add(list.view(list.candidates[i]));
                             }
                         });
            pendingDeletes.flush();
            previousLayerEmpty = allEntriesMatched && numDeleted - deletedBeforeLayer == layerSize;
            continue;
        }

        const CandidateList &list = layer.partitions.front();
        for (const auto &candidate : list.candidates) {
            DBKey key = list.materialize(candidate);

            // Filtered deletion requires connectivity through canonical keys.
            if (!isCanonicalKey(key))
                continue;

            // Classify this entry's (unique) parents. A parent contributes an
            // edge when the walk would have descended through it into this entry:
            // from the root, from a NoDeleteRecursive-kept entry (filter edge),
            // or from a deleted entry (cascade edge, filter dropped). Any other
            // stored parent merely survives and shields this entry.
            bool hasRootParent     = false;
            bool hasCascadeEdge    = false;
            bool hasKeptRecEdge    = false;
            // A pass twin is an external survivor, never a reachability edge.
            int  numSurvivors      = candidate.hasPassParent ? 1 : 0;
            bool survivorIsKeptRec = false;  // classification of the first survivor
            seenParents.clear();

            iterateParentKeys(key, [&](const DBKey &parentKey, const StonePos &, TransformType) {
                if (databaseKeyCompare(parentKey, rootKey) == 0) {
                    // The root anchors the walk: it is a filter-edge source and
                    // never counts as a surviving parent, whether stored or not.
                    hasRootParent = true;
                    return false;
                }

                // Removing different stones can canonicalize to the same parent;
                // survivor counting needs each parent key exactly once.
                std::string idBytes = PlyFateMap::identityBytes(parentKey);
                if (std::find(seenParents.begin(), seenParents.end(), idBytes) != seenParents.end())
                    return false;
                seenParents.push_back(std::move(idBytes));

                if (const EntryFate *fate = fates.lookupInPreviousPly(parentKey)) {
                    if (*fate == EntryFate::Deleted)
                        hasCascadeEdge = true;
                    else {  // EntryFate::KeptRecursive
                        hasKeptRecEdge = true;
                        if (numSurvivors == 0)
                            survivorIsKeptRec = true;
                        numSurvivors++;
                    }
                    return false;
                }

                DBRecord record;
                if (storage.get(parentKey, record, RECORD_MASK_NONE)) {
                    if (numSurvivors == 0)
                        survivorIsKeptRec = false;
                    numSurvivors++;
                }
                return false;
            });
            requireHealthy(storage);

            bool hasFilterEdge = hasRootParent || hasKeptRecEdge;
            if (!hasFilterEdge && !hasCascadeEdge)
                continue;  // unreachable from the branch root: retained (orphan)

            DBClient::DelType verdict = DBClient::DelType::DeleteRecursive;
            if (hasFilterEdge) {
                DBRecord record {candidate.label, candidate.value, candidate.depthbound};
                verdict = deleteFilter(record);
            }

            // A filter-edge deletion tolerates exactly one survivor when that
            // survivor is itself the kept gateway; a cascade deletion tolerates
            // none. Cascade deletions ignore the verdict and are sticky.
            bool deleted = (hasCascadeEdge && numSurvivors == 0)
                           || (hasFilterEdge && verdict == DBClient::DelType::DeleteRecursive
                               && (numSurvivors == 0 || (numSurvivors == 1 && survivorIsKeptRec)));

            requireHealthy(storage);
            if (deleted) {
                fates.record(key, EntryFate::Deleted);
                fatesThisGroup++;
                pendingDeletes.add(key);
            }
            else if (hasFilterEdge && verdict == DBClient::DelType::NoDeleteRecursive) {
                fates.record(key, EntryFate::KeptRecursive);
                fatesThisGroup++;
            }
        }
        pendingDeletes.flush();
    }

    return numDeleted;
}

size_t sweepCopyBranch(DBStorage   &dbSrc,
                       DBStorage   &dbDst,
                       const DBKey &rootKey,
                       BranchScope  scope)
{
    requireHealthy(dbSrc);
    requireHealthy(dbDst);
    if (&dbSrc == &dbDst)
        return 0;
    BranchMatcher matcher(rootKey, scope);
    const int firstCount =
        rootKey.numStones() + (scope == BranchScope::StrictAlternation ? 1 : 0);

    // Sparse branches rarely cover a whole stored page, so the parallel ordered
    // selector outruns verified page reuse; dense branches keep page reuse.
    std::vector<DBStorage::ScanRange> sparseRanges;
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    const size_t workerLimit = boundWorkerCount(databaseMaintenanceThreads());
    if (workerLimit > 1) {
        auto ranges = planScanRanges(dbSrc,
                                     matcher.scanStartKey(firstCount),
                                     matcher.scanEndKey(),
                                     workerLimit);
        if (ranges.size() > 1 && hasSparseBranchSample(dbSrc, matcher, ranges))
            sparseRanges = std::move(ranges);
    }
#endif
    if (sparseRanges.empty()) {
        const DBStorage::ScanRange range {
            matcher.scanStartKey(firstCount), matcher.scanEndKey(), 0};
        auto copied = dbDst.tryPopulateEmptyFrom(dbSrc, range, [&](const DBKeyView &key) {
            return matcher.inSection(key) && matcher.isCandidate(key);
        });
        requireHealthy(dbSrc);
        requireHealthy(dbDst);
        if (copied)
            return *copied;
    }

    // Both destination paths consume the same ascending stream of selected
    // descendants. No snapshot is implied across independently scanned ranges.
    auto rawProduce = [&](const DBStorage::SortedRecordSink &sink) {
        requireHealthy(dbSrc);
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        if (!sparseRanges.empty()) {
            size_t scanWork = 0;
            for (const auto &range : sparseRanges)
                scanWork += std::min(std::numeric_limits<size_t>::max() - scanWork,
                                     range.estimatedEntries);
            // Grow beyond four workers only when each extra worker has
            // substantial scan work. The caller remains the sole sink.
            const size_t copyWorkers =
                std::min(workerLimit, std::max(size_t(4), scanWork / (size_t(1) << 20)));
            {
                OrderedCopyStream stream(dbSrc, matcher, rootKey, sparseRanges);
                stream.start(copyWorkers - 1);
                stream.consume(sink);
            }
            requireHealthy(dbSrc);
            return;
        }
#endif

        bool               stopped = false;
        std::exception_ptr error;
        dbSrc.scanRange(
            matcher.scanStartKey(firstCount),
            RECORD_MASK_ALL,
            [&](const DBKeyView &key) {
                if (stopped || !matcher.inSection(key))
                    return DBStorage::ScanAction::Stop;
                return matcher.isCandidate(key) ? DBStorage::ScanAction::Visit
                                                : DBStorage::ScanAction::Skip;
            },
            [&](const DBKeyView &key, const DBRecord &record) {
                try {
                    stopped = !sink(key, record);
                }
                catch (...) {
                    error   = std::current_exception();
                    stopped = true;
                }
                return true;
            });
        requireHealthy(dbSrc);
        if (error)
            std::rethrow_exception(error);
    };
    CopyReplayCache                replay(rootKey);
    DBStorage::SortedRecordProducer produce = [&](const DBStorage::SortedRecordSink &sink) {
        requireHealthy(dbSrc);
        replay.produce(rawProduce, sink);
        requireHealthy(dbSrc);
    };

    auto populated = dbDst.tryPopulateEmptySorted(produce);
    requireHealthy(dbDst);
    if (populated)
        return *populated;
    auto merged = dbDst.tryMergeSorted(produce);
    requireHealthy(dbDst);
    if (merged)
        return *merged;

    // Backends that decline retain ordinary get/setBatch semantics, including
    // preserving every record that was already present in the destination.
    constexpr size_t FlushThreshold = 1024;
    constexpr size_t MinimumStagingReserve = RapfiDBStorageOptions::MinimumMemoryBudgetBytes / 4;
    constexpr size_t FlushByteLimit = MinimumStagingReserve / 2;
    constexpr size_t EntryBytes = sizeof(std::pair<DBKey, DBRecord>);
    std::vector<std::pair<DBKey, DBRecord>> pendingWrites;
    pendingWrites.reserve(FlushThreshold);
    size_t pendingBytes = 0;
    size_t numWritten = 0;
    auto flushPending = [&]() {
        if (!pendingWrites.empty()) {
            requireHealthy(dbDst);
            dbDst.setBatch(pendingWrites.data(), pendingWrites.size(), RECORD_MASK_ALL);
            requireHealthy(dbDst);
            numWritten += pendingWrites.size();
            pendingWrites.clear();
            pendingBytes = 0;
        }
    };
    produce([&](const DBKeyView &key, const DBRecord &record) {
        DBKey    ownedKey(key);
        DBRecord existing;
        const bool targetFound = dbDst.get(ownedKey, existing, RECORD_MASK_NONE);
        requireHealthy(dbDst);
        if (!targetFound) {
            const size_t recordBytes =
                EntryBytes + std::min(record.text.size(), FlushByteLimit - EntryBytes);
            if (recordBytes > FlushByteLimit - pendingBytes)
                flushPending();
            pendingWrites.emplace_back(ownedKey, record);
            pendingBytes += recordBytes;
            if (pendingWrites.size() >= FlushThreshold)
                flushPending();
        }
        return true;
    });
    flushPending();
    return numWritten;
}
}  // namespace Database
