/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2026 Rapfi developers
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 */

#include "rapfidbstorage.h"

#include "../core/iohelper.h"
#include "../core/filesystem.h"
#include "dbconfig.h"
#include "dbkeycodec.h"
#include "dbwal.h"
#include "dbwriterlock.h"
#include "durablefile.h"
#include "nativemanifest.h"
#include "nativerun.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <exception>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    #include <thread>
#endif

namespace Database {
namespace {

constexpr uint64_t MiB = 1024 * 1024;
constexpr uint64_t MinimumBudget = RapfiDBStorageOptions::MinimumMemoryBudgetBytes;
constexpr uint64_t AllocationAllowance = 16;
constexpr uint64_t NodeChargeBound = 256;
constexpr size_t ExactDeleteBatchLimit = 1024;
constexpr uint64_t WriterReservation = 4 * MiB;
constexpr uint64_t WriterFixedReserve = 16 * NativeFormat::MaxOversizedPageSize + 64 * 1024;

// Keep staging and maintenance debt tied to the default budget.
constexpr uint64_t coreMemoryBudget(uint64_t bytes) noexcept
{
    return std::min(bytes, RapfiDBStorageOptions::DefaultMemoryBudgetBytes);
}

constexpr uint64_t generationMemoryBudget(uint64_t bytes) noexcept
{
    return bytes >= 2ull * 1024 * MiB ? RapfiDBStorageOptions::DefaultMemoryBudgetBytes
                                     : coreMemoryBudget(bytes) / 4;
}

uint64_t writerCharge(uint64_t pages, size_t maximumKeyBytes)
{
    // Include a pending page and both pages one append can flush. Descriptor
    // growth can retain old and new arrays; finishing also serializes the keys.
    return WriterFixedReserve
           + (pages + 3) * (3 * 128 + 3 * maximumKeyBytes + 64);
}

uint64_t checkedSum(uint64_t lhs, uint64_t rhs)
{
    uint64_t result;
    if (!NativeFormat::checkedAdd(lhs, rhs, result))
        throw DBStorageError("Native database allocation or sequence limit exceeded");
    return result;
}

uint64_t checkedProduct(uint64_t lhs, uint64_t rhs)
{
    uint64_t result;
    if (!NativeFormat::checkedMultiply(lhs, rhs, result))
        throw DBStorageError("Native database allocation or sequence limit exceeded");
    return result;
}

size_t grownCapacity(size_t capacity, size_t maximum) noexcept
{
    return std::min(maximum, std::max(size_t(16),
                                    capacity > maximum / 2 ? maximum : capacity * 2));
}

template <typename CheckScratch, typename Fail>
void reserveOutput(std::vector<uint64_t> &outputs, uint64_t limit,
                   const CheckScratch &checkScratch, const Fail &fail)
{
    if (outputs.size() != outputs.capacity())
        return;
    const size_t capacity = grownCapacity(outputs.capacity(), outputs.max_size());
    const uint64_t oldVector = checkedProduct(outputs.capacity(), sizeof(uint64_t));
    if (capacity <= outputs.size() || checkedProduct(capacity, sizeof(uint64_t)) > limit)
        fail();
    checkScratch(checkedProduct(capacity, sizeof(uint64_t)));
    outputs.reserve(capacity);
    if (checkedProduct(outputs.capacity(), sizeof(uint64_t)) > limit)
        fail();
    checkScratch(oldVector);
}

constexpr uint64_t MetadataBudgetThreshold = 4ull * 1024 * MiB;

uint64_t manifestMemoryLimit(uint64_t bytes) noexcept
{
    return bytes >= MetadataBudgetThreshold ? std::min(NativeManifest::MaximumBytes, bytes / 32)
                                           : coreMemoryBudget(bytes) / 64;
}

uint64_t readerMemoryBudget(uint64_t bytes, uint64_t generation, uint64_t staging,
                            uint64_t scratch)
{
    if (bytes < MetadataBudgetThreshold)
        return bytes - coreMemoryBudget(bytes) + scratch
               - 2 * (generation - coreMemoryBudget(bytes) / 4);
    const uint64_t reserved = checkedSum(checkedProduct(2, generation),
                                         checkedSum(staging, scratch));
    if (reserved > bytes)
        throw DBStorageError("Native metadata reserve exceeds the configured memory budget");
    return bytes - reserved;
}

using EncodedKeyBuffer = std::array<char, DBKeyCodec::MaxEncodedSize>;

std::string_view encodeKey(const DBKey &key, EncodedKeyBuffer &buffer)
{
    const size_t length = DBKeyCodec::encodedSize(key);
    if (!length || length > buffer.size()
        || !DBKeyCodec::encode(key, reinterpret_cast<uint8_t *>(buffer.data()), length))
        throw DBStorageError("Native database key cannot be represented");
    return {buffer.data(), length};
}

std::string encodeKey(const DBKey &key)
{
    EncodedKeyBuffer buffer;
    return std::string(encodeKey(key, buffer));
}

std::string encodeKey(const DBKeyView &key)
{
    size_t length = DBKeyCodec::encodedSize(key);
    if (!length || length > DBKeyCodec::MaxEncodedSize)
        throw DBStorageError("Native database key cannot be represented");
    std::string encoded(length, '\0');
    if (!DBKeyCodec::encode(key, reinterpret_cast<uint8_t *>(encoded.data()), length))
        throw DBStorageError("Native database key cannot be represented");
    return encoded;
}

std::string encodeBound(const DBKey &key)
{
    size_t length = DBKeyCodec::boundEncodedSize(key);
    if (!length || length > DBKeyCodec::MaxBoundEncodedSize)
        throw DBStorageError("Native database key bound cannot be represented");
    std::string encoded(length, '\0');
    if (!DBKeyCodec::encodeBound(key, reinterpret_cast<uint8_t *>(encoded.data()), length))
        throw DBStorageError("Native database key bound cannot be represented");
    return encoded;
}

DBKeyView decodeKeyView(std::string_view encoded)
{
    DBKeyView view {};
    if (!DBKeyCodec::decodeView(reinterpret_cast<const uint8_t *>(encoded.data()),
                                encoded.size(), view))
        throw DBStorageError("Invalid native database key encoding");
    return view;
}

DBKey owningKey(std::string_view encoded)
{
    DBKey key;
    if (!DBKeyCodec::decode(reinterpret_cast<const uint8_t *>(encoded.data()),
                           encoded.size(), key))
        throw DBStorageError("Invalid native database key encoding");
    return key;
}

uint64_t manifestRowCharge(const NativeSegmentRef &row)
{
    return checkedSum(checkedSum(row.lower.key.capacity(), row.upper.key.capacity()),
                      sizeof(uint64_t) + 2 + 2 * AllocationAllowance);
}

enum class PublicationState { Next, Previous, Other };

struct PublicationFailure
{
    PublicationState state;
    bool retainOutputs;
};

PublicationFailure classifyPublicationFailure(const std::filesystem::path &path,
                                              const NativeManifest &previous,
                                              const NativeManifest &next, uint64_t limit)
{
    {
        const auto canonical = NativeManifest::load(path, limit);
        if (sameManifest(canonical, next))
            return {PublicationState::Next, true};
        if (!sameManifest(canonical, previous))
            return {PublicationState::Other, true};
    }
    const auto backup = NativeManifest::backupPath(path);
    return {PublicationState::Previous,
            std::filesystem::exists(backup)
                && !sameManifest(NativeManifest::load(backup, limit), previous)};
}

uint64_t manifestCharge(const NativeManifest &manifest)
{
    uint64_t bytes = checkedSum(sizeof(NativeManifest) + 2 * AllocationAllowance,
                                checkedProduct(manifest.segments.capacity(),
                                               sizeof(NativeSegmentRef)));
    for (const auto &row : manifest.segments)
        bytes = checkedSum(bytes, manifestRowCharge(row));
    return bytes;
}

// Operation-local accounting for an initially empty output manifest.
struct ManifestBuildCharge
{
    uint64_t rowBytes = 0;

    uint64_t bytes(size_t capacity) const
    {
        return checkedSum(checkedSum(sizeof(NativeManifest) + 2 * AllocationAllowance,
                                     checkedProduct(capacity, sizeof(NativeSegmentRef))), rowBytes);
    }

    uint64_t bytes(const NativeManifest &manifest) const
    {
        return bytes(manifest.segments.capacity());
    }

    template <typename CheckScratch>
    bool reserve(NativeManifest &manifest, size_t capacity, uint64_t pending,
                 uint64_t limit, const CheckScratch &checkScratch)
    {
        if (capacity > manifest.segments.max_size()
            || checkedSum(bytes(std::max(capacity, manifest.segments.capacity())), pending) > limit)
            return false;
        if (capacity <= manifest.segments.capacity())
            return true;
        const uint64_t oldVector = checkedProduct(manifest.segments.capacity(),
                                                  sizeof(NativeSegmentRef));
        checkScratch(checkedSum(checkedProduct(capacity, sizeof(NativeSegmentRef)), pending));
        manifest.segments.reserve(capacity);
        if (checkedSum(bytes(manifest), pending) > limit)
            return false;
        // Check the actual allocation with the old vector still charged.
        checkScratch(checkedSum(oldVector, pending));
        return true;
    }

    template <typename CheckScratch>
    bool append(NativeManifest &manifest, NativeSegmentRef &row, uint64_t limit,
                const CheckScratch &checkScratch)
    {
        const uint64_t pending = manifestRowCharge(row);
        if (manifest.segments.size() == manifest.segments.capacity()) {
            const size_t capacity = grownCapacity(manifest.segments.capacity(),
                                                  manifest.segments.max_size());
            if (capacity <= manifest.segments.size()
                || !reserve(manifest, capacity, pending, limit, checkScratch))
                return false;
        }
        if (checkedSum(bytes(manifest), pending) > limit)
            return false;
        checkScratch(pending);
        manifest.segments.push_back(std::move(row));
        rowBytes = checkedSum(rowBytes, manifestRowCharge(manifest.segments.back()));
        if (bytes(manifest) > limit)
            return false;
        checkScratch(0);
        return true;
    }

    template <typename CheckScratch>
    bool mergeEmpty(NativeManifest &manifest, NativeSegmentRef &row, uint64_t limit,
                    const CheckScratch &checkScratch)
    {
        assert(!manifest.segments.empty() && !manifest.segments.back().id && !row.id);
        const uint64_t pending = manifestRowCharge(row);
        if (checkedSum(bytes(manifest), pending) > limit)
            return false;
        checkScratch(pending);
        const uint64_t oldUpper = manifest.segments.back().upper.key.capacity();
        manifest.segments.back().upper = std::move(row.upper);
        if (oldUpper > rowBytes)
            throw DBStorageError("Native manifest construction charge is inconsistent");
        rowBytes = checkedSum(rowBytes - oldUpper, manifest.segments.back().upper.key.capacity());
        if (bytes(manifest) > limit)
            return false;
        checkScratch(0);
        return true;
    }
};

void syncFileAndDirectory(const std::filesystem::path &path)
{
    std::error_code error;
    if (!DurableFile::syncFile(path, error)
        || !DurableFile::syncParentDirectory(path, error))
        throw DBStorageError("Cannot synchronize native database: " + error.message());
}

void validateSegment(const NativeRunInfo &info, const NativeSegmentRef &segment,
                     const NativeManifest::UUID &family)
{
    if (info.metadata.databaseUuid != family || info.metadata.segmentId != segment.id
        || info.entryCount != segment.recordCount || info.fileBytes != segment.fileBytes
        || info.firstKey.empty() || info.lastKey.empty()
        || (segment.lower.kind == NativeKeyBound::Kind::Key
            && DBKeyCodec::compare(info.firstKey, segment.lower.key) < 0)
        || (segment.upper.kind == NativeKeyBound::Kind::Key
            && DBKeyCodec::compare(info.lastKey, segment.upper.key) >= 0))
        throw DBStorageError("Native segment identity or ownership bounds differ from its manifest");
}

void removeSegmentFiles(const std::filesystem::path &path,
                         const std::vector<uint64_t> &ids) noexcept
{
    for (uint64_t id : ids) {
        try {
            std::error_code ignored;
            std::filesystem::remove(NativeManifest::segmentPath(path, id), ignored);
        }
        catch (...) {}
    }
}

uint64_t nextFreeSegmentId(const std::filesystem::path &path, uint64_t generation,
                          uint64_t &ordinal, bool bulk)
{
    uint64_t id;
    do {
        if (generation > std::numeric_limits<uint32_t>::max() || ordinal > 0x7fffffff)
            throw DBStorageError("Native database segment identifiers are exhausted");
        id = (generation << 32) | (bulk ? 0x80000000ull : 0) | ordinal++;
    } while (std::filesystem::exists(NativeManifest::segmentPath(path, id)));
    return id;
}

bool segmentStartsAfter(const NativeSegmentRef &segment, std::string_view upper) noexcept
{
    return !upper.empty() && segment.lower.kind == NativeKeyBound::Kind::Key
           && DBKeyCodec::compare(segment.lower.key, upper) >= 0;
}

std::string_view clippedSegmentUpper(const NativeSegmentRef &segment,
                                    std::string_view upper) noexcept
{
    std::string_view end = segment.upper.kind == NativeKeyBound::Kind::Key
                               ? segment.upper.key : std::string_view {};
    if (!upper.empty() && (end.empty() || DBKeyCodec::compare(upper, end) < 0))
        end = upper;
    return end;
}

std::optional<NativeRunReader> boundedReader(const std::filesystem::path &path,
                                            const NativeSegmentRef &segment,
                                            const NativeManifest::UUID &family,
                                            uint64_t limit, const char *message)
{
    const auto sourcePath = NativeManifest::segmentPath(path, segment.id);
    const auto info = NativeRunReader::inspect(sourcePath);
    validateSegment(info, segment, family);
    const uint64_t reservation = NativeRunReader::cacheConstructionBytesUpperBound(
        info.pageCount, info.directoryBytes, sourcePath);
    if (reservation > limit)
        return std::nullopt;
    std::optional<NativeRunReader> reader(std::in_place, sourcePath,
                                          RandomAccessFile::Mode::Buffered);
    if (reader->cacheMemoryCharge().activeBytes > reservation)
        throw DBStorageError(message);
    return reader;
}

template <typename Cursor>
inline bool reusableVerifiedPage(const Cursor &cursor, NativeVerifiedPageView &page)
{
    return NativePolicy::PageCompression != NativePageCompression::None
           && cursor.verifiedPage(page) && page.pageSize() == NativeFormat::DefaultPageSize
           && page.workBytes() >= page.pageSize() / 2;
}

template <typename AllocateId, typename WorkerPolicy>
class SegmentOutputBuilder
{
public:
    SegmentOutputBuilder(const std::filesystem::path &path, NativeRunMetadata metadata,
                         uint64_t &compressionReservation, AllocateId allocateId,
                         WorkerPolicy workers, const char *syncMessage)
        : path_(path), metadata_(metadata), compressionReservation_(compressionReservation),
          allocateId_(std::move(allocateId)), workers_(std::move(workers)),
          syncMessage_(syncMessage) {}

    template <typename Finish>
    void prepare(std::string_view key, size_t keyBytes, const Finish &finish)
    {
        const size_t prospective = std::max(maximumKeyBytes_, keyBytes);
        if (output_ && (output_->workBytes() >= NativePolicy::SegmentTargetBytes
                        || writerCharge(output_->pageCount(), prospective) > WriterReservation))
            finish(NativeKeyBound::finite(std::string(key)));
        if (!output_) {
            metadata_.segmentId = allocateId_();
            outputPath_ = NativeManifest::segmentPath(path_, metadata_.segmentId);
            const size_t workers = workers_();
            output_ = std::make_unique<NativeRunWriter>(
                outputPath_, metadata_, NativeFormat::DefaultPageSize,
                NativePolicy::PageCompression, workers);
            compressionReservation_ = NativeRunWriter::compressionWorkerBytes(workers);
        }
        maximumKeyBytes_ = std::max(maximumKeyBytes_, keyBytes);
    }

    template <typename BeforeReset>
    std::optional<NativeSegmentRef> finish(const NativeKeyBound &lower,
                                          const NativeKeyBound &upper,
                                          const BeforeReset &beforeReset)
    {
        if (!output_)
            return std::nullopt;
        output_->finish();
        std::error_code error;
        if (!DurableFile::syncFile(outputPath_, error))
            throw DBStorageError(std::string(syncMessage_) + error.message());
        NativeSegmentRef row {metadata_.segmentId, lower, upper, output_->entryCount(),
                              output_->fileBytes()};
        beforeReset(row.recordCount);
        output_.reset();
        compressionReservation_ = 0;
        maximumKeyBytes_ = 0;
        validateSegment(NativeRunReader::inspect(outputPath_), row, metadata_.databaseUuid);
        return row;
    }

    NativeRunWriter *operator->() const noexcept { return output_.get(); }
    void reset() noexcept { output_.reset(); }

private:
    const std::filesystem::path &path_;
    NativeRunMetadata metadata_;
    uint64_t &compressionReservation_;
    AllocateId allocateId_;
    WorkerPolicy workers_;
    const char *syncMessage_;
    std::unique_ptr<NativeRunWriter> output_;
    std::filesystem::path outputPath_;
    size_t maximumKeyBytes_ = 0;
};

struct NodeLedger
{
    std::atomic<uint64_t> bytes {0};
    std::atomic<uint64_t> unitBytes {0};
    uint64_t             limit;
};

template <typename T>
class ChargedAllocator
{
public:
    using value_type = T;
    NodeLedger *ledger = nullptr;
    explicit ChargedAllocator(NodeLedger *ledger = nullptr) noexcept : ledger(ledger) {}
    template <typename U>
    ChargedAllocator(const ChargedAllocator<U> &other) noexcept : ledger(other.ledger) {}

    T *allocate(size_t count)
    {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        uint64_t charge = checkedSum(count * sizeof(T), AllocationAllowance);
        uint64_t old = ledger->bytes.load();
        do {
            if (charge > ledger->limit || old > ledger->limit - charge)
                throw std::bad_alloc();
        } while (!ledger->bytes.compare_exchange_weak(old, old + charge));
        try {
            T *result = std::allocator<T> {}.allocate(count);
            if (count == 1)
                ledger->unitBytes.store(std::max(ledger->unitBytes.load(), charge));
            return result;
        }
        catch (...) {
            ledger->bytes.fetch_sub(charge);
            throw;
        }
    }

    void deallocate(T *pointer, size_t count) noexcept
    {
        std::allocator<T> {}.deallocate(pointer, count);
        ledger->bytes.fetch_sub(count * sizeof(T) + AllocationAllowance);
    }
    template <typename U>
    bool operator==(const ChargedAllocator<U> &other) const noexcept
    { return ledger == other.ledger; }
    template <typename U>
    bool operator!=(const ChargedAllocator<U> &other) const noexcept
    { return !(*this == other); }
};

struct EncodedLess
{
    using is_transparent = void;
    bool operator()(std::string_view lhs, std::string_view rhs) const noexcept
    { return DBKeyCodec::compare(lhs, rhs) < 0; }
};

struct DeltaValue
{
    DBRecord record {};
    bool     tombstone = false;
};

using OverlayEntry = std::pair<const std::string, DeltaValue>;
using OverlayMap =
    std::map<std::string, DeltaValue, EncodedLess, ChargedAllocator<OverlayEntry>>;

uint64_t entryCharge(const OverlayMap::value_type &entry, uint64_t nodeBytes) noexcept
{
    return nodeBytes + entry.first.capacity() + 1 + AllocationAllowance
           + entry.second.record.text.capacity() + 1 + AllocationAllowance;
}

class MergeRangeCursor
{
public:
    MergeRangeCursor(const std::filesystem::path &path, const NativeSegmentRef &segment,
                     OverlayMap::const_iterator begin, OverlayMap::const_iterator end,
                     uint64_t reservation)
        : begin_(begin), delta_(begin), end_(end)
    {
        if (segment.id) {
            reader_ = std::make_unique<NativeRunReader>(
                NativeManifest::segmentPath(path, segment.id), RandomAccessFile::Mode::Buffered);
            if (reader_->ownedBytes() > reservation)
                throw DBStorageError("Native merge reader exceeded its inspected allocation bound");
            cursor_.emplace(reader_->cursor({}, {}, RECORD_MASK_ALL, true));
        }
        settle();
    }

    bool valid() const noexcept
    { return delta_ != end_ || (cursor_ && cursor_->valid()); }

    std::string_view key() const
    { return fromDelta_ ? std::string_view(delta_->first) : cursor_->encodedKey(); }

    const DBRecord *overlayRecord() const
    { return fromDelta_ ? &delta_->second.record : nullptr; }

    const DBArenaEntry &entry() const { return cursor_->entry(); }

    bool verifiedPage(NativeVerifiedPageView &page) const noexcept
    {
        return !fromDelta_ && cursor_ && cursor_->verifiedPage(page)
               && (delta_ == end_ || DBKeyCodec::compare(delta_->first, page.lastKey()) > 0);
    }

    void skipVerifiedPage()
    {
        cursor_->skipVerifiedPage();
        settle();
    }

    DBRecord record() const
    {
        if (auto overlay = overlayRecord())
            return *overlay;
        const auto &source = entry();
        return {source.label, source.value, source.depthbound,
                std::string(source.text ? source.text : "", source.textLen)};
    }

    void next()
    {
        if (fromDelta_) {
            if (cursor_ && cursor_->valid()
                && !DBKeyCodec::compare(delta_->first, cursor_->encodedKey()))
                cursor_->next();
            ++delta_;
        }
        else
            cursor_->next();
        settle();
    }

    void seekClean(std::string_view key)
    {
        assert(begin_ == end_);
        if (cursor_ && cursor_->valid()
            && DBKeyCodec::compare(cursor_->encodedKey(), key) < 0)
            cursor_->seek(key);
        settle();
    }

    void rewind()
    {
        delta_ = begin_;
        if (cursor_)
            cursor_->seek();
        settle();
    }

private:
    void settle()
    {
        for (;;) {
            const bool physical = cursor_ && cursor_->valid();
            fromDelta_ = delta_ != end_
                         && (!physical
                             || DBKeyCodec::compare(delta_->first, cursor_->encodedKey()) <= 0);
            if (!fromDelta_ || !delta_->second.tombstone)
                return;
            if (physical && !DBKeyCodec::compare(delta_->first, cursor_->encodedKey()))
                cursor_->next();
            ++delta_;
        }
    }

    OverlayMap::const_iterator begin_, delta_, end_;
    std::unique_ptr<NativeRunReader> reader_;
    std::optional<NativeRunReader::Cursor> cursor_;
    bool fromDelta_ = false;
};

class ReaderCache
{
    struct Entry
    {
        uint64_t                         id;
        uint64_t                         retainedCharge, activeCharge, charge;
        size_t                           leases;
        std::shared_ptr<NativeRunReader> reader;
    };
    using ReaderList = std::list<Entry>;
    static constexpr uint64_t EntryCharge = sizeof(Entry) + AllocationAllowance;
    using ReaderIndexEntry = std::pair<const uint64_t, ReaderList::iterator>;
    using ReaderIndex =
        std::map<uint64_t, ReaderList::iterator, std::less<uint64_t>,
                 ChargedAllocator<ReaderIndexEntry>>;
public:
    class Lease
    {
    public:
        // Facade cursors and their operation permits must be destroyed first.
        Lease(std::shared_ptr<NativeRunReader> reader, Entry &entry, ReaderCache &owner) noexcept
            : reader_(std::move(reader)), entry_(&entry), owner_(&owner) {}
        ~Lease() { release(); }
        Lease(Lease &&other) noexcept
            : reader_(std::move(other.reader_)), entry_(other.entry_), owner_(other.owner_)
        { other.entry_ = nullptr; other.owner_ = nullptr; }
        Lease &operator=(Lease &&) = delete;
        Lease(const Lease &) = delete;
        NativeRunReader *operator->() const noexcept { return reader_.get(); }
    private:
        void release() noexcept
        {
            if (!owner_)
                return;
            std::lock_guard<std::mutex> lock(owner_->mutex_);
            assert(entry_->leases);
            --entry_->leases;
            reader_.reset();
            if (!entry_->leases) {
                assert(entry_->reader.use_count() == 1);
                uint64_t retained;
                const bool valid = NativeFormat::checkedAdd(
                                       entry_->reader->cacheRetainedBytes(),
                                       EntryCharge, retained)
                                   && retained <= entry_->activeCharge
                                   && entry_->charge == entry_->activeCharge;
                assert(valid);
                if (!valid)
                    std::terminate();
                owner_->used_ -= entry_->charge - retained;
                entry_->retainedCharge = entry_->charge = retained;
            }
            owner_->wake();
        }
        std::shared_ptr<NativeRunReader> reader_;
        Entry                          *entry_;
        ReaderCache                    *owner_;
    };

    explicit ReaderCache(uint64_t budget, bool expandedCacheEnabled = false)
        : budget_(budget), expandedCacheEnabled_(expandedCacheEnabled),
          index_(std::less<uint64_t> {}, ChargedAllocator<ReaderIndexEntry>(&indexLedger_)),
          emptyIndexBaseCharge_(indexCharge()) {}

    Lease acquire(const std::filesystem::path &path, const NativeSegmentRef &segment,
                  const NativeManifest &manifest)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            bool activationBlocked = false;
            if (auto found = index_.find(segment.id); found != index_.end()) {
                auto it = found->second;
                if (!it->leases) {
                    const uint64_t extra = it->activeCharge - it->retainedCharge;
                    if (!makeRoom(extra, &*it))
                        activationBlocked = true;
                    else {
                        used_ += extra;
                        it->charge = it->activeCharge;
                    }
                }
                if (!activationBlocked) {
                    ++it->leases;
                    auto reader = it->reader;
                    auto &entry = *it;
                    entries_.splice(entries_.begin(), entries_, it);
                    return Lease(std::move(reader), entry, *this);
                }
            }
            if (activationBlocked) {
                // No entry pointer, lease or operation permit crosses this wait.
                // Another waiter may retire or activate the idle target.
                wait(lock);
                continue;
            }
            {
                const auto segmentPath = NativeManifest::segmentPath(path, segment.id);
                NativeRunReader::OpenedFile opened(segmentPath);
                const auto info = opened.info();
                validateSegment(info, segment, manifest.family);
                DecodedCacheOptions cacheOptions;
                if (expandedCacheEnabled_) {
                    size_t physicalRanges = 0;
                    for (const auto &range : manifest.segments)
                        physicalRanges += range.id != 0;
                    const uint64_t share = budget_ / std::max(physicalRanges, size_t(1));
                    const uint64_t cap = std::clamp(share, MiB, 4 * MiB);
                    cacheOptions.maxDecodedBytes = size_t(cap - cap % info.pageSize);
                }
                const uint64_t reservation =
                    checkedSum(NativeRunReader::cacheConstructionBytesUpperBound(
                                   info.pageCount, info.directoryBytes, segmentPath, cacheOptions),
                               EntryCharge);
                if (checkedSum(reservation, checkedSum(NodeChargeBound, emptyIndexBaseCharge_))
                    > budget_)
                    throw DBStorageError("Native reader exceeds its configured memory reserve");
                if (makeRoom(checkedSum(reservation, NodeChargeBound))) {
                    // Map only the admitted file; failed mappings keep its buffered handle.
                    auto pending = index_.end();
                    try {
                        indexLedger_.limit = checkedSum(indexLedger_.bytes.load(), NodeChargeBound);
                        const auto inserted = index_.emplace(segment.id, entries_.end());
                        if (!inserted.second)
                            throw DBStorageError("Native reader cache contains a duplicate segment");
                        pending = inserted.first;
                        auto reader = std::make_shared<NativeRunReader>(
                            std::move(opened), RandomAccessFile::Mode::PreferMapping, cacheOptions);
                        const auto charge = reader->cacheMemoryCharge();
                        uint64_t retained = checkedSum(charge.retainedBytes, EntryCharge);
                        uint64_t active = checkedSum(charge.activeBytes, EntryCharge);
                        if (retained > active || active > reservation)
                            throw DBStorageError("Native segment reader exceeded its inspected allocation bound");
                        entries_.push_front({segment.id, retained, active, active, 1, reader});
                        pending->second = entries_.begin();
                        used_ += active;
                        return Lease(std::move(reader), entries_.front(), *this);
                    }
                    catch (...) {
                        if (pending != index_.end())
                            index_.erase(pending);
                        wake();
                        throw;
                    }
                }
            }
            // Preparation, metadata copies and generated path are gone before waiting.
            wait(lock);
        }
    }

    void retire(uint64_t id)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto found = index_.find(id); found != index_.end()) {
            auto it = found->second;
            if (!it->leases) {
                assert(it->reader.use_count() == 1);
                eraseEntry(it);
                wake();
            }
        }
    }
private:
    // Waiters and notifiers both hold mutex_, so a zero count cannot miss a wait.
    void wait(std::unique_lock<std::mutex> &lock)
    {
        ++waiters_;
        changed_.wait(lock);
        --waiters_;
    }

    void wake() noexcept
    {
        if (waiters_)
            changed_.notify_all();
    }

    uint64_t indexCharge() const noexcept
    {
        return sizeof(indexLedger_) + sizeof(index_) + sizeof(emptyIndexBaseCharge_)
               + indexLedger_.bytes.load();
    }

    uint64_t available() const noexcept
    {
        const uint64_t indexBytes = indexCharge();
        return used_ <= budget_ && indexBytes <= budget_ - used_
                   ? budget_ - used_ - indexBytes : 0;
    }

    ReaderList::iterator eraseEntry(ReaderList::iterator it)
    {
        auto indexed = index_.find(it->id);
        assert(indexed != index_.end() && indexed->second == it);
        index_.erase(indexed);
        used_ -= it->charge;
        return entries_.erase(it);
    }

    // Called only under mutex_; list nodes stay stable across splice.
    bool makeRoom(uint64_t extra, const Entry *protectedEntry = nullptr)
    {
        bool released = false;
        if (!expandedCacheEnabled_) {
            for (auto idle = entries_.rbegin();
                 extra > available() && idle != entries_.rend(); ++idle) {
                if (&*idle == protectedEntry || idle->leases)
                    continue;
                assert(idle->reader.use_count() == 1);
                if (!idle->reader->releaseInlineCachedPages())
                    continue;
                uint64_t retained;
                const bool valid = NativeFormat::checkedAdd(
                                       idle->reader->cacheRetainedBytes(),
                                       EntryCharge, retained)
                                   && retained <= idle->charge
                                   && idle->charge <= idle->activeCharge
                                   && idle->charge == idle->retainedCharge;
                assert(valid);
                if (!valid)
                    std::terminate();
                released |= retained < idle->charge;
                used_ -= idle->charge - retained;
                idle->retainedCharge = idle->charge = retained;
            }
        }
        auto it = entries_.end();
        while (extra > available() && it != entries_.begin()) {
            --it;
            if (&*it != protectedEntry && !it->leases) {
                assert(it->reader.use_count() == 1);
                it = eraseEntry(it);
                released = true;
            }
        }
        if (released)
            wake();
        return extra <= available();
    }

    uint64_t               budget_;
    bool                   expandedCacheEnabled_;
    uint64_t               used_ = 0;
    size_t                 waiters_ = 0;
    std::mutex             mutex_;
    std::condition_variable changed_;
    ReaderList             entries_;
    // The allocator charges map nodes (and any sentinel) without retained capacity.
    NodeLedger             indexLedger_ {{0}, {0}, NodeChargeBound};
    ReaderIndex            index_;
    uint64_t               emptyIndexBaseCharge_;
};

}  // namespace

class RapfiDBStorage::Impl
{
    struct ReadState
    {
        uint64_t                              segmentId = 0;
        std::optional<ReaderCache::Lease>      reader;
        // Reverse destruction releases cursor/page/permit before cache charge.
        std::optional<NativeRunReader::Cursor> cursor;
    };

    struct DeleteInterval
    {
        std::string lower, upper;
        const KeyPredicate *allMatch = nullptr;
        uint64_t charge() const noexcept
        {
            return lower.capacity() + upper.capacity() + 2 + 2 * AllocationAllowance;
        }
        bool contains(std::string_view key) const noexcept
        {
            return DBKeyCodec::compare(key, lower) >= 0
                   && (upper.empty() || DBKeyCodec::compare(key, upper) < 0);
        }
        bool disjoint(std::string_view first, std::string_view last) const noexcept
        {
            return DBKeyCodec::compare(last, lower) < 0
                   || (!upper.empty() && DBKeyCodec::compare(first, upper) >= 0);
        }
        bool intersects(const NativeSegmentRef &segment) const noexcept
        {
            return segment.id
                   && (segment.upper.kind != NativeKeyBound::Kind::Key
                       || DBKeyCodec::compare(lower, segment.upper.key) < 0)
                   && (upper.empty() || segment.lower.kind != NativeKeyBound::Kind::Key
                       || DBKeyCodec::compare(segment.lower.key, upper) < 0);
        }
    };

    struct Frozen
    {
        explicit Frozen(NodeLedger &ledger)
            : points(EncodedLess {}, ChargedAllocator<OverlayEntry>(&ledger)) {}
        OverlayMap points;
        uint64_t cutoff = 0;
        uint64_t visibleCount = 0;
        std::shared_ptr<const NativeManifest> base;
    };

public:
    explicit Impl(std::filesystem::path path, RapfiDBStorageOptions options)
        : path_(std::move(path)), options_(options), writerLease_(path_),
          generationLimit_(generationMemoryBudget(checkedBudget(options.memoryBudgetBytes))),
          stagingLimit_(coreMemoryBudget(options.memoryBudgetBytes) / 4),
          manifestLimit_(manifestMemoryLimit(options.memoryBudgetBytes)),
          scratchLimit_(checkedSum(coreMemoryBudget(options.memoryBudgetBytes) / 8,
              options.memoryBudgetBytes >= MetadataBudgetThreshold
                  ? checkedProduct(6, manifestLimit_) : 0)),
          walSoftLimit_(generationLimit_),
          walHardLimit_(checkedSum(2 * generationLimit_, stagingLimit_)),
          ledger_ {{0}, {0}, checkedSum(2 * generationLimit_, stagingLimit_)},
          active_(EncodedLess {}, ChargedAllocator<OverlayEntry>(&ledger_)),
          readers_(readerMemoryBudget(options.memoryBudgetBytes, generationLimit_,
                                      stagingLimit_, scratchLimit_),
                   options.memoryBudgetBytes >= 2ull * 1024 * MiB)
    {
        open();
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        if (options_.automaticCompactionEnabled)
            worker_ = std::thread([this] { workerLoop(); });
#endif
    }

    ~Impl()
    {
        {
            std::lock_guard<std::mutex> lock(writerMutex_);
            shuttingDown_ = true;
            progress_.notify_all();
        }
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        if (worker_.joinable())
            worker_.join();
#endif
        flush();
    }

    static uint64_t checkedBudget(uint64_t bytes)
    {
        if (bytes < MinimumBudget || bytes > std::numeric_limits<size_t>::max())
            throw DBStorageError("Native database memory budget must be at least 128 MiB");
        return bytes;
    }

    bool expandedMetadata() const noexcept
    {
        return options_.memoryBudgetBytes >= MetadataBudgetThreshold;
    }

    struct BulkReserves
    {
        uint64_t builder, compactor;
    };

    BulkReserves bulkReserves(uint64_t metadataLimit) const
    {
        const uint64_t builder = expandedMetadata()
            ? checkedSum(checkedProduct(3, manifestLimit_),
                         coreMemoryBudget(options_.memoryBudgetBytes) / 16)
            : WriterReservation + 2 * metadataLimit + MiB;
        return {builder, expandedMetadata() ? builder
            : NativeRunReader::maximumOwnedBytes() + WriterReservation + scratchLimit_ / 2};
    }

    uint64_t maintenanceReserve(uint64_t bulk) const
    {
        if (!expandedMetadata())
            return scratchLimit_;
        const uint64_t workspace = coreMemoryBudget(options_.memoryBudgetBytes) / 8;
        return checkedSum(checkedProduct(3, manifestLimit_), bulk ? workspace / 2 : workspace);
    }

    void checkMaintenanceScratch(uint64_t bytes) const
    {
        const uint64_t bulk = bulkReservedBytes_.load();
        if (bytes > maintenanceReserve(bulk) || checkedSum(bytes, bulk) > scratchLimit_)
            throw DBStorageError("Native replacement exceeds its maintenance reserve");
    }

    std::filesystem::path path() const { return path_; }

    void diagnose(const char *operation, const char *message) const noexcept
    {
        try {
            ERRORL("Native database " << operation << " failed for "
                                      << pathToConsoleString(path_) << ": " << message);
        }
        catch (...) {}
    }

    void reject(const char *operation, const char *message) noexcept
    {
        stickyError_.store(true);
        if (!rejectedWrite_) {
            rejectedWrite_ = true;
            diagnose(operation, message);
        }
        progress_.notify_all();
    }

    void readFailed(const char *operation, const char *message) const noexcept
    {
        stickyError_.store(true);
        if (!readFailure_.exchange(true))
            diagnose(operation, message);
        progress_.notify_all();
    }

    bool lookupLocked(std::string_view key, DBRecord *record, DBRecordMask mask,
                      ReadState *readState = nullptr) const
    {
        auto it = active_.find(key);
        if (it != active_.end()) {
            if (it->second.tombstone)
                return false;
            if (record)
                record->copyFrom(it->second.record, mask);
            return true;
        }
        if (frozen_) {
            auto frozen = frozen_->points.find(key);
            if (frozen != frozen_->points.end()) {
                if (frozen->second.tombstone)
                    return false;
                if (record)
                    record->copyFrom(frozen->second.record, mask);
                return true;
            }
        }
        return lookupBaseLocked(key, record, mask, readState);
    }

    // Monotone mode is limited to strictly increasing, staging-owned exact keys.
    bool lookupBaseLocked(std::string_view key, DBRecord *record, DBRecordMask mask,
                          ReadState *readState = nullptr, bool monotone = false) const
    {
        const auto &segment = base_->segments[base_->findSegment(key)];
        if (!readState)
            return segment.id && readers_.acquire(path_, segment, *base_)->find(key, record, mask);
        auto &state = *readState;
        if (state.segmentId != segment.id) {
            state.cursor.reset();
            state.reader.reset();
            state.segmentId = 0;
        }
        if (!segment.id)
            return false;
        if (!state.reader) {
            state.reader.emplace(readers_.acquire(path_, segment, *base_));
            state.segmentId = segment.id;
        }
        if (state.cursor) {
            if (!monotone)
                state.cursor->seek(key);
            else if (state.cursor->valid()
                     && DBKeyCodec::compare(state.cursor->encodedKey(), key) < 0) {
                state.cursor->next();
                if (state.cursor->valid()
                    && DBKeyCodec::compare(state.cursor->encodedKey(), key) < 0)
                    state.cursor->seek(key);
            }
        }
        else
            state.cursor.emplace((*state.reader)->cursor(key, {}, RECORD_MASK_ALL, false));
        if (!state.cursor->valid() || DBKeyCodec::compare(state.cursor->encodedKey(), key))
            return false;
        if (record && mask != RECORD_MASK_NONE) {
            const auto &entry = state.cursor->entry();
            std::string text;
            if ((mask & RECORD_MASK_TEXT) && entry.textLen)
                text.assign(entry.text, entry.textLen);
            if (mask & RECORD_MASK_LABEL)
                record->label = entry.label;
            if (mask & RECORD_MASK_VALUE)
                record->value = entry.value;
            if (mask & RECORD_MASK_DEPTHBOUND)
                record->depthbound = entry.depthbound;
            if (mask & RECORD_MASK_TEXT)
                record->text.swap(text);
        }
        return true;
    }

    bool get(const DBKey &key, DBRecord &record, DBRecordMask mask) noexcept
    {
        try {
            EncodedKeyBuffer buffer;
            const auto encoded = encodeKey(key, buffer);
            std::shared_lock<std::shared_mutex> lock(stateMutex_);
            return lookupLocked(encoded, &record, mask);
        }
        catch (const std::exception &error) {
            readFailed("read", error.what());
            return false;
        }
        catch (...) {
            readFailed("read", "unknown read failure");
            return false;
        }
    }

    void withReadAccess(const std::function<void(const ReadAccess &)> &callback)
    {
        class Access final : public ReadAccess
        {
        public:
            explicit Access(const Impl &owner) : owner_(owner) {}
            bool contains(const DBKey &key) const noexcept override
            {
                try {
                    auto encoded = encodeKey(key);
                    std::lock_guard<std::mutex> lock(mutex_);
                    return owner_.lookupLocked(encoded, nullptr, RECORD_MASK_NONE, &state_);
                }
                catch (const std::exception &error) {
                    owner_.readFailed("presence probe", error.what());
                    return true;
                }
                catch (...) {
                    owner_.readFailed("presence probe", "unknown presence failure");
                    return true;
                }
            }
        private:
            const Impl &owner_;
            mutable std::mutex mutex_;
            mutable ReadState state_;
        };
        {
            std::shared_lock<std::shared_mutex> lock(stateMutex_);
            Access access(*this);
            callback(access);
        }
        if (stickyError_.load())
            throw DBStorageError("Native database read access failed");
    }

    uint64_t transactionReserve(size_t count) const
    {
        uint64_t bytes;
        if (!count || count > DBWAL::MaxBatchOperationCount
            || !NativeFormat::checkedMultiply(count, sizeof(DBWALOperationView), bytes))
            throw DBStorageError("Native atomic batch exceeds its supported transaction bound");
        bytes = checkedSum(bytes, 4 * DBWAL::MaxTextLength
                                      + 2 * DBKeyCodec::MaxEncodedSize + 64 * 1024);
        if (bytes > stagingLimit_)
            throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
        return bytes;
    }

    void stageExactDeletes(const DBKey *keys, size_t count, OverlayMap &staged,
                           uint64_t &stagedBytes, uint64_t transactionScratch,
                           std::vector<OverlayMap::iterator> &positions,
                           uint64_t &replacementBytes)
    {
        for (size_t i = 0; i < count; ++i) {
            std::string encoded = encodeKey(keys[i]);
            auto hint = staged.end();
            if (!staged.empty()
                && DBKeyCodec::compare(staged.rbegin()->first, encoded) >= 0) {
                hint = staged.lower_bound(encoded);
                if (hint != staged.end() && !DBKeyCodec::compare(hint->first, encoded))
                    continue;
            }
            uint64_t prospective = checkedSum(stagedBytes,
                NodeChargeBound + encoded.capacity() + 16 + 2 * AllocationAllowance);
            if (prospective > stagingLimit_ - transactionScratch)
                throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
            auto inserted =
                staged.emplace_hint(hint, std::move(encoded), DeltaValue {{}, true});
            stagedBytes = checkedSum(stagedBytes,
                entryCharge(*inserted, ledger_.unitBytes.load()));
        }

        // Each sorted request advances at most once before a sparse lower_bound.
        auto advance = [](auto &points, auto position, std::string_view key) {
            if (position != points.end() && DBKeyCodec::compare(position->first, key) < 0) {
                ++position;
                if (position != points.end() && DBKeyCodec::compare(position->first, key) < 0)
                    position = points.lower_bound(key);
            }
            return position;
        };
        auto active = active_.lower_bound(staged.begin()->first);
        OverlayMap::const_iterator frozen;
        if (frozen_)
            frozen = frozen_->points.lower_bound(staged.begin()->first);
        ReadState readState;
        for (auto entry = staged.begin(); entry != staged.end();) {
            const auto &key = entry->first;
            active = advance(active_, active, key);
            bool inActive = active != active_.end()
                            && !DBKeyCodec::compare(active->first, key);
            bool existed;
            if (inActive)
                existed = !active->second.tombstone;
            else {
                bool inFrozen = false;
                if (frozen_) {
                    frozen = advance(frozen_->points, frozen, key);
                    inFrozen = frozen != frozen_->points.end()
                               && !DBKeyCodec::compare(frozen->first, key);
                }
                existed = inFrozen ? !frozen->second.tombstone
                                   : lookupBaseLocked(key, nullptr, RECORD_MASK_NONE,
                                                      &readState, true);
            }
            if (!existed) {
                stagedBytes -= entryCharge(*entry, ledger_.unitBytes.load());
                entry = staged.erase(entry);
                continue;
            }
            positions.push_back(active);
            if (inActive)
                replacementBytes = checkedSum(replacementBytes,
                    entryCharge(*active, ledger_.unitBytes.load()));
            ++entry;
        }
    }

    size_t mutate(const DBKey *keys, const std::pair<DBKey, DBRecord> *entries,
                  size_t count, DBRecordMask mask, const DBRecord *singleRecord = nullptr) noexcept
    {
        if (!count)
            return 0;
        std::unique_lock<std::mutex> writer(writerMutex_);
        bool isPut = entries || singleRecord;
        bool exactDelete = !isPut && count <= ExactDeleteBatchLimit;
        const char *operation = isPut ? "write" : "delete";
        try {
            if (shuttingDown_ || fatalFailure_ || maintenanceFailed_ || rejectedWrite_
                || readFailure_.load()) {
                reject(operation, "the storage session no longer accepts mutations");
                return 0;
            }
            uint64_t transactionScratch = transactionReserve(count);
            if (!exactDelete) {
                for (size_t i = 0; i < count; ++i) {
                    const DBKey &key = entries ? entries[i].first : keys[i];
                    EncodedKeyBuffer buffer;
                    encodeKey(key, buffer);
                }
            }
            for (;;) {
                std::unique_lock<std::shared_mutex> state(stateMutex_);
                if (readFailure_.load()) {
                    reject(operation, "a read failure prevents further mutations");
                    return 0;
                }
                OverlayMap staged(EncodedLess {}, ChargedAllocator<OverlayEntry>(&ledger_));
                uint64_t stagedBytes = 0;
                uint64_t replacementBytes = 0;
                int64_t countDelta = 0;
                std::vector<OverlayMap::iterator> deletePositions;
                // Point cursor leases end before WAL work or a capacity wait.
                if (exactDelete) {
                    uint64_t hintBytes = count * sizeof(OverlayMap::iterator);
                    if (checkedSum(hintBytes, AllocationAllowance)
                        > stagingLimit_ - transactionScratch)
                        throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
                    deletePositions.reserve(count);
                    if (!NativeFormat::checkedMultiply(deletePositions.capacity(),
                                                       sizeof(OverlayMap::iterator), hintBytes))
                        throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
                    uint64_t stagedScratch = checkedSum(transactionScratch,
                        checkedSum(hintBytes, AllocationAllowance));
                    if (stagedScratch > stagingLimit_)
                        throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
                    stageExactDeletes(keys, count, staged, stagedBytes, stagedScratch,
                                      deletePositions, replacementBytes);
                    countDelta = -int64_t(staged.size());
                }
                else {
                    ReadState readState;
                    for (size_t i = 0; i < count; ++i) {
                        const DBKey &key = entries ? entries[i].first : keys[i];
                        std::string encoded = encodeKey(key);
                        auto prior = staged.find(encoded);
                        DBRecord record {};
                        bool existed;
                        if (prior != staged.end()) {
                            existed = !prior->second.tombstone;
                            if (existed && isPut)
                                record = prior->second.record;
                        }
                        else
                            existed = lookupLocked(encoded, isPut ? &record : nullptr,
                                                   RECORD_MASK_ALL, &readState);
                        if (isPut) {
                            const auto &sourceRecord = entries ? entries[i].second : *singleRecord;
                            if ((!existed || (mask & RECORD_MASK_TEXT))
                                && sourceRecord.text.size() > DBWAL::MaxTextLength)
                                throw DBStorageError("Native database text exceeds 65,530 bytes");
                            if (existed) {
                                record.copyFrom(sourceRecord,
                                                DBRecordMask(mask & RECORD_MASK_LVDB));
                                if (mask & RECORD_MASK_TEXT) {
                                    std::string text(sourceRecord.text.data(), sourceRecord.text.size());
                                    record.text.swap(text);
                                }
                                record.label = normalizedRecordLabel(
                                    record.label, record.value, record.depthbound, record.text.size());
                            }
                            else {
                                record = sourceRecord;
                                record.label = normalizedRecordLabel(
                                    record.label, record.value, record.depthbound, record.text.size());
                                ++countDelta;
                            }
                            if (record.text.size() > DBWAL::MaxTextLength)
                                throw DBStorageError("Native database text exceeds 65,530 bytes");
                            uint64_t oldCharge = prior == staged.end() ? 0
                                : entryCharge(*prior, ledger_.unitBytes.load());
                            uint64_t prospective = stagedBytes - oldCharge;
                            prospective = checkedSum(prospective,
                                NodeChargeBound
                                    + (prior == staged.end() ? encoded.capacity()
                                                            : prior->first.capacity())
                                    + record.text.capacity()
                                    + 2 + 2 * AllocationAllowance);
                            if (prospective > stagingLimit_ - transactionScratch)
                                throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
                            if (prior == staged.end()) {
                                prior = staged.emplace(std::move(encoded),
                                                       DeltaValue {std::move(record), false}).first;
                            }
                            else {
                                prior->second.record = std::move(record);
                                prior->second.tombstone = false;
                            }
                            stagedBytes = checkedSum(stagedBytes - oldCharge,
                                entryCharge(*prior, ledger_.unitBytes.load()));
                        }
                        else if (existed) {
                            --countDelta;
                            uint64_t oldCharge = prior == staged.end() ? 0
                                : entryCharge(*prior, ledger_.unitBytes.load());
                            uint64_t prospective = checkedSum(stagedBytes - oldCharge,
                                NodeChargeBound + encoded.capacity() + 16
                                    + 2 * AllocationAllowance);
                            if (prospective > stagingLimit_ - transactionScratch)
                                throw DBStorageError("Native atomic batch exceeds its configured staging reserve");
                            if (prior == staged.end()) {
                                prior = staged.emplace(std::move(encoded), DeltaValue {{}, true}).first;
                            }
                            else {
                                prior->second.record = {};
                                prior->second.tombstone = true;
                            }
                            stagedBytes = checkedSum(stagedBytes - oldCharge,
                                entryCharge(*prior, ledger_.unitBytes.load()));
                        }
                    }
                }
                if (staged.empty())
                    return 0;
                uint64_t stageBytes = stagedBytes;
                if (stageBytes > generationLimit_)
                    throw DBStorageError("Native atomic batch exceeds one mutation generation");
                std::vector<DBWALOperationView> operations;
                operations.reserve(staged.size());
                for (const auto &entry : staged) {
                    if (!exactDelete) {
                        auto replaced = active_.find(entry.first);
                        if (replaced != active_.end())
                            replacementBytes = checkedSum(
                                replacementBytes, entryCharge(*replaced, ledger_.unitBytes.load()));
                    }
                    operations.push_back({entry.second.tombstone ? DBWALOperation::Type::Delete
                                                                : DBWALOperation::Type::Put,
                                          entry.first,
                                          entry.second.tombstone ? nullptr : &entry.second.record});
                }
                uint64_t frameBytes = DBWAL::encodedBatchBytes(operations.data(), operations.size());
                uint64_t replayBytes = checkedSum(
                    staged.size() * (sizeof(DBWALOperation) + 128) + 64,
                    frameBytes - DBWAL::BatchHeaderSize - DBWAL::ProvisionalFooterSize
                               - DBWAL::CommitSealSize);
                if (replayBytes > stagingLimit_)
                    throw DBStorageError("Native atomic batch exceeds its bounded replay allowance");
                if (frameBytes > stagingLimit_)
                    throw DBStorageError("Native atomic batch exceeds its WAL frame reserve");
                uint64_t nextActive = checkedSum(activeBytes_ - replacementBytes, stageBytes);
                uint64_t walBytes = wal_->lastValidOffset() - DBWAL::FileHeaderSize;
                if (nextActive > generationLimit_ || walBytes > walHardLimit_ - frameBytes) {
                    operations.clear();
                    operations.shrink_to_fit();
                    std::vector<OverlayMap::iterator> {}.swap(deletePositions);
                    staged.clear();
                    state.unlock();
                    if (fatalFailure_ || maintenanceFailed_ || shuttingDown_
                        || readFailure_.load()) {
                        reject(operation, "maintenance did not release mutation capacity");
                        return 0;
                    }
                    requested_ = true;
                    progress_.notify_all();
                    if (!hasWorker() && !jobRunning_) {
                        if (!maintain(writer)) {
                            reject(operation, "maintenance did not release mutation capacity");
                            return 0;
                        }
                    }
                    else
                        progress_.wait(writer);
                    if (fatalFailure_ || maintenanceFailed_ || shuttingDown_ || rejectedWrite_
                        || readFailure_.load()) {
                        reject(operation, "maintenance did not release mutation capacity");
                        return 0;
                    }
                    continue;
                }
                uint64_t nextCount = countDelta >= 0
                    ? checkedSum(logicalCount_, uint64_t(countDelta))
                    : logicalCount_ - uint64_t(-countDelta);
                if (nextCount > std::numeric_limits<size_t>::max())
                    throw DBStorageError("Native database record count does not fit this platform");
                try { wal_->append(operations.data(), operations.size()); }
                catch (...) {
                    fatalFailure_ = true;
                    throw;
                }
                size_t positionIndex = 0;
                while (!staged.empty()) {
                    auto node = staged.extract(staged.begin());
                    if (exactDelete) {
                        auto hint = deletePositions[positionIndex++];
                        if (hint != active_.end() && !DBKeyCodec::compare(hint->first, node.key()))
                            hint = active_.erase(hint);
                        active_.insert(hint, std::move(node));
                    }
                    else {
                        auto old = active_.find(node.key());
                        if (old != active_.end())
                            active_.erase(old);
                        active_.insert(std::move(node));
                    }
                }
                activeBytes_ = nextActive;
                logicalCount_ = nextCount;
                deletePositions.clear();
                state.unlock();
                if (options_.automaticCompactionEnabled
                    && (activeBytes_ >= generationLimit_ * 3 / 4
                        || wal_->lastValidOffset() - DBWAL::FileHeaderSize >= walSoftLimit_)) {
                    requested_ = true;
                    progress_.notify_all();
                    if (!hasWorker())
                        maintain(writer);
                }
                return isPut ? 0 : size_t(-countDelta);
            }
        }
        catch (const std::exception &error) {
            reject(operation, error.what());
            return 0;
        }
        catch (...) {
            reject(operation, "unknown mutation failure");
            return 0;
        }
    }

    bool flush() noexcept
    {
        std::lock_guard<std::mutex> writer(writerMutex_);
        try {
            wal_->sync();
            return !fatalFailure_ && !rejectedWrite_ && !readFailure_.load();
        }
        catch (const std::exception &error) {
            diagnose("flush", error.what());
            return false;
        }
    }

    bool compact() noexcept
    {
        std::unique_lock<std::mutex> writer(writerMutex_);
        while (jobRunning_ && !shuttingDown_)
            progress_.wait(writer);
        if (shuttingDown_ || fatalFailure_ || readFailure_.load())
            return false;
        maintenanceFailed_ = false;
        return maintain(writer);
    }

    bool hasError() const noexcept { return stickyError_.load(); }

    size_t size() const noexcept
    {
        std::shared_lock<std::shared_mutex> lock(stateMutex_);
        return size_t(logicalCount_);
    }

private:
    bool hasWorker() const noexcept
    {
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        return worker_.joinable();
#else
        return false;
#endif
    }

    void validateFiles(const NativeManifest &manifest) const
    {
        manifest.validate();
        if (manifestCharge(manifest) > manifestLimit_)
            throw DBStorageError("Native manifest exceeds its reserved resident metadata");
        for (const auto &segment : manifest.segments) {
            if (!segment.id)
                continue;
            auto info = NativeRunReader::inspect(NativeManifest::segmentPath(path_, segment.id));
            validateSegment(info, segment, manifest.family);
        }
    }

    void open();
    bool maintain(std::unique_lock<std::mutex> &writer);
    std::shared_ptr<NativeManifest> buildReplacement(const Frozen &frozen,
                                                     std::vector<uint64_t> &outputs,
                                                     const DeleteInterval *deletion = nullptr);
    uint64_t allocateSegmentId(uint64_t generation, bool bulk = false);
    void cleanup(const NativeManifest &previous, const NativeManifest &current) noexcept;
    void workerLoop() noexcept;

public:
    void scanEncoded(std::string_view lower, std::string_view upper, bool exclusiveLower,
                     DBRecordMask mask,
                     const std::function<ScanAction(const DBKeyView &)> &select,
                     const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) const;
    std::vector<ScanRange> partition(const DBKey &start, const DBKey *end, size_t maximum) noexcept;
    std::optional<size_t> deleteRange(const ScanRange &range, std::optional<size_t> expectedCount,
                                      const KeyPredicate &allMatch = {});
    using VerifiedPageSink = std::function<bool(const NativeVerifiedPageView &)>;
    // False declines before publication; both sinks run synchronously.
    using PopulationProducer =
        std::function<bool(const SortedRecordSink &, const VerifiedPageSink &)>;
    std::optional<size_t> populate(const PopulationProducer &produce);
    std::optional<size_t> populateFrom(Impl &source, const ScanRange &range,
                                      const KeyPredicate &select);
    std::optional<size_t> merge(const SortedRecordProducer &produce,
                                const SortedRecordConflictResolver &resolve,
                                const SortedMergeOptions &options);

private:
    std::filesystem::path path_;
    RapfiDBStorageOptions options_;
    DBWriterLock         writerLease_;
    uint64_t generationLimit_;
    uint64_t stagingLimit_;
    uint64_t manifestLimit_;
    uint64_t scratchLimit_;
    uint64_t walSoftLimit_;
    uint64_t walHardLimit_;
    NodeLedger ledger_;
    OverlayMap active_;
    uint64_t activeBytes_ = 0;
    std::shared_ptr<Frozen> frozen_;
    std::shared_ptr<const NativeManifest> base_;
    uint64_t logicalCount_ = 0;
    std::unique_ptr<DBWAL> wal_;
    mutable ReaderCache readers_;
    mutable std::shared_mutex stateMutex_;
    std::mutex writerMutex_;
    mutable std::condition_variable progress_;
    bool requested_ = false;
    bool jobRunning_ = false;
    bool shuttingDown_ = false;
    bool maintenanceFailed_ = false;
    bool fatalFailure_ = false;
    bool rejectedWrite_ = false;
    bool pendingCheckpoint_ = false;
    mutable std::atomic<bool> readFailure_ {false};
    mutable std::atomic<bool> stickyError_ {false};
    uint64_t nextSegmentOrdinal_ = 1;
    uint64_t nextBulkOrdinal_ = 1;
    bool bulkAttempt_ = false;
    std::atomic<uint64_t> bulkReservedBytes_ {0};
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    std::thread worker_;
#endif
};

void RapfiDBStorage::Impl::open()
{
    // Restoration can retain recovery and restored roots together.
    if (expandedMetadata()
        && checkedSum(checkedProduct(2, manifestLimit_), MiB) > scratchLimit_)
        throw DBStorageError("Native startup metadata exceeds its maintenance reserve");
    const auto walPath = NativeManifest::walPath(path_);
    auto validate = [this](const NativeManifest &manifest) { validateFiles(manifest); };
    auto exists = [](const std::filesystem::path &path) {
        return std::filesystem::exists(std::filesystem::symlink_status(path));
    };
    if (exists(path_) || exists(NativeManifest::backupPath(path_))) {
        base_ = std::make_shared<NativeManifest>(
            NativeManifest::reconcile(path_, validate, manifestLimit_));
        DBWAL::reconcileCheckpoint(walPath, base_->family, base_->appliedLSN);
        if (!std::filesystem::exists(walPath))
            throw DBStorageError("Native database WAL is missing");
        if (std::filesystem::file_size(walPath) > walHardLimit_ + DBWAL::FileHeaderSize)
            throw DBStorageError("Native database WAL exceeds the configured recovery bound");
        wal_ = std::make_unique<DBWAL>(DBWAL::open(walPath, base_->family, DBWAL::Access::ReadWrite));
    }
    else {
        const auto parts = NativeManifest::partsPath(path_);
        const auto stagedWal = parts / "initial.wal";
        const auto partsStatus = std::filesystem::symlink_status(parts);
        const auto walStatus = std::filesystem::symlink_status(walPath);
        const bool resume = std::filesystem::exists(walStatus);
        const bool hasTemporary = exists(NativeManifest::temporaryPath(path_));
        if (exists(DBWAL::checkpointBackupPath(walPath))
            || exists(DBWAL::checkpointTemporaryPath(walPath)) || (hasTemporary && !resume)
            || ((resume || std::filesystem::exists(partsStatus))
                && !std::filesystem::is_directory(partsStatus)))
            throw DBStorageError("Native database has ambiguous artifacts without a manifest");
        if (std::filesystem::exists(partsStatus)) {
            for (const auto &entry : std::filesystem::directory_iterator(parts))
                if (hasTemporary || entry.path() != stagedWal)
                    throw DBStorageError("Native database has ambiguous parts without a manifest");
        }
        auto initial = std::make_shared<NativeManifest>();
        initial->segments.push_back({});
        std::random_device random;
        DBWAL::UUID family;
        for (auto &byte : family)
            byte = uint8_t(random());
        if (resume) {
            initial->family = DBWAL::initialFamily(walPath);
            if (hasTemporary)
                initial->discardInitialTemporary(path_);
        }
        else
            std::filesystem::create_directories(parts);
        wal_ = std::make_unique<DBWAL>(
            DBWAL::publishInitial(walPath, stagedWal, family, resume ? &initial->family : nullptr));
        initial->family = family;
        NativeManifest::publish(path_, *initial, validate, nullptr, manifestLimit_);
        base_ = std::move(initial);
    }
    logicalCount_ = base_->recordCount;
    if (logicalCount_ > std::numeric_limits<size_t>::max())
        throw DBStorageError("Native database record count does not fit this platform");
    wal_->replay(base_->appliedLSN, [this](const DBWALBatch &batch) {
        uint64_t indexBytes = batch.operations.size() * sizeof(size_t);
        uint64_t temporary = checkedSum(indexBytes, 4 * DBWAL::MaxTextLength
                                                       + 2 * DBKeyCodec::MaxEncodedSize + 64 * 1024);
        if (checkedSum(manifestCharge(*base_), temporary) > scratchLimit_)
            throw DBStorageError("Native WAL replay index exceeds its scratch reserve");
        std::vector<size_t> finalOperations;
        finalOperations.reserve(batch.operations.size());
        for (size_t i = 0; i < batch.operations.size(); ++i)
            finalOperations.push_back(i);
        std::sort(finalOperations.begin(), finalOperations.end(), [&](size_t lhs, size_t rhs) {
            int order = DBKeyCodec::compare(batch.operations[lhs].key, batch.operations[rhs].key);
            return order < 0 || (order == 0 && lhs < rhs);
        });
        size_t distinct = 0;
        for (size_t i = 0; i < finalOperations.size();) {
            size_t end = i + 1;
            while (end < finalOperations.size()
                   && batch.operations[finalOperations[i]].key
                          == batch.operations[finalOperations[end]].key)
                ++end;
            finalOperations[distinct++] = finalOperations[end - 1];
            i = end;
        }
        finalOperations.resize(distinct);
        // Complete operations permit releasing every replaced overlay node
        // before copying replacements. Repeated keys retain their last operation.
        for (size_t index : finalOperations) {
            const auto &operation = batch.operations[index];
            bool existed = lookupLocked(operation.key, nullptr, RECORD_MASK_NONE);
            if (operation.type == DBWALOperation::Type::Put && !existed)
                logicalCount_ = checkedSum(logicalCount_, 1);
            else if (operation.type == DBWALOperation::Type::Delete && existed)
                --logicalCount_;
            auto old = active_.find(operation.key);
            if (old != active_.end()) {
                activeBytes_ -= entryCharge(*old, ledger_.unitBytes.load());
                active_.erase(old);
            }
        }
        for (size_t index : finalOperations) {
            const auto &operation = batch.operations[index];
            DeltaValue value;
            value.tombstone = operation.type == DBWALOperation::Type::Delete;
            if (!value.tombstone) {
                value.record = operation.record;
                value.record.label = normalizedRecordLabel(value.record.label, value.record.value,
                                                           value.record.depthbound,
                                                           value.record.text.size());
            }
            auto inserted = active_.emplace(operation.key, std::move(value));
            activeBytes_ = checkedSum(
                activeBytes_, entryCharge(*inserted.first, ledger_.unitBytes.load()));
            if (activeBytes_ > 2 * generationLimit_)
                throw DBStorageError("Native WAL replay exceeds the two-generation recovery reserve");
        }
    }, stagingLimit_);
    if (logicalCount_ > std::numeric_limits<size_t>::max())
        throw DBStorageError("Native database record count does not fit this platform");
    NativeManifest::discardRecovery(path_, *base_, validate, manifestLimit_);
    if (base_->appliedLSN > wal_->baseLSN()) {
        wal_->checkpoint(base_->appliedLSN);
    }
    if (activeBytes_ > generationLimit_
        || wal_->lastValidOffset() - DBWAL::FileHeaderSize >= walSoftLimit_) {
        std::unique_lock<std::mutex> writer(writerMutex_);
        if (!maintain(writer))
            throw DBStorageError("Native database recovery compaction failed");
    }
}

std::shared_ptr<NativeManifest>
RapfiDBStorage::Impl::buildReplacement(const Frozen &frozen,
                                      std::vector<uint64_t> &outputs,
                                      const DeleteInterval *deletion)
{
    const auto &old = *frozen.base;
    const KeyPredicate *const allMatch = deletion ? deletion->allMatch : nullptr;
    if (allMatch && (!frozen.points.empty() || frozen.cutoff != old.appliedLSN
                     || frozen.visibleCount != old.recordCount))
        return {};
    if (old.generation >= std::numeric_limits<uint32_t>::max())
        throw DBStorageError("Native database segment generation is exhausted");
    const uint64_t oldCharge = manifestCharge(old);
    auto next = std::make_shared<NativeManifest>();
    ManifestBuildCharge nextCharge;
    next->family = old.family;
    next->generation = old.generation + 1;
    next->appliedLSN = frozen.cutoff;
    next->recordCount = frozen.visibleCount;
    struct RangeTask
    {
        const NativeSegmentRef *parent;
        OverlayMap::const_iterator begin, end;
        uint64_t sourceReservation;
    };
    std::vector<RangeTask> tasks;
    // Per-worker bounds, paths and pending result rows stay outside reader/writer reserves.
    constexpr uint64_t WorkerTemporaryReserve = 256 * 1024;
    constexpr uint64_t SharedTemporaryReserve = 64 * 1024;
    uint64_t workerReservation = WriterReservation + WorkerTemporaryReserve;
    uint64_t threadReservation = 0;
    auto scratchCharge = [&]() {
        uint64_t temporary = checkedSum(oldCharge, nextCharge.bytes(*next));
        temporary = checkedSum(temporary, checkedProduct(outputs.capacity(), sizeof(uint64_t)));
        temporary = checkedSum(temporary, checkedProduct(tasks.capacity(), sizeof(RangeTask)));
        temporary = checkedSum(temporary, SharedTemporaryReserve);
        if (deletion)
            temporary = checkedSum(temporary, deletion->charge());
        return checkedSum(temporary, threadReservation);
    };
    auto checkScratch = [&](uint64_t extra) {
        checkMaintenanceScratch(checkedSum(checkedSum(scratchCharge(), workerReservation), extra));
    };
    auto appendRange = [&](NativeSegmentRef segment) {
        if (!nextCharge.append(*next, segment, manifestLimit_, checkScratch))
            throw DBStorageError("Native replacement manifest exceeds its resident metadata reserve");
    };

    size_t touchedRanges = 0;
    auto delta = frozen.points.cbegin();
    for (const auto &parent : old.segments) {
        auto endDelta = parent.upper.kind == NativeKeyBound::Kind::Key
                            ? frozen.points.lower_bound(parent.upper.key)
                            : frozen.points.cend();
        touchedRanges += delta != endDelta || (deletion && deletion->intersects(parent));
        delta = endDelta;
    }
    if (delta != frozen.points.cend())
        throw DBStorageError("Native compaction left mutations outside the ownership directory");
    checkScratch(checkedSum(checkedProduct(touchedRanges, sizeof(RangeTask)), AllocationAllowance));
    tasks.reserve(touchedRanges);
    checkScratch(0);
    // With no rewrites, the complete pre-coalescing row count is exact.
    if (!touchedRanges
        && !nextCharge.reserve(*next, old.segments.size(), 0, manifestLimit_, checkScratch))
        throw DBStorageError("Native replacement manifest exceeds its resident metadata reserve");
    uint64_t maximumSourceReservation = 0;
    delta = frozen.points.cbegin();
    for (const auto &parent : old.segments) {
        auto endDelta = parent.upper.kind == NativeKeyBound::Kind::Key
                            ? frozen.points.lower_bound(parent.upper.key)
                            : frozen.points.cend();
        if (delta == endDelta && !(deletion && deletion->intersects(parent))) {
            appendRange(parent);
            continue;
        }
        uint64_t sourceReservation = 0;
        if (parent.id) {
            auto info = NativeRunReader::inspect(NativeManifest::segmentPath(path_, parent.id));
            validateSegment(info, parent, old.family);
            sourceReservation =
                NativeRunReader::ownedBytesUpperBound(info.pageCount, info.directoryBytes);
        }
        maximumSourceReservation = std::max(maximumSourceReservation, sourceReservation);
        tasks.push_back({&parent, delta, endDelta, sourceReservation});
        delta = endDelta;
    }

    const uint64_t perWorkerReservation =
        checkedSum(maximumSourceReservation, WriterReservation + WorkerTemporaryReserve);
    // The maintenance caller occupies one admitted reader/writer slot.
    size_t workerCount = 1;
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    // Completed metadata and one serialized old/new vector growth must fit even
    // after worker admission. A serial fallback keeps the incremental checks.
    const uint64_t bulk = bulkReservedBytes_.load();
    uint64_t fixedCharge = checkedSum(checkedProduct(tasks.capacity(), sizeof(RangeTask)),
                                      SharedTemporaryReserve + AllocationAllowance);
    if (expandedMetadata()) {
        fixedCharge = checkedSum(fixedCharge, checkedProduct(3, manifestLimit_));
        fixedCharge = checkedSum(fixedCharge, checkedProduct(outputs.capacity(), sizeof(uint64_t)));
    }
    else {
        fixedCharge = checkedSum(fixedCharge, oldCharge);
        fixedCharge = checkedSum(fixedCharge, bulk);
        fixedCharge = checkedSum(fixedCharge, checkedProduct(3, manifestLimit_));
    }
    const uint64_t reserve = maintenanceReserve(bulk);
    const uint64_t available = fixedCharge >= reserve ? 0 : reserve - fixedCharge;
    const uint64_t perWorker = checkedSum(perWorkerReservation, sizeof(std::thread));
    workerCount = std::max(size_t(1), std::min({tasks.size(), databaseMaintenanceThreads(),
                                               size_t(available / perWorker)}));
    threadReservation = checkedSum(checkedProduct(workerCount - 1, sizeof(std::thread)),
                                    AllocationAllowance);
#endif
    workerReservation = workerCount == 1 ? WriterReservation + WorkerTemporaryReserve
                                        : checkedProduct(workerCount, perWorkerReservation);
    checkScratch(0);

    std::mutex resultMutex;
    std::atomic<size_t> nextTask {0};
    std::atomic<bool> cancelled {false};
    std::atomic<bool> mismatch {false};
    std::exception_ptr failure;
    uint64_t provedRemoved = 0;
    auto rewriteRange = [&](const RangeTask &task) {
        if (workerCount == 1) {
            workerReservation = checkedSum(task.sourceReservation,
                                           WriterReservation + WorkerTemporaryReserve);
            checkScratch(0);
        }
        const auto &parent = *task.parent;
        auto delta = task.begin;
        const auto endDelta = task.end;
        std::unique_ptr<NativeRunReader> source;
        std::optional<NativeRunReader::Cursor> cursor;
        if (parent.id) {
            auto sourcePath = NativeManifest::segmentPath(path_, parent.id);
            source = std::make_unique<NativeRunReader>(sourcePath, RandomAccessFile::Mode::Buffered);
            if (source->ownedBytes() > task.sourceReservation)
                throw DBStorageError("Native compaction source exceeded its inspected allocation bound");
            cursor.emplace(source->cursor({}, {}, RECORD_MASK_ALL, true));
        }
        NativeKeyBound childLower = parent.lower;
        uint64_t outputId = 0;
        uint64_t touchedCount = 0;
        uint64_t removedCount = 0;
        uint64_t compressionReservation = 0;
        auto allocateRangeOutput = [&]() {
            outputId = allocateSegmentId(next->generation);
            {
                std::lock_guard<std::mutex> lock(resultMutex);
                reserveOutput(outputs, manifestLimit_, checkScratch, [] {
                    throw DBStorageError(
                        "Native replacement output list exceeds its metadata reserve");
                });
                checkScratch(0);
                // Cleanup owns the ID before any file can be created.
                outputs.push_back(outputId);
            }
            return outputId;
        };
        SegmentOutputBuilder rangeOutput(
            path_, NativeRunMetadata {next->family, 0, next->generation, frozen.cutoff},
            compressionReservation, allocateRangeOutput, [] { return size_t(0); },
            "Cannot sync native segment: ");
        auto finishOutput = [&](NativeKeyBound upper) {
            auto row = rangeOutput.finish(childLower, upper, [&](uint64_t count) {
                touchedCount = checkedSum(touchedCount, count);
            });
            if (!row)
                return;
            {
                std::lock_guard<std::mutex> lock(resultMutex);
                appendRange(std::move(*row));
            }
            childLower = std::move(upper);
        };
        auto prepareOutput = [&](std::string_view key, size_t keyBytes) {
            rangeOutput.prepare(key, keyBytes, finishOutput);
        };
        auto add = [&](std::string_view key, DBLabel label, DBValue value,
                       DBDepthBound depthbound, std::string_view text) {
            prepareOutput(key, key.size());
            rangeOutput->addEncoded(key, label, value, depthbound, text);
        };
        while (delta != endDelta || (cursor && cursor->valid())) {
            if (cancelled.load(std::memory_order_relaxed))
                return;
            bool hasBase = cursor && cursor->valid();
            int comparison = !hasBase ? -1 : delta == endDelta ? 1
                : DBKeyCodec::compare(delta->first, cursor->encodedKey());
            if (comparison <= 0) {
                if (!delta->second.tombstone) {
                    const DBRecord &record = delta->second.record;
                    add(delta->first, record.label, record.value, record.depthbound, record.text);
                }
                ++delta;
                if (comparison == 0)
                    cursor->next();
            }
            else {
                NativeVerifiedPageView page;
                if (deletion && deletion->contains(cursor->encodedKey())) {
                    if (cursor->verifiedPage(page) && deletion->contains(page.lastKey())) {
                        if (allMatch) {
                            if (!cursor->verifiedPageMatches(*allMatch)) {
                                mismatch.store(true, std::memory_order_relaxed);
                                cancelled.store(true, std::memory_order_relaxed);
                                return;
                            }
                            removedCount = checkedSum(removedCount, page.entryCount());
                        }
                        cursor->skipVerifiedPage();
                    }
                    else {
                        if (allMatch) {
                            if (!(*allMatch)(cursor->entry().keyView())) {
                                mismatch.store(true, std::memory_order_relaxed);
                                cancelled.store(true, std::memory_order_relaxed);
                                return;
                            }
                            removedCount = checkedSum(removedCount, 1);
                        }
                        cursor->next();
                    }
                    continue;
                }
                if (reusableVerifiedPage(*cursor, page)
                    && (!deletion || deletion->disjoint(page.firstKey(), page.lastKey()))
                    && (delta == endDelta
                        || DBKeyCodec::compare(delta->first, page.lastKey()) > 0)) {
                    prepareOutput(page.firstKey(),
                                  std::max(page.firstKey().size(), page.lastKey().size()));
                    rangeOutput->appendVerifiedPage(page);
                    cursor->skipVerifiedPage();
                }
                else {
                    const auto &entry = cursor->entry();
                    add(cursor->encodedKey(), entry.label, entry.value, entry.depthbound,
                        {entry.text ? entry.text : "", entry.textLen});
                    cursor->next();
                }
            }
        }
        finishOutput(parent.upper);
        if (!touchedCount || allMatch) {
            std::lock_guard<std::mutex> lock(resultMutex);
            if (allMatch)
                provedRemoved = checkedSum(provedRemoved, removedCount);
            if (!touchedCount)
                appendRange({0, parent.lower, parent.upper, 0, 0});
        }
    };
    auto captureFailure = [&]() {
        cancelled.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(resultMutex);
        if (!failure)
            failure = std::current_exception();
    };
    auto executeTasks = [&]() {
        try {
            while (!cancelled.load(std::memory_order_relaxed)) {
                const size_t index = nextTask.fetch_add(1, std::memory_order_relaxed);
                if (index >= tasks.size())
                    break;
                rewriteRange(tasks[index]);
            }
        }
        catch (...) {
            captureFailure();
        }
    };
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    std::vector<std::thread> workers;
    try {
        workers.reserve(workerCount - 1);
        if (expandedMetadata()) {
            threadReservation = checkedSum(checkedProduct(workers.capacity(), sizeof(std::thread)),
                                           AllocationAllowance);
            checkScratch(0);
        }
        for (size_t i = 1; i < workerCount; ++i)
            workers.emplace_back(executeTasks);
        executeTasks();
    }
    catch (...) {
        captureFailure();
    }
    // Unpublished-file cleanup may run only after every file owner has exited.
    for (auto &worker : workers)
        worker.join();
#else
    executeTasks();
#endif
    if (failure)
        std::rethrow_exception(failure);
    if (mismatch.load(std::memory_order_relaxed))
        return {};

    std::sort(next->segments.begin(), next->segments.end(),
              [](const NativeSegmentRef &lhs, const NativeSegmentRef &rhs) {
                  return compareNativeBounds(lhs.lower, rhs.lower) < 0;
              });
    size_t retained = 0;
    for (size_t i = 0; i < next->segments.size(); ++i) {
        auto &segment = next->segments[i];
        if (retained && !segment.id && !next->segments[retained - 1].id)
            next->segments[retained - 1].upper = std::move(segment.upper);
        else {
            if (retained != i)
                next->segments[retained] = std::move(segment);
            ++retained;
        }
    }
    next->segments.resize(retained);
    if (deletion) {
        uint64_t retainedCount = 0;
        for (const auto &segment : next->segments)
            retainedCount = checkedSum(retainedCount, segment.recordCount);
        if (allMatch) {
            if (checkedSum(retainedCount, provedRemoved) != old.recordCount)
                return {};
            next->recordCount = retainedCount;
        }
        else if (retainedCount != next->recordCount)
            return {};
    }
    next->validate();
    const uint64_t completedCharge = manifestCharge(*next);
    if (completedCharge > manifestLimit_)
        throw DBStorageError("Native replacement manifest exceeds its resident metadata reserve");
    if (expandedMetadata()) {
        std::vector<RangeTask>().swap(tasks);
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        std::vector<std::thread>().swap(workers);
#endif
        uint64_t publication = checkedSum(checkedSum(oldCharge, completedCharge), manifestLimit_);
        publication = checkedSum(publication,
            checkedSum(checkedProduct(outputs.capacity(), sizeof(uint64_t)), SharedTemporaryReserve));
        if (deletion)
            publication = checkedSum(publication, deletion->charge());
        checkMaintenanceScratch(publication);
    }
    std::error_code error;
    auto marker = NativeManifest::segmentPath(path_, 1);
    if (!DurableFile::syncParentDirectory(marker, error))
        throw DBStorageError("Cannot sync native segment directory: " + error.message());
    return next;
}

uint64_t RapfiDBStorage::Impl::allocateSegmentId(uint64_t generation, bool bulk)
{
    std::lock_guard<std::mutex> writer(writerMutex_);
    uint64_t &ordinal = bulk ? nextBulkOrdinal_ : nextSegmentOrdinal_;
    return nextFreeSegmentId(path_, generation, ordinal, bulk);
}

std::optional<size_t>
RapfiDBStorage::Impl::deleteRange(const ScanRange &range, std::optional<size_t> expectedCount,
                                 const KeyPredicate &allMatch)
{
    DeleteInterval deletion {encodeBound(range.lower),
                             range.upper ? encodeBound(*range.upper) : std::string {},
                             expectedCount ? nullptr : &allMatch};
    if ((!expectedCount && !allMatch) || (expectedCount && !*expectedCount)
        || (!deletion.upper.empty()
            && DBKeyCodec::compare(deletion.lower, deletion.upper) >= 0))
        return std::nullopt;
    Frozen job(ledger_);
    std::vector<uint64_t> outputs;
    size_t removedCount = expectedCount.value_or(0);
    uint64_t capturedCount = 0;
    bool armed = false, keepFiles = false;
    struct AttemptGuard
    {
        Impl &owner;
        std::vector<uint64_t> &outputs;
        const bool &armed, &keepFiles;
        ~AttemptGuard()
        {
            if (!armed)
                return;
            if (!keepFiles)
                removeSegmentFiles(owner.path_, outputs);
            std::lock_guard<std::mutex> writer(owner.writerMutex_);
            owner.jobRunning_ = false;
            owner.bulkAttempt_ = false;
            owner.progress_.notify_all();
        }
    } attempt {*this, outputs, armed, keepFiles};
    {
        std::unique_lock<std::mutex> writer(writerMutex_);
        std::unique_lock<std::shared_mutex> state(stateMutex_);
        if (!active_.empty() || frozen_ || jobRunning_ || pendingCheckpoint_ || bulkAttempt_
            || shuttingDown_ || fatalFailure_ || maintenanceFailed_ || stickyError_.load()
            || wal_->lastLSN() != base_->appliedLSN || removedCount > logicalCount_)
            return std::nullopt;
        job.base = base_;
        job.cutoff = wal_->lastLSN();
        capturedCount = logicalCount_;
        job.visibleCount = capturedCount - removedCount;
        jobRunning_ = true;
        bulkAttempt_ = true;
        armed = true;
    }
    auto current = [&]() {
        return base_.get() == job.base.get() && wal_->lastLSN() == job.cutoff
               && logicalCount_ == capturedCount && active_.empty() && !frozen_
               && !pendingCheckpoint_ && !shuttingDown_ && !fatalFailure_ && !maintenanceFailed_
               && !stickyError_.load();
    };
    if (!expectedCount) {
        bool found = false, matched = true;
        // The attempt pins this immutable base against maintenance. Proof
        // finishes in the builder; this probe rejects empty/initial nonmatches.
        constexpr uint64_t ProbeTemporaryReserve = 256 * 1024;
        const uint64_t fixed = checkedSum(
            checkedSum(manifestCharge(*job.base), ProbeTemporaryReserve),
            deletion.charge());
        if (fixed > scratchLimit_)
            return std::nullopt;
        const uint64_t readerLimit = scratchLimit_ - fixed;
        const size_t first = job.base->findSegment(deletion.lower);
        for (size_t index = first; index < job.base->segments.size(); ++index) {
            const auto &segment = job.base->segments[index];
            if (segmentStartsAfter(segment, deletion.upper))
                break;
            if (!segment.id)
                continue;
            const auto end = clippedSegmentUpper(segment, deletion.upper);
            auto reader = boundedReader(path_, segment, job.base->family, readerLimit,
                "Native range probe exceeded its inspected allocation bound");
            if (!reader)
                return std::nullopt;
            reader->scanEncoded(deletion.lower, end, RECORD_MASK_NONE,
                [&](const DBKeyView &key) {
                    found = true;
                    matched = allMatch(key);
                    return ScanAction::Stop;
                },
                [](const DBArenaEntry &) { return true; }, true);
            if (!matched)
                return std::nullopt;
            if (found)
                break;
        }
        {
            std::unique_lock<std::mutex> writer(writerMutex_);
            std::shared_lock<std::shared_mutex> state(stateMutex_);
            if (!current())
                return std::nullopt;
        }
        if (!found)
            return size_t(0);
    }
    auto next = buildReplacement(job, outputs, &deletion);
    if (!next)
        return std::nullopt;
    std::unique_lock<std::mutex> writer(writerMutex_);
    std::unique_lock<std::shared_mutex> state(stateMutex_);
    if (!current())
        return std::nullopt;
    if (!expectedCount) {
        if (next->recordCount > capturedCount
            || capturedCount - next->recordCount > std::numeric_limits<size_t>::max())
            throw DBStorageError("Native range deletion count exceeds this platform");
        removedCount = size_t(capturedCount - next->recordCount);
        if (!removedCount)
            return size_t(0);
    }
    auto validate = [&](const NativeManifest &manifest) {
        if (!sameManifest(manifest, *job.base) && !sameManifest(manifest, *next))
            throw DBStorageError("Native range deletion publication identity is ambiguous");
    };
    auto install = [&]() {
        base_ = next;
        logicalCount_ = next->recordCount;
        pendingCheckpoint_ = true;
    };
    try {
        wal_->sync();
        keepFiles = true;
        NativeManifest::publish(path_, *next, validate, job.base.get(), manifestLimit_);
        install();
        state.unlock();
        wal_->checkpoint(job.cutoff);
        NativeManifest::discardRecovery(path_, *next, validate, manifestLimit_);
        pendingCheckpoint_ = false;
        cleanup(*job.base, *next);
        return removedCount;
    }
    catch (...) {
        if (!state.owns_lock())
            state.lock();
        try {
            const auto failure =
                classifyPublicationFailure(path_, *job.base, *next, manifestLimit_);
            if (failure.state == PublicationState::Next) {
                install();
                keepFiles = true;
                maintenanceFailed_ = true;
            }
            else if (failure.state == PublicationState::Previous) {
                keepFiles = failure.retainOutputs;
            }
            else {
                keepFiles = true;
                fatalFailure_ = true;
                stickyError_.store(true);
            }
        }
        catch (...) {
            keepFiles = true;
            fatalFailure_ = true;
            stickyError_.store(true);
        }
        throw;
    }
}

std::optional<size_t>
RapfiDBStorage::Impl::populate(const PopulationProducer &produce)
{
    std::shared_ptr<const NativeManifest> captured;
    uint64_t tip;
    constexpr uint64_t BuilderFixedReserve = MiB;
    // The producer may trigger destination maintenance. Its builder reserve
    // stays disjoint from the compactor's reader, writer and metadata reserve.
    const uint64_t metadataLimit = expandedMetadata() ? manifestLimit_ : scratchLimit_ / 16;
    const auto reserves = bulkReserves(metadataLimit);
    const uint64_t builderReserve = reserves.builder;
    const uint64_t compactorReserve = reserves.compactor;
    {
        std::unique_lock<std::mutex> writer(writerMutex_);
        std::unique_lock<std::shared_mutex> state(stateMutex_);
        if (logicalCount_ || !active_.empty() || frozen_ || jobRunning_ || pendingCheckpoint_
            || shuttingDown_ || fatalFailure_ || maintenanceFailed_ || stickyError_.load()
            || bulkAttempt_ || wal_->lastLSN() != base_->appliedLSN
            || checkedSum(builderReserve, compactorReserve) > scratchLimit_)
            return std::nullopt;
        if (base_->generation >= std::numeric_limits<uint32_t>::max())
            throw DBStorageError("Native database segment generation is exhausted");
        captured = base_;
        tip = wal_->lastLSN();
        bulkAttempt_ = true;
        bulkReservedBytes_.store(builderReserve);
    }
    std::shared_ptr<NativeManifest> next;
    uint64_t unfinishedId = 0;
    bool keepFiles = false;
    struct AttemptGuard
    {
        Impl &owner;
        std::shared_ptr<const NativeManifest> &captured;
        std::shared_ptr<NativeManifest> &next;
        const uint64_t &unfinishedId;
        const bool &keepFiles;
        ~AttemptGuard()
        {
            if (!keepFiles) {
                try {
                    std::error_code ignored;
                    if (next)
                        for (const auto &segment : next->segments)
                            if (segment.id)
                                std::filesystem::remove(
                                    NativeManifest::segmentPath(owner.path_, segment.id), ignored);
                    if (unfinishedId)
                        std::filesystem::remove(
                            NativeManifest::segmentPath(owner.path_, unfinishedId), ignored);
                }
                catch (...) {}
            }
            next.reset();
            captured.reset();
            std::lock_guard<std::mutex> writer(owner.writerMutex_);
            owner.bulkAttempt_ = false;
            owner.bulkReservedBytes_.store(0);
            owner.progress_.notify_all();
        }
    } attempt {*this, captured, next, unfinishedId, keepFiles};
    const uint64_t oldCharge = manifestCharge(*captured);
    next = std::make_shared<NativeManifest>();
    ManifestBuildCharge nextCharge;
    next->family = captured->family;
    next->generation = captured->generation + 1;
    next->appliedLSN = tip;
    NativeKeyBound childLower = NativeKeyBound::negativeInfinity();
    std::string lastKey;
    bool declined = false;
    std::exception_ptr sinkFailure;
    uint64_t publicationReservation = WriterReservation;
    // Background page compression borrows builder headroom only while its writer is alive.
    uint64_t compressionReservation = 0;
    auto scratchBytes = [&]() {
        uint64_t bytes = checkedSum(oldCharge, nextCharge.bytes(*next));
        bytes = checkedSum(bytes, publicationReservation + BuilderFixedReserve);
        return checkedSum(bytes, compressionReservation);
    };
    auto checkScratch = [&](uint64_t extra) {
        if (checkedSum(scratchBytes(), extra) > builderReserve)
            throw DBStorageError("Native population directory exceeds its builder reserve");
    };
    checkScratch(0);
    auto appendRange = [&](NativeSegmentRef row) {
        if (!nextCharge.append(*next, row, metadataLimit, checkScratch))
            throw DBStorageError("Native population directory exceeds its builder reserve");
    };
    auto allocateOutput = [&]() {
        unfinishedId = allocateSegmentId(next->generation, true);
        return unfinishedId;
    };
    auto compressionWorkers = [&]() {
        const uint64_t used = scratchBytes();
        return NativeRunWriter::compressionWorkers(
            databaseMaintenanceThreads(), used < builderReserve ? builderReserve - used : 0);
    };
    SegmentOutputBuilder output(
        path_, NativeRunMetadata {next->family, 0, next->generation, tip},
        compressionReservation, allocateOutput, compressionWorkers,
        "Cannot sync native population segment: ");
    auto finishOutput = [&](NativeKeyBound upper) {
        auto row = output.finish(childLower, upper, [](uint64_t) {});
        if (!row)
            return;
        appendRange(std::move(*row));
        unfinishedId = 0;
        childLower = std::move(upper);
    };
    auto prepareOutput = [&](std::string_view key, size_t keyBytes) {
        output.prepare(key, keyBytes, finishOutput);
    };
    SortedRecordSink sink = [&](const DBKeyView &key, const DBRecord &record) {
        if (declined || sinkFailure)
            return false;
        try {
            std::string encoded = encodeKey(key);
            if (!lastKey.empty() && DBKeyCodec::compare(lastKey, encoded) >= 0) {
                declined = true;
                return false;
            }
            if (record.text.size() > DBWAL::MaxTextLength)
                throw DBStorageError("Native database text exceeds 65,530 bytes");
            if (next->recordCount == std::numeric_limits<size_t>::max())
                throw DBStorageError("Native population count does not fit this platform");
            prepareOutput(encoded, encoded.size());
            output->addEncoded(encoded,
                normalizedRecordLabel(record.label, record.value, record.depthbound, record.text.size()),
                record.value, record.depthbound, record.text);
            ++next->recordCount;
            lastKey = std::move(encoded);
            return true;
        }
        catch (...) {
            sinkFailure = std::current_exception();
            return false;
        }
    };
    VerifiedPageSink appendPage = [&](const NativeVerifiedPageView &page) {
        if (declined || sinkFailure)
            return false;
        try {
            if (!lastKey.empty() && DBKeyCodec::compare(lastKey, page.firstKey()) >= 0) {
                declined = true;
                return false;
            }
            if (page.entryCount() > std::numeric_limits<size_t>::max() - next->recordCount)
                throw DBStorageError("Native population count does not fit this platform");
            prepareOutput(page.firstKey(),
                          std::max(page.firstKey().size(), page.lastKey().size()));
            output->appendVerifiedPage(page);
            next->recordCount += page.entryCount();
            lastKey.assign(page.lastKey());
            return true;
        }
        catch (...) {
            sinkFailure = std::current_exception();
            return false;
        }
    };
    const bool produced = produce(sink, appendPage);
    if (sinkFailure)
        std::rethrow_exception(sinkFailure);
    if (!produced || declined)
        return std::nullopt;
    if (!next->recordCount) {
        if (stickyError_.load())
            throw DBStorageError("Native population source or destination failed");
        std::unique_lock<std::mutex> writer(writerMutex_);
        std::shared_lock<std::shared_mutex> state(stateMutex_);
        if (base_.get() != captured.get() || wal_->lastLSN() != tip || logicalCount_
            || !active_.empty() || frozen_ || jobRunning_ || pendingCheckpoint_
            || shuttingDown_ || fatalFailure_ || maintenanceFailed_ || stickyError_.load())
            return std::nullopt;
        return size_t(0);
    }
    finishOutput(NativeKeyBound::positiveInfinity());
    const uint64_t completedCharge = manifestCharge(*next);
    assert(completedCharge == nextCharge.bytes(*next));
    if (completedCharge > metadataLimit)
        throw DBStorageError("Native population directory exceeds its builder reserve");
    if (expandedMetadata())
        publicationReservation = manifestLimit_;
    checkScratch(0);
    next->validate();
    std::error_code error;
    if (!DurableFile::syncParentDirectory(
            NativeManifest::segmentPath(path_, next->segments.front().id), error))
        throw DBStorageError("Cannot sync native population directory: " + error.message());
    std::unique_lock<std::mutex> writer(writerMutex_);
    std::unique_lock<std::shared_mutex> state(stateMutex_);
    if (base_.get() != captured.get() || wal_->lastLSN() != tip || logicalCount_
        || !active_.empty() || frozen_ || jobRunning_ || pendingCheckpoint_
        || shuttingDown_ || fatalFailure_ || maintenanceFailed_ || stickyError_.load())
        return std::nullopt;
    auto validate = [&](const NativeManifest &manifest) {
        if (!sameManifest(manifest, *captured) && !sameManifest(manifest, *next))
            throw DBStorageError("Native population publication identity is ambiguous");
    };
    keepFiles = true;
    try {
        NativeManifest::publish(path_, *next, validate, captured.get(), manifestLimit_);
        base_ = next;
        logicalCount_ = next->recordCount;
        state.unlock();
        NativeManifest::discardRecovery(path_, *next, validate, manifestLimit_);
        return size_t(next->recordCount);
    }
    catch (...) {
        if (!state.owns_lock())
            state.lock();
        try {
            const auto failure =
                classifyPublicationFailure(path_, *captured, *next, manifestLimit_);
            if (failure.state == PublicationState::Next) {
                base_ = next;
                logicalCount_ = next->recordCount;
                fatalFailure_ = true;
                stickyError_.store(true);
            }
            else if (failure.state == PublicationState::Previous) {
                keepFiles = failure.retainOutputs;
            }
            else {
                fatalFailure_ = true;
                stickyError_.store(true);
            }
        }
        catch (...) {
            fatalFailure_ = true;
            stickyError_.store(true);
        }
        throw;
    }
}

std::optional<size_t>
RapfiDBStorage::Impl::populateFrom(Impl &source, const ScanRange &range,
                                  const KeyPredicate &select)
{
    if (&source == this)
        return std::nullopt;
    const std::string lower = encodeBound(range.lower);
    const std::string upper = range.upper ? encodeBound(*range.upper) : std::string {};
    return populate([&](const SortedRecordSink &sink, const VerifiedPageSink &appendPage) {
        std::unique_lock<std::mutex> writer(source.writerMutex_);
        std::shared_lock<std::shared_mutex> state(source.stateMutex_);
        if (!source.active_.empty() || source.frozen_ || source.jobRunning_
            || source.pendingCheckpoint_ || source.shuttingDown_ || source.fatalFailure_
            || source.maintenanceFailed_ || source.stickyError_.load() || source.bulkAttempt_
            || source.wal_->lastLSN() != source.base_->appliedLSN)
            return false;
        try {
            // The writer lock serializes this source scratch reserve; the read
            // lock pins its manifest. The fixed allowance covers non-reader row,
            // bound and metadata/path temporaries; selection reuses charged reader scratch.
            constexpr uint64_t CopyTemporaryReserve = 256 * 1024;
            const uint64_t fixed = checkedSum(manifestCharge(*source.base_), CopyTemporaryReserve);
            if (fixed > source.scratchLimit_)
                return false;
            const uint64_t readerLimit = source.scratchLimit_ - fixed;
            if (!upper.empty() && DBKeyCodec::compare(lower, upper) >= 0)
                return true;
            const size_t first = source.base_->findSegment(lower);
            for (size_t index = first; index < source.base_->segments.size(); ++index) {
                const auto &segment = source.base_->segments[index];
                if (segmentStartsAfter(segment, upper))
                    break;
                if (!segment.id)
                    continue;
                const auto end = clippedSegmentUpper(segment, upper);
                auto reader = boundedReader(source.path_, segment, source.base_->family,
                    readerLimit, "Native copy source exceeded its inspected allocation bound");
                if (!reader)
                    return false;
                auto cursor = reader->cursor(lower, end, RECORD_MASK_ALL, true);
                while (cursor.valid()) {
                    NativeVerifiedPageView page;
                    if (reusableVerifiedPage(cursor, page)
                        && cursor.verifiedPageMatches(select)) {
                        if (!appendPage(page))
                            return true;
                        cursor.skipVerifiedPage();
                    }
                    else {
                        const auto &entry = cursor.entry();
                        if (!select || select(entry.keyView())) {
                            DBRecord record {entry.label, entry.value, entry.depthbound,
                                             std::string(entry.text ? entry.text : "", entry.textLen)};
                            if (!sink(entry.keyView(), record))
                                return true;
                        }
                        cursor.next();
                    }
                }
            }
            if (source.stickyError_.load())
                throw DBStorageError("Native population source failed");
            return true;
        }
        catch (const std::exception &error) {
            source.readFailed("copy source", error.what());
            throw;
        }
        catch (...) {
            source.readFailed("copy source", "unknown source failure");
            throw;
        }
    });
}

std::optional<size_t>
RapfiDBStorage::Impl::merge(const SortedRecordProducer &produce,
                            const SortedRecordConflictResolver &resolve,
                            const SortedMergeOptions &options)
{
    if (options.snapshot != SortedMergeSnapshot::BorrowedReadOnly)
        return std::nullopt;
    struct Decline {};
    constexpr uint64_t BuilderFixedReserve = MiB;
    const uint64_t metadataLimit = expandedMetadata() ? manifestLimit_
                                                     : std::min(scratchLimit_, 64 * MiB) / 16;
    const auto reserves = bulkReserves(metadataLimit);
    const uint64_t builderReserve = reserves.builder;
    const uint64_t compactorReserve = reserves.compactor;
    std::shared_ptr<const NativeManifest> captured;
    std::shared_ptr<NativeManifest> next;
    std::vector<uint64_t> outputs;
    uint64_t tip = 0, visibleCount = 0, bulkOrdinal = 0, oldCharge = 0;
    bool keepFiles = false, armed = false;
    struct AttemptGuard
    {
        Impl &owner;
        std::shared_ptr<const NativeManifest> &captured;
        std::shared_ptr<NativeManifest> &next;
        std::vector<uint64_t> &outputs;
        const uint64_t &bulkOrdinal;
        const bool &keepFiles;
        const bool &armed;
        ~AttemptGuard()
        {
            if (!armed)
                return;
            if (!keepFiles)
                removeSegmentFiles(owner.path_, outputs);
            next.reset();
            captured.reset();
            std::vector<uint64_t>().swap(outputs);
            std::lock_guard<std::mutex> writer(owner.writerMutex_);
            owner.nextBulkOrdinal_ = std::max(owner.nextBulkOrdinal_, bulkOrdinal);
            owner.bulkAttempt_ = false;
            owner.bulkReservedBytes_.store(0);
            owner.progress_.notify_all();
        }
    } attempt {*this, captured, next, outputs, bulkOrdinal, keepFiles, armed};
    // Every cursor and the borrowed lock unwind before the guard takes writerMutex_.
    std::shared_lock<std::shared_mutex> borrowed(stateMutex_, std::defer_lock);
    {
        std::unique_lock<std::mutex> writer(writerMutex_);
        borrowed.lock();
        if (frozen_ || jobRunning_ || pendingCheckpoint_ || shuttingDown_ || fatalFailure_
            || maintenanceFailed_ || stickyError_.load() || bulkAttempt_
            || checkedSum(builderReserve, compactorReserve) > scratchLimit_)
            return std::nullopt;
        oldCharge = manifestCharge(*base_);
        if (oldCharge > metadataLimit)
            return std::nullopt;
        if (base_->generation >= std::numeric_limits<uint32_t>::max())
            throw DBStorageError("Native database segment generation is exhausted");
        captured = base_;
        tip = wal_->lastLSN();
        visibleCount = logicalCount_;
        bulkOrdinal = nextBulkOrdinal_;
        bulkAttempt_ = true;
        bulkReservedBytes_.store(builderReserve);
        armed = true;
    }
    next = std::make_shared<NativeManifest>();
    next->family = captured->family;
    next->generation = captured->generation + 1;
    next->appliedLSN = tip;
    size_t observed = 0, inserted = 0, accepted = 0, changed = 0;
    uint64_t publicationLimit = 0;
    ManifestBuildCharge nextCharge;
    try {
        uint64_t readerReservation = 0;
        // Background page compression borrows builder headroom only while its writer is alive.
        uint64_t compressionReservation = 0;
        auto scratchBytes = [&]() {
            uint64_t bytes = checkedSum(oldCharge, nextCharge.bytes(*next));
            bytes = checkedSum(bytes, checkedProduct(outputs.capacity(), sizeof(uint64_t)));
            bytes = checkedSum(bytes, BuilderFixedReserve);
            bytes = checkedSum(bytes, readerReservation);
            bytes = checkedSum(bytes, compressionReservation);
            return checkedSum(bytes, publicationLimit
                ? (expandedMetadata() ? manifestLimit_ : checkedProduct(2, publicationLimit))
                : WriterReservation);
        };
        auto checkScratch = [&](uint64_t extra = 0) {
            if (checkedSum(scratchBytes(), extra) > builderReserve)
                throw Decline {};
        };
        checkScratch();
        auto appendRange = [&](NativeSegmentRef row) {
            if (!row.id && !next->segments.empty() && !next->segments.back().id) {
                if (!nextCharge.mergeEmpty(*next, row, metadataLimit, checkScratch))
                    throw Decline {};
                return;
            }
            const uint64_t recordCount = checkedSum(next->recordCount, row.recordCount);
            if (!nextCharge.append(*next, row, metadataLimit, checkScratch))
                throw Decline {};
            next->recordCount = recordCount;
        };
        auto allocateBulkId = [&]() {
            return nextFreeSegmentId(path_, next->generation, bulkOrdinal, true);
        };
        auto registerOutput = [&](uint64_t id) {
            reserveOutput(outputs, metadataLimit, checkScratch, [] { throw Decline {}; });
            checkScratch();
            outputs.push_back(id);
        };
        size_t rangeIndex = 0;
        auto beginDelta = active_.cbegin(), endDelta = beginDelta;
        NativeKeyBound childLower;
        std::unique_ptr<MergeRangeCursor> target;
        uint64_t outputId = 0, rangeCount = 0;
        bool rewriting = false;
        auto enterRange = [&]() {
            const auto &parent = captured->segments[rangeIndex];
            endDelta = parent.upper.kind == NativeKeyBound::Kind::Key
                           ? active_.lower_bound(parent.upper.key) : active_.cend();
            rewriting = beginDelta != endDelta;
            childLower = parent.lower;
            rangeCount = 0;
        };
        enterRange();
        auto openTarget = [&]() {
            if (target)
                return;
            const auto &parent = captured->segments[rangeIndex];
            if (parent.id) {
                auto sourcePath = NativeManifest::segmentPath(path_, parent.id);
                auto info = NativeRunReader::inspect(sourcePath);
                validateSegment(info, parent, captured->family);
                readerReservation = NativeRunReader::cacheConstructionBytesUpperBound(
                    info.pageCount, info.directoryBytes, sourcePath);
                checkScratch();
            }
            target = std::make_unique<MergeRangeCursor>(path_, parent, beginDelta, endDelta,
                                                       readerReservation);
        };
        auto allocateOutput = [&]() {
            outputId = allocateBulkId();
            // Only newly allocated IDs enter cleanup ownership.
            registerOutput(outputId);
            return outputId;
        };
        auto compressionWorkers = [&]() {
            const uint64_t used = scratchBytes();
            return NativeRunWriter::compressionWorkers(
                databaseMaintenanceThreads(), used < builderReserve ? builderReserve - used : 0);
        };
        SegmentOutputBuilder output(
            path_, NativeRunMetadata {next->family, 0, next->generation, tip},
            compressionReservation, allocateOutput, compressionWorkers,
            "Cannot sync native merge segment: ");
        auto finishOutput = [&](NativeKeyBound upper) {
            auto row = output.finish(childLower, upper, [&](uint64_t count) {
                rangeCount = checkedSum(rangeCount, count);
            });
            if (!row)
                return;
            appendRange(std::move(*row));
            childLower = std::move(upper);
        };
        auto prepareOutput = [&](std::string_view key, size_t keyBytes) {
            output.prepare(key, keyBytes, finishOutput);
        };
        auto add = [&](std::string_view key, DBLabel label, DBValue value,
                       DBDepthBound depthbound, std::string_view text) {
            if (text.size() > DBWAL::MaxTextLength)
                throw DBStorageError("Native database text exceeds 65,530 bytes");
            prepareOutput(key, key.size());
            output->addEncoded(key, label, value, depthbound, text);
        };
        auto appendTarget = [&](std::string_view bound = {}) {
            NativeVerifiedPageView page;
            if (reusableVerifiedPage(*target, page)
                && (bound.empty() || DBKeyCodec::compare(page.lastKey(), bound) < 0)) {
                prepareOutput(page.firstKey(),
                              std::max(page.firstKey().size(), page.lastKey().size()));
                output->appendVerifiedPage(page);
                target->skipVerifiedPage();
                return;
            }
            if (auto overlay = target->overlayRecord())
                add(target->key(), overlay->label, overlay->value, overlay->depthbound, overlay->text);
            else {
                const auto &entry = target->entry();
                add(target->key(), entry.label, entry.value, entry.depthbound,
                    {entry.text ? entry.text : "", entry.textLen});
            }
            target->next();
        };
        auto finishRange = [&]() {
            const auto &parent = captured->segments[rangeIndex];
            if (rewriting) {
                openTarget();
                while (target->valid())
                    appendTarget();
                finishOutput(parent.upper);
                if (!rangeCount)
                    appendRange({0, parent.lower, parent.upper, 0, 0});
            }
            else
                appendRange(parent);
            target.reset();
            readerReservation = 0;
            beginDelta = endDelta;
            if (++rangeIndex < captured->segments.size())
                enterRange();
        };
        std::string lastKey;
        bool declined = false;
        std::exception_ptr sinkFailure;
        SortedRecordSink sink = [&](const DBKeyView &key, const DBRecord &record) {
            if (declined || sinkFailure)
                return false;
            try {
                std::string encoded = encodeKey(key);
                if ((!lastKey.empty() && DBKeyCodec::compare(lastKey, encoded) >= 0)
                    || observed == std::numeric_limits<size_t>::max()
                    || (options.exactSourceCount && observed >= *options.exactSourceCount)) {
                    declined = true;
                    return false;
                }
                ++observed;
                if (record.text.size() > DBWAL::MaxTextLength)
                    throw DBStorageError("Native database text exceeds 65,530 bytes");
                while (captured->segments[rangeIndex].upper.kind == NativeKeyBound::Kind::Key
                       && DBKeyCodec::compare(encoded, captured->segments[rangeIndex].upper.key) >= 0)
                    finishRange();
                openTarget();
                if (rewriting) {
                    while (target->valid() && DBKeyCodec::compare(target->key(), encoded) < 0)
                        appendTarget(encoded);
                }
                else
                    target->seekClean(encoded);
                const bool exists = target->valid()
                                    && !DBKeyCodec::compare(target->key(), encoded);
                DBRecord updated {};
                bool different = !exists;
                if (exists) {
                    const DBRecord existing = target->record();
                    updated = existing;
                    if (resolve) {
                        const DBLabel label = normalizedRecordLabel(
                            record.label, record.value, record.depthbound, record.text.size());
                        std::optional<DBRecord> repaired;
                        if (int8_t(label) != int8_t(record.label)) {
                            repaired = record;
                            repaired->label = label;
                        }
                        DBRecord requested = existing;
                        const bool overwrite = resolve(repaired ? *repaired : record, requested);
                        if (requested.text.size() > DBWAL::MaxTextLength)
                            throw DBStorageError("Native database text exceeds 65,530 bytes");
                        updated.update(requested, overwrite ? RECORD_MASK_ALL : RECORD_MASK_TEXT);
                        accepted += overwrite;
                        different = int8_t(updated.label) != int8_t(existing.label)
                                    || updated.value != existing.value
                                    || updated.depthbound != existing.depthbound
                                    || updated.text != existing.text;
                    }
                }
                else {
                    if (inserted >= std::numeric_limits<size_t>::max() - visibleCount)
                        throw Decline {};
                    updated = record;
                    updated.label = normalizedRecordLabel(updated.label, updated.value,
                                                         updated.depthbound, updated.text.size());
                    ++inserted;
                }
                std::string replayKey;
                if (different && !rewriting) {
                    replayKey = exists ? std::string(target->key()) : encoded;
                    target->rewind();
                    rewriting = true;
                    while (target->valid() && DBKeyCodec::compare(target->key(), replayKey) < 0)
                        appendTarget(replayKey);
                }
                if (different)
                    ++changed;
                if (rewriting) {
                    const auto resultKey = !replayKey.empty() ? std::string_view(replayKey)
                                           : exists ? target->key() : std::string_view(encoded);
                    add(resultKey, updated.label, updated.value, updated.depthbound, updated.text);
                }
                if (exists)
                    target->next();
                lastKey = std::move(encoded);
                return true;
            }
            catch (const Decline &) {
                declined = true;
                return false;
            }
            catch (...) {
                sinkFailure = std::current_exception();
                return false;
            }
        };
        produce(sink);
        if (sinkFailure)
            std::rethrow_exception(sinkFailure);
        if (declined || (options.exactSourceCount && observed != *options.exactSourceCount))
            return std::nullopt;
        if (changed) {
            while (rangeIndex < captured->segments.size())
                finishRange();
            if (beginDelta != active_.cend()
                || next->recordCount != checkedSum(visibleCount, inserted))
                throw DBStorageError("Native merge lost visible records or active mutations");
            const uint64_t completedCharge = manifestCharge(*next);
            assert(completedCharge == nextCharge.bytes(*next));
            next->validate();
            if (expandedMetadata()) {
                output.reset();
                target.reset();
                readerReservation = 0;
                if (completedCharge > metadataLimit)
                    throw Decline {};
                publicationLimit = manifestLimit_;
            }
            else {
                publicationLimit = checkedSum(
                    checkedProduct(2, std::max(oldCharge, completedCharge)), 64 * 1024);
                if (publicationLimit > manifestLimit_)
                    throw Decline {};
            }
            checkScratch();
            std::error_code error;
            if (!DurableFile::syncParentDirectory(NativeManifest::segmentPath(path_, 1), error))
                throw DBStorageError("Cannot sync native merge directory: " + error.message());
        }
    }
    catch (const Decline &) {
        return std::nullopt;
    }
    borrowed.unlock();
    OverlayMap retired(EncodedLess {}, ChargedAllocator<OverlayEntry>(&ledger_));
    std::unique_lock<std::mutex> writer(writerMutex_);
    std::unique_lock<std::shared_mutex> state(stateMutex_);
    if (base_.get() != captured.get() || wal_->lastLSN() != tip || logicalCount_ != visibleCount
        || frozen_ || jobRunning_ || pendingCheckpoint_ || shuttingDown_ || fatalFailure_
        || maintenanceFailed_ || stickyError_.load())
        return std::nullopt;
    const size_t writes = inserted + accepted;
    if (!changed)
        return writes;
    auto validate = [&](const NativeManifest &manifest) {
        if (!sameManifest(manifest, *captured) && !sameManifest(manifest, *next))
            throw DBStorageError("Native merge publication identity is ambiguous");
    };
    auto install = [&]() {
        base_ = next;
        logicalCount_ = next->recordCount;
        retired.swap(active_);
        activeBytes_ = 0;
        pendingCheckpoint_ = true;
    };
    try {
        wal_->sync();
        keepFiles = true;
        NativeManifest::publish(path_, *next, validate, captured.get(), publicationLimit);
        install();
        state.unlock();
        wal_->checkpoint(tip);
        NativeManifest::discardRecovery(path_, *next, validate, publicationLimit);
        pendingCheckpoint_ = false;
        cleanup(*captured, *next);
        return writes;
    }
    catch (...) {
        if (!state.owns_lock())
            state.lock();
        try {
            const auto failure =
                classifyPublicationFailure(path_, *captured, *next, publicationLimit);
            if (failure.state == PublicationState::Next) {
                if (base_.get() != next.get())
                    install();
                pendingCheckpoint_ = true;
                keepFiles = true;
                maintenanceFailed_ = true;
            }
            else if (failure.state == PublicationState::Previous) {
                keepFiles = failure.retainOutputs;
            }
            else {
                keepFiles = true;
                fatalFailure_ = true;
                stickyError_.store(true);
            }
        }
        catch (...) {
            keepFiles = true;
            fatalFailure_ = true;
            stickyError_.store(true);
        }
        throw;
    }
}

bool RapfiDBStorage::Impl::maintain(std::unique_lock<std::mutex> &writer)
{
    if (jobRunning_ || fatalFailure_ || shuttingDown_ || readFailure_.load())
        return false;
    requested_ = false;
    jobRunning_ = true;
    std::vector<uint64_t> outputs;
    bool retainOutputs = false;
    auto discardOutputs = [&]() noexcept {
        if (retainOutputs)
            return;
        removeSegmentFiles(path_, outputs);
    };
    auto failMaintenance = [&](const char *message) {
        if (!writer.owns_lock())
            writer.lock();
        discardOutputs();
        maintenanceFailed_ = true;
        jobRunning_ = false;
        requested_ = false;
        diagnose("compaction", message);
        progress_.notify_all();
        return false;
    };
    try {
        if (pendingCheckpoint_) {
            syncFileAndDirectory(path_);
            wal_->checkpoint(base_->appliedLSN);
            NativeManifest::discardRecovery(path_, *base_, [this](const NativeManifest &manifest) {
                if (!sameManifest(manifest, *base_))
                    throw DBStorageError("Native canonical manifest changed unexpectedly");
            }, manifestLimit_);
            pendingCheckpoint_ = false;
        }
        if (!frozen_) {
            auto frozen = std::make_shared<Frozen>(ledger_);
            std::unique_lock<std::shared_mutex> state(stateMutex_);
            if (active_.empty()) {
                jobRunning_ = false;
                progress_.notify_all();
                return true;
            }
            wal_->sync();
            frozen->cutoff = wal_->lastLSN();
            frozen->visibleCount = logicalCount_;
            frozen->base = base_;
            frozen->points.swap(active_);
            activeBytes_ = 0;
            frozen_ = std::move(frozen);
        }
        auto job = frozen_;
        writer.unlock();
        auto next = buildReplacement(*job, outputs);
        writer.lock();
        std::unique_lock<std::shared_mutex> state(stateMutex_);
        if (readFailure_.load())
            throw DBStorageError("Native read failure prevents compaction publication");
        auto validate = [&](const NativeManifest &manifest) {
            if (!sameManifest(manifest, *next) && !sameManifest(manifest, *job->base))
                throw DBStorageError("Native publication identity is ambiguous");
        };
        try {
            retainOutputs = true;
            NativeManifest::publish(path_, *next, validate, job->base.get(), manifestLimit_);
        }
        catch (...) {
            try {
                const auto failure =
                    classifyPublicationFailure(path_, *job->base, *next, manifestLimit_);
                if (failure.state == PublicationState::Next) {
                    base_ = next;
                    frozen_.reset();
                    pendingCheckpoint_ = true;
                }
                else if (failure.state == PublicationState::Previous) {
                    retainOutputs = failure.retainOutputs;
                }
                else {
                    fatalFailure_ = true;
                    stickyError_.store(true);
                }
            }
            catch (...) {
                fatalFailure_ = true;
                stickyError_.store(true);
            }
            throw;
        }
        base_ = next;
        frozen_.reset();
        pendingCheckpoint_ = true;
        state.unlock();
        wal_->checkpoint(next->appliedLSN);
        NativeManifest::discardRecovery(path_, *next, validate, manifestLimit_);
        pendingCheckpoint_ = false;
        cleanup(*job->base, *next);
        maintenanceFailed_ = false;
        jobRunning_ = false;
        progress_.notify_all();
        return true;
    }
    catch (const std::exception &error) {
        return failMaintenance(error.what());
    }
    catch (...) {
        return failMaintenance("unknown maintenance failure");
    }
}

void RapfiDBStorage::Impl::cleanup(const NativeManifest &previous,
                                  const NativeManifest &current) noexcept
{
    auto live = current.segments.begin();
    for (const auto &old : previous.segments) {
        if (!old.id)
            continue;
        while (live != current.segments.end()
               && compareNativeBounds(live->lower, old.lower) < 0)
            ++live;
        const bool retained = live != current.segments.end()
                              && live->lower == old.lower && live->id == old.id;
        if (retained)
            assert(live->upper == old.upper);
        else {
            try {
                readers_.retire(old.id);
                std::error_code ignored;
                std::filesystem::remove(NativeManifest::segmentPath(path_, old.id), ignored);
            }
            catch (...) {}
        }
    }
}

void RapfiDBStorage::Impl::workerLoop() noexcept
{
    std::unique_lock<std::mutex> writer(writerMutex_);
    for (;;) {
        progress_.wait(writer, [this] {
            return shuttingDown_
                   || (requested_ && !maintenanceFailed_ && !fatalFailure_ && !jobRunning_);
        });
        if (shuttingDown_)
            return;
        if (readFailure_.load()) {
            progress_.notify_all();
            return;
        }
        maintain(writer);
    }
}

void RapfiDBStorage::Impl::scanEncoded(
    std::string_view lower, std::string_view upper, bool exclusiveLower, DBRecordMask mask,
    const std::function<ScanAction(const DBKeyView &)> &select,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) const
{
    if (!lower.empty() && !upper.empty() && DBKeyCodec::compare(lower, upper) >= 0)
        return;
    std::shared_lock<std::shared_mutex> lock(stateMutex_);
    auto active = lower.empty() ? active_.begin() : active_.lower_bound(lower);
    const OverlayMap *frozenMap = frozen_ ? &frozen_->points : nullptr;
    auto frozen = frozenMap ? (lower.empty() ? frozenMap->begin() : frozenMap->lower_bound(lower))
                            : OverlayMap::const_iterator {};
    bool stopped = false;
    auto nextOverlay = [&]() -> const OverlayMap::value_type * {
        bool hasActive = active != active_.end();
        bool hasFrozen = frozenMap && frozen != frozenMap->end();
        if (!hasActive)
            return hasFrozen ? &*frozen : nullptr;
        if (!hasFrozen || DBKeyCodec::compare(active->first, frozen->first) <= 0)
            return &*active;
        return &*frozen;
    };
    auto emitOverlay = [&](const OverlayMap::value_type &entry) {
        if (!entry.second.tombstone
            && !(exclusiveLower && DBKeyCodec::compare(entry.first, lower) == 0)) {
            auto view = decodeKeyView(entry.first);
            ScanAction action = select(view);
            if (action == ScanAction::Stop)
                stopped = true;
            else if (action == ScanAction::Visit) {
                DBRecord selected {};
                selected.copyFrom(entry.second.record, mask);
                stopped = !visit(view, selected);
            }
        }
        if (stopped)
            return;
        std::string_view key = entry.first;
        if (active != active_.end() && DBKeyCodec::compare(active->first, key) == 0)
            ++active;
        if (frozenMap && frozen != frozenMap->end()
            && DBKeyCodec::compare(frozen->first, key) == 0)
            ++frozen;
    };
    auto drain = [&](std::string_view limit) {
        while (!stopped) {
            const auto *entry = nextOverlay();
            if (!entry)
                return;
            if ((!limit.empty() && DBKeyCodec::compare(entry->first, limit) >= 0)
                || (!upper.empty() && DBKeyCodec::compare(entry->first, upper) >= 0))
                return;
            emitOverlay(*entry);
        }
    };
    size_t first = lower.empty() ? 0 : base_->findSegment(lower);
    for (size_t index = first; index < base_->segments.size() && !stopped; ++index) {
        const auto &segment = base_->segments[index];
        if (segmentStartsAfter(segment, upper))
            break;
        const auto end = clippedSegmentUpper(segment, upper);
        if (segment.id) {
            auto reader = readers_.acquire(path_, segment, *base_);
            reader->scanEncoded(lower, end, mask,
                [&](const DBKeyView &view) {
                    std::array<uint8_t, DBKeyCodec::MaxEncodedSize> encoded {};
                    size_t length = DBKeyCodec::encodedSize(view);
                    if (!length || !DBKeyCodec::encode(view, encoded.data(), length))
                        throw DBStorageError("Native scan encountered an invalid stored key");
                    std::string_view key(reinterpret_cast<const char *>(encoded.data()), length);
                    drain(key);
                    if (stopped)
                        return ScanAction::Stop;
                    const auto *overlay = nextOverlay();
                    if (overlay && DBKeyCodec::compare(overlay->first, key) == 0) {
                        emitOverlay(*overlay);
                        return stopped ? ScanAction::Stop : ScanAction::Skip;
                    }
                    if (exclusiveLower && DBKeyCodec::compare(key, lower) == 0)
                        return ScanAction::Skip;
                    ScanAction action = select(view);
                    if (action == ScanAction::Stop)
                        stopped = true;
                    return action;
                },
                [&](const DBArenaEntry &entry) {
                    DBRecord selected {};
                    if (mask & RECORD_MASK_LABEL)
                        selected.label = entry.label;
                    if (mask & RECORD_MASK_VALUE)
                        selected.value = entry.value;
                    if (mask & RECORD_MASK_DEPTHBOUND)
                        selected.depthbound = entry.depthbound;
                    if (mask & RECORD_MASK_TEXT)
                        selected.text.assign(entry.text ? entry.text : "", entry.textLen);
                    stopped = !visit(entry.keyView(), selected);
                    return !stopped;
                }, true);
        }
        drain(end);
    }
}

std::vector<DBStorage::ScanRange>
RapfiDBStorage::Impl::partition(const DBKey &start, const DBKey *end, size_t maximum) noexcept
{
    try {
        std::string lower = encodeBound(start);
        std::string upper = end ? encodeBound(*end) : std::string {};
        if (end && DBKeyCodec::compare(lower, upper) >= 0)
            return {};
        maximum = std::min(std::max(maximum, size_t(1)), size_t(256));
        std::shared_lock<std::shared_mutex> lock(stateMutex_);
        std::vector<std::string> cuts;
        cuts.reserve(2 * maximum);
        size_t stride = std::max(base_->segments.size() / maximum, size_t(1));
        for (size_t i = 0; i < base_->segments.size(); i += stride) {
            const auto &segment = base_->segments[i];
            auto admit = [&](std::string key) {
                if (DBKeyCodec::compare(key, lower) > 0
                    && (upper.empty() || DBKeyCodec::compare(key, upper) < 0))
                    cuts.push_back(std::move(key));
            };
            if (segment.lower.kind == NativeKeyBound::Kind::Key)
                admit(segment.lower.key);
            if (base_->segments.size() < maximum && segment.id) {
                auto reader = readers_.acquire(path_, segment, *base_);
                for (const auto &key : reader->partitionKeys(
                         std::max(maximum / base_->segments.size(), size_t(1))))
                    admit(encodeKey(key));
            }
            if (cuts.size() >= 2 * maximum)
                break;
        }
        std::sort(cuts.begin(), cuts.end(), EncodedLess {});
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        std::vector<ScanRange> result;
        result.reserve(std::min(maximum, cuts.size() + 1));
        size_t desiredCuts = std::min(maximum - 1, cuts.size());
        DBKey current = start;
        uint64_t physical = base_->recordCount + active_.size()
                            + (frozen_ ? frozen_->points.size() : 0);
        size_t estimate = size_t(std::min<uint64_t>(
            physical / (desiredCuts + 1) + 1, std::numeric_limits<size_t>::max()));
        for (size_t i = 0; i < desiredCuts; ++i) {
            const std::string &cut = cuts[(i + 1) * cuts.size() / (desiredCuts + 1)];
            DBKey boundary = owningKey(cut);
            result.push_back({current, boundary, estimate});
            current = boundary;
        }
        result.push_back({current, end ? std::optional<DBKey>(*end) : std::nullopt, estimate});
        return result;
    }
    catch (const std::exception &error) {
        readFailed("range planning", error.what());
        return {};
    }
    catch (...) {
        readFailed("range planning", "unknown range planning failure");
        return {};
    }
}

RapfiDBStorage::RapfiDBStorage(std::filesystem::path path, RapfiDBStorageOptions options)
    : impl_(std::make_unique<Impl>(manifestPathFor(std::move(path)), options))
{}

RapfiDBStorage::~RapfiDBStorage() = default;

std::filesystem::path RapfiDBStorage::manifestPathFor(std::filesystem::path path)
{
    if (path.empty())
        path = "rapfi.rdb";
    else if (path.extension() != ".rdb")
        path += ".rdb";
    return path;
}

bool RapfiDBStorage::get(const DBKey &key, DBRecord &record, DBRecordMask mask) noexcept
{ return impl_->get(key, record, mask); }
void RapfiDBStorage::withReadAccess(const std::function<void(const ReadAccess &)> &read)
{ impl_->withReadAccess(read); }
void RapfiDBStorage::set(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept
{ impl_->mutate(&key, nullptr, 1, mask, &record); }
void RapfiDBStorage::del(const DBKey &key) noexcept
{ impl_->mutate(&key, nullptr, 1, RECORD_MASK_NONE); }
void RapfiDBStorage::setBatch(const std::pair<DBKey, DBRecord> *entries,
                              size_t count, DBRecordMask mask) noexcept
{ impl_->mutate(nullptr, entries, count, mask); }
size_t RapfiDBStorage::delBatch(const DBKey *keys, size_t count) noexcept
{ return impl_->mutate(keys, nullptr, count, RECORD_MASK_NONE); }
bool RapfiDBStorage::flush() noexcept { return impl_->flush(); }
bool RapfiDBStorage::compact() noexcept { return impl_->compact(); }
bool RapfiDBStorage::hasError() const noexcept { return impl_->hasError(); }
size_t RapfiDBStorage::size() noexcept { return impl_->size(); }

DBStorage::Cursor RapfiDBStorage::scan(
    Cursor cursor, size_t count, std::vector<std::pair<DBKey, DBRecord>> &out) noexcept
{
    if (!count)
        return cursor;
    try {
        std::string lower = cursor ? encodeKey(cursor.lastKey) : std::string {};
        bool more = false;
        size_t copied = 0;
        Cursor next;
        impl_->scanEncoded(lower, {}, bool(cursor), RECORD_MASK_ALL,
            [&](const DBKeyView &) {
                if (copied == count) {
                    more = true;
                    return ScanAction::Stop;
                }
                return ScanAction::Visit;
            },
            [&](const DBKeyView &key, const DBRecord &record) {
                out.emplace_back(static_cast<DBKey>(key), record);
                next = Cursor(out.back().first);
                ++copied;
                return true;
            });
        return more ? next : Cursor {};
    }
    catch (const std::exception &error) {
        impl_->readFailed("scan", error.what());
        return {};
    }
    catch (...) {
        impl_->readFailed("scan", "unknown scan failure");
        return {};
    }
}

void RapfiDBStorage::scanRange(
    const DBKey &startKey,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
{
    try {
        impl_->scanEncoded(encodeBound(startKey), {}, false, RECORD_MASK_ALL,
                           [](const DBKeyView &) { return ScanAction::Visit; }, visit);
    }
    catch (const std::exception &error) { impl_->readFailed("range scan", error.what()); }
    catch (...) { impl_->readFailed("range scan", "unknown range scan failure"); }
}

void RapfiDBStorage::scanRange(
    const DBKey &startKey, DBRecordMask mask,
    const std::function<ScanAction(const DBKeyView &)> &select,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
{
    try {
        impl_->scanEncoded(encodeBound(startKey), {}, false, mask, select, visit);
    }
    catch (const std::exception &error) { impl_->readFailed("range scan", error.what()); }
    catch (...) { impl_->readFailed("range scan", "unknown range scan failure"); }
}

void RapfiDBStorage::scanRange(
    const ScanRange &range, DBRecordMask mask,
    const std::function<ScanAction(const DBKeyView &)> &select,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
{
    try {
        auto lower = encodeBound(range.lower);
        auto upper = range.upper ? encodeBound(*range.upper) : std::string {};
        impl_->scanEncoded(lower, upper, false, mask, select, visit);
    }
    catch (const std::exception &error) { impl_->readFailed("range scan", error.what()); }
    catch (...) { impl_->readFailed("range scan", "unknown range scan failure"); }
}

std::vector<DBStorage::ScanRange> RapfiDBStorage::partitionScanRange(
    const DBKey &startKey, const DBKey *endKey, size_t maxRanges) noexcept
{ return impl_->partition(startKey, endKey, maxRanges); }

std::optional<size_t>
RapfiDBStorage::tryDeleteRange(const ScanRange &range, size_t expectedCount)
{ return impl_->deleteRange(range, expectedCount); }

std::optional<size_t>
RapfiDBStorage::tryDeleteRangeIfAll(const ScanRange &range, const KeyPredicate &allMatch)
{ return impl_->deleteRange(range, std::nullopt, allMatch); }

std::optional<size_t>
RapfiDBStorage::tryPopulateEmptySorted(const SortedRecordProducer &produce)
{
    return impl_->populate([&](const SortedRecordSink &sink, const Impl::VerifiedPageSink &) {
        produce(sink);
        return true;
    });
}

std::optional<size_t>
RapfiDBStorage::tryPopulateEmptyFrom(DBStorage &source, const ScanRange &range,
                                    const KeyPredicate &select)
{
    auto *native = dynamic_cast<RapfiDBStorage *>(&source);
    if (!native || native == this)
        return std::nullopt;
    std::error_code error;
    if (std::filesystem::equivalent(impl_->path(), native->impl_->path(), error) || error)
        return std::nullopt;
    return impl_->populateFrom(*native->impl_, range, select);
}

std::optional<size_t>
RapfiDBStorage::tryMergeSorted(const SortedRecordProducer &produce)
{ return impl_->merge(produce, {}, {}); }

std::optional<size_t>
RapfiDBStorage::tryMergeSorted(const SortedRecordProducer &produce,
                               const SortedRecordConflictResolver &resolve,
                               const SortedMergeOptions &options)
{ return impl_->merge(produce, resolve, options); }

}  // namespace Database
