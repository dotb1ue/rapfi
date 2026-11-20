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
#include "nativeformat.h"
#include "randomaccessfile.h"

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace Database {

struct NativeRunMetadata
{
    std::array<uint8_t, 16> databaseUuid {};
    uint64_t segmentId = 0;
    uint64_t generation = 0;
    uint64_t appliedLsn = 0;  ///< Provenance only; the manifest owns the replay cutoff.
};

struct NativeRunInfo
{
    NativeRunMetadata metadata;
    uint64_t entryCount = 0;
    uint64_t pageCount = 0;
    uint64_t fileBytes = 0;
    uint32_t pageSize = 0;
    /// Physical extrema, not ownership bounds. Empty only for an empty run.
    std::string firstKey;
    std::string lastKey;
    uint64_t directoryBytes = 0;
};

/// HC3 and LZ4 write the same LZ4 block codec; None writes uncompressed pages.
enum class NativePageCompression { None, LZ4, LZ4HC3 };

namespace NativePolicy {
/// Compression used by new native population, replacement and import.
inline constexpr NativePageCompression PageCompression = NativePageCompression::LZ4HC3;
/// Page-work write target, independent of on-disk format limits.
inline constexpr uint64_t SegmentTargetBytes = 4ull * 1024 * 1024;
}  // namespace NativePolicy

class NativeVerifiedPageView;

/// One immutable, strictly sorted segment. finish closes the output; the
/// family publisher supplies OS durability and atomic publication.
/// Nonzero compressionWorkers caps joined background threads, started on demand,
/// that encode pages while they are written in order, so the file is identical
/// to the inline result.
class NativeRunWriter
{
public:
    explicit NativeRunWriter(const std::filesystem::path &path, NativeRunMetadata metadata,
                             uint32_t pageSize = NativeFormat::DefaultPageSize,
                             NativePageCompression compression = NativePageCompression::None,
                             size_t compressionWorkers = 0);
    ~NativeRunWriter();
    NativeRunWriter(const NativeRunWriter &) = delete;
    NativeRunWriter &operator=(const NativeRunWriter &) = delete;
    /// Owned bytes beyond the inline writer for this many background workers.
    static uint64_t compressionWorkerBytes(size_t workers) noexcept;
    /// Background workers for an operation allowed this many threads, including
    /// its producer, whose bytes fit availableBytes. Zero without threading.
    static size_t compressionWorkers(size_t threads, uint64_t availableBytes) noexcept;
    void add(const DBKey &key, const DBRecord &record);
    void add(const DBKeyView &key, const DBRecord &record);
    void addEncoded(std::string_view key, DBLabel label, DBValue value,
                    DBDepthBound depthbound, std::string_view text);
    /// Copy a complete validated page before its cursor moves.
    void appendVerifiedPage(const NativeVerifiedPageView &page);
    void finish();
    uint64_t entryCount() const noexcept;
    uint64_t pageCount() const noexcept;
    /// Page work charged so far, including the open page; see PageWorkEntryHeaderSize.
    uint64_t workBytes() const noexcept;
    /// File bytes written so far; final only after finish().
    uint64_t fileBytes() const noexcept;
    bool finished() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl;
};

struct DecodedCacheOptions
{
    /// Zero keeps four inline page slots; nonzero limits must be 1-4 MiB.
    size_t maxDecodedBytes = 0;
};

class NativeRunReader
{
    class Impl;
public:
    using Visitor = std::function<bool(const DBKeyView &, const DBRecord &)>;
    using EntryVisitor = std::function<bool(const DBArenaEntry &)>;
    using Selector = std::function<DBStorage::ScanAction(const DBKeyView &)>;

    struct CacheMemoryCharge
    {
        size_t retainedBytes;
        size_t activeBytes;
    };

    /// An exact buffered file with checked metadata, before directory admission.
    class OpenedFile
    {
    public:
        explicit OpenedFile(const std::filesystem::path &path);
        ~OpenedFile() noexcept;
        OpenedFile(OpenedFile &&) noexcept;
        OpenedFile &operator=(OpenedFile &&) noexcept;
        OpenedFile(const OpenedFile &) = delete;
        OpenedFile &operator=(const OpenedFile &) = delete;
        /// Bounded metadata copy. Throws DBStorageError after move/consumption.
        NativeRunInfo info() const;
    private:
        class State;
        std::unique_ptr<State> state;
        friend class NativeRunReader;
        friend class NativeRunReader::Impl;
    };

    /// A bounded cursor; all entry pointers expire on seek/next/destruction.
    /// It pins its reader and one operation slot. At most four operations may
    /// hold pages concurrently per reader; callbacks must not reenter it.
    class Cursor
    {
    public:
        ~Cursor();
        Cursor(Cursor &&) noexcept;
        Cursor &operator=(Cursor &&) noexcept;
        Cursor(const Cursor &) = delete;
        Cursor &operator=(const Cursor &) = delete;
        bool valid() const noexcept;
        const DBArenaEntry &entry() const;
        std::string_view encodedKey() const;
        /// Reposition at the first key >= lower, retaining the original upper bound.
        /// Empty lower means negative infinity; exhausted cursors may seek again.
        void seek(std::string_view lower = {});
        void next();
        /// Borrow a fully covered streaming page at its first entry.
        /// The view expires on cursor movement or destruction.
        bool verifiedPage(NativeVerifiedPageView &page) const noexcept;
        /// Inspect every key of the current complete verified page without moving.
        /// The predicate is pure, does not reenter the reader, and borrows each key.
        /// A later row fallback may invoke it again for the same keys.
        bool verifiedPageMatches(const DBStorage::KeyPredicate &select) const;
        void skipVerifiedPage();
    private:
        class State;
        std::unique_ptr<State> state;
        explicit Cursor(std::unique_ptr<State> state);
        friend class NativeRunReader;
    };

    explicit NativeRunReader(const std::filesystem::path &path,
                             RandomAccessFile::Mode mode = RandomAccessFile::Mode::PreferMapping,
                             DecodedCacheOptions cacheOptions = {});
    /// Consume the exact inspected file after reserving its construction bound.
    explicit NativeRunReader(OpenedFile &&opened,
                             RandomAccessFile::Mode mode = RandomAccessFile::Mode::PreferMapping,
                             DecodedCacheOptions cacheOptions = {});
    ~NativeRunReader();
    NativeRunReader(NativeRunReader &&) noexcept;
    NativeRunReader &operator=(NativeRunReader &&) noexcept;
    NativeRunReader(const NativeRunReader &) = delete;
    NativeRunReader &operator=(const NativeRunReader &) = delete;

    /// Validate matching header/footer identity, physical extrema and section
    /// bounds without mapping the file or loading its page directory.
    static NativeRunInfo inspect(const std::filesystem::path &path);
    /// Reserve before construction. Covers the maximum admitted directory,
    /// its decoded index, bounded page/operation storage, extrema and a fixed
    /// allocation allowance for the default inline cache. Mapping residency
    /// is outside this owned bound.
    static size_t maximumOwnedBytes() noexcept;
    /// A tighter pre-construction bound from inspect().pageCount. Invalid
    /// counts return maximumOwnedBytes(); no file access or allocation occurs.
    static size_t ownedBytesUpperBound(uint64_t pageCount) noexcept;
    /// Uses the validated directory length from inspect(). Invalid metadata
    /// returns maximumOwnedBytes(); page/operation reserves remain unchanged.
    static size_t ownedBytesUpperBound(uint64_t pageCount, uint64_t directoryBytes) noexcept;
    /// Cache-specific construction admission, including retained path/control
    /// storage and conversion scratch for the selected policy. Overflow returns SIZE_MAX.
    static size_t cacheConstructionBytesUpperBound(
        uint64_t pageCount, uint64_t directoryBytes, const std::filesystem::path &path,
        DecodedCacheOptions cacheOptions = {}) noexcept;
    const NativeRunMetadata &metadata() const;
    uint64_t entryCount() const noexcept;
    uint64_t pageCount() const noexcept;
    uint64_t fileBytes() const noexcept;
    /// Includes a conservative reserve for bounded page/cache operation slots.
    size_t ownedBytes() const noexcept;
    /// Complete active charge and conservative ownership when no facade
    /// cursor or operation can survive. Includes the selected decoded cache policy.
    CacheMemoryCharge cacheMemoryCharge() const noexcept;
    /// Persistent ownership and actual retained decoded page capacities.
    /// Only a quiescent facade lease boundary may downgrade to this charge.
    size_t cacheRetainedBytes() const noexcept;
    /// Drops inline decoded pages; requires a quiescent facade reader.
    bool releaseInlineCachedPages() const noexcept;
    bool mapped() const noexcept;

    bool get(const DBKey &key, DBRecord &record, DBRecordMask mask = RECORD_MASK_ALL,
             DBKey *storedKey = nullptr) const;
    bool getEncoded(std::string_view key, DBRecord &record,
                    DBRecordMask mask = RECORD_MASK_ALL) const;
    /// Exact lookup without cursor state; a null record only tests presence.
    /// Does not validate the key: an inadmissible encoding is simply absent.
    bool find(std::string_view key, DBRecord *record = nullptr,
              DBRecordMask mask = RECORD_MASK_ALL) const;
    /// Empty bounds mean infinity. Nonempty bounds use DBKeyCodec::validateBound
    /// so comparator sentinels are admitted while stored entries remain strict.
    Cursor cursor(std::string_view lower = {}, std::string_view upper = {},
                  DBRecordMask mask = RECORD_MASK_ALL, bool streaming = true) const;
    void scanEncoded(std::string_view lower, std::string_view upper, DBRecordMask mask,
                     const Selector &select, const EntryVisitor &visit,
                     bool streaming = true) const;
    void visit(const Visitor &visitor, DBRecordMask mask = RECORD_MASK_ALL) const;
    void visitStreaming(const Visitor &visitor, DBRecordMask mask = RECORD_MASK_ALL) const;
    void visitFrom(const DBKey &startKey, const Visitor &visitor,
                   DBRecordMask mask = RECORD_MASK_ALL) const;
    /// Copy page first keys for cheap disjoint partition planning.
    std::vector<DBKey> partitionKeys(size_t maxKeys) const;

private:
    void visitCursor(Cursor position, const Visitor &visitor, DBRecordMask mask) const;
    std::shared_ptr<Impl> impl;
};

/// Exact stored bytes and extrema from a completed streaming page validation.
class NativeVerifiedPageView
{
public:
    NativeVerifiedPageView() = default;
    const uint8_t *data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    std::string_view firstKey() const noexcept { return first_; }
    std::string_view lastKey() const noexcept { return last_; }
    uint32_t pageSize() const noexcept { return pageSize_; }
    uint32_t decodedBytes() const noexcept { return decodedBytes_; }
    /// Page work of the stored entries; see NativeFormat::PageWorkEntryHeaderSize.
    uint32_t workBytes() const noexcept { return workBytes_; }
    uint32_t entryCount() const noexcept { return entryCount_; }
    uint32_t checksum() const noexcept { return checksum_; }

private:
    NativeVerifiedPageView(const uint8_t *data, size_t size, std::string_view first,
                          std::string_view last, uint32_t pageSize, uint32_t decodedBytes,
                          uint32_t workBytes, uint32_t entryCount, uint32_t checksum)
        : data_(data), size_(size), first_(first), last_(last), pageSize_(pageSize),
          decodedBytes_(decodedBytes), workBytes_(workBytes), entryCount_(entryCount),
          checksum_(checksum) {}
    const uint8_t *data_ = nullptr;
    size_t size_ = 0;
    std::string_view first_, last_;
    uint32_t pageSize_ = 0, decodedBytes_ = 0, workBytes_ = 0, entryCount_ = 0, checksum_ = 0;
    friend class NativeRunReader::Cursor;
};

}  // namespace Database
