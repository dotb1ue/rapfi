/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2026  Rapfi developers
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

#include "nativeexchange.h"

#include "../core/hash.h"
#include "binaryutils.h"
#include "dbconfig.h"
#include "dbkeycodec.h"
#include "dbwal.h"
#include "dbwriterlock.h"
#include "durablefile.h"
#include "nativemanifest.h"
#include "rapfidbstorage.h"

#include <algorithm>
#include <array>
#include <deque>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace {
using namespace Database;
namespace fs = std::filesystem;
constexpr size_t MinimumSortMemory = 1ull * 1024 * 1024;
constexpr size_t MaximumMergeFanIn = 32;
constexpr uint64_t DigestSeed = 0x5250464558434831ull;
constexpr std::array<uint8_t, 8> SpoolMagic = {'R', 'P', 'F', 'S', 'R', 'T', '1', 0};

[[noreturn]] void fail(std::string message)
{
    throw DBStorageError("database conversion: " + std::move(message));
}

fs::path suffix(fs::path path, const char *text)
{
    path += text;
    return path;
}

bool pathExists(const fs::path &path)
{
    std::error_code error;
    const auto status = fs::symlink_status(path, error);
    if (error == std::errc::no_such_file_or_directory) return false;
    if (error) fail("cannot inspect " + path.u8string() + ": " + error.message());
    return status.type() != fs::file_type::not_found;
}

uint64_t addChecked(uint64_t a, uint64_t b)
{
    uint64_t result;
    if (!Binary::checkedAdd(a, b, result)) fail("count or byte-size overflow");
    return result;
}

uint64_t fileBytes(const fs::path &path)
{
    std::error_code error;
    const auto bytes = fs::file_size(path, error);
    if (error || bytes > UINT64_MAX) fail("cannot inspect file size for " + path.u8string());
    return uint64_t(bytes);
}

struct FileStamp
{
    uint64_t bytes;
    fs::file_time_type modified;
    explicit FileStamp(const fs::path &path) : bytes(fileBytes(path))
    {
        std::error_code error;
        modified = fs::last_write_time(path, error);
        if (error) fail("cannot inspect source modification time: " + error.message());
    }
    void check(const fs::path &path) const
    {
        FileStamp now(path);
        if (bytes != now.bytes || modified != now.modified)
            fail("source identity changed during conversion");
    }
};

void requireSource(const fs::path &path)
{
    std::error_code error;
    if (!fs::is_regular_file(path, error) || error) fail("source is not a regular file");
}

fs::path destinationPath(const fs::path &path)
{
    if (path.empty() || path.filename().empty() || path.filename() == "." || path.filename() == "..")
        fail("destination must name a file");
    std::error_code error;
    auto absolute = fs::absolute(path, error);
    if (error) fail("cannot resolve destination: " + error.message());
    auto parent = fs::canonical(absolute.parent_path(), error);
    if (error || !fs::is_directory(parent)) fail("destination parent directory is unavailable");
    return parent / absolute.filename();
}

std::array<fs::path, 11> familyArtifacts(const fs::path &path)
{
    const auto wal = NativeManifest::walPath(path);
    return {
        path, wal, NativeManifest::partsPath(path), NativeManifest::temporaryPath(path),
        NativeManifest::backupPath(path), DBWAL::checkpointTemporaryPath(wal),
        DBWAL::checkpointBackupPath(wal), suffix(path, ".tmp"), suffix(path, ".replace.bak"),
        suffix(path, ".convert"), DBWriterLock::lockPathFor(path)};
}

void requireFresh(const fs::path &path, bool ownLock = false, bool ownStage = false)
{
    for (const auto &artifact : familyArtifacts(path)) {
        if ((ownLock && artifact == DBWriterLock::lockPathFor(path))
            || (ownStage && artifact == suffix(path, ".convert")))
            continue;
        if (pathExists(artifact)) fail("destination or sidecar already exists: " + artifact.u8string());
    }
}

void syncFile(const fs::path &path)
{
    std::error_code error;
    if (!DurableFile::syncFile(path, error)) fail("cannot sync file: " + error.message());
}

void syncParent(const fs::path &path)
{
    std::error_code error;
    if (!DurableFile::syncParentDirectory(path, error))
        fail("cannot sync parent directory: " + error.message());
}

class Stage
{
public:
    explicit Stage(const fs::path &destination) : path_(suffix(destination, ".convert"))
    {
        std::error_code error;
        if (!fs::create_directory(path_, error))
            fail("cannot reserve destination staging directory: " + error.message());
    }
    ~Stage()
    {
        if (cleanup_) { std::error_code error; fs::remove_all(path_, error); }
    }
    const fs::path &path() const noexcept { return path_; }
    void retain() noexcept { cleanup_ = false; }
private:
    fs::path path_;
    bool cleanup_ = true;
};

std::string_view encodedView(const std::vector<uint8_t> &key) noexcept
{
    return {reinterpret_cast<const char *>(key.data()), key.size()};
}

std::vector<uint8_t> encodeKey(const DBKeyView &key)
{
    const size_t size = DBKeyCodec::encodedSize(key);
    if (!size) fail("source key is not representable in the native format");
    std::vector<uint8_t> bytes(size);
    if (!DBKeyCodec::encode(key, bytes.data(), bytes.size())) fail("source key encoding failed");
    return bytes;
}

int compareKeys(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) noexcept
{
    return DBKeyCodec::compare(encodedView(a), encodedView(b));
}

class VerificationHasher
{
public:
    void add(std::string_view key, DBLabel label, DBValue value,
             DBDepthBound depthbound, std::string_view text)
    {
        std::array<uint8_t, 17> header {};
        NativeFormat::writeU32(header.data(), uint32_t(key.size()));
        header[4] = uint8_t(int8_t(label));
        NativeFormat::writeU16(header.data() + 5, uint16_t(value));
        NativeFormat::writeU16(header.data() + 7, uint16_t(depthbound));
        NativeFormat::writeU64(header.data() + 9, text.size());
        hasher_(header.data(), header.size()); hasher_(key.data(), key.size());
        hasher_(text.data(), text.size()); count_ = addChecked(count_, 1);
    }
    void add(std::string_view key, const DBRecord &record)
    { add(key, record.label, record.value, record.depthbound, record.text); }
    uint64_t count() const noexcept { return count_; }
    uint64_t digest() const noexcept { return uint64_t(hasher_); }
private:
    Hash::XXHasher hasher_ {DigestSeed};
    uint64_t count_ = 0;
};

bool same(const VerificationHasher &a, const VerificationHasher &b) noexcept
{
    return a.count() == b.count() && a.digest() == b.digest();
}

struct SortEntry
{
    std::vector<uint8_t> key;
    DBRecord record {};
    uint64_t ordinal = 0;
    bool deleted = false;
};

size_t entryMemoryUse(const SortEntry &entry)
{
    uint64_t used = sizeof(SortEntry) + 2 * sizeof(void *) + 64;
    used = addChecked(used, entry.key.capacity());
    used = addChecked(used, entry.record.text.capacity());
    if (used > SIZE_MAX) fail("external-sort memory accounting overflow");
    return size_t(used);
}

class SpoolWriter
{
public:
    explicit SpoolWriter(std::filesystem::path path) : path_(std::move(path))
    {
        output_.open(path_, std::ios::binary | std::ios::trunc);
        if (!output_.is_open() || !output_)
            fail("cannot create external-sort run " + path_.u8string());
        writeHeader(0);
    }

    void add(const SortEntry &entry)
    {
        if (finished_)
            fail("cannot append to a finished external-sort run");
        if (entry.key.size() > std::numeric_limits<uint32_t>::max()
            || entry.record.text.size() > std::numeric_limits<uint32_t>::max())
            fail("external-sort entry exceeds its binary spool limits");

        size_t totalSize = 32;
        if (entry.key.size() > std::numeric_limits<size_t>::max() - totalSize)
            fail("external-sort entry size overflow");
        totalSize += entry.key.size();
        if (entry.record.text.size() > std::numeric_limits<size_t>::max() - totalSize
            || totalSize + entry.record.text.size() > std::numeric_limits<uint32_t>::max())
            fail("external-sort entry size overflow");
        totalSize += entry.record.text.size();

        std::vector<uint8_t> bytes(totalSize, 0);
        NativeFormat::writeU32(bytes.data(), static_cast<uint32_t>(totalSize));
        NativeFormat::writeU32(bytes.data() + 4, static_cast<uint32_t>(entry.key.size()));
        NativeFormat::writeU32(bytes.data() + 8, static_cast<uint32_t>(entry.record.text.size()));
        NativeFormat::writeU64(bytes.data() + 16, entry.ordinal);
        bytes[25] = entry.deleted ? 1 : 0;
        bytes[24] = static_cast<uint8_t>(static_cast<int8_t>(entry.record.label));
        NativeFormat::writeU16(bytes.data() + 28, static_cast<uint16_t>(entry.record.value));
        NativeFormat::writeU16(bytes.data() + 30, static_cast<uint16_t>(entry.record.depthbound));
        std::copy(entry.key.begin(), entry.key.end(), bytes.begin() + 32);
        std::copy(entry.record.text.begin(),
                  entry.record.text.end(),
                  bytes.begin() + 32 + entry.key.size());
        uint32_t checksum = NativeFormat::crc32cWithZeroedRange(bytes.data(), bytes.size(), 12, 4);
        NativeFormat::writeU32(bytes.data() + 12, checksum);
        writeExact(bytes.data(), bytes.size());
        if (count_ == std::numeric_limits<uint64_t>::max())
            fail("external-sort run count overflow");
        count_++;
    }

    uint64_t finish()
    {
        if (finished_)
            return count_;
        output_.flush();
        if (!output_)
            fail("cannot flush external-sort run " + path_.u8string());
        output_.seekp(0);
        if (!output_)
            fail("cannot seek external-sort run header");
        writeHeader(count_);
        output_.flush();
        output_.close();
        if (!output_)
            fail("cannot finalize external-sort run " + path_.u8string());
        finished_ = true;
        return count_;
    }

private:
    void writeExact(const void *data, size_t size)
    {
        if (size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()))
            fail("external-sort write exceeds stream limits");
        output_.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
        if (!output_)
            fail("cannot write external-sort run " + path_.u8string());
    }

    void writeHeader(uint64_t count)
    {
        std::array<uint8_t, 32> header {};
        std::copy(SpoolMagic.begin(), SpoolMagic.end(), header.begin());
        NativeFormat::writeU16(header.data() + 8, 1);
        NativeFormat::writeU16(header.data() + 10, static_cast<uint16_t>(header.size()));
        NativeFormat::writeU64(header.data() + 16, count);
        uint32_t checksum =
            NativeFormat::crc32cWithZeroedRange(header.data(), header.size(), 24, 4);
        NativeFormat::writeU32(header.data() + 24, checksum);
        writeExact(header.data(), header.size());
    }

    std::filesystem::path path_;
    std::ofstream         output_;
    uint64_t              count_    = 0;
    bool                  finished_ = false;
};

class SpoolReader
{
public:
    explicit SpoolReader(std::filesystem::path path) : path_(std::move(path))
    {
        input_.open(path_, std::ios::binary);
        if (!input_.is_open() || !input_)
            fail("cannot open external-sort run " + path_.u8string());

        std::array<uint8_t, 32> header {};
        readExact(header.data(), header.size(), "run header");
        if (!std::equal(SpoolMagic.begin(), SpoolMagic.end(), header.begin())
            || NativeFormat::readU16(header.data() + 8) != 1
            || NativeFormat::readU16(header.data() + 10) != header.size()
            || NativeFormat::readU32(header.data() + 12) != 0
            || NativeFormat::readU32(header.data() + 28) != 0
            || NativeFormat::readU32(header.data() + 24)
                   != NativeFormat::crc32cWithZeroedRange(header.data(), header.size(), 24, 4))
            fail("invalid external-sort run header");
        count_ = NativeFormat::readU64(header.data() + 16);
        advance();
    }

    bool             valid() const noexcept { return hasCurrent_; }
    const SortEntry &current() const noexcept { return current_; }

    void advance()
    {
        if (readCount_ == count_) {
            proveEOF();
            hasCurrent_ = false;
            return;
        }
        if (readCount_ > count_)
            fail("external-sort run count overflow");

        std::array<uint8_t, 32> header {};
        readExact(header.data(), header.size(), "entry header");
        uint32_t           totalSize         = NativeFormat::readU32(header.data());
        uint32_t           keySize           = NativeFormat::readU32(header.data() + 4);
        uint32_t           textSize          = NativeFormat::readU32(header.data() + 8);
        constexpr uint32_t MaxSpoolEntrySize = 32
                                               + static_cast<uint32_t>(DBKeyCodec::MaxEncodedSize)
                                               + NativeFormat::MaxTextLength;
        if (totalSize < header.size() || totalSize > MaxSpoolEntrySize
            || keySize < DBKeyCodec::MinEncodedSize
            || uint64_t(header.size()) + keySize + textSize != totalSize || header[25] > 1
            || header[26] != 0 || header[27] != 0)
            fail("invalid external-sort entry header");

        std::vector<uint8_t> bytes(totalSize, 0);
        std::copy(header.begin(), header.end(), bytes.begin());
        readExact(bytes.data() + header.size(), totalSize - header.size(), "entry body");
        uint32_t storedChecksum = NativeFormat::readU32(bytes.data() + 12);
        if (storedChecksum
            != NativeFormat::crc32cWithZeroedRange(bytes.data(), bytes.size(), 12, 4))
            fail("external-sort entry checksum mismatch");

        SortEntry next;
        next.key.assign(bytes.begin() + 32, bytes.begin() + 32 + keySize);
        DBKey decoded;
        if (!DBKeyCodec::decode(next.key.data(), next.key.size(), decoded))
            fail("external-sort entry has an invalid key");
        next.deleted           = header[25] != 0;
        next.ordinal           = NativeFormat::readU64(bytes.data() + 16);
        next.record.label      = static_cast<DBLabel>(static_cast<int8_t>(bytes[24]));
        next.record.value      = static_cast<int16_t>(NativeFormat::readU16(bytes.data() + 28));
        next.record.depthbound = static_cast<int16_t>(NativeFormat::readU16(bytes.data() + 30));
        next.record.text.assign(reinterpret_cast<const char *>(bytes.data() + 32 + keySize),
                                textSize);

        if (next.record.text.size() > NativeFormat::MaxTextLength
            || (next.deleted && (int(next.record.label) || next.record.value
                                 || next.record.depthbound || !next.record.text.empty()))
            || int(normalizedRecordLabel(next.record.label, next.record.value,
                                          next.record.depthbound, next.record.text.size()))
                   != int(next.record.label))
            fail("invalid complete record in external-sort run");
        if (!previousKey_.empty() && compareKeys(previousKey_, next.key) >= 0)
            fail("external-sort run entries are not strictly ordered");
        previousKey_ = next.key;
        current_     = std::move(next);
        hasCurrent_  = true;
        readCount_++;
    }

private:
    void readExact(void *data, size_t size, const char *description)
    {
        if (size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()))
            fail("external-sort read exceeds stream limits");
        input_.read(static_cast<char *>(data), static_cast<std::streamsize>(size));
        if (input_.gcount() != static_cast<std::streamsize>(size) || !input_)
            fail(std::string("truncated external-sort ") + description);
    }

    void proveEOF()
    {
        char byte;
        input_.read(&byte, 1);
        if (input_.gcount() != 0 || !input_.eof())
            fail("trailing bytes after external-sort run");
    }

    std::filesystem::path path_;
    std::ifstream         input_;
    uint64_t              count_     = 0;
    uint64_t              readCount_ = 0;
    SortEntry             current_;
    std::vector<uint8_t>  previousKey_;
    bool                  hasCurrent_ = false;
};

class ExternalSorter
{
public:
    ExternalSorter(size_t memoryLimit, const fs::path &directory, bool newestWins = false)
        : directory_(directory), newestWins_(newestWins)
    {
        if (memoryLimit < MinimumSortMemory) fail("sort memory must be at least 1 MiB");
        constexpr size_t MaxEntry = sizeof(SortEntry) + DBKeyCodec::MaxEncodedSize
                                   + NativeFormat::MaxTextLength + 256;
        pathLimit_ = memoryLimit / 8;
        const size_t fixed = 3 * MaxEntry + 32768;
        if (memoryLimit <= fixed + pathLimit_) fail("sort-memory bound is too small");
        chunkLimit_ = memoryLimit - fixed - pathLimit_;
        const size_t readerCharge = 4 * MaxEntry + 16384;
        mergeFanIn_ = std::min(MaximumMergeFanIn, (memoryLimit - fixed - pathLimit_) / readerCharge);
        if (mergeFanIn_ < 2) fail("sort-memory bound cannot hold two merge heads");
    }

    void add(SortEntry entry)
    {
        if (finalized_) fail("external sorter is already finalized");
        const size_t charge = entryMemoryUse(entry);
        if (charge > chunkLimit_) fail("one source record exceeds the sort-memory bound");
        if (!chunk_.empty() && charge > chunkLimit_ - chunkMemory_) flushChunk();
        chunkMemory_ += charge;
        chunk_.push_back(std::move(entry));
    }

    void finalize()
    {
        if (finalized_) fail("external sorter is already finalized");
        if (!chunk_.empty()) flushChunk();
        std::deque<fs::path> remaining;
        for (auto &level : levels_)
            for (auto &path : level) remaining.push_back(std::move(path));
        for (auto &level : levels_) level.clear();
        while (remaining.size() > 1) {
            std::vector<fs::path> group;
            const size_t count = std::min(remaining.size(), mergeFanIn_);
            group.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                group.push_back(std::move(remaining.front())); remaining.pop_front();
            }
            auto merged = mergeGroup(group);
            remaining.push_back(std::move(merged));
        }
        if (remaining.empty()) {
            finalPath_ = nextPath(); SpoolWriter output(finalPath_); output.finish();
        }
        else finalPath_ = std::move(remaining.front());
        finalized_ = true;
    }

    const fs::path &finalPath() const
    {
        if (!finalized_) fail("external sorter is not finalized");
        return finalPath_;
    }

private:
    size_t pathCharge(const fs::path &path) const
    {
        const uint64_t charge = addChecked(sizeof(fs::path) + 128,
                                           path.native().capacity() * sizeof(fs::path::value_type));
        if (charge > SIZE_MAX) fail("external-sort path memory overflow");
        return size_t(charge);
    }

    fs::path nextPath()
    {
        if (nextRun_ == UINT64_MAX) fail("external-sort run identifiers exhausted");
        auto path = directory_ / ("sort-" + std::to_string(nextRun_++) + ".bin");
        const size_t charge = pathCharge(path);
        if (charge > pathLimit_ || pathMemory_ > pathLimit_ - charge)
            fail("external-sort run metadata exceeds the sort-memory bound");
        pathMemory_ += charge;
        return path;
    }

    void removeRuns(const std::vector<fs::path> &paths)
    {
        for (const auto &path : paths) {
            std::error_code error;
            if (!fs::remove(path, error) || error) fail("cannot retire a consumed sort run");
            const size_t charge = pathCharge(path);
            if (charge > pathMemory_) fail("external-sort path accounting underflow");
            pathMemory_ -= charge;
        }
    }

    template <typename Visitor> void mergeRuns(const std::vector<fs::path> &paths, Visitor visit)
    {
        std::vector<std::unique_ptr<SpoolReader>> readers;
        readers.reserve(paths.size());
        for (const auto &path : paths) readers.push_back(std::make_unique<SpoolReader>(path));
        auto greater = [&](size_t a, size_t b) {
            const auto &left = readers[a]->current(); const auto &right = readers[b]->current();
            const int order = compareKeys(left.key, right.key);
            if (order) return order > 0;
            if (left.ordinal != right.ordinal)
                return newestWins_ ? left.ordinal < right.ordinal : left.ordinal > right.ordinal;
            return a > b;
        };
        std::priority_queue<size_t, std::vector<size_t>, decltype(greater)> heap(greater);
        for (size_t i = 0; i < readers.size(); ++i) if (readers[i]->valid()) heap.push(i);
        while (!heap.empty()) {
            SortEntry selected = readers[heap.top()]->current();
            const auto identity = selected.key;
            while (!heap.empty() && compareKeys(readers[heap.top()]->current().key, identity) == 0) {
                const size_t index = heap.top(); heap.pop();
                const auto &candidate = readers[index]->current();
                if (newestWins_ ? candidate.ordinal > selected.ordinal
                                : candidate.ordinal < selected.ordinal)
                    selected = candidate;
                readers[index]->advance();
                if (readers[index]->valid()) heap.push(index);
            }
            visit(selected);
        }
    }

    fs::path mergeGroup(const std::vector<fs::path> &paths)
    {
        auto path = nextPath();
        SpoolWriter output(path);
        mergeRuns(paths, [&](const SortEntry &entry) { output.add(entry); });
        output.finish(); removeRuns(paths);
        return path;
    }

    void flushChunk()
    {
        chunk_.sort([&](const SortEntry &a, const SortEntry &b) {
            const int order = compareKeys(a.key, b.key);
            if (order) return order < 0;
            return newestWins_ ? a.ordinal > b.ordinal : a.ordinal < b.ordinal;
        });
        auto path = nextPath();
        {
            SpoolWriter output(path);
            const SortEntry *previous = nullptr;
            for (const auto &entry : chunk_) {
                if (previous && compareKeys(previous->key, entry.key) == 0) continue;
                output.add(entry); previous = &entry;
            }
            output.finish();
        }
        chunk_.clear(); chunkMemory_ = 0;
        // Compact a full tier immediately, so run metadata never grows with input size.
        for (size_t level = 0; level < levels_.size(); ++level) {
            levels_[level].push_back(std::move(path));
            if (levels_[level].size() < mergeFanIn_) return;
            auto group = std::move(levels_[level]); levels_[level].clear();
            path = mergeGroup(group);
        }
        fail("external-sort tier limit exceeded");
    }

    fs::path directory_;
    bool newestWins_;
    size_t pathLimit_ = 0, pathMemory_ = 0, chunkLimit_ = 0, chunkMemory_ = 0;
    size_t mergeFanIn_ = 2;
    std::list<SortEntry> chunk_;
    std::array<std::vector<fs::path>, 64> levels_;
    uint64_t nextRun_ = 0;
    fs::path finalPath_;
    bool finalized_ = false;
};

struct Inspection
{
    YXDBFormat::ReadResult read;
    VerificationHasher physical;
    bool hasDescent = false;
};

YXDBFormat::ReadResult readYXDB(const fs::path &path, const NativeExchangeOptions &options,
                               const YXDBFormat::RecordVisitor &visitor)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) fail("cannot open YXDB source");
    return YXDBFormat::read(input, visitor, options.legacyFileCodePage);
}

void inspectYXDB(const fs::path &path, const NativeExchangeOptions &options, Inspection &result)
{
    std::vector<uint8_t> previous;
    result.read = readYXDB(path, options, [&](uint64_t, const DBKeyView &key, const DBRecord &record) {
        YXDBFormat::validateRecordForWrite(key, record);
        auto encoded = encodeKey(key);
        result.physical.add(encodedView(encoded), record);
        if (!previous.empty() && compareKeys(previous, encoded) > 0) result.hasDescent = true;
        previous = std::move(encoded);
    });
    if (result.read.dataRecordCount != result.physical.count()) fail("YXDB inspection count mismatch");
}

void requireSamePass(const Inspection &before, const YXDBFormat::ReadResult &after,
                     const VerificationHasher &physical)
{
    const auto &a = before.read;
    if (!same(before.physical, physical) || a.container != after.container || a.format != after.format
        || a.declaredRecordCount != after.declaredRecordCount || a.dataRecordCount != after.dataRecordCount
        || a.metadataRecordCount != after.metadataRecordCount || a.metadataText != after.metadataText
        || a.hasUTF8Metadata != after.hasUTF8Metadata || a.logicalBytes != after.logicalBytes
        || a.physicalBytes != after.physicalBytes)
        fail("YXDB source changed between validation and conversion passes");
}

NativeManifest::UUID newUUID()
{
    NativeManifest::UUID uuid {};
    std::random_device random;
    for (auto &byte : uuid) byte = uint8_t(random());
    if (std::all_of(uuid.begin(), uuid.end(), [](uint8_t byte) { return byte == 0; })) uuid[0] = 1;
    return uuid;
}

void validateSegment(const fs::path &base, const NativeManifest &manifest, const NativeSegmentRef &row)
{
    if (!row.id) return;
    const auto info = NativeRunReader::inspect(NativeManifest::segmentPath(base, row.id));
    if (info.metadata.databaseUuid != manifest.family || info.metadata.segmentId != row.id
        || info.entryCount != row.recordCount || info.fileBytes != row.fileBytes
        || (row.lower.kind == NativeKeyBound::Kind::Key
            && DBKeyCodec::compare(info.firstKey, row.lower.key) < 0)
        || (row.upper.kind == NativeKeyBound::Kind::Key
            && DBKeyCodec::compare(info.lastKey, row.upper.key) >= 0))
        fail("segment identity or physical key bounds disagree with the manifest");
}

void validateFamily(const fs::path &base, const NativeManifest &manifest)
{
    manifest.validate();
    for (const auto &row : manifest.segments) validateSegment(base, manifest, row);
}

void verifyCandidate(const fs::path &base, const NativeManifest &manifest,
                     const VerificationHasher &expected)
{
    validateFamily(base, manifest);
    VerificationHasher decoded;
    std::string previous;
    for (const auto &row : manifest.segments) {
        if (!row.id) continue;
        NativeRunReader reader(NativeManifest::segmentPath(base, row.id),
                               RandomAccessFile::Mode::Buffered);
        if (reader.metadata().databaseUuid != manifest.family
            || reader.metadata().segmentId != row.id
            || reader.entryCount() != row.recordCount || reader.fileBytes() != row.fileBytes)
            fail("native candidate segment identity or count mismatch");
        auto cursor = reader.cursor({}, {}, RECORD_MASK_ALL, true);
        uint64_t segmentCount = 0;
        while (cursor.valid()) {
            const auto key = cursor.encodedKey();
            if ((!previous.empty() && DBKeyCodec::compare(previous, key) >= 0)
                || (row.lower.kind == NativeKeyBound::Kind::Key
                    && DBKeyCodec::compare(key, row.lower.key) < 0)
                || (row.upper.kind == NativeKeyBound::Kind::Key
                    && DBKeyCodec::compare(key, row.upper.key) >= 0))
                fail("native candidate key escapes its ordered ownership range");
            const auto &entry = cursor.entry();
            decoded.add(key, entry.label, entry.value, entry.depthbound,
                        {entry.text ? entry.text : "", entry.textLen});
            previous.assign(key); segmentCount = addChecked(segmentCount, 1);
            cursor.next();
        }
        if (segmentCount != row.recordCount) fail("native candidate segment scan count mismatch");
    }
    if (decoded.count() != manifest.recordCount || !same(decoded, expected))
        fail("native candidate decoded contents disagree with the source digest");
}

class SegmentBuilder
{
public:
    SegmentBuilder(fs::path path, const NativeExchangeOptions &options)
        : path_(std::move(path)), compression_(options.pageCompression),
          // Codec scratch is outside the sort-memory bound.
          compressionWorkers_(NativeRunWriter::compressionWorkers(
              databaseMaintenanceThreads(), std::numeric_limits<uint64_t>::max()))
    {
        manifest.family = newUUID();
        std::error_code error;
        if (!fs::create_directory(NativeManifest::partsPath(path_), error))
            fail("cannot create staged segment directory: " + error.message());
    }

    void add(std::string_view key, const DBRecord &record)
    {
        if (!previous_.empty() && DBKeyCodec::compare(previous_, key) >= 0)
            fail("native conversion output is not strictly ordered");
        if (output_ && output_->workBytes() >= NativePolicy::SegmentTargetBytes)
            finishOutput(NativeKeyBound::finite(std::string(key)));
        if (!output_) {
            if (nextSegment_ == UINT64_MAX) fail("segment identifiers exhausted");
            outputId_ = nextSegment_++;
            NativeRunMetadata metadata;
            metadata.databaseUuid = manifest.family; metadata.segmentId = outputId_;
            metadata.generation = manifest.generation; metadata.appliedLsn = 0;
            output_ = std::make_unique<NativeRunWriter>(NativeManifest::segmentPath(path_, outputId_),
                                                       metadata, NativeFormat::DefaultPageSize,
                                                       compression_, compressionWorkers_);
        }
        output_->addEncoded(key, record.label, record.value, record.depthbound, record.text);
        digest.add(key, record); previous_.assign(key);
        manifest.recordCount = addChecked(manifest.recordCount, 1);
    }

    void finish()
    {
        finishOutput(NativeKeyBound::positiveInfinity());
        if (manifest.segments.empty())
            append({0, NativeKeyBound::negativeInfinity(), NativeKeyBound::positiveInfinity(), 0, 0});
        manifest.validate();
        syncParent(NativeManifest::segmentPath(path_, 1));
    }

    NativeManifest manifest;
    VerificationHasher digest;
private:
    void append(NativeSegmentRef row)
    {
        const uint64_t keys = addChecked(row.lower.key.capacity(), row.upper.key.capacity());
        const uint64_t nextKeys = addChecked(keyMemory_, addChecked(keys, 64));
        size_t capacity = manifest.segments.capacity();
        if (manifest.segments.size() == capacity) {
            if (nextKeys >= NativeManifest::MaximumBytes) fail("native manifest memory limit exceeded");
            const uint64_t maximum = (NativeManifest::MaximumBytes - nextKeys) / sizeof(NativeSegmentRef);
            const uint64_t desired = capacity ? addChecked(capacity, capacity) : 8;
            capacity = size_t(std::min(desired, maximum));
            if (capacity <= manifest.segments.size()) fail("native manifest memory limit exceeded");
            manifest.segments.reserve(capacity);
        }
        if (addChecked(nextKeys, capacity * sizeof(NativeSegmentRef)) > NativeManifest::MaximumBytes)
            fail("native manifest memory limit exceeded");
        keyMemory_ = nextKeys;
        manifest.segments.push_back(std::move(row));
    }

    void finishOutput(NativeKeyBound upper)
    {
        if (!output_) return;
        output_->finish();
        NativeSegmentRef row {outputId_, lower_, upper, output_->entryCount(), output_->fileBytes()};
        const auto path = NativeManifest::segmentPath(path_, outputId_);
        output_.reset(); syncFile(path); validateSegment(path_, manifest, row);
        append(std::move(row)); lower_ = std::move(upper);
    }

    fs::path path_;
    NativePageCompression compression_;
    size_t compressionWorkers_;
    uint64_t nextSegment_ = 1, outputId_ = 0, keyMemory_ = 0;
    NativeKeyBound lower_ = NativeKeyBound::negativeInfinity();
    std::unique_ptr<NativeRunWriter> output_;
    std::string previous_;
};

class NativeSnapshot
{
public:
    NativeSnapshot(const fs::path &path, const fs::path &scratch, size_t memoryLimit)
        : path_(path), rootStamp_(path), walStamp_(NativeManifest::walPath(path)),
          points_(memoryLimit, scratch, true)
    {
        manifest_ = NativeManifest::load(path_);
        validateFamily(path_, manifest_);
        bytes_ = addChecked(rootStamp_.bytes, walStamp_.bytes);
        for (const auto &row : manifest_.segments) bytes_ = addChecked(bytes_, row.fileBytes);
        auto wal = DBWAL::open(NativeManifest::walPath(path_), manifest_.family,
                               DBWAL::Access::ReadOnly);
        wal.replay(manifest_.appliedLSN, [&](const DBWALBatch &batch) {
            uint64_t lsn = batch.firstLSN;
            for (const auto &operation : batch.operations) {
                SortEntry entry;
                entry.key.assign(operation.key.begin(), operation.key.end());
                entry.ordinal = lsn;
                entry.deleted = operation.type == DBWALOperation::Type::Delete;
                if (!entry.deleted) entry.record = operation.record;
                points_.add(std::move(entry)); hasDelta_ = true;
                if (lsn != batch.lastLSN) lsn = addChecked(lsn, 1);
            }
        });
        points_.finalize(); checkIdentity();
    }

    void checkIdentity() const
    {
        rootStamp_.check(path_); walStamp_.check(NativeManifest::walPath(path_));
    }
    uint64_t bytes() const noexcept { return bytes_; }
    bool hasDelta() const noexcept { return hasDelta_; }

    template <typename Visitor> void visit(Visitor visitor) const
    {
        checkIdentity();
        SpoolReader delta(points_.finalPath());
        std::string previousBase, previousOutput;
        uint64_t baseCount = 0;
        auto emit = [&](std::string_view key, DBLabel label, DBValue value,
                        DBDepthBound depthbound, std::string_view text) {
            if (!previousOutput.empty() && DBKeyCodec::compare(previousOutput, key) >= 0)
                fail("native snapshot output is not strictly ordered");
            if (text.size() > NativeFormat::MaxTextLength)
                fail("native snapshot record exceeds the portable text limit");
            visitor(key, label, value, depthbound, text);
            previousOutput.assign(key);
        };
        auto emitDelta = [&] {
            const auto &entry = delta.current();
            if (!entry.deleted)
                emit(encodedView(entry.key), entry.record.label, entry.record.value,
                     entry.record.depthbound, entry.record.text);
            delta.advance();
        };
        for (const auto &row : manifest_.segments) {
            if (!row.id) continue;
            NativeRunReader reader(NativeManifest::segmentPath(path_, row.id),
                                   RandomAccessFile::Mode::Buffered);
            if (reader.metadata().databaseUuid != manifest_.family
                || reader.metadata().segmentId != row.id
                || reader.entryCount() != row.recordCount || reader.fileBytes() != row.fileBytes)
                fail("native segment changed after snapshot validation");
            auto cursor = reader.cursor({}, {}, RECORD_MASK_ALL, true);
            uint64_t segmentCount = 0;
            while (cursor.valid()) {
                const auto key = cursor.encodedKey();
                if ((!previousBase.empty() && DBKeyCodec::compare(previousBase, key) >= 0)
                    || (row.lower.kind == NativeKeyBound::Kind::Key
                        && DBKeyCodec::compare(key, row.lower.key) < 0)
                    || (row.upper.kind == NativeKeyBound::Kind::Key
                        && DBKeyCodec::compare(key, row.upper.key) >= 0))
                    fail("native snapshot base key escapes its ordered ownership range");
                previousBase.assign(key); baseCount = addChecked(baseCount, 1);
                segmentCount = addChecked(segmentCount, 1);
                while (delta.valid()
                       && DBKeyCodec::compare(encodedView(delta.current().key), key) < 0)
                    emitDelta();
                if (delta.valid()
                    && DBKeyCodec::compare(encodedView(delta.current().key), key) == 0)
                    emitDelta();
                else {
                    const auto &entry = cursor.entry();
                    emit(key, entry.label, entry.value, entry.depthbound,
                         {entry.text ? entry.text : "", entry.textLen});
                }
                cursor.next();
            }
            if (segmentCount != row.recordCount) fail("native segment scan count mismatch");
        }
        while (delta.valid()) emitDelta();
        if (baseCount != manifest_.recordCount) fail("native snapshot base count mismatch");
        checkIdentity();
    }

private:
    fs::path path_;
    FileStamp rootStamp_, walStamp_;
    NativeManifest manifest_;
    ExternalSorter points_;
    uint64_t bytes_ = 0;
    bool hasDelta_ = false;
};

bool sameResolvedPath(const fs::path &a, const fs::path &b)
{
    auto left = a.filename().native();
    auto right = b.filename().native();
#if defined(_WIN32)
    // Win32 normalizes terminal dots/spaces even for an absent filename.
    left.resize(left.find_last_not_of(L" .") + 1);
    right.resize(right.find_last_not_of(L" .") + 1);
    if (CompareStringOrdinal(left.c_str(), -1, right.c_str(), -1, TRUE) != CSTR_EQUAL)
        return false;
#else
    auto foldAscii = [](char ch) { return ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch; };
    if (!std::equal(left.begin(), left.end(), right.begin(), right.end(),
                    [&](char lhs, char rhs) { return foldAscii(lhs) == foldAscii(rhs); }))
        return false;
#endif
    const auto leftParent = a.parent_path();
    const auto rightParent = b.parent_path();
    std::error_code error;
    const bool equivalent = fs::equivalent(leftParent, rightParent, error);
    if (!error)
        return equivalent;
    if (error != std::errc::no_such_file_or_directory)
        fail("cannot compare source and destination directory identities");
    return fs::absolute(a).lexically_normal().parent_path()
           == fs::absolute(b).lexically_normal().parent_path();
}

void requireOutsideSourceFamily(const fs::path &destination, const fs::path &source)
{
    for (const auto &artifact : familyArtifacts(source))
        if (sameResolvedPath(destination, artifact))
            fail("destination belongs to the source database family: " + artifact.u8string());
    const auto parts = NativeManifest::partsPath(source);
    if (!pathExists(parts)) return;
    for (auto parent = destination.parent_path(); !parent.empty();) {
        std::error_code error;
        if (fs::equivalent(parent, parts, error))
            fail("destination must be outside the source segment directory");
        if (error) fail("cannot compare source and destination directory identities");
        const auto next = parent.parent_path();
        if (next == parent) break;
        parent = next;
    }
}

void renameNew(const fs::path &from, const fs::path &to)
{
    if (pathExists(to)) fail("destination artifact appeared during conversion");
    std::error_code error;
    fs::rename(from, to, error);
    if (error) fail("cannot install fresh destination artifact: " + error.message());
    syncParent(to);
}

uint64_t nativeBytes(const fs::path &path, const NativeManifest &manifest)
{
    uint64_t bytes = addChecked(fileBytes(path), fileBytes(NativeManifest::walPath(path)));
    for (const auto &row : manifest.segments) bytes = addChecked(bytes, row.fileBytes);
    return bytes;
}

void checkOptions(const NativeExchangeOptions &options)
{
    if (options.sortMemoryBytes < MinimumSortMemory) fail("sort memory must be at least 1 MiB");
    if (options.yxdbCompressionLevel < 0 || options.yxdbCompressionLevel > 12)
        fail("YXDB compression level must be between 0 and 12");
    if (options.yxdbContainer != YXDBFormat::Container::Raw
        && options.yxdbContainer != YXDBFormat::Container::LZ4Frame)
        fail("unsupported YXDB output container");
    if (options.pageCompression != NativePageCompression::None
        && options.pageCompression != NativePageCompression::LZ4
        && options.pageCompression != NativePageCompression::LZ4HC3)
        fail("unsupported native page compression");
}

}  // namespace

namespace Database {

NativeExchangeResult convertYXDBToNative(const fs::path &source, const fs::path &destination,
                                         const NativeExchangeOptions &options)
{
    checkOptions(options); requireSource(source);
    const auto target = RapfiDBStorage::manifestPathFor(destinationPath(destination));
    requireFresh(target);
    const FileStamp sourceStamp(source);
    Inspection inspection;
    inspectYXDB(source, options, inspection);
    sourceStamp.check(source);
    if (inspection.read.physicalBytes != sourceStamp.bytes) fail("YXDB source size changed");

    Stage stage(target);
    const auto stagedBase = stage.path() / "book.rdb";
    SegmentBuilder builder(stagedBase, options);
    VerificationHasher physical;
    YXDBFormat::ReadResult second;
    if (!inspection.hasDescent) {
        std::vector<uint8_t> previous;
        second = readYXDB(source, options,
            [&](uint64_t, const DBKeyView &key, const DBRecord &record) {
                YXDBFormat::validateRecordForWrite(key, record);
                auto encoded = encodeKey(key); physical.add(encodedView(encoded), record);
                const int order = previous.empty() ? -1 : compareKeys(previous, encoded);
                if (order > 0) fail("YXDB ordering changed between passes");
                if (order != 0) builder.add(encodedView(encoded), record);
                previous = std::move(encoded);
            });
    }
    else {
        ExternalSorter sort(options.sortMemoryBytes, stage.path());
        second = readYXDB(source, options,
            [&](uint64_t ordinal, const DBKeyView &key, const DBRecord &record) {
                YXDBFormat::validateRecordForWrite(key, record);
                auto encoded = encodeKey(key); physical.add(encodedView(encoded), record);
                SortEntry entry;
                entry.key = std::move(encoded); entry.record = record; entry.ordinal = ordinal;
                sort.add(std::move(entry));
            });
        requireSamePass(inspection, second, physical); sourceStamp.check(source);
        sort.finalize();
        SpoolReader input(sort.finalPath());
        while (input.valid()) {
            const auto &entry = input.current();
            builder.add(encodedView(entry.key), entry.record); input.advance();
        }
    }
    requireSamePass(inspection, second, physical); sourceStamp.check(source);
    builder.finish();
    if (builder.digest.count() != builder.manifest.recordCount
        || builder.manifest.recordCount > inspection.read.dataRecordCount)
        fail("native candidate record count mismatch");
    verifyCandidate(stagedBase, builder.manifest, builder.digest);
    {
        auto wal = DBWAL::create(NativeManifest::walPath(stagedBase), builder.manifest.family);
        wal.sync();
    }
    sourceStamp.check(source);
    requireFresh(target, false, true);
    DBWriterLock destinationLease(target);
    requireFresh(target, true, true);
    // The canonical root is published last. A failed publication retains its
    // durable files and recovery artifacts for inspection; no old family exists.
    stage.retain();
    renameNew(NativeManifest::partsPath(stagedBase), NativeManifest::partsPath(target));
    renameNew(NativeManifest::walPath(stagedBase), NativeManifest::walPath(target));
    sourceStamp.check(source);
    NativeManifest::publish(target, builder.manifest, [&](const NativeManifest &manifest) {
        validateFamily(target, manifest);
    });
    NativeManifest::discardRecovery(target, builder.manifest, [&](const NativeManifest &manifest) {
        validateFamily(target, manifest);
    });
    NativeExchangeResult result;
    result.sourceRecords = inspection.read.dataRecordCount;
    result.recordCount = builder.manifest.recordCount;
    result.duplicateRecords = result.sourceRecords - result.recordCount;
    result.sourceBytes = sourceStamp.bytes;
    result.destinationBytes = nativeBytes(target, builder.manifest);
    result.usedExternalSort = inspection.hasDescent;
    // Scratch contains only converter-owned temporary runs after publication.
    std::error_code cleanupError;
    fs::remove_all(stage.path(), cleanupError);
    if (cleanupError) fail("conversion succeeded but scratch cleanup failed: " + cleanupError.message());
    syncParent(target);
    return result;
}

NativeExchangeResult convertNativeToYXDB(const fs::path &source, const fs::path &destination,
                                         const NativeExchangeOptions &options)
{
    checkOptions(options);
    if (source.empty()) fail("source must name a native database");
    const auto sourcePath = destinationPath(RapfiDBStorage::manifestPathFor(source));
    requireSource(sourcePath);
    const auto target = destinationPath(destination);
    requireFresh(target); requireOutsideSourceFamily(target, sourcePath);
    DBWriterLock sourceLease(sourcePath, DBWriterLock::OpenMode::ExistingOnly);
    Stage stage(target);
    NativeSnapshot snapshot(sourcePath, stage.path(), options.sortMemoryBytes);
    VerificationHasher expected;
    snapshot.visit([&](std::string_view key, DBLabel label, DBValue value,
                       DBDepthBound depthbound, std::string_view text) {
        expected.add(key, label, value, depthbound, text);
    });
    if (expected.count() > YXDBFormat::MaxDataRecordCount)
        fail("native snapshot record count exceeds the YXDB header limit including metadata");
    const auto outputPath = stage.path() / "book.yxdb";
    VerificationHasher emitted;
    {
        std::ofstream output(outputPath, std::ios::binary);
        if (!output) fail("cannot create staged YXDB output");
        YXDBFormat::Writer writer(output, options.yxdbContainer, expected.count(),
                                  options.yxdbCompressionLevel);
        snapshot.visit([&](std::string_view key, DBLabel label, DBValue value,
                           DBDepthBound depthbound, std::string_view text) {
            DBKeyView decoded;
            if (!DBKeyCodec::decodeView(reinterpret_cast<const uint8_t *>(key.data()), key.size(), decoded))
                fail("native snapshot yielded an invalid key");
            DBRecord record {label, value, depthbound, std::string(text)};
            YXDBFormat::validateRecordForWrite(decoded, record);
            writer.add(decoded, record); emitted.add(key, record);
        });
        if (!same(expected, emitted)) fail("native snapshot changed between export passes");
        writer.finish(); output.close();
        if (!output) fail("cannot close staged YXDB output");
    }
    syncFile(outputPath); syncParent(outputPath); snapshot.checkIdentity();
    requireFresh(target, false, true);
    std::error_code error;
#if defined(_WIN32)
    DurableFile::moveFreshFile(outputPath, target, error);
#else
    fs::create_hard_link(outputPath, target, error);
#endif
    if (error) fail("cannot publish fresh YXDB output: " + error.message());
    stage.retain(); syncParent(target);
    NativeExchangeResult result;
    result.sourceRecords = expected.count(); result.recordCount = expected.count();
    result.sourceBytes = snapshot.bytes(); result.destinationBytes = fileBytes(target);
    result.usedExternalSort = snapshot.hasDelta();
    fs::remove_all(stage.path(), error);
    if (error) fail("export succeeded but scratch cleanup failed: " + error.message());
    syncParent(target);
    return result;
}

}  // namespace Database
