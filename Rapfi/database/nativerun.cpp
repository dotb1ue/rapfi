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

#include "nativerun.h"

#include "../core/platform.h"
#include "dbkeycodec.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    #include <thread>
#endif
#define LZ4_HC_STATIC_LINKING_ONLY
#include <lz4.h>
#include <lz4hc.h>

namespace {

using namespace Database;
using namespace Database::NativeFormat;

constexpr uint32_t PageMagic = 0x33475052;          // RPG3
constexpr uint32_t DirectoryMagic = 0x32494452;     // RDI2
constexpr uint32_t DirectoryEndMagic = 0x32454452;  // RDE2
constexpr size_t MetadataExtremaOffset = 140;
constexpr size_t OperationSlots = 4;
constexpr size_t CacheSlots = 4;
constexpr size_t MinimumDecodedCacheBytes = 1024 * 1024;
constexpr size_t MaximumDecodedCacheBytes = 4 * 1024 * 1024;
constexpr size_t DecodedCapacityClass = 1024;
constexpr uint32_t NoCacheSlot = std::numeric_limits<uint32_t>::max();
constexpr size_t MaxCompressionWorkers = 4;
constexpr size_t MaxCompressedPageBytes =
    PageHeaderSize + LZ4_COMPRESSBOUND(MaxOversizedPageSize - PageHeaderSize);
static_assert(MetadataExtremaOffset + 2 * DBKeyCodec::MaxEncodedSize <= MetadataChecksumOffset,
              "Both exact physical extrema must fit in each metadata block");
static_assert(MinimumPageSize % DecodedCapacityClass == 0,
              "Rounded decoded capacities must stay within the page size");

constexpr size_t varintBytes(uint32_t value) noexcept
{
    size_t size = 1;
    for (; value >= 0x80; value >>= 7)
        ++size;
    return size;
}

static_assert(varintBytes(DBKeyCodec::MaxEncodedSize) <= 3 && varintBytes(MaxTextLength) <= 3,
              "Entry lengths must fit the three-byte LEB128 form readVarint accepts");
static_assert(2 * varintBytes(DBKeyCodec::MaxEncodedSize) + 2
                      + std::max(sizeof(int16_t), varintBytes(EntryMateDistanceLimit - 1))
                      + varintBytes(0xFFFF) + varintBytes(MaxTextLength)
                  <= PageEntryMaxHeaderSize,
              "PageEntryMaxHeaderSize must bound every header encodeEntryHeader emits");
static_assert(varintBytes(DBKeyCodec::MaxEncodedSize) + 1 + 2
                      + std::max(sizeof(int16_t), varintBytes(EntryMateDistanceLimit - 1))
                      + varintBytes(0xFFFF) + varintBytes(MaxTextLength)
                  <= PageWorkEntryHeaderSize,
              "A restart entry, which shares no bytes, must not outgrow its work header");
static_assert(EntryCommonValue < EntryMateValue - EntryMateDistanceLimit,
              "Common values must stay outside the mate-distance range");
static_assert(PackedKeyMaxBoardSize <= 16, "Packed stones hold one coordinate per nibble");

[[noreturn]] void fail(const std::string &path, const char *message)
{
    throw DBStorageError("Native segment '" + path + "': " + message);
}

[[noreturn]] void fail(const std::filesystem::path &path, const char *message)
{
    fail(path.u8string(), message);
}

bool allZero(const uint8_t *first, const uint8_t *last) noexcept
{
    return std::all_of(first, last, [](uint8_t value) { return value == 0; });
}

std::string_view bytesView(const uint8_t *bytes, size_t size) noexcept
{
    return {reinterpret_cast<const char *>(bytes), size};
}

std::string encodeKey(const DBKeyView &key)
{
    size_t size = DBKeyCodec::encodedSize(key);
    if (!size)
        throw DBStorageError("Invalid native database key");
    std::string encoded(size, '\0');
    if (!DBKeyCodec::encode(key, reinterpret_cast<uint8_t *>(encoded.data()), size))
        throw DBStorageError("Unable to encode native database key");
    return encoded;
}

std::string encodeBound(const DBKeyView &key)
{
    size_t size = DBKeyCodec::boundEncodedSize(key);
    if (!size)
        throw DBStorageError("Invalid native database key bound");
    std::string encoded(size, '\0');
    if (!DBKeyCodec::encodeBound(key, reinterpret_cast<uint8_t *>(encoded.data()), size))
        throw DBStorageError("Unable to encode native database key bound");
    return encoded;
}

int16_t signed16(uint16_t value) noexcept
{
    return static_cast<int16_t>(value < 0x8000 ? int32_t(value) : int32_t(value) - 0x10000);
}

struct DiskMetadata
{
    NativeRunMetadata metadata {};
    uint32_t pageSize = 0;
    uint64_t entryCount = 0;
    uint64_t pageCount = 0;
    uint64_t dataSize = 0;
    uint64_t directoryOffset = 0;
    uint64_t directorySize = 0;
    uint32_t directoryCRC = 0;
    uint64_t fileSize = 0;
    std::string firstKey;
    std::string lastKey;
};

constexpr bool directorySizeBound(uint64_t pageCount, size_t keyBytes, uint64_t &bytes) noexcept
{
    const uint64_t fixed = DirectoryHeaderSize + DirectoryFooterSize;
    const uint64_t row = DirectoryEntryHeaderSize + keyBytes;
    if (pageCount > (std::numeric_limits<uint64_t>::max() - fixed) / row)
        return false;
    bytes = pageCount * row + fixed;
    return true;
}

void encodeMetadata(std::array<uint8_t, SuperblockSize> &block,
                    const std::array<uint8_t, 8> &magic, const DiskMetadata &disk)
{
    block.fill(0);
    std::copy(magic.begin(), magic.end(), block.begin());
    writeU16(block.data() + 8, VersionMajor);
    writeU16(block.data() + 10, VersionMinor);
    writeU32(block.data() + 12, SuperblockSize);
    writeU32(block.data() + 20, disk.pageSize);
    writeU16(block.data() + 24, RestartInterval);
    writeU32(block.data() + 28, ChecksumCRC32C);
    std::copy(disk.metadata.databaseUuid.begin(), disk.metadata.databaseUuid.end(), block.begin() + 32);
    writeU64(block.data() + 48, disk.metadata.generation);
    writeU64(block.data() + 56, disk.metadata.appliedLsn);
    writeU64(block.data() + 64, disk.entryCount);
    writeU64(block.data() + 72, disk.pageCount);
    writeU64(block.data() + 80, SuperblockSize);
    writeU64(block.data() + 88, disk.dataSize);
    writeU64(block.data() + 96, disk.directoryOffset);
    writeU64(block.data() + 104, disk.directorySize);
    writeU32(block.data() + 112, disk.directoryCRC);
    writeU64(block.data() + 120, disk.fileSize);
    writeU64(block.data() + 128, disk.metadata.segmentId);
    writeU16(block.data() + 136, uint16_t(disk.firstKey.size()));
    writeU16(block.data() + 138, uint16_t(disk.lastKey.size()));
    std::copy(disk.firstKey.begin(), disk.firstKey.end(), block.begin() + MetadataExtremaOffset);
    std::copy(disk.lastKey.begin(), disk.lastKey.end(),
              block.begin() + MetadataExtremaOffset + disk.firstKey.size());
    writeU32(block.data() + MetadataChecksumOffset,
             crc32cWithZeroedRange(block.data(), block.size(), MetadataChecksumOffset, 4));
}

DiskMetadata decodeMetadata(const std::array<uint8_t, SuperblockSize> &block,
                            const std::array<uint8_t, 8> &magic,
                            const std::filesystem::path &path)
{
    if (!std::equal(magic.begin(), magic.end(), block.begin()))
        fail(path, "unsupported or historical segment magic");
    const uint16_t firstSize = readU16(block.data() + 136);
    const uint16_t lastSize = readU16(block.data() + 138);
    if (readU16(block.data() + 8) != VersionMajor
        || readU16(block.data() + 10) != VersionMinor
        || readU32(block.data() + 12) != SuperblockSize
        || readU32(block.data() + 16) != 0
        || readU16(block.data() + 24) != RestartInterval
        || readU16(block.data() + 26) != 0
        || readU32(block.data() + 28) != ChecksumCRC32C
        || readU64(block.data() + 80) != SuperblockSize
        || readU32(block.data() + 116) != 0
        || firstSize > DBKeyCodec::MaxEncodedSize || lastSize > DBKeyCodec::MaxEncodedSize
        || !allZero(block.data() + MetadataExtremaOffset + firstSize + lastSize,
                    block.data() + MetadataChecksumOffset))
        fail(path, "unsupported metadata version, fields or reserved bytes");
    if (readU32(block.data() + MetadataChecksumOffset)
        != crc32cWithZeroedRange(block.data(), block.size(), MetadataChecksumOffset, 4))
        fail(path, "metadata checksum mismatch");
    DiskMetadata disk;
    std::copy_n(block.data() + 32, disk.metadata.databaseUuid.size(), disk.metadata.databaseUuid.begin());
    disk.metadata.generation = readU64(block.data() + 48);
    disk.metadata.appliedLsn = readU64(block.data() + 56);
    disk.metadata.segmentId = readU64(block.data() + 128);
    disk.pageSize = readU32(block.data() + 20);
    disk.entryCount = readU64(block.data() + 64);
    disk.pageCount = readU64(block.data() + 72);
    disk.dataSize = readU64(block.data() + 88);
    disk.directoryOffset = readU64(block.data() + 96);
    disk.directorySize = readU64(block.data() + 104);
    disk.directoryCRC = readU32(block.data() + 112);
    disk.fileSize = readU64(block.data() + 120);
    disk.firstKey.assign(reinterpret_cast<const char *>(block.data() + MetadataExtremaOffset),
                          firstSize);
    disk.lastKey.assign(
        reinterpret_cast<const char *>(block.data() + MetadataExtremaOffset + firstSize), lastSize);
    if (!disk.metadata.segmentId || !isSupportedPageSize(disk.pageSize)
        || disk.directorySize < DirectoryHeaderSize + DirectoryFooterSize
        || disk.directorySize > MaxDirectorySize)
        fail(path, "invalid segment identity or metadata limits");
    uint64_t minimumDirectory, maximumDirectory;
    if (!directorySizeBound(disk.pageCount, DBKeyCodec::MinEncodedSize, minimumDirectory)
        || !directorySizeBound(disk.pageCount, DBKeyCodec::MaxEncodedSize, maximumDirectory)
        || disk.directorySize < minimumDirectory || disk.directorySize > maximumDirectory)
        fail(path, "directory size does not match its declared page count");
    if (!disk.entryCount) {
        if (disk.pageCount || disk.dataSize || firstSize || lastSize
            || disk.directorySize != DirectoryHeaderSize + DirectoryFooterSize)
            fail(path, "empty segment has nonempty physical metadata");
    }
    else {
        if (!disk.pageCount || disk.pageCount > disk.entryCount
            || !DBKeyCodec::validate(disk.firstKey) || !DBKeyCodec::validate(disk.lastKey))
            fail(path, "invalid physical extrema or segment cardinality");
        const int order = DBKeyCodec::compare(disk.firstKey, disk.lastKey);
        if ((disk.entryCount == 1 && order != 0) || (disk.entryCount > 1 && order >= 0))
            fail(path, "physical extrema do not match segment cardinality");
    }
    return disk;
}

DiskMetadata readMetadata(const RandomAccessFile &file, const std::filesystem::path &path)
{
    if (file.size() < SuperblockSize + FooterSize + DirectoryHeaderSize + DirectoryFooterSize)
        fail(path, "file is too short");
    std::array<uint8_t, SuperblockSize> header, footer;
    file.readExactBuffered(0, header.data(), header.size());
    file.readExactBuffered(file.size() - FooterSize, footer.data(), footer.size());
    DiskMetadata disk = decodeMetadata(header, SuperblockMagic, path);
    decodeMetadata(footer, FooterMagic, path);
    // Compare canonical metadata images after substituting the shared magic.
    std::copy(SuperblockMagic.begin(), SuperblockMagic.end(), footer.begin());
    writeU32(footer.data() + MetadataChecksumOffset,
             crc32cWithZeroedRange(footer.data(), footer.size(), MetadataChecksumOffset, 4));
    if (header != footer || disk.fileSize != file.size())
        fail(path, "header/footer identity or file size mismatch");
    uint64_t expectedDirectory, expectedFooter, expectedSize;
    if (!checkedAdd(SuperblockSize, disk.dataSize, expectedDirectory)
        || expectedDirectory != disk.directoryOffset
        || !checkedAdd(disk.directoryOffset, disk.directorySize, expectedFooter)
        || !checkedAdd(expectedFooter, FooterSize, expectedSize)
        || expectedSize != disk.fileSize)
        fail(path, "invalid file section bounds");
    return disk;
}

struct EntryFields
{
    DBLabel label;
    DBValue value;
    DBDepthBound depthbound;
    size_t textOffset;
    uint32_t textLength;
    size_t nextOffset;
    size_t shared;
    size_t suffixOffset;
    /// Leading canonical key bytes decodeEntry copied from the previous key.
    size_t copied = 0;
};

constexpr std::array<DBLabel, EntryLabelExplicit> EntryLabels = {
    LABEL_NULL, LABEL_NONE, LABEL_FORCEMOVE, LABEL_WIN, LABEL_LOSE, LABEL_DRAW, LABEL_BLOCKMOVE};
constexpr std::array<int16_t, EntryValueMatePositive> EntryFixedValues = {
    0, EntryCommonValue, -EntryCommonValue};

/// Labels compare case-insensitively, so codes are selected by the exact stored byte.
uint8_t entryLabelCode(DBLabel label) noexcept
{
    for (uint8_t code = 0; code < EntryLabelExplicit; ++code)
        if (int8_t(EntryLabels[code]) == int8_t(label))
            return code;
    return EntryLabelExplicit;
}

uint8_t entryValueMode(int value) noexcept
{
    if (value == 0)
        return EntryValueZero;
    if (value == EntryCommonValue)
        return EntryValueCommonPositive;
    if (value == -EntryCommonValue)
        return EntryValueCommonNegative;
    const int distance = EntryMateValue - std::abs(value);
    if (distance < 0 || distance >= EntryMateDistanceLimit)
        return EntryValueExplicit;
    return value > 0 ? EntryValueMatePositive : EntryValueMateNegative;
}

size_t writeVarint(uint8_t *destination, uint32_t value) noexcept
{
    size_t size = 0;
    for (; value >= 0x80; value >>= 7)
        destination[size++] = uint8_t(value | 0x80);
    destination[size++] = uint8_t(value);
    return size;
}

/// Reads a LEB128 value of at most the three bytes any entry field needs. Overlong forms are
/// rejected along with truncation so that each value has one encoding.
bool readVarint(const uint8_t *&cursor, const uint8_t *end, uint32_t &value) noexcept
{
    if (cursor == end)
        return false;
    const uint32_t first = *cursor++;
    if (first < 0x80) {
        value = first;
        return true;
    }
    if (cursor == end)
        return false;
    const uint32_t second = *cursor++;
    if (second < 0x80) {
        value = (first & 0x7F) | second << 7;
        return second != 0;
    }
    if (cursor == end)
        return false;
    const uint32_t third = *cursor++;
    value = (first & 0x7F) | (second & 0x7F) << 7 | third << 14;
    return third != 0 && third < 0x80;
}

size_t encodeEntryHeader(uint8_t *destination, size_t shared, size_t suffix, DBLabel label,
                         DBValue value, DBDepthBound depthbound, size_t textSize) noexcept
{
    size_t size = writeVarint(destination, uint32_t(shared));
    size += writeVarint(destination + size, uint32_t(suffix));
    const uint8_t labelCode = entryLabelCode(label);
    const uint8_t valueMode = entryValueMode(value);
    destination[size++] = uint8_t(labelCode | (textSize ? EntryTextFlag : 0)
                                  | valueMode << EntryValueShift
                                  | (depthbound ? EntryDepthboundFlag : 0));
    if (labelCode == EntryLabelExplicit)
        destination[size++] = uint8_t(label);
    if (valueMode == EntryValueExplicit) {
        writeU16(destination + size, uint16_t(value));
        size += 2;
    }
    else if (valueMode >= EntryValueMatePositive)
        size += writeVarint(destination + size, uint32_t(EntryMateValue - std::abs(int(value))));
    if (depthbound) {
        const int32_t wide = depthbound;
        size += writeVarint(destination + size, (uint32_t(wide) << 1) ^ uint32_t(wide >> 31));
    }
    if (textSize)
        size += writeVarint(destination + size, uint32_t(textSize));
    return size;
}

bool packedGeometry(uint8_t width, uint8_t height) noexcept
{
    return width <= PackedKeyMaxBoardSize && height <= PackedKeyMaxBoardSize;
}

/// Writes the stored form of a canonical key of MinEncodedSize..MaxEncodedSize bytes. Returns
/// zero when the key has no stored form: a packed-geometry key whose length disagrees with its
/// stone count or whose coordinate does not fit a nibble. No stored key can equal such a key.
size_t storeKey(std::string_view key, char *output) noexcept
{
    const auto *bytes = reinterpret_cast<const uint8_t *>(key.data());
    if (!packedGeometry(bytes[1], bytes[2])) {
        std::memcpy(output, bytes, key.size());
        return key.size();
    }
    const size_t stones = (key.size() - DBKeyCodec::MinEncodedSize) / 2;
    if (key.size() != DBKeyCodec::MinEncodedSize + 2 * stones
        || stones != (size_t(bytes[3]) << 8 | bytes[4]))
        return 0;
    std::memcpy(output, bytes, DBKeyCodec::HeaderSize);
    const uint8_t *stone = bytes + DBKeyCodec::HeaderSize;
    for (size_t i = 0; i < stones; ++i, stone += 2) {
        if (stone[0] >= 16 || stone[1] >= 16)
            return 0;
        output[DBKeyCodec::HeaderSize + i] = char(stone[0] << 4 | stone[1]);
    }
    std::memcpy(output + DBKeyCodec::HeaderSize + stones, stone, DBKeyCodec::MaterialSize);
    return DBKeyCodec::MinEncodedSize + stones;
}

struct PageKey
{
    static constexpr size_t BlockSize = 32;
    std::array<uint8_t, BlockSize + DBKeyCodec::MaxEncodedSize> bytes;
    size_t size = 0, storedSize = 0;

    PageKey() noexcept { std::fill_n(bytes.data(), BlockSize, uint8_t(0)); }
    uint8_t *data() noexcept { return bytes.data() + BlockSize; }
    const uint8_t *data() const noexcept { return bytes.data() + BlockSize; }
    std::string_view view() const noexcept { return bytesView(data(), size); }
};

/// Rebuilds a checked entry in a separate buffer and returns its shared canonical length.
/// The suffix is in the page after PageHeaderSize bytes, including for mapped raw pages.
size_t expandKey(const PageKey &previous, size_t shared, const uint8_t *suffix,
                 size_t suffixSize, PageKey &key, const std::string &path)
{
    constexpr size_t Block = PageKey::BlockSize;
    constexpr size_t HeaderSize = DBKeyCodec::HeaderSize;
    constexpr size_t MaterialSize = DBKeyCodec::MaterialSize;
    static_assert(PageHeaderSize >= Block / 2 + MaterialSize);
    static_assert(PackedKeyMaxBoardSize <= MAX_BOARD_SIZE);
    const size_t storedSize = shared + suffixSize;
    key.storedSize = storedSize;
    uint8_t joined[HeaderSize];
    const uint8_t *header = previous.data();
    if (shared < HeaderSize) {
        if (!shared)
            header = suffix;
        else {
            std::memcpy(joined, header, shared);
            std::memcpy(joined + shared, suffix, HeaderSize - shared);
            header = joined;
        }
    }
    uint8_t *output = key.data();
    if (!packedGeometry(header[1], header[2])) {
        std::memcpy(output, previous.data(), shared);
        std::memcpy(output + shared, suffix, suffixSize);
        key.size = storedSize;
        return shared;
    }
    const size_t stones = storedSize - DBKeyCodec::MinEncodedSize;
    const bool validLength = shared >= HeaderSize
        ? storedSize == previous.storedSize
        : stones == (size_t(header[3]) << 8 | header[4]) && stones <= size_t(header[1]) * header[2];
    if (!validLength)
        fail(path, "invalid packed page key length");
    const size_t copied = shared + std::clamp(shared, HeaderSize, HeaderSize + stones) - HeaderSize;
    key.size = storedSize + stones;
    uint8_t *destination = output + key.size - MaterialSize;
    const uint8_t *source = suffix + suffixSize - MaterialSize;
    std::memcpy(destination, source, MaterialSize);
    // Work backwards so the last, partial block reads into the preceding page bytes, never
    // beyond the suffix. Restore its leading bytes from the header or shared prefix below.
    while (destination > output + std::max(copied, HeaderSize)) {
        destination -= Block;
        source -= Block / 2;
        uint8_t packed[Block / 2];
        std::memcpy(packed, source, sizeof(packed));
        for (size_t index = 0; index < Block / 2; ++index) {
            destination[2 * index] = packed[index] >> 4;
            destination[2 * index + 1] = packed[index] & 15;
        }
    }
    if (shared < HeaderSize)
        std::memcpy(output, header, HeaderSize);
    else {
        destination = output + copied;
        source = previous.data() + copied;
        do {
            destination -= Block;
            source -= Block;
            std::memcpy(destination, source, Block);
        } while (destination > output);
    }
    return copied;
}

/// Maps the exact canonical common-prefix length of key and its predecessor to the stored one.
size_t storedPrefixLength(const PageKey &key, size_t canonical) noexcept
{
    constexpr size_t HeaderSize = DBKeyCodec::HeaderSize;
    if (canonical <= HeaderSize || !packedGeometry(key.data()[1], key.data()[2]))
        return canonical;
    const size_t stones = (key.size - DBKeyCodec::MinEncodedSize) / 2;
    return canonical < HeaderSize + 2 * stones ? HeaderSize + (canonical - HeaderSize) / 2
                                               : canonical - stones;
}

EntryFields checkedFields(size_t entriesEnd, size_t start, uint32_t shared, uint32_t suffix,
                          size_t previousSize, bool restart, DBLabel label, DBValue value,
                          DBDepthBound depthbound, uint32_t textLength, const std::string &path)
{
    const size_t keyLength = size_t(shared) + suffix;
    if ((restart && shared) || shared > previousSize
        || keyLength < DBKeyCodec::MinEncodedSize || keyLength > DBKeyCodec::MaxEncodedSize
        || suffix > entriesEnd - start || textLength > MaxTextLength
        || textLength > entriesEnd - start - suffix)
        fail(path, "invalid page key prefix or record bounds");
    if (int8_t(normalizedRecordLabel(label, value, depthbound, textLength)) != int8_t(label))
        fail(path, "non-normalized complete record");
    return {label, value, depthbound, start + suffix, textLength, start + suffix + textLength,
            shared, start};
}

NO_INLINE EntryFields checkVariableEntry(const uint8_t *bytes, size_t entriesEnd, size_t offset,
                                         size_t previousSize, bool restart, const std::string &path)
{
    const uint8_t *cursor = bytes + offset;
    const uint8_t *const end = bytes + entriesEnd;
    uint32_t shared, suffix;
    if (!readVarint(cursor, end, shared) || !readVarint(cursor, end, suffix) || cursor == end)
        fail(path, "truncated or non-canonical page entry");
    const uint8_t flags = *cursor++;
    const uint8_t labelCode = flags & EntryLabelMask;
    DBLabel label;
    if (labelCode != EntryLabelExplicit)
        label = EntryLabels[labelCode];
    else {
        if (cursor == end)
            fail(path, "truncated page entry");
        label = DBLabel(int8_t(*cursor++));
        if (entryLabelCode(label) != EntryLabelExplicit)
            fail(path, "non-canonical page entry label");
    }
    const uint8_t valueMode = (flags >> EntryValueShift) & EntryValueMask;
    int value;
    if (valueMode < EntryValueMatePositive)
        value = EntryFixedValues[valueMode];
    else if (valueMode == EntryValueExplicit) {
        if (end - cursor < 2)
            fail(path, "truncated page entry");
        value = signed16(readU16(cursor));
        cursor += 2;
        if (entryValueMode(value) != EntryValueExplicit)
            fail(path, "non-canonical page entry value");
    }
    else {
        uint32_t distance;
        if (valueMode > EntryValueExplicit || !readVarint(cursor, end, distance)
            || distance >= uint32_t(EntryMateDistanceLimit))
            fail(path, "invalid or non-canonical page entry value");
        value = EntryMateValue - int(distance);
        if (valueMode == EntryValueMateNegative)
            value = -value;
    }
    DBDepthBound depthbound = 0;
    if (flags & EntryDepthboundFlag) {
        uint32_t encoded;
        if (!readVarint(cursor, end, encoded) || !encoded || encoded > 0xFFFF)
            fail(path, "invalid or non-canonical page entry depthbound");
        depthbound = signed16(uint16_t((encoded >> 1) ^ (0 - (encoded & 1))));
    }
    uint32_t textLength = 0;
    if ((flags & EntryTextFlag) && (!readVarint(cursor, end, textLength) || !textLength))
        fail(path, "invalid or non-canonical page entry text length");
    return checkedFields(entriesEnd, size_t(cursor - bytes), shared, suffix, previousSize,
                         restart, label, DBValue(value), depthbound, textLength, path);
}

struct CompactHeader
{
    DBValue baseValue;
    int8_t distanceScale;
    DBLabel label;
};

constexpr auto CompactHeaders = [] {
    std::array<CompactHeader, 256> headers {};
    for (unsigned mode = 0; mode <= EntryValueMateNegative; ++mode) {
        CompactHeader layout {};
        if (mode < EntryValueMatePositive)
            layout.baseValue = EntryFixedValues[mode];
        else {
            layout.distanceScale = mode == EntryValueMatePositive ? -1 : 1;
            layout.baseValue = DBValue(-layout.distanceScale * EntryMateValue);
        }
        for (unsigned label = 1; label < EntryLabels.size(); ++label) {
            const auto flags = EntryDepthboundFlag | (mode << EntryValueShift) | label;
            layout.label = EntryLabels[label];
            headers[flags] = layout;
        }
    }
    return headers;
}();

/// Bounds-checks one entry. Its stored key is the first shared stored bytes of the previous
/// key followed by the bytes [suffixOffset, textOffset).
EntryFields checkEntry(const uint8_t *bytes, size_t entriesEnd, size_t offset,
                       size_t previousSize, bool restart, const std::string &path)
{
    if (offset > entriesEnd)
        fail(path, "truncated page entry");
    // Short lengths, a fixed or one-byte mate value, and a one- or two-byte depthbound.
    // Other flag combinations have a zero label in the table and use the general parser.
    if (entriesEnd - offset >= 6) {
        const uint8_t *header = bytes + offset;
        const CompactHeader layout = CompactHeaders[header[2]];
        const bool mate = layout.distanceScale != 0;
        const unsigned first = header[3 + mate], second = header[4 + mate];
        if (int8_t(layout.label) && (header[0] | header[1]) < 128
            && (!mate || header[3] < 128) && first && (first < 128 || second - 1 < 127)) {
            const unsigned encoded = (first & 127) | ((first >> 7) * second << 7);
            const auto depthbound = DBDepthBound(int(encoded >> 1) ^ -int(encoded & 1));
            const auto value = DBValue(layout.baseValue + layout.distanceScale * header[3]);
            return checkedFields(entriesEnd, offset + 4 + mate + (first >> 7), header[0],
                                 header[1], previousSize, restart, layout.label, value,
                                 depthbound, 0, path);
        }
    }
    return checkVariableEntry(bytes, entriesEnd, offset, previousSize, restart, path);
}

/// Decodes one entry after its canonical predecessor and rebuilds its canonical key.
EntryFields decodeEntry(const uint8_t *bytes, size_t entriesEnd, size_t offset,
                        const PageKey &previous, bool restart, PageKey &key,
                        const std::string &path)
{
    if (offset < PageHeaderSize)
        fail(path, "entry precedes page payload");
    EntryFields entry =
        checkEntry(bytes, entriesEnd, offset, previous.storedSize, restart, path);
    entry.copied = expandKey(previous, entry.shared, bytes + entry.suffixOffset,
                             entry.textOffset - entry.suffixOffset, key, path);
    return entry;
}

DBArenaEntry borrowedEntry(std::string_view encoded, const EntryFields &entry,
                           const uint8_t *bytes, DBRecordMask mask,
                           const std::string &path)
{
    DBKeyView key;
    if (!DBKeyCodec::decodeView(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(), key))
        fail(path, "invalid key in page");
    return {key.rule, key.boardWidth, key.boardHeight, key.sideToMove,
            key.numBlackStones, key.numWhiteStones, key.stones,
            mask & RECORD_MASK_LABEL ? entry.label : LABEL_NULL,
            mask & RECORD_MASK_VALUE ? entry.value : DBValue(0),
            mask & RECORD_MASK_DEPTHBOUND ? entry.depthbound : DBDepthBound(0),
            mask & RECORD_MASK_TEXT ? reinterpret_cast<const char *>(bytes + entry.textOffset) : nullptr,
            mask & RECORD_MASK_TEXT ? entry.textLength : 0};
}

void copyRecord(const DBArenaEntry &entry, DBRecord &record, DBRecordMask mask)
{
    // Prepare the only allocation before changing any caller-owned fields.
    std::string text;
    if ((mask & RECORD_MASK_TEXT) && entry.textLen)
        text.assign(entry.text, entry.textLen);
    if (mask & RECORD_MASK_LABEL)
        record.label = entry.label;
    if (mask & RECORD_MASK_VALUE)
        record.value = entry.value;
    if (mask & RECORD_MASK_DEPTHBOUND)
        record.depthbound = entry.depthbound;
    if (mask & RECORD_MASK_TEXT)
        record.text.swap(text);
}

}  // namespace

namespace Database {

class NativeRunWriter::Impl
{
public:
    struct PageDescriptor
    {
        uint64_t offset;
        uint32_t length;
        uint32_t entryCount;
        uint32_t crc;
        std::string firstKey;
    };
    /// One ordered encoding slot. Buffers keep their constructed capacity.
    struct PageJob
    {
        std::vector<uint8_t> raw, compressed;
        std::string firstKey;
        uint32_t decodedLength = 0, entryCount = 0, restartCount = 0, crc = 0;
        bool oversized = false, copied = false, packed = false, ready = false;
        std::exception_ptr failure;
    };
    enum class State { Active, Finished, Failed };
    std::filesystem::path path;
    NativeRunMetadata metadata;
    uint32_t pageSize;
    NativePageCompression compression;
    std::ofstream output;
    State state = State::Active;
    uint64_t offset = 0, entries = 0, pages = 0, segmentWork = 0;
    uint64_t directoryCharge = DirectoryHeaderSize + DirectoryFooterSize;
    std::vector<PageDescriptor> directory;
    std::vector<uint8_t> pageEntries;
    std::vector<uint32_t> restarts;
    std::string firstKey, previousKey, previousStored, globalFirst, globalPrevious;
    uint32_t pageEntriesCount = 0, pageWork = 0;
    std::vector<PageJob> jobs;
    // Worker index -> HC state, allocated on first use; index 0 also serves inline encoding.
    std::vector<std::unique_ptr<LZ4_streamHC_t>> states;
    // Issued jobs retire in sequence; slot = sequence % jobs.size().
    uint64_t issued = 0, retired = 0;
    size_t maxWorkers = 0;
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    std::mutex mutex;
    std::condition_variable work, done;
    // Ring of issued slots awaiting a worker; copied pages never enter it.
    std::vector<size_t> queued;
    size_t queueHead = 0, queueSize = 0, idle = 0;
    bool stopping = false, producerWaiting = false;
    // Started on demand, so sparse rewrites usually run a single worker.
    std::vector<std::thread> workers;
#endif

    Impl(const std::filesystem::path &path, NativeRunMetadata metadata,
         uint32_t pageSize, NativePageCompression compression, size_t compressionWorkers)
        : path(path), metadata(metadata), pageSize(pageSize), compression(compression)
    {
        if (!metadata.segmentId || !isSupportedPageSize(pageSize)
            || (compression != NativePageCompression::None && compression != NativePageCompression::LZ4
                && compression != NativePageCompression::LZ4HC3))
            fail(path, "invalid writer identity or page options");
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        if (compression == NativePageCompression::None)
            compressionWorkers = 0;
#else
        compressionWorkers = 0;
#endif
        compressionWorkers = std::min(compressionWorkers, MaxCompressionWorkers);
        jobs.resize(compressionWorkers ? 2 * compressionWorkers : 1);
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        if (compressionWorkers) {
            queued.resize(jobs.size());
            workers.reserve(compressionWorkers);
        }
#endif
        for (PageJob &job : jobs) {
            job.raw.reserve(MaxOversizedPageSize);
            if (compression != NativePageCompression::None)
                job.compressed.reserve(MaxCompressedPageBytes);
        }
        if (compression == NativePageCompression::LZ4HC3)
            states.resize(std::max(compressionWorkers, size_t(1)));
        if (std::filesystem::exists(path))
            fail(path, "immutable segment path already exists");
        output.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
        if (!output)
            fail(path, "unable to create output");
        std::array<uint8_t, SuperblockSize> placeholder {};
        write(placeholder.data(), placeholder.size());
        maxWorkers = compressionWorkers;
    }

    ~Impl() { stopWorkers(); }

    void stopWorkers() noexcept
    {
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        work.notify_all();
        for (std::thread &worker : workers)
            worker.join();
        workers.clear();
#endif
    }

    bool background() const noexcept
    {
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        return !workers.empty();
#else
        return false;
#endif
    }

#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    /// Start one more worker; a failure caps the pool at the workers already running.
    void startWorker() noexcept
    {
        try {
            const size_t index = workers.size();
            workers.emplace_back([this, index] { compressLoop(index); });
        }
        catch (...) {
            maxWorkers = workers.size();
        }
    }

    void compressLoop(size_t worker)
    {
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            while (!stopping && !queueSize) {
                ++idle;
                work.wait(lock);
                --idle;
            }
            if (stopping)
                return;
            PageJob &job = jobs[queued[queueHead]];
            queueHead = (queueHead + 1) % queued.size();
            --queueSize;
            lock.unlock();
            try {
                encode(job, worker);
            }
            catch (...) {
                job.failure = std::current_exception();
            }
            lock.lock();
            job.ready = true;
            if (producerWaiting)
                done.notify_one();
        }
    }
#endif

    /// Compress, frame and checksum one issued raw page. Touches only the job and its state.
    void encode(PageJob &job, size_t worker)
    {
        uint16_t codec = 0;
        if (compression != NativePageCompression::None) {
            const int inputSize = int(job.decodedLength - PageHeaderSize);
            job.compressed.resize(PageHeaderSize + size_t(LZ4_compressBound(inputSize)));
            const char *source = reinterpret_cast<const char *>(job.raw.data() + PageHeaderSize);
            char *destination = reinterpret_cast<char *>(job.compressed.data() + PageHeaderSize);
            const int capacity = int(job.compressed.size() - PageHeaderSize);
            int size;
            if (compression == NativePageCompression::LZ4HC3) {
                std::unique_ptr<LZ4_streamHC_t> &state = states[worker];
                if (!state) {
                    state.reset(new LZ4_streamHC_t);
                    LZ4_initStreamHC(state.get(), sizeof(LZ4_streamHC_t));
                }
                size = LZ4_compress_HC_extStateHC_fastReset(state.get(), source, destination,
                                                            inputSize, capacity, 3);
            }
            else
                size = LZ4_compress_default(source, destination, inputSize, capacity);
            if (size > 0 && size < inputSize) {
                job.compressed.resize(PageHeaderSize + size_t(size));
                codec = 1;
            }
        }
        job.packed = codec;
        std::vector<uint8_t> &stored = codec ? job.compressed : job.raw;
        std::fill_n(stored.begin(), PageHeaderSize, uint8_t(0));
        writeU32(stored.data(), PageMagic);
        writeU16(stored.data() + 4, PageHeaderSize);
        writeU16(stored.data() + 6, job.oversized ? PageFlagOversized : 0);
        writeU32(stored.data() + 8, uint32_t(stored.size()));
        writeU32(stored.data() + 12, job.decodedLength);
        writeU32(stored.data() + 16, job.entryCount);
        writeU16(stored.data() + 20, RestartInterval);
        writeU16(stored.data() + 22, codec);
        writeU32(stored.data() + 24, job.restartCount);
        writeU32(stored.data() + 28, PageHeaderSize);
        writeU32(stored.data() + 32, job.decodedLength - 4 * job.restartCount);
        job.crc = crc32cWithZeroedRange(stored.data(), stored.size(), PageChecksumOffset, 4);
        writeU32(stored.data() + PageChecksumOffset, job.crc);
    }

    /// A free slot, after retiring the oldest issued page when the window is full.
    PageJob &acquireJob()
    {
        while (issued - retired == jobs.size())
            retire(true);
        return jobs[issued % jobs.size()];
    }

    void submit(PageJob &job)
    {
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        if (!job.copied && workers.size() < maxWorkers) {
            bool start;
            {
                std::lock_guard<std::mutex> lock(mutex);
                start = idle <= queueSize;
            }
            if (start)
                startWorker();
        }
#endif
        if (!background()) {
            if (!job.copied)
                encode(job, 0);
            ++issued;
            retire(false);
            return;
        }
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
        bool wake = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            job.ready = job.copied;
            if (!job.copied) {
                queued[(queueHead + queueSize++) % queued.size()] = size_t(issued % jobs.size());
                wake = idle;
            }
            ++issued;
        }
        if (wake)
            work.notify_one();
        retire(false);
#endif
    }

    /// Write encoded pages in issue order, optionally waiting for the oldest one.
    void retire([[maybe_unused]] bool wait)
    {
        while (retired != issued) {
            PageJob &job = jobs[retired % jobs.size()];
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
            if (background() && !job.copied) {
                std::unique_lock<std::mutex> lock(mutex);
                if (!job.ready) {
                    if (!wait)
                        return;
                    producerWaiting = true;
                    done.wait(lock, [&] { return job.ready; });
                    producerWaiting = false;
                }
            }
            wait = false;
#endif
            if (job.failure)
                std::rethrow_exception(job.failure);
            const std::vector<uint8_t> &stored = job.packed ? job.compressed : job.raw;
            PageDescriptor descriptor {offset, uint32_t(stored.size()), job.entryCount, job.crc,
                                       std::move(job.firstKey)};
            write(stored.data(), stored.size());
            directory.push_back(std::move(descriptor));
            ++retired;
        }
    }

    void write(const uint8_t *bytes, size_t length)
    {
        uint64_t next;
        if (!checkedAdd(offset, length, next))
            fail(path, "file size overflow");
        output.write(reinterpret_cast<const char *>(bytes), static_cast<std::streamsize>(length));
        if (!output)
            fail(path, "output write failed");
        offset = next;
    }

    void flushPage()
    {
        if (!pageEntriesCount)
            return;
        const size_t decodedLength = PageHeaderSize + pageEntries.size() + 4 * restarts.size();
        const size_t charge =
            std::max(decodedLength, PageHeaderSize + size_t(pageWork) + 4 * restarts.size());
        const bool oversized = charge > pageSize;
        if ((oversized && pageEntriesCount != 1) || charge > MaxOversizedPageSize)
            fail(path, "decoded page exceeds its limit");
        uint64_t nextCharge, nextWork;
        if (!checkedAdd(directoryCharge, DirectoryEntryHeaderSize + firstKey.size(), nextCharge)
            || nextCharge > MaxDirectorySize)
            fail(path, "segment page directory exceeds its bounded capacity");
        if (pages == std::numeric_limits<uint64_t>::max()
            || !checkedAdd(segmentWork, PageHeaderSize + pageWork + 4 * restarts.size(), nextWork))
            fail(path, "page or work-byte count overflow");
        PageJob &job = acquireJob();
        job.raw.resize(decodedLength);
        std::copy(pageEntries.begin(), pageEntries.end(), job.raw.begin() + PageHeaderSize);
        const size_t restartOffset = PageHeaderSize + pageEntries.size();
        for (size_t i = 0; i < restarts.size(); ++i)
            writeU32(job.raw.data() + restartOffset + 4 * i, restarts[i]);
        job.decodedLength = uint32_t(decodedLength);
        job.entryCount = pageEntriesCount;
        job.restartCount = uint32_t(restarts.size());
        job.oversized = oversized;
        job.copied = false;
        job.firstKey = std::move(firstKey);
        submit(job);
        directoryCharge = nextCharge;
        segmentWork = nextWork;
        ++pages;
        pageEntries.clear();
        restarts.clear();
        firstKey.clear();
        previousKey.clear();
        previousStored.clear();
        pageEntriesCount = 0;
        pageWork = 0;
    }

    static size_t commonPrefix(std::string_view lhs, std::string_view rhs) noexcept
    {
        const size_t limit = std::min(lhs.size(), rhs.size());
        size_t shared = 0;
        while (shared < limit && lhs[shared] == rhs[shared])
            ++shared;
        return shared;
    }

    void add(std::string_view key, DBLabel label, DBValue value,
             DBDepthBound depthbound, std::string_view text)
    {
        if (state != State::Active)
            fail(path, "attempted append to a closed or failed writer");
        try {
            if (!DBKeyCodec::validate(key) || text.size() > MaxTextLength)
                fail(path, "invalid key or record text exceeds 65,530 bytes");
            if (!globalPrevious.empty() && DBKeyCodec::compare(globalPrevious, key) >= 0)
                fail(path, "input keys are duplicate or out of order");
            label = normalizedRecordLabel(label, value, depthbound, text.size());
            std::array<char, DBKeyCodec::MaxEncodedSize> storedBytes;
            const std::string_view stored(storedBytes.data(), storeKey(key, storedBytes.data()));
            if (stored.empty())
                fail(path, "unable to store native database key");
            while (true) {
                const bool restart = pageEntriesCount % RestartInterval == 0;
                const size_t shared = restart ? 0 : commonPrefix(previousStored, stored);
                const size_t suffix = stored.size() - shared;
                std::array<uint8_t, PageEntryMaxHeaderSize> header;
                const size_t headerSize = encodeEntryHeader(header.data(), shared, suffix, label,
                                                            value, depthbound, text.size());
                const size_t entrySize = headerSize + suffix + text.size();
                const size_t entryWork = PageWorkEntryHeaderSize + key.size()
                                         - (restart ? 0 : commonPrefix(previousKey, key))
                                         + text.size();
                const size_t restartBytes = 4 * (restarts.size() + (restart ? 1 : 0));
                const size_t charge =
                    std::max(pageEntries.size() + entrySize, size_t(pageWork) + entryWork)
                    + PageHeaderSize + restartBytes;
                if (pageEntriesCount && charge > pageSize) {
                    flushPage();
                    continue;
                }
                if (charge > MaxOversizedPageSize)
                    fail(path, "record exceeds bounded oversized page capacity");
                const size_t oldSize = pageEntries.size();
                pageEntries.resize(oldSize + entrySize);
                uint8_t *destination = pageEntries.data() + oldSize;
                std::memcpy(destination, header.data(), headerSize);
                std::memcpy(destination + headerSize, stored.data() + shared, suffix);
                if (!text.empty())
                    std::memcpy(destination + headerSize + suffix, text.data(), text.size());
                if (restart)
                    restarts.push_back(uint32_t(PageHeaderSize + oldSize));
                if (!pageEntriesCount)
                    firstKey.assign(key);
                previousKey.assign(key);
                previousStored.assign(stored);
                pageWork += uint32_t(entryWork);
                ++pageEntriesCount;
                if (charge > pageSize)
                    flushPage();
                break;
            }
            if (!entries)
                globalFirst.assign(key);
            globalPrevious.assign(key);
            if (entries == std::numeric_limits<uint64_t>::max())
                fail(path, "entry count overflow");
            ++entries;
        }
        catch (...) {
            state = State::Failed;
            throw;
        }
    }

    void appendVerifiedPage(const NativeVerifiedPageView &page)
    {
        if (state != State::Active)
            fail(path, "attempted append to a closed or failed writer");
        try {
            if (!page.data() || page.size() <= PageHeaderSize
                || page.size() >= page.decodedBytes() || page.decodedBytes() > pageSize
                || page.workBytes() > pageSize
                || page.pageSize() != pageSize || !page.entryCount()
                || compression == NativePageCompression::None
                || !DBKeyCodec::validate(page.firstKey()) || !DBKeyCodec::validate(page.lastKey()))
                fail(path, "incompatible verified page");
            const uint8_t *bytes = page.data();
            const int order = DBKeyCodec::compare(page.firstKey(), page.lastKey());
            if (readU32(bytes) != PageMagic || readU16(bytes + 4) != PageHeaderSize
                || readU16(bytes + 6) || readU16(bytes + 22) != 1
                || readU32(bytes + 8) != page.size()
                || readU32(bytes + 12) != page.decodedBytes()
                || readU32(bytes + 16) != page.entryCount()
                || readU32(bytes + PageChecksumOffset) != page.checksum()
                || (page.entryCount() == 1 ? order != 0 : order >= 0))
                fail(path, "verified page metadata mismatch");
            flushPage();
            if (!globalPrevious.empty()
                && DBKeyCodec::compare(globalPrevious, page.firstKey()) >= 0)
                fail(path, "copied page keys are duplicate or out of order");
            uint64_t nextCharge, nextEntries, nextWork;
            if (!checkedAdd(directoryCharge, DirectoryEntryHeaderSize + page.firstKey().size(),
                            nextCharge) || nextCharge > MaxDirectorySize
                || pages == std::numeric_limits<uint64_t>::max()
                || !checkedAdd(entries, page.entryCount(), nextEntries)
                || !checkedAdd(segmentWork, page.workBytes(), nextWork))
                fail(path, "copied page exceeds segment count or directory limits");
            if (!entries)
                globalFirst.assign(page.firstKey());
            globalPrevious.assign(page.lastKey());
            retire(false);
            if (retired == issued) {
                PageDescriptor descriptor {offset, uint32_t(page.size()), page.entryCount(),
                                           page.checksum(), std::string(page.firstKey())};
                write(page.data(), page.size());
                directory.push_back(std::move(descriptor));
            }
            else {
                PageJob &job = acquireJob();
                job.compressed.assign(page.data(), page.data() + page.size());
                job.entryCount = page.entryCount();
                job.crc = page.checksum();
                job.copied = job.packed = true;
                job.firstKey.assign(page.firstKey());
                submit(job);
            }
            directoryCharge = nextCharge;
            entries = nextEntries;
            segmentWork = nextWork;
            ++pages;
        }
        catch (...) {
            state = State::Failed;
            throw;
        }
    }

    void finish()
    {
        if (state == State::Finished)
            return;
        if (state != State::Active)
            fail(path, "cannot finish a failed writer");
        try {
            flushPage();
            while (retired != issued)
                retire(true);
            stopWorkers();
            std::vector<uint8_t> bytes(size_t(directoryCharge), 0);
            writeU32(bytes.data(), DirectoryMagic);
            writeU16(bytes.data() + 4, VersionMajor);
            writeU16(bytes.data() + 6, VersionMinor);
            writeU32(bytes.data() + 8, DirectoryHeaderSize);
            writeU64(bytes.data() + 16, pages);
            writeU64(bytes.data() + 24, entries);
            writeU64(bytes.data() + 32, bytes.size());
            size_t cursor = DirectoryHeaderSize;
            for (const PageDescriptor &page : directory) {
                const uint32_t length = uint32_t(DirectoryEntryHeaderSize + page.firstKey.size());
                writeU32(bytes.data() + cursor, length);
                writeU16(bytes.data() + cursor + 4, uint16_t(page.firstKey.size()));
                writeU64(bytes.data() + cursor + 8, page.offset);
                writeU32(bytes.data() + cursor + 16, page.length);
                writeU32(bytes.data() + cursor + 20, page.entryCount);
                writeU32(bytes.data() + cursor + 24, page.crc);
                std::memcpy(bytes.data() + cursor + DirectoryEntryHeaderSize,
                            page.firstKey.data(), page.firstKey.size());
                cursor += length;
            }
            writeU32(bytes.data() + cursor, DirectoryEndMagic);
            const uint32_t crc = crc32cWithZeroedRange(bytes.data(), bytes.size(), cursor + 4, 4);
            writeU32(bytes.data() + cursor + 4, crc);
            const uint64_t directoryOffset = offset;
            write(bytes.data(), bytes.size());
            uint64_t finalSize;
            if (!checkedAdd(offset, FooterSize, finalSize))
                fail(path, "final file size overflow");
            const DiskMetadata disk {metadata, pageSize, entries, pages,
                                     directoryOffset - SuperblockSize, directoryOffset,
                                     uint64_t(bytes.size()), crc, finalSize,
                                     globalFirst, globalPrevious};
            std::array<uint8_t, SuperblockSize> header, footer;
            encodeMetadata(header, SuperblockMagic, disk);
            encodeMetadata(footer, FooterMagic, disk);
            write(footer.data(), footer.size());
            output.seekp(0, std::ios::beg);
            output.write(reinterpret_cast<const char *>(header.data()), header.size());
            output.flush();
            if (!output)
                fail(path, "unable to finalize segment header");
            output.close();
            if (output.fail())
                fail(path, "unable to close segment");
            state = State::Finished;
        }
        catch (...) {
            state = State::Failed;
            throw;
        }
    }
};

NativeRunWriter::NativeRunWriter(const std::filesystem::path &path, NativeRunMetadata metadata,
                                 uint32_t pageSize, NativePageCompression compression,
                                 size_t compressionWorkers)
    : impl(std::make_unique<Impl>(path, metadata, pageSize, compression, compressionWorkers)) {}
NativeRunWriter::~NativeRunWriter() = default;
uint64_t NativeRunWriter::compressionWorkerBytes(size_t workers) noexcept
{
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    // Two queued slots at full oversized capacity with an extremum key, one HC state and thread.
    constexpr uint64_t SlotBytes = sizeof(Impl::PageJob) + MaxOversizedPageSize
                                   + MaxCompressedPageBytes + DBKeyCodec::MaxEncodedSize
                                   + sizeof(size_t) + 64;
    constexpr uint64_t WorkerBytes = 2 * SlotBytes + sizeof(LZ4_streamHC_t)
                                     + sizeof(std::unique_ptr<LZ4_streamHC_t>)
                                     + sizeof(std::thread) + 64;
    return uint64_t(std::min(workers, MaxCompressionWorkers)) * WorkerBytes;
#else
    (void)workers;
    return 0;
#endif
}
size_t NativeRunWriter::compressionWorkers(size_t threads, uint64_t availableBytes) noexcept
{
#if defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    size_t workers = std::min(threads ? threads - 1 : 0, MaxCompressionWorkers);
    while (workers && compressionWorkerBytes(workers) > availableBytes)
        --workers;
    return workers;
#else
    (void)threads;
    (void)availableBytes;
    return 0;
#endif
}
void NativeRunWriter::add(const DBKey &key, const DBRecord &record) { add(keyView(key), record); }
void NativeRunWriter::add(const DBKeyView &key, const DBRecord &record)
{
    if (impl->state != Impl::State::Active)
        fail(impl->path, "attempted append to a closed or failed writer");
    try {
        const std::string encoded = encodeKey(key);
        addEncoded(encoded, record.label, record.value, record.depthbound, record.text);
    }
    catch (...) {
        impl->state = Impl::State::Failed;
        throw;
    }
}
void NativeRunWriter::addEncoded(std::string_view key, DBLabel label, DBValue value,
                                 DBDepthBound depthbound, std::string_view text)
{
    impl->add(key, label, value, depthbound, text);
}
void NativeRunWriter::appendVerifiedPage(const NativeVerifiedPageView &page)
{
    impl->appendVerifiedPage(page);
}
void NativeRunWriter::finish() { impl->finish(); }
uint64_t NativeRunWriter::entryCount() const noexcept { return impl->entries; }
uint64_t NativeRunWriter::pageCount() const noexcept { return impl->pages; }
uint64_t NativeRunWriter::workBytes() const noexcept
{
    return impl->segmentWork + (impl->pageEntriesCount
                                    ? PageHeaderSize + impl->pageWork + 4 * impl->restarts.size()
                                    : 0);
}
uint64_t NativeRunWriter::fileBytes() const noexcept { return impl->offset; }
bool NativeRunWriter::finished() const noexcept { return impl->state == Impl::State::Finished; }

class NativeRunReader::OpenedFile::State
{
public:
    std::string path;
    RandomAccessFile file;
    DiskMetadata disk;

    explicit State(const std::filesystem::path &filePath)
        : path(filePath.u8string()), file(filePath, RandomAccessFile::Mode::Buffered),
          disk(readMetadata(file, filePath)) {}
};

class NativeRunReader::Impl
{
public:
    struct PageInfo
    {
        uint64_t offset;
        uint32_t length;
        uint32_t entryCount;
        uint32_t crc;
        size_t keyOffset;
        uint16_t keySize;
    };
    struct Page
    {
        std::vector<uint8_t> storage;
        std::vector<uint8_t> stored;
        std::string lastKey;
        const uint8_t *mappedBytes = nullptr;
        uint32_t entryCount = 0;
        uint32_t restartOffset = 0;
        uint32_t restartCount = 0;
        /// Set by entry verification.
        uint32_t workBytes = 0;
        bool oversized = false;
        const uint8_t *data() const noexcept
        {
            return mappedBytes ? mappedBytes : storage.data();
        }
    };
    struct CacheEntry
    {
        size_t index = 0;
        std::shared_ptr<const Page> page;
    };
    struct Permit
    {
        Impl &owner;
        explicit Permit(Impl &owner) : owner(owner)
        {
            std::unique_lock<std::mutex> lock(owner.operationMutex);
            if (owner.operations == OperationSlots) {
                ++owner.operationWaiters;
                owner.operationChanged.wait(lock, [&] { return owner.operations < OperationSlots; });
                --owner.operationWaiters;
            }
            ++owner.operations;
        }
        ~Permit()
        {
            std::lock_guard<std::mutex> lock(owner.operationMutex);
            --owner.operations;
            if (owner.operationWaiters)
                owner.operationChanged.notify_one();
        }
        Permit(const Permit &) = delete;
        Permit &operator=(const Permit &) = delete;
    };

    std::string path;
    RandomAccessFile file;
    DiskMetadata disk;
    std::vector<uint8_t> directory;
    std::vector<PageInfo> pages;
    std::unique_ptr<std::atomic<bool>[]> verified;
    mutable std::mutex cacheMutex, operationMutex;
    mutable std::condition_variable operationChanged;
    DecodedCacheOptions cacheOptions;
    mutable std::array<CacheEntry, CacheSlots> cache;
    mutable size_t cacheNext = 0, operations = 0, operationWaiters = 0;
    mutable std::vector<uint32_t> pageToSlot;
    mutable std::vector<CacheEntry> expandedCache;
    mutable size_t expandedHead = 0, expandedCount = 0, expandedBytes = 0;

    Impl(const std::filesystem::path &filePath, RandomAccessFile::Mode mode,
         DecodedCacheOptions cacheOptions)
        : path(filePath.u8string()), file(filePath, mode), disk(readMetadata(file, filePath)),
          cacheOptions(cacheOptions)
    {
        initializeDirectory();
    }

    Impl(OpenedFile::State &opened, RandomAccessFile::Mode mode,
         DecodedCacheOptions cacheOptions)
        : path(std::move(opened.path)), file(std::move(opened.file)), disk(std::move(opened.disk)),
          cacheOptions(cacheOptions)
    {
        if (mode == RandomAccessFile::Mode::PreferMapping)
            file.tryMap();
        initializeDirectory();
    }

    void initializeDirectory()
    {
        if (!validCacheOptions(cacheOptions))
            fail(path, "invalid decoded reader cache limit");
        directory.resize(size_t(disk.directorySize));
        file.readExactBuffered(disk.directoryOffset, directory.data(), directory.size());
        const size_t end = directory.size() - DirectoryFooterSize;
        const uint32_t checksum = readU32(directory.data() + end + 4);
        if (readU32(directory.data()) != DirectoryMagic
            || readU16(directory.data() + 4) != VersionMajor
            || readU16(directory.data() + 6) != VersionMinor
            || readU32(directory.data() + 8) != DirectoryHeaderSize
            || readU32(directory.data() + 12) != 0
            || readU64(directory.data() + 16) != disk.pageCount
            || readU64(directory.data() + 24) != disk.entryCount
            || readU64(directory.data() + 32) != disk.directorySize
            || readU32(directory.data() + end) != DirectoryEndMagic
            || checksum != disk.directoryCRC
            || checksum != crc32cWithZeroedRange(directory.data(), directory.size(), end + 4, 4))
            fail(path, "invalid page directory header, footer or checksum");
        if (disk.pageCount > (end - DirectoryHeaderSize)
                                     / (DirectoryEntryHeaderSize + DBKeyCodec::MinEncodedSize))
            fail(path, "page count exceeds directory bounds");
        pages.reserve(size_t(disk.pageCount));
        size_t cursor = DirectoryHeaderSize;
        uint64_t nextOffset = SuperblockSize, entrySum = 0;
        std::string_view previous;
        for (uint64_t index = 0; index < disk.pageCount; ++index) {
            if (cursor > end || DirectoryEntryHeaderSize > end - cursor)
                fail(path, "truncated page directory entry");
            const uint8_t *row = directory.data() + cursor;
            const uint32_t rowSize = readU32(row);
            const uint16_t keySize = readU16(row + 4);
            if (rowSize != DirectoryEntryHeaderSize + uint32_t(keySize)
                || rowSize > end - cursor || readU16(row + 6) || readU32(row + 28)
                || keySize < DBKeyCodec::MinEncodedSize || keySize > DBKeyCodec::MaxEncodedSize)
                fail(path, "invalid directory entry fields");
            PageInfo page {readU64(row + 8), readU32(row + 16), readU32(row + 20),
                           readU32(row + 24), cursor + DirectoryEntryHeaderSize, keySize};
            const std::string_view first = bytesView(row + DirectoryEntryHeaderSize, keySize);
            if (!page.entryCount || page.offset != nextOffset
                || page.length <= PageHeaderSize
                || page.length > MaxOversizedPageSize
                || !checkedAdd(page.offset, page.length, nextOffset)
                || nextOffset > disk.directoryOffset
                || !checkedAdd(entrySum, page.entryCount, entrySum)
                || !DBKeyCodec::validate(first)
                || (index == 0 && first != disk.firstKey)
                || DBKeyCodec::compare(first, disk.lastKey) > 0
                || (!previous.empty() && DBKeyCodec::compare(previous, first) >= 0))
                fail(path, "invalid page bounds, count or first-key order");
            pages.push_back(page);
            previous = first;
            cursor += rowSize;
        }
        if (cursor != end || nextOffset != disk.directoryOffset || entrySum != disk.entryCount)
            fail(path, "directory totals do not match the segment");
        verified = std::make_unique<std::atomic<bool>[]>(pages.size());
        for (size_t i = 0; i < pages.size(); ++i)
            verified[i].store(false, std::memory_order_relaxed);
        if (cacheOptions.maxDecodedBytes) {
            pageToSlot.assign(pages.size(), NoCacheSlot);
            expandedCache.resize(std::min(pages.size(),
                                           cacheOptions.maxDecodedBytes / disk.pageSize));
        }
    }

    std::string_view firstKey(size_t index) const noexcept
    {
        return bytesView(directory.data() + pages[index].keyOffset, pages[index].keySize);
    }

    size_t findPage(std::string_view key) const noexcept
    {
        size_t low = 0, high = pages.size();
        while (low < high) {
            const size_t middle = low + (high - low) / 2;
            if (DBKeyCodec::compare(firstKey(middle), key) <= 0)
                low = middle + 1;
            else
                high = middle;
        }
        return low ? low - 1 : 0;
    }

    void verifyEntries(size_t index, Page &page, std::string *lastKey = nullptr) const
    {
        const uint8_t *bytes = page.data();
        size_t offset = PageHeaderSize;
        uint64_t work = PageHeaderSize + 4 * uint64_t(page.restartCount);
        PageKey buffers[2];
        PageKey *previous = &buffers[0], *key = &buffers[1];
        for (uint32_t entryIndex = 0; entryIndex < page.entryCount; ++entryIndex) {
            const bool restart = entryIndex % RestartInterval == 0;
            if (restart
                && readU32(bytes + page.restartOffset + 4 * size_t(entryIndex / RestartInterval))
                       != offset)
                fail(path, "restart table does not point to its exact entry");
            const EntryFields entry = decodeEntry(bytes, page.restartOffset, offset, *previous,
                                                  restart, *key, path);
            // decodeEntry copied this prefix from the fully validated previous key.
            const size_t copied = entry.copied;
            if (!DBKeyCodec::validateWithTrustedPrefix(key->view(), copied)
                || (entryIndex == 0 && key->view() != firstKey(index)))
                fail(path, "invalid, duplicate or unordered page key");
            size_t shared = copied;
            if (entryIndex) {
                const size_t limit = std::min(previous->size, key->size);
                while (shared < limit && previous->data()[shared] == key->data()[shared])
                    ++shared;
                if (shared == limit ? previous->size >= key->size
                                    : previous->data()[shared] >= key->data()[shared])
                    fail(path, "invalid, duplicate or unordered page key");
                if (!restart && entry.shared != storedPrefixLength(*key, shared))
                    fail(path, "non-canonical page key prefix");
            }
            work += PageWorkEntryHeaderSize + key->size - (restart ? 0 : shared) + entry.textLength;
            std::swap(previous, key);
            offset = entry.nextOffset;
        }
        if (offset != page.restartOffset
            || (index + 1 < pages.size()
                && DBKeyCodec::compare(previous->view(), firstKey(index + 1)) >= 0)
            || (index + 1 == pages.size() && previous->view() != disk.lastKey)
            || (work > disk.pageSize) != page.oversized)
            fail(path, "page end or cross-page key order mismatch");
        page.workBytes = uint32_t(work);
        verified[index].store(true, std::memory_order_release);
        if (lastKey)
            lastKey->assign(previous->view());
    }

    // Both cache helpers require cacheMutex; hits preserve FIFO order.
    std::shared_ptr<const Page> cachedPage(size_t index) const
    {
        if (cacheOptions.maxDecodedBytes) {
            const uint32_t slot = pageToSlot[index];
            if (slot != NoCacheSlot)
                return expandedCache[slot].page;
            return {};
        }
        for (const CacheEntry &entry : cache)
            if (entry.page && entry.index == index)
                return entry.page;
        return {};
    }

    std::shared_ptr<const Page> retainPage(size_t index,
                                         std::shared_ptr<const Page> page) const
    {
        if (auto existing = cachedPage(index))
            return existing;
        if (!cacheOptions.maxDecodedBytes) {
            cache[cacheNext] = {index, page};
            cacheNext = (cacheNext + 1) % cache.size();
            return page;
        }
        const size_t limit = cacheOptions.maxDecodedBytes;
        const size_t bytes = page->storage.capacity();
        if (expandedCache.empty() || bytes > limit)
            return page;
        while (expandedCount == expandedCache.size()
               || bytes > limit - expandedBytes) {
            auto &oldest = expandedCache[expandedHead];
            pageToSlot[oldest.index] = NoCacheSlot;
            expandedBytes -= oldest.page->storage.capacity();
            oldest.page.reset();
            expandedHead = (expandedHead + 1) % expandedCache.size();
            --expandedCount;
        }
        const size_t slot = (expandedHead + expandedCount) % expandedCache.size();
        expandedCache[slot] = {index, page};
        pageToSlot[index] = uint32_t(slot);
        expandedBytes += bytes;
        ++expandedCount;
        return page;
    }

    std::shared_ptr<const Page> loadPage(size_t index, bool streaming) const
    {
        if (index >= pages.size())
            fail(path, "page index is outside the directory");
        if (!streaming) {
            std::lock_guard<std::mutex> lock(cacheMutex);
            if (auto page = cachedPage(index))
                return page;
        }
        const PageInfo &info = pages[index];
        std::vector<uint8_t> stored;
        const uint8_t *bytes;
        if (streaming) {
            stored.resize(info.length);
            file.readExactBuffered(info.offset, stored.data(), stored.size());
            bytes = stored.data();
        }
        else
            bytes = file.view(info.offset, info.length, stored);
        const uint16_t flags = readU16(bytes + 6);
        const uint16_t codec = readU16(bytes + 22);
        const uint32_t decodedSize = readU32(bytes + 12);
        const uint32_t count = readU32(bytes + 16);
        const uint32_t restartCount = readU32(bytes + 24);
        const uint32_t restartOffset = readU32(bytes + 32);
        if (readU32(bytes) != PageMagic || readU16(bytes + 4) != PageHeaderSize
            || flags > PageFlagOversized || codec > 1 || readU32(bytes + 8) != info.length
            || decodedSize > MaxOversizedPageSize
            || decodedSize < PageHeaderSize + PageEntryMinHeaderSize + DBKeyCodec::MinEncodedSize + 4
            || count != info.entryCount || readU16(bytes + 20) != RestartInterval
            || readU32(bytes + 28) != PageHeaderSize
            || !allZero(bytes + 40, bytes + PageHeaderSize)
            || (flags == 0 && decodedSize > disk.pageSize)
            || (flags && count != 1)
            || count > (decodedSize - PageHeaderSize)
                           / (PageEntryMinHeaderSize + 1)
            || restartCount != (uint64_t(count) + RestartInterval - 1) / RestartInterval
            || restartOffset < PageHeaderSize
            || uint64_t(restartOffset) + 4 * uint64_t(restartCount) != decodedSize
            || (codec == 0 && decodedSize != info.length)
            || (codec == 1 && (info.length >= decodedSize || info.length <= PageHeaderSize)))
            fail(path, "invalid page envelope, codec or decoded bounds");
        const uint32_t checksum = readU32(bytes + PageChecksumOffset);
        const bool trustedMapping = !streaming && file.mapped() && !codec
                                    && verified[index].load(std::memory_order_acquire);
        if (checksum != info.crc
            || (!trustedMapping
                && checksum != crc32cWithZeroedRange(bytes, info.length, PageChecksumOffset, 4)))
            fail(path, "page checksum mismatch");
        auto page = std::make_shared<Page>();
        page->entryCount = count;
        page->restartOffset = restartOffset;
        page->restartCount = restartCount;
        page->oversized = flags != 0;
        if (codec) {
            // Whole-KiB capacities keep releasing many cached pages cheap. They stay within the
            // page size, and the cache charges capacity.
            if (decodedSize <= disk.pageSize)
                page->storage.reserve((size_t(decodedSize) + DecodedCapacityClass - 1)
                                      & ~(DecodedCapacityClass - 1));
            page->storage.resize(decodedSize);
            std::memcpy(page->storage.data(), bytes, PageHeaderSize);
            const int result = LZ4_decompress_safe(
                reinterpret_cast<const char *>(bytes + PageHeaderSize),
                reinterpret_cast<char *>(page->storage.data() + PageHeaderSize),
                int(info.length - PageHeaderSize), int(decodedSize - PageHeaderSize));
            if (result != int(decodedSize - PageHeaderSize))
                fail(path, "LZ4 page did not decode to its exact declared length");
        }
        else if (!streaming && file.mapped())
            page->mappedBytes = bytes;
        else
            page->storage = std::move(stored);
        const bool reusable = streaming && codec && !flags;
        if (streaming || !verified[index].load(std::memory_order_acquire))
            verifyEntries(index, *page, reusable ? &page->lastKey : nullptr);
        if (reusable)
            page->stored = std::move(stored);
        // Streaming maintenance never changes cache ownership.
        if (!streaming && codec) {
            std::lock_guard<std::mutex> lock(cacheMutex);
            return retainPage(index, std::move(page));
        }
        return page;
    }

    // Exact lookup without cursor state: the query is compared in stored key form, restart
    // keys are borrowed from the page and at most one restart interval of stored keys is
    // rebuilt into a stack buffer.
    bool find(std::string_view key, DBRecord *record, DBRecordMask mask)
    {
        if (pages.empty() || key.size() < DBKeyCodec::MinEncodedSize
            || key.size() > DBKeyCodec::MaxEncodedSize)
            return false;
        std::array<char, DBKeyCodec::MaxEncodedSize> queryBytes;
        const std::string_view query(queryBytes.data(), storeKey(key, queryBytes.data()));
        if (query.empty())
            return false;
        Permit permit(*this);
        const auto page = loadPage(findPage(key), false);
        const uint8_t *bytes = page->data();
        const auto restartOffset = [&](size_t restart) {
            return size_t(readU32(bytes + page->restartOffset + 4 * restart));
        };
        size_t low = 0, high = page->restartCount;
        while (low < high) {
            const size_t middle = low + (high - low) / 2;
            const EntryFields entry =
                checkEntry(bytes, page->restartOffset, restartOffset(middle), 0, true, path);
            const auto restartKey =
                bytesView(bytes + entry.suffixOffset, entry.textOffset - entry.suffixOffset);
            if (DBKeyCodec::compare(restartKey, query) <= 0)
                low = middle + 1;
            else
                high = middle;
        }
        const size_t restart = low ? low - 1 : 0;
        const size_t end = std::min(size_t(page->entryCount), (restart + 1) * RestartInterval);
        std::array<char, DBKeyCodec::MaxEncodedSize> stored;
        size_t storedSize = 0, offset = restartOffset(restart);
        for (size_t entryIndex = restart * RestartInterval; entryIndex < end; ++entryIndex) {
            const EntryFields entry = checkEntry(bytes, page->restartOffset, offset, storedSize,
                                                 entryIndex % RestartInterval == 0, path);
            const size_t suffix = entry.textOffset - entry.suffixOffset;
            std::memcpy(stored.data() + entry.shared, bytes + entry.suffixOffset, suffix);
            storedSize = entry.shared + suffix;
            const int order =
                DBKeyCodec::compare(std::string_view(stored.data(), storedSize), query);
            if (order > 0)
                return false;
            if (order == 0) {
                if (record && (mask & RECORD_MASK_TEXT))
                    record->text.assign(reinterpret_cast<const char *>(bytes + entry.textOffset),
                                        entry.textLength);
                if (record && (mask & RECORD_MASK_LABEL))
                    record->label = entry.label;
                if (record && (mask & RECORD_MASK_VALUE))
                    record->value = entry.value;
                if (record && (mask & RECORD_MASK_DEPTHBOUND))
                    record->depthbound = entry.depthbound;
                return true;
            }
            offset = entry.nextOffset;
        }
        return false;
    }

    static constexpr size_t AllocationAllowance = 256 * 1024;
    static constexpr size_t AllocationOverhead = 16;
    static constexpr size_t ReaderControlBytes = sizeof(NativeRunReader) + 4 * sizeof(void *);
    static constexpr size_t PageControlBytes = sizeof(Page) + 2 * sizeof(void *);

    static size_t addOwnedBytes(size_t lhs, size_t rhs) noexcept
    {
        size_t result;
        return checkedAddSize(lhs, rhs, result) ? result : std::numeric_limits<size_t>::max();
    }

    static size_t multiplyOwnedBytes(size_t lhs, size_t rhs) noexcept
    {
        uint64_t result;
        size_t bytes;
        return checkedMultiply(lhs, rhs, result) && checkedToSize(result, bytes)
                   ? bytes : std::numeric_limits<size_t>::max();
    }

    static bool validCacheOptions(DecodedCacheOptions options) noexcept
    {
        return !options.maxDecodedBytes
               || (options.maxDecodedBytes >= MinimumDecodedCacheBytes
                   && options.maxDecodedBytes <= MaximumDecodedCacheBytes);
    }

    static size_t cacheSlotBound(size_t pageCount, DecodedCacheOptions options) noexcept
    {
        return options.maxDecodedBytes
                   ? std::min(pageCount, options.maxDecodedBytes / MinimumPageSize) : CacheSlots;
    }

    size_t cacheSlotCount() const noexcept
    {
        return cacheOptions.maxDecodedBytes ? expandedCache.size() : CacheSlots;
    }

    static size_t retainedAllocationOverhead(size_t slots, DecodedCacheOptions options) noexcept
    {
        // Directory/index/flags/extrema/path, cached page allocations, and
        // Expanded's two metadata arrays retain the existing allocator margin.
        return (8 + 2 * slots + (options.maxDecodedBytes ? 2 : 0)) * AllocationOverhead;
    }

    static size_t retainedPageReserve(size_t decodedSize, size_t slots,
                                      DecodedCacheOptions options) noexcept
    {
        const size_t payload = options.maxDecodedBytes
                                   ? (slots ? options.maxDecodedBytes : 0)
                                   : multiplyOwnedBytes(slots, decodedSize);
        return addOwnedBytes(payload, multiplyOwnedBytes(slots, PageControlBytes));
    }

    static size_t pageOperationReserve(size_t decodedSize, size_t storedSize,
                                      size_t slots = CacheSlots,
                                      DecodedCacheOptions options = {}) noexcept
    {
        // Two cursor keys may overlap two verifier keys, a borrowed seek bound copied by
        // the cursor, and the streaming page's retained last key.
        size_t bytes = retainedPageReserve(decodedSize, slots, options);
        const size_t operationPayload =
            multiplyOwnedBytes(OperationSlots, addOwnedBytes(decodedSize, storedSize));
        bytes = addOwnedBytes(bytes, operationPayload);
        bytes = addOwnedBytes(bytes, 2 * OperationSlots * PageControlBytes);
        return addOwnedBytes(bytes, OperationSlots * (4 * sizeof(PageKey)
                                                      + 3 * DBKeyCodec::MaxEncodedSize
                                                      + DBKeyCodec::MaxBoundEncodedSize
                                                      + 4 * AllocationOverhead));
    }
    static constexpr size_t MaximumPageCount =
        (MaxDirectorySize - DirectoryHeaderSize - DirectoryFooterSize)
        / (DirectoryEntryHeaderSize + DBKeyCodec::MinEncodedSize);

    static size_t ownedBound(size_t pageCount, size_t directoryBytes,
                             DecodedCacheOptions options = {}) noexcept
    {
        const size_t slots = cacheSlotBound(pageCount, options);
        size_t bytes = addOwnedBytes(sizeof(Impl), directoryBytes);
        bytes = addOwnedBytes(bytes, multiplyOwnedBytes(
                                       pageCount, sizeof(PageInfo) + sizeof(std::atomic<bool>)));
        bytes = addOwnedBytes(bytes, 2 * DBKeyCodec::MaxEncodedSize);
        if (options.maxDecodedBytes) {
            // Fresh metadata vectors use the existing doubled-capacity bound.
            bytes = addOwnedBytes(bytes, multiplyOwnedBytes(pageCount, 2 * sizeof(uint32_t)));
            bytes = addOwnedBytes(bytes, multiplyOwnedBytes(slots, 2 * sizeof(CacheEntry)));
        }
        bytes = addOwnedBytes(bytes, pageOperationReserve(
                                         MaxOversizedPageSize, MaxOversizedPageSize, slots, options));
        return addOwnedBytes(bytes, AllocationAllowance);
    }

    static size_t maximumOwnedBytes(DecodedCacheOptions options = {}) noexcept
    {
        return ownedBound(MaximumPageCount, size_t(MaxDirectorySize), options);
    }

    static size_t ownedBytesUpperBound(uint64_t pageCount) noexcept
    {
        if (pageCount > MaximumPageCount)
            return maximumOwnedBytes();
        uint64_t directoryBytes;
        if (!directorySizeBound(pageCount, DBKeyCodec::MaxEncodedSize, directoryBytes))
            return maximumOwnedBytes();
        return ownedBound(size_t(pageCount), size_t(std::min(directoryBytes, MaxDirectorySize)));
    }

    static bool validDirectoryBounds(uint64_t pageCount, uint64_t directoryBytes) noexcept
    {
        uint64_t minimumDirectory, maximumDirectory;
        return pageCount <= MaximumPageCount && directoryBytes <= MaxDirectorySize
               && directorySizeBound(pageCount, DBKeyCodec::MinEncodedSize, minimumDirectory)
               && directorySizeBound(pageCount, DBKeyCodec::MaxEncodedSize, maximumDirectory)
               && directoryBytes >= minimumDirectory && directoryBytes <= maximumDirectory;
    }

    static size_t ownedBytesUpperBound(uint64_t pageCount, uint64_t directoryBytes,
                                       DecodedCacheOptions options = {}) noexcept
    {
        if (!validDirectoryBounds(pageCount, directoryBytes))
            return maximumOwnedBytes(options);
        return ownedBound(size_t(pageCount), size_t(directoryBytes), options);
    }

    static size_t cacheConstructionBytesUpperBound(
        uint64_t pageCount, uint64_t directoryBytes, const std::filesystem::path &path,
        DecodedCacheOptions options) noexcept
    {
        // Fixed preparation/info/extrema overlap uses the reader allowance;
        // moved diagnostic and native paths use the existing path terms below.
        static_assert(sizeof(OpenedFile::State) + sizeof(OpenedFile) + sizeof(NativeRunInfo)
                          + 12 * (DBKeyCodec::MaxEncodedSize + 1) + 8 * AllocationOverhead
                      < AllocationAllowance,
                      "Opened-file preparation must fit the existing reader allowance");
        constexpr size_t maximum = std::numeric_limits<size_t>::max();
        if (!validCacheOptions(options))
            return maximum;
        const size_t slots = cacheSlotBound(
            validDirectoryBounds(pageCount, directoryBytes) ? size_t(pageCount) : MaximumPageCount,
            options);
        // Four UTF-8 bytes per native unit, doubled capacity and an old/new
        // conversion-buffer overlap; native path copies have their own bound.
        uint64_t utf8Length, diagnosticBytes;
        size_t diagnosticBound;
        if (!checkedMultiply(path.native().size(), 4, utf8Length)
            || !checkedAdd(utf8Length, 1, utf8Length)
            || !checkedMultiply(utf8Length, 4, diagnosticBytes)
            || !checkedAdd(diagnosticBytes, sizeof(std::string), diagnosticBytes)
            || !checkedToSize(diagnosticBytes, diagnosticBound))
            return maximum;
        size_t fileBound = RandomAccessFile::ownedBytesUpperBound(path.native().size());
        size_t extra = addOwnedBytes(ReaderControlBytes + retainedAllocationOverhead(slots, options) + 2,
                                     diagnosticBound);
        extra = addOwnedBytes(extra, addOwnedBytes(fileBound, fileBound));
        return addOwnedBytes(ownedBytesUpperBound(pageCount, directoryBytes, options), extra);
    }

    std::pair<size_t, size_t> pageBounds() const noexcept
    {
        size_t storedSize = 0, decodedSize = disk.pageSize;
        for (const auto &page : pages) {
            storedSize = std::max(storedSize, size_t(page.length));
            if (page.entryCount == 1)
                decodedSize = MaxOversizedPageSize;
        }
        // Oversized decoded pages require one record, checked before allocation.
        // Input buffers are allocated earlier and retain their own directory bound.
        return {decodedSize, storedSize};
    }

    size_t persistentOwnedBytes() const noexcept
    {
        size_t bytes = sizeof(*this) + directory.capacity() + pages.capacity() * sizeof(PageInfo)
                       + pages.size() * sizeof(std::atomic<bool>)
                       + disk.firstKey.capacity() + disk.lastKey.capacity();
        bytes = addOwnedBytes(bytes, multiplyOwnedBytes(pageToSlot.capacity(), sizeof(uint32_t)));
        return addOwnedBytes(bytes, multiplyOwnedBytes(expandedCache.capacity(), sizeof(CacheEntry)));
    }

    size_t ownedBytes() const noexcept
    {
        if (cacheOptions.maxDecodedBytes)
            return cacheMemoryCharge().activeBytes;
        const auto bounds = pageBounds();
        return addOwnedBytes(persistentOwnedBytes(),
                             pageOperationReserve(bounds.first, bounds.second) + AllocationAllowance);
    }

    size_t cachePersistentOwnedBytes() const noexcept
    {
        const size_t overhead = retainedAllocationOverhead(cacheSlotCount(), cacheOptions);
        size_t extra = addOwnedBytes(ReaderControlBytes + overhead + 2,
                                     file.ownedBytes());
        extra = addOwnedBytes(extra, path.capacity() + 1);
        return addOwnedBytes(persistentOwnedBytes(), extra);
    }

    NativeRunReader::CacheMemoryCharge cacheMemoryCharge() const noexcept
    {
        const auto bounds = pageBounds();
        const size_t persistent = cachePersistentOwnedBytes();
        const size_t slots = cacheSlotCount();
        const size_t active = addOwnedBytes(
            pageOperationReserve(bounds.first, bounds.second, slots, cacheOptions), AllocationAllowance);
        return {
            addOwnedBytes(persistent, retainedPageReserve(bounds.first, slots, cacheOptions)),
            addOwnedBytes(persistent, active),
        };
    }

    size_t cacheRetainedBytes() const noexcept
    {
        size_t bytes = cachePersistentOwnedBytes();
        std::lock_guard<std::mutex> lock(cacheMutex);
        if (cacheOptions.maxDecodedBytes) {
            bytes = addOwnedBytes(bytes, expandedBytes);
            return addOwnedBytes(bytes, multiplyOwnedBytes(expandedCount, PageControlBytes));
        }
        for (const auto &entry : cache) {
            if (entry.page) {
                bytes = addOwnedBytes(bytes, PageControlBytes);
                bytes = addOwnedBytes(bytes, entry.page->storage.capacity());
            }
        }
        return bytes;
    }
};

class NativeRunReader::Cursor::State
{
public:
    std::shared_ptr<Impl> owner;
    Impl::Permit permit;
    DBRecordMask mask;
    bool streaming, positioned = false, materialized = false;
    std::string upper;
    std::unique_ptr<PageKey[]> buffers;
    PageKey *previous, *key;
    std::shared_ptr<const Impl::Page> page;
    size_t pageIndex = 0, offset = PageHeaderSize;
    uint32_t entryIndex = 0;
    EntryFields fields {};
    DBArenaEntry current {};

    State(std::shared_ptr<Impl> owner, std::string_view lower, std::string_view upper,
          DBRecordMask mask, bool streaming)
        : owner(std::move(owner)), permit(*this->owner), mask(mask), streaming(streaming),
          upper(upper), buffers(std::make_unique<PageKey[]>(2)), previous(&buffers[0]),
          key(&buffers[1])
    {
        if (!upper.empty() && !DBKeyCodec::validateBound(upper))
            fail(this->owner->path, "invalid cursor key bound");
        seek(lower);
    }

    bool excludesPage(size_t index) const
    {
        return !upper.empty() && DBKeyCodec::compare(owner->firstKey(index), upper) >= 0;
    }

    void seek(std::string_view lower)
    {
        if (!lower.empty() && !DBKeyCodec::validateBound(lower))
            fail(owner->path, "invalid cursor key bound");
        positioned = false;
        materialized = false;
        if (owner->pages.empty()
            || (!lower.empty() && !upper.empty() && DBKeyCodec::compare(lower, upper) >= 0)) {
            page.reset();
            return;
        }
        const size_t targetPage = lower.empty() ? 0 : owner->findPage(lower);
        if (excludesPage(targetPage)) {
            page.reset();
            return;
        }
        if (!page || pageIndex != targetPage) {
            page.reset();
            pageIndex = targetPage;
            page = owner->loadPage(pageIndex, streaming);
        }
        entryIndex = 0;
        offset = PageHeaderSize;
        if (!lower.empty())
            seekRestart(lower);
        advance();
        while (positioned && !lower.empty() && DBKeyCodec::compare(key->view(), lower) < 0)
            advance();
    }

    void seekRestart(std::string_view lower)
    {
        const uint8_t *bytes = page->data();
        size_t low = 0, high = page->restartCount;
        while (low < high) {
            const size_t middle = low + (high - low) / 2;
            const uint32_t restart = readU32(bytes + page->restartOffset + 4 * middle);
            decodeEntry(bytes, page->restartOffset, restart, *key, true, *previous, owner->path);
            if (DBKeyCodec::compare(previous->view(), lower) <= 0)
                low = middle + 1;
            else
                high = middle;
        }
        const size_t restartIndex = low ? low - 1 : 0;
        offset = readU32(bytes + page->restartOffset + 4 * restartIndex);
        entryIndex = uint32_t(restartIndex * RestartInterval);
    }

    void advance()
    {
        positioned = false;
        materialized = false;
        if (!page)
            return;
        if (entryIndex == page->entryCount) {
            page.reset();
            if (++pageIndex >= owner->pages.size() || excludesPage(pageIndex))
                return;
            page = owner->loadPage(pageIndex, streaming);
            entryIndex = 0;
            offset = PageHeaderSize;
        }
        std::swap(previous, key);
        fields = decodeEntry(page->data(), page->restartOffset, offset, *previous,
                             entryIndex % RestartInterval == 0, *key, owner->path);
        offset = fields.nextOffset;
        ++entryIndex;
        if (!upper.empty() && DBKeyCodec::compare(key->view(), upper) >= 0) {
            page.reset();
            return;
        }
        positioned = true;
    }

    const DBArenaEntry &entry()
    {
        if (!materialized) {
            current = borrowedEntry(key->view(), fields, page->data(), mask, owner->path);
            materialized = true;
        }
        return current;
    }
};

NativeRunReader::Cursor::Cursor(std::unique_ptr<State> state) : state(std::move(state)) {}
NativeRunReader::Cursor::~Cursor() = default;
NativeRunReader::Cursor::Cursor(Cursor &&) noexcept = default;
NativeRunReader::Cursor &NativeRunReader::Cursor::operator=(Cursor &&) noexcept = default;
bool NativeRunReader::Cursor::valid() const noexcept { return state && state->positioned; }
const DBArenaEntry &NativeRunReader::Cursor::entry() const
{
    if (!valid())
        throw DBStorageError("Attempted to read an exhausted native cursor");
    return state->entry();
}
std::string_view NativeRunReader::Cursor::encodedKey() const
{
    if (!valid())
        throw DBStorageError("Attempted to read an exhausted native cursor");
    return state->key->view();
}
void NativeRunReader::Cursor::seek(std::string_view lower)
{
    if (!state)
        throw DBStorageError("Attempted to seek a moved native cursor");
    if (lower.data() == state->key->view().data()
        || (state->page && lower.data() == state->page->lastKey.data())) {
        const std::string bound(lower);
        state->seek(bound);
    }
    else
        state->seek(lower);
}
void NativeRunReader::Cursor::next()
{
    if (valid())
        state->advance();
}
bool NativeRunReader::Cursor::verifiedPage(NativeVerifiedPageView &page) const noexcept
{
    page = {};
    if (!valid() || !state->streaming || state->entryIndex != 1
        || state->page->stored.empty()
        || (!state->upper.empty()
            && DBKeyCodec::compare(state->page->lastKey, state->upper) >= 0))
        return false;
    const auto &info = state->owner->pages[state->pageIndex];
    page = NativeVerifiedPageView(
        state->page->stored.data(), state->page->stored.size(),
        state->owner->firstKey(state->pageIndex), state->page->lastKey,
        state->owner->disk.pageSize, uint32_t(state->page->storage.size()),
        state->page->workBytes, state->page->entryCount, info.crc);
    return true;
}
bool NativeRunReader::Cursor::verifiedPageMatches(const DBStorage::KeyPredicate &select) const
{
    NativeVerifiedPageView view;
    if (!verifiedPage(view))
        return false;
    if (!select)
        return true;
    const auto &page = *state->page;
    PageKey scratch;
    PageKey *previous = state->previous, *key = &scratch;
    size_t offset = PageHeaderSize;
    for (uint32_t index = 0; index < page.entryCount; ++index) {
        const EntryFields fields = decodeEntry(page.data(), page.restartOffset, offset, *previous,
                                               index % RestartInterval == 0, *key,
                                               state->owner->path);
        const auto entry = borrowedEntry(key->view(), fields, page.data(), RECORD_MASK_NONE,
                                         state->owner->path);
        if (!select(entry.keyView()))
            return false;
        std::swap(previous, key);
        offset = fields.nextOffset;
    }
    return true;
}
void NativeRunReader::Cursor::skipVerifiedPage()
{
    NativeVerifiedPageView page;
    if (!verifiedPage(page))
        throw DBStorageError("Attempted to skip an incomplete native page");
    state->entryIndex = state->page->entryCount;
    state->advance();
}

NativeRunReader::OpenedFile::OpenedFile(const std::filesystem::path &path)
    : state(std::make_unique<State>(path)) {}
NativeRunReader::OpenedFile::~OpenedFile() noexcept = default;
NativeRunReader::OpenedFile::OpenedFile(OpenedFile &&) noexcept = default;
NativeRunReader::OpenedFile &
NativeRunReader::OpenedFile::operator=(OpenedFile &&) noexcept = default;
NativeRunInfo NativeRunReader::OpenedFile::info() const
{
    if (!state)
        throw DBStorageError("Attempted to inspect a consumed native opened file");
    const DiskMetadata &disk = state->disk;
    return {disk.metadata, disk.entryCount, disk.pageCount, disk.fileSize, disk.pageSize,
            disk.firstKey, disk.lastKey, disk.directorySize};
}

NativeRunReader::NativeRunReader(const std::filesystem::path &path, RandomAccessFile::Mode mode,
                                 DecodedCacheOptions cacheOptions)
    : impl(std::make_shared<Impl>(path, mode, cacheOptions)) {}
NativeRunReader::NativeRunReader(OpenedFile &&opened, RandomAccessFile::Mode mode,
                                 DecodedCacheOptions cacheOptions)
{
    if (!opened.state)
        throw DBStorageError("Attempted to construct from a consumed native opened file");
    auto state = std::move(opened.state);
    impl = std::make_shared<Impl>(*state, mode, cacheOptions);
}
NativeRunReader::~NativeRunReader() = default;
NativeRunReader::NativeRunReader(NativeRunReader &&) noexcept = default;
NativeRunReader &NativeRunReader::operator=(NativeRunReader &&) noexcept = default;
NativeRunInfo NativeRunReader::inspect(const std::filesystem::path &path)
{
    RandomAccessFile file(path, RandomAccessFile::Mode::Buffered);
    const DiskMetadata disk = readMetadata(file, path);
    return {disk.metadata, disk.entryCount, disk.pageCount, disk.fileSize, disk.pageSize,
            disk.firstKey, disk.lastKey, disk.directorySize};
}
const NativeRunMetadata &NativeRunReader::metadata() const { return impl->disk.metadata; }
uint64_t NativeRunReader::entryCount() const noexcept { return impl ? impl->disk.entryCount : 0; }
uint64_t NativeRunReader::pageCount() const noexcept { return impl ? impl->pages.size() : 0; }
uint64_t NativeRunReader::fileBytes() const noexcept { return impl ? impl->file.size() : 0; }
size_t NativeRunReader::maximumOwnedBytes() noexcept { return Impl::maximumOwnedBytes(); }
size_t NativeRunReader::ownedBytesUpperBound(uint64_t pageCount) noexcept
{
    return Impl::ownedBytesUpperBound(pageCount);
}
size_t NativeRunReader::ownedBytesUpperBound(uint64_t pageCount, uint64_t directoryBytes) noexcept
{
    return Impl::ownedBytesUpperBound(pageCount, directoryBytes);
}
size_t NativeRunReader::cacheConstructionBytesUpperBound(
    uint64_t pageCount, uint64_t directoryBytes, const std::filesystem::path &path,
    DecodedCacheOptions cacheOptions) noexcept
{
    return Impl::cacheConstructionBytesUpperBound(pageCount, directoryBytes, path, cacheOptions);
}
size_t NativeRunReader::ownedBytes() const noexcept { return impl ? impl->ownedBytes() : 0; }
NativeRunReader::CacheMemoryCharge NativeRunReader::cacheMemoryCharge() const noexcept
{
    return impl ? impl->cacheMemoryCharge() : CacheMemoryCharge {0, 0};
}
size_t NativeRunReader::cacheRetainedBytes() const noexcept
{
    return impl ? impl->cacheRetainedBytes() : 0;
}
bool NativeRunReader::releaseInlineCachedPages() const noexcept
{
    if (!impl)
        return false;
    std::lock_guard<std::mutex> lock(impl->cacheMutex);
    if (std::none_of(impl->cache.begin(), impl->cache.end(),
                     [](const auto &entry) { return bool(entry.page); }))
        return false;
    impl->cache = {};
    impl->cacheNext = 0;
    return true;
}
bool NativeRunReader::mapped() const noexcept { return impl && impl->file.mapped(); }

NativeRunReader::Cursor NativeRunReader::cursor(std::string_view lower, std::string_view upper,
                                               DBRecordMask mask, bool streaming) const
{
    if (!impl)
        throw DBStorageError("Attempted to scan a moved native reader");
    return Cursor(std::make_unique<Cursor::State>(impl, lower, upper, mask, streaming));
}

bool NativeRunReader::get(const DBKey &key, DBRecord &record, DBRecordMask mask, DBKey *storedKey) const
{
    const std::string encoded = encodeKey(keyView(key));
    auto position = cursor(encoded, {}, mask, false);
    if (!position.valid() || DBKeyCodec::compare(position.encodedKey(), encoded))
        return false;
    DBKey materialized;
    if (storedKey
        && !DBKeyCodec::decode(reinterpret_cast<const uint8_t *>(position.encodedKey().data()),
                                position.encodedKey().size(), materialized))
        fail(impl->path, "invalid stored key during lookup");
    if (mask != RECORD_MASK_NONE)
        copyRecord(position.entry(), record, mask);
    if (storedKey) {
        storedKey->rule = materialized.rule;
        storedKey->boardWidth = materialized.boardWidth;
        storedKey->boardHeight = materialized.boardHeight;
        storedKey->sideToMove = materialized.sideToMove;
        storedKey->numBlackStones = materialized.numBlackStones;
        storedKey->numWhiteStones = materialized.numWhiteStones;
        std::copy_n(materialized.stones, materialized.numStones(), storedKey->stones);
    }
    return true;
}

bool NativeRunReader::getEncoded(std::string_view key, DBRecord &record, DBRecordMask mask) const
{
    if (!DBKeyCodec::validate(key))
        throw DBStorageError("Invalid native lookup key");
    return find(key, &record, mask);
}

bool NativeRunReader::find(std::string_view key, DBRecord *record, DBRecordMask mask) const
{
    if (!impl)
        throw DBStorageError("Attempted to read a moved native reader");
    return impl->find(key, record, mask);
}

void NativeRunReader::scanEncoded(std::string_view lower, std::string_view upper, DBRecordMask mask,
                                  const Selector &select, const EntryVisitor &visit,
                                  bool streaming) const
{
    auto position = cursor(lower, upper, mask, streaming);
    while (position.valid()) {
        const auto action = select(position.entry().keyView());
        if (action == DBStorage::ScanAction::Stop)
            break;
        if (action == DBStorage::ScanAction::Visit && !visit(position.entry()))
            break;
        position.next();
    }
}

void NativeRunReader::visit(const Visitor &visitor, DBRecordMask mask) const
{
    visitCursor(cursor({}, {}, mask, false), visitor, mask);
}

void NativeRunReader::visitStreaming(const Visitor &visitor, DBRecordMask mask) const
{
    visitCursor(cursor({}, {}, mask, true), visitor, mask);
}

void NativeRunReader::visitFrom(const DBKey &startKey, const Visitor &visitor, DBRecordMask mask) const
{
    const std::string lower = encodeBound(keyView(startKey));
    visitCursor(cursor(lower, {}, mask, false), visitor, mask);
}

void NativeRunReader::visitCursor(Cursor position, const Visitor &visitor, DBRecordMask mask) const
{
    while (position.valid()) {
        DBRecord record {};
        copyRecord(position.entry(), record, mask);
        if (!visitor(position.entry().keyView(), record))
            break;
        position.next();
    }
}

std::vector<DBKey> NativeRunReader::partitionKeys(size_t maxKeys) const
{
    std::vector<DBKey> keys;
    if (!impl || !maxKeys || impl->pages.size() < 2)
        return keys;
    const size_t count = std::min(maxKeys, impl->pages.size() - 1);
    keys.reserve(count);
    for (size_t i = 1; i <= count; ++i) {
        const size_t index = i * (impl->pages.size() / (count + 1))
                             + i * (impl->pages.size() % (count + 1)) / (count + 1);
        DBKey key;
        const std::string_view encoded = impl->firstKey(index);
        if (!DBKeyCodec::decode(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(), key))
            fail(impl->path, "invalid partition key");
        keys.push_back(key);
    }
    return keys;
}

}  // namespace Database
