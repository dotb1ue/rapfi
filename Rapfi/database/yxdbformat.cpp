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

#include "yxdbformat.h"
#include "yxdbwire.h"

#include "../core/string.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <istream>
#include <lz4frame.h>
#include <ostream>
#include <string_view>
#include <vector>

namespace {

using namespace Database;
using namespace Database::YXDBFormat;
using namespace Database::YXDBWire;
using Database::Binary::readU16;
using Database::Binary::readU32;

constexpr size_t           PhysicalBufferSize    = 64 * 1024;
constexpr size_t           LogicalBufferSize     = 256 * 1024;

[[noreturn]] void fail(std::string message)
{
    throw FormatError("YXDB format error: " + std::move(message));
}

void appendU16(std::vector<uint8_t> &bytes, uint16_t value)
{
    bytes.push_back(uint8_t(value));
    bytes.push_back(uint8_t(value >> 8));
}

void appendU32(std::vector<uint8_t> &bytes, uint32_t value)
{
    bytes.push_back(uint8_t(value));
    bytes.push_back(uint8_t(value >> 8));
    bytes.push_back(uint8_t(value >> 16));
    bytes.push_back(uint8_t(value >> 24));
}

std::string recordContext(uint64_t recordIndex, std::string message)
{
    return "record " + std::to_string(recordIndex) + ": " + std::move(message);
}

struct DecompressionContext
{
    ~DecompressionContext() { LZ4F_freeDecompressionContext(value); }

    LZ4F_decompressionContext_t value = nullptr;
};

enum class ReadMode { Interchange, Recovery };

class StrictInput
{
public:
    StrictInput(std::istream &source, ReadMode mode) : source(source)
    {
        if (!ensurePhysical(4))
            fail("truncated container header");

        const uint32_t magic = readU32(physical.data() + physicalPos);
        if (magic != LZ4FrameMagic) {
            if (mode == ReadMode::Interchange && isReservedRawCount(magic))
                fail("skippable LZ4 frames are not YXDB containers");
            container = Container::Raw;
            return;
        }

        container = Container::LZ4Frame;
        if (!ensurePhysical(LZ4F_MIN_SIZE_TO_KNOW_HEADER_LENGTH))
            fail("truncated LZ4 frame header");
        const size_t headerSize =
            LZ4F_headerSize(physical.data() + physicalPos, physicalEnd - physicalPos);
        if (LZ4F_isError(headerSize))
            fail("invalid LZ4 frame header (" + std::string(LZ4F_getErrorName(headerSize)) + ")");
        if (!ensurePhysical(headerSize))
            fail("truncated LZ4 frame header");

        const size_t createResult =
            LZ4F_createDecompressionContext(&decompression.value, LZ4F_VERSION);
        if (LZ4F_isError(createResult))
            fail("could not create LZ4 decompression context ("
                 + std::string(LZ4F_getErrorName(createResult)) + ")");

        LZ4F_frameInfo_t frameInfo {};
        size_t           consumed    = headerSize;
        const size_t     frameResult = LZ4F_getFrameInfo(decompression.value,
                                                     &frameInfo,
                                                     physical.data() + physicalPos,
                                                     &consumed);
        if (LZ4F_isError(frameResult))
            fail("invalid LZ4 frame header (" + std::string(LZ4F_getErrorName(frameResult)) + ")");
        if (consumed != headerSize || frameInfo.frameType != LZ4F_frame)
            fail("invalid LZ4 frame header");
        if (mode == ReadMode::Interchange
            && frameInfo.contentChecksumFlag != LZ4F_contentChecksumEnabled)
            fail("LZ4 frame does not carry the required content checksum");
        if (frameInfo.dictID != 0)
            fail("dictionary-compressed LZ4 frames are unsupported");

        physicalPos += consumed;
    }

    StrictInput(const StrictInput &)            = delete;
    StrictInput &operator=(const StrictInput &) = delete;

    Container type() const noexcept { return container; }
    uint64_t  physicalByteCount() const noexcept { return physicalBytes; }
    uint64_t  logicalByteCount() const noexcept { return logicalBytes; }

    size_t read(uint8_t *destination, size_t capacity)
    {
        if (capacity == 0)
            return 0;
        return container == Container::Raw ? readRaw(destination, capacity)
                                           : readLZ4(destination, capacity);
    }

private:
    bool refillPhysical()
    {
        if (physicalPos) {
            std::memmove(physical.data(), physical.data() + physicalPos, physicalEnd - physicalPos);
            physicalEnd -= physicalPos;
            physicalPos = 0;
        }
        if (physicalEOF || physicalEnd == physical.size())
            return physicalEnd != 0;

        const size_t capacity = physical.size() - physicalEnd;
        try {
            source.read(reinterpret_cast<char *>(physical.data() + physicalEnd),
                        static_cast<std::streamsize>(capacity));
        }
        catch (const std::ios_base::failure &e) {
            if (source.bad() || !source.eof())
                fail("physical input failure (" + std::string(e.what()) + ")");
        }

        const std::streamsize gotSigned = source.gcount();
        if (gotSigned < 0)
            fail("physical input returned a negative byte count");
        const size_t got = static_cast<size_t>(gotSigned);
        physicalEnd += got;
        physicalBytes += got;

        if (source.bad())
            fail("physical input failure");
        if (got != capacity) {
            if (!source.eof() && source.fail())
                fail("physical input failure");
            physicalEOF = true;
        }
        return physicalEnd != 0;
    }

    bool ensurePhysical(size_t required)
    {
        if (required > physical.size())
            fail("internal LZ4 header requirement exceeds the input buffer");
        while (physicalEnd - physicalPos < required && !physicalEOF) {
            const size_t before = physicalEnd - physicalPos;
            refillPhysical();
            if (physicalEnd - physicalPos == before)
                break;
        }
        return physicalEnd - physicalPos >= required;
    }

    size_t readRaw(uint8_t *destination, size_t capacity)
    {
        if (physicalPos == physicalEnd && !refillPhysical())
            return 0;
        const size_t count = std::min(capacity, physicalEnd - physicalPos);
        std::memcpy(destination, physical.data() + physicalPos, count);
        physicalPos += count;
        logicalBytes += count;
        return count;
    }

    void proveLZ4PhysicalEOF()
    {
        if (physicalPos != physicalEnd)
            fail("trailing physical bytes after the LZ4 frame");
        if (!physicalEOF)
            refillPhysical();
        if (physicalPos != physicalEnd)
            fail("trailing physical bytes after the LZ4 frame");
    }

    size_t readLZ4(uint8_t *destination, size_t capacity)
    {
        size_t produced = 0;
        while (produced < capacity && !lz4Complete) {
            if (physicalPos == physicalEnd && !refillPhysical())
                fail("truncated LZ4 frame before its checksum and end marker");

            size_t       sourceSize      = physicalEnd - physicalPos;
            size_t       destinationSize = capacity - produced;
            const size_t result          = LZ4F_decompress(decompression.value,
                                                  destination + produced,
                                                  &destinationSize,
                                                  physical.data() + physicalPos,
                                                  &sourceSize,
                                                  nullptr);
            if (LZ4F_isError(result))
                fail("invalid LZ4 frame (" + std::string(LZ4F_getErrorName(result)) + ")");

            physicalPos += sourceSize;
            produced += destinationSize;
            logicalBytes += destinationSize;

            if (result == 0) {
                lz4Complete = true;
                proveLZ4PhysicalEOF();
                break;
            }
            if (sourceSize == 0 && destinationSize == 0) {
                const size_t availableBefore = physicalEnd - physicalPos;
                if (physicalEOF)
                    fail("truncated LZ4 frame before its checksum and end marker");
                refillPhysical();
                if (physicalEnd - physicalPos == availableBefore)
                    fail("LZ4 decoder made no progress");
            }
        }
        return produced;
    }

    std::istream                           &source;
    std::array<uint8_t, PhysicalBufferSize> physical {};
    size_t                                  physicalPos   = 0;
    size_t                                  physicalEnd   = 0;
    uint64_t                                physicalBytes = 0;
    uint64_t                                logicalBytes  = 0;
    bool                                    physicalEOF   = false;
    bool                                    lz4Complete   = false;
    Container                               container     = Container::Raw;
    DecompressionContext                    decompression;
};

void readExact(StrictInput &input,
               uint8_t     *destination,
               size_t       size,
               uint64_t     recordIndex,
               const char  *field)
{
    size_t offset = 0;
    while (offset != size) {
        const size_t count = input.read(destination + offset, size - offset);
        if (count == 0)
            fail(recordContext(recordIndex, std::string("truncated ") + field));
        offset += count;
    }
}

ReadResult readRecords(StrictInput &input, const RecordVisitor &visit, uint16_t legacyFileCodePage)
{
    ReadResult result;
    result.container = input.type();

    std::array<uint8_t, 4> countBytes {};
    readExact(input, countBytes.data(), countBytes.size(), 0, "record count");
    result.declaredRecordCount = readU32(countBytes.data());

    std::vector<uint8_t> keyBytes;
    std::vector<uint8_t> recordBytes;
    std::array<StonePos, MAX_MOVES> stones {};
    for (uint64_t recordIndex = 0; recordIndex < result.declaredRecordCount; recordIndex++) {
        std::array<uint8_t, 2> lengthBytes {};
        readExact(input, lengthBytes.data(), lengthBytes.size(), recordIndex, "key length");
        const uint16_t keyLength = readU16(lengthBytes.data());
        keyBytes.resize(keyLength);
        readExact(input, keyBytes.data(), keyBytes.size(), recordIndex, "key body");

        ParsedWireRecord parsed;
        const bool v2 = result.format == WireFormat::V2;
        parsed.key = parseWireKey(keyBytes.data(), keyLength, v2);
        if (parsed.key.error != WireKeyError::None)
            fail(recordContext(recordIndex, wireKeyErrorMessage(parsed.key.error)));

        readExact(input, lengthBytes.data(), lengthBytes.size(), recordIndex, "record length");
        const uint16_t recordLength = readU16(lengthBytes.data());
        recordBytes.resize(recordLength);
        readExact(input, recordBytes.data(), recordBytes.size(), recordIndex, "record body");
        parseWireRecord(parsed, recordBytes.data(), recordLength, v2);

        if (parsed.declaration.present) {
            if (recordIndex != 0 || !isMetadataKey(keyBytes.data(), keyLength)
                || !parsed.declaration.valid || recordLength < 5
                || !std::all_of(recordBytes.begin(), recordBytes.begin() + 5,
                                [](uint8_t byte) { return byte == 0; }))
                fail(recordContext(recordIndex,
                                   "invalid, unsupported or misplaced format declaration"));
            result.format = WireFormat::V2;
        }
        if (parsed.metadata) {
            result.metadataRecordCount++;
            result.hasUTF8Metadata |= parsed.utf8;
            result.metadataText.assign(reinterpret_cast<const char *>(recordBytes.data() + 5),
                                       recordBytes.size() - 5);
            continue;
        }

        result.dataRecordCount++;
        if (!visit)
            continue;
        const ParsedWireKey &key = parsed.key;
        if (key.sawPass)
            compactWirePass(key, keyBytes.data(), reinterpret_cast<uint8_t *>(stones.data()));
        else if (key.numEntries)
            std::memcpy(stones.data(), keyBytes.data() + key.stonesOffset, 2 * key.numEntries);

        DBRecord record {parsed.label, parsed.value, parsed.depthbound, {}};
        if (recordLength > 5) {
            record.text.assign(reinterpret_cast<const char *>(recordBytes.data() + 5),
                               recordBytes.size() - 5);
            if (!result.hasUTF8Metadata)
                record.text = LegacyFileCPToUTF8(std::move(record.text), legacyFileCodePage);
        }
        record.label = normalizedRecordLabel(record.label, record.value, record.depthbound,
                                             record.text.size());
        const DBKeyView view {key.rule, key.boardWidth, key.boardHeight, key.sideToMove,
                              key.numBlackStones, key.numWhiteStones, stones.data()};
        visit(recordIndex, view, record);
    }

    uint8_t trailingByte;
    if (input.read(&trailingByte, 1) != 0)
        fail("trailing logical bytes after the declared record sequence");

    result.logicalBytes  = input.logicalByteCount();
    result.physicalBytes = input.physicalByteCount();
    return result;
}

}  // namespace

namespace Database::YXDBFormat {

uint32_t checkedHeaderRecordCount(Container container, uint64_t dataRecordCount)
{
    if (dataRecordCount > MaxDataRecordCount)
        fail("record count exceeds the YXDB header limit including metadata");
    const auto declaredCount = static_cast<uint32_t>(dataRecordCount + 1);
    if (container == Container::Raw && isReservedRawCount(declaredCount))
        fail("raw record count collides with an LZ4 container discriminator; use compressed output");
    return declaredCount;
}

ReadResult read(std::istream &source, const RecordVisitor &visit, uint16_t legacyFileCodePage)
{
    StrictInput input(source, ReadMode::Interchange);
    return readRecords(input, visit, legacyFileCodePage);
}

void validateRecoveryInput(std::istream &source)
{
    StrictInput input(source, ReadMode::Recovery);
    readRecords(input, {}, 0);
}

bool isExpressible(const DBKeyView &key) noexcept
{
    if ((key.rule != FREESTYLE && key.rule != STANDARD && key.rule != RENJU)
        || (unsigned)key.boardWidth > MAX_BOARD_SIZE
        || (unsigned)key.boardHeight > MAX_BOARD_SIZE
        || (key.sideToMove != BLACK && key.sideToMove != WHITE))
        return false;

    const int numStones = key.numStones();
    if (numStones > MAX_MOVES || numStones > int(key.boardWidth) * int(key.boardHeight)
        || (numStones && !key.stones))
        return false;
    for (int i = 0; i < numStones; i++) {
        if (key.stones[i].x < 0 || key.stones[i].y < 0
            || key.stones[i].x >= key.boardWidth || key.stones[i].y >= key.boardHeight)
            return false;
    }
    return true;
}

void validateRecordForWrite(const DBKeyView &key, const DBRecord &record)
{
    if (!isExpressible(key))
        fail("record key is not exactly representable in YXDB V2");
    if (record.text.size() > MaxTextLength)
        fail("record text exceeds 65,530 bytes");
}

class Writer::Impl
{
public:
    Impl(std::ostream &destination, Container container, uint64_t expectedDataRecordCount,
         int compressionLevel)
        : destination(destination)
        , container(container)
        , expectedDataRecordCount(expectedDataRecordCount)
        , compressionLevel(compressionLevel)
        , logicalBuffer(LogicalBufferSize)
    {
        if (container != Container::Raw && container != Container::LZ4Frame)
            fail("invalid container type");
        if (compressionLevel < 0 || compressionLevel > 12)
            fail("compression level must be between 0 and 12");
    }

    ~Impl() { LZ4F_freeCompressionContext(compression); }

    void begin()
    {
        const uint32_t declaredCount = checkedHeaderRecordCount(container, expectedDataRecordCount);
        if (container == Container::LZ4Frame) {
            preferences                               = LZ4F_preferences_t {};
            preferences.frameInfo.blockSizeID         = LZ4F_max64KB;
            preferences.frameInfo.blockMode           = LZ4F_blockLinked;
            preferences.frameInfo.contentChecksumFlag = LZ4F_contentChecksumEnabled;
            preferences.frameInfo.frameType           = LZ4F_frame;
            preferences.frameInfo.blockChecksumFlag   = LZ4F_noBlockChecksum;
            preferences.compressionLevel              = compressionLevel;

            const size_t createResult = LZ4F_createCompressionContext(&compression, LZ4F_VERSION);
            if (LZ4F_isError(createResult))
                fail("could not create LZ4 compression context ("
                     + std::string(LZ4F_getErrorName(createResult)) + ")");

            std::array<uint8_t, LZ4F_HEADER_SIZE_MAX> header {};
            const size_t                              headerSize =
                LZ4F_compressBegin(compression, header.data(), header.size(), &preferences);
            if (LZ4F_isError(headerSize))
                fail("could not begin LZ4 frame (" + std::string(LZ4F_getErrorName(headerSize))
                     + ")");
            writePhysical(header.data(), headerSize);
        }

        std::vector<uint8_t> metadata;
        metadata.reserve(4 + 2 + 3 + 2 + 5 + V2Metadata.size());
        appendU32(metadata, declaredCount);
        appendU16(metadata, 3);
        metadata.insert(metadata.end(), {0, 0, 0});
        appendU16(metadata, static_cast<uint16_t>(5 + V2Metadata.size()));
        metadata.insert(metadata.end(), 5, 0);
        metadata.insert(metadata.end(), V2Metadata.begin(), V2Metadata.end());
        writeLogical(metadata.data(), metadata.size());
    }

    void add(const DBKeyView &key, const DBRecord &record)
    try
    {
        if (finished)
            fail("cannot add a YXDB record after finish");
        if (failed)
            fail("cannot continue a failed YXDB write");
        if (addedDataRecordCount == expectedDataRecordCount)
            fail("YXDB writer received more records than declared");

        validateRecordForWrite(key, record);

        const int numStones = key.numStones();
        const bool compact = (key.numBlackStones == key.numWhiteStones && key.sideToMove == BLACK)
                             || (int(key.numBlackStones) == int(key.numWhiteStones) + 1
                                 && key.sideToMove == WHITE);
        const bool extended = !compact;
        const uint16_t keyLength = static_cast<uint16_t>(3 + 2 * extended + 2 * numStones);
        const DBLabel label = normalizedRecordLabel(record.label, record.value, record.depthbound,
                                                    record.text.size());
        const bool isNull = (int8_t)label == (int8_t)LABEL_NULL;

        encoded.clear();
        encoded.reserve(2 + keyLength + 2 + (isNull ? 0 : 5 + record.text.size()));
        appendU16(encoded, keyLength);
        const uint8_t rule = key.rule == FREESTYLE ? 0 : key.rule == STANDARD ? 1 : 2;
        encoded.push_back(static_cast<uint8_t>(((extended ? 2 : 1) << 4) | rule));
        encoded.push_back(static_cast<uint8_t>(key.boardWidth));
        encoded.push_back(static_cast<uint8_t>(key.boardHeight));
        if (extended)
            appendU16(encoded, uint16_t((key.numBlackStones << 1)
                                       | (key.sideToMove == WHITE ? 1 : 0)));
        for (int i = 0; i < numStones; i++) {
            encoded.push_back(static_cast<uint8_t>(key.stones[i].x));
            encoded.push_back(static_cast<uint8_t>(key.stones[i].y));
        }

        if (isNull)
            appendU16(encoded, 0);
        else {
            appendU16(encoded, static_cast<uint16_t>(5 + record.text.size()));
            encoded.push_back(static_cast<uint8_t>(static_cast<int8_t>(label)));
            appendU16(encoded, static_cast<uint16_t>(record.value));
            appendU16(encoded, static_cast<uint16_t>(record.depthbound));
            encoded.insert(encoded.end(), record.text.begin(), record.text.end());
        }

        writeLogical(encoded.data(), encoded.size());
        addedDataRecordCount++;
    }
    catch (...) {
        failed = true;
        throw;
    }

    WriteResult finish()
    try
    {
        if (finished)
            return result;
        if (failed)
            fail("cannot finish a failed YXDB write");
        if (addedDataRecordCount != expectedDataRecordCount)
            fail("YXDB writer record count does not match the declared count");

        flushLogical();
        if (container == Container::LZ4Frame) {
            const size_t bound = LZ4F_compressBound(0, &preferences);
            compressedBuffer.resize(bound);
            const size_t footerSize = LZ4F_compressEnd(compression,
                                                       compressedBuffer.data(),
                                                       compressedBuffer.size(),
                                                       nullptr);
            if (LZ4F_isError(footerSize)) {
                failed = true;
                fail("could not finish LZ4 frame (" + std::string(LZ4F_getErrorName(footerSize))
                     + ")");
            }
            writePhysical(compressedBuffer.data(), footerSize);
        }
        try {
            destination.flush();
        }
        catch (const std::ios_base::failure &e) {
            fail("YXDB output stream flush failed (" + std::string(e.what()) + ")");
        }
        if (!destination)
            failOutput();

        finished               = true;
        result.container       = container;
        result.dataRecordCount = addedDataRecordCount;
        result.logicalBytes    = logicalBytes;
        result.physicalBytes   = physicalBytes;
        return result;
    }
    catch (...) {
        failed = true;
        throw;
    }

private:
    [[noreturn]] void failOutput()
    {
        failed = true;
        fail("YXDB output stream failed");
    }

    void writePhysical(const uint8_t *bytes, size_t size)
    {
        try {
            destination.write(reinterpret_cast<const char *>(bytes),
                              static_cast<std::streamsize>(size));
        }
        catch (const std::ios_base::failure &e) {
            failed = true;
            fail("YXDB output stream failed (" + std::string(e.what()) + ")");
        }
        if (!destination)
            failOutput();
        physicalBytes += size;
    }

    void flushLogical()
    {
        if (logicalUsed == 0)
            return;

        if (container == Container::Raw)
            writePhysical(logicalBuffer.data(), logicalUsed);
        else {
            const size_t bound = LZ4F_compressBound(logicalUsed, &preferences);
            compressedBuffer.resize(bound);
            const size_t compressedSize = LZ4F_compressUpdate(compression,
                                                              compressedBuffer.data(),
                                                              compressedBuffer.size(),
                                                              logicalBuffer.data(),
                                                              logicalUsed,
                                                              nullptr);
            if (LZ4F_isError(compressedSize)) {
                failed = true;
                fail("could not encode LZ4 frame (" + std::string(LZ4F_getErrorName(compressedSize))
                     + ")");
            }
            writePhysical(compressedBuffer.data(), compressedSize);
        }
        logicalUsed = 0;
    }

    void writeLogical(const uint8_t *bytes, size_t size)
    {
        logicalBytes += size;
        while (size != 0) {
            const size_t count = std::min(size, logicalBuffer.size() - logicalUsed);
            std::memcpy(logicalBuffer.data() + logicalUsed, bytes, count);
            logicalUsed += count;
            bytes += count;
            size -= count;
            if (logicalUsed == logicalBuffer.size())
                flushLogical();
        }
    }

    std::ostream             &destination;
    Container                 container;
    uint64_t                  expectedDataRecordCount;
    int                       compressionLevel;
    uint64_t                  addedDataRecordCount = 0;
    uint64_t                  logicalBytes         = 0;
    uint64_t                  physicalBytes        = 0;
    bool                      finished             = false;
    bool                      failed               = false;
    LZ4F_compressionContext_t compression          = nullptr;
    LZ4F_preferences_t        preferences {};
    std::vector<uint8_t>      encoded;
    std::vector<uint8_t>      logicalBuffer;
    size_t                    logicalUsed = 0;
    std::vector<uint8_t>      compressedBuffer;
    WriteResult               result;
};

Writer::Writer(std::ostream &destination, Container container, uint64_t expectedDataRecordCount,
               int compressionLevel)
    : impl(std::make_unique<Impl>(destination, container, expectedDataRecordCount, compressionLevel))
{
    impl->begin();
}

Writer::~Writer() = default;

void Writer::add(const DBKeyView &key, const DBRecord &record)
{
    impl->add(key, record);
}

WriteResult Writer::finish()
{
    return impl->finish();
}

}  // namespace Database::YXDBFormat
