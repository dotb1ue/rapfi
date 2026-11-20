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
#include <string_view>
#include <vector>

namespace {

using namespace Database;
using namespace Database::YXDBFormat;
using namespace Database::YXDBWire;
using Database::Binary::readU16;
using Database::Binary::readU32;

constexpr size_t           PhysicalBufferSize    = 64 * 1024;

[[noreturn]] void fail(std::string message)
{
    throw FormatError("YXDB format error: " + std::move(message));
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

}  // namespace Database::YXDBFormat
