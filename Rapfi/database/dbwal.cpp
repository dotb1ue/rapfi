/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2026 Rapfi developers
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

#include "dbwal.h"

#include "binaryutils.h"
#include "dbkeycodec.h"
#include "durablefile.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

#if defined(_WIN32)
    #if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0602
        #undef _WIN32_WINNT
        #define _WIN32_WINNT 0x0602
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <cerrno>
    #include <fcntl.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace {

using namespace Database;
constexpr std::array<uint8_t, 8> FileMagic = {'R', 'P', 'F', 'I', 'W', 'A', 'L', '1'};
constexpr std::array<uint8_t, 8> BatchMagic = {'R', 'P', 'F', 'I', 'B', 'A', 'T', '1'};
constexpr std::array<uint8_t, 8> ProvisionalMagic = {'R', 'P', 'F', 'I', 'P', 'R', 'V', '1'};
constexpr std::array<uint8_t, 8> CommitMagic = {'R', 'P', 'F', 'I', 'C', 'M', 'T', '1'};

[[noreturn]] void fail(const std::string &message)
{
    throw DBWALError("database WAL: " + message);
}

void syncParentOrFail(const std::filesystem::path &path, const char *context)
{
    std::error_code error;
    if (!DurableFile::syncParentDirectory(path, error))
        fail(std::string(context) + ": " + error.message());
}

void removeArtifact(const std::filesystem::path &artifact, const char *description)
{
    std::error_code error;
    std::filesystem::remove(artifact, error);
    if (error)
        fail(std::string("cannot remove ") + description + ": " + error.message());
}

constexpr std::array<std::array<uint32_t, 256>, 8> makeCRCTable()
{
    std::array<std::array<uint32_t, 256>, 8> table {};
    for (size_t i = 0; i < table[0].size(); ++i) {
        uint32_t value = uint32_t(i);
        for (unsigned bit = 0; bit < 8; ++bit)
            value = (value >> 1) ^ (0xEDB88320u & (0u - (value & 1u)));
        table[0][i] = value;
    }
    // Table N accounts for N trailing byte steps.
    for (size_t slice = 1; slice < table.size(); ++slice)
        for (size_t i = 0; i < table[slice].size(); ++i) {
            uint32_t value = table[slice - 1][i];
            table[slice][i] = (value >> 8) ^ table[0][value & 0xFFu];
        }
    return table;
}

constexpr auto CRCTable = makeCRCTable();

class CRC
{
public:
    void add(const void *bytes, size_t length) noexcept
    {
        const auto *p = static_cast<const uint8_t *>(bytes);
        while (length >= 8) {
            uint32_t first = Binary::readU32(p) ^ value_;
            // Each table advances one input byte through the remaining byte positions.
            value_ = CRCTable[7][first & 0xFFu]
                     ^ CRCTable[6][(first >> 8) & 0xFFu]
                     ^ CRCTable[5][(first >> 16) & 0xFFu]
                     ^ CRCTable[4][first >> 24]
                     ^ CRCTable[3][p[4]]
                     ^ CRCTable[2][p[5]]
                     ^ CRCTable[1][p[6]]
                     ^ CRCTable[0][p[7]];
            p += 8;
            length -= 8;
        }
        while (length--)
            value_ = (value_ >> 8) ^ CRCTable[0][(value_ ^ *p++) & 0xFFu];
    }
    uint32_t value() const noexcept { return ~value_; }
    static uint32_t of(const void *bytes, size_t length) noexcept
    {
        CRC crc; crc.add(bytes, length); return crc.value();
    }
private:
    uint32_t value_ = ~uint32_t(0);
};

bool allZero(const uint8_t *bytes, size_t length) noexcept
{
    return std::all_of(bytes, bytes + length, [](uint8_t byte) { return byte == 0; });
}
void readExact(std::istream &input, uint8_t *bytes, size_t length)
{
    if (length && !input.read(reinterpret_cast<char *>(bytes), std::streamsize(length)))
        fail("unexpected end of file");
}

struct FileMeta { uint64_t baseLSN; };
struct FrameMeta
{
    uint64_t firstLSN, lastLSN, operationCount, payloadLength, frameLength;
};

std::array<uint8_t, DBWAL::FileHeaderSize>
makeFileHeader(const DBWAL::UUID &uuid, uint64_t baseLSN)
{
    if (allZero(uuid.data(), uuid.size()))
        fail("invalid WAL version or family identity");
    std::array<uint8_t, DBWAL::FileHeaderSize> header {};
    std::copy(FileMagic.begin(), FileMagic.end(), header.begin());
    Binary::writeU32(header.data() + 8, DBWAL::FormatVersion);
    Binary::writeU32(header.data() + 12, DBWAL::FileHeaderSize);
    std::copy(uuid.begin(), uuid.end(), header.begin() + 16);
    Binary::writeU64(header.data() + 32, baseLSN);
    Binary::writeU64(header.data() + 40, DBWAL::FileHeaderSize);
    Binary::writeU32(header.data() + DBWAL::FileHeaderSize - 4,
                CRC::of(header.data(), DBWAL::FileHeaderSize - 4));
    return header;
}

FileMeta parseFileHeader(const uint8_t *header, const DBWAL::UUID &uuid)
{
    if (!std::equal(FileMagic.begin(), FileMagic.end(), header)
        || Binary::readU32(header + 8) != DBWAL::FormatVersion
        || Binary::readU32(header + 12) != DBWAL::FileHeaderSize
        || allZero(uuid.data(), uuid.size())
        || !std::equal(uuid.begin(), uuid.end(), header + 16)
        || Binary::readU64(header + 40) != DBWAL::FileHeaderSize
        || !allZero(header + 48, DBWAL::FileHeaderSize - 52)
        || Binary::readU32(header + DBWAL::FileHeaderSize - 4)
               != CRC::of(header, DBWAL::FileHeaderSize - 4))
        fail("invalid header, dialect, checksum or family UUID");
    return {Binary::readU64(header + 32)};
}

DBWAL::UUID readInitialHeader(const std::filesystem::path &path, bool allowPrefix)
{
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path)))
        fail("initial WAL is not a regular file");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto length = input.tellg();
    if (length < 0 || uint64_t(length) > DBWAL::FileHeaderSize
        || (!allowPrefix && uint64_t(length) != DBWAL::FileHeaderSize))
        fail("expected a frame-free initial WAL header");
    std::array<uint8_t, DBWAL::FileHeaderSize> header;
    header.fill(0xff);
    input.seekg(0);
    readExact(input, header.data(), size_t(length));
    DBWAL::UUID uuid;
    std::copy_n(header.begin() + 16, uuid.size(), uuid.begin());
    auto expected = makeFileHeader(uuid, 0);
    if (!std::equal(header.begin(), header.begin() + size_t(length), expected.begin())
        || input.peek() != std::char_traits<char>::eof() || input.bad())
        fail("unexpected initial WAL contents");
    return uuid;
}

std::array<uint8_t, DBWAL::BatchHeaderSize> makeBatchHeader(const FrameMeta &meta)
{
    std::array<uint8_t, DBWAL::BatchHeaderSize> header {};
    std::copy(BatchMagic.begin(), BatchMagic.end(), header.begin());
    Binary::writeU32(header.data() + 8, DBWAL::FormatVersion);
    Binary::writeU32(header.data() + 12, DBWAL::BatchHeaderSize);
    Binary::writeU64(header.data() + 16, meta.firstLSN);
    Binary::writeU64(header.data() + 24, meta.lastLSN);
    Binary::writeU64(header.data() + 32, meta.operationCount);
    Binary::writeU64(header.data() + 40, meta.payloadLength);
    Binary::writeU64(header.data() + 48, meta.frameLength);
    Binary::writeU32(header.data() + 60, CRC::of(header.data(), 60));
    return header;
}

FrameMeta parseBatchHeader(const uint8_t *header, uint64_t previousLSN)
{
    FrameMeta meta {Binary::readU64(header + 16), Binary::readU64(header + 24),
                    Binary::readU64(header + 32), Binary::readU64(header + 40),
                    Binary::readU64(header + 48)};
    constexpr uint64_t Overhead = DBWAL::BatchHeaderSize + DBWAL::ProvisionalFooterSize
                                  + DBWAL::CommitSealSize;
    if (!std::equal(BatchMagic.begin(), BatchMagic.end(), header)
        || Binary::readU32(header + 8) != DBWAL::FormatVersion
        || Binary::readU32(header + 12) != DBWAL::BatchHeaderSize
        || !allZero(header + 56, 4) || Binary::readU32(header + 60) != CRC::of(header, 60)
        || previousLSN == UINT64_MAX || meta.firstLSN != previousLSN + 1
        || meta.operationCount == 0 || meta.operationCount > DBWAL::MaxBatchOperationCount
        || meta.operationCount - 1 > UINT64_MAX - meta.firstLSN
        || meta.lastLSN != meta.firstLSN + meta.operationCount - 1
        || meta.payloadLength > DBWAL::MaxBatchPayloadSize
        || meta.payloadLength < meta.operationCount
                                    * (DBWAL::OperationHeaderSize + DBKeyCodec::MinEncodedSize)
        || meta.frameLength != meta.payloadLength + Overhead)
        fail("invalid batch header, sequence or lengths");
    return meta;
}

void requirePrefix(const uint8_t *actual, size_t available, size_t offset,
                   const uint8_t *expected, size_t length)
{
    if (available > offset
        && std::memcmp(actual + offset, expected, std::min(length, available - offset)))
        fail("invalid incomplete terminal frame prefix");
}
void requireScalarPrefix(const uint8_t *actual, size_t available, size_t offset,
                         uint64_t value, size_t length)
{
    std::array<uint8_t, 8> bytes {};
    Binary::writeU64(bytes.data(), value);
    requirePrefix(actual, available, offset, bytes.data(), length);
}

void validatePartialHeader(const uint8_t *header, size_t length, uint64_t previousLSN)
{
    if (previousLSN == UINT64_MAX)
        fail("terminal frame follows exhausted LSN range");
    requirePrefix(header, length, 0, BatchMagic.data(), BatchMagic.size());
    requireScalarPrefix(header, length, 8, DBWAL::FormatVersion, 4);
    requireScalarPrefix(header, length, 12, DBWAL::BatchHeaderSize, 4);
    requireScalarPrefix(header, length, 16, previousLSN + 1, 8);
    requireScalarPrefix(header, length, 56, 0, 4);
    if (length >= 32) {
        uint64_t last = Binary::readU64(header + 24);
        if (last <= previousLSN || last - previousLSN > DBWAL::MaxBatchOperationCount)
            fail("invalid incomplete terminal LSN range");
        requireScalarPrefix(header, length, 32, last - previousLSN, 8);
    }
    if (length >= 48) {
        uint64_t payload = Binary::readU64(header + 40);
        uint64_t count = Binary::readU64(header + 32);
        if (payload > DBWAL::MaxBatchPayloadSize
            || payload < count * (DBWAL::OperationHeaderSize + DBKeyCodec::MinEncodedSize))
            fail("invalid incomplete payload length");
        requireScalarPrefix(header, length, 48,
                             DBWAL::BatchHeaderSize + payload + DBWAL::ProvisionalFooterSize
                                 + DBWAL::CommitSealSize, 8);
    }
    if (length > 60)
        requireScalarPrefix(header, length, 60, CRC::of(header, 60), 4);
}

std::array<uint8_t, 32> makeFooter(const std::array<uint8_t, 8> &magic,
                                  const FrameMeta &meta, uint32_t identity)
{
    std::array<uint8_t, 32> footer {};
    std::copy(magic.begin(), magic.end(), footer.begin());
    Binary::writeU64(footer.data() + 8, meta.firstLSN);
    Binary::writeU64(footer.data() + 16, meta.lastLSN);
    Binary::writeU32(footer.data() + 24, identity);
    Binary::writeU32(footer.data() + 28, CRC::of(footer.data(), 28));
    return footer;
}

void readAndCRC(std::istream &input, uint8_t *bytes, size_t length, CRC &crc)
{
    readExact(input, bytes, length);
    crc.add(bytes, length);
}
void skipAndCRC(std::istream &input, uint64_t length, CRC &crc)
{
    std::array<uint8_t, 16 * 1024> scratch;
    while (length) {
        size_t chunk = size_t(std::min<uint64_t>(length, scratch.size()));
        readAndCRC(input, scratch.data(), chunk, crc);
        length -= chunk;
    }
}

/// One streamed payload, optionally retaining only compact decoded operations.
/// A complete seal is checked by the caller before the staged batch is visible.
void parsePayload(std::istream &input, const FrameMeta &meta, uint64_t available,
                  CRC &crc, DBWALBatch *batch, uint64_t maxDecodedBatchBytes)
{
    uint64_t consumed = 0;
    uint64_t memory = 0;
    uint64_t memoryLimit = std::min(DBWAL::MaxBatchMemorySize, maxDecodedBatchBytes);
    if (batch) {
        // Charge the complete vector, payload and per-operation allocation
        // allowance before reserve or any key/text allocation.
        constexpr uint64_t VectorAllowance = 64;
        constexpr uint64_t OperationAllowance = 128;
        uint64_t vectorBytes = meta.operationCount * sizeof(DBWALOperation) + VectorAllowance;
        uint64_t payloadBytes = meta.payloadLength + meta.operationCount * OperationAllowance;
        if (vectorBytes > memoryLimit || payloadBytes > memoryLimit - vectorBytes)
            fail("decoded batch exceeds replay memory allowance");
        batch->firstLSN = meta.firstLSN;
        batch->lastLSN = meta.lastLSN;
        batch->operations.reserve(size_t(meta.operationCount));
        memory = batch->operations.capacity() * uint64_t(sizeof(DBWALOperation)) + VectorAllowance;
        if (memory > memoryLimit || payloadBytes > memoryLimit - memory)
            fail("decoded batch vector capacity exceeds replay memory allowance");
    }
    for (uint64_t i = 0; i < meta.operationCount; i++) {
        std::array<uint8_t, DBWAL::OperationHeaderSize> header {};
        size_t headerBytes = size_t(std::min<uint64_t>(header.size(), available - consumed));
        readAndCRC(input, header.data(), headerBytes, crc);
        consumed += headerBytes;
        if (headerBytes && header[0] != uint8_t(DBWALOperation::Type::Put)
            && header[0] != uint8_t(DBWALOperation::Type::Delete))
            fail("unknown point operation");
        requireScalarPrefix(header.data(), headerBytes, 1, 0, 1);
        requireScalarPrefix(header.data(), headerBytes, 2, DBWAL::OperationHeaderSize, 2);
        if (headerBytes < header.size()) {
            if (available == meta.payloadLength)
                fail("truncated operation header in complete payload");
            return;
        }
        uint32_t operationLength = Binary::readU32(header.data() + 4);
        uint32_t keyLength = Binary::readU32(header.data() + 8);
        uint32_t textLength = Binary::readU32(header.data() + 12);
        bool put = header[0] == uint8_t(DBWALOperation::Type::Put);
        uint64_t expectedLength = header.size() + uint64_t(keyLength)
                                   + (put ? 5 + uint64_t(textLength) : 0);
        if (keyLength < DBKeyCodec::MinEncodedSize || keyLength > DBKeyCodec::MaxEncodedSize
            || textLength > DBWAL::MaxTextLength || (!put && textLength)
            || operationLength != expectedLength
            || expectedLength - header.size() > meta.payloadLength - consumed)
            fail("invalid point operation lengths");
        uint64_t allocationReservation = uint64_t(keyLength) + textLength + 128;
        if (batch && (memory > memoryLimit || allocationReservation > memoryLimit - memory))
            fail("decoded operation exceeds replay memory allowance");
        std::array<uint8_t, DBKeyCodec::MaxEncodedSize> key;
        size_t keyBytes = size_t(std::min<uint64_t>(keyLength, available - consumed));
        readAndCRC(input, key.data(), keyBytes, crc);
        consumed += keyBytes;
        if (keyBytes < keyLength)
            return;
        std::string_view encoded(reinterpret_cast<const char *>(key.data()), keyLength);
        if (!DBKeyCodec::validate(encoded))
            fail("invalid encoded point identity");
        DBWALOperation operation {put ? DBWALOperation::Type::Put : DBWALOperation::Type::Delete,
                                   {}, DBRecord {}};
        if (batch)
            operation.key.assign(encoded.data(), encoded.size());
        if (put) {
            std::array<uint8_t, 5> scalars {};
            size_t scalarBytes = size_t(std::min<uint64_t>(scalars.size(), available - consumed));
            readAndCRC(input, scalars.data(), scalarBytes, crc);
            consumed += scalarBytes;
            if (scalarBytes < scalars.size())
                return;
            DBLabel label = DBLabel(int8_t(scalars[0]));
            DBValue value = DBValue(Binary::readU16(scalars.data() + 1));
            DBDepthBound depth = DBDepthBound(Binary::readU16(scalars.data() + 3));
            if (int8_t(label) != int8_t(normalizedRecordLabel(label, value, depth, textLength)))
                fail("non-normalized complete PUT record");
            uint64_t textBytes = std::min<uint64_t>(textLength, available - consumed);
            if (batch) {
                operation.record.label = label;
                operation.record.value = value;
                operation.record.depthbound = depth;
                operation.record.text.resize(textLength);
                readAndCRC(input, reinterpret_cast<uint8_t *>(operation.record.text.data()),
                            size_t(textBytes), crc);
            }
            else
                skipAndCRC(input, textBytes, crc);
            consumed += textBytes;
            if (textBytes < textLength)
                return;
        }
        if (batch) {
            uint64_t charge = uint64_t(operation.key.capacity())
                              + uint64_t(operation.record.text.capacity()) + 2 + 64;
            if (charge > allocationReservation || memory > memoryLimit
                || charge > memoryLimit - memory)
                fail("decoded batch exceeds memory allowance");
            memory += charge;
            batch->operations.push_back(std::move(operation));
        }
    }
    if (consumed != meta.payloadLength || consumed != available)
        fail("operation count does not consume exact payload");
}

DBWALScanResult scanWAL(const std::filesystem::path &path, const DBWAL::UUID &uuid,
                        bool useAppliedLSN, uint64_t appliedLSN,
                        const DBWAL::ReplayCallback *callback,
                        uint64_t maxDecodedBatchBytes = DBWAL::MaxBatchMemorySize)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() < 0)
        fail("cannot open or size WAL");
    uint64_t fileSize = uint64_t(input.tellg());
    if (fileSize < DBWAL::FileHeaderSize)
        fail("truncated file header");
    input.seekg(0);
    std::array<uint8_t, DBWAL::FileHeaderSize> fileHeader;
    readExact(input, fileHeader.data(), fileHeader.size());
    FileMeta fileMeta = parseFileHeader(fileHeader.data(), uuid);
    if (useAppliedLSN && appliedLSN < fileMeta.baseLSN)
        fail("WAL dialect changed or applied cutoff precedes retired prefix");
    DBWALScanResult result;
    result.formatVersion = DBWAL::FormatVersion;
    result.baseLSN = result.lastLSN = fileMeta.baseLSN;
    result.lastValidOffset = DBWAL::FileHeaderSize;
    uint64_t offset = DBWAL::FileHeaderSize;
    while (offset < fileSize) {
        uint64_t remaining = fileSize - offset;
        std::array<uint8_t, DBWAL::BatchHeaderSize> header {};
        size_t headerBytes = size_t(std::min<uint64_t>(remaining, header.size()));
        readExact(input, header.data(), headerBytes);
        if (headerBytes < header.size()) {
            validatePartialHeader(header.data(), headerBytes, result.lastLSN);
            result.ignoredTornTail = true;
            break;
        }
        FrameMeta meta = parseBatchHeader(header.data(), result.lastLSN);
        uint64_t frameEnd;
        if (!Binary::checkedAdd(offset, meta.frameLength, frameEnd))
            fail("frame offset overflow");
        bool complete = frameEnd <= fileSize;
        bool replay = useAppliedLSN && meta.lastLSN > appliedLSN;
        if (complete && replay && meta.firstLSN <= appliedLSN)
            fail("applied cutoff straddles an atomic batch");
        CRC frameCRC;
        frameCRC.add(header.data(), header.size());
        uint64_t payloadAvailable = std::min<uint64_t>(meta.payloadLength, remaining - header.size());
        skipAndCRC(input, payloadAvailable, frameCRC);
        if (!complete) {
            // Until the complete seal exists the payload is opaque, including
            // bytes that would not decode as a point operation.
            result.ignoredTornTail = true;
            break;
        }
        std::array<uint8_t, 32> provisional, seal;
        readExact(input, provisional.data(), provisional.size());
        readExact(input, seal.data(), seal.size());
        auto expectedSeal = makeFooter(CommitMagic, meta, Binary::readU32(provisional.data() + 28));
        if (seal != expectedSeal
            || provisional != makeFooter(ProvisionalMagic, meta, frameCRC.value()))
            fail("invalid complete commit seal or committed payload checksum");

        DBWALBatch batch;
        DBWALBatch *staged = replay && callback && *callback ? &batch : nullptr;
        input.seekg(std::streamoff(offset + header.size()), std::ios::beg);
        if (!input)
            fail("cannot revisit sealed payload");
        CRC decodedCRC;
        decodedCRC.add(header.data(), header.size());
        parsePayload(input, meta, meta.payloadLength, decodedCRC, staged, maxDecodedBatchBytes);
        if (decodedCRC.value() != frameCRC.value())
            fail("committed payload changed during decoding");
        input.seekg(std::streamoff(frameEnd), std::ios::beg);
        if (!input)
            fail("cannot seek to next committed frame");
        if (staged)
            (*callback)(batch);
        result.lastLSN = meta.lastLSN;
        result.lastValidOffset = frameEnd;
        result.committedBatchCount++;
        result.committedOperationCount += meta.operationCount;
        if (replay) {
            result.replayedBatchCount++;
            result.replayedOperationCount += meta.operationCount;
        }
        offset = frameEnd;
    }
    if (useAppliedLSN && appliedLSN > result.lastLSN)
        fail("applied cutoff exceeds committed WAL tip");
    return result;
}

bool sameStoredWALState(const DBWALScanResult &lhs, const DBWALScanResult &rhs) noexcept
{
    return lhs.formatVersion == rhs.formatVersion && lhs.baseLSN == rhs.baseLSN
           && lhs.lastLSN == rhs.lastLSN && lhs.lastValidOffset == rhs.lastValidOffset
           && lhs.committedBatchCount == rhs.committedBatchCount
           && lhs.committedOperationCount == rhs.committedOperationCount
           && lhs.ignoredTornTail == rhs.ignoredTornTail;
}

void copyRetainedFrames(const std::filesystem::path &source,
                        const std::filesystem::path &destination,
                        const DBWAL::UUID &uuid,
                        uint64_t sourceBaseLSN, uint64_t sourceEndOffset, uint64_t appliedLSN)
{
    std::ifstream input(source, std::ios::binary);
    if (!input)
        fail("cannot reopen checkpoint source");
    std::array<uint8_t, DBWAL::FileHeaderSize> header;
    readExact(input, header.data(), header.size());
    FileMeta file = parseFileHeader(header.data(), uuid);
    if (file.baseLSN != sourceBaseLSN)
        fail("checkpoint source header changed");
    auto replacement = makeFileHeader(uuid, appliedLSN);
    std::ofstream output(destination, std::ios::binary | std::ios::trunc);
    if (!output)
        fail("cannot create checkpoint temporary file");
    output.write(reinterpret_cast<const char *>(replacement.data()), replacement.size());
    std::array<uint8_t, 64 * 1024> scratch;
    uint64_t offset = DBWAL::FileHeaderSize, previous = sourceBaseLSN;
    while (offset < sourceEndOffset) {
        std::array<uint8_t, DBWAL::BatchHeaderSize> batch;
        readExact(input, batch.data(), batch.size());
        FrameMeta meta = parseBatchHeader(batch.data(), previous);
        previous = meta.lastLSN;
        if (!Binary::checkedAdd(offset, meta.frameLength, offset) || offset > sourceEndOffset)
            fail("checkpoint source frame boundary changed");
        if (meta.lastLSN <= appliedLSN)
            input.seekg(std::streamoff(offset), std::ios::beg);
        else {
            output.write(reinterpret_cast<const char *>(batch.data()), batch.size());
            uint64_t remaining = meta.frameLength - batch.size();
            while (remaining) {
                size_t chunk = size_t(std::min<uint64_t>(remaining, scratch.size()));
                readExact(input, scratch.data(), chunk);
                output.write(reinterpret_cast<const char *>(scratch.data()), std::streamsize(chunk));
                remaining -= chunk;
            }
        }
        if (!input || !output)
            fail("checkpoint copy failed");
    }
    output.close();
    if (offset != sourceEndOffset || !output)
        fail("cannot finish checkpoint temporary file");
}

DBWALOperation makePointOperation(DBWALOperation::Type type, const DBKey &key,
                                  const DBRecord &record)
{
    size_t length = DBKeyCodec::encodedSize(key);
    if (!length)
        fail("invalid point key");
    DBWALOperation operation {type, std::string(length, '\0'), record};
    if (!DBKeyCodec::encode(key, reinterpret_cast<uint8_t *>(operation.key.data()), length))
        fail("cannot encode point key");
    return operation;
}

}  // namespace

namespace Database {
class DBWAL::FileHandle
{
public:
#if defined(_WIN32)
    struct Identity
    {
        uint64_t volumeSerialNumber = 0;
        std::array<uint8_t, 16> fileId {};
    };
#else
    struct Identity
    {
        dev_t device = 0;
        ino_t inode  = 0;
    };
#endif

    static std::unique_ptr<FileHandle>
    create(const std::filesystem::path &path, const UUID &uuid, uint64_t baseLSN)
    {
#if defined(_WIN32)
        HANDLE file = CreateFileW(path.c_str(),
                                  GENERIC_READ | GENERIC_WRITE | DELETE,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr,
                                  CREATE_NEW,
                                  FILE_ATTRIBUTE_NORMAL,
                                  nullptr);
        if (file == INVALID_HANDLE_VALUE)
            failSystem("cannot exclusively create file", (int)GetLastError());
#else
        int flags = O_RDWR | O_APPEND | O_CREAT | O_EXCL;
    #if defined(O_CLOEXEC)
        flags |= O_CLOEXEC;
    #endif
        int file = ::open(path.c_str(), flags, 0666);
        if (file < 0)
            failGeneric("cannot exclusively create file", errno);
#endif

        std::unique_ptr<FileHandle> result(new FileHandle(file));
        try {
            result->identity_ = readIdentity(file);
            auto header       = makeFileHeader(uuid, baseLSN);
            result->appendExact(path, header.data(), header.size(), 0);
            result->validateCurrent(path, uuid, baseLSN, DBWAL::FileHeaderSize);
            // The create handle needs DELETE for identity-safe failure cleanup.
            // Retain a fresh handle without that access so ordinary readers
            // that do not share DELETE can still open the completed WAL.
            auto retained = openExisting(path, &result->identity_);
            retained->validateCurrent(path, uuid, baseLSN, DBWAL::FileHeaderSize);
            return retained;
        }
        catch (...) {
            result->discardIncompleteCreation();
            throw;
        }
    }

    static std::unique_ptr<FileHandle> openExisting(const std::filesystem::path &path,
                                                    const Identity *expectedIdentity = nullptr)
    {
#if defined(_WIN32)
        HANDLE file = CreateFileW(path.c_str(),
                                  GENERIC_READ | GENERIC_WRITE,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr,
                                  OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL,
                                  nullptr);
        if (file == INVALID_HANDLE_VALUE)
            failSystem("cannot open existing writable file", (int)GetLastError());
#else
        int flags = O_RDWR | O_APPEND;
    #if defined(O_CLOEXEC)
        flags |= O_CLOEXEC;
    #endif
        int file = ::open(path.c_str(), flags);
        if (file < 0)
            failGeneric("cannot open existing writable file", errno);
#endif

        std::unique_ptr<FileHandle> result(new FileHandle(file));
        result->identity_ = readIdentity(file);
        if (expectedIdentity && !sameIdentity(result->identity_, *expectedIdentity))
            fail("writable file identity changed");
        result->requirePathIdentity(path);
        return result;
    }

    ~FileHandle()
    {
#if defined(_WIN32)
        if (file_ != INVALID_HANDLE_VALUE)
            CloseHandle(file_);
#else
        if (file_ >= 0)
            ::close(file_);
#endif
    }

    const Identity &identity() const noexcept { return identity_; }

    void validateHeader(const std::filesystem::path &path,
                        const UUID                  &uuid,
                        uint64_t                     baseLSN) const
    {
        requirePathIdentity(path);
        std::array<uint8_t, DBWAL::FileHeaderSize> header;
        readExactAt(0, header.data(), header.size());
        FileMeta meta = parseFileHeader(header.data(), uuid);
        if (meta.baseLSN != baseLSN)
            fail("writable file header changed after validation");
        requirePathIdentity(path);
    }

    void validateCurrent(const std::filesystem::path &path,
                         const UUID                  &uuid,
                         uint64_t                     baseLSN,
                         uint64_t                     expectedSize) const
    {
        validateHeader(path, uuid, baseLSN);
        if (size() != expectedSize)
            fail("writable file size changed after validation");
        requirePathIdentity(path);
    }

    void validateScan(const std::filesystem::path &path,
                      const UUID                  &uuid,
                      const DBWALScanResult       &info) const
    {
        validateHeader(path, uuid, info.baseLSN);
        uint64_t physicalSize = size();
        if ((!info.ignoredTornTail && physicalSize != info.lastValidOffset)
            || (info.ignoredTornTail && physicalSize <= info.lastValidOffset))
            fail("writable file size changed after WAL scan");
        requirePathIdentity(path);
    }

    void appendExact(const std::filesystem::path &path,
                     const uint8_t               *bytes,
                     size_t                       length,
                     uint64_t                     expectedOffset)
    {
        requirePathIdentity(path);
        if (size() != expectedOffset)
            fail("writable file size changed before append");

        uint64_t expectedEnd;
        if (!Binary::checkedAdd(expectedOffset, uint64_t(length), expectedEnd))
            fail("writable file offset overflows during append");

#if defined(_WIN32)
        if (expectedOffset > uint64_t(std::numeric_limits<LONGLONG>::max()))
            fail("writable file offset exceeds platform limits");
        LARGE_INTEGER zero {};
        LARGE_INTEGER end {};
        if (!SetFilePointerEx(file_, zero, &end, FILE_END))
            failSystem("cannot seek writable file for append", (int)GetLastError());
        if (end.QuadPart < 0 || uint64_t(end.QuadPart) != expectedOffset)
            fail("writable file size changed while seeking for append");

        size_t writtenTotal = 0;
        while (writtenTotal < length) {
            DWORD chunk =
                (DWORD)std::min<size_t>(length - writtenTotal, std::numeric_limits<DWORD>::max());
            DWORD written = 0;
            if (!WriteFile(file_, bytes + writtenTotal, chunk, &written, nullptr))
                failSystem("writable file append failed", (int)GetLastError());
            if (written == 0)
                fail("writable file append made no progress");
            writtenTotal += written;
        }
#else
        size_t writtenTotal = 0;
        while (writtenTotal < length) {
            size_t  chunk   = std::min<size_t>(length - writtenTotal,
                                            size_t(std::numeric_limits<ssize_t>::max()));
            ssize_t written = ::write(file_, bytes + writtenTotal, chunk);
            if (written < 0 && errno == EINTR)
                continue;
            if (written < 0)
                failGeneric("writable file append failed", errno);
            if (written == 0)
                fail("writable file append made no progress");
            writtenTotal += size_t(written);
        }
#endif

        if (size() != expectedEnd)
            fail("writable file size changed during append");
        requirePathIdentity(path);
    }

    void truncate(const std::filesystem::path &path, uint64_t length)
    {
        requirePathIdentity(path);
#if defined(_WIN32)
        if (length > uint64_t(std::numeric_limits<LONGLONG>::max()))
            fail("WAL truncation offset exceeds platform limits");
        LARGE_INTEGER offset;
        offset.QuadPart = (LONGLONG)length;
        if (!SetFilePointerEx(file_, offset, nullptr, FILE_BEGIN) || !SetEndOfFile(file_))
            failSystem("cannot truncate incomplete final frame", (int)GetLastError());
#else
        if (length > uint64_t(std::numeric_limits<off_t>::max()))
            fail("WAL truncation offset exceeds platform limits");
        int result;
        do {
            result = ::ftruncate(file_, (off_t)length);
        } while (result != 0 && errno == EINTR);
        if (result != 0)
            failGeneric("cannot truncate incomplete final frame", errno);
#endif
        if (size() != length)
            fail("WAL truncation produced the wrong file size");
        requirePathIdentity(path);
    }

    void sync(const std::filesystem::path &path)
    {
        requirePathIdentity(path);
#if defined(_WIN32)
        if (!FlushFileBuffers(file_))
            failSystem("file sync failed", (int)GetLastError());
#elif defined(__EMSCRIPTEN__)
        // MEMFS has no synchronous durability primitive. Persistent mounts are
        // published separately by the embedding runtime through FS.syncfs().
#else
        int result;
        do {
            result = ::fsync(file_);
        } while (result != 0 && errno == EINTR);
        if (result != 0)
            failGeneric("file sync failed", errno);
#endif
        requirePathIdentity(path);
    }

private:
#if defined(_WIN32)
    explicit FileHandle(HANDLE file) noexcept : file_(file) {}
#else
    explicit FileHandle(int file) noexcept : file_(file) {}
#endif

    void discardIncompleteCreation() noexcept
    {
#if defined(_WIN32)
        // Delete the exclusively created file object through its handle. A
        // same-path substitute can never become the cleanup target.
        FILE_DISPOSITION_INFO disposition {TRUE};
        SetFileInformationByHandle(file_, FileDispositionInfo, &disposition, sizeof(disposition));
#endif
    }

    static bool sameIdentity(const Identity &lhs, const Identity &rhs) noexcept
    {
#if defined(_WIN32)
        return lhs.volumeSerialNumber == rhs.volumeSerialNumber && lhs.fileId == rhs.fileId;
#else
        return lhs.device == rhs.device && lhs.inode == rhs.inode;
#endif
    }

#if defined(_WIN32)
    static Identity readIdentity(HANDLE file)
    {
        BY_HANDLE_FILE_INFORMATION attributes;
        if (!GetFileInformationByHandle(file, &attributes))
            failSystem("cannot identify writable file", (int)GetLastError());
        if (attributes.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            fail("writable WAL path is not a regular file");

        // FileIdInfo is unavailable before Windows 8 and can be rejected by a
        // filesystem. Fail closed instead of falling back to the collidable
        // 64-bit file index returned by GetFileInformationByHandle.
        FILE_ID_INFO information {};
        if (!GetFileInformationByHandleEx(file, FileIdInfo, &information, sizeof(information)))
            failSystem("cannot obtain collision-resistant writable file identity",
                       (int)GetLastError());

        Identity result;
        result.volumeSerialNumber = uint64_t(information.VolumeSerialNumber);
        std::copy(information.FileId.Identifier,
                  information.FileId.Identifier + result.fileId.size(),
                  result.fileId.begin());
        return result;
    }

    static void failSystem(const char *action, int error)
    {
        fail(std::string(action) + ": " + std::error_code(error, std::system_category()).message());
    }
#else
    static Identity readIdentity(int file)
    {
        struct stat status;
        if (::fstat(file, &status) != 0)
            failGeneric("cannot identify writable file", errno);
        if (!S_ISREG(status.st_mode))
            fail("writable WAL path is not a regular file");
        return {status.st_dev, status.st_ino};
    }

    static void failGeneric(const char *action, int error)
    {
        fail(std::string(action) + ": "
             + std::error_code(error, std::generic_category()).message());
    }
#endif

    uint64_t size() const
    {
#if defined(_WIN32)
        LARGE_INTEGER result;
        if (!GetFileSizeEx(file_, &result))
            failSystem("cannot determine writable file size", (int)GetLastError());
        if (result.QuadPart < 0)
            fail("writable file has a negative size");
        return uint64_t(result.QuadPart);
#else
        struct stat status;
        if (::fstat(file_, &status) != 0)
            failGeneric("cannot determine writable file size", errno);
        if (status.st_size < 0)
            fail("writable file has a negative size");
        return uint64_t(status.st_size);
#endif
    }

    void requirePathIdentity(const std::filesystem::path &path) const
    {
#if defined(_WIN32)
        HANDLE probe = CreateFileW(path.c_str(),
                                   FILE_READ_ATTRIBUTES,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr,
                                   OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL,
                                   nullptr);
        if (probe == INVALID_HANDLE_VALUE)
            failSystem("cannot reopen writable WAL path", (int)GetLastError());
        Identity current;
        try {
            current = readIdentity(probe);
        }
        catch (...) {
            CloseHandle(probe);
            throw;
        }
        if (!CloseHandle(probe))
            failSystem("cannot close writable WAL identity probe", (int)GetLastError());
#else
        struct stat status;
        if (::stat(path.c_str(), &status) != 0)
            failGeneric("cannot identify writable WAL path", errno);
        Identity current {status.st_dev, status.st_ino};
#endif
        if (!sameIdentity(identity_, current))
            fail("writable WAL path no longer names the opened file");
    }

    void readExactAt(uint64_t offset, uint8_t *destination, size_t length) const
    {
#if defined(_WIN32)
        if (offset > uint64_t(std::numeric_limits<LONGLONG>::max()))
            fail("writable file read offset exceeds platform limits");
        LARGE_INTEGER position;
        position.QuadPart = (LONGLONG)offset;
        if (!SetFilePointerEx(file_, position, nullptr, FILE_BEGIN))
            failSystem("cannot seek writable file for validation", (int)GetLastError());
        size_t readTotal = 0;
        while (readTotal < length) {
            DWORD chunk =
                (DWORD)std::min<size_t>(length - readTotal, std::numeric_limits<DWORD>::max());
            DWORD bytesRead = 0;
            if (!ReadFile(file_, destination + readTotal, chunk, &bytesRead, nullptr))
                failSystem("cannot read writable file for validation", (int)GetLastError());
            if (bytesRead == 0)
                fail("unexpected end of writable file during validation");
            readTotal += bytesRead;
        }
#else
        if (offset > uint64_t(std::numeric_limits<off_t>::max()))
            fail("writable file read offset exceeds platform limits");
        size_t readTotal = 0;
        while (readTotal < length) {
            size_t chunk =
                std::min<size_t>(length - readTotal, size_t(std::numeric_limits<ssize_t>::max()));
            ssize_t bytesRead =
                ::pread(file_, destination + readTotal, chunk, (off_t)(offset + readTotal));
            if (bytesRead < 0 && errno == EINTR)
                continue;
            if (bytesRead < 0)
                failGeneric("cannot read writable file for validation", errno);
            if (bytesRead == 0)
                fail("unexpected end of writable file during validation");
            readTotal += size_t(bytesRead);
        }
#endif
    }

#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int file_ = -1;
#endif
    Identity identity_;
};

DBWALOperation DBWALOperation::put(const DBKey &key, const DBRecord &record)
{
    DBWALOperation operation = makePointOperation(Type::Put, key, record);
    operation.record.label = normalizedRecordLabel(record.label, record.value,
                                                     record.depthbound, record.text.size());
    return operation;
}

DBWALOperation DBWALOperation::erase(const DBKey &key)
{
    return makePointOperation(Type::Delete, key, DBRecord {});
}
DBWAL::DBWAL(std::filesystem::path path,
             UUID                  uuid,
             Access                access,
             DBWALScanResult       info)
    : path_(std::move(path))
    , uuid_(uuid)
    , access_(access)
    , info_(info)
{}

DBWAL::~DBWAL() = default;

DBWAL::DBWAL(DBWAL &&) noexcept = default;

DBWAL &DBWAL::operator=(DBWAL &&) noexcept = default;

DBWAL DBWAL::create(const std::filesystem::path &path, const UUID &uuid, uint64_t retiredThroughLSN)
{
    std::error_code error;
    if (std::filesystem::exists(checkpointBackupPath(path), error) || error)
        fail("checkpoint recovery backup exists or cannot be checked before creation");
    std::filesystem::path ownedPath = path;
    auto                  file = FileHandle::create(path, uuid, retiredThroughLSN);

    DBWALScanResult info;
    info.formatVersion   = FormatVersion;
    info.baseLSN         = retiredThroughLSN;
    info.lastLSN         = retiredThroughLSN;
    info.lastValidOffset = FileHeaderSize;
    DBWAL wal(std::move(ownedPath), uuid, Access::ReadWrite, info);
    wal.file_ = std::move(file);
    return wal;
}

DBWAL::UUID DBWAL::initialFamily(const std::filesystem::path &path)
{
    return readInitialHeader(path, false);
}

DBWAL DBWAL::publishInitial(const std::filesystem::path &path,
                            const std::filesystem::path &temporary,
                            const UUID &uuid, const UUID *previous)
{
    if (previous && uuid == *previous)
        fail("replacement WAL requires a new family UUID");
    syncParentOrFail(path, "initial database directory sync failed");
    if (std::filesystem::exists(std::filesystem::symlink_status(temporary))) {
        if (previous)
            readInitialHeader(temporary, true);
        removeArtifact(temporary, "staged initial WAL");
    }
    DBWAL wal = create(temporary, uuid);
    wal.sync();
    std::error_code error;
    if (previous) {
        if (initialFamily(path) != *previous)
            fail("initial WAL changed before replacement");
#if defined(_WIN32)
        if (!MoveFileExW(temporary.c_str(), path.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            error.assign(int(GetLastError()), std::system_category());
#else
        std::filesystem::rename(temporary, path, error);
#endif
    }
    else
        DurableFile::moveFreshFile(temporary, path, error);
    if (error)
        fail("cannot publish initial WAL: " + error.message());
    auto identity = wal.file_->identity();
    wal.file_.reset();
    wal.path_ = path;
    wal.file_ = FileHandle::openExisting(path, &identity);
    wal.sync();
    syncParentOrFail(temporary, "staged initial WAL cleanup sync failed");
    return wal;
}

std::filesystem::path DBWAL::checkpointTemporaryPath(const std::filesystem::path &path)
{
    std::filesystem::path result = path;
    result += ".checkpoint.tmp";
    return result;
}

std::filesystem::path DBWAL::checkpointBackupPath(const std::filesystem::path &path)
{
    std::filesystem::path result = path;
    result += ".checkpoint.bak";
    return result;
}

void DBWAL::reconcileCheckpoint(const std::filesystem::path &path,
                                const UUID                  &uuid,
                                uint64_t                     runAppliedLSN)
{
    const std::filesystem::path temporary = checkpointTemporaryPath(path);
    const std::filesystem::path backup    = checkpointBackupPath(path);

    struct Candidate
    {
        DBWALScanResult             info;
        std::unique_ptr<FileHandle> file;
    };

    auto validateCandidate = [&](const std::filesystem::path &candidate,
                                 const FileHandle::Identity   *expectedIdentity = nullptr) {
        Candidate result;
        result.file = FileHandle::openExisting(candidate, expectedIdentity);
        result.info = scanWAL(candidate, uuid, true, runAppliedLSN, nullptr);
        result.file->validateScan(candidate, uuid, result.info);
        return result;
    };

    auto syncCandidate = [&](Candidate &candidate, const std::filesystem::path &candidatePath) {
        candidate.file->sync(candidatePath);
        syncParentOrFail(candidatePath, "checkpoint recovery parent directory sync failed");
    };

    std::error_code statusError;
    bool canonicalExists = std::filesystem::exists(path, statusError);
    if (statusError)
        fail("cannot determine canonical WAL state: " + statusError.message());
    if (canonicalExists) {
        // A present canonical WAL is authoritative. Committed corruption,
        // synchronization failure and cleanup failure never authorize rollback.
        Candidate canonical = validateCandidate(path);
        syncCandidate(canonical, path);
        removeArtifact(temporary, "stale checkpoint temporary file");
        removeArtifact(backup, "stale checkpoint recovery backup");
        syncParentOrFail(path, "checkpoint recovery cleanup sync failed");
        return;
    }

    Candidate recovery;
    try {
        recovery = validateCandidate(backup);
        if (recovery.info.ignoredTornTail)
            fail("checkpoint recovery backup has an incomplete tail");
        recovery.file->sync(backup);
    }
    catch (const std::exception &error) {
        fail("canonical WAL is missing and no valid checkpoint recovery backup exists ("
             + std::string(error.what()) + ")");
    }
    catch (...) {
        fail("canonical WAL is missing and checkpoint recovery backup validation failed");
    }

    FileHandle::Identity recoveryIdentity = recovery.file->identity();
    DBWALScanResult      recoveryInfo     = recovery.info;
    recovery.file.reset();

    std::error_code restoreError;
    if (!DurableFile::restoreBackup(backup, path, restoreError))
        fail("cannot restore valid checkpoint recovery backup: " + restoreError.message());

    Candidate restored;
    try {
        restored = validateCandidate(path, &recoveryIdentity);
        if (!sameStoredWALState(restored.info, recoveryInfo))
            fail("restored checkpoint recovery backup changed during publication");
        syncCandidate(restored, path);
    }
    catch (const std::exception &error) {
        fail("checkpoint recovery backup was moved to the canonical path but could not be "
             "validated and synced: "
             + std::string(error.what()));
    }
    catch (...) {
        fail("checkpoint recovery backup was moved to the canonical path but validation failed");
    }

    removeArtifact(temporary, "obsolete checkpoint temporary file");
    syncParentOrFail(path, "checkpoint recovery cleanup sync failed");
}

DBWAL DBWAL::open(const std::filesystem::path &path, const UUID &uuid, Access access)
{
    std::filesystem::path       ownedPath = path;
    std::unique_ptr<FileHandle> file;
    if (access == Access::ReadWrite)
        file = FileHandle::openExisting(path);

    DBWALScanResult info = scanWAL(path, uuid, false, 0, nullptr);
    if (file)
        file->validateHeader(path, uuid, info.baseLSN);

    DBWAL wal(std::move(ownedPath), uuid, access, info);
    wal.file_      = std::move(file);
    wal.tailClean_ = !info.ignoredTornTail;
    if (access == Access::ReadWrite) {
        std::error_code error;
        wal.checkpointCleanupPending_ = std::filesystem::exists(checkpointBackupPath(path), error);
        if (error)
            fail("cannot determine checkpoint recovery state: " + error.message());
        wal.repairTailIfNeeded();
    }
    return wal;
}

DBWALScanResult DBWAL::validate() const
{
    return scanWAL(path_, uuid_, false, 0, nullptr);
}

DBWALScanResult DBWAL::replay(uint64_t appliedLSN, const ReplayCallback &callback,
                             uint64_t maxDecodedBatchBytes) const
{
    return scanWAL(path_, uuid_, true, appliedLSN, &callback, maxDecodedBatchBytes);
}

uint64_t DBWAL::encodedBatchBytes(const DBWALOperationView *operations, size_t count)
{
    if (!operations || !count || count > MaxBatchOperationCount)
        fail("empty batch or operation count exceeds supported limit");
    uint64_t payload = 0;
    uint64_t memory = uint64_t(count) * sizeof(DBWALOperation);
    for (size_t i = 0; i < count; i++) {
        const auto &operation = operations[i];
        bool put = operation.type == DBWALOperation::Type::Put;
        if ((!put && operation.type != DBWALOperation::Type::Delete)
            || !DBKeyCodec::validate(operation.key)
            || (put && (!operation.record || operation.record->text.size() > MaxTextLength)))
            fail("invalid operation, encoded identity or text length");
        uint64_t textLength = put ? operation.record->text.size() : 0;
        uint64_t length = OperationHeaderSize + operation.key.size() + (put ? 5 + textLength : 0);
        if (length > MaxBatchPayloadSize - payload)
            fail("batch exceeds payload limit");
        payload += length;
        uint64_t charge = operation.key.size() + textLength + 2 + 128;
        if (memory > MaxBatchMemorySize || charge > MaxBatchMemorySize - memory)
            fail("batch exceeds decoded memory allowance");
        memory += charge;
    }
    return BatchHeaderSize + payload + ProvisionalFooterSize + CommitSealSize;
}

DBWALAppendResult DBWAL::append(const DBWALOperation *operations, size_t count)
{
    if (!operations || !count || count > MaxBatchOperationCount)
        fail("empty batch or operation count exceeds supported limit");
    std::vector<DBWALOperationView> views;
    views.reserve(count);
    for (size_t i = 0; i < count; i++)
        views.push_back({operations[i].type, operations[i].key, &operations[i].record});
    return append(views.data(), views.size());
}

DBWALAppendResult DBWAL::append(const DBWALOperationView *operations, size_t count)
{
    requireWritable();
    if (checkpointCleanupPending_)
        fail("checkpoint recovery cleanup is incomplete; reconcile and reopen before append");
    uint64_t frameLength = encodedBatchBytes(operations, count);
    uint64_t firstLSN, newOffset;
    if (!Binary::checkedAdd(info_.lastLSN, 1, firstLSN) || count - 1 > UINT64_MAX - firstLSN
        || !Binary::checkedAdd(info_.lastValidOffset, frameLength, newOffset))
        fail("batch LSN or file offset overflow");
    FrameMeta meta {firstLSN, firstLSN + count - 1, uint64_t(count),
                    frameLength - BatchHeaderSize - ProvisionalFooterSize - CommitSealSize,
                    frameLength};
    auto header = makeBatchHeader(meta);
    std::array<uint8_t, 64 * 1024> buffer;
    size_t used = 0;
    uint64_t offset = info_.lastValidOffset;
    auto drain = [&]() {
        if (!used)
            return;
        file_->appendExact(path_, buffer.data(), used, offset);
        offset += used;
        used = 0;
    };
    auto emit = [&](const void *data, size_t length) {
        const auto *bytes = static_cast<const uint8_t *>(data);
        while (length) {
            size_t chunk = std::min(length, buffer.size() - used);
            std::memcpy(buffer.data() + used, bytes, chunk);
            bytes += chunk;
            used += chunk;
            length -= chunk;
            if (used == buffer.size())
                drain();
        }
    };
    CRC crc;
    auto emitPayload = [&](const void *data, size_t length) {
        crc.add(data, length);
        emit(data, length);
    };
    try {
        file_->validateCurrent(path_, uuid_, info_.baseLSN, info_.lastValidOffset);
        emitPayload(header.data(), header.size());
        for (size_t i = 0; i < count; i++) {
            const auto &operation = operations[i];
            bool put = operation.type == DBWALOperation::Type::Put;
            uint32_t textLength = put ? uint32_t(operation.record->text.size()) : 0;
            std::array<uint8_t, OperationHeaderSize> operationHeader {};
            operationHeader[0] = uint8_t(operation.type);
            Binary::writeU16(operationHeader.data() + 2, OperationHeaderSize);
            Binary::writeU32(operationHeader.data() + 4,
                        uint32_t(OperationHeaderSize + operation.key.size()
                                   + (put ? 5 + textLength : 0)));
            Binary::writeU32(operationHeader.data() + 8, uint32_t(operation.key.size()));
            Binary::writeU32(operationHeader.data() + 12, textLength);
            emitPayload(operationHeader.data(), operationHeader.size());
            emitPayload(operation.key.data(), operation.key.size());
            if (put) {
                const auto &record = *operation.record;
                std::array<uint8_t, 5> scalars;
                scalars[0] = uint8_t(normalizedRecordLabel(record.label, record.value,
                                                         record.depthbound, record.text.size()));
                Binary::writeU16(scalars.data() + 1, uint16_t(record.value));
                Binary::writeU16(scalars.data() + 3, uint16_t(record.depthbound));
                emitPayload(scalars.data(), scalars.size());
                emitPayload(record.text.data(), record.text.size());
            }
        }
        auto provisional = makeFooter(ProvisionalMagic, meta, crc.value());
        auto seal = makeFooter(CommitMagic, meta, Binary::readU32(provisional.data() + 28));
        emit(provisional.data(), provisional.size());
        emit(seal.data(), seal.size());
        drain();
        if (offset != newOffset)
            fail("internal frame size mismatch after append");
    }
    catch (...) {
        appendFailed_ = true;
        tailClean_ = false;
        throw;
    }
    info_.lastLSN = meta.lastLSN;
    info_.lastValidOffset = newOffset;
    info_.committedBatchCount++;
    info_.committedOperationCount += count;
    info_.ignoredTornTail = false;
    return {meta.firstLSN, meta.lastLSN, meta.operationCount};
}
void DBWAL::sync()
{
    requireWritable();
    repairTailIfNeeded();
    file_->validateCurrent(path_, uuid_, info_.baseLSN, info_.lastValidOffset);
    file_->sync(path_);
    syncParentOrFail(path_, "parent directory sync failed");
}

DBWALScanResult DBWAL::checkpoint(uint64_t appliedLSN)
{
    requireWritable();
    repairTailIfNeeded();
    file_->validateCurrent(path_, uuid_, info_.baseLSN, info_.lastValidOffset);
    DBWALScanResult sourceInfo = scanWAL(path_, uuid_, true, appliedLSN, nullptr);
    file_->validateCurrent(path_,
                           uuid_,
                           sourceInfo.baseLSN,
                           sourceInfo.lastValidOffset);
    if (!sameStoredWALState(sourceInfo, info_))
        fail("canonical WAL changed before checkpoint preparation");

    const std::filesystem::path temporary = checkpointTemporaryPath(path_);
    const std::filesystem::path backup    = checkpointBackupPath(path_);
    std::error_code             error;

    // A previous crash may have left stable artifacts. Reuse their names only
    // after the exact current canonical WAL has been rescanned and synced.
    file_->sync(path_);
    syncParentOrFail(path_, "checkpoint source parent directory sync failed");
    checkpointCleanupPending_ = true;
    removeArtifact(temporary, "stale checkpoint temporary file");
    removeArtifact(backup, "stale checkpoint recovery backup");
    syncParentOrFail(path_, "checkpoint source cleanup sync failed");
    checkpointCleanupPending_ = false;

    copyRetainedFrames(path_,
                       temporary,
                       uuid_,
                       sourceInfo.baseLSN,
                       sourceInfo.lastValidOffset,
                       appliedLSN);
    file_->validateCurrent(path_,
                           uuid_,
                           sourceInfo.baseLSN,
                           sourceInfo.lastValidOffset);
    DBWALScanResult replacementInfo =
        scanWAL(temporary, uuid_, false, 0, nullptr);
    uint64_t expectedLast = std::max(appliedLSN, sourceInfo.lastLSN);
    if (replacementInfo.baseLSN != appliedLSN
        || replacementInfo.lastLSN != expectedLast || replacementInfo.ignoredTornTail)
        fail("checkpoint temporary verification failed");
    if (!DurableFile::syncFile(temporary, error))
        fail("checkpoint temporary sync failed: " + error.message());

    auto replacementFile = FileHandle::openExisting(temporary);
    replacementFile->validateCurrent(temporary,
                                     uuid_,
                                     replacementInfo.baseLSN,
                                     replacementInfo.lastValidOffset);
    FileHandle::Identity replacementIdentity = replacementFile->identity();
    FileHandle::Identity sourceIdentity      = file_->identity();
    replacementFile.reset();

    auto reopenExact = [&](const std::filesystem::path &candidate,
                           const FileHandle::Identity   &expectedIdentity,
                           const DBWALScanResult        &expectedInfo) {
        auto reopened = FileHandle::openExisting(candidate, &expectedIdentity);
        DBWALScanResult actual =
            scanWAL(candidate, uuid_, false, 0, nullptr);
        if (!sameStoredWALState(actual, expectedInfo))
            fail("canonical WAL metadata changed during checkpoint publication");
        reopened->validateScan(candidate, uuid_, actual);
        reopened->sync(candidate);
        syncParentOrFail(candidate, "checkpoint parent directory sync failed");
        return reopened;
    };

    auto cleanupAfterCanonical = [&]() {
        removeArtifact(temporary, "checkpoint temporary file");
        removeArtifact(backup, "checkpoint recovery backup");
        syncParentOrFail(path_, "checkpoint cleanup sync failed");
        checkpointCleanupPending_ = false;
    };

    auto restoreOldFromBackup = [&]() {
        auto recoveryFile = FileHandle::openExisting(backup, &sourceIdentity);
        DBWALScanResult recoveryInfo =
            scanWAL(backup, uuid_, false, 0, nullptr);
        if (!sameStoredWALState(recoveryInfo, sourceInfo))
            fail("checkpoint recovery backup does not match the original WAL");
        recoveryFile->validateScan(backup, uuid_, recoveryInfo);
        recoveryFile->sync(backup);
        recoveryFile.reset();

        std::error_code restoreError;
        if (!DurableFile::restoreBackup(backup, path_, restoreError))
            fail("cannot restore checkpoint recovery backup: " + restoreError.message());
        return reopenExact(path_, sourceIdentity, sourceInfo);
    };

    checkpointCleanupPending_ = true;
    file_.reset();
    DurableFile::ReplaceOutcome outcome =
        DurableFile::recoverableReplace(temporary, path_, backup, error);
    std::string replacementError =
        std::to_string(error.value()) + " (" + error.message() + ")";

    if (outcome == DurableFile::ReplaceOutcome::Published) {
        auto canonical = reopenExact(path_, replacementIdentity, replacementInfo);
        file_           = std::move(canonical);
        info_           = replacementInfo;
        tailClean_      = true;
        cleanupAfterCanonical();
        return info_;
    }

    std::string directRecoveryFailure;
    try {
        // Every non-published outcome may still have left D at the exact old
        // object. Prove that before consulting B; the outcome itself is never
        // cleanup or restoration authority.
        file_ = reopenExact(path_, sourceIdentity, sourceInfo);
    }
    catch (const std::exception &restoreError) {
        directRecoveryFailure = restoreError.what();
    }
    catch (...) {
        directRecoveryFailure = "unknown canonical WAL validation failure";
    }

    if (!file_) {
        try {
            file_ = restoreOldFromBackup();
        }
        catch (const std::exception &restoreError) {
            std::string detail = directRecoveryFailure.empty()
                                   ? std::string()
                                   : "; canonical validation failed: " + directRecoveryFailure;
            fail("checkpoint replacement requires recovery after " + replacementError + detail
                 + "; recovery artifacts were preserved: " + restoreError.what());
        }
        catch (...) {
            fail("checkpoint replacement requires recovery after " + replacementError
                 + "; recovery artifacts were preserved after an unknown restoration failure");
        }
    }

    // Failure cleanup is authorized only by the exact old object/header/tip
    // proof above. A sharing failure can leave the temporary file in place.
    cleanupAfterCanonical();
    fail("checkpoint recoverable replacement failed: " + replacementError);
}

void DBWAL::requireWritable() const
{
    if (access_ != Access::ReadWrite || !file_)
        fail("operation requires a retained writable WAL handle");
    if (appendFailed_)
        fail("an earlier append failed; reopen is required before further writes");
}

void DBWAL::repairTailIfNeeded()
{
    requireWritable();
    if (tailClean_)
        return;
    file_->validateHeader(path_, uuid_, info_.baseLSN);
    DBWALScanResult current = scanWAL(path_, uuid_, false, 0, nullptr);
    file_->validateScan(path_, uuid_, current);
    if (current.ignoredTornTail) {
        file_->truncate(path_, current.lastValidOffset);
        current.ignoredTornTail = false;
    }
    file_->validateCurrent(path_, uuid_, current.baseLSN, current.lastValidOffset);
    info_ = current;
    tailClean_ = true;
}

}  // namespace Database
