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

#include "dbstorage.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>

namespace Database::YXDBFormat {

enum class Container : uint8_t {
    Raw,
    LZ4Frame,
};

enum class WireFormat : uint8_t {
    Legacy,
    V2,
};

constexpr uint32_t LZ4FrameMagic      = 0x184d2204u;
constexpr uint64_t MaxDataRecordCount = uint64_t(UINT32_MAX) - 1;
constexpr size_t   MaxTextLength       = MaxRecordTextLength;

constexpr bool isReservedRawCount(uint32_t declaredCount) noexcept
{
    return declaredCount == LZ4FrameMagic || (declaredCount & 0xfffffff0u) == 0x184d2a50u;
}

uint32_t checkedHeaderRecordCount(Container container, uint64_t dataRecordCount);

struct ReadResult
{
    Container   container           = Container::Raw;
    WireFormat  format              = WireFormat::Legacy;
    uint64_t    declaredRecordCount = 0;  ///< Includes metadata pseudo-records.
    uint64_t    dataRecordCount     = 0;  ///< Includes duplicates, in source order.
    uint64_t    metadataRecordCount = 0;
    bool        hasUTF8Metadata     = false;
    std::string metadataText;  ///< Last metadata text, without the five-byte prefix.
    uint64_t    logicalBytes  = 0;
    uint64_t    physicalBytes = 0;
};

struct WriteResult
{
    Container container       = Container::LZ4Frame;
    uint64_t  dataRecordCount = 0;
    uint64_t  logicalBytes    = 0;
    uint64_t  physicalBytes   = 0;
};

class FormatError : public DBStorageError
{
public:
    explicit FormatError(std::string message) : DBStorageError(std::move(message)) {}
};

/// The key view and record are valid only for the duration of the callback. The
/// source record index includes metadata pseudo-records and therefore preserves
/// the physical first-occurrence order needed by import duplicate handling.
using RecordVisitor =
    std::function<void(uint64_t sourceRecordIndex, const DBKeyView &, const DBRecord &)>;

/// Read and validate one complete raw YXDB stream or one complete checksummed
/// LZ4 frame. No ordering requirement is imposed on ordinary records. Metadata
/// is validated and reported but is not delivered to the ordinary-record visitor.
/// Legacy and declared V2 use the current YXDB loader's metadata, color, pass,
/// partial-record and normalization rules. Legacy text without UTF8 metadata is
/// converted with the configured code page. Coordinates are never sorted or
/// deduplicated. Callbacks may precede a later failure; publish only after success.
ReadResult read(std::istream        &source,
                const RecordVisitor &visit               = {},
                uint16_t             legacyFileCodePage  = 0);

/// Validate the complete recovery candidate, verifying any checksums its frame declares.
void validateRecoveryInput(std::istream &source);

/// True exactly when a key fits the current V2 Compact/Extended key domain.
bool isExpressible(const DBKeyView &key) noexcept;

/// Validate one record without truncation. A NULL label with payload is
/// normalized to NONE by add(), as on current storage admission.
void validateRecordForWrite(const DBKeyView &key, const DBRecord &record);

/// Streaming writer for a caller-owned staging stream. The expected count must
/// be known, but does not require materializing or preflighting a whole book.
/// The count is checked against the V2 uint32 header before any output is written.
/// Raw output also rejects counts reserved for LZ4 container discrimination.
/// add() validates each emitted record; finish() verifies the exact emitted count
/// and completes the frame. Destruction never finalizes unfinished/failed output.
/// Output is always V2, with the existing default LZ4 compression level 3.
class Writer
{
public:
    Writer(std::ostream &destination,
           Container     container,
           uint64_t      expectedDataRecordCount,
           int           compressionLevel = 3);
    ~Writer();

    Writer(const Writer &)            = delete;
    Writer(Writer &&)                 = delete;
    Writer &operator=(const Writer &) = delete;
    Writer &operator=(Writer &&)      = delete;

    void        add(const DBKeyView &key, const DBRecord &record);
    WriteResult finish();

private:
    class Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Database::YXDBFormat
