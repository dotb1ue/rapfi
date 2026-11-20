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

/// Validate the complete recovery candidate, verifying any checksums its frame declares.
void validateRecoveryInput(std::istream &source);

/// True exactly when a key fits the current V2 Compact/Extended key domain.
bool isExpressible(const DBKeyView &key) noexcept;

}  // namespace Database::YXDBFormat
