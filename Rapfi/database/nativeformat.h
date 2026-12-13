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

#include "binaryutils.h"
#include "dbtypes.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace Database::NativeFormat {

inline constexpr std::array<uint8_t, 8> SuperblockMagic = {'R', 'P', 'F', 'S', 'E', 'G', '3', 0};
inline constexpr std::array<uint8_t, 8> FooterMagic     = {'R', 'P', 'F', 'S', 'E', 'F', '3', 0};
constexpr uint16_t VersionMajor = 3;
constexpr uint16_t VersionMinor = 0;
constexpr size_t SuperblockSize = 4096;
constexpr size_t FooterSize = 4096;
constexpr size_t MetadataChecksumOffset = SuperblockSize - sizeof(uint32_t);
constexpr uint32_t DefaultPageSize = 16 * 1024;
constexpr uint32_t MinimumPageSize = 4 * 1024;
constexpr uint32_t MaximumPageSize = 64 * 1024;
constexpr uint16_t RestartInterval = 32;
constexpr uint32_t PageHeaderSize = 64;
// An entry starts with LEB128 shared and suffix lengths of its stored key and a flag byte,
// followed by only the fields its flags select, in order: explicit label, value, zigzag LEB128
// depthbound and LEB128 text length. The stored key suffix and the text come last. Every record
// has exactly one encoding, and an entry that is not a restart shares the whole common prefix
// of its stored key and the previous stored key.
constexpr uint32_t PageEntryMinHeaderSize = 3;
constexpr uint32_t PageEntryMaxHeaderSize = 14;
constexpr uint8_t EntryLabelMask = 0x07;
constexpr uint8_t EntryLabelExplicit = 7;
constexpr uint8_t EntryTextFlag = 0x08;
constexpr uint8_t EntryValueShift = 4;
constexpr uint8_t EntryValueMask = 0x07;
constexpr uint8_t EntryDepthboundFlag = 0x80;
// Modes below EntryValueMatePositive store no value bytes. The mate modes store a LEB128
// distance from EntryMateValue that is below EntryMateDistanceLimit.
constexpr uint8_t EntryValueZero = 0;
constexpr uint8_t EntryValueCommonPositive = 1;
constexpr uint8_t EntryValueCommonNegative = 2;
constexpr uint8_t EntryValueMatePositive = 3;
constexpr uint8_t EntryValueMateNegative = 4;
constexpr uint8_t EntryValueExplicit = 5;
constexpr int EntryCommonValue = 10000;
constexpr int EntryMateValue = 30000;
constexpr int EntryMateDistanceLimit = 16384;
// A stored key on a board no larger than this in either dimension holds each stone as one
// x << 4 | y byte instead of the canonical coordinate pair. The header and material bytes are
// unchanged, so stored keys keep the canonical key order.
constexpr uint8_t PackedKeyMaxBoardSize = 16;
// Page cuts, segment rollover and page reuse charge each entry this fixed header plus its
// canonical key suffix and text, so boundaries do not depend on the stored entry encoding.
// A page also ends before its stored entries would exceed the page size. Only a non-restart
// entry with a maximum-size header, which needs a text of at least 16 KiB, can exceed its
// charge, by one byte, so this cut differs only on pages larger than DefaultPageSize.
constexpr uint32_t PageWorkEntryHeaderSize = 13;
constexpr uint32_t PageChecksumOffset = 36;
constexpr uint32_t DirectoryHeaderSize = 40;
constexpr uint32_t DirectoryEntryHeaderSize = 32;
constexpr uint32_t DirectoryFooterSize = 8;
constexpr uint32_t MaxTextLength = MaxRecordTextLength;
constexpr uint32_t MaxOversizedPageSize = 68 * 1024;
constexpr uint64_t MaxDirectorySize = 4 * 1024 * 1024;
constexpr uint32_t PageFlagOversized = 1;
constexpr uint32_t ChecksumCRC32C = 1;

using Binary::checkedAdd;
using Binary::checkedAddSize;
using Binary::checkedMultiply;
using Binary::checkedToSize;
using Binary::readU16;
using Binary::readU32;
using Binary::readU64;
using Binary::writeU16;
using Binary::writeU32;
using Binary::writeU64;

uint32_t crc32c(const uint8_t *data, size_t size) noexcept;
uint32_t crc32cWithZeroedRange(const uint8_t *data, size_t size,
                             size_t zeroOffset, size_t zeroLength) noexcept;
bool isSupportedPageSize(uint32_t pageSize) noexcept;

}  // namespace Database::NativeFormat
