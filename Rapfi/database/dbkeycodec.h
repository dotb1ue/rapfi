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
#include <string_view>

namespace Database::DBKeyCodec {

/// rule:u8, width:u8, height:u8, totalStones:u16BE, raw stone bytes,
/// (blackCount << 1 | sideToMove):u16BE. Unsigned byte order is exactly
/// databaseKeyCompare order throughout the accepted key domain.
constexpr size_t HeaderSize     = 5;
constexpr size_t MaterialSize   = 2;
constexpr size_t MinEncodedSize = HeaderSize + MaterialSize;
constexpr size_t MaxEncodedSize = MinEncodedSize + 2 * MAX_BOARD_SIZE * MAX_BOARD_SIZE;

size_t encodedSize(const DBKey &key) noexcept;
size_t encodedSize(const DBKeyView &key) noexcept;
bool   encode(const DBKey &key, uint8_t *output, size_t outputSize) noexcept;
bool   encode(const DBKeyView &key, uint8_t *output, size_t outputSize) noexcept;

/// Comparison bounds use the same layout, admitting dimensions 0..127, up to
/// MAX_MOVES stones and raw coordinate bytes without board geometry checks.
/// Stored keys retain the stricter encodedSize/encode/decode/validate domain.
constexpr size_t MaxBoundEncodedSize = MinEncodedSize + 2 * MAX_MOVES;
size_t boundEncodedSize(const DBKey &key) noexcept;
size_t boundEncodedSize(const DBKeyView &key) noexcept;
bool   encodeBound(const DBKey &key, uint8_t *output, size_t outputSize) noexcept;
bool   encodeBound(const DBKeyView &key, uint8_t *output, size_t outputSize) noexcept;
bool   validateBound(std::string_view encoded) noexcept;

/// Failure leaves the destination unchanged. decodeView borrows input.
bool decode(const uint8_t *input, size_t inputSize, DBKey &key) noexcept;
bool decodeView(const uint8_t *input, size_t inputSize, DBKeyView &key) noexcept;
bool validate(std::string_view encoded) noexcept;

/// Internal complete-page admission: the first sharedPrefixBytes bytes must have
/// been copied from the immediately preceding fully validated key. Zero requires
/// full validation; current layout, scalar fields and material are always checked.
bool validateWithTrustedPrefix(std::string_view encoded, size_t sharedPrefixBytes) noexcept;

/// Does not validate; callers must admit or decode keys before comparison.
int compare(std::string_view lhs, std::string_view rhs) noexcept;

}  // namespace Database::DBKeyCodec
