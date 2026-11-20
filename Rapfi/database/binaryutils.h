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

#include <cstddef>
#include <cstdint>
#include <limits>

/// Little-endian field access and overflow-checked size arithmetic shared by
/// the database file formats.
namespace Database::Binary {

inline uint16_t readU16(const uint8_t *p) noexcept
{
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t readU32(const uint8_t *p) noexcept
{
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t readU64(const uint8_t *p) noexcept
{
    return uint64_t(readU32(p)) | (uint64_t(readU32(p + 4)) << 32);
}

inline void writeU16(uint8_t *p, uint16_t value) noexcept
{
    p[0] = uint8_t(value);
    p[1] = uint8_t(value >> 8);
}

inline void writeU32(uint8_t *p, uint32_t value) noexcept
{
    p[0] = uint8_t(value);
    p[1] = uint8_t(value >> 8);
    p[2] = uint8_t(value >> 16);
    p[3] = uint8_t(value >> 24);
}

inline void writeU64(uint8_t *p, uint64_t value) noexcept
{
    writeU32(p, uint32_t(value));
    writeU32(p + 4, uint32_t(value >> 32));
}

inline bool checkedAdd(uint64_t lhs, uint64_t rhs, uint64_t &result) noexcept
{
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs)
        return false;
    result = lhs + rhs;
    return true;
}

inline bool checkedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result) noexcept
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs)
        return false;
    result = lhs * rhs;
    return true;
}

inline bool checkedToSize(uint64_t value, size_t &result) noexcept
{
    if (value > std::numeric_limits<size_t>::max())
        return false;
    result = static_cast<size_t>(value);
    return true;
}

inline bool checkedAddSize(size_t lhs, size_t rhs, size_t &result) noexcept
{
    if (rhs > std::numeric_limits<size_t>::max() - lhs)
        return false;
    result = lhs + rhs;
    return true;
}

}  // namespace Database::Binary
