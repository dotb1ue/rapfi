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

#include "nativeformat.h"

#include <cstring>
#include <simde/x86/sse4.2.h>

namespace {

constexpr uint32_t CRC32CPolynomial = 0x82F63B78u;

const std::array<uint32_t, 256> &crcTable() noexcept
{
    static const std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> values {};
        for (uint32_t i = 0; i < values.size(); i++) {
            uint32_t crc = i;
            for (int bit = 0; bit < 8; bit++)
                crc = (crc >> 1) ^ ((crc & 1) ? CRC32CPolynomial : 0);
            values[i] = crc;
        }
        return values;
    }();
    return table;
}

[[maybe_unused]] uint32_t
updateCRC32CScalar(uint32_t crc, const uint8_t *data, size_t size) noexcept
{
    const auto &table = crcTable();
    for (size_t i = 0; i < size; i++)
        crc = table[(crc ^ data[i]) & 0xff] ^ (crc >> 8);
    return crc;
}

#if (defined(SIMDE_X86_SSE4_2_NATIVE)                                           \
     || (defined(SIMDE_ARM_NEON_A64V8_NATIVE) && defined(__ARM_FEATURE_CRC32))) \
    && SIMDE_ENDIAN_ORDER == SIMDE_ENDIAN_LITTLE
uint32_t updateCRC32C(uint32_t crc, const uint8_t *data, size_t size) noexcept
{
    #if (defined(SIMDE_X86_SSE4_2_NATIVE) && defined(SIMDE_ARCH_AMD64)) \
        || (defined(SIMDE_ARM_NEON_A64V8_NATIVE) && defined(__ARM_FEATURE_CRC32))
    while (size >= sizeof(uint64_t)) {
        uint64_t value;
        std::memcpy(&value, data, sizeof(value));
        crc = static_cast<uint32_t>(simde_mm_crc32_u64(crc, value));
        data += sizeof(value);
        size -= sizeof(value);
    }
    #endif
    while (size >= sizeof(uint32_t)) {
        uint32_t value;
        std::memcpy(&value, data, sizeof(value));
        crc = simde_mm_crc32_u32(crc, value);
        data += sizeof(value);
        size -= sizeof(value);
    }
    while (size--)
        crc = simde_mm_crc32_u8(crc, *data++);
    return crc;
}
#else
uint32_t updateCRC32C(uint32_t crc, const uint8_t *data, size_t size) noexcept
{
    return updateCRC32CScalar(crc, data, size);
}
#endif

}  // namespace

namespace Database::NativeFormat {

uint32_t crc32c(const uint8_t *data, size_t size) noexcept
{
    if (!data && size != 0)
        return 0;
    return ~updateCRC32C(~uint32_t(0), data, size);
}

uint32_t crc32cWithZeroedRange(const uint8_t *data,
                               size_t         size,
                               size_t         zeroOffset,
                               size_t         zeroLength) noexcept
{
    if ((!data && size != 0) || zeroOffset > size || zeroLength > size - zeroOffset)
        return 0;
    if (size == 0)
        return 0;

    uint32_t crc = updateCRC32C(~uint32_t(0), data, zeroOffset);
    for (size_t i = 0; i < zeroLength; i++) {
        const uint8_t zero = 0;
        crc                = updateCRC32C(crc, &zero, 1);
    }
    crc = updateCRC32C(crc, data + zeroOffset + zeroLength, size - zeroOffset - zeroLength);
    return ~crc;
}

bool isSupportedPageSize(uint32_t pageSize) noexcept
{
    return pageSize >= MinimumPageSize && pageSize <= MaximumPageSize
           && (pageSize & (pageSize - 1)) == 0;
}

}  // namespace Database::NativeFormat
