/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2022  Rapfi developers
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Tuning {

/// Streaming CRC32 for the encoded bytes of policy traces and prepared shards.
class Crc32
{
public:
    void byte(uint8_t value) { state = (state >> 8) ^ table()[(state ^ value) & 0xffU]; }

    void addBytes(const void *data, size_t size)
    {
        const auto *bytes = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; i++)
            byte(bytes[i]);
    }

    uint32_t value() const { return state ^ 0xffffffffU; }

private:
    static const std::array<uint32_t, 256> &table()
    {
        static const std::array<uint32_t, 256> values = [] {
            std::array<uint32_t, 256> result {};
            for (uint32_t i = 0; i < result.size(); i++) {
                uint32_t value = i;
                for (int bit = 0; bit < 8; bit++)
                    value = (value >> 1) ^ (0xedb88320U & (0U - (value & 1U)));
                result[i] = value;
            }
            return result;
        }();
        return values;
    }

    uint32_t state = 0xffffffffU;
};

}  // namespace Tuning
