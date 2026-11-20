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

#include "dbkeycodec.h"

#include <cstring>
#include <limits>
#include <type_traits>

namespace Database::DBKeyCodec {
namespace {

static_assert(MAX_MOVES <= (std::numeric_limits<uint16_t>::max() >> 1),
              "The color split and side to move must fit the key suffix");
static_assert(sizeof(StonePos) == 2 && alignof(StonePos) == 1
                  && std::is_trivially_copyable<StonePos>::value,
              "Borrowed key coordinates require packed byte pairs");

uint16_t readBE(const uint8_t *p) noexcept
{
    return (uint16_t(p[0]) << 8) | p[1];
}

void writeBE(uint8_t *p, uint16_t value) noexcept
{
    p[0] = uint8_t(value >> 8);
    p[1] = uint8_t(value);
}

bool valid(const DBKeyView &key, size_t trustedCoordinates = 0) noexcept
{
    if ((unsigned)key.rule >= RULE_NB || (unsigned)key.boardWidth > MAX_BOARD_SIZE
        || (unsigned)key.boardHeight > MAX_BOARD_SIZE || (unsigned)key.sideToMove >= SIDE_NB)
        return false;
    const size_t count = size_t(key.numBlackStones) + key.numWhiteStones;
    if (count > MAX_MOVES || count > size_t(key.boardWidth) * size_t(key.boardHeight)
        || (count && !key.stones))
        return false;
    for (size_t i = trustedCoordinates; i < count; ++i) {
        const StonePos &stone = key.stones[i];
        if (stone.x < 0 || stone.y < 0 || stone.x >= key.boardWidth || stone.y >= key.boardHeight)
            return false;
    }
    return true;
}

bool validBound(const DBKeyView &key) noexcept
{
    if ((unsigned)key.rule >= RULE_NB || (unsigned)key.boardWidth > 127
        || (unsigned)key.boardHeight > 127 || (unsigned)key.sideToMove >= SIDE_NB)
        return false;
    const size_t count = size_t(key.numBlackStones) + key.numWhiteStones;
    return count <= MAX_MOVES && (!count || key.stones);
}

bool encodeLayout(const DBKeyView &key, uint8_t *output, size_t outputSize, size_t size) noexcept
{
    if (!size || !output || outputSize < size)
        return false;
    output[0] = uint8_t(key.rule);
    output[1] = uint8_t(key.boardWidth);
    output[2] = uint8_t(key.boardHeight);
    writeBE(output + 3, uint16_t(key.numStones()));
    if (key.numStones())
        std::memcpy(output + HeaderSize, key.stones, 2 * size_t(key.numStones()));
    writeBE(output + size - MaterialSize,
            uint16_t((key.numBlackStones << 1) | unsigned(key.sideToMove)));
    return true;
}

bool decodeLayout(const uint8_t *input, size_t inputSize, size_t maximumSize,
                  DBKeyView &key) noexcept
{
    if (!input || inputSize < MinEncodedSize || inputSize > maximumSize)
        return false;
    const uint16_t count = readBE(input + 3);
    if (count > MAX_MOVES || inputSize != MinEncodedSize + 2 * size_t(count))
        return false;
    const uint16_t split = readBE(input + inputSize - MaterialSize);
    const uint16_t black = split >> 1;
    if (black > count)
        return false;
    key = {Rule(input[0]), int8_t(input[1]), int8_t(input[2]),
           Color(split & 1), black, uint16_t(count - black),
           reinterpret_cast<const StonePos *>(input + HeaderSize)};
    return true;
}

}  // namespace

size_t encodedSize(const DBKey &key) noexcept { return encodedSize(keyView(key)); }

size_t encodedSize(const DBKeyView &key) noexcept
{
    return valid(key) ? MinEncodedSize + 2 * size_t(key.numStones()) : 0;
}

bool encode(const DBKey &key, uint8_t *output, size_t outputSize) noexcept
{
    return encode(keyView(key), output, outputSize);
}

bool encode(const DBKeyView &key, uint8_t *output, size_t outputSize) noexcept
{
    return encodeLayout(key, output, outputSize, encodedSize(key));
}

size_t boundEncodedSize(const DBKey &key) noexcept { return boundEncodedSize(keyView(key)); }

size_t boundEncodedSize(const DBKeyView &key) noexcept
{
    return validBound(key) ? MinEncodedSize + 2 * size_t(key.numStones()) : 0;
}

bool encodeBound(const DBKey &key, uint8_t *output, size_t outputSize) noexcept
{
    return encodeBound(keyView(key), output, outputSize);
}

bool encodeBound(const DBKeyView &key, uint8_t *output, size_t outputSize) noexcept
{
    return encodeLayout(key, output, outputSize, boundEncodedSize(key));
}

bool validateBound(std::string_view encoded) noexcept
{
    DBKeyView decoded;
    return decodeLayout(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(),
                        MaxBoundEncodedSize, decoded)
           && validBound(decoded);
}

bool decodeView(const uint8_t *input, size_t inputSize, DBKeyView &key) noexcept
{
    DBKeyView decoded;
    if (!decodeLayout(input, inputSize, MaxEncodedSize, decoded) || !valid(decoded))
        return false;
    key = decoded;
    return true;
}

bool decode(const uint8_t *input, size_t inputSize, DBKey &key) noexcept
{
    DBKeyView decoded;
    if (!decodeView(input, inputSize, decoded))
        return false;
    key.rule = decoded.rule;
    key.boardWidth = decoded.boardWidth;
    key.boardHeight = decoded.boardHeight;
    key.sideToMove = decoded.sideToMove;
    key.numBlackStones = decoded.numBlackStones;
    key.numWhiteStones = decoded.numWhiteStones;
    if (decoded.numStones())
        std::memcpy(key.stones, decoded.stones, 2 * size_t(decoded.numStones()));
    return true;
}

bool validate(std::string_view encoded) noexcept
{
    DBKeyView decoded;
    return decodeView(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(), decoded);
}

bool validateWithTrustedPrefix(std::string_view encoded, size_t sharedPrefixBytes) noexcept
{
    DBKeyView decoded;
    if (sharedPrefixBytes > encoded.size()
        || !decodeLayout(reinterpret_cast<const uint8_t *>(encoded.data()), encoded.size(),
                         MaxEncodedSize, decoded))
        return false;
    const size_t trustedCoordinates =
        sharedPrefixBytes < HeaderSize
            ? 0
            : std::min((sharedPrefixBytes - HeaderSize) / sizeof(StonePos),
                       size_t(decoded.numStones()));
    return valid(decoded, trustedCoordinates);
}

int compare(std::string_view lhs, std::string_view rhs) noexcept
{
    const size_t length = std::min(lhs.size(), rhs.size());
    const int result = length ? std::memcmp(lhs.data(), rhs.data(), length) : 0;
    return result ? result : (lhs.size() > rhs.size()) - (lhs.size() < rhs.size());
}

}  // namespace Database::DBKeyCodec
