#pragma once

#include "binaryutils.h"
#include "dbtypes.h"

#include <cstring>
#include <string_view>

namespace Database::YXDBWire {

constexpr std::string_view UTF8Metadata = "charset=\"UTF-8\"";
constexpr std::string_view V2Metadata   = "charset=\"UTF-8\"\nformat_version=2";

inline bool isMetadataKey(const uint8_t *bytes, uint16_t size)
{
    return size == 3 && bytes[0] == 0 && bytes[1] == 0 && bytes[2] == 0;
}

inline bool isMetadataField(std::string_view line, std::string_view field)
{
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string_view::npos)
        return false;
    line.remove_prefix(first);
    if (line.front() == '"' || line.front() == '\'')
        line.remove_prefix(1);
    if (line.substr(0, field.size()) != field)
        return false;
    if (line.size() == field.size())
        return true;
    const char next = line[field.size()];
    return next != '_' && next != '-'
           && !(next >= 'a' && next <= 'z') && !(next >= 'A' && next <= 'Z')
           && !(next >= '0' && next <= '9');
}

struct FormatDeclaration
{
    bool present = false, valid = false;
};

inline FormatDeclaration parseFormatDeclaration(std::string_view text)
{
    FormatDeclaration result;
    bool valid = text.substr(0, text.find('\n')) == UTF8Metadata;
    bool first = true;
    while (!text.empty()) {
        const size_t newline = text.find('\n');
        const std::string_view line = text.substr(0, newline);
        if (isMetadataField(line, "format_version")) {
            if (result.present || line != "format_version=2")
                valid = false;
            result.present = true;
        }
        else if (!first && isMetadataField(line, "charset"))
            valid = false;
        first = false;
        if (newline == std::string_view::npos)
            break;
        text.remove_prefix(newline + 1);
    }
    result.valid = result.present && valid;
    return result;
}

enum class WireKeyError : uint8_t {
    None, Empty, Length, Rule, BoardSize, StoneCount, PassLayout, BlackPos, WhitePos,
    UndeclaredFormat, Layout
};

inline const char *wireKeyErrorMessage(WireKeyError error)
{
    switch (error) {
    case WireKeyError::Empty: return "with empty key";
    case WireKeyError::Length: return "with invalid key length";
    case WireKeyError::Rule: return "with unsupported wire rule";
    case WireKeyError::BoardSize: return "with invalid board size";
    case WireKeyError::StoneCount: return "with invalid number of stones";
    case WireKeyError::PassLayout: return "with invalid pass layout";
    case WireKeyError::BlackPos: return "with invalid black pos";
    case WireKeyError::WhitePos: return "with invalid white pos";
    case WireKeyError::UndeclaredFormat: return "with tagged key without a format declaration";
    case WireKeyError::Layout: return "with unsupported key layout";
    default: return "";
    }
}

struct ParsedWireKey
{
    Rule rule = FREESTYLE;
    int8_t boardWidth = 0, boardHeight = 0;
    Color sideToMove = BLACK;
    uint16_t numEntries = 0, numBlackStones = 0, numWhiteStones = 0;
    uint8_t stonesOffset = 3;
    bool sawPass = false;
    WireKeyError error = WireKeyError::None;
};

inline ParsedWireKey parseWireKey(const uint8_t *bytes, uint16_t size, bool v2)
{
    ParsedWireKey key;
    if (!size) {
        key.error = WireKeyError::Empty;
        return key;
    }
    const unsigned layout = bytes[0] >> 4;
    if (v2 ? layout != 1 && layout != 2 : layout != 0) {
        key.error = v2 ? WireKeyError::Layout : WireKeyError::UndeclaredFormat;
        return key;
    }
    switch (bytes[0] & 0xf) {
    case 0: key.rule = FREESTYLE; break;
    case 1: key.rule = STANDARD; break;
    case 2: key.rule = RENJU; break;
    default:
        key.error = WireKeyError::Rule;
        return key;
    }
    key.stonesOffset = v2 && layout == 2 ? 5 : 3;
    if (size < key.stonesOffset || ((size - key.stonesOffset) & 1)) {
        key.error = WireKeyError::Length;
        return key;
    }
    key.boardWidth = (int8_t)bytes[1];
    key.boardHeight = (int8_t)bytes[2];
    if ((unsigned)key.boardWidth > MAX_BOARD_SIZE
        || (unsigned)key.boardHeight > MAX_BOARD_SIZE) {
        key.error = WireKeyError::BoardSize;
        return key;
    }
    key.numEntries = (size - key.stonesOffset) / 2;
    const int area = int(key.boardWidth) * int(key.boardHeight);
    if (key.numEntries > MAX_MOVES || key.numEntries > area + !v2) {
        key.error = WireKeyError::StoneCount;
        return key;
    }
    uint16_t blackEntries = (key.numEntries + 1) / 2;
    uint16_t whiteEntries = key.numEntries / 2;
    key.sideToMove = blackEntries == whiteEntries ? BLACK : WHITE;
    if (v2 && layout == 2) {
        const uint16_t state = Binary::readU16(bytes + 3);
        blackEntries = state >> 1;
        if (blackEntries > key.numEntries) {
            key.error = WireKeyError::StoneCount;
            return key;
        }
        whiteEntries = key.numEntries - blackEntries;
        key.sideToMove = state & 1 ? WHITE : BLACK;
    }
    uint16_t count = 0;
    for (uint16_t i = 0; i < blackEntries; i++) {
        const size_t offset = key.stonesOffset + 2 * i;
        const int8_t x = (int8_t)bytes[offset];
        const int8_t y = (int8_t)bytes[offset + 1];
        if (!v2 && x == -1 && y == -1) {
            if (key.sawPass || i + 1 != blackEntries) {
                key.error = WireKeyError::PassLayout;
                return key;
            }
            key.sawPass = true;
            break;
        }
        if (x < 0 || y < 0 || x >= key.boardWidth || y >= key.boardHeight) {
            key.error = WireKeyError::BlackPos;
            return key;
        }
        count++;
    }
    key.numBlackStones = count;
    for (uint16_t i = 0; i < whiteEntries; i++) {
        const size_t offset = key.stonesOffset + 2 * (blackEntries + i);
        const int8_t x = (int8_t)bytes[offset];
        const int8_t y = (int8_t)bytes[offset + 1];
        if (!v2 && x == -1 && y == -1) {
            if (key.sawPass || i + 1 != whiteEntries) {
                key.error = WireKeyError::PassLayout;
                return key;
            }
            key.sawPass = true;
            break;
        }
        if (x < 0 || y < 0 || x >= key.boardWidth || y >= key.boardHeight) {
            key.error = WireKeyError::WhitePos;
            return key;
        }
        count++;
    }
    key.numWhiteStones = count - key.numBlackStones;
    if (!v2 && key.numEntries > area && !key.sawPass)
        key.error = WireKeyError::PassLayout;
    return key;
}

struct ParsedWireRecord
{
    ParsedWireKey key;
    DBLabel label = DBLabel(0);
    DBValue value = 0;
    DBDepthBound depthbound = 0;
    bool metadata = false, utf8 = false;
    FormatDeclaration declaration;
};

inline void parseWireRecord(ParsedWireRecord &record, const uint8_t *bytes, uint16_t size, bool v2)
{
    if (!v2 && !record.key.boardWidth && !record.key.boardHeight && size >= 5) {
        const std::string_view text {reinterpret_cast<const char *>(bytes + 5), size_t(size - 5)};
        record.declaration = parseFormatDeclaration(text);
        if (size >= 5 + UTF8Metadata.size() || record.declaration.present) {
            record.metadata = true;
            record.utf8 = text.substr(0, UTF8Metadata.size()) == UTF8Metadata;
            return;
        }
    }
    record.label = size > 0 ? static_cast<DBLabel>((int8_t)bytes[0]) : DBLabel(0);
    if (size > 2)
        record.value = static_cast<DBValue>(Binary::readU16(bytes + 1));
    if (size > 4)
        record.depthbound = static_cast<DBDepthBound>(Binary::readU16(bytes + 3));
}

inline void compactWirePass(const ParsedWireKey &key, const uint8_t *bytes, uint8_t *stones)
{
    std::memcpy(stones, bytes + 3, 2 * key.numBlackStones);
    std::memcpy(stones + 2 * key.numBlackStones,
                bytes + 3 + 2 * ((key.numEntries + 1) / 2),
                2 * key.numWhiteStones);
}

}  // namespace Database::YXDBWire
