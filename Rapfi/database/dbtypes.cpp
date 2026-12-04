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

#include "dbtypes.h"

#include "../eval/scoretables.h"
#include "../core/utils.h"

#include <map>

namespace {

constexpr char coordToHex(int coord)
{
    return coord < 10 ? '0' + coord : 'A' + coord - 10;
}
constexpr int hexToCoord(char hex)
{
    return hex <= '9' ? hex - '0' : hex - 'A' + 10;
}

constexpr char BoardTextHeader[] = "@BTXT@";
constexpr size_t HeaderLength = sizeof(BoardTextHeader) - 1;

size_t boardTextEnd(std::string_view text)
{
    return std::min(text.find('\b'), text.size());
}

std::string_view boardTextBody(std::string_view text)
{
    return text.substr(HeaderLength, boardTextEnd(text) - HeaderLength);
}

std::string_view nextBoardTextRow(std::string_view &body)
{
    while (!body.empty()) {
        const size_t end = body.find('\n');
        const auto   row = body.substr(0, end);
        body.remove_prefix(end == std::string_view::npos ? body.size() : end + 1);
        if (row.size() > 2)
            return row;
    }
    return {};
}

bool boardTextRowMatches(std::string_view row, Pos pos)
{
    // Compare decoded coordinates before packing, which can alias malformed coordinates.
    return hexToCoord(row[0]) == pos.x() && hexToCoord(row[1]) == pos.y();
}

Pos boardTextRowPos(std::string_view row)
{
    return Pos {hexToCoord(row[0]), hexToCoord(row[1])};
}

std::string_view stripLegacyBoardTextNul(std::string_view row)
{
    // Early writers could append a trailing NUL to a row.
    if (row.back() == '\0')
        row.remove_suffix(1);
    return row;
}

}  // namespace

namespace Database {

std::string DBRecord::comment() const
{
    size_t start = 0;
    // Skip special board text segment at beginning
    if (hasBoardText()) {
        start = text.find('\b');
        if (start == std::string::npos)
            return {};  // empty comment
        start++;        // skip '\b'
    }

    std::string cmt = text.substr(start);
    // Replace all '\b' in the comment with '\n' for display
    return replaceAll(cmt, "\b", "\n");
}

void DBRecord::setComment(std::string comment)
{
    // Delete all comments in text excluding special board text segment
    if (hasBoardText()) {
        size_t start = text.find('\b');
        if (start != std::string::npos)
            text.erase(start, text.size() - start);
    }
    else
        text.clear();

    // Replace CRLF to LF in comment text for consistency
    trimInplace(replaceAll(comment, "\r\n", "\n"));
    if (comment.empty())
        return;

    if (!text.empty())
        text.push_back('\b');
    // Use null-terminated string here to remove extra '\0'
    text.append(comment.c_str());
}

bool DBRecord::hasBoardText() const
{
    return text.rfind(BoardTextHeader, 0) == 0;  // startswith
}

std::string DBRecord::boardText(Pos canonicalPos)
{
    if (!hasBoardText())
        return {};  // No board text is recorded

    auto body = boardTextBody(text);
    for (auto row = nextBoardTextRow(body); !row.empty(); row = nextBoardTextRow(body)) {
        if (boardTextRowMatches(row, canonicalPos))
            return std::string(row.substr(2));
    }

    return {};  // Did not find a board text
}

std::vector<std::pair<Pos, std::string_view>> DBRecord::getAllBoardTexts() const
{
    if (!hasBoardText())
        return {};  // No board text is recorded

    // A list of (Canonical Pos, Board Text) pairs
    std::vector<std::pair<Pos, std::string_view>> boardTexts;

    auto body = boardTextBody(text);
    for (auto row = nextBoardTextRow(body); !row.empty(); row = nextBoardTextRow(body))
        boardTexts.emplace_back(boardTextRowPos(row), row.substr(2));

    return boardTexts;
}

void DBRecord::setBoardText(Pos canonicalPos, std::string boardText)
{
    // Make sure no newlines or '\b' characters or whitespaces are in the text
    boardText.erase(std::remove_if(boardText.begin(),
                                   boardText.end(),
                                   [](unsigned char c) {
                                       return c == '\n' || c == '\r' || c == '\b'
                                              || std::isspace(c);
                                   }),
                    boardText.cend());

    std::string boardTextSegment = BoardTextHeader;
    size_t      boardTextCount   = 0;

    // Remove previous board text if it is recorded
    if (hasBoardText()) {
        auto   body                 = boardTextBody(text);
        size_t boardTextSegmentSize = HeaderLength + body.size();
        for (auto row = nextBoardTextRow(body); !row.empty(); row = nextBoardTextRow(body)) {
            if (!boardTextRowMatches(row, canonicalPos)) {
                boardTextSegment.append(stripLegacyBoardTextNul(row));
                boardTextSegment.push_back('\n');
                boardTextCount++;
            }
        }

        if (boardTextSegmentSize < text.size())
            boardTextSegmentSize++;           // Erase '\b'
        text.erase(0, boardTextSegmentSize);  // Remove board text segment
    }

    if (!boardText.empty()) {
        boardTextSegment.push_back(coordToHex(canonicalPos.x()));
        boardTextSegment.push_back(coordToHex(canonicalPos.y()));
        // Use null-terminated string here to remove extra '\0'
        boardTextSegment.append(boardText.c_str());
        boardTextCount++;
    }

    // Do not insert board text segment if no board text
    if (boardTextCount == 0)
        return;

    // Insert board text segment to text entry of this dbRecord
    if (text.empty())
        text = std::move(boardTextSegment);
    else {
        boardTextSegment.push_back('\b');
        text.insert(0, boardTextSegment);
    }
}

void DBRecord::clearAllBoardText()
{
    if (text.rfind(BoardTextHeader, 0) != 0)
        return;

    size_t boardTextSegmentSize = boardTextEnd(text);
    if (boardTextSegmentSize < text.size())
        boardTextSegmentSize++;           // Erase '\b'
    text.erase(0, boardTextSegmentSize);  // Remove board text segment
}

void DBRecord::copyBoardTextFrom(const DBRecord &rhs, bool overwrite)
{
    // If rhs has no board text, skip
    if (!rhs.hasBoardText())
        return;

    // If this has no board text, copy directly from rhs
    if (!hasBoardText()) {
        size_t boardTextSegmentSize = boardTextEnd(rhs.text);
        if (text.empty()) {
            text.assign(rhs.text, 0, boardTextSegmentSize);
        }
        else {
            text.insert(0, rhs.text, 0, boardTextSegmentSize);
            text.insert(boardTextSegmentSize, "\b");
        }
    }

    // Merge board texts position by position
    std::map<Pos, std::string> boardTextToMerge;

    // Get all positions in rhs that have board text
    {
        auto body = boardTextBody(rhs.text);
        for (auto row = nextBoardTextRow(body); !row.empty(); row = nextBoardTextRow(body))
            boardTextToMerge.emplace(boardTextRowPos(row), stripLegacyBoardTextNul(row));
    }

    std::string boardTextSegment = BoardTextHeader;
    size_t      boardTextCount   = 0;
    // Get all positions in this and remove either one according to overwrite flag
    {
        auto   body                 = boardTextBody(text);
        size_t boardTextSegmentSize = HeaderLength + body.size();
        for (auto row = nextBoardTextRow(body); !row.empty(); row = nextBoardTextRow(body)) {
            Pos  p             = boardTextRowPos(row);
            auto boardTextPair = stripLegacyBoardTextNul(row);

            if (auto it = boardTextToMerge.find(p); it != boardTextToMerge.end()) {
                if (overwrite)
                    boardTextSegment.append(it->second.c_str());
                else
                    boardTextSegment.append(boardTextPair);
                boardTextToMerge.erase(it);
            }
            else {
                boardTextSegment.append(boardTextPair);
            }
            boardTextSegment.push_back('\n');
            boardTextCount++;
        }

        if (boardTextSegmentSize < text.size())
            boardTextSegmentSize++;           // Erase '\b'
        text.erase(0, boardTextSegmentSize);  // Remove board text segment
    }

    // Add remaining board texts in rhs
    for (const auto &[p, boardText] : boardTextToMerge) {
        boardTextSegment.append(boardText.c_str());
        boardTextSegment.push_back('\n');
        boardTextCount++;
    }

    // Do not insert board text segment if no board text
    if (boardTextCount == 0)
        return;

    // Insert board text segment to text entry of this dbRecord
    if (text.empty())
        text = std::move(boardTextSegment);
    else {
        boardTextSegment.push_back('\b');
        text.insert(0, boardTextSegment);
    }
}

std::string DBRecord::displayLabel() const
{
    std::string displayLabel;

    if (label > 0) {
        displayLabel.push_back(label);

        if (label == LABEL_WIN || label == LABEL_LOSE) {
            Value mateValue = Value(-value);
            if (label == LABEL_WIN && mateValue > VALUE_MATE_IN_MAX_PLY
                || label == LABEL_LOSE && mateValue < VALUE_MATED_IN_MAX_PLY)
                displayLabel += std::to_string(mate_step(mateValue, -1));
            else
                displayLabel.push_back('*');
        }
    }
    else if (label == LABEL_NONE && bound() == BOUND_EXACT) {
        float winRate      = Evaluation::valueToWinRate(Value(-value));
        int   winRateLabel = std::clamp(int(winRate * 100), 0, 99);

        displayLabel = std::to_string(winRateLabel);
        displayLabel.push_back('%');
    }

    return displayLabel;
}

}  // namespace Database
