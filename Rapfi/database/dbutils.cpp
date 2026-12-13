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

#include "dbutils.h"

#include "../core/string.h"
#include "../game/board.h"
#include "../game/scopedmove.h"
#include "dbclient.h"
#include "dbconfig.h"
#include "dbsweep.h"
#include "renlib.h"

#include <exception>
#include <iomanip>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace Database;

void requireWritable(std::ostream &stream, const char *what)
{
    if (!stream)
        throw std::runtime_error(std::string("failed to write ") + what + " output");
}

bool isValidUTF8(std::string_view text)
{
    for (size_t index = 0; index < text.size();) {
        const auto lead = static_cast<unsigned char>(text[index++]);
        if (lead < 0x80)
            continue;
        if (lead < 0xC2 || lead > 0xF4)
            return false;

        const size_t continuationCount = lead < 0xE0 ? 1 : lead < 0xF0 ? 2 : 3;
        if (text.size() - index < continuationCount)
            return false;

        const auto second = static_cast<unsigned char>(text[index]);
        if ((lead == 0xE0 && second < 0xA0) || (lead == 0xED && second >= 0xA0)
            || (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second >= 0x90))
            return false;

        for (const size_t end = index + continuationCount; index < end; ++index) {
            if ((static_cast<unsigned char>(text[index]) & 0xC0) != 0x80)
                return false;
        }
    }
    return true;
}

std::string decodeRenlibText(std::string_view text)
{
    if (isValidUTF8(text))
        return std::string(text);
    return LegacyFileCPToUTF8(std::string(text), DatabaseCfg.legacyFileCodePage);
}

void copyDatabasePathToRoot(DBStorage &dbSrc, DBStorage &dbDst, Board &board, Rule rule)
{
    std::vector<Pos> path;
    path.reserve(board.ply());

    while (board.ply() > 0) {
        Pos move = board.getLastMove();
        path.push_back(move);
        board.undo(rule);
    }

    DBRecord record, tempRecord;
    DBKey    key;
    while (path.size()) {
        Pos pos = path.back();
        path.pop_back();

        board.move(rule, pos);
        key = constructDBKey(board, rule);

        const bool sourceFound = dbSrc.get(key, record, RECORD_MASK_ALL);
        requireHealthy(dbSrc);
        if (sourceFound) {
            const bool targetFound = dbDst.get(key, tempRecord, RECORD_MASK_NONE);
            requireHealthy(dbDst);
            if (!targetFound) {
                dbDst.set(key, record, RECORD_MASK_ALL);
                requireHealthy(dbDst);
            }
        }
    }
}

bool mergeDatabaseRecord(const DBRecord &source,
                         DBRecord       &target,
                         OverwriteRule   owRule,
                         int             exactBias)
{
    const bool overwrite = checkOverwrite(target, source, owRule, exactBias, 0);
    if (overwrite) {
        DBRecord merged = source;
        merged.copyBoardTextFrom(target, false);
        if (!target.comment().empty() && merged.comment().empty())
            merged.setComment(target.comment());
        target = std::move(merged);
    }
    else {
        target.copyBoardTextFrom(source, false);
        if (target.comment().empty() && !source.comment().empty())
            target.setComment(source.comment());
    }
    return overwrite;
}

}  // namespace

namespace Database {

void databaseToCSVFile(::Database::DBStorage                               &dbStorage,
                       std::ostream                                        &csvStream,
                       std::function<bool(const DBKey &, const DBRecord &)> filter)
{
    requireHealthy(dbStorage);
    constexpr size_t BatchSize = 2000;
    constexpr char   Sep       = ',';

    DBStorage::Cursor                       cursor;
    std::vector<std::pair<DBKey, DBRecord>> dbKeyRecords;
    dbKeyRecords.reserve(BatchSize);

    csvStream << "index" << Sep << "key" << Sep << "label" << Sep << "value" << Sep << "depth"
              << Sep << "bound" << Sep << "text" << '\n';

    size_t            count = 0;
    do {
        dbKeyRecords.clear();
        cursor = dbStorage.scan(cursor, BatchSize, dbKeyRecords);
        requireHealthy(dbStorage);

        for (const auto &[dbKey, dbRecord] : dbKeyRecords) {
            if (filter && !filter(dbKey, dbRecord))
                continue;

            csvStream << count << Sep << dbKey << Sep;

            std::string label;
            if (dbRecord.isNull())
                label = "(null)";
            else if (dbRecord.label == LABEL_NONE)
                label = "(none)";
            else if (std::isprint((unsigned char)dbRecord.label)
                     && !std::isspace((unsigned char)dbRecord.label))
                label.assign(1, static_cast<char>(dbRecord.label));
            else
                label = '(' + std::to_string(dbRecord.label) + ')';

            csvStream << std::quoted(label, '"', '"') << Sep << dbRecord.value << Sep
                      << dbRecord.depth() << Sep;

            switch (dbRecord.bound()) {
            case BOUND_EXACT: csvStream << "exact"; break;
            case BOUND_LOWER: csvStream << "lower"; break;
            case BOUND_UPPER: csvStream << "upper"; break;
            default: csvStream << "none"; break;
            }

            std::string escapedText = dbRecord.text;
            // Escape all '\n' with "\\n" in text
            // (\n is used to separate different board texts and may appear in comments)
            replaceAll(escapedText, "\n", "\\n");
            // Escape all '\b' with "\\b" in text
            // (\b is used to separate sub-sections in the text)
            replaceAll(escapedText, "\b", "\\b");
            // Drop NUL bytes that stored texts may contain
            replaceAll(escapedText, std::string_view {"\0", 1}, "");
            csvStream << Sep << std::quoted(escapedText, '"', '"') << '\n';
            count++;
        }
        requireWritable(csvStream, "csv");
    } while (cursor);

    csvStream.flush();
    requireWritable(csvStream, "csv");
}

size_t mergeDatabase(DBStorage &dbDst,
                     DBStorage &dbSrc,
                     OverwriteRule owRule,
                     DBStorage::SortedMergeSnapshot snapshot)
{
    requireHealthy(dbSrc);
    requireHealthy(dbDst);
    constexpr size_t BatchSize = 2000;
    const int        exactBias = DatabaseCfg.search.overwriteExactBias;

    if (&dbSrc != &dbDst && snapshot == DBStorage::SortedMergeSnapshot::BorrowedReadOnly) {
        auto copied = dbDst.tryPopulateEmptyFrom(dbSrc, {DBKey {}, std::nullopt, 0});
        requireHealthy(dbSrc);
        requireHealthy(dbDst);
        if (copied)
            return *copied;
    }

    DBStorage::SortedRecordProducer produce = [&](const DBStorage::SortedRecordSink &sink) {
        requireHealthy(dbSrc);
        DBKey              start {};
        std::exception_ptr error;
        dbSrc.scanRange(start, [&](const DBKeyView &key, const DBRecord &record) {
            try {
                return sink(key, record);
            }
            catch (...) {
                error = std::current_exception();
                return false;
            }
        });
        requireHealthy(dbSrc);
        if (error)
            std::rethrow_exception(error);
    };
    DBStorage::SortedRecordConflictResolver resolve =
        [=](const DBRecord &source, DBRecord &target) {
            return mergeDatabaseRecord(source, target, owRule, exactBias);
        };
    auto populated = dbDst.tryPopulateEmptySorted(produce);
    requireHealthy(dbDst);
    if (populated)
        return *populated;
    if (&dbDst == &dbSrc)
        snapshot = DBStorage::SortedMergeSnapshot::CopiedReentrant;
    const DBStorage::SortedMergeOptions mergeOptions {dbSrc.size(), snapshot};
    requireHealthy(dbSrc);
    auto merged = dbDst.tryMergeSorted(produce, resolve, mergeOptions);
    requireHealthy(dbDst);
    if (merged)
        return *merged;

    DBStorage::Cursor                       cursor;
    std::vector<std::pair<DBKey, DBRecord>> dbRecords;

    size_t writeCount = 0;
    do {
        dbRecords.clear();
        cursor = dbSrc.scan(cursor, BatchSize, dbRecords);
        requireHealthy(dbSrc);

        for (const auto &[dbKey, dbRecord] : dbRecords) {
            // Scoped per key so a failed lookup merges against an empty record
            // instead of the previous key's contents.
            DBRecord oldRecord {};
            const bool targetFound = dbDst.get(dbKey, oldRecord, RECORD_MASK_ALL);
            requireHealthy(dbDst);
            if (!targetFound) {
                dbDst.set(dbKey, dbRecord, RECORD_MASK_ALL);
                writeCount++;
            }
            else {
                const bool overwrite = resolve(dbRecord, oldRecord);
                dbDst.set(dbKey, oldRecord, overwrite ? RECORD_MASK_ALL : RECORD_MASK_TEXT);
                writeCount += overwrite;
            }
            requireHealthy(dbDst);
        }

    } while (cursor);

    return writeCount;
}

size_t splitDatabase(DBStorage &dbSrc,
                     DBStorage &dbDst,
                     const Board &board,
                     Rule rule,
                     BranchScope scope)
{
    requireHealthy(dbSrc);
    requireHealthy(dbDst);
    size_t sizeBeforeSplit = dbDst.size();

    sweepCopyBranch(dbSrc, dbDst, constructDBKey(board, rule), scope);

    Board boardClone(board, nullptr);
    copyDatabasePathToRoot(dbSrc, dbDst, boardClone, rule);

    size_t sizeAfterSplit = dbDst.size();
    requireHealthy(dbDst);
    return sizeAfterSplit - sizeBeforeSplit;
}

size_t importLibToDatabase(DBStorage &dbDst, std::istream &libStream, Rule rule, int boardSize)
{
    requireHealthy(dbDst);
    size_t writeCount = 0;

    auto callback = [&](const Board       &board,
                        bool               hasTag,
                        const std::string *text,
                        const std::string *comment) {
        DBKey    key = constructDBKey(board, rule);
        DBRecord oldRecord, newRecord = {LABEL_NONE};
        bool     hasOldRecord = dbDst.get(key, oldRecord);
        requireHealthy(dbDst);
        const bool positionalOnly = board.ply() == 0 || board.getLastMove() == Pos::PASS;
        std::string passTextComment;

        if (!text && !comment) {
            // Write empty record if no record exists
            if (!hasOldRecord) {
                dbDst.set(key, newRecord, RECORD_MASK_LVDB);
                requireHealthy(dbDst);
                writeCount++;
            }

            return;
        }

        if (text && text->size() > 0) {
            const std::string &t = *text;
            std::string        boardText;
            if (t[0] == 'W' || t[0] == 'L') {
                newRecord.label = t[0] == 'W' ? LABEL_WIN : LABEL_LOSE;
                const size_t separator = t.find_first_not_of("0123456789", 1);
                const bool combined = !positionalOnly && separator != std::string::npos
                                      && separator > 1 && t[separator] == ' '
                                      && separator + 1 < t.size();
                const bool standalone = separator == std::string::npos && t.size() > 1;
                if (combined && !DatabaseCfg.libfile.ignoreBoardText)
                    boardText = decodeRenlibText(std::string_view(t).substr(separator + 1));

                const int matePly = std::atoi(t.c_str() + 1);
                if (matePly > board.ply() || ((combined || standalone) && matePly == board.ply())) {
                    const int distance = matePly - board.ply();
                    newRecord.value = t[0] == 'W' ? mated_in(distance) : mate_in(distance);
                    newRecord.setDepthBound(0, BOUND_EXACT);
                }
            }
            else if (t[0] == DatabaseCfg.libfile.blackWinMark && board.sideToMove() == BLACK) {
                newRecord.label = LABEL_WIN;
            }
            else if (t[0] == DatabaseCfg.libfile.whiteWinMark && board.sideToMove() == WHITE) {
                newRecord.label = LABEL_WIN;
            }
            else if (t[0] == DatabaseCfg.libfile.blackLoseMark && board.sideToMove() == BLACK) {
                newRecord.label = LABEL_LOSE;
            }
            else if (t[0] == DatabaseCfg.libfile.whiteLoseMark && board.sideToMove() == WHITE) {
                newRecord.label = LABEL_LOSE;
            }
            else if ((t[0] == 'v' || t[0] == 'm') && t.length() > 1) {
                newRecord.label = LABEL_NONE;
                Value value =
                    std::clamp((Value)std::atoi(t.c_str() + 1), VALUE_EVAL_MIN, VALUE_EVAL_MAX);
                newRecord.value = DBValue(t[0] == 'v' ? -value : value);
                newRecord.setDepthBound(0, BOUND_EXACT);
            }
            else if (t == "D" || t == "d")
                newRecord.label = LABEL_DRAW;
            else if (t == "!")
                newRecord.label = LABEL_FORCEMOVE;
            else if (t == "X" || t == "x")
                newRecord.label = LABEL_BLOCKMOVE;
            else if (!DatabaseCfg.libfile.ignoreBoardText)
                boardText = decodeRenlibText(t);

            if (!boardText.empty()) {
                if (positionalOnly) {
                    // PASS and the synthetic root have no board-text coordinate.
                    // Preserve unrecognized node text as a positional comment.
                    passTextComment = std::move(boardText);
                    replaceAll(passTextComment, "\r\n", "\n");
                }
                else {
                    // Write parent record for board text, on the parent position.
                    ScopedRuleUndo rewind(board, rule);
                    DBClient       dbClient(dbDst, RECORD_MASK_TEXT);
                    dbClient.setBoardText(board, rule, rewind.lastMove(), std::move(boardText));
                    dbClient.sync();
                    requireHealthy(dbDst);
                }
            }
        }

        const bool importComment = comment && !DatabaseCfg.libfile.ignoreComment;
        const bool convertedPassText = !passTextComment.empty();
        if (importComment || convertedPassText) {
            std::string cmt = hasOldRecord ? oldRecord.comment() : std::string {};
            auto appendComment = [&](const std::string &part) {
                if (!cmt.empty() && cmt.back() != '\b')
                    cmt.push_back('\b');
                cmt.append(part);
            };
            if (convertedPassText)
                appendComment(passTextComment);
            if (importComment) {
                std::string newCmt = decodeRenlibText(*comment);
                replaceAll(newCmt, "\r\n", "\n");
                appendComment(newCmt);
            }
            if (hasOldRecord)
                newRecord.copyBoardTextFrom(oldRecord, false);
            newRecord.setComment(cmt);
        }

        if (!hasOldRecord || checkOverwrite(oldRecord, newRecord, OverwriteRule::BetterValue)) {
            dbDst.set(key,
                      newRecord,
                      DBRecordMask((text ? RECORD_MASK_LVDB : RECORD_MASK_NONE)
                                   | ((importComment || convertedPassText) ? RECORD_MASK_TEXT
                                                                         : RECORD_MASK_NONE)));
            requireHealthy(dbDst);
            writeCount++;
        }
        else if (positionalOnly && (importComment || convertedPassText)) {
            // Keep a stronger existing PASS/root label while importing annotations.
            oldRecord.setComment(newRecord.comment());
            dbDst.set(key, oldRecord, RECORD_MASK_TEXT);
            requireHealthy(dbDst);
            writeCount++;
        }
    };

    Renlib::traverseLib(libStream, boardSize, rule, callback);
    requireHealthy(dbDst);

    return writeCount;
}

size_t
exportDatabaseToLib(DBClient &dbClient, std::ostream &libStream, const Board &board, Rule rule)
{
    requireHealthy(dbClient.getStorage());
    size_t nodeCount = Renlib::exportDatabase(libStream, dbClient, board, rule);
    requireHealthy(dbClient.getStorage());
    libStream.flush();
    requireWritable(libStream, "lib");
    return nodeCount;
}

}  // namespace Database
