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

#include "../core/iohelper.h"
#include "../core/utils.h"
#include "../database/dbclient.h"
#include "../database/dbconfig.h"
#include "../database/dbstorage.h"
#include "../database/dbutils.h"
#include "../game/board.h"
#include "argutils.h"
#include "command.h"
#include "dbcommand.h"

#define CXXOPTS_NO_REGEX
#include <cxxopts.hpp>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>

using namespace Database;

namespace {

int parseDBInteger(std::string_view text, int min, int max, const char *field)
{
    if (text.size() > 1 && text.front() == '+' && text[1] >= '0' && text[1] <= '9')
        text.remove_prefix(1);
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || result.ec != std::errc {} || result.ptr != text.data() + text.size()
        || value < min || value > max)
        throw std::invalid_argument(std::string("invalid ") + field);
    return value;
}

auto makeDBCreationOptions(std::string headline)
{
    cxxopts::Options options(headline);
    options.add_options()                                       //
        ("url", "Database URL", cxxopts::value<std::string>())  //
        ("type",
         "Database type",
         cxxopts::value<std::string>()->default_value("yixindb"))  //
        ("yixindb-compressed-save",
         "YixinDB - compressed save",
         cxxopts::value<bool>()->default_value("true"))  //
        ("yixindb-compression-level",
         "YixinDB - LZ4 save level (0-2: fast, 3-12: high compression)",
         cxxopts::value<int>()->default_value("3"))  //
        ("yixindb-save-on-close",
         "YixinDB - saved on close",
         cxxopts::value<bool>()->default_value("true"))  //
        ("yixindb-backup-on-save",
         "YixinDB - backup before saving",
         cxxopts::value<bool>()->default_value("true"))  //
        ("yixindb-ignore-corrupted",
         "YixinDB - ignore corrupted data",
         cxxopts::value<bool>()->default_value("false"));

    return options;
}

/// Open a storage from parsed command-line options. (Named distinctly from the
/// Database::createDBStorage protocol factory: this one is CLI-facing and throws.)
std::unique_ptr<DBStorage> openDBStorageFromArgs(const cxxopts::ParseResult &args)
{
    std::string databaseURL = args["url"].as<std::string>();

    DatabaseConfig cfg;
    cfg.type                     = args["type"].as<std::string>();
    cfg.yixindb.compressedSave   = args["yixindb-compressed-save"].as<bool>();
    cfg.yixindb.compressionLevel = args["yixindb-compression-level"].as<int>();
    cfg.yixindb.saveOnClose      = args["yixindb-save-on-close"].as<bool>();
    cfg.yixindb.numBackupsOnSave = args["yixindb-backup-on-save"].as<bool>();  // bool->int (true->1), as today
    cfg.yixindb.ignoreCorrupted  = args["yixindb-ignore-corrupted"].as<bool>();

    auto dbStorage = openDBStorage(cfg, pathFromConsoleString(databaseURL).u8string());
    if (dbStorage->size() > 0)
        MESSAGEL("Yixindb loaded " << dbStorage->size() << " entries from " << databaseURL);
    return dbStorage;
}

std::unique_ptr<DBStorage> openDBStorageFromCmdline(std::string cmdline)
{
    // Split arguments from cmdline (owned storage; cxxopts wants argv-style char*)
    std::vector<std::string> tokens {""};  // argv[0] placeholder
    std::istringstream       iss(cmdline);
    for (std::string token; iss >> token;)
        tokens.push_back(std::move(token));

    std::vector<char *> arguments;
    arguments.reserve(tokens.size());
    for (auto &t : tokens)
        arguments.push_back(t.data());

    auto                       options   = makeDBCreationOptions("database create");
    std::unique_ptr<DBStorage> dbStorage = nullptr;
    try {
        auto args = options.parse(arguments.size(), &arguments[0]);
        dbStorage = openDBStorageFromArgs(args);
    }
    catch (const std::exception &e) {
        ERRORL("Failed to create database: " << e.what());
    }

    return dbStorage;
}

DBKey parseDBKey(std::string keyStr)
{
    auto keyParts = split(keyStr, "-", true);
    if (keyParts.size() != 6)
        throw std::invalid_argument("key must have 6 parts");

    Rule rule;
    if (keyParts[0] == "f")
        rule = FREESTYLE;
    else if (keyParts[0] == "s")
        rule = STANDARD;
    else if (keyParts[0] == "r")
        rule = RENJU;
    else
        throw std::invalid_argument("invalid rule " + std::string(keyParts[0]));

    int boardWidth  = parseDBInteger(keyParts[1], 0, MAX_BOARD_SIZE, "board width");
    int boardHeight = parseDBInteger(keyParts[2], 0, MAX_BOARD_SIZE, "board height");

    auto parseStones = [&](std::string_view text) {
        auto readCoord = [&](int limit) {
            if (text.empty())
                throw std::invalid_argument("incomplete stone coordinate");
            if (text.front() >= 'a' && text.front() <= 'z') {
                int coord = text.front() - 'a';
                text.remove_prefix(1);
                if (coord >= limit)
                    throw std::invalid_argument("stone coordinate is outside the board");
                return coord;
            }

            const auto end = text.find_first_not_of("0123456789");
            const int coord = parseDBInteger(text.substr(0, end), 1, limit, "stone coordinate");
            text.remove_prefix(end == std::string_view::npos ? text.size() : end);
            return coord - 1;
        };

        std::vector<Pos> stones;
        while (!text.empty()) {
            const int x = readCoord(boardWidth);
            const int y = readCoord(boardHeight);
            const Pos pos {x, y};
            if (std::find(stones.begin(), stones.end(), pos) != stones.end())
                throw std::invalid_argument("duplicate stone coordinate");
            stones.push_back(pos);
        }
        return stones;
    };

    std::vector<Pos> blackStones = parseStones(keyParts[3]);
    std::vector<Pos> whiteStones = parseStones(keyParts[4]);
    const size_t numStones = blackStones.size() + whiteStones.size();
    if (numStones > MAX_MOVES || numStones > size_t(boardWidth * boardHeight))
        throw std::invalid_argument("stone count exceeds the board area or key capacity");

    Color sideToMove;
    if (keyParts[5] == "b")
        sideToMove = BLACK;
    else if (keyParts[5] == "w")
        sideToMove = WHITE;
    else
        throw std::invalid_argument("invalid sideToMove " + std::string(keyParts[5]));

    return {rule, boardWidth, boardHeight, sideToMove, blackStones, whiteStones};
}

bool hasLineArgument(std::istream &input)
{
    for (int ch = input.peek(); ch != std::istream::traits_type::eof(); ch = input.peek()) {
        if (ch == '\n' || ch == '\r')
            return false;
        if (!std::isspace(static_cast<unsigned char>(ch)))
            return true;
        input.ignore(1);
    }
    return false;
}

bool readDBRecordToken(std::istream &input, std::string &token, bool allowMultiline)
{
    if (allowMultiline || input.peek() != '"')
        return bool(input >> std::quoted(token));

    input.ignore(1);
    token.clear();
    bool escaped = false;
    for (int ch = input.peek(); ch != std::istream::traits_type::eof() && ch != '\n' && ch != '\r';
         ch = input.peek()) {
        input.ignore(1);
        if (!escaped && ch == '"')
            return true;
        if (!escaped && ch == '\\')
            escaped = true;
        else {
            token.push_back(static_cast<char>(ch));
            escaped = false;
        }
    }
    return false;
}

bool readDBRecordPair(std::istream &input, std::string &key, std::string &value)
{
    return readDBRecordToken(input, key, false) && hasLineArgument(input)
           && readDBRecordToken(input, value, key == "text");
}

void discardDBRecordInput(std::istream &input)
{
    std::string key, value;
    while (hasLineArgument(input) && readDBRecordPair(input, key, value)) {}
}

DBRecord parseDBRecord(std::istream &is, const DBRecord &defaultRecordValue)
{
    std::vector<std::pair<std::string, std::string>> recordParts;
    std::string key, value;
    while (hasLineArgument(is)) {
        if (!readDBRecordPair(is, key, value))
            throw std::invalid_argument("invalid record key-value pair");
        recordParts.emplace_back(std::move(key), std::move(value));
    }

    DBRecord record = defaultRecordValue;
    for (auto &[recordPartKey, recordPartValue] : recordParts) {
        if (recordPartKey == "label") {
            if (recordPartValue.length() == 1)
                record.label = static_cast<DBLabel>(recordPartValue[0]);
            else if (recordPartValue.length() > 1 && recordPartValue[0] == '(') {
                if (recordPartValue.back() == ')') {
                    recordPartValue = recordPartValue.substr(1, recordPartValue.size() - 2);
                    if (recordPartValue == "null")
                        record.label = LABEL_NULL;
                    else if (recordPartValue == "none")
                        record.label = LABEL_NONE;
                    else
                        record.label =
                            DBLabel(parseDBInteger(recordPartValue, -128, 255, "label"));
                }
                else
                    throw std::invalid_argument("unclosed label");
            }
            else
                throw std::invalid_argument("invalid label");
        }
        else if (recordPartKey == "value")
            record.value = DBValue(parseDBInteger(recordPartValue,
                                                 std::numeric_limits<DBValue>::min(),
                                                 std::numeric_limits<DBValue>::max(),
                                                 "value"));
        else if (recordPartKey == "depth") {
            const int depth = parseDBInteger(recordPartValue, -8192, 8191, "depth");
            record.depthbound = DBDepthBound(depth * 4 + int(record.bound()));
        }
        else if (recordPartKey == "bound") {
            Bound bound;
            if (recordPartValue == "lower")
                bound = BOUND_LOWER;
            else if (recordPartValue == "upper")
                bound = BOUND_UPPER;
            else if (recordPartValue == "exact")
                bound = BOUND_EXACT;
            else if (recordPartValue == "none")
                bound = BOUND_NONE;
            else
                throw std::invalid_argument("invalid bound");

            record.depthbound = DBDepthBound(record.depth() * 4 + int(bound));
        }
        else if (recordPartKey == "text")
            record.text = ConsoleCPToUTF8(recordPartValue);
        else
            throw std::invalid_argument("unknown record name " + recordPartKey);
    }

    if (record.text.size() > MaxRecordTextLength)
        throw std::invalid_argument("record text exceeds the 65,530-byte limit");
    if (record.label == LABEL_NULL
        && (record.value || record.depthbound || !record.text.empty()))
        throw std::invalid_argument("null label cannot have a payload; use label \"(none)\"");
    return record;
}

void setRecordFromInput(DBStorage &storage, const DBKey &key, std::istream &input)
{
    try {
        DBRecord defaultRecord;
        if (!storage.get(key, defaultRecord))
            defaultRecord = {};
        DBRecord record = parseDBRecord(input, defaultRecord);
        storage.set(key, record, RECORD_MASK_ALL);
        std::cout << "OK" << std::endl;
    }
    catch (const std::exception &e) {
        ERRORL("Invalid record: " << e.what());
    }
}

void printDBQuery(std::ostream &os, DBStorage &dbStorage, const DBKey &dbKey)
{
    DBRecord dbRecord;
    if (dbStorage.get(dbKey, dbRecord)) {
        os << "label ";
        if (dbRecord.isNull())
            os << "(null)";
        else if (dbRecord.label == LABEL_NONE)
            os << "(none)";
        else if (std::isprint((unsigned char)dbRecord.label)
                 && !std::isspace((unsigned char)dbRecord.label))
            os << (char)dbRecord.label;
        else
            os << '(' << (int)dbRecord.label << ')';
        os << " value " << dbRecord.value;
        os << " depth " << dbRecord.depth();
        os << " bound ";
        switch (dbRecord.bound()) {
        case BOUND_EXACT: os << "exact"; break;
        case BOUND_LOWER: os << "lower"; break;
        case BOUND_UPPER: os << "upper"; break;
        default: os << "none"; break;
        }
        os << " text " << std::quoted(UTF8ToConsoleCP(dbRecord.text)) << std::endl;
    }
    else
        os << "(null)" << std::endl;
}

}  // namespace

void Command::database(int argc, char *argv[])
{
    std::unique_ptr<DBStorage> dbStorage;
    std::istringstream         commandStream;

    auto options = makeDBCreationOptions("rapfi database");
    options.add_options()  //
        ("database-threads",
         "YXDB load/save workers (0 uses hardware concurrency)",
         cxxopts::value<int>())  //
        ("database-max-threads",
         "Maximum YXDB load/save workers (0 uses hardware concurrency)",
         cxxopts::value<int>())  //
        ("commands",
         "Database commands (separate multiple commands with ';')",
         cxxopts::value<std::string>()->default_value(""))  //
        ("h,help", "Print database usage");

    parseSubcommandArguments(options, argc, argv, "database command",
                             [&](const cxxopts::ParseResult &args) {

        auto maintenance = DatabaseCfg.maintenance;
        auto readThreads = [&](const char *key, int &value) {
            if (!args.count(key))
                return;
            value = args[key].as<int>();
            if (value < 0)
                throw std::invalid_argument(std::string(key) + " must be a nonnegative integer");
        };
        readThreads("database-threads", maintenance.defaultThreads);
        readThreads("database-max-threads", maintenance.maxThreads);

        {  // Load database command sequences
            std::string commands = args["commands"].as<std::string>();
            std::replace(commands.begin(), commands.end(), ';', '\n');
            if (!commands.empty()) {
                commands.push_back('\n');
                commandStream = std::istringstream(std::move(commands));
            }
        }

        // Initial loading must use the same overrides as later maintenance commands.
        DatabaseCfg.maintenance = maintenance;
        dbStorage = openDBStorageFromArgs(args);
    });

    std::istream &is =
        commandStream.peek() == std::istringstream::traits_type::eof() ? std::cin : commandStream;
    std::unique_ptr<Board> board = std::make_unique<Board>(15);
    Rule                   rule  = FREESTYLE;

    for (;;) {
        std::string cmd;
        is >> cmd;

        // Stop the command loop when reaching EOF
        if (is.eof())
            break;
        else if (!is)
            is.clear();

        upperInplace(cmd);

        if (cmd == "QUIT")
            break;
        else if (cmd == "PUTBOARD") {
            std::string ruleStr;
            std::string posStr;
            int         boardWidth, boardHeight;
            is >> ruleStr >> boardWidth >> boardHeight >> posStr;

            try {
                if (boardWidth < 5 || boardWidth > MAX_BOARD_SIZE)
                    throw std::invalid_argument("board width out of range [5,22]");
                if (boardHeight < 5 || boardHeight > MAX_BOARD_SIZE)
                    throw std::invalid_argument("board height out of range [5,22]");
                if (boardWidth != boardHeight)
                    throw std::invalid_argument(
                        "currently board width and board height must be the same");

                rule                      = parseRule(ruleStr);
                std::vector<Pos> position = parsePositionString(posStr, boardWidth, boardHeight);

                if (board->size() != boardWidth)
                    board = std::make_unique<Board>(boardWidth);
                board->newGame(rule);
                for (Pos pos : position)
                    board->move(rule, pos);
                std::cout << "OK" << std::endl;
            }
            catch (const std::exception &e) {
                ERRORL("Invalid input: " << e.what());
            }
        }
        else if (cmd == "CURRENTBOARD") {
            std::cout << rule << ' ' << board->size() << ' ' << board->size() << ' ';
            if (board->nonPassMoveCount() == 0)
                std::cout << "(empty)";
            else
                std::cout << board->positionString();
            std::cout << std::endl;
        }
        else if (cmd == "CURRENTKEY") {
            DBKey key = ::Database::constructDBKey(*board, rule);
            std::cout << key << std::endl;
        }
        else if (cmd == "BOARDGET") {
            DBKey dbKey = constructDBKey(*board, rule);
            printDBQuery(std::cout, *dbStorage, dbKey);
        }
        else if (cmd == "BOARDSET") {
            DBKey dbKey = constructDBKey(*board, rule);
            setRecordFromInput(*dbStorage, dbKey, is);
        }
        else if (cmd == "BOARDDEL") {
            DBKey dbKey = constructDBKey(*board, rule);
            dbStorage->del(dbKey);
            std::cout << "OK" << std::endl;
        }
        else if (cmd == "KEYGET" || cmd == "KEYSET" || cmd == "KEYDEL") {
            try {
                std::string key;
                if (hasLineArgument(is)) {
                    if (cmd == "KEYSET" && is.peek() == '"') {
                        readDBRecordToken(is, key, false);
                        throw std::invalid_argument("quoted keys are invalid");
                    }
                    is >> key;
                }
                if (cmd != "KEYSET")
                    is.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

                DBKey dbKey = parseDBKey(key);
                if (cmd == "KEYGET")
                    printDBQuery(std::cout, *dbStorage, dbKey);
                else if (cmd == "KEYSET")
                    setRecordFromInput(*dbStorage, dbKey, is);
                else {
                    dbStorage->del(dbKey);
                    std::cout << "OK" << std::endl;
                }
            }
            catch (const std::exception &e) {
                ERRORL("Invalid key: " << e.what());
                if (cmd == "KEYSET")
                    discardDBRecordInput(is);
            }
        }
        else if (cmd == "DBSIZE") {
            std::cout << dbStorage->size() << std::endl;
        }
        else if (cmd == "DBFLUSH") {
            if (dbStorage->flush())
                std::cout << "OK" << std::endl;
        }
        else if (cmd == "DBTOCSV") {
            std::string csvPath;
            std::getline(is, csvPath);
            trimInplace(csvPath);

            if (csvPath.empty())
                databaseToCSVFile(*dbStorage, std::cout);
            else {
                std::ofstream csvStream(csvPath);
                if (csvStream.is_open() && csvStream) {
                    databaseToCSVFile(*dbStorage, csvStream);
                    std::cout << "OK" << std::endl;
                }
                else
                    ERRORL("Failed to open csv file " << csvPath);
            }
        }
        else if (cmd == "DBDELETEALL") {
            MESSAGEL("Deleting all child records, this might take a while...");
            auto   startTime        = now();
            size_t sizeBeforeDelete = dbStorage->size();
            {
                DBClient dbClient(*dbStorage, RECORD_MASK_ALL);
                dbClient.delChildren(*board, rule);
            }
            size_t sizeAfterDelete = dbStorage->size();
            auto   endTime         = now();
            MESSAGEL("Done deleting " << (sizeBeforeDelete - sizeAfterDelete) << " records using "
                                      << (endTime - startTime) << " ms.");
        }
        else if (cmd == "DBMERGE") {
            std::string cmdline;
            std::getline(is, cmdline);
            if (auto dbToMerge = openDBStorageFromCmdline(cmdline)) {
                size_t writeCount =
                    mergeDatabase(*dbStorage, *dbToMerge, Database::DatabaseCfg.search.overwriteRule);
                MESSAGEL("Merged " << writeCount << " out of " << dbToMerge->size()
                                   << " records into the database.");
            }
        }
        else if (cmd == "DBSPLIT") {
            std::string cmdline;
            std::getline(is, cmdline);
            if (auto dbToSplit = openDBStorageFromCmdline(cmdline)) {
                MESSAGEL("Spliting branch " << board->positionString()
                                            << ", this might take a while...");
                auto   startTime  = now();
                size_t writeCount = splitDatabase(*dbStorage, *dbToSplit, *board, rule);
                auto   endTime    = now();
                MESSAGEL("Write " << writeCount << " records into the split database using "
                                  << (endTime - startTime) << " ms.");
            }
        }
        else if (cmd == "LIBTODB") {
            std::string libPath;
            std::getline(is, libPath);
            trimInplace(libPath);

            std::ifstream libStream(libPath, std::ios::binary);
            if (libStream.is_open() && libStream) {
                try {
                    size_t writeCount =
                        importLibToDatabase(*dbStorage, libStream, rule, board->size());
                    MESSAGEL("Imported " << writeCount << " records from lib file " << libPath);
                }
                catch (const std::exception &e) {
                    ERRORL("Failed to import lib file: " << e.what());
                }
            }
            else
                ERRORL("Failed to open lib file " << libPath);
        }
        else if (cmd == "DBTOLIB") {
            std::string libPath;
            std::getline(is, libPath);
            trimInplace(libPath);

            std::ofstream libStream(libPath, std::ios::binary);
            if (libStream.is_open() && libStream) {
                MESSAGEL("Exporting to lib file " << libPath << ", this might take a while...");
                try {
                    auto     startTime = now();
                    DBClient dbClient(*dbStorage, RECORD_MASK_ALL);
                    size_t   nodeCount = exportDatabaseToLib(dbClient, libStream, *board, rule);
                    auto     endTime   = now();
                    MESSAGEL("Exported " << nodeCount << " nodes to lib file " << libPath
                                         << " using " << (endTime - startTime) << " ms.");
                }
                catch (const std::exception &e) {
                    ERRORL("Failed to export database to lib file: " << e.what());
                }
            }
            else
                ERRORL("Failed to open lib file " << libPath);
        }
    }
}
