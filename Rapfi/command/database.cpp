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
#include "../database/nativeexchange.h"
#include "../database/rapfidbstorage.h"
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

uint64_t parseRapfiDBMemoryMiB(std::string_view text)
{
    uint64_t memoryMiB = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), memoryMiB);
    if (text.empty() || result.ec != std::errc {} || result.ptr != text.data() + text.size())
        throw std::invalid_argument("rapfidb-memory-mib must be a nonnegative integer");
    (void)rapfiDBMemoryBudgetBytes(memoryMiB);
    return memoryMiB;
}

bool checkDBStorageStatus(const DBStorage &storage, const char *operation)
{
    if (storage.hasError()) {
        ERRORL(operation << " failed: database storage has a latched error");
        return false;
    }
    return true;
}

void printDBMutationResult(const DBStorage &storage, const char *operation)
{
    if (checkDBStorageStatus(storage, operation))
        std::cout << "OK" << std::endl;
}

BranchScope commandBranchScope(const std::string &command, const char *passCommand)
{
    return command == passCommand ? BranchScope::IncludePass : BranchScope::StrictAlternation;
}

/// PUTBOARD accepts move history; DB keys and opening tools still use coordinate lists.
std::vector<Pos> parseBoardHistory(std::string_view history, int boardSize)
{
    std::vector<Pos> moves;
    if (history == "(empty)")
        return moves;

    int passCount = 0;
    for (size_t i = 0; i < history.size();) {
        if (history.substr(i, 2) == "--") {
            if (!moves.empty() && moves.back() == Pos::PASS)
                throw std::invalid_argument("consecutive PASS moves are not supported");
            if (++passCount > boardSize * boardSize)
                throw std::invalid_argument("PASS count exceeds board capacity");
            moves.push_back(Pos::PASS);
            i += 2;
            continue;
        }

        const int x = history[i++] - 'a';
        if (x < 0 || x >= boardSize)
            throw std::invalid_argument("invalid history column");
        if (i == history.size() || history[i] < '0' || history[i] > '9')
            throw std::invalid_argument("missing history row");
        int row = 0;
        do {
            // Checking each digit keeps even oversized numeric input bounded.
            row = row * 10 + (history[i++] - '0');
            if (row > boardSize)
                throw std::invalid_argument("history row is outside the board");
        } while (i < history.size() && history[i] >= '0' && history[i] <= '9');
        if (row == 0)
            throw std::invalid_argument("history row is outside the board");
        const Pos pos {x, row - 1};
        if (std::find(moves.begin(), moves.end(), pos) != moves.end())
            throw std::invalid_argument("duplicate position coordinate in history");
        moves.push_back(pos);
    }
    return moves;
}

auto makeDBCreationOptions(std::string headline)
{
    cxxopts::Options options(headline);
    options.add_options()                                       //
        ("url", "Database URL", cxxopts::value<std::string>())  //
        ("type",
         "Database type (yixindb or rapfidb)",
         cxxopts::value<std::string>()->default_value("yixindb"))  //
        ("rapfidb-memory-mib",
         "RapfiDB - native owned-memory budget in MiB",
         cxxopts::value<std::string>()->default_value("512"))  //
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
std::unique_ptr<DBStorage> openDBStorageFromArgs(
    const cxxopts::ParseResult &args,
    DatabaseConfig &cfg,
    DatabaseOpenMode mode = DatabaseOpenMode::CreateIfMissing)
{
    std::string databaseURL = args["url"].as<std::string>();

    cfg.url                      = pathFromConsoleString(databaseURL).u8string();
    cfg.type                     = args["type"].as<std::string>();
    cfg.yixindb.compressedSave   = args["yixindb-compressed-save"].as<bool>();
    cfg.yixindb.compressionLevel = args["yixindb-compression-level"].as<int>();
    cfg.yixindb.saveOnClose      = args["yixindb-save-on-close"].as<bool>();
    cfg.yixindb.numBackupsOnSave = args["yixindb-backup-on-save"].as<bool>();
    cfg.yixindb.ignoreCorrupted  = args["yixindb-ignore-corrupted"].as<bool>();
    if (cfg.type == "rapfidb")
        cfg.rapfidb.memoryMiB =
            parseRapfiDBMemoryMiB(args["rapfidb-memory-mib"].as<std::string>());

    auto dbStorage = openDBStorage(cfg, "", mode);
    if (dbStorage->size() > 0)
        MESSAGEL("Loaded " << cfg.type << " database (" << dbStorage->size()
                           << " entries) from " << databaseURL);
    return dbStorage;
}

std::unique_ptr<DBStorage> openDBStorageFromCmdline(
    std::string_view cmdline,
    DatabaseOpenMode mode = DatabaseOpenMode::CreateIfMissing)
{
    try {
        std::vector<std::string> tokens {""};
        while (!cmdline.empty()) {
            if (std::isspace(static_cast<unsigned char>(cmdline.front()))) {
                cmdline.remove_prefix(1);
                continue;
            }

            std::string token;
            if (cmdline.substr(0, 2) == "--") {
                const auto separator = cmdline.find_first_of("= \t\n\r\f\v");
                if (separator != std::string_view::npos && cmdline[separator] == '=') {
                    token.append(cmdline.substr(0, separator + 1));
                    cmdline.remove_prefix(separator + 1);
                }
            }
            if (!cmdline.empty() && cmdline.front() == '"') {
                const auto closingQuote = cmdline.find('"', 1);
                if (closingQuote == std::string_view::npos)
                    throw std::invalid_argument("unclosed quote in database arguments");
                token.append(cmdline.substr(1, closingQuote - 1));
                cmdline.remove_prefix(closingQuote + 1);
            }
            while (!cmdline.empty() && !std::isspace(static_cast<unsigned char>(cmdline.front()))) {
                token.push_back(cmdline.front());
                cmdline.remove_prefix(1);
            }
            tokens.push_back(std::move(token));
        }

        std::vector<char *> arguments;
        arguments.reserve(tokens.size());
        for (auto &token : tokens)
            arguments.push_back(token.data());

        auto options = makeDBCreationOptions("database create");
        const auto args = options.parse(arguments.size(), arguments.data());
        if (!args.unmatched().empty())
            throw std::invalid_argument("unexpected database argument: " + args.unmatched().front());
        if (args["url"].as<std::string>().empty())
            throw std::invalid_argument("database URL must not be empty");

        DatabaseConfig cfg;
        return openDBStorageFromArgs(args, cfg, mode);
    }
    catch (const std::exception &e) {
        ERRORL("Failed to create database: " << e.what());
    }

    return nullptr;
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

void setRecordFromInput(DBStorage &storage, const DBKey &key, std::istream &input,
                        const char *operation)
{
    try {
        DBRecord defaultRecord;
        const bool found = storage.get(key, defaultRecord);
        if (!checkDBStorageStatus(storage, operation)) {
            discardDBRecordInput(input);
            return;
        }
        if (!found)
            defaultRecord = {};
        DBRecord record = parseDBRecord(input, defaultRecord);
        storage.set(key, record, RECORD_MASK_ALL);
        printDBMutationResult(storage, operation);
    }
    catch (const std::exception &e) {
        ERRORL("Invalid record: " << e.what());
    }
}

void printDBQuery(std::ostream &os, DBStorage &dbStorage, const DBKey &dbKey)
{
    DBRecord dbRecord;
    const bool found = dbStorage.get(dbKey, dbRecord);
    if (!checkDBStorageStatus(dbStorage, "Database query"))
        return;
    if (found) {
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
    DatabaseConfig            storageConfig;
    std::istringstream         commandStream;
    bool                      conversionCompleted = false;

    auto options = makeDBCreationOptions("rapfi database");
    options.add_options()  //
        ("database-threads",
         "Database maintenance workers (0 uses hardware concurrency)",
         cxxopts::value<int>())  //
        ("database-max-threads",
         "Maximum database maintenance workers (0 uses hardware concurrency)",
         cxxopts::value<int>())  //
        ("commands",
         "Database commands (separate multiple commands with ';')",
         cxxopts::value<std::string>()->default_value(""))  //
        ("import-yxdb",
         "Import Legacy/V2 YXDB source into a fresh native --url, then exit",
         cxxopts::value<std::string>())  //
        ("export-yxdb",
         "Export native --url into a fresh YXDB V2 destination, then exit",
         cxxopts::value<std::string>())  //
        ("h,help", "Print database usage");

    parseSubcommandArguments(options, argc, argv, "database command",
                             [&](const cxxopts::ParseResult &args) {

        const bool importing = args.count("import-yxdb") != 0;
        const bool exporting = args.count("export-yxdb") != 0;
        if (importing || exporting) {
            if (importing && exporting)
                throw std::invalid_argument("import-yxdb and export-yxdb are mutually exclusive");
            if (args.count("commands") || !args.unmatched().empty())
                throw std::invalid_argument(
                    "database conversion cannot be combined with commands or positional inputs");
            if (args.count("type") && args["type"].as<std::string>() != "rapfidb")
                throw std::invalid_argument("database conversion requires a native --url; "
                                            "use --type rapfidb or omit --type");

            const auto nativeURL = args["url"].as<std::string>();
            const auto yxdbURL = args[importing ? "import-yxdb" : "export-yxdb"].as<std::string>();
            if (nativeURL.empty() || yxdbURL.empty())
                throw std::invalid_argument("database conversion paths must not be empty");

            NativeExchangeOptions exchange;
            exchange.legacyFileCodePage = DatabaseCfg.legacyFileCodePage;
            if (exporting) {
                exchange.yxdbContainer = args["yixindb-compressed-save"].as<bool>()
                                           ? YXDBFormat::Container::LZ4Frame
                                           : YXDBFormat::Container::Raw;
                exchange.yxdbCompressionLevel = args["yixindb-compression-level"].as<int>();
            }
            const auto nativePath = pathFromConsoleString(nativeURL);
            const auto yxdbPath = pathFromConsoleString(yxdbURL);
            const auto result = importing ? convertYXDBToNative(yxdbPath, nativePath, exchange)
                                          : convertNativeToYXDB(nativePath, yxdbPath, exchange);
            MESSAGEL((importing ? "Imported YXDB to native: " : "Exported native to YXDB V2: ")
                     << result.recordCount << " records from " << result.sourceRecords
                     << " source records, " << result.duplicateRecords << " duplicates, "
                     << result.sourceBytes << " -> " << result.destinationBytes
                     << " bytes, external sort " << (result.usedExternalSort ? "yes" : "no") << '.');
            conversionCompleted = true;
            return;
        }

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
        dbStorage = openDBStorageFromArgs(args, storageConfig);
    });

    if (conversionCompleted)
        return;

    std::istream &is =
        commandStream.peek() == std::istringstream::traits_type::eof() ? std::cin : commandStream;
    std::unique_ptr<Board> board = std::make_unique<Board>(15);
    Rule                   rule  = FREESTYLE;
    board->newGame(rule);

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
            std::string arguments;
            std::getline(is, arguments);

            try {
                std::istringstream input(arguments);
                std::string        ruleStr, posStr;
                int                boardWidth, boardHeight;
                if (!(input >> ruleStr >> boardWidth >> boardHeight >> posStr)
                    || !(input >> std::ws).eof())
                    throw std::invalid_argument(
                        "expected PUTBOARD <rule> <width> <height> <history>; use (empty) to clear");
                if (boardWidth < 5 || boardWidth > MAX_BOARD_SIZE)
                    throw std::invalid_argument("board width out of range [5,22]");
                if (boardHeight < 5 || boardHeight > MAX_BOARD_SIZE)
                    throw std::invalid_argument("board height out of range [5,22]");
                if (boardWidth != boardHeight)
                    throw std::invalid_argument(
                        "currently board width and board height must be the same");

                const Rule       nextRule  = parseRule(ruleStr);
                std::vector<Pos> position  = parseBoardHistory(posStr, boardWidth);
                auto             nextBoard = std::make_unique<Board>(boardWidth);
                nextBoard->newGame(nextRule);
                for (Pos pos : position)
                    nextBoard->move(nextRule, pos);
                board = std::move(nextBoard);
                rule  = nextRule;
                std::cout << "OK" << std::endl;
            }
            catch (const std::exception &e) {
                ERRORL("Invalid input: " << e.what());
            }
        }
        else if (cmd == "CURRENTBOARD") {
            std::cout << rule << ' ' << board->size() << ' ' << board->size() << ' ';
            if (board->ply() == 0)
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
            setRecordFromInput(*dbStorage, dbKey, is, cmd.c_str());
        }
        else if (cmd == "BOARDDEL") {
            DBKey dbKey = constructDBKey(*board, rule);
            dbStorage->del(dbKey);
            printDBMutationResult(*dbStorage, cmd.c_str());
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
                    setRecordFromInput(*dbStorage, dbKey, is, cmd.c_str());
                else {
                    dbStorage->del(dbKey);
                    printDBMutationResult(*dbStorage, cmd.c_str());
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
                printDBMutationResult(*dbStorage, cmd.c_str());
        }
        else if (cmd == "DBCOMPACT") {
            auto *native = dynamic_cast<RapfiDBStorage *>(dbStorage.get());
            if (!native)
                ERRORL("DBCOMPACT requires database type rapfidb");
            else if (native->compact())
                printDBMutationResult(*dbStorage, cmd.c_str());
            else
                ERRORL("DBCOMPACT failed for rapfidb");
        }
        else if (cmd == "DBTOCSV") {
            std::string csvPath;
            std::getline(is, csvPath);
            trimInplace(csvPath);

            try {
                if (csvPath.empty())
                    databaseToCSVFile(*dbStorage, std::cout);
                else {
                    const auto output = pathFromConsoleString(csvPath);
                    requireDatabaseExportPath(storageConfig, output);
                    std::ofstream csvStream(output);
                    if (csvStream.is_open() && csvStream) {
                        databaseToCSVFile(*dbStorage, csvStream);
                        std::cout << "OK" << std::endl;
                    }
                    else
                        ERRORL("Failed to open csv file " << csvPath);
                }
            }
            catch (const std::exception &e) {
                ERRORL("Failed to export database to csv: " << e.what());
            }
        }
        else if (cmd == "DBDELETEALL" || cmd == "DBDELETEALLPASS") {
            // Optional delete-filter type on the same line, with the same
            // tokens as the protocol's YXDELETEDATABASEALL. Line framing
            // keeps a following command from being mistaken for a type.
            std::string filterSpec;
            std::getline(is, filterSpec);
            trimInplace(filterSpec);

            std::function<DBClient::DelType(DBRecord &)> deleteFilter = nullptr;
            if (!filterSpec.empty()) {
                std::istringstream filterStream(filterSpec);
                auto parsedFilter = Command::parseDeleteFilter(filterStream);
                if (!parsedFilter)
                    continue;  // invalid syntax: do nothing rather than delete everything
                filterStream >> std::ws;
                if (!filterStream.eof()) {
                    ERRORL("Unexpected trailing database delete filter input");
                    continue;
                }
                deleteFilter = std::move(*parsedFilter);
            }

            const auto scope = commandBranchScope(cmd, "DBDELETEALLPASS");
            MESSAGEL("Deleting all child records, this might take a while...");
            try {
                auto   startTime        = now();
                size_t sizeBeforeDelete = dbStorage->size();
                {
                    DBClient dbClient(*dbStorage, RECORD_MASK_ALL);
                    dbClient.delChildren(*board, rule, deleteFilter, scope);
                }
                if (!checkDBStorageStatus(*dbStorage, cmd.c_str()))
                    continue;
                size_t sizeAfterDelete = dbStorage->size();
                auto   endTime         = now();
                MESSAGEL("Done deleting " << (sizeBeforeDelete - sizeAfterDelete)
                                          << " records using " << (endTime - startTime)
                                          << " ms.");
            }
            catch (const std::exception &e) {
                ERRORL("Failed to delete child records: " << e.what());
            }
        }
        else if (cmd == "DBMERGE") {
            std::string cmdline;
            std::getline(is, cmdline);
            if (auto dbToMerge = openDBStorageFromCmdline(cmdline, DatabaseOpenMode::ExistingOnly)) {
                try {
                    size_t writeCount =
                        mergeDatabase(*dbStorage,
                                      *dbToMerge,
                                      Database::DatabaseCfg.search.overwriteRule,
                                      Database::DBStorage::SortedMergeSnapshot::BorrowedReadOnly);
                    MESSAGEL("Merged " << writeCount << " out of " << dbToMerge->size()
                                       << " records into the database.");
                }
                catch (const std::exception &e) {
                    ERRORL("Failed to merge database: " << e.what());
                }
            }
        }
        else if (cmd == "DBSPLIT" || cmd == "DBSPLITPASS") {
            std::string cmdline;
            std::getline(is, cmdline);
            if (auto dbToSplit = openDBStorageFromCmdline(cmdline)) {
                MESSAGEL("Spliting branch " << board->positionString()
                                            << ", this might take a while...");
                try {
                    auto   startTime  = now();
                    const auto scope = commandBranchScope(cmd, "DBSPLITPASS");
                    size_t writeCount = splitDatabase(*dbStorage, *dbToSplit, *board, rule, scope);
                    if (!dbToSplit->flush())
                        throw DBStorageError("could not save split destination");
                    auto   endTime    = now();
                    MESSAGEL("Write " << writeCount << " records into the split database using "
                                      << (endTime - startTime) << " ms.");
                }
                catch (const std::exception &e) {
                    ERRORL("Failed to split database: " << e.what());
                }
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

            try {
                const auto output = pathFromConsoleString(libPath);
                requireDatabaseExportPath(storageConfig, output);
                std::ofstream libStream(output, std::ios::binary);
                if (!libStream) {
                    ERRORL("Failed to open lib file " << libPath);
                    continue;
                }
                MESSAGEL("Exporting to lib file " << libPath << ", this might take a while...");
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
    }
}
