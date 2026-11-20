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

#include "dbconfig.h"

#include "../core/iohelper.h"
#include "../core/utils.h"
#include "dbwal.h"
#include "dbwriterlock.h"
#include "nativemanifest.h"
#include "rapfidbstorage.h"
#include "yxdbstorage.h"

#include <algorithm>
#include <filesystem>
#include <limits>
#ifdef _WIN32
    #include <windows.h>
#endif
#ifdef MULTI_THREADING
    #include <thread>
#endif

namespace Database {

namespace {

namespace fs = std::filesystem;

fs::path databasePath(const DatabaseConfig &cfg, const std::string &utf8URL = "")
{
    auto path = fs::u8path(utf8URL.empty() ? cfg.url : utf8URL);
    return cfg.type == "rapfidb" ? RapfiDBStorage::manifestPathFor(std::move(path)) : path;
}

bool sameResolvedPath(const fs::path &left, const fs::path &right)
{
#ifdef _WIN32
    const auto lhs = left.native().substr(0, left.native().find_last_not_of(L" .") + 1);
    const auto rhs = right.native().substr(0, right.native().find_last_not_of(L" .") + 1);
    return CompareStringOrdinal(lhs.c_str(), -1, rhs.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
    return left == right;
#endif
}

bool equivalentExisting(const fs::path &left, const fs::path &right)
{
    return fs::exists(left) && fs::exists(right) && fs::equivalent(left, right);
}

bool sameYXDBBackupComponent(const fs::path &left, const fs::path &right)
{
#ifdef _WIN32
    return sameResolvedPath(left, right);
#else
    const auto &lhs = left.native();
    const auto &rhs = right.native();
    const auto foldAscii = [](char ch) { return ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch; };
    return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                      [&](char leftChar, char rightChar) {
                          return foldAscii(leftChar) == foldAscii(rightChar);
                      });
#endif
}

bool isYXDBBackupName(const fs::path &book, const fs::path &filename)
{
    const auto prefix = book.stem().concat("_bak").native();
    const auto name   = filename.native();
    const auto number = name.find_first_not_of(fs::path("0123456789").native(), prefix.size());
    if (name.size() <= prefix.size() || number == prefix.size()
        || !sameYXDBBackupComponent(name.substr(0, prefix.size()), prefix))
        return false;

    const fs::path suffix = number == fs::path::string_type::npos ? fs::path {}
                                                                  : fs::path(name.substr(number));
    auto extension = book.extension();
    return sameYXDBBackupComponent(suffix, extension)
           || sameYXDBBackupComponent(suffix, extension.concat(".tmp"))
           || sameYXDBBackupComponent(suffix, book.extension().concat(".replace.bak"));
}

}  // namespace

DatabaseConfig DatabaseCfg;

size_t databaseMaintenanceThreads() noexcept
{
#ifdef MULTI_THREADING
    const auto   maintenance = DatabaseCfg.maintenance;
    const size_t hardware    = std::max(1u, std::thread::hardware_concurrency());
    const size_t requested = maintenance.defaultThreads > 0 ? maintenance.defaultThreads : hardware;
    const size_t maximum   = maintenance.maxThreads > 0 ? maintenance.maxThreads : hardware;
    return std::min(requested, maximum);
#else
    return 1;
#endif
}

uint64_t rapfiDBMemoryBudgetBytes(uint64_t memoryMiB)
{
    constexpr uint64_t MiB = 1024 * 1024;
    constexpr uint64_t Minimum = RapfiDBStorageOptions::MinimumMemoryBudgetBytes;
    constexpr uint64_t Maximum = std::numeric_limits<size_t>::max();
    if (memoryMiB > Maximum / MiB)
        throw std::invalid_argument("rapfidb memory_mib exceeds the platform address-space limit");
    const uint64_t bytes = memoryMiB * MiB;
    if (bytes < Minimum)
        throw std::invalid_argument("rapfidb memory_mib must be at least "
                                    + std::to_string((Minimum + MiB - 1) / MiB));
    return bytes;
}

void requireDatabaseExportPath(const DatabaseConfig &cfg, const fs::path &output)
{
    const auto book        = fs::absolute(databasePath(cfg));
    const auto absolute    = fs::absolute(output);
    const auto normalized  = absolute.lexically_normal();
    const auto destination = fs::weakly_canonical(absolute);
    const auto reject = [&] {
        throw DBStorageError("export destination belongs to the open database: "
                             + pathToConsoleString(output));
    };
    const auto check = [&](const fs::path &artifact) {
        if (sameResolvedPath(normalized, artifact.lexically_normal())
            || sameResolvedPath(destination, fs::weakly_canonical(artifact))
            || equivalentExisting(output, artifact))
            reject();
    };

    check(book);
    check(fs::path(book).concat(".tmp"));
    check(fs::path(book).concat(".replace.bak"));
    if (cfg.type == "rapfidb") {
        const auto wal   = NativeManifest::walPath(book);
        const auto parts = NativeManifest::partsPath(book);
        check(wal);
        check(DBWAL::checkpointTemporaryPath(wal));
        check(DBWAL::checkpointBackupPath(wal));
        check(DBWriterLock::lockPathFor(book));
        check(NativeManifest::temporaryPath(book));
        check(NativeManifest::backupPath(book));
        check(parts);
        const auto resolvedParts = fs::weakly_canonical(parts);
        for (const auto &path : {normalized, destination}) {
            for (auto parent = path.parent_path(); parent != parent.parent_path();
                 parent = parent.parent_path()) {
                if (sameResolvedPath(parent, resolvedParts) || equivalentExisting(parent, parts))
                    reject();
            }
        }
        if (fs::exists(output) && fs::is_directory(parts)) {
            for (const auto &entry : fs::directory_iterator(parts))
                if (equivalentExisting(output, entry.path()))
                    reject();
        }
    }
    else {
        const auto parent = book.parent_path();
        const auto resolvedParent = fs::weakly_canonical(parent);
        for (const auto &path : {normalized, destination}) {
            if (isYXDBBackupName(book, path.filename())
                && (sameResolvedPath(path.parent_path(), resolvedParent)
                    || equivalentExisting(path.parent_path(), parent)))
                reject();
        }
        if (fs::exists(output) && fs::is_directory(parent)) {
            for (const auto &entry : fs::directory_iterator(parent))
                if (isYXDBBackupName(book, entry.path().filename())
                    && equivalentExisting(output, entry.path()))
                    reject();
        }
    }
}

std::unique_ptr<DBStorage> openDBStorage(const DatabaseConfig &cfg,
                                        std::string utf8URL,
                                        DatabaseOpenMode mode)
{
    auto dbPath = databasePath(cfg, utf8URL);
    if (mode == DatabaseOpenMode::ExistingOnly) {
        const auto backup = cfg.type == "rapfidb" ? NativeManifest::backupPath(dbPath)
                                                  : fs::path(dbPath).concat(".replace.bak");
        if (dbPath.empty() || (!fs::exists(dbPath) && !fs::exists(backup)))
            throw DBStorageError("merge source does not exist: " + pathToConsoleString(dbPath));
    }
    if (cfg.type == "yixindb") {
        return std::make_unique<YXDBStorage>(dbPath,
                                             cfg.yixindb.compressedSave,
                                             cfg.yixindb.saveOnClose,
                                             cfg.yixindb.numBackupsOnSave,
                                             cfg.yixindb.ignoreCorrupted,
                                             cfg.yixindb.compressionLevel);
    }
    if (cfg.type == "rapfidb") {
        RapfiDBStorageOptions options;
        options.memoryBudgetBytes = rapfiDBMemoryBudgetBytes(cfg.rapfidb.memoryMiB);
        return std::make_unique<RapfiDBStorage>(std::move(dbPath), options);
    }
    throw std::invalid_argument("unknown database type " + cfg.type);
}

std::unique_ptr<DBStorage> createDBStorage(const DatabaseConfig &cfg,
                                          std::string utf8URL,
                                          DatabaseOpenMode mode)
{
    // A disabled database opens nothing. loadConfig publishes the parsed
    // [database] table atomically, so a true factoryEnabled always pairs with
    // a supported type - no half-parsed state can reach this factory.
    if (!cfg.factoryEnabled)
        return nullptr;

    try {
        auto dbPath = databasePath(cfg, utf8URL);
        bool existing  = std::filesystem::exists(dbPath);
        auto startTime = now();
        MESSAGEL("Opening " << cfg.type << " database at " << pathToConsoleString(dbPath) << " ...");
        auto dbStorage = openDBStorage(cfg, std::move(utf8URL), mode);
        if (existing)
            MESSAGEL("Loaded " << cfg.type << " database (" << dbStorage->size() << " records) using "
                                               << (now() - startTime) << " ms.");
        return dbStorage;
    }
    catch (const std::exception &e) {
        ERRORL("Failed to create " << cfg.type << " database: " << e.what());
        return nullptr;
    }
}

}  // namespace Database
