/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2026 Rapfi developers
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

#include "dbstorage.h"

#include <cstdint>
#include <filesystem>
#include <string>

namespace Database {

class DBWriterLockError : public DBStorageError
{
public:
    explicit DBWriterLockError(const std::string &message) : DBStorageError(message) {}
};

/// An exclusive process-lifetime writer lease for a database path.
///
/// Ownership is represented by a held operating-system lock on the stable
/// sibling `<database path>.lock`; the lock file is deliberately not removed
/// on release because unlinking a lock file permits inode-replacement races.
/// Read-only database users do not need to acquire this lease.
///
/// Emscripten has no inter-process lock primitive. Its implementation is an
/// explicit in-process exclusion fallback; an embedding runtime must serialize
/// access to a persistent mount, just as it must arrange asynchronous syncfs()
/// durability for IDBFS rather than ordinary MEMFS.
class DBWriterLock
{
public:
    enum class OpenMode {
        CreateOrOpen,
        ExistingOnly,
    };

    explicit DBWriterLock(const std::filesystem::path &databasePath,
                          OpenMode                     mode = OpenMode::CreateOrOpen);
    ~DBWriterLock();

    DBWriterLock(DBWriterLock &&other) noexcept;
    DBWriterLock &operator=(DBWriterLock &&other) noexcept;
    DBWriterLock(const DBWriterLock &)            = delete;
    DBWriterLock &operator=(const DBWriterLock &) = delete;

    bool                         ownsLock() const noexcept;
    const std::filesystem::path &path() const noexcept { return lockPath_; }

    static std::filesystem::path lockPathFor(const std::filesystem::path &databasePath);

private:
    void release() noexcept;

    std::filesystem::path lockPath_;
    std::intptr_t         nativeHandle_ = -1;
#if defined(__EMSCRIPTEN__)
    std::string inProcessKey_;
#endif
};

}  // namespace Database
