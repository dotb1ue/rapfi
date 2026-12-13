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

#include <filesystem>
#include <system_error>

namespace Database::DurableFile {

/// Observable path state after a recoverable publication attempt.
///
/// Unchanged describes only the platform's documented path postcondition. The
/// caller must still reopen and validate the exact expected destination before
/// deleting either recovery artifact. RecoveryRequired means that one or more
/// names may have moved and no cleanup is safe until the caller reconciles them.
enum class ReplaceOutcome {
    Published,
    Unchanged,
    RecoveryRequired,
};

/// Flushes all buffered data for an already closed file to durable storage.
bool syncFile(const std::filesystem::path &path, std::error_code &error) noexcept;

bool moveFreshFile(const std::filesystem::path &source,
                   const std::filesystem::path &destination,
                   std::error_code &error) noexcept;

/// Publishes source at destination using a stable recovery backup when replacing
/// an existing Windows file. All paths must be distinct siblings and recoveryBackup
/// must not exist when this function is called. POSIX retains its single atomic
/// rename and does not create recoveryBackup.
ReplaceOutcome recoverableReplace(const std::filesystem::path &source,
                                  const std::filesystem::path &destination,
                                  const std::filesystem::path &recoveryBackup,
                                  std::error_code             &error) noexcept;

/// Restores a caller-validated recovery backup at destination. On Windows an
/// existing destination is removed only after the caller has established that
/// recoveryBackup is valid. A false return preserves the backup path.
bool restoreBackup(const std::filesystem::path &recoveryBackup,
                   const std::filesystem::path &destination,
                   std::error_code             &error) noexcept;

/// Flushes the parent directory entry containing path when the platform supports it.
bool syncParentDirectory(const std::filesystem::path &path, std::error_code &error) noexcept;

#if defined(RAPFI_DURABLEFILE_TEST_HOOKS) && defined(_WIN32)
namespace Detail {

enum class ReplaceFailureForTesting {
    UnableToRemoveReplaced,
    UnableToMoveReplacement,
    UnableToMoveReplacement2,
    Other,
};

void failNextReplaceForTesting(ReplaceFailureForTesting failure) noexcept;

}  // namespace Detail
#endif

}  // namespace Database::DurableFile
