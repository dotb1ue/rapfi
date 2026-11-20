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

#include "durablefile.h"

#if defined(__EMSCRIPTEN__)

    #include <cerrno>
    #include <emscripten/em_asm.h>

namespace Database::DurableFile {

bool moveFreshFile(const std::filesystem::path &source,
                   const std::filesystem::path &destination,
                   std::error_code &error) noexcept
{
    int result = MAIN_THREAD_EM_ASM_INT({
        var target = UTF8ToString($1);
        var status = FS.analyzePath(target, true);
        if (status.exists) return $2;
        if (status.error !== $3) return status.error || $4;
        try {
            FS.rename(UTF8ToString($0), target);
            return 0;
        } catch (failure) {
            return failure.errno || $4;
        }
    }, source.c_str(), destination.c_str(), EEXIST, ENOENT, EIO);
    error.assign(result, std::generic_category());
    return !error;
}

bool syncFile(const std::filesystem::path &, std::error_code &error) noexcept
{
    // Emscripten's virtual filesystems have no synchronous durability primitive.
    // Persistent mounts must additionally be committed by the embedding runtime
    // with FS.syncfs(). Closing the stream is the strongest synchronous guarantee.
    error.clear();
    return true;
}

ReplaceOutcome recoverableReplace(const std::filesystem::path &source,
                                  const std::filesystem::path &destination,
                                  const std::filesystem::path &,
                                  std::error_code             &error) noexcept
{
    std::filesystem::rename(source, destination, error);
    return error ? ReplaceOutcome::Unchanged : ReplaceOutcome::Published;
}

bool restoreBackup(const std::filesystem::path &recoveryBackup,
                   const std::filesystem::path &destination,
                   std::error_code             &error) noexcept
{
    std::filesystem::rename(recoveryBackup, destination, error);
    return !error;
}

bool syncParentDirectory(const std::filesystem::path &, std::error_code &error) noexcept
{
    // Directory persistence is likewise completed by the embedding runtime's
    // asynchronous FS.syncfs() call for IDBFS and similar persistent backends.
    error.clear();
    return true;
}

}  // namespace Database::DurableFile

#elif defined(_WIN32)

    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>

namespace {

void setWindowsError(std::error_code &error) noexcept
{
    error.assign(static_cast<int>(GetLastError()), std::system_category());
}

void setWindowsError(std::error_code &error, DWORD value) noexcept
{
    error.assign(static_cast<int>(value), std::system_category());
}

bool isMissingPathError(DWORD error) noexcept
{
    return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
}

#if defined(RAPFI_DURABLEFILE_TEST_HOOKS)
bool                                                        HasInjectedReplaceFailure = false;
Database::DurableFile::Detail::ReplaceFailureForTesting     InjectedReplaceFailure;

DWORD consumeInjectedReplaceFailure() noexcept
{
    if (!HasInjectedReplaceFailure)
        return ERROR_SUCCESS;
    HasInjectedReplaceFailure = false;
    switch (InjectedReplaceFailure) {
    case Database::DurableFile::Detail::ReplaceFailureForTesting::UnableToRemoveReplaced:
        return ERROR_UNABLE_TO_REMOVE_REPLACED;
    case Database::DurableFile::Detail::ReplaceFailureForTesting::UnableToMoveReplacement:
        return ERROR_UNABLE_TO_MOVE_REPLACEMENT;
    case Database::DurableFile::Detail::ReplaceFailureForTesting::UnableToMoveReplacement2:
        return ERROR_UNABLE_TO_MOVE_REPLACEMENT_2;
    case Database::DurableFile::Detail::ReplaceFailureForTesting::Other:
        return ERROR_ACCESS_DENIED;
    }
    return ERROR_ACCESS_DENIED;
}
#endif

}  // namespace

namespace Database::DurableFile {

bool syncFile(const std::filesystem::path &path, std::error_code &error) noexcept
{
    HANDLE file = CreateFileW(path.c_str(),
                              GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr,
                              OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL,
                              nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        setWindowsError(error);
        return false;
    }

    if (!FlushFileBuffers(file)) {
        setWindowsError(error);
        CloseHandle(file);
        return false;
    }

    if (!CloseHandle(file)) {
        setWindowsError(error);
        return false;
    }

    error.clear();
    return true;
}

ReplaceOutcome recoverableReplace(const std::filesystem::path &source,
                                  const std::filesystem::path &destination,
                                  const std::filesystem::path &recoveryBackup,
                                  std::error_code             &error) noexcept
{
    DWORD backupAttributes = GetFileAttributesW(recoveryBackup.c_str());
    if (backupAttributes != INVALID_FILE_ATTRIBUTES) {
        error = std::make_error_code(std::errc::file_exists);
        return ReplaceOutcome::RecoveryRequired;
    }
    DWORD backupError = GetLastError();
    if (!isMissingPathError(backupError)) {
        setWindowsError(error, backupError);
        return ReplaceOutcome::RecoveryRequired;
    }

    DWORD destinationAttributes = GetFileAttributesW(destination.c_str());
    if (destinationAttributes != INVALID_FILE_ATTRIBUTES) {
#if defined(RAPFI_DURABLEFILE_TEST_HOOKS)
        DWORD injectedError = consumeInjectedReplaceFailure();
        if (injectedError != ERROR_SUCCESS) {
            if (injectedError == ERROR_UNABLE_TO_MOVE_REPLACEMENT_2
                && !MoveFileExW(destination.c_str(),
                                recoveryBackup.c_str(),
                                MOVEFILE_WRITE_THROUGH)) {
                setWindowsError(error);
                return ReplaceOutcome::RecoveryRequired;
            }
            setWindowsError(error, injectedError);
            return injectedError == ERROR_UNABLE_TO_MOVE_REPLACEMENT_2
                     ? ReplaceOutcome::RecoveryRequired
                     : ReplaceOutcome::Unchanged;
        }
#endif
        if (ReplaceFileW(destination.c_str(),
                         source.c_str(),
                         recoveryBackup.c_str(),
                         0,
                         nullptr,
                         nullptr)) {
            error.clear();
            return ReplaceOutcome::Published;
        }
        DWORD replaceError = GetLastError();
        setWindowsError(error, replaceError);
        if (replaceError == ERROR_UNABLE_TO_MOVE_REPLACEMENT_2)
            return ReplaceOutcome::RecoveryRequired;
        return ReplaceOutcome::Unchanged;
    }

    DWORD attributeError = GetLastError();
    if (!isMissingPathError(attributeError)) {
        setWindowsError(error, attributeError);
        return ReplaceOutcome::RecoveryRequired;
    }

    if (!moveFreshFile(source, destination, error)) {
        // A destination that appeared after the absence check must be validated
        // by the caller. Replacing it here would have no established old payload
        // to place in the recovery backup.
        destinationAttributes = GetFileAttributesW(destination.c_str());
        if (destinationAttributes != INVALID_FILE_ATTRIBUTES)
            return ReplaceOutcome::RecoveryRequired;
        DWORD secondAttributeError = GetLastError();
        return isMissingPathError(secondAttributeError) ? ReplaceOutcome::Unchanged
                                                        : ReplaceOutcome::RecoveryRequired;
    }

    return ReplaceOutcome::Published;
}

bool moveFreshFile(const std::filesystem::path &source,
                   const std::filesystem::path &destination,
                   std::error_code &error) noexcept
{
    if (!MoveFileExW(source.c_str(), destination.c_str(), MOVEFILE_WRITE_THROUGH)) {
        setWindowsError(error);
        return false;
    }
    error.clear();
    return true;
}

bool restoreBackup(const std::filesystem::path &recoveryBackup,
                   const std::filesystem::path &destination,
                   std::error_code             &error) noexcept
{
    DWORD backupAttributes = GetFileAttributesW(recoveryBackup.c_str());
    if (backupAttributes == INVALID_FILE_ATTRIBUTES) {
        setWindowsError(error);
        return false;
    }

    DWORD destinationAttributes = GetFileAttributesW(destination.c_str());
    if (destinationAttributes != INVALID_FILE_ATTRIBUTES) {
        if (!DeleteFileW(destination.c_str())) {
            setWindowsError(error);
            return false;
        }
    }
    else {
        DWORD attributeError = GetLastError();
        if (!isMissingPathError(attributeError)) {
            setWindowsError(error, attributeError);
            return false;
        }
    }

    return moveFreshFile(recoveryBackup, destination, error);
}

bool syncParentDirectory(const std::filesystem::path &, std::error_code &error) noexcept
{
    // Win32 exposes no supported directory-fsync equivalent. Callers explicitly
    // reopen and flush a replaced canonical file; initial publication and backup
    // restoration use MOVEFILE_WRITE_THROUGH.
    error.clear();
    return true;
}

#if defined(RAPFI_DURABLEFILE_TEST_HOOKS)
namespace Detail {

void failNextReplaceForTesting(ReplaceFailureForTesting failure) noexcept
{
    InjectedReplaceFailure    = failure;
    HasInjectedReplaceFailure = true;
}

}  // namespace Detail
#endif

}  // namespace Database::DurableFile

#else

    #include <cerrno>
    #include <cstdio>
    #include <fcntl.h>
    #include <unistd.h>
    #if defined(__linux__)
        #include <linux/fs.h>
        #include <sys/syscall.h>
    #endif

namespace {

bool syncDescriptor(int descriptor, std::error_code &error) noexcept
{
    int result;
    do {
        result = ::fsync(descriptor);
    } while (result != 0 && errno == EINTR);

    if (result != 0) {
        error.assign(errno, std::generic_category());
        ::close(descriptor);
        return false;
    }

    if (::close(descriptor) != 0) {
        error.assign(errno, std::generic_category());
        return false;
    }

    error.clear();
    return true;
}

}  // namespace

namespace Database::DurableFile {

bool moveFreshFile(const std::filesystem::path &source,
                   const std::filesystem::path &destination,
                   std::error_code &error) noexcept
{
    error.clear();
#if defined(SYS_renameat2) && defined(RENAME_NOREPLACE)
    if (::syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD, destination.c_str(),
                  RENAME_NOREPLACE) == 0)
        return true;
    if (errno != ENOSYS && errno != EINVAL && errno != EOPNOTSUPP) {
        error.assign(errno, std::generic_category());
        return false;
    }
#elif defined(__APPLE__) && defined(RENAME_EXCL)
    if (::renamex_np(source.c_str(), destination.c_str(), RENAME_EXCL) == 0)
        return true;
    if (errno != ENOTSUP) {
        error.assign(errno, std::generic_category());
        return false;
    }
#endif
    if (::link(source.c_str(), destination.c_str()) || ::unlink(source.c_str()))
        error.assign(errno, std::generic_category());
    return !error;
}

bool syncFile(const std::filesystem::path &path, std::error_code &error) noexcept
{
    int flags = O_RDONLY;
    #if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
    #endif
    int file = ::open(path.c_str(), flags);
    if (file < 0) {
        error.assign(errno, std::generic_category());
        return false;
    }
    return syncDescriptor(file, error);
}

ReplaceOutcome recoverableReplace(const std::filesystem::path &source,
                                  const std::filesystem::path &destination,
                                  const std::filesystem::path &,
                                  std::error_code             &error) noexcept
{
    if (::rename(source.c_str(), destination.c_str()) != 0) {
        error.assign(errno, std::generic_category());
        return ReplaceOutcome::Unchanged;
    }

    error.clear();
    return ReplaceOutcome::Published;
}

bool restoreBackup(const std::filesystem::path &recoveryBackup,
                   const std::filesystem::path &destination,
                   std::error_code             &error) noexcept
{
    if (::rename(recoveryBackup.c_str(), destination.c_str()) != 0) {
        error.assign(errno, std::generic_category());
        return false;
    }

    error.clear();
    return true;
}

bool syncParentDirectory(const std::filesystem::path &path, std::error_code &error) noexcept
{
    std::filesystem::path parent;
    try {
        parent = path.parent_path();
        if (parent.empty())
            parent = ".";
    }
    catch (const std::filesystem::filesystem_error &e) {
        error = e.code();
        return false;
    }
    catch (...) {
        error = std::make_error_code(std::errc::invalid_argument);
        return false;
    }

    int flags = O_RDONLY;
    #if defined(O_DIRECTORY)
    flags |= O_DIRECTORY;
    #endif
    #if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
    #endif
    int directory = ::open(parent.c_str(), flags);
    if (directory < 0) {
        error.assign(errno, std::generic_category());
        return false;
    }
    return syncDescriptor(directory, error);
}

}  // namespace Database::DurableFile

#endif
