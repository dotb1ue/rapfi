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

#include "dbwriterlock.h"

#include <system_error>
#include <utility>

#if defined(__EMSCRIPTEN__)
    #include <fstream>
    #include <mutex>
    #include <set>
#elif defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <cerrno>
    #include <fcntl.h>
    #include <sys/file.h>
    #include <unistd.h>
#endif

namespace {

using namespace Database;

std::string errorMessage(const char *operation, const std::error_code &error)
{
    return std::string("database writer lock: ") + operation + ": " + error.message();
}

#if defined(__EMSCRIPTEN__)

std::mutex            inProcessMutex;
std::set<std::string> inProcessLocks;

std::string normalizedKey(const std::filesystem::path &path)
{
    try {
        return std::filesystem::absolute(path).lexically_normal().generic_string();
    }
    catch (...) {
        return path.lexically_normal().generic_string();
    }
}

#elif defined(_WIN32)

std::error_code windowsError() noexcept
{
    return {static_cast<int>(GetLastError()), std::system_category()};
}

#endif

}  // namespace

namespace Database {

std::filesystem::path DBWriterLock::lockPathFor(const std::filesystem::path &databasePath)
{
    if (databasePath.empty())
        throw DBWriterLockError("database writer lock: database path is empty");
    std::filesystem::path result = databasePath;
    result += ".lock";
    return result;
}

DBWriterLock::DBWriterLock(const std::filesystem::path &databasePath, OpenMode mode)
    : lockPath_(lockPathFor(databasePath))
{
#if defined(__EMSCRIPTEN__)
    if (mode == OpenMode::ExistingOnly) {
        std::error_code error;
        bool            exists = std::filesystem::exists(lockPath_, error);
        if (error || !exists)
            throw DBWriterLockError(errorMessage(
                "existing lock file is unavailable",
                error ? error : std::make_error_code(std::errc::no_such_file_or_directory)));
    }
    else {
        std::ofstream marker(lockPath_, std::ios::binary | std::ios::app);
        marker.close();
        if (!marker)
            throw DBWriterLockError("database writer lock: cannot create stable lock file");
    }
    inProcessKey_ = normalizedKey(lockPath_);
    std::lock_guard<std::mutex> guard(inProcessMutex);
    if (!inProcessLocks.insert(inProcessKey_).second)
        throw DBWriterLockError("database writer lock: already held in this process");
    nativeHandle_ = 0;
#elif defined(_WIN32)
    HANDLE handle = CreateFileW(lockPath_.c_str(),
                                GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr,
                                mode == OpenMode::ExistingOnly ? OPEN_EXISTING : OPEN_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL,
                                nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw DBWriterLockError(errorMessage("cannot open lock file", windowsError()));

    OVERLAPPED range {};
    if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &range)) {
        std::error_code error = windowsError();
        CloseHandle(handle);
        throw DBWriterLockError(errorMessage("lock is already held", error));
    }
    nativeHandle_ = reinterpret_cast<std::intptr_t>(handle);
#else
    int flags = O_RDWR;
    if (mode == OpenMode::CreateOrOpen)
        flags |= O_CREAT;
    #if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
    #endif
    int descriptor = ::open(lockPath_.c_str(), flags, 0666);
    if (descriptor < 0)
        throw DBWriterLockError(
            errorMessage("cannot open lock file", std::error_code(errno, std::generic_category())));

    int result;
    do {
        result = ::flock(descriptor, LOCK_EX | LOCK_NB);
    } while (result != 0 && errno == EINTR);
    if (result != 0) {
        std::error_code error(errno, std::generic_category());
        ::close(descriptor);
        throw DBWriterLockError(errorMessage("lock is already held", error));
    }
    nativeHandle_ = descriptor;
#endif
}

DBWriterLock::~DBWriterLock()
{
    release();
}

DBWriterLock::DBWriterLock(DBWriterLock &&other) noexcept
    : lockPath_(std::move(other.lockPath_))
    , nativeHandle_(other.nativeHandle_)
#if defined(__EMSCRIPTEN__)
    , inProcessKey_(std::move(other.inProcessKey_))
#endif
{
    other.nativeHandle_ = -1;
}

DBWriterLock &DBWriterLock::operator=(DBWriterLock &&other) noexcept
{
    if (this != &other) {
        release();
        lockPath_           = std::move(other.lockPath_);
        nativeHandle_       = other.nativeHandle_;
        other.nativeHandle_ = -1;
#if defined(__EMSCRIPTEN__)
        inProcessKey_ = std::move(other.inProcessKey_);
#endif
    }
    return *this;
}

bool DBWriterLock::ownsLock() const noexcept
{
    return nativeHandle_ != -1;
}

void DBWriterLock::release() noexcept
{
    if (!ownsLock())
        return;

#if defined(__EMSCRIPTEN__)
    {
        std::lock_guard<std::mutex> guard(inProcessMutex);
        inProcessLocks.erase(inProcessKey_);
    }
    inProcessKey_.clear();
#elif defined(_WIN32)
    HANDLE     handle = reinterpret_cast<HANDLE>(nativeHandle_);
    OVERLAPPED range {};
    UnlockFileEx(handle, 0, 1, 0, &range);
    CloseHandle(handle);
#else
    int descriptor = static_cast<int>(nativeHandle_);
    ::flock(descriptor, LOCK_UN);
    ::close(descriptor);
#endif
    nativeHandle_ = -1;
}

}  // namespace Database
