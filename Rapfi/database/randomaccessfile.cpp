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

#include "randomaccessfile.h"

#include "dbstorage.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <unistd.h>
#endif

namespace Database {
namespace {

    constexpr size_t AllocationAllowance = 16;

    std::string printablePath(const std::filesystem::path::string_type &path)
    {
        return std::filesystem::path(path).u8string();
    }

    [[noreturn]] void
    throwFileError(const char *action, const std::filesystem::path::string_type &path, int error)
    {
        throw DBStorageError(std::string(action) + " '" + printablePath(path)
                             + "': " + std::system_category().message(error));
    }

    [[noreturn]] void throwBoundsError(const std::filesystem::path::string_type &path,
                                       uint64_t                     offset,
                                       size_t                       length,
                                       uint64_t                     fileSize)
    {
        throw DBStorageError("Read outside database file '" + printablePath(path) + "' (offset "
                             + std::to_string(offset) + ", length " + std::to_string(length)
                             + ", size " + std::to_string(fileSize) + ")");
    }

}  // namespace

class RandomAccessFile::Impl
{
public:
    Impl(const std::filesystem::path &path, Mode mode);
    ~Impl();
    void tryMap() noexcept;

    void validateRange(uint64_t offset, size_t length) const
    {
        const uint64_t length64 = static_cast<uint64_t>(length);
        if (offset > fileSize || length64 > fileSize - offset)
            throwBoundsError(path, offset, length, fileSize);
    }

    void readExact(uint64_t offset, void *destination, size_t length) const;

    std::filesystem::path::string_type path;
    uint64_t              fileSize  = 0;
    const uint8_t        *mappedPtr = nullptr;

#if defined(_WIN32)
    HANDLE fileHandle    = INVALID_HANDLE_VALUE;
    HANDLE mappingHandle = nullptr;
#else
    int fileDescriptor = -1;
#endif
};

#if defined(_WIN32)

RandomAccessFile::Impl::Impl(const std::filesystem::path &filePath, Mode mode)
    : path(filePath.native())
{
    fileHandle = CreateFileW(path.c_str(),
                             GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr,
                             OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                             nullptr);
    if (fileHandle == INVALID_HANDLE_VALUE)
        throwFileError("Unable to open database file", path, static_cast<int>(GetLastError()));

    LARGE_INTEGER size;
    if (!GetFileSizeEx(fileHandle, &size)) {
        int error = static_cast<int>(GetLastError());
        CloseHandle(fileHandle);
        fileHandle = INVALID_HANDLE_VALUE;
        throwFileError("Unable to determine database file size", path, error);
    }
    if (size.QuadPart < 0) {
        CloseHandle(fileHandle);
        fileHandle = INVALID_HANDLE_VALUE;
        throw DBStorageError("Database file has a negative size: '" + printablePath(path) + "'");
    }
    fileSize = static_cast<uint64_t>(size.QuadPart);

    if (mode == Mode::PreferMapping)
        tryMap();
}

void RandomAccessFile::Impl::tryMap() noexcept
{
    if (!mappedPtr && fileSize != 0
        && fileSize <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        mappingHandle = CreateFileMappingW(fileHandle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mappingHandle) {
            mappedPtr =
                static_cast<const uint8_t *>(MapViewOfFile(mappingHandle, FILE_MAP_READ, 0, 0, 0));
            if (!mappedPtr) {
                CloseHandle(mappingHandle);
                mappingHandle = nullptr;
            }
        }
    }
}

RandomAccessFile::Impl::~Impl()
{
    if (mappedPtr)
        UnmapViewOfFile(mappedPtr);
    if (mappingHandle)
        CloseHandle(mappingHandle);
    if (fileHandle != INVALID_HANDLE_VALUE)
        CloseHandle(fileHandle);
}

void RandomAccessFile::Impl::readExact(uint64_t offset, void *destination, size_t length) const
{
    validateRange(offset, length);
    if (length == 0)
        return;
    if (!destination)
        throw DBStorageError("Null destination while reading database file '" + printablePath(path)
                             + "'");

    uint8_t *out       = static_cast<uint8_t *>(destination);
    size_t   remaining = length;
    while (remaining != 0) {
        DWORD chunk = static_cast<DWORD>(
            std::min<size_t>(remaining, static_cast<size_t>(std::numeric_limits<DWORD>::max())));

        OVERLAPPED overlapped {};
        overlapped.Offset     = static_cast<DWORD>(offset);
        overlapped.OffsetHigh = static_cast<DWORD>(offset >> 32);
        overlapped.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!overlapped.hEvent)
            throwFileError("Unable to create database read event",
                           path,
                           static_cast<int>(GetLastError()));

        DWORD bytesRead = 0;
        BOOL  completed = ReadFile(fileHandle, out, chunk, &bytesRead, &overlapped);
        if (!completed) {
            DWORD error = GetLastError();
            if (error == ERROR_IO_PENDING) {
                completed = GetOverlappedResult(fileHandle, &overlapped, &bytesRead, TRUE);
                if (!completed)
                    error = GetLastError();
            }
            if (!completed) {
                CloseHandle(overlapped.hEvent);
                throwFileError("Unable to read database file", path, static_cast<int>(error));
            }
        }
        CloseHandle(overlapped.hEvent);

        if (bytesRead != chunk)
            throw DBStorageError("Unexpected end of database file '" + printablePath(path) + "'");
        out += bytesRead;
        offset += bytesRead;
        remaining -= bytesRead;
    }
}

#else

RandomAccessFile::Impl::Impl(const std::filesystem::path &filePath, Mode mode)
    : path(filePath.native())
{
    fileDescriptor = ::open(path.c_str(), O_RDONLY);
    if (fileDescriptor < 0)
        throwFileError("Unable to open database file", path, errno);

    struct stat status;
    if (::fstat(fileDescriptor, &status) != 0) {
        int error = errno;
        ::close(fileDescriptor);
        fileDescriptor = -1;
        throwFileError("Unable to determine database file size", path, error);
    }
    if (status.st_size < 0) {
        ::close(fileDescriptor);
        fileDescriptor = -1;
        throw DBStorageError("Database file has a negative size: '" + printablePath(path) + "'");
    }
    fileSize = static_cast<uint64_t>(status.st_size);

    if (mode == Mode::PreferMapping)
        tryMap();
}

void RandomAccessFile::Impl::tryMap() noexcept
{
    #if !defined(__EMSCRIPTEN__)
    if (!mappedPtr && fileSize != 0
        && fileSize <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        void *address = ::mmap(nullptr,
                               static_cast<size_t>(fileSize),
                               PROT_READ,
                               MAP_PRIVATE,
                               fileDescriptor,
                               0);
        if (address != MAP_FAILED)
            mappedPtr = static_cast<const uint8_t *>(address);
    }
    #endif
}

RandomAccessFile::Impl::~Impl()
{
    if (mappedPtr)
        ::munmap(const_cast<uint8_t *>(mappedPtr), static_cast<size_t>(fileSize));
    if (fileDescriptor >= 0)
        ::close(fileDescriptor);
}

void RandomAccessFile::Impl::readExact(uint64_t offset, void *destination, size_t length) const
{
    validateRange(offset, length);
    if (length == 0)
        return;
    if (!destination)
        throw DBStorageError("Null destination while reading database file '" + printablePath(path)
                             + "'");

    uint8_t *out       = static_cast<uint8_t *>(destination);
    size_t   remaining = length;
    while (remaining != 0) {
        size_t chunk =
            std::min<size_t>(remaining, static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
        ssize_t bytesRead;
        do {
            bytesRead = ::pread(fileDescriptor, out, chunk, static_cast<off_t>(offset));
        } while (bytesRead < 0 && errno == EINTR);

        if (bytesRead < 0)
            throwFileError("Unable to read database file", path, errno);
        if (bytesRead == 0)
            throw DBStorageError("Unexpected end of database file '" + printablePath(path) + "'");

        out += bytesRead;
        offset += static_cast<uint64_t>(bytesRead);
        remaining -= static_cast<size_t>(bytesRead);
    }
}

#endif

RandomAccessFile::RandomAccessFile(const std::filesystem::path &path, Mode mode)
    : impl(std::make_unique<Impl>(path, mode))
{}

RandomAccessFile::~RandomAccessFile() = default;

RandomAccessFile::RandomAccessFile(RandomAccessFile &&) noexcept = default;

RandomAccessFile &RandomAccessFile::operator=(RandomAccessFile &&) noexcept = default;

uint64_t RandomAccessFile::size() const noexcept
{
    return impl ? impl->fileSize : 0;
}

bool RandomAccessFile::mapped() const noexcept
{
    return impl && impl->mappedPtr;
}

void RandomAccessFile::tryMap() noexcept
{
    if (impl)
        impl->tryMap();
}

size_t RandomAccessFile::ownedBytes() const noexcept
{
    return impl ? sizeof(Impl)
                      + (impl->path.capacity() + 1) * sizeof(std::filesystem::path::value_type)
                      + 2 * AllocationAllowance
                : 0;
}

size_t RandomAccessFile::ownedBytesUpperBound(size_t nativePathLength) noexcept
{
    constexpr size_t width = sizeof(std::filesystem::path::value_type);
    constexpr size_t fixed = sizeof(Impl) + sizeof(std::filesystem::path::string_type)
                             + 2 * AllocationAllowance;
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    if (nativePathLength >= (maximum - fixed) / (2 * width))
        return maximum;
    return fixed + 2 * (nativePathLength + 1) * width;
}

void RandomAccessFile::readExactBuffered(uint64_t offset, void *destination, size_t length) const
{
    if (!impl)
        throw DBStorageError("Attempted to read from a moved database file");
    impl->readExact(offset, destination, length);
}

const uint8_t *
RandomAccessFile::view(uint64_t offset, size_t length, std::vector<uint8_t> &scratch) const
{
    if (!impl)
        throw DBStorageError("Attempted to read from a moved database file");
    impl->validateRange(offset, length);
    if (impl->mappedPtr)
        return impl->mappedPtr + offset;
    scratch.resize(length);
    if (length != 0)
        impl->readExact(offset, scratch.data(), length);
    return length != 0 ? scratch.data() : nullptr;
}

}  // namespace Database
