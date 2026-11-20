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

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace Database {

/// A read-only file that prefers a whole-file mapping and falls back to
/// positional reads. The positional path can be forced to exercise platforms
/// where file mappings are unavailable, including the Emscripten build.
class RandomAccessFile
{
public:
    enum class Mode {
        PreferMapping,
        Buffered,
    };

    explicit RandomAccessFile(const std::filesystem::path &path, Mode mode = Mode::PreferMapping);
    ~RandomAccessFile();

    RandomAccessFile(RandomAccessFile &&) noexcept;
    RandomAccessFile &operator=(RandomAccessFile &&) noexcept;
    RandomAccessFile(const RandomAccessFile &)            = delete;
    RandomAccessFile &operator=(const RandomAccessFile &) = delete;

    uint64_t size() const noexcept;
    bool     mapped() const noexcept;
    /// Attempt mapping the retained file before concurrent use. Idempotent;
    /// unavailable mappings leave the same buffered handle active.
    void tryMap() noexcept;
    /// Implementation and retained native path storage, including a small
    /// allocation allowance; excludes OS handles and mapped-file residency.
    size_t ownedBytes() const noexcept;
    /// Construction bound for the retained native path under the existing
    /// doubled-string-capacity convention. Overflow returns SIZE_MAX.
    static size_t ownedBytesUpperBound(size_t nativePathLength) noexcept;

    /// Read exactly length bytes through the retained file handle even when a
    /// whole-file mapping is available. Sequential full-file scans use this
    /// path to keep their resident working set bounded.
    void readExactBuffered(uint64_t offset, void *destination, size_t length) const;

    /// Return a contiguous view of a range. A mapped range points directly
    /// into the file; otherwise scratch owns the bytes until it is modified.
    /// A zero-length range may return nullptr.
    const uint8_t *view(uint64_t offset, size_t length, std::vector<uint8_t> &scratch) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Database
