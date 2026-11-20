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

#if defined(COMMAND_MODULES) && defined(MULTI_THREADING) && !defined(__EMSCRIPTEN__)
    #define RAPFI_YXDB_PARALLEL_IO 1
#else
    #define RAPFI_YXDB_PARALLEL_IO 0
#endif

#if RAPFI_YXDB_PARALLEL_IO

    #include <cstddef>
    #include <iosfwd>
    #include <memory>

namespace Database {

/// Bounded parallel HC3 compression for one linked, checksummed LZ4 frame.
/// Only the calling serialization thread accesses stream(), finish(), and the
/// sink. The sink must outlive this object. At most two 1 MiB jobs per worker
/// retain their input and output, including jobs awaiting ordered publication.
class YXDBParallelCompressor
{
public:
    static constexpr size_t MaxWorkers = 16;

    /// workerCount must be in [1, MaxWorkers]. Construction writes the header.
    YXDBParallelCompressor(std::ostream &sink, size_t workerCount);
    ~YXDBParallelCompressor() noexcept;

    YXDBParallelCompressor(const YXDBParallelCompressor &)            = delete;
    YXDBParallelCompressor(YXDBParallelCompressor &&)                 = delete;
    YXDBParallelCompressor &operator=(const YXDBParallelCompressor &) = delete;
    YXDBParallelCompressor &operator=(YXDBParallelCompressor &&)      = delete;

    /// Checked writable stream. Do not disable its exception mask. Flushing the
    /// stream does not finalize the frame; finish() is required for success.
    std::ostream &stream();

    /// Drains workers in order, writes the end marker/content checksum, and
    /// checks the sink flush. Throws on input, worker, or sink failure. Repeated
    /// successful calls are harmless. Destruction only cancels and joins work;
    /// it never writes a footer or turns an unfinished frame into a success.
    void finish();

private:
    class Data;
    std::unique_ptr<Data> data;
};

}  // namespace Database

#endif
