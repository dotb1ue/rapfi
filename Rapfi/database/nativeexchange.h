/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2026  Rapfi developers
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

#include "nativerun.h"
#include "yxdbformat.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace Database {

struct NativeExchangeOptions
{
    /// Bounds external-sort chunks and merge heads, separately from codec scratch.
    size_t sortMemoryBytes = 64ull * 1024 * 1024;
    uint16_t legacyFileCodePage = 0;
    NativePageCompression pageCompression = NativePolicy::PageCompression;
    YXDBFormat::Container yxdbContainer = YXDBFormat::Container::LZ4Frame;
    int yxdbCompressionLevel = 3;
};

struct NativeExchangeResult
{
    uint64_t sourceRecords = 0;
    uint64_t recordCount = 0;
    uint64_t duplicateRecords = 0;
    uint64_t sourceBytes = 0;
    uint64_t destinationBytes = 0;
    bool usedExternalSort = false;
};

/// Fresh destinations only. Existing roots, sidecars and conversion stages reject.
/// Sources are opened without mutation. Import preserves the first physical
/// ordinary occurrence of each complete colored identity. Output publication
/// follows complete source validation and bounded candidate verification.
/// Native paths use RapfiDBStorage's .rdb suffix resolution.
/// Throws DBStorageError on invalid input, bounds, I/O or publication failure.
NativeExchangeResult convertYXDBToNative(const std::filesystem::path &source,
                                         const std::filesystem::path &destination,
                                         const NativeExchangeOptions &options = {});

/// Exports one exclusively leased, checked native snapshot without repairing,
/// compacting or changing source files. The current complete committed WAL view
/// is included. Output is V2, with explicit uint64-to-wire count validation.
/// The source's existing stable .lock file is required.
NativeExchangeResult convertNativeToYXDB(const std::filesystem::path &source,
                                         const std::filesystem::path &destination,
                                         const NativeExchangeOptions &options = {});

}  // namespace Database
