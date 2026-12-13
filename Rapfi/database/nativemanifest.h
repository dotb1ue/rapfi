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

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace Database {

class NativeManifestError : public DBStorageError
{
public:
    explicit NativeManifestError(const std::string &message) : DBStorageError(message) {}
};

struct NativeKeyBound
{
    enum class Kind : uint8_t { NegativeInfinity = 0, Key = 1, PositiveInfinity = 2 };
    Kind        kind = Kind::NegativeInfinity;
    std::string key;

    static NativeKeyBound negativeInfinity() { return {}; }
    static NativeKeyBound positiveInfinity() { return {Kind::PositiveInfinity, {}}; }
    static NativeKeyBound finite(std::string key) { return {Kind::Key, std::move(key)}; }
};

bool operator==(const NativeKeyBound &lhs, const NativeKeyBound &rhs) noexcept;
bool operator!=(const NativeKeyBound &lhs, const NativeKeyBound &rhs) noexcept;
int compareNativeBounds(const NativeKeyBound &lhs, const NativeKeyBound &rhs) noexcept;

struct NativeSegmentRef
{
    /// Zero identifies an empty ownership range with no physical file.
    uint64_t       id = 0;
    NativeKeyBound lower;
    NativeKeyBound upper = NativeKeyBound::positiveInfinity();
    uint64_t       recordCount = 0;
    uint64_t       fileBytes = 0;
};

struct NativeManifest
{
    using UUID = std::array<uint8_t, 16>;
    /// Must validate all referenced segment headers, lengths and family/range bindings.
    using Validator = std::function<void(const NativeManifest &)>;

    static constexpr uint32_t FormatVersion = 1;
    static constexpr uint64_t MaximumBytes = 64ull * 1024 * 1024;

    UUID                          family {};
    uint64_t                      generation = 1;
    uint64_t                      appliedLSN = 0;
    uint64_t                      recordCount = 0;
    std::vector<NativeSegmentRef> segments;

    /// Checks exact key encodings, disjoint full coverage, counts, IDs and limits.
    void validate() const;
    size_t findSegment(std::string_view encodedKey) const;
    uint64_t encodedBytes() const;

    static std::filesystem::path partsPath(const std::filesystem::path &path);
    static std::filesystem::path segmentPath(const std::filesystem::path &path, uint64_t id);
    static std::filesystem::path temporaryPath(const std::filesystem::path &path);
    static std::filesystem::path backupPath(const std::filesystem::path &path);
    static std::filesystem::path walPath(const std::filesystem::path &path);

    /// Includes allocation allowances and duplicate-ID validation scratch.
    static NativeManifest load(const std::filesystem::path &path,
                               uint64_t maximumResidentBytes = MaximumBytes);
    /// Under the writer lease, a present root is authoritative even if it cannot
    /// be read or synced: bulk changes need not be represented in the WAL.
    /// Restore only in the replacement gap, with the old root in the backup,
    /// its successor still staged, and a matching WAL replayable from the old cutoff.
    static NativeManifest reconcile(const std::filesystem::path &path,
                                    const Validator &validateFamily,
                                    uint64_t maximumResidentBytes = MaximumBytes);
    /// Writer lease is required. All segment output must already be durable.
    /// Validates the exact old/new roots around recoverable replacement. A
    /// successful publication retains its backup until discardRecovery().
    static void publish(const std::filesystem::path &path,
                        const NativeManifest &next,
                        const Validator &validateFamily,
                        const NativeManifest *previous = nullptr,
                        uint64_t maximumResidentBytes = MaximumBytes);
    /// Call only after the canonical family and its matching WAL are validated.
    static void discardRecovery(const std::filesystem::path &path,
                                const NativeManifest &expected,
                                const Validator &validateFamily,
                                uint64_t maximumResidentBytes = MaximumBytes);
    /// With an initial WAL and empty parts directory, discard only an exact
    /// (possibly interrupted) write of this family's empty generation-one root.
    void discardInitialTemporary(const std::filesystem::path &path) const;
};

bool sameManifest(const NativeManifest &lhs, const NativeManifest &rhs) noexcept;

}  // namespace Database
