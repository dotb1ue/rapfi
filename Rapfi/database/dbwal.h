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
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace Database {

class DBWALError : public DBStorageError
{
public:
    explicit DBWALError(const std::string &message) : DBStorageError(message) {}
};

struct DBWALOperation
{
    enum class Type : uint8_t { Put = 1, Delete = 2 };
    Type     type;
    std::string key;
    DBRecord record;

    static DBWALOperation put(const DBKey &key, const DBRecord &record);
    static DBWALOperation erase(const DBKey &key);
};

/// Borrowed admission-validated compact key and complete normalized PUT record.
/// append() checks every entry before the first write and never copies text.
struct DBWALOperationView
{
    DBWALOperation::Type type;
    std::string_view     key;
    const DBRecord     *record = nullptr;
};

struct DBWALBatch
{
    uint64_t                    firstLSN = 0;
    uint64_t                    lastLSN = 0;
    std::vector<DBWALOperation> operations;
};

struct DBWALAppendResult
{
    uint64_t firstLSN = 0;
    uint64_t lastLSN = 0;
    uint64_t operationCount = 0;
};

struct DBWALScanResult
{
    uint32_t formatVersion = 0;
    uint64_t baseLSN = 0;
    uint64_t lastLSN = 0;
    uint64_t lastValidOffset = 0;
    uint64_t committedBatchCount = 0;
    uint64_t committedOperationCount = 0;
    uint64_t replayedBatchCount = 0;
    uint64_t replayedOperationCount = 0;
    bool     ignoredTornTail = false;
};

/// One new UUID-bound WAL dialect of sealed atomic PUT/DELETE batches. Each
/// operation owns one contiguous LSN; replay/checkpoint require batch cutoffs.
/// A writable WAL requires the stable family writer lease. Append retains an
/// existing-file-only identity-checked handle; sync is the durability barrier.
/// An append I/O failure poisons the instance until reopen and tail repair.
class DBWAL
{
public:
    using UUID = std::array<uint8_t, 16>;
    using ReplayCallback = std::function<void(const DBWALBatch &)>;
    enum class Access { ReadOnly, ReadWrite };

    static constexpr uint32_t FormatVersion = 1;
    static constexpr uint64_t FileHeaderSize = 4096;
    static constexpr uint64_t BatchHeaderSize = 64;
    static constexpr uint64_t ProvisionalFooterSize = 32;
    static constexpr uint64_t CommitSealSize = 32;
    static constexpr uint64_t OperationHeaderSize = 16;
    static constexpr uint64_t MaxBatchOperationCount = 65536;
    static constexpr uint64_t MaxBatchPayloadSize = 96ull * 1024 * 1024;
    static constexpr uint64_t MaxBatchMemorySize = 128ull * 1024 * 1024;
    static constexpr uint32_t MaxTextLength = MaxRecordTextLength;

    static DBWAL create(const std::filesystem::path &path, const UUID &uuid,
                        uint64_t retiredThroughLSN = 0);
    static UUID initialFamily(const std::filesystem::path &path);
    static DBWAL publishInitial(const std::filesystem::path &path,
                                const std::filesystem::path &temporary,
                                const UUID &uuid, const UUID *previous = nullptr);
    static DBWAL open(const std::filesystem::path &path, const UUID &uuid, Access access);
    static std::filesystem::path checkpointTemporaryPath(const std::filesystem::path &path);
    static std::filesystem::path checkpointBackupPath(const std::filesystem::path &path);
    /// A present canonical file must validate; only a missing canonical path
    /// permits restoring a backup. Sync/cleanup failures never authorize fallback.
    static void reconcileCheckpoint(const std::filesystem::path &path, const UUID &uuid,
                                    uint64_t manifestAppliedLSN);

    ~DBWAL();
    DBWAL(DBWAL &&) noexcept;
    DBWAL &operator=(DBWAL &&) noexcept;
    DBWAL(const DBWAL &) = delete;
    DBWAL &operator=(const DBWAL &) = delete;

    DBWALScanResult validate() const;
    /// Staged replay also respects the caller's decoded-batch allocation bound.
    /// The format's global allowance remains the upper limit.
    DBWALScanResult replay(uint64_t appliedLSN, const ReplayCallback &callback,
                           uint64_t maxDecodedBatchBytes = MaxBatchMemorySize) const;
    DBWALAppendResult append(const DBWALOperation *operations, size_t count);
    DBWALAppendResult append(const std::vector<DBWALOperation> &operations)
    { return append(operations.data(), operations.size()); }
    DBWALAppendResult append(const DBWALOperationView *operations, size_t count);
    /// Exact frame-byte admission charge without serialization or I/O.
    static uint64_t encodedBatchBytes(const DBWALOperationView *operations, size_t count);
    void sync();
    /// Caller first durably publishes all mutations <= appliedLSN in manifest.
    /// Copies the suffix with fixed scratch; never materializes all batches.
    /// No later append is permitted until recovery cleanup is checked and synced.
    DBWALScanResult checkpoint(uint64_t appliedLSN);

    const std::filesystem::path &path() const noexcept { return path_; }
    const UUID &uuid() const noexcept { return uuid_; }
    Access access() const noexcept { return access_; }
    uint64_t baseLSN() const noexcept { return info_.baseLSN; }
    uint64_t lastLSN() const noexcept { return info_.lastLSN; }
    uint64_t lastValidOffset() const noexcept { return info_.lastValidOffset; }
    uint32_t formatVersion() const noexcept { return FormatVersion; }
    const DBWALScanResult &validationInfo() const noexcept { return info_; }

private:
    class FileHandle;
    DBWAL(std::filesystem::path path, UUID uuid, Access access, DBWALScanResult info);
    void requireWritable() const;
    void repairTailIfNeeded();

    std::filesystem::path path_;
    UUID uuid_;
    Access access_;
    DBWALScanResult info_;
    std::unique_ptr<FileHandle> file_;
    bool tailClean_ = true;
    bool appendFailed_ = false;
    bool checkpointCleanupPending_ = false;
};

}  // namespace Database
