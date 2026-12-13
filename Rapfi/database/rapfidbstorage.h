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
#include <memory>

namespace Database {

struct RapfiDBStorageOptions
{
    static constexpr uint64_t DefaultMemoryBudgetBytes = 512ull * 1024 * 1024;
    static constexpr uint64_t MinimumMemoryBudgetBytes = 128ull * 1024 * 1024;

    uint64_t memoryBudgetBytes          = DefaultMemoryBudgetBytes;
    bool     automaticCompactionEnabled = true;
};

/// Native range-segmented storage with bounded point overlays and atomic WAL batches.
class RapfiDBStorage final : public DBStorage
{
public:
    explicit RapfiDBStorage(std::filesystem::path path, RapfiDBStorageOptions options = {});
    ~RapfiDBStorage() override;

    RapfiDBStorage(const RapfiDBStorage &)            = delete;
    RapfiDBStorage &operator=(const RapfiDBStorage &) = delete;

    static std::filesystem::path manifestPathFor(std::filesystem::path path);

    bool get(const DBKey &key,
             DBRecord    &record,
             DBRecordMask mask = RECORD_MASK_ALL) noexcept override;
    void withReadAccess(const std::function<void(const ReadAccess &)> &read) override;
    void set(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept override;
    void del(const DBKey &key) noexcept override;
    void setBatch(const std::pair<DBKey, DBRecord> *entries,
                  size_t                            count,
                  DBRecordMask                      mask) noexcept override;
    size_t delBatch(const DBKey *keys, size_t count) noexcept override;
    bool   flush() noexcept override;
    bool   compact() noexcept;
    bool   hasError() const noexcept override;
    size_t size() noexcept override;
    Cursor scan(Cursor                                   cursor,
                size_t                                   count,
                std::vector<std::pair<DBKey, DBRecord>> &out) noexcept override;
    void scanRange(const DBKey                                                   &startKey,
                   const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept override;
    void scanRange(const DBKey                                                   &startKey,
                   DBRecordMask                                                   mask,
                   const std::function<ScanAction(const DBKeyView &)>             &select,
                   const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept override;
    void scanRange(const ScanRange                                               &range,
                   DBRecordMask                                                   mask,
                   const std::function<ScanAction(const DBKeyView &)>             &select,
                   const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept override;
    std::vector<ScanRange>
    partitionScanRange(const DBKey &startKey, const DBKey *endKey, size_t maxRanges) noexcept override;
    std::optional<size_t> tryDeleteRange(const ScanRange &range, size_t expectedCount) override;
    std::optional<size_t>
    tryDeleteRangeIfAll(const ScanRange &range, const KeyPredicate &allMatch) override;
    std::optional<size_t> tryPopulateEmptySorted(const SortedRecordProducer &produce) override;
    std::optional<size_t>
    tryPopulateEmptyFrom(DBStorage &source, const ScanRange &range,
                         const KeyPredicate &select = {}) override;
    std::optional<size_t> tryMergeSorted(const SortedRecordProducer &produce) override;
    std::optional<size_t>
    tryMergeSorted(const SortedRecordProducer &produce,
                   const SortedRecordConflictResolver &resolve,
                   const SortedMergeOptions &options) override;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};


}  // namespace Database
