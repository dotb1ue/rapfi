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

#include "nativemanifest.h"

#include "binaryutils.h"
#include "dbkeycodec.h"
#include "dbwal.h"
#include "durablefile.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <system_error>

namespace {

using namespace Database;

constexpr std::array<uint8_t, 8> Magic = {'R', 'P', 'F', 'I', 'M', 'A', 'N', '1'};
constexpr std::array<uint8_t, 8> FooterMagic = {'R', 'P', 'F', 'I', 'M', 'F', 'T', '1'};
constexpr size_t HeaderSize = 128;
constexpr size_t RowSize = 40;
constexpr size_t FooterSize = 32;
constexpr uint64_t AllocationAllowance = 16;

[[noreturn]] void fail(const std::string &message)
{
    throw NativeManifestError("native manifest: " + message);
}

class CRC
{
public:
    void add(const void *bytes, size_t length) noexcept
    {
        const auto *p = static_cast<const uint8_t *>(bytes);
        while (length--) {
            value_ ^= *p++;
            for (unsigned bit = 0; bit < 8; bit++)
                value_ = (value_ >> 1) ^ (0xEDB88320u & (0u - (value_ & 1u)));
        }
    }
    uint32_t value() const noexcept { return ~value_; }
    static uint32_t of(const void *bytes, size_t length) noexcept
    {
        CRC crc;
        crc.add(bytes, length);
        return crc.value();
    }
private:
    uint32_t value_ = ~uint32_t(0);
};

bool zero(const uint8_t *bytes, size_t length) noexcept
{
    return std::all_of(bytes, bytes + length, [](uint8_t byte) { return byte == 0; });
}

void readExact(std::istream &input, void *bytes, size_t length)
{
    if (length && !input.read(static_cast<char *>(bytes), std::streamsize(length)))
        fail("unexpected end of file");
}

void writeExact(std::ostream &output, const void *bytes, size_t length)
{
    if (length && !output.write(static_cast<const char *>(bytes), std::streamsize(length)))
        fail("cannot write temporary manifest");
}

void syncPath(const std::filesystem::path &path)
{
    std::error_code error;
    if (!DurableFile::syncFile(path, error)
        || !DurableFile::syncParentDirectory(path, error))
        fail("cannot sync canonical manifest: " + error.message());
}

void removeArtifact(const std::filesystem::path &path)
{
    std::error_code error;
    std::filesystem::remove(path, error);
    if (error)
        fail("cannot remove recovery artifact: " + error.message());
}

void validateBound(const NativeKeyBound &bound)
{
    if (bound.kind == NativeKeyBound::Kind::Key) {
        if (!DBKeyCodec::validate(bound.key))
            fail("invalid encoded range bound");
    }
    else if ((bound.kind != NativeKeyBound::Kind::NegativeInfinity
              && bound.kind != NativeKeyBound::Kind::PositiveInfinity)
             || !bound.key.empty())
        fail("invalid infinite range bound");
}

uint64_t manifestResidentLimit(uint64_t maximumResidentBytes) noexcept
{
    return std::min(NativeManifest::MaximumBytes, maximumResidentBytes);
}

uint64_t manifestFixedCharge(uint64_t rows, uint64_t capacity) noexcept
{
    if (capacity > NativeManifest::MaximumBytes / sizeof(NativeSegmentRef)
        || rows > NativeManifest::MaximumBytes / sizeof(uint64_t))
        return std::numeric_limits<uint64_t>::max();
    return sizeof(NativeManifest) + capacity * sizeof(NativeSegmentRef)
           + rows * sizeof(uint64_t) + 2 * AllocationAllowance;
}

uint64_t manifestKeyCharge(const NativeSegmentRef &segment) noexcept
{
    return uint64_t(segment.lower.key.capacity()) + uint64_t(segment.upper.key.capacity())
           + 2 + 2 * AllocationAllowance;
}

void checkManifestResident(const NativeManifest &manifest, uint64_t maximumResidentBytes)
{
    uint64_t limit = manifestResidentLimit(maximumResidentBytes);
    uint64_t resident = manifestFixedCharge(manifest.segments.size(), manifest.segments.capacity());
    if (resident > limit)
        fail("manifest exceeds selected resident allowance");
    for (const auto &segment : manifest.segments) {
        if (segment.lower.key.capacity() > limit || segment.upper.key.capacity() > limit)
            fail("manifest key exceeds selected resident allowance");
        uint64_t charge = manifestKeyCharge(segment);
        if (charge > limit - resident)
            fail("manifest exceeds selected resident allowance");
        resident += charge;
    }
}

uint64_t stringAllocationBound(size_t length, size_t emptyCapacity) noexcept
{
    uint64_t capacity = length <= emptyCapacity ? emptyCapacity
                                               : 2 * std::max(length, emptyCapacity);
    return capacity + 1 + AllocationAllowance;
}

void writeManifest(std::ostream &output, const NativeManifest &manifest)
{
    uint64_t length = manifest.encodedBytes();

    std::array<uint8_t, HeaderSize> header {};
    std::copy(Magic.begin(), Magic.end(), header.begin());
    Binary::writeU32(header.data() + 8, NativeManifest::FormatVersion);
    Binary::writeU32(header.data() + 12, HeaderSize);
    std::copy(manifest.family.begin(), manifest.family.end(), header.begin() + 16);
    Binary::writeU64(header.data() + 32, manifest.generation);
    Binary::writeU64(header.data() + 40, manifest.appliedLSN);
    Binary::writeU64(header.data() + 48, manifest.recordCount);
    Binary::writeU64(header.data() + 56, manifest.segments.size());
    Binary::writeU64(header.data() + 64, length - HeaderSize - FooterSize);
    Binary::writeU32(header.data() + 124, CRC::of(header.data(), 124));
    writeExact(output, header.data(), header.size());

    CRC directoryCRC;
    for (const auto &segment : manifest.segments) {
        std::array<uint8_t, RowSize> row {};
        Binary::writeU64(row.data(), segment.id);
        Binary::writeU64(row.data() + 8, segment.recordCount);
        Binary::writeU64(row.data() + 16, segment.fileBytes);
        Binary::writeU32(row.data() + 24, uint32_t(segment.lower.key.size()));
        Binary::writeU32(row.data() + 28, uint32_t(segment.upper.key.size()));
        row[32] = uint8_t(segment.lower.kind);
        row[33] = uint8_t(segment.upper.kind);
        directoryCRC.add(row.data(), row.size());
        directoryCRC.add(segment.lower.key.data(), segment.lower.key.size());
        directoryCRC.add(segment.upper.key.data(), segment.upper.key.size());
        writeExact(output, row.data(), row.size());
        writeExact(output, segment.lower.key.data(), segment.lower.key.size());
        writeExact(output, segment.upper.key.data(), segment.upper.key.size());
    }
    std::array<uint8_t, FooterSize> footer {};
    std::copy(FooterMagic.begin(), FooterMagic.end(), footer.begin());
    Binary::writeU64(footer.data() + 8, manifest.generation);
    Binary::writeU64(footer.data() + 16, length);
    Binary::writeU32(footer.data() + 24, directoryCRC.value());
    Binary::writeU32(footer.data() + 28, CRC::of(footer.data(), 28));
    writeExact(output, footer.data(), footer.size());
}

}  // namespace

namespace Database {

bool sameManifest(const NativeManifest &lhs, const NativeManifest &rhs) noexcept
{
    if (lhs.family != rhs.family || lhs.generation != rhs.generation
        || lhs.appliedLSN != rhs.appliedLSN || lhs.recordCount != rhs.recordCount
        || lhs.segments.size() != rhs.segments.size())
        return false;
    for (size_t i = 0; i < lhs.segments.size(); i++) {
        const auto &left = lhs.segments[i];
        const auto &right = rhs.segments[i];
        if (left.id != right.id || left.lower != right.lower || left.upper != right.upper
            || left.recordCount != right.recordCount || left.fileBytes != right.fileBytes)
            return false;
    }
    return true;
}

bool operator==(const NativeKeyBound &lhs, const NativeKeyBound &rhs) noexcept
{
    return lhs.kind == rhs.kind && lhs.key == rhs.key;
}

bool operator!=(const NativeKeyBound &lhs, const NativeKeyBound &rhs) noexcept
{
    return !(lhs == rhs);
}

int compareNativeBounds(const NativeKeyBound &lhs, const NativeKeyBound &rhs) noexcept
{
    if (lhs.kind != rhs.kind)
        return int(lhs.kind) - int(rhs.kind);
    if (lhs.kind != NativeKeyBound::Kind::Key)
        return 0;
    size_t common = std::min(lhs.key.size(), rhs.key.size());
    int order = std::memcmp(lhs.key.data(), rhs.key.data(), common);
    return order ? order : (lhs.key.size() > rhs.key.size()) - (lhs.key.size() < rhs.key.size());
}

uint64_t NativeManifest::encodedBytes() const
{
    uint64_t bytes = HeaderSize + FooterSize;
    for (const auto &segment : segments) {
        if (segment.lower.key.size() > DBKeyCodec::MaxEncodedSize
            || segment.upper.key.size() > DBKeyCodec::MaxEncodedSize)
            fail("range key exceeds codec limit");
        uint64_t row = RowSize + segment.lower.key.size() + segment.upper.key.size();
        if (row > MaximumBytes - bytes)
            fail("manifest exceeds byte limit");
        bytes += row;
    }
    return bytes;
}

void NativeManifest::validate() const
{
    if (generation == 0 || zero(family.data(), family.size()) || segments.empty())
        fail("missing family, generation or full-domain ownership");
    encodedBytes();
    uint64_t ownedBytes = segments.capacity() * uint64_t(sizeof(NativeSegmentRef));
    std::vector<uint64_t> ids;
    ids.reserve(segments.size());
    uint64_t count = 0;
    for (size_t i = 0; i < segments.size(); i++) {
        const auto &segment = segments[i];
        validateBound(segment.lower);
        validateBound(segment.upper);
        if (compareNativeBounds(segment.lower, segment.upper) >= 0)
            fail("empty or reversed ownership interval");
        if (i == 0 && segment.lower.kind != NativeKeyBound::Kind::NegativeInfinity)
            fail("first ownership range must begin at negative infinity");
        if (i && segments[i - 1].upper != segment.lower)
            fail("ownership ranges overlap or leave a gap");
        if (i + 1 == segments.size()
            && segment.upper.kind != NativeKeyBound::Kind::PositiveInfinity)
            fail("last ownership range must end at positive infinity");
        if (segment.id == 0) {
            if (segment.recordCount || segment.fileBytes)
                fail("no-file range has records or physical bytes");
        }
        else {
            if (segment.recordCount == 0 || segment.fileBytes == 0)
                fail("physical segment is empty");
            ids.push_back(segment.id);
        }
        if (segment.recordCount > std::numeric_limits<uint64_t>::max() - count)
            fail("record count overflow");
        count += segment.recordCount;
        uint64_t charge = uint64_t(segment.lower.key.capacity())
                          + uint64_t(segment.upper.key.capacity()) + 2;
        if (ownedBytes > MaximumBytes || charge > MaximumBytes - ownedBytes)
            fail("resident manifest exceeds byte limit");
        ownedBytes += charge;
    }
    if (count != recordCount)
        fail("total record count mismatch");
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
        fail("duplicate segment identifier");
}

size_t NativeManifest::findSegment(std::string_view encodedKey) const
{
    auto upperAfter = [&](const NativeSegmentRef &segment, std::string_view key) {
        if (segment.upper.kind == NativeKeyBound::Kind::PositiveInfinity)
            return false;
        size_t common = std::min(segment.upper.key.size(), key.size());
        int order = std::memcmp(segment.upper.key.data(), key.data(), common);
        return order < 0 || (order == 0 && segment.upper.key.size() <= key.size());
    };
    auto it = std::lower_bound(segments.begin(), segments.end(), encodedKey, upperAfter);
    if (it == segments.end())
        fail("key is outside manifest ownership");
    return size_t(it - segments.begin());
}

std::filesystem::path NativeManifest::partsPath(const std::filesystem::path &path)
{
    auto result = path;
    result += ".parts";
    return result;
}

std::filesystem::path NativeManifest::segmentPath(const std::filesystem::path &path, uint64_t id)
{
    if (!id)
        fail("no-file range has no segment path");
    std::ostringstream name;
    name << "segment-" << std::hex << std::setw(16) << std::setfill('0') << id << ".rdbs";
    return partsPath(path) / name.str();
}

std::filesystem::path NativeManifest::temporaryPath(const std::filesystem::path &path)
{
    auto result = path;
    result += ".manifest.tmp";
    return result;
}

std::filesystem::path NativeManifest::backupPath(const std::filesystem::path &path)
{
    auto result = path;
    result += ".manifest.bak";
    return result;
}

std::filesystem::path NativeManifest::walPath(const std::filesystem::path &path)
{
    auto result = path;
    result += ".wal";
    return result;
}

NativeManifest NativeManifest::load(const std::filesystem::path &path,
                                     uint64_t maximumResidentBytes)
{
    std::error_code error;
    uint64_t length = std::filesystem::file_size(path, error);
    if (error == std::errc::no_such_file_or_directory)
        fail("manifest file is missing");
    if (error)
        fail("cannot determine manifest file size: " + error.message());
    if (length < HeaderSize + FooterSize || length > MaximumBytes)
        fail("invalid manifest file length");
    std::ifstream input(path, std::ios::binary);
    if (!input)
        fail("cannot open manifest");
    std::array<uint8_t, HeaderSize> header {};
    readExact(input, header.data(), header.size());
    if (!std::equal(Magic.begin(), Magic.end(), header.begin())
        || Binary::readU32(header.data() + 8) != FormatVersion
        || Binary::readU32(header.data() + 12) != HeaderSize
        || !zero(header.data() + 72, 52)
        || Binary::readU32(header.data() + 124) != CRC::of(header.data(), 124))
        fail("invalid manifest header");
    uint64_t rows = Binary::readU64(header.data() + 56);
    uint64_t directoryBytes = Binary::readU64(header.data() + 64);
    if (directoryBytes != length - HeaderSize - FooterSize || rows == 0
        || rows > directoryBytes / RowSize || rows > MaximumBytes / sizeof(NativeSegmentRef))
        fail("invalid manifest directory length");
    uint64_t residentLimit = manifestResidentLimit(maximumResidentBytes);
    uint64_t resident = manifestFixedCharge(rows, rows);
    if (resident > residentLimit)
        fail("manifest directory exceeds selected resident allowance");
    NativeManifest manifest;
    std::copy(header.begin() + 16, header.begin() + 32, manifest.family.begin());
    manifest.generation = Binary::readU64(header.data() + 32);
    manifest.appliedLSN = Binary::readU64(header.data() + 40);
    manifest.recordCount = Binary::readU64(header.data() + 48);
    manifest.segments.reserve(size_t(rows));
    resident = manifestFixedCharge(rows, manifest.segments.capacity());
    if (resident > residentLimit)
        fail("manifest vector capacity exceeds selected resident allowance");
    CRC directoryCRC;
    uint64_t remaining = directoryBytes;
    for (uint64_t i = 0; i < rows; i++) {
        if (remaining < RowSize)
            fail("truncated manifest row");
        std::array<uint8_t, RowSize> row {};
        readExact(input, row.data(), row.size());
        directoryCRC.add(row.data(), row.size());
        remaining -= RowSize;
        uint32_t lowerLength = Binary::readU32(row.data() + 24);
        uint32_t upperLength = Binary::readU32(row.data() + 28);
        uint64_t keyBytes = uint64_t(lowerLength) + upperLength;
        if (!zero(row.data() + 34, 6) || lowerLength > DBKeyCodec::MaxEncodedSize
            || upperLength > DBKeyCodec::MaxEncodedSize || keyBytes > remaining)
            fail("invalid manifest row lengths");
        NativeSegmentRef segment;
        uint64_t keyChargeBound = stringAllocationBound(lowerLength, segment.lower.key.capacity())
                                  + stringAllocationBound(upperLength, segment.upper.key.capacity());
        if (keyChargeBound > residentLimit - resident)
            fail("manifest keys exceed selected resident allowance");
        segment.id = Binary::readU64(row.data());
        segment.recordCount = Binary::readU64(row.data() + 8);
        segment.fileBytes = Binary::readU64(row.data() + 16);
        segment.lower.kind = NativeKeyBound::Kind(row[32]);
        segment.upper.kind = NativeKeyBound::Kind(row[33]);
        segment.lower.key.resize(lowerLength);
        segment.upper.key.resize(upperLength);
        uint64_t keyCharge = manifestKeyCharge(segment);
        if (keyCharge > keyChargeBound || keyCharge > residentLimit - resident)
            fail("manifest key capacities exceed selected resident allowance");
        resident += keyCharge;
        readExact(input, segment.lower.key.data(), lowerLength);
        readExact(input, segment.upper.key.data(), upperLength);
        directoryCRC.add(segment.lower.key.data(), lowerLength);
        directoryCRC.add(segment.upper.key.data(), upperLength);
        remaining -= keyBytes;
        manifest.segments.push_back(std::move(segment));
    }
    if (remaining)
        fail("trailing directory bytes");
    std::array<uint8_t, FooterSize> footer {};
    readExact(input, footer.data(), footer.size());
    if (!std::equal(FooterMagic.begin(), FooterMagic.end(), footer.begin())
        || Binary::readU64(footer.data() + 8) != manifest.generation
        || Binary::readU64(footer.data() + 16) != length
        || Binary::readU32(footer.data() + 24) != directoryCRC.value()
        || Binary::readU32(footer.data() + 28) != CRC::of(footer.data(), 28)
        || input.peek() != std::char_traits<char>::eof())
        fail("invalid manifest footer");
    manifest.validate();
    return manifest;
}

NativeManifest NativeManifest::reconcile(const std::filesystem::path &path,
                                         const Validator &validateFamily,
                                         uint64_t maximumResidentBytes)
{
    if (!validateFamily)
        fail("family validator is required for recovery");
    if (std::filesystem::exists(std::filesystem::symlink_status(path))) {
        NativeManifest manifest = load(path, maximumResidentBytes);
        validateFamily(manifest);
        syncPath(path);
        return manifest;
    }
    NativeManifest recovery = load(backupPath(path), maximumResidentBytes);
    validateFamily(recovery);
    {
        const auto stagedPath = temporaryPath(path);
        NativeManifest staged;
        try {
            staged = load(stagedPath, maximumResidentBytes);
        }
        catch (const NativeManifestError &error) {
            fail("canonical manifest '" + path.u8string() + "' is missing. Failed to load staged manifest '"
                 + stagedPath.u8string() + "' (" + error.what()
                 + "). The backup was retained because replay safety could not be established.");
        }
        if (recovery.family != staged.family || staged.generation <= recovery.generation
            || staged.generation - recovery.generation != 1
            || staged.appliedLSN < recovery.appliedLSN)
            fail("temporary root does not identify an interrupted replacement");
        auto wal = DBWAL::open(walPath(path), recovery.family, DBWAL::Access::ReadOnly);
        if (wal.lastLSN() < staged.appliedLSN)
            fail("WAL does not cover the interrupted replacement");
        wal.replay(recovery.appliedLSN, {});
    }
    syncPath(backupPath(path));
    std::error_code error;
    if (!DurableFile::restoreBackup(backupPath(path), path, error))
        fail("cannot restore validated recovery root: " + error.message());
    NativeManifest restored = load(path, maximumResidentBytes);
    if (!sameManifest(restored, recovery))
        fail("restored root differs from validated recovery root");
    validateFamily(restored);
    syncPath(path);
    return restored;
}

void NativeManifest::discardRecovery(const std::filesystem::path &path,
                                    const NativeManifest &expected,
                                    const Validator &validateFamily,
                                    uint64_t maximumResidentBytes)
{
    if (!validateFamily)
        fail("family validator is required for cleanup");
    NativeManifest canonical = load(path, maximumResidentBytes);
    if (!sameManifest(canonical, expected))
        fail("canonical root changed before recovery cleanup");
    validateFamily(canonical);
    syncPath(path);
    removeArtifact(temporaryPath(path));
    removeArtifact(backupPath(path));
}

void NativeManifest::discardInitialTemporary(const std::filesystem::path &path) const
{
    auto temporary = temporaryPath(path);
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(temporary)))
        fail("initial temporary manifest is not a regular file");
    std::ostringstream output;
    writeManifest(output, *this);
    std::string expected = output.str();
    std::ifstream input(temporary, std::ios::binary | std::ios::ate);
    auto length = input.tellg();
    if (length < 0 || uint64_t(length) > expected.size())
        fail("unexpected initial temporary manifest length");
    std::string prefix(size_t(length), '\0');
    input.seekg(0);
    readExact(input, prefix.data(), prefix.size());
    if (expected.compare(0, prefix.size(), prefix) != 0)
        fail("temporary file differs from the initial manifest");
    input.close();
    removeArtifact(temporary);
}

void NativeManifest::publish(const std::filesystem::path &path,
                             const NativeManifest &next,
                             const Validator &validateFamily,
                             const NativeManifest *previous,
                             uint64_t maximumResidentBytes)
{
    if (!validateFamily)
        fail("family validator is required for publication");
    checkManifestResident(next, maximumResidentBytes);
    next.validate();
    validateFamily(next);
    if (previous) {
        if (next.family != previous->family
            || previous->generation == std::numeric_limits<uint64_t>::max()
            || next.generation != previous->generation + 1
            || next.appliedLSN < previous->appliedLSN)
            fail("invalid manifest generation transition");
        discardRecovery(path, *previous, validateFamily, maximumResidentBytes);
    }
    else {
        std::error_code error;
        if (std::filesystem::exists(path, error) || error
            || std::filesystem::exists(backupPath(path), error) || error
            || std::filesystem::exists(temporaryPath(path), error) || error)
            fail("new family destination or recovery artifact already exists");
    }
    {
        std::ofstream output(temporaryPath(path), std::ios::binary | std::ios::trunc);
        if (!output)
            fail("cannot create temporary manifest");
        writeManifest(output, next);
        output.close();
        if (!output)
            fail("cannot close temporary manifest");
    }
    std::error_code error;
    {
        NativeManifest candidate = load(temporaryPath(path), maximumResidentBytes);
        if (!sameManifest(candidate, next))
            fail("temporary root differs from intended publication");
        validateFamily(candidate);
        if (!DurableFile::syncFile(temporaryPath(path), error))
            fail("cannot sync temporary manifest: " + error.message());
    }
    auto outcome = DurableFile::recoverableReplace(temporaryPath(path),
                                                   path,
                                                   backupPath(path),
                                                   error);
    std::string replacementError = error.message();
    if (std::filesystem::exists(std::filesystem::symlink_status(path))) {
        NativeManifest canonical = load(path, maximumResidentBytes);
        bool published = sameManifest(canonical, next);
        if (!published && !(previous && sameManifest(canonical, *previous)))
            fail("unexpected canonical root after replacement");
        validateFamily(canonical);
        syncPath(path);
        if (published)
            return;
        fail("replacement did not publish new root: " + replacementError);
    }
    if (previous && outcome != DurableFile::ReplaceOutcome::Published) {
        {
            NativeManifest backup = load(backupPath(path), maximumResidentBytes);
            if (!sameManifest(backup, *previous))
                fail("recovery backup differs from the previous root");
            validateFamily(backup);
        }
        NativeManifest restored = reconcile(path, validateFamily, maximumResidentBytes);
        if (!sameManifest(restored, *previous))
            fail("restored manifest differs from the previous root");
    }
    fail("manifest publication requires recovery; artifacts retained: " + replacementError);
}

}  // namespace Database
