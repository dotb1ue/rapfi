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

#include "yxdbstorage.h"

#include "../core/compressor.h"
#include "../core/iohelper.h"
#include "../core/utils.h"
#include "dbconfig.h"
#include "dbtypes.h"
#include "durablefile.h"
#include "yxdbcompressor.h"
#include "yxdbformat.h"
#include "yxdbwire.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <lz4Stream.hpp>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#if RAPFI_YXDB_PARALLEL_IO
    #include <BS_thread_pool.hpp>
    #include <condition_variable>
    #include <future>
    #include <thread>
#endif

namespace {

using namespace Database;
using namespace Database::YXDBWire;

#if defined(RAPFI_YXDB_TEST_HOOKS)
bool ThrowOnNextPrimaryPublish = false;
thread_local std::function<void()> MergePublicationHook;
#endif

/// Buffered reader over an input stream: keeps each complete record contiguous
/// while the parser consumes the current window. Large loads may decode the next
/// window on one worker; only the small unread boundary suffix is copied.
class StreamReader
{
public:
    explicit StreamReader(std::istream &is, size_t bufferSize = 8 << 20)
        : is(is)
        , buffer(CarrySize + bufferSize)
    {}
    ~StreamReader()
    {
#if RAPFI_YXDB_PARALLEL_IO
        if (pending.valid())
            pending.wait();
#endif
    }

    /// Starts at most one outstanding read. The caller must stop reading the
    /// stream directly until finish() or destruction has joined that read.
    void enablePrefetch()
    {
#if RAPFI_YXDB_PARALLEL_IO
        if (!is || pool)
            return;
        backBuffer.resize(buffer.size());
        pool = std::make_unique<BS::thread_pool>(1);
        prefetch();
#endif
    }

    /// Ensure n contiguous unread bytes are available at ptr(). Returns false
    /// when the stream ends (or fails) before n bytes could be buffered.
    bool need(size_t n)
    {
        if (end - pos >= n)
            return true;
#if RAPFI_YXDB_PARALLEL_IO
        if (pool) {
            if (!pending.valid())
                return false;
            size_t got = pending.get();
            size_t remaining = end - pos;
            size_t oldPos = pos;
            buffer.swap(backBuffer);
            pos = CarrySize - remaining;
            end = CarrySize + got;
            std::memcpy(buffer.data() + pos, backBuffer.data() + oldPos, remaining);
            if (got == buffer.size() - CarrySize)
                prefetch();
            return end - pos >= n;
        }
#endif
        std::memmove(buffer.data() + CarrySize, buffer.data() + pos, end - pos);
        end = CarrySize + end - pos;
        pos = CarrySize;
        while (end - pos < n) {
            is.read(reinterpret_cast<char *>(buffer.data()) + end, buffer.size() - end);
            size_t got = static_cast<size_t>(is.gcount());
            end += got;
            if (got == 0)
                break;
        }
        return end - pos >= n;
    }
    const uint8_t *ptr() const { return buffer.data() + pos; }
    void           advance(size_t n) { pos += n; }

    /// Surface a speculative decoder/read error before publishing the arena,
    /// and release the worker while the stream and its buffers still exist.
    void finish()
    {
#if RAPFI_YXDB_PARALLEL_IO
        if (pending.valid())
            pending.get();
        pool.reset();
#endif
    }

private:
    // A complete key/body frame is at most 2 * UINT16_MAX + 2 bytes.
    // This headroom retains its unread prefix when the decoded window changes.
    static constexpr size_t CarrySize = size_t(1) << 17;
    std::istream        &is;
    std::vector<uint8_t> buffer;
    size_t               pos = CarrySize, end = CarrySize;
#if RAPFI_YXDB_PARALLEL_IO
    void prefetch()
    {
        pending = pool->submit_task([stream = &is,
                                     data = backBuffer.data() + CarrySize,
                                     count = backBuffer.size() - CarrySize] {
            stream->read(reinterpret_cast<char *>(data), count);
            return static_cast<size_t>(stream->gcount());
        });
    }
    std::vector<uint8_t>             backBuffer;
    std::future<size_t>              pending;
    // Declared last so pool destruction joins before either buffer is freed.
    std::unique_ptr<BS::thread_pool> pool;
#endif
};

template <typename Buffer>
void writeU16LE(Buffer &out, uint16_t value)
{
    const uint8_t bytes[2] = {uint8_t(value), uint8_t(value >> 8)};
    out.write(bytes, sizeof(bytes));
}

template <typename Buffer>
void writeU32LE(Buffer &out, uint32_t value)
{
    const uint8_t bytes[4] = {uint8_t(value), uint8_t(value >> 8),
                             uint8_t(value >> 16), uint8_t(value >> 24)};
    out.write(bytes, sizeof(bytes));
}

bool isUnsupportedWireKey(WireKeyError error)
{
    return error == WireKeyError::Rule || error == WireKeyError::UndeclaredFormat
           || error == WireKeyError::Layout;
}

#if RAPFI_YXDB_PARALLEL_IO
/// One framer owns the stream; parsers own disjoint slots until ordered consumption.
class LoadPipeline
{
public:
    static constexpr size_t SlotCount = 6;
    static constexpr size_t MaxRecords = 4096;
    static constexpr size_t RawCapacity = size_t(2) << 20;

    struct Descriptor
    {
        ParsedWireRecord parsed;
        uint32_t rawOffset = 0, passOffset = 0;
        uint16_t keyBytes = 0, recordBytes = 0;
        bool keyComplete = false, bodyComplete = false;
    };
    static_assert(sizeof(Descriptor) <= 128, "Load descriptors exceed the bounded slot budget");

    struct Slot
    {
        std::unique_ptr<uint8_t[]> raw {new uint8_t[RawCapacity]};
        std::unique_ptr<Descriptor[]> records {new Descriptor[MaxRecords]};
        std::unique_ptr<uint8_t[]> passes;
        size_t rawUsed = 0, passUsed = 0, count = 0, parsedCount = 0;
        uint32_t firstRecord = 0;
        bool end = false;
        std::exception_ptr readError, parseError, finishError;

    private:
        friend class LoadPipeline;
        enum class State { Empty, Framing, Parsing, Ready, Consuming } state = State::Empty;
    };

    LoadPipeline(StreamReader &reader, uint32_t numRecords, uint32_t firstRecord,
                 bool v2, size_t workers)
        : reader(reader)
        , numRecords(numRecords)
        , firstRecord(firstRecord)
        , v2(v2)
        , pool(static_cast<BS::concurrency_t>(workers))
        , framer([this] { frame(); })
    {}
    ~LoadPipeline()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            cancelled = true;
        }
        ready.notify_all();
        free.notify_all();
        if (framer.joinable())
            framer.join();
        pool.wait();
    }

    Slot &next()
    {
        std::unique_lock<std::mutex> lock(mutex);
        Slot &slot = slots[nextRead % SlotCount];
        ready.wait(lock, [&] { return slot.state == Slot::State::Ready; });
        slot.state = Slot::State::Consuming;
        nextRead++;
        return slot;
    }

    void release(Slot &slot)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            slot.state = Slot::State::Empty;
        }
        free.notify_one();
    }

private:
    struct Frame
    {
        const uint8_t *bytes = nullptr;
        uint16_t keyBytes = 0, recordBytes = 0;
        bool keyComplete = false, bodyComplete = false;
        std::exception_ptr error;

        size_t size() const
        {
            return bodyComplete ? size_t(keyBytes) + 2 + recordBytes
                                : keyComplete ? keyBytes : 0;
        }
    };

    Frame readFrame()
    {
        Frame result;
        try {
            if (!reader.need(sizeof(result.keyBytes)))
                return result;
            result.keyBytes = Binary::readU16(reader.ptr());
            reader.advance(sizeof(result.keyBytes));
            if (!reader.need(result.keyBytes))
                return result;
            result.keyComplete = true;
            const size_t bodyOffset = size_t(result.keyBytes) + sizeof(result.recordBytes);
            if (reader.need(bodyOffset)) {
                result.recordBytes = Binary::readU16(reader.ptr() + result.keyBytes);
                result.bodyComplete = reader.need(bodyOffset + result.recordBytes);
            }
        }
        catch (...) {
            result.error = std::current_exception();
        }
        // Even a failed refill retains an earlier complete key. Validation of
        // that key precedes a terminal body/read failure in the ordered caller.
        if (result.keyComplete)
            result.bytes = reader.ptr();
        return result;
    }

    Slot *acquire(uint32_t firstRecord)
    {
        std::unique_lock<std::mutex> lock(mutex);
        Slot &slot = slots[nextWrite % SlotCount];
        free.wait(lock, [&] { return cancelled || slot.state == Slot::State::Empty; });
        if (cancelled)
            return nullptr;
        slot.rawUsed = slot.passUsed = slot.count = slot.parsedCount = 0;
        slot.firstRecord = firstRecord;
        slot.end = false;
        slot.readError = slot.parseError = slot.finishError = nullptr;
        slot.state = Slot::State::Framing;
        nextWrite++;
        return &slot;
    }

    void publish(Slot &slot)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            slot.state = Slot::State::Ready;
        }
        ready.notify_one();
    }

    bool submit(Slot &slot)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (cancelled)
                return false;
            slot.state = Slot::State::Parsing;
        }
        try {
            pool.detach_task([this, batch = &slot] { parse(*batch); });
            return true;
        }
        catch (...) {
            slot.parseError = std::current_exception();
            publish(slot);
            return false;
        }
    }

    void parse(Slot &slot)
    {
        size_t i = 0;
        try {
            for (; i < slot.count; i++) {
                Descriptor &record = slot.records[i];
                if (!record.keyComplete)
                    continue;
                const uint8_t *keyBytes = slot.raw.get() + record.rawOffset;
                record.parsed.key = parseWireKey(keyBytes, record.keyBytes, v2);
                if (record.parsed.key.error != WireKeyError::None || !record.bodyComplete)
                    continue;
                const uint8_t *body = keyBytes + record.keyBytes + 2;
                parseWireRecord(record.parsed, body, record.recordBytes, v2);
                if (!record.parsed.metadata && record.parsed.key.sawPass) {
                    if (!slot.passes)
                        slot.passes.reset(new uint8_t[RawCapacity]);
                    const size_t stoneBytes = 2 * (size_t(record.parsed.key.numBlackStones)
                                                  + record.parsed.key.numWhiteStones);
                    assert(stoneBytes <= RawCapacity - slot.passUsed);
                    record.passOffset = (uint32_t)slot.passUsed;
                    compactWirePass(record.parsed.key, keyBytes, slot.passes.get() + slot.passUsed);
                    slot.passUsed += stoneBytes;
                }
            }
        }
        catch (...) {
            slot.parseError = std::current_exception();
        }
        slot.parsedCount = i;
        publish(slot);
    }

    void frame()
    {
        Slot *slot = nullptr;
        uint32_t index = firstRecord;
        try {
            slot = acquire(index);
            if (!slot)
                return;
            while (index < numRecords) {
                Frame record = readFrame();
                const size_t bytes = record.size();
                if (slot->count == MaxRecords || bytes > RawCapacity - slot->rawUsed) {
                    if (!submit(*slot))
                        return;
                    slot = acquire(index);
                    if (!slot)
                        return;
                }
                Descriptor &entry = slot->records[slot->count++];
                entry = Descriptor {};
                entry.rawOffset = (uint32_t)slot->rawUsed;
                entry.keyBytes = record.keyBytes;
                entry.recordBytes = record.recordBytes;
                entry.keyComplete = record.keyComplete;
                entry.bodyComplete = record.bodyComplete;
                if (bytes)
                    std::memcpy(slot->raw.get() + slot->rawUsed, record.bytes, bytes);
                slot->rawUsed += bytes;
                slot->readError = record.error;
                if (!record.bodyComplete)
                    break;
                reader.advance(bytes);
                index++;
            }
            if (!submit(*slot))
                return;
            slot = nullptr;
            std::exception_ptr error;
            try { reader.finish(); }
            catch (...) { error = std::current_exception(); }
            slot = acquire(index);
            if (!slot)
                return;
            slot->end = true;
            slot->finishError = error;
            publish(*slot);
        }
        catch (...) {
            // Admission/allocation failures also occupy their ordered slot.
            // Earlier completed descriptors remain observable before the error.
            const std::exception_ptr error = std::current_exception();
            if (slot) {
                slot->end = true;
                slot->finishError = error;
                parse(*slot);
            }
        }
    }

    StreamReader &reader;
    const uint32_t numRecords, firstRecord;
    const bool v2;
    std::array<Slot, SlotCount> slots;
    std::mutex mutex;
    std::condition_variable ready, free;
    size_t nextWrite = 0, nextRead = 0;
    bool cancelled = false;
    BS::thread_pool pool;
    // Joins before the parser pool and slot owners are destroyed.
    std::thread framer;
};
#endif

/// Buffered writer over an output stream: batches the many small per-record
/// fields into large stream writes without changing the emitted bytes.
class SaveBuffer
{
public:
    explicit SaveBuffer(std::ostream &os, size_t bufferSize = 4 << 20,
                        [[maybe_unused]] bool overlap = false)
        : os(os)
        , buffer(bufferSize)
    {
#if RAPFI_YXDB_PARALLEL_IO
        if (overlap) {
            backBuffer.resize(bufferSize);
            pool = std::make_unique<BS::thread_pool>(1);
        }
#endif
    }
    ~SaveBuffer()
    {
#if RAPFI_YXDB_PARALLEL_IO
        if (pending.valid())
            pending.wait();
#endif
    }

    /// Reserve one complete record; larger records retain field-wise writes.
    uint8_t *reserve(size_t n)
    {
        if (n > buffer.size())
            return nullptr;
        if (n > buffer.size() - used)
            flush();
        uint8_t *data = buffer.data() + used;
        used += n;
        return data;
    }

    void write(const void *data, size_t n)
    {
        if (n > buffer.size() - used) {
            flush();
            if (n > buffer.size()) {
                drain();
                os.write(static_cast<const char *>(data), n);
                return;
            }
        }
        std::memcpy(buffer.data() + used, data, n);
        used += n;
    }
    void flush()
    {
        if (used) {
#if RAPFI_YXDB_PARALLEL_IO
            if (pool) {
                drain();
                buffer.swap(backBuffer);
                pending = pool->submit_task([stream = &os, data = backBuffer.data(), count = used] {
                    stream->write(reinterpret_cast<const char *>(data), count);
                });
                used = 0;
                return;
            }
#endif
            os.write(reinterpret_cast<const char *>(buffer.data()), used);
            used = 0;
        }
    }
    void finish() { flush(); drain(); }

private:
    void drain()
    {
#if RAPFI_YXDB_PARALLEL_IO
        if (pending.valid())
            pending.get();
#endif
    }
    std::ostream        &os;
    std::vector<uint8_t> buffer;
    size_t               used = 0;
#if RAPFI_YXDB_PARALLEL_IO
    std::vector<uint8_t>             backBuffer;
    std::future<void>               pending;
    // Declared last so pool destruction joins before either buffer is freed.
    std::unique_ptr<BS::thread_pool> pool;
#endif
};

class SaveRecordError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

std::string saveRecordKey(const DBKeyView &key)
{
    const int numStones = key.numStones();
    bool cliKey = YXDBFormat::isExpressible(key);
    for (int i = 0; cliKey && i < numStones; i++) {
        const StonePos &stone = key.stones[i];
        cliKey = !i || i == key.numBlackStones || key.stones[i - 1] < stone;
    }
    if (cliKey) {
        DBKey owned;
        owned.rule           = key.rule;
        owned.boardWidth     = key.boardWidth;
        owned.boardHeight    = key.boardHeight;
        owned.sideToMove     = key.sideToMove;
        owned.numBlackStones = key.numBlackStones;
        owned.numWhiteStones = key.numWhiteStones;
        if (numStones)
            std::copy_n(key.stones, numStones, owned.stones);
        std::ostringstream text;
        text << owned;
        return text.str();
    }

    // Preserve malformed or legacy key identity without sorting or unsafe materialization.
    std::string message = "(rule=" + std::to_string(int(key.rule))
                          + ", size=" + std::to_string(int(key.boardWidth)) + "x"
                          + std::to_string(int(key.boardHeight))
                          + ", black=" + std::to_string(key.numBlackStones)
                          + ", white=" + std::to_string(key.numWhiteStones)
                          + ", stm=" + std::to_string(int(key.sideToMove)) + ", stones=";
    if (numStones > MAX_MOVES || (numStones && !key.stones))
        message += "unavailable";
    else {
        message += "[";
        for (int i = 0; i < numStones; i++) {
            if (i)
                message += ",";
            message += i < key.numBlackStones ? "B(" : "W(";
            message += std::to_string(int(key.stones[i].x)) + ","
                       + std::to_string(int(key.stones[i].y)) + ")";
        }
        message += "]";
    }
    return message + ")";
}

[[noreturn]] void rejectSaveEntry(const DBKeyView &key, const std::string &reason,
                                const char *resolution = nullptr)
{
    throw SaveRecordError("Cannot save record " + saveRecordKey(key) + ": "
                          + (resolution ? reason : "the record is damaged (" + reason + ")")
                          + ". " + (resolution ? resolution : "Delete or correct this record.")
                          + " There may be more records like this.");
}

[[noreturn]] void rejectOversizedText(const DBKeyView &key, size_t size)
{
    rejectSaveEntry(key,
                    "its comment is " + std::to_string(size)
                        + " bytes; the limit is 65,530 bytes",
                    "Shorten the comment.");
}

DBArenaEntry sortedSourceEntry(const DBKeyView &key, const DBRecord &record)
{
    return {key.rule, key.boardWidth, key.boardHeight, key.sideToMove,
            key.numBlackStones, key.numWhiteStones, key.stones,
            normalizedRecordLabel(record.label, record.value, record.depthbound,
                                  record.text.size()),
            record.value, record.depthbound, record.text.data(),
            static_cast<uint32_t>(record.text.size())};
}

bool admitsSortedSource(const DBKeyView &key, const DBRecord &record,
                        const std::optional<DBKey> &previous)
{
    return key.numStones() <= MAX_MOVES
           && record.text.size() <= std::numeric_limits<uint32_t>::max()
           && (!previous || databaseKeyCompare(*previous, key) < 0);
}

/// Validate exactly the fields the V2 parser recovers, without imposing
/// sorted, unique, disjoint or canonical stone coordinates on imported data.
void validateSaveEntry(const DBArenaEntry &entry)
{
    const DBKeyView key = entry.keyView();
    if (key.rule != FREESTYLE && key.rule != STANDARD && key.rule != RENJU)
        rejectSaveEntry(key, "unsupported rule");
    if (key.sideToMove != BLACK && key.sideToMove != WHITE)
        rejectSaveEntry(key, "the side to move is neither black nor white");
    if ((unsigned)key.boardWidth > MAX_BOARD_SIZE
        || (unsigned)key.boardHeight > MAX_BOARD_SIZE)
        rejectSaveEntry(key, "board dimensions are outside the supported range");

    const int numStones = key.numStones();
    if (numStones > MAX_MOVES
        || numStones > int(key.boardWidth) * int(key.boardHeight))
        rejectSaveEntry(key, "stone count exceeds the board area or supported capacity");

    // Extended state needs two bytes beyond compact keys.
    static_assert(5 + 2 * (MAX_BOARD_SIZE * MAX_BOARD_SIZE)
                      <= std::numeric_limits<uint16_t>::max(),
                  "YXDB keys must fit the uint16 length field");
    for (int i = 0; i < numStones; i++) {
        const StonePos &stone = key.stones[i];
        if (stone.x < 0 || stone.y < 0
            || stone.x >= key.boardWidth || stone.y >= key.boardHeight)
            rejectSaveEntry(key, "a stone coordinate is outside the board");
    }

    if (entry.label == LABEL_NULL) {
        if (entry.value || entry.depthbound || entry.textLen) {
            const bool hasDepth = entry.depthbound != 0;
            rejectSaveEntry(
                key,
                std::string("it is marked as an empty record but still has a ")
                    + (hasDepth ? "value, depth/bound, or comment" : "value or comment")
                    + " (value " + std::to_string(entry.value)
                    + (hasDepth ? ", depth/bound " + std::to_string(entry.depthbound) : "")
                    + ", comment " + std::to_string(entry.textLen)
                    + " bytes); saving would lose them",
                hasDepth ? "Set a label or clear the value, depth/bound, and comment."
                         : "Set a label or clear the value and comment.");
        }
    }
    else if (entry.textLen > MaxRecordTextLength)
        rejectOversizedText(key, entry.textLen);
}

/// Serialize one validated entry without owning its text.
template <typename Buffer>
void writeEntry(Buffer &out, const DBArenaEntry &entry)
{
    const DBKeyView key = entry.keyView();

    const bool compact = (key.numBlackStones == key.numWhiteStones && key.sideToMove == BLACK)
                         || (int(key.numBlackStones) == int(key.numWhiteStones) + 1
                             && key.sideToMove == WHITE);
    const bool extended = !compact;
    uint16_t numKeyBytes = 3 + 2 * extended + 2 * key.numStones();
    uint16_t numRecordBytes = 0;
    assert(entry.textLen <= MaxRecordTextLength);
    assert(entry.label != LABEL_NULL || (!entry.value && !entry.depthbound && !entry.textLen));
    if (entry.label != LABEL_NULL) {
        numRecordBytes = static_cast<uint16_t>(5 + entry.textLen);
    }

    auto writeFields = [&](auto &buffer) {
        writeU16LE(buffer, numKeyBytes);
        const uint8_t rule = key.rule == FREESTYLE ? 0 : key.rule == STANDARD ? 1 : 2;
        const uint8_t tag = ((extended ? 2 : 1) << 4) | rule;
        const uint8_t rwh[3] = {tag, (uint8_t)key.boardWidth, (uint8_t)key.boardHeight};
        buffer.write(rwh, sizeof(rwh));
        if (extended)
            writeU16LE(buffer, uint16_t((key.numBlackStones << 1)
                                       | (key.sideToMove == WHITE ? 1 : 0)));
        buffer.write(key.blackStonesBegin(), 2 * key.numBlackStones);
        buffer.write(key.whiteStonesBegin(), 2 * key.numWhiteStones);
        writeU16LE(buffer, numRecordBytes);
        if (numRecordBytes) {
            buffer.write(&entry.label, sizeof(DBLabel));
            writeU16LE(buffer, uint16_t(entry.value));
            writeU16LE(buffer, uint16_t(entry.depthbound));
            if (entry.textLen)
                buffer.write(entry.text, entry.textLen);
        }
    };
    const size_t entrySize = sizeof(numKeyBytes) + numKeyBytes
                            + sizeof(numRecordBytes) + numRecordBytes;
    if (uint8_t *data = out.reserve(entrySize)) {
        struct EntryBuffer
        {
            uint8_t *next;
            void write(const void *data, size_t count)
            {
                if (count) {
                    std::memcpy(next, data, count);
                    next += count;
                }
            }
        } buffer {data};
        writeFields(buffer);
    }
    else
        writeFields(out);
}

/// LoadSpool collects parsed entries of an out-of-order stream so they can be
/// sorted once and rebuilt into an arena. Older Rapfi ordering can descend
/// under the current colored-key comparison too.
class LoadSpool
{
public:
    void append(const DBArenaEntry &e)
    {
        const size_t stoneBytes = 2 * ((size_t)e.numBlackStones + e.numWhiteStones);
        uint64_t     offset;
        uint8_t     *p = bytes.alloc(HeaderSize + stoneBytes + e.textLen, offset);
        p[0]           = (uint8_t)e.rule;
        p[1]           = (uint8_t)e.boardWidth;
        p[2]           = (uint8_t)e.boardHeight;
        p[3]           = (uint8_t)e.sideToMove;
        std::memcpy(p + 4, &e.numBlackStones, 2);
        std::memcpy(p + 6, &e.numWhiteStones, 2);
        p[8] = (uint8_t)e.label;
        std::memcpy(p + 9, &e.value, 2);
        std::memcpy(p + 11, &e.depthbound, 2);
        std::memcpy(p + 13, &e.textLen, 4);
        std::memcpy(p + HeaderSize, e.stones, stoneBytes);
        if (e.textLen)
            std::memcpy(p + HeaderSize + stoneBytes, e.text, e.textLen);
        offsets.push_back(offset);
    }

    /// Move every entry of a sealed arena into the spool (stream order is
    /// preserved: arena entries were appended before any spooled ones).
    void appendFromArena(const DBArena &arena)
    {
        DBArena::Iterator it;
        for (it.seekFirst(arena); it.valid(); it.next())
            append(it.entryView());
    }

    size_t count() const { return offsets.size(); }

    /// Sort entries in databaseKeyCompare order; equal keys keep their append
    /// (= stream) order so the builder keeps the first occurrence.
    void sortEntries()
    {
        std::sort(offsets.begin(), offsets.end(), [this](uint64_t a, uint64_t b) {
            int c = compareAt(a, b);
            return c != 0 ? c < 0 : a < b;
        });
    }

    /// Visit entries in the current offset order.
    template <typename F>
    void forEach(F &&visit) const
    {
        for (uint64_t offset : offsets) {
            const uint8_t *p = bytes.at(offset);
            DBArenaEntry   e;
            e.rule        = (Rule)p[0];
            e.boardWidth  = (int8_t)p[1];
            e.boardHeight = (int8_t)p[2];
            e.sideToMove  = (Color)p[3];
            std::memcpy(&e.numBlackStones, p + 4, 2);
            std::memcpy(&e.numWhiteStones, p + 6, 2);
            e.label = (DBLabel)(int8_t)p[8];
            std::memcpy(&e.value, p + 9, 2);
            std::memcpy(&e.depthbound, p + 11, 2);
            std::memcpy(&e.textLen, p + 13, 4);
            e.stones = reinterpret_cast<const StonePos *>(p + HeaderSize);
            e.text   = reinterpret_cast<const char *>(p + HeaderSize)
                     + 2 * ((size_t)e.numBlackStones + e.numWhiteStones);
            visit(e);
        }
    }

private:
    static constexpr size_t HeaderSize = 17;

    int compareAt(uint64_t a, uint64_t b) const
    {
        const uint8_t *pa = bytes.at(a), *pb = bytes.at(b);
        if (int c = std::memcmp(pa, pb, 3); c != 0)
            return c;
        uint16_t nba, nwa, nbb, nwb;
        std::memcpy(&nba, pa + 4, 2);
        std::memcpy(&nwa, pa + 6, 2);
        std::memcpy(&nbb, pb + 4, 2);
        std::memcpy(&nwb, pb + 6, 2);
        int sba = 2 * ((int)nba + nwa), sbb = 2 * ((int)nbb + nwb);
        if (sba != sbb)
            return sba - sbb;
        if (int c = std::memcmp(pa + HeaderSize, pb + HeaderSize, sba); c != 0)
            return c;
        if (nba != nbb)
            return (int)nba - (int)nbb;
        return (int)pa[3] - (int)pb[3];  // side to move
    }

    ByteArena             bytes;
    std::vector<uint64_t> offsets;
};

std::filesystem::path replacementBackupPath(const std::filesystem::path &target)
{
    std::filesystem::path recoveryBackup = target;
    recoveryBackup += ".replace.bak";
    return recoveryBackup;
}

struct StagedPublishResult
{
    DurableFile::ReplaceOutcome outcome;
    // Known complete contents after checked publication; durability may still be pending.
    bool canonicalValidated;
    // The file was synced and its recovery backup retired; the caller must sync the directory.
    bool complete;
};

/// Publish one fully written stage without interpreting a failed replacement as
/// cleanup authority. Successful publication is reopened through file_size and
/// explicitly synced before its recovery backup is removed.
StagedPublishResult publishStagedFile(const std::filesystem::path &stage,
                                      const std::filesystem::path &target,
                                      std::error_code             &error)
{
#if defined(RAPFI_YXDB_TEST_HOOKS)
    if (ThrowOnNextPrimaryPublish) {
        ThrowOnNextPrimaryPublish = false;
        throw std::bad_alloc();
    }
#endif

    uintmax_t expectedSize = std::filesystem::file_size(stage, error);
    if (error)
        return {DurableFile::ReplaceOutcome::RecoveryRequired, false, false};

    std::filesystem::path recoveryBackup = replacementBackupPath(target);
    DurableFile::ReplaceOutcome outcome =
        DurableFile::recoverableReplace(stage, target, recoveryBackup, error);
    if (outcome != DurableFile::ReplaceOutcome::Published)
        return {outcome, false, false};

    uintmax_t canonicalSize = std::filesystem::file_size(target, error);
    if (error)
        return {outcome, false, false};
    if (canonicalSize != expectedSize) {
        error = std::make_error_code(std::errc::io_error);
        return {outcome, false, false};
    }
    if (!DurableFile::syncFile(target, error))
        return {outcome, true, false};

    std::filesystem::remove(recoveryBackup, error);
    return {outcome, true, !error};
}

enum class TargetPreflightResult {
    Ready,
    RestoredRetryRequired,
    Failed,
};

bool restoreFromReplacementBackup(const std::filesystem::path &backup,
                                  const std::filesystem::path &target,
                                  std::error_code             &error)
{
    return DurableFile::syncFile(backup, error)
           && DurableFile::restoreBackup(backup, target, error)
           && DurableFile::syncFile(target, error)
           && DurableFile::syncParentDirectory(target, error);
}

/// Reconcile artifacts from an earlier replacement before reusing a backup
/// rotation target. Backup targets are non-authoritative copies: an existing D
/// is sufficient after sync, while restoring B deliberately fails this attempt
/// so the retained T is never mistaken for a generic commit candidate.
TargetPreflightResult prepareBackupTarget(const std::filesystem::path &target,
                                          std::error_code             &error)
{
    std::filesystem::path recoveryBackup = replacementBackupPath(target);
    bool targetExists = std::filesystem::exists(target, error);
    if (error)
        return TargetPreflightResult::Failed;

    bool recoveryExists = std::filesystem::exists(recoveryBackup, error);
    if (error)
        return TargetPreflightResult::Failed;

    if (targetExists) {
        if (!DurableFile::syncFile(target, error))
            return TargetPreflightResult::Failed;
        if (recoveryExists) {
            std::filesystem::remove(recoveryBackup, error);
            if (error || !DurableFile::syncParentDirectory(target, error))
                return TargetPreflightResult::Failed;
        }
        error.clear();
        return TargetPreflightResult::Ready;
    }

    if (!recoveryExists) {
        error.clear();
        return TargetPreflightResult::Ready;
    }

    if (!restoreFromReplacementBackup(recoveryBackup, target, error))
        return TargetPreflightResult::Failed;

    return TargetPreflightResult::RestoredRetryRequired;
}

enum class FailedReplacementRecovery {
    CanonicalSynced,
    BackupRestored,
    Failed,
};

/// Make an old/new canonical candidate discoverable after an ambiguous failed
/// replacement. Neither T nor a remaining B is removed here.
FailedReplacementRecovery reconcileFailedReplacement(const std::filesystem::path &target,
                                                      std::error_code             &error)
{
    std::filesystem::path recoveryBackup = replacementBackupPath(target);
    bool targetExists = std::filesystem::exists(target, error);
    if (error)
        return FailedReplacementRecovery::Failed;

    bool recoveryExists = std::filesystem::exists(recoveryBackup, error);
    if (error)
        return FailedReplacementRecovery::Failed;

    if (targetExists) {
        if (!DurableFile::syncFile(target, error)
            || !DurableFile::syncParentDirectory(target, error))
            return FailedReplacementRecovery::Failed;
        return FailedReplacementRecovery::CanonicalSynced;
    }

    if (!recoveryExists) {
        error = std::make_error_code(std::errc::state_not_recoverable);
        return FailedReplacementRecovery::Failed;
    }

    if (!restoreFromReplacementBackup(recoveryBackup, target, error))
        return FailedReplacementRecovery::Failed;

    return FailedReplacementRecovery::BackupRestored;
}

}  // namespace

namespace Database {

CompactDBKey::CompactDBKey(const DBKey &key, std::string_view text)
    : rule(key.rule)
    , boardWidth(key.boardWidth)
    , boardHeight(key.boardHeight)
    , sideToMove(key.sideToMove)
    , numBlackStones(key.numBlackStones)
    , numWhiteStones(key.numWhiteStones)
    , stones(allocatePayload(key.numStones(), text.size()))
{
    std::copy(key.blackStonesBegin(), key.whiteStonesEnd(), stones.get());
    if (!text.empty())
        std::memcpy(textData(), text.data(), text.size());
}

std::unique_ptr<StonePos[]> CompactDBKey::allocatePayload(size_t stoneCount, size_t textCapacity)
{
    // StonePos objects provide alignment and lifetime for the key; character
    // access to the trailing objects stores text without a second allocation.
    size_t textSlots = textCapacity / sizeof(StonePos) + (textCapacity % sizeof(StonePos) != 0);
    if (textSlots > std::numeric_limits<size_t>::max() / sizeof(StonePos) - stoneCount)
        throw std::bad_array_new_length();
    return std::unique_ptr<StonePos[]>(new StonePos[stoneCount + textSlots]);
}

size_t CompactDBKey::replaceText(std::string_view text, size_t oldCapacity) const
{
    if (text.size() <= oldCapacity) {
        if (!text.empty())
            std::memcpy(textData(), text.data(), text.size());
        return oldCapacity;
    }

    size_t stoneCount  = size_t(numBlackStones) + numWhiteStones;
    size_t maxCapacity = (std::numeric_limits<size_t>::max() / sizeof(StonePos) - stoneCount)
                         * sizeof(StonePos);
    if (text.size() > maxCapacity)
        throw std::bad_array_new_length();
    size_t capacity =
        std::max(text.size(), oldCapacity + std::min(oldCapacity, maxCapacity - oldCapacity));
    auto replacement = allocatePayload(stoneCount, capacity);
    std::copy(blackStonesBegin(), whiteStonesEnd(), replacement.get());
    std::memcpy(reinterpret_cast<char *>(replacement.get() + stoneCount), text.data(), text.size());
    stones.swap(replacement);
    return capacity;
}

bool CompactDBKey::shrinkToKey() const noexcept
{
    try {
        auto replacement = allocatePayload(size_t(numBlackStones) + numWhiteStones, 0);
        std::copy(blackStonesBegin(), whiteStonesEnd(), replacement.get());
        stones.swap(replacement);
        return true;
    }
    catch (const std::bad_alloc &) {
        return false;
    }
}

CompactDBKey::operator DBKey() const
{
    DBKey key;
    key.rule           = rule;
    key.boardWidth     = boardWidth;
    key.boardHeight    = boardHeight;
    key.sideToMove     = sideToMove;
    key.numBlackStones = numBlackStones;
    key.numWhiteStones = numWhiteStones;
    std::copy(blackStonesBegin(), whiteStonesEnd(), key.stones);
    return key;
}

YXDBStorage::OverlayValue::OverlayValue(const DBRecord &record, bool inBase, bool tombstone)
    : label(normalizedRecordLabel(record.label, record.value, record.depthbound, record.text.size()))
    , value(record.value)
    , depthbound(record.depthbound)
    , inBase(inBase)
    , tombstone(tombstone)
    , textSize(record.text.size())
    , textCapacity(record.text.size())
{}

YXDBStorage::OverlayValue::OverlayValue(const OverlayValue &other, bool inBase)
    : label(other.label)
    , value(other.value)
    , depthbound(other.depthbound)
    , inBase(inBase)
    , tombstone(other.tombstone)
    , textSize(other.textSize)
    , textCapacity(other.textSize)
{}

void YXDBStorage::OverlayValue::readRecord(const CompactDBKey &key,
                                         DBRecord           &record,
                                         DBRecordMask        mask) const
{
    if (mask & RECORD_MASK_LABEL)
        record.label = label;
    if (mask & RECORD_MASK_VALUE)
        record.value = value;
    if (mask & RECORD_MASK_DEPTHBOUND)
        record.depthbound = depthbound;
    if (mask & RECORD_MASK_TEXT)
        record.text.assign(key.textData(), textSize);
}

bool YXDBStorage::OverlayValue::update(const CompactDBKey &key,
                                     const DBRecord      &record,
                                     DBRecordMask         mask)
{
    DBLabel nextLabel = mask & RECORD_MASK_LABEL ? record.label : label;
    DBValue nextValue = mask & RECORD_MASK_VALUE ? record.value : value;
    DBDepthBound nextDepthBound = mask & RECORD_MASK_DEPTHBOUND ? record.depthbound : depthbound;
    bool textChanged = (mask & RECORD_MASK_TEXT) && text(key) != record.text;
    if (mask & RECORD_MASK_TEXT) {
        if (textChanged)
            textCapacity = key.replaceText(record.text, textCapacity);
        textSize = record.text.size();
    }
    nextLabel = normalizedRecordLabel(nextLabel, nextValue, nextDepthBound, textSize);
    bool changed = (int8_t)label != (int8_t)nextLabel || value != nextValue
                   || depthbound != nextDepthBound || textChanged;
    label      = nextLabel;
    value      = nextValue;
    depthbound = nextDepthBound;
    return changed;
}

void YXDBStorage::OverlayValue::eraseRecord(const CompactDBKey &key) noexcept
{
    // Failure to allocate the smaller key preserves ownership and still
    // completes the logical deletion. Retained capacity stays in accounting.
    if (textCapacity && key.shrinkToKey())
        textCapacity = 0;
    label      = LABEL_NULL;
    value      = 0;
    depthbound = 0;
    textSize   = 0;
    tombstone  = true;
}

#if defined(RAPFI_YXDB_TEST_HOOKS)
namespace YXDBDetail {

void throwOnNextPrimaryPublishForTesting() noexcept
{
    ThrowOnNextPrimaryPublish = true;
}

void setMergePublicationHookForTesting(std::function<void()> hook)
{
    MergePublicationHook = std::move(hook);
}

}  // namespace YXDBDetail
#endif

/// Iterates the merged arena + overlay-generation view in ascending
/// databaseKeyCompare order. Newer overlay generations shadow older ones and
/// the arena; tombstones hide every older representation of the same key.
class YXDBStorage::MergeIterator
{
public:
    /// Iterate from the beginning of the merged view.
    MergeIterator(const DBArena                       &base,
                  const ArenaDeletions                 *deletions,
                  const std::vector<const OverlayMap *> &overlays,
                  const DBKey                          *endKey = nullptr)
        : deletions(deletions)
        , endKey(endKey)
    {
        baseIt.seekFirst(base);
        for (const OverlayMap *overlay : overlays)
            layers.push_back(LayerCursor {overlay->begin(), overlay->end()});
        settle();
    }
    /// Iterate from the first key >= startKey (after=false) or > startKey
    /// (after=true, the scan-cursor resume position).
    MergeIterator(const DBArena                       &base,
                  const ArenaDeletions                 *deletions,
                  const std::vector<const OverlayMap *> &overlays,
                  const DBKey                          &startKey,
                  bool                                  after,
                  const DBKey                          *endKey = nullptr)
        : deletions(deletions)
        , endKey(endKey)
    {
        if (after)
            baseIt.seekUpperBound(base, startKey);
        else
            baseIt.seekLowerBound(base, startKey);
        for (const OverlayMap *overlay : overlays) {
            auto it = after ? overlay->upper_bound(startKey) : overlay->lower_bound(startKey);
            layers.push_back(LayerCursor {it, overlay->end()});
        }
        settle();
    }

    bool valid() const { return state != State::End; }

    /// Key view of the current entry; invalidated by next().
    DBKeyView keyView() const
    {
        if (state == State::Base)
            return baseIt.keyView();
        return layerKeyView(layers[sourceLayer]);
    }
    /// Record of the current entry; invalidated by next().
    const DBRecord &record() const
    {
        if (state == State::Overlay)
            layers[sourceLayer].it->second.readRecord(layers[sourceLayer].it->first,
                                                      scratchRecord, RECORD_MASK_ALL);
        else
            baseIt.readRecord(scratchRecord, true);
        return scratchRecord;
    }

    /// Borrow the exact visible key and payload without materializing text.
    std::optional<DBArenaEntry> entryView() const noexcept
    {
        if (state == State::Base)
            return baseIt.entryView();
        const auto &[key, value] = *layers[sourceLayer].it;
        if (value.textSize > std::numeric_limits<uint32_t>::max())
            return std::nullopt;
        return DBArenaEntry {key.rule,
                             key.boardWidth,
                             key.boardHeight,
                             key.sideToMove,
                             key.numBlackStones,
                             key.numWhiteStones,
                             key.blackStonesBegin(),
                             value.label,
                             value.value,
                             value.depthbound,
                             value.text(key).data(),
                             static_cast<uint32_t>(value.textSize)};
    }

    size_t textSize() const noexcept
    {
        return state == State::Base ? baseIt.entryView().textLen
                                    : layers[sourceLayer].it->second.textSize;
    }

    /// Read only selected fields into a zero-initialized record. Arena reads
    /// avoid text lookup and allocation unless the caller requests text.
    void readRecord(DBRecord &record, DBRecordMask mask) const
    {
        if (mask == RECORD_MASK_NONE)
            return;
        if (state == State::Base) {
            baseIt.readRecord(record, mask & RECORD_MASK_TEXT);
            if (!(mask & RECORD_MASK_LABEL))
                record.label = LABEL_NULL;
            if (!(mask & RECORD_MASK_VALUE))
                record.value = 0;
            if (!(mask & RECORD_MASK_DEPTHBOUND))
                record.depthbound = 0;
        }
        else {
            const auto &[key, value] = *layers[sourceLayer].it;
            value.readRecord(key, record, mask);
        }
    }

    void next()
    {
        if (state == State::Base)
            baseIt.next();
        else
            ++layers[sourceLayer].it;
        settle();
    }

private:
    enum class State { Base, Overlay, End };

    struct LayerCursor
    {
        OverlayMap::const_iterator it;
        OverlayMap::const_iterator end;
    };

    static DBKeyView layerKeyView(const LayerCursor &layer)
    {
        const CompactDBKey &key = layer.it->first;
        return DBKeyView {key.rule,
                          key.boardWidth,
                          key.boardHeight,
                          key.sideToMove,
                          key.numBlackStones,
                          key.numWhiteStones,
                          key.blackStonesBegin()};
    }

    void settle()
    {
        for (;;) {
            // Winner -1 denotes the arena, non-negative values are overlay
            // generations ordered oldest to newest, and -2 means no source.
            int winner = baseIt.valid() ? -1 : -2;
            for (size_t i = 0; i < layers.size(); i++) {
                if (layers[i].it == layers[i].end)
                    continue;
                if (winner == -2) {
                    winner = static_cast<int>(i);
                    continue;
                }
                DBKeyView winnerKey =
                    winner == -1 ? baseIt.keyView() : layerKeyView(layers[winner]);
                int cmp = databaseKeyCompare(layerKeyView(layers[i]), winnerKey);
                if (cmp <= 0)
                    winner = static_cast<int>(i);  // newer layer wins equal keys
            }

            if (winner == -2) {
                state = State::End;
                return;
            }

            DBKeyView winnerKey =
                winner == -1 ? baseIt.keyView() : layerKeyView(layers[winner]);

            // Bound the physical merge too: a tombstoned tail must not make a
            // range scan walk through later partitions before seeing a live key.
            if (endKey && databaseKeyCompare(winnerKey, *endKey) >= 0) {
                state = State::End;
                return;
            }

            if (winner == -1 && deletions && deletions->test(baseIt.index())) {
                baseIt.next();
                continue;
            }

            // Discard every older representation shadowed by the winner now;
            // next() advances the winning source after its record is emitted.
            if (winner != -1 && baseIt.valid()
                && databaseKeyCompare(baseIt.keyView(), winnerKey) == 0)
                baseIt.next();
            for (size_t i = 0; i < layers.size(); i++) {
                if (static_cast<int>(i) != winner && layers[i].it != layers[i].end
                    && databaseKeyCompare(layerKeyView(layers[i]), winnerKey) == 0)
                    ++layers[i].it;
            }

            if (winner == -1) {
                state = State::Base;
                return;
            }
            if (!layers[winner].it->second.tombstone) {
                sourceLayer = static_cast<size_t>(winner);
                state       = State::Overlay;
                return;
            }
            ++layers[winner].it;  // tombstone: emit nothing
        }
    }

    DBArena::Iterator        baseIt;
    const ArenaDeletions    *deletions;
    const DBKey             *endKey = nullptr;
    std::vector<LayerCursor> layers;
    size_t                   sourceLayer = 0;
    State                    state       = State::End;
    mutable DBRecord         scratchRecord;
};

YXDBStorage::YXDBStorage(std::filesystem::path filePath,
                         bool                  compressedSave,
                         bool                  saveOnClose,
                         int                   numBackupsOnSave,
                         bool                  ignoreCorrupted,
                         int                   compressionLevel)
    : filePath(filePath)
    , numBackupsOnSave(numBackupsOnSave)
    , compressionLevel(compressionLevel)
    , compressedSave(compressedSave)
    , saveOnClose(saveOnClose)
    , dirty(false)
{
    if (compressionLevel < 0 || compressionLevel > 12)
        throw DBStorageError("YXDB compression level must be between 0 and 12");
    if (numBackupsOnSave < 0)
        throw DBStorageError("YXDB backup count must be nonnegative");

    std::filesystem::path recoveryBackup = replacementBackupPath(filePath);
    std::filesystem::path tempPath       = filePath;
    tempPath += ".tmp";

    std::error_code ec;
    bool primaryExists = std::filesystem::exists(filePath, ec);
    if (ec)
        throw DBStorageError("Failed to inspect YXDB file at " + pathToConsoleString(filePath)
                             + ": " + ec.message());

    ec.clear();
    bool recoveryExists = std::filesystem::exists(recoveryBackup, ec);
    if (ec)
        throw DBStorageError("Failed to inspect YXDB recovery backup at "
                             + pathToConsoleString(recoveryBackup) + ": " + ec.message());

    if (!primaryExists && !recoveryExists) {
        ec.clear();
        bool tempExists = std::filesystem::exists(tempPath, ec);
        if (ec)
            throw DBStorageError("Failed to inspect YXDB replacement stage at "
                                 + pathToConsoleString(tempPath) + ": " + ec.message());
        if (tempExists)
            throw DBStorageError("YXDB recovery requires a canonical file or recovery backup; "
                                 "preserving replacement stage at "
                                 + pathToConsoleString(tempPath));
        return;
    }

    // Validate a recovery backup in place before restoring it. This avoids
    // moving a corrupt B over the canonical name, and an open stream is closed
    // before Windows needs to rename the validated candidate.
    bool                  restoreAfterLoad = !primaryExists;
    std::filesystem::path loadPath = restoreAfterLoad ? recoveryBackup : filePath;

    MESSAGEL("DATABASE LOAD START " + pathToConsoleString(filePath));

    // A failed read (file shorter than 4 bytes) leaves the stream failed, which the
    // compressor stream check below turns into a DBStorageError.
    {
        std::ifstream file(loadPath, std::ios::binary);
        if (!file.is_open() || !file)
            throw DBStorageError("Failed to open YXDB file at "
                                 + pathToConsoleString(loadPath));

        if (recoveryExists && (restoreAfterLoad || !ignoreCorrupted)) {
            try {
                YXDBFormat::validateRecoveryInput(file);
            }
            catch (const YXDBFormat::FormatError &error) {
                throw DBStorageError("Cannot recover YXDB file " + pathToConsoleString(loadPath)
                                     + ": " + error.what());
            }
            file.clear();
            if (!file.seekg(0))
                throw DBStorageError("Failed to rewind YXDB file " + pathToConsoleString(loadPath));
        }

        uint32_t magic = 0;
        file.read(reinterpret_cast<char *>(&magic), sizeof(magic));
        file.seekg(0);

        {
            auto loadStream = [&](std::istream &input) {
                if (!input)
                    throw DBStorageError("Failed to open LZ4 compressed YXDB file "
                                         + pathToConsoleString(loadPath));

                // B is cleanup/restoration authority only after a strict parse.
                // An explicitly permissive load of D may recover user data, but it
                // cannot authorize deletion of an accompanying recovery backup.
                load(input, restoreAfterLoad ? false : ignoreCorrupted);
            };
            if (magic == YXDBFormat::LZ4FrameMagic) {
                // Database scans amortize frame decoding over larger buffers.
                // Keep the generic compressor's weight-loading buffers unchanged.
                lz4_stream::basic_istream<256 << 10, 256 << 10> input(file);
                loadStream(input);
            }
            else
                loadStream(file);
        }
    }

    if (restoreAfterLoad) {
        // A Windows ERROR_UNABLE_TO_MOVE_REPLACEMENT_2 or a crash at the same
        // postcondition can leave the validated old primary only at B. Restore
        // it to the canonical name and retain T for explicit later reuse.
        if (!restoreFromReplacementBackup(recoveryBackup, filePath, ec))
            throw DBStorageError("Failed to restore YXDB recovery backup "
                                 + pathToConsoleString(recoveryBackup) + ": " + ec.message());
    }
    else if (recoveryExists && !ignoreCorrupted) {
        // A valid, fully loaded canonical file is authoritative. Sync it before
        // retiring a stable backup left by a successful replacement/crash cut.
        if (!DurableFile::syncFile(filePath, ec))
            throw DBStorageError("Failed to sync recovered YXDB file at "
                                 + pathToConsoleString(filePath) + ": " + ec.message());
        std::filesystem::remove(recoveryBackup, ec);
        if (ec || !DurableFile::syncParentDirectory(filePath, ec))
            throw DBStorageError("Failed to retire YXDB recovery backup at "
                                 + pathToConsoleString(recoveryBackup) + ": " + ec.message());
    }

    canonicalFileValidated = restoreAfterLoad || !recoveryExists || !ignoreCorrupted;
    MESSAGEL("DATABASE LOAD DONE");
}

YXDBStorage::~YXDBStorage()
{
    // Repair-only loads and failed explicit repairs require an explicit retry.
    if (saveOnClose && (dirty || !pendingLoadRepair))
        flush();
}

bool YXDBStorage::get(const DBKey &key, DBRecord &record, DBRecordMask mask) noexcept
{
    std::shared_lock<std::shared_mutex> readerLock(mutex);

    if (auto it = overlay.find(key); it != overlay.end()) {
        if (it->second.tombstone)
            return false;
        it->second.readRecord(it->first, record, mask);
        return true;
    }

    return lookupLowerLocked(key, &record, mask);
}

void YXDBStorage::withReadAccess(const std::function<void(const ReadAccess &)> &read)
{
    class Access final : public ReadAccess
    {
    public:
        explicit Access(std::function<bool(const DBKey &)> query) : query(std::move(query)) {}
        bool contains(const DBKey &key) const noexcept override { return query(key); }

    private:
        const std::function<bool(const DBKey &)> query;
    };

    std::shared_lock<std::shared_mutex> readerLock(mutex);
    Access access([this](const DBKey &key) { return containsLocked(key); });
    read(access);
}

bool YXDBStorage::containsLocked(const DBKey &key) const noexcept
{
    if (auto it = overlay.find(key); it != overlay.end())
        return !it->second.tombstone;
    return lookupLowerLocked(key, nullptr, RECORD_MASK_NONE);
}

bool YXDBStorage::lookupLowerLocked(const DBKey &key,
                                    DBRecord    *record,
                                    DBRecordMask mask,
                                    int64_t     *arenaIndex,
                                    const int64_t *arenaIndexHint) const noexcept
{
    for (auto layer = frozenOverlays.rbegin(); layer != frozenOverlays.rend(); ++layer) {
        if (auto it = (*layer)->find(key); it != (*layer)->end()) {
            if (it->second.tombstone)
                return false;
            if (record && mask != RECORD_MASK_NONE)
                it->second.readRecord(it->first, *record, mask);
            return true;
        }
    }

    int64_t entryIdx = arenaIndexHint ? *arenaIndexHint : base->find(key);
    if (entryIdx < 0 || (baseDeletions && baseDeletions->test((uint64_t)entryIdx)))
        return false;
    if (arenaIndex)
        *arenaIndex = entryIdx;
    if (record && mask != RECORD_MASK_NONE) {
        DBRecord baseRecord;
        base->readRecord((uint64_t)entryIdx, baseRecord, mask & RECORD_MASK_TEXT);
        record->copyFrom(baseRecord, mask);
    }
    return true;
}

bool YXDBStorage::setLocked(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept
{
    auto it = overlay.lower_bound(key);
    if (it != overlay.end() && databaseKeyCompare(it->first, key) == 0) {
        OverlayValue &value = it->second;
        if (value.tombstone) {
            // Setting a deleted key inserts it afresh: the update mask is
            // ignored for records that do not exist, like the map's insert.
            bool inBase = value.inBase;
            it = overlay.erase(it);
            overlay.emplace_hint(it,
                                 std::piecewise_construct,
                                 std::forward_as_tuple(key, std::string_view(record.text)),
                                 std::forward_as_tuple(record, inBase, false));
            logicalSize++;
            return true;
        }

        return value.update(it->first, record, mask);
    }

    DBRecord baseRecord;
    if (lookupLowerLocked(key, &baseRecord, RECORD_MASK_ALL)) {
        DBRecord updated = baseRecord;
        updated.update(record, mask);
        // Skip no-op updates (bulk merges rewrite many unchanged records): an
        // overlay entry identical to its base entry would only cost memory.
        // Labels must compare exactly here -- DBLabel's operator== is
        // case-insensitive by design.
        if ((int8_t)updated.label == (int8_t)baseRecord.label && updated.value == baseRecord.value
            && updated.depthbound == baseRecord.depthbound && updated.text == baseRecord.text)
            return false;
        overlay.emplace_hint(it,
                             std::piecewise_construct,
                             std::forward_as_tuple(key, std::string_view(updated.text)),
                             std::forward_as_tuple(updated, true, false));
    }
    else {
        overlay.emplace_hint(it,
                             std::piecewise_construct,
                             std::forward_as_tuple(key, std::string_view(record.text)),
                             std::forward_as_tuple(record, false, false));
        logicalSize++;
    }
    return true;
}

bool YXDBStorage::delLocked(const DBKey &key, const int64_t *arenaIndexHint) noexcept
{
    if (auto it = overlay.find(key); it != overlay.end()) {
        OverlayValue &value = it->second;
        if (value.tombstone)
            return false;
        if (value.inBase) {
            value.eraseRecord(it->first);
        }
        else
            overlay.erase(it);
        logicalSize--;
        return true;
    }

    int64_t arenaIndex = -1;
    if (lookupLowerLocked(key, nullptr, RECORD_MASK_NONE, &arenaIndex, arenaIndexHint)) {
        if (arenaIndex >= 0 && !deletionsFrozenForFlush) {
            if (!baseDeletions) {
                auto deletions = std::make_shared<ArenaDeletions>();
                deletions->words.resize(base->count() / 64 + (base->count() % 64 != 0));
                baseDeletions = std::move(deletions);
            }
            baseDeletions->words[(uint64_t)arenaIndex / 64] |=
                uint64_t(1) << ((uint64_t)arenaIndex % 64);
            baseDeletions->count++;
        }
        else {
            overlay.emplace(std::piecewise_construct,
                            std::forward_as_tuple(key),
                            std::forward_as_tuple(DBRecord {}, true, true));
        }
        logicalSize--;
        return true;
    }
    return false;
}

void YXDBStorage::set(const DBKey &key, const DBRecord &record, DBRecordMask mask) noexcept
{
    std::unique_lock<std::shared_mutex> writerLock(mutex);

    if (setLocked(key, record, mask)) {
        dirty = true;
        mutationGeneration++;
    }
}

void YXDBStorage::del(const DBKey &key) noexcept
{
    std::unique_lock<std::shared_mutex> writerLock(mutex);

    if (delLocked(key)) {
        dirty = true;
        mutationGeneration++;
    }
}

bool YXDBStorage::flush() noexcept
{
    // Only one flush may rotate the on-disk file at a time. The database lock
    // below is held just long enough to capture an immutable logical snapshot.
    std::lock_guard<std::mutex> flushLock(flushMutex);

    struct SaveDiagnosticGuard
    {
        const char *stage     = "snapshot";
        const char *result    = "unchanged";
        const char *cause     = "file";
        bool        succeeded = false;

        // Called only from an active exception handler.
        void reportException(const char *action, const std::filesystem::path &path)
        {
            const char *detail = nullptr;
            try {
                throw;
            }
            catch (const SaveRecordError &e) {
                cause = "record";
                ERRORL(e.what());
                return;
            }
            catch (const std::bad_alloc &) {
                cause = "memory";
                detail = "not enough memory.";
            }
            catch (const std::filesystem::filesystem_error &e) {
                cause = "file";
                detail = e.what();
            }
            catch (const std::ios_base::failure &e) {
                cause = "file";
                detail = e.what();
            }
            catch (const std::exception &e) {
                cause = "internal";
                detail = e.what();
            }
            catch (...) {
                cause = "internal";
                detail = "an unexpected internal error occurred.";
            }
            ERRORL("Cannot " << action << " " << pathToConsoleString(path) << ": " << detail);
        }

        ~SaveDiagnosticGuard() noexcept
        {
            if (!succeeded) {
                try {
                    if (std::string_view(result) == "unchanged")
                        ERRORL("Save failed. This save did not replace the database file. "
                               "Fix the problem above and save again.");
                    else if (std::string_view(result) == "restored")
                        ERRORL("Save failed. The database file was restored to its previous "
                               "version. Save again.");
                    else if (std::string_view(result) == "unconfirmed")
                        ERRORL("Save failed. The database file was replaced with the new data, "
                               "but the system did not confirm it reached the disk. Save again.");
                    else
                        ERRORL("Save failed. The state of the database file cannot be confirmed. "
                               "Keep the .tmp and .replace.bak files next to it; "
                               "if the program is still running, save again.");
                    ERRORL("DATABASE SAVE FAILED result=" << result << " cause=" << cause
                           << " stage=" << stage);
                }
                catch (...) {}
            }
        }
    } diagnostic;

    // Declared before snapshot owners so writes resume only after their last
    // bitmap reference is gone, including every failure path below.
    struct DeletionFreezeGuard
    {
        std::shared_mutex &mutex;
        bool              &frozen;
        bool               active = false;
        ~DeletionFreezeGuard()
        {
            if (active) {
                std::unique_lock<std::shared_mutex> lock(mutex);
                frozen = false;
            }
        }
    } deletionFreeze {mutex, deletionsFrozenForFlush};

    std::shared_ptr<const DBArena>        baseSnapshot;
    std::shared_ptr<const ArenaDeletions> deletionSnapshot;
    std::vector<std::shared_ptr<const OverlayMap>> overlaySnapshots;
    std::vector<const OverlayMap *>                overlayViews;
    std::shared_ptr<const DBArena>                 compactedBase;
    std::vector<std::shared_ptr<const OverlayMap>> coalescedOverlays;
    bool                                           overlaysCoalesced = false;
    size_t                                         snapshotSize      = 0;
    try {
        // Allocate the empty generation before taking the database lock. The
        // lock only publishes it and swaps the active map into it.
        auto frozen = std::make_shared<OverlayMap>();
        {
            std::unique_lock<std::shared_mutex> lock(mutex);
            std::error_code                     existsError;
            if (!dirty && !pendingLoadRepair && std::filesystem::exists(filePath, existsError)) {
                diagnostic.succeeded = true;
                return true;
            }

            if (!overlay.empty()) {
                // Reserve/publish before swap: allocation failure leaves the
                // active map untouched, while the final swap is constant-time.
                frozenOverlays.reserve(frozenOverlays.size() + 1);
                frozenOverlays.push_back(frozen);
                overlay.swap(*frozen);
                mutationGeneration++;
            }
            deletionsFrozenForFlush = true;
            deletionFreeze.active   = true;
            baseSnapshot            = base;
            deletionSnapshot        = baseDeletions;
            snapshotSize            = sizeLocked();
        }

        // Only flush() mutates frozenOverlays and flushMutex is still held, so
        // pointer-vector materialization is safe and happens outside db mutex.
        overlaySnapshots = frozenOverlays;
        overlayViews.reserve(overlaySnapshots.size());
        for (const auto &layer : overlaySnapshots)
            overlayViews.push_back(layer.get());

        // Sparse snapshots retain their immutable generations instead of
        // rebuilding the whole arena. Coalesce small generations before a
        // count/size limit forces a rebuild, with the same retained limits.
        constexpr size_t MaxDeferredOverlayBytes = size_t(8) << 20;
        const size_t     maxDeferredEntries = std::max<size_t>(4096, baseSnapshot->count() / 64);
        // At most four retained layers plus the new active map participate.
        // Bound the input to twice the retained budget: an oversized active
        // map or a backlog from snapshot allocation failures rebuilds directly.
        bool   boundedMerge   = overlayViews.size() <= 5;
        size_t overlayEntries = 0;
        size_t overlayBytes   = 0;
        for (const OverlayMap *layer : overlayViews) {
            if (!boundedMerge)
                break;
            if (layer->size() >= 2 * maxDeferredEntries - overlayEntries) {
                boundedMerge = false;
                break;
            }
            overlayEntries += layer->size();
            for (const auto &[key, value] : *layer) {
                // Include map links and allocator overhead conservatively. Text
                // capacity also bounds allocations retained by shortened values.
                size_t entryBytes = overlayEntryBytes(key);
                size_t available = 2 * MaxDeferredOverlayBytes - overlayBytes;
                if (entryBytes >= available
                    || value.textCapacity >= available - entryBytes) {
                    boundedMerge = false;
                    break;
                }
                overlayBytes += entryBytes + value.textCapacity + 1;
            }
        }
        const size_t deletionCount = deletionSnapshot ? deletionSnapshot->count : 0;
        size_t mutationEntries = overlayEntries;
        mutationEntries += std::min(std::numeric_limits<size_t>::max() - mutationEntries,
                                    deletionCount);
        bool compact =
            (!overlayViews.empty() || deletionCount)
            && (!baseSnapshot->count() || !boundedMerge || overlayViews.size() > 4
                || mutationEntries >= maxDeferredEntries || overlayBytes > MaxDeferredOverlayBytes);
        if (compact && baseSnapshot->count() && boundedMerge && overlayViews.size() > 1
            && deletionCount < maxDeferredEntries) {
            auto                                    merged = std::make_shared<OverlayMap>();
            std::vector<OverlayMap::const_iterator> positions;
            for (const OverlayMap *layer : overlayViews)
                positions.push_back(layer->begin());
            size_t mergedBytes = 0;
            bool   fits        = true;
            for (;;) {
                size_t winner = overlayViews.size();
                for (size_t i = 0; i < overlayViews.size(); ++i) {
                    if (positions[i] != overlayViews[i]->end()
                        && (winner == overlayViews.size()
                            || databaseKeyCompare(positions[i]->first, positions[winner]->first)
                                   <= 0))
                        winner = i;
                }
                if (winner == overlayViews.size())
                    break;
                const auto &[key, value] = *positions[winner];
                // Keep the newest exact key/value, but membership is relative
                // to the arena after all frozen layers have been coalesced.
                bool inBase = false;
                bool oldest = true;
                for (size_t i = 0; i < overlayViews.size(); ++i) {
                    if (positions[i] != overlayViews[i]->end()
                        && databaseKeyCompare(positions[i]->first, key) == 0) {
                        if (oldest) {
                            inBase = positions[i]->second.inBase;
                            oldest = false;
                        }
                        ++positions[i];
                    }
                }
                if (value.tombstone && !inBase)
                    continue;  // a newly inserted then deleted key hides no arena entry
                if (merged->size() + 1 >= maxDeferredEntries - deletionCount) {
                    fits = false;
                    break;
                }
                auto inserted = merged->emplace_hint(
                    merged->end(),
                    std::piecewise_construct,
                    std::forward_as_tuple(static_cast<DBKey>(key), value.text(key)),
                    std::forward_as_tuple(value, inBase));
                size_t entryBytes = overlayEntryBytes(key);
                size_t available = MaxDeferredOverlayBytes - mergedBytes;
                if (entryBytes >= available
                    || inserted->second.textCapacity >= available - entryBytes) {
                    fits = false;
                    break;
                }
                mergedBytes += entryBytes + inserted->second.textCapacity + 1;
            }
            if (fits) {
                if (!merged->empty())
                    coalescedOverlays.push_back(merged);
                overlayViews.clear();
                for (const auto &layer : coalescedOverlays)
                    overlayViews.push_back(layer.get());
                overlaysCoalesced = true;
                compact           = false;
            }
        }
        compactedBase =
            compact ? buildMergedArena(*baseSnapshot, overlayViews, snapshotSize,
                                       deletionSnapshot.get())
                    : baseSnapshot;
    }
    catch (...) {
        diagnostic.reportException("prepare database records for saving", filePath);
        return false;
    }

    auto publishCompactedSnapshot = [&](bool persisted) {
        std::vector<std::shared_ptr<const OverlayMap>> retiredOverlays;
        {
            std::unique_lock<std::shared_mutex> lock(mutex);
            // Concurrent mutations accumulated in the new active overlay. Both
            // replacements preserve its lower logical view, including on failed
            // saves; only successful durable publication clears snapshot dirtiness.
            if (compactedBase != baseSnapshot) {
                base = compactedBase;
                baseDeletions.reset();
                retiredOverlays.swap(frozenOverlays);
                mutationGeneration++;
            }
            else if (overlaysCoalesced) {
                retiredOverlays.swap(frozenOverlays);
                frozenOverlays.swap(coalescedOverlays);
                mutationGeneration++;
            }
            dirty = persisted ? !overlay.empty() : dirty || !pendingLoadRepair;
            if (persisted)
                pendingLoadRepair = false;
        }
        // Potentially millions of map nodes are released outside the db mutex.
        retiredOverlays.clear();
    };

    // Serialize to a temporary sibling first: truncating the database file in place would
    // let a failed or interrupted save (crash, disk full) destroy the only copy when no
    // backups are configured. The temp file replaces the primary only after it has been
    // written completely.
    diagnostic.stage = "prepare-primary";
    std::filesystem::path tempPath;
    try {
        tempPath = filePath;
        tempPath += ".tmp";
    }
    catch (const std::exception &) {
        publishCompactedSnapshot(false);
        diagnostic.reportException("prepare a temporary file for", filePath);
        return false;
    }

    std::error_code ec;
    try {
        std::filesystem::path recoveryBackup = replacementBackupPath(filePath);

        bool primaryExists = std::filesystem::exists(filePath, ec);
        if (ec) {
            publishCompactedSnapshot(false);
            ERRORL("Cannot inspect database file " + pathToConsoleString(filePath) + ": "
                   + ec.message());
            return false;
        }

        ec.clear();
        bool recoveryExists = std::filesystem::exists(recoveryBackup, ec);
        if (ec) {
            publishCompactedSnapshot(false);
            ERRORL("Cannot inspect backup file "
                   + pathToConsoleString(recoveryBackup) + ": " + ec.message());
            return false;
        }

        if (canonicalFileValidated) {
            if (!primaryExists) {
                if (recoveryExists
                    && restoreFromReplacementBackup(recoveryBackup, filePath, ec)) {
                    // The old authoritative primary is discoverable again. The
                    // staged candidate is deliberately retained, and this save
                    // still fails so no ambiguous payload is reported durable.
                    diagnostic.result = "restored";
                    publishCompactedSnapshot(false);
                    ERRORL("Cannot continue saving database file " + pathToConsoleString(filePath)
                           + ": it was missing and has been restored from "
                           + pathToConsoleString(recoveryBackup));
                    return false;
                }

                publishCompactedSnapshot(false);
                if (recoveryExists)
                    ERRORL("Cannot restore database file " + pathToConsoleString(filePath)
                           + " from " + pathToConsoleString(recoveryBackup) + ": " + ec.message());
                else
                    ERRORL("Cannot find database file " + pathToConsoleString(filePath)
                           + " or backup file " + pathToConsoleString(recoveryBackup));
                return false;
            }

            // D was fully loaded or published by this instance. It is the only
            // state in which a stale B may be retired or T may be reused.
            if (!DurableFile::syncFile(filePath, ec)) {
                publishCompactedSnapshot(false);
                ERRORL("Cannot sync database file "
                       + pathToConsoleString(filePath) + ": " + ec.message());
                return false;
            }
            if (recoveryExists) {
                std::filesystem::remove(recoveryBackup, ec);
                if (ec || !DurableFile::syncParentDirectory(filePath, ec)) {
                    publishCompactedSnapshot(false);
                    ERRORL("Cannot finish removing backup file "
                           + pathToConsoleString(recoveryBackup) + ": " + ec.message());
                    return false;
                }
            }
        }
        else if (primaryExists || recoveryExists) {
            // A fresh instance has no validated relationship to names that
            // appeared after construction. Preserve all candidates and fail.
            publishCompactedSnapshot(false);
            ERRORL("Cannot save database file " + pathToConsoleString(filePath)
                   + ": it or its backup appeared after the database was opened.");
            return false;
        }
    }
    catch (const std::exception &) {
        publishCompactedSnapshot(false);
        diagnostic.reportException("prepare database file", filePath);
        return false;
    }

    diagnostic.stage = "serialize";
    MESSAGEL("DATABASE SAVE START " + pathToConsoleString(filePath));

    bool written          = false;
    bool writeErrorLogged = false;
    try {
        {
            std::ofstream file(tempPath, std::ios::binary | std::ios::trunc);
            if (file.is_open()) {
                // Compaction already materialized this exact logical snapshot.
                // Encode its survivors directly instead of merging the old view again.
                const bool compacted = compactedBase != baseSnapshot;
                const std::vector<const OverlayMap *> noOverlays;
                const DBArena &saveBase = compacted ? *compactedBase : *baseSnapshot;
                const auto &saveOverlays = compacted ? noOverlays : overlayViews;
                const ArenaDeletions *saveDeletions = compacted ? nullptr : deletionSnapshot.get();
                {
#if RAPFI_YXDB_PARALLEL_IO
                    const size_t workerBudget = databaseMaintenanceThreads();
                    const size_t serializationWorkers =
                        saveBase.count() < 1000000 ? 1 : workerBudget >= 16 ? 4
                                                      : workerBudget >= 8  ? 2 : 1;
                    const size_t compressionLimit = std::min(
                        YXDBParallelCompressor::MaxWorkers,
                        workerBudget >= 16 ? size_t(12) : size_t(8));
                    const size_t compressionWorkers = std::min(
                        workerBudget - (serializationWorkers > 1 ? serializationWorkers : 0),
                        compressionLimit);
                    if (compressedSave && compressionLevel == 3 && snapshotSize >= 1000000
                        && compressionWorkers > 1) {
                        YXDBParallelCompressor compressor(file, compressionWorkers);
                        save(compressor.stream(), saveBase, saveOverlays, snapshotSize, false,
                             saveDeletions, serializationWorkers);
                        compressor.finish();
                        written = true;
                    }
                    else
#endif
                    {
                        Compressor    compressor(static_cast<std::ostream &>(file),
                                              compressedSave ? Compressor::Type::LZ4_DEFAULT
                                                                : Compressor::Type::NO_COMPRESS,
                                              compressionLevel);
                        std::ostream *ostreamPtr = compressor.openOutputStream();
                        if (ostreamPtr && *ostreamPtr) {
                            bool overlap = compressedSave && compressionLevel >= 3
                                           && snapshotSize >= 100000 && databaseMaintenanceThreads() > 1;
                            save(*ostreamPtr, saveBase, saveOverlays, snapshotSize, overlap,
                                 saveDeletions);
                            written = static_cast<bool>(*ostreamPtr);
                        }
                    }
                }  // the compressor finalizes the LZ4 frame into `file` here
                file.flush();
                written = written && static_cast<bool>(file);
            }
        }
    }
    catch (...) {
        writeErrorLogged = true;
        diagnostic.reportException("write database file", tempPath);
    }

    if (!written) {
        std::filesystem::remove(tempPath, ec);
        publishCompactedSnapshot(false);
        if (!writeErrorLogged)
            ERRORL("Cannot write database file " + pathToConsoleString(tempPath));
        return false;
    }

    diagnostic.stage = "sync-temp";
    if (!DurableFile::syncFile(tempPath, ec)) {
        std::string     syncError = ec.message();
        std::error_code cleanupError;
        std::filesystem::remove(tempPath, cleanupError);
        publishCompactedSnapshot(false);
        ERRORL("Cannot sync temporary database file " + pathToConsoleString(tempPath) + ": "
               + syncError);
        return false;
    }

    diagnostic.stage = "rotate-backups";
    try {
        // Stage every backup before mutating the existing chain. In particular,
        // backup 1 is a durable hard link (or copy) of the live primary, so the
        // primary stays present until the final atomic replacement below.
        ec.clear();
        bool primaryExists = std::filesystem::exists(filePath, ec);
        if (ec) {
            publishCompactedSnapshot(false);
            ERRORL("Cannot inspect database file " + pathToConsoleString(filePath) + ": "
                   + ec.message());
            return false;
        }
        if (numBackupsOnSave && primaryExists) {
            auto makeBackupFilePath = [this](int index) -> std::filesystem::path {
                auto name = filePath.stem();
                name += "_bak";
                name += std::to_string(index);
                name += filePath.extension();
                return filePath.parent_path() / name;
            };

            struct BackupStage
            {
                std::filesystem::path target;
                std::filesystem::path stage;
                bool                  hasSource;
            };
            std::vector<BackupStage> backupStages;
            backupStages.reserve(numBackupsOnSave);

            auto cleanupBackupStages = [&]() {
                std::error_code cleanupError;
                for (const auto &backup : backupStages)
                    std::filesystem::remove(backup.stage, cleanupError);
            };

            for (int index = 0; index < numBackupsOnSave; ++index) {
                std::filesystem::path source = index == 0 ? filePath : makeBackupFilePath(index);
                std::filesystem::path target = makeBackupFilePath(index + 1);
                std::filesystem::path stage  = target;
                stage += ".tmp";

                ec.clear();
                TargetPreflightResult preflight = prepareBackupTarget(target, ec);
                if (preflight != TargetPreflightResult::Ready) {
                    // A restored B makes the prior stable target discoverable
                    // again, but this attempt must retain every staged file and
                    // fail before T is reused.
                    publishCompactedSnapshot(false);
                    if (preflight == TargetPreflightResult::RestoredRetryRequired)
                        ERRORL("Cannot continue saving: backup file " + pathToConsoleString(target)
                               + " was restored from "
                               + pathToConsoleString(replacementBackupPath(target)));
                    else
                        ERRORL("Cannot prepare backup file " + pathToConsoleString(target)
                               + ": " + ec.message());
                    return false;
                }

                std::filesystem::remove(stage, ec);
                if (ec) {
                    cleanupBackupStages();
                    publishCompactedSnapshot(false);
                    ERRORL("Cannot remove temporary backup file " + pathToConsoleString(stage)
                           + ": " + ec.message());
                    return false;
                }

                ec.clear();
                bool hasSource = std::filesystem::exists(source, ec);
                if (ec) {
                    cleanupBackupStages();
                    publishCompactedSnapshot(false);
                    ERRORL("Cannot inspect backup source file " + pathToConsoleString(source)
                           + ": " + ec.message());
                    return false;
                }

                backupStages.push_back({target, stage, hasSource});
                if (!hasSource)
                    continue;

                ec.clear();
                std::filesystem::create_hard_link(source, stage, ec);
                if (ec) {
                    ec.clear();
                    std::filesystem::copy_file(source,
                                               stage,
                                               std::filesystem::copy_options::overwrite_existing,
                                               ec);
                }
                if (ec || !DurableFile::syncFile(stage, ec)) {
                    cleanupBackupStages();
                    publishCompactedSnapshot(false);
                    ERRORL("Cannot prepare backup file " + pathToConsoleString(stage) + ": "
                           + ec.message());
                    return false;
                }
            }

            for (auto backup = backupStages.rbegin(); backup != backupStages.rend(); ++backup) {
                ec.clear();
                if (backup->hasSource) {
                    const bool targetExists = std::filesystem::exists(backup->target, ec);
                    if (ec)
                        throw std::filesystem::filesystem_error(
                            "Cannot inspect backup file", backup->target, ec);
                    const bool sameFile =
                        targetExists
                        && std::filesystem::equivalent(backup->stage, backup->target, ec);
                    if (ec)
                        throw std::filesystem::filesystem_error(
                            "Cannot compare temporary backup file",
                            backup->stage, backup->target, ec);

                    StagedPublishResult result =
                        {DurableFile::ReplaceOutcome::Published, true, false};
                    if (sameFile) {
                        // Retrying rotation can stage a hard link to the installed backup.
                        result.complete = std::filesystem::remove(backup->stage, ec);
                        if (!result.complete && !ec)
                            ec = std::make_error_code(std::errc::no_such_file_or_directory);
                    }
                    else
                        result = publishStagedFile(backup->stage, backup->target, ec);
                    if (!result.complete) {
                        // Publication may have moved one or more stable names.
                        // Restore B only when D disappeared; otherwise sync D.
                        // Preserve every remaining stage/recovery candidate.
                        if (!result.canonicalValidated) {
                            std::error_code recoveryError;
                            FailedReplacementRecovery recovery =
                                reconcileFailedReplacement(backup->target, recoveryError);
                            if (recovery == FailedReplacementRecovery::BackupRestored)
                                ERRORL("Cannot finish replacing backup file "
                                       + pathToConsoleString(backup->target)
                                       + ": its previous version was restored; new data remains at "
                                       + pathToConsoleString(backup->stage));
                            else if (recovery == FailedReplacementRecovery::Failed)
                                ERRORL("Cannot recover backup file "
                                       + pathToConsoleString(backup->target) + " from "
                                       + pathToConsoleString(replacementBackupPath(backup->target))
                                       + ": " + recoveryError.message());
                        }
                        publishCompactedSnapshot(false);
                        ERRORL((result.outcome == DurableFile::ReplaceOutcome::Published
                                    ? "Cannot finish updating backup file "
                                    : "Cannot replace backup file ")
                               << pathToConsoleString(backup->target) << ": " << ec.message());
                        return false;
                    }
                }
                else {
                    std::filesystem::remove(backup->target, ec);
                    if (ec) {
                        cleanupBackupStages();
                        publishCompactedSnapshot(false);
                        ERRORL("Cannot remove backup file "
                               + pathToConsoleString(backup->target) + ": " + ec.message());
                        return false;
                    }
                }

                if (!DurableFile::syncParentDirectory(backup->target, ec)) {
                    publishCompactedSnapshot(false);
                    ERRORL("Cannot sync the directory containing backup file "
                           + pathToConsoleString(backup->target) + ": " + ec.message());
                    return false;
                }
            }
        }
    }
    catch (const std::exception &) {
        publishCompactedSnapshot(false);
        diagnostic.reportException("update backup files for", filePath);
        return false;
    }

    diagnostic.stage = "publish-primary";
    try {
        // Atomically publish the fully written and synced temporary file. This also
        // replaces an existing primary on Windows when backups are disabled.
        bool hadValidatedPrimary = canonicalFileValidated;
        diagnostic.result = "uncertain";
        StagedPublishResult primaryPublish = publishStagedFile(tempPath, filePath, ec);
        diagnostic.result = primaryPublish.outcome == DurableFile::ReplaceOutcome::Unchanged
                                ? "unchanged"
                                : primaryPublish.outcome == DurableFile::ReplaceOutcome::Published
                                      ? "unconfirmed"
                                      : "uncertain";
        if (primaryPublish.canonicalValidated)
            canonicalFileValidated = true;

        if (!primaryPublish.complete) {
            // If ReplaceFileW reported the 1177 postcondition, the old canonical
            // primary can be discoverable only through B. This instance validated
            // that exact D before publication, so restoring B is safe; T remains as
            // the candidate and the save still reports failure.
            bool validatedExactPrimary = false;
            if (hadValidatedPrimary && !primaryPublish.canonicalValidated
                && primaryPublish.outcome != DurableFile::ReplaceOutcome::Published) {
                std::error_code            recoveryError;
                FailedReplacementRecovery recovery =
                    reconcileFailedReplacement(filePath, recoveryError);
                if (recovery == FailedReplacementRecovery::CanonicalSynced) {
                    if (primaryPublish.outcome == DurableFile::ReplaceOutcome::RecoveryRequired)
                        diagnostic.result = "uncertain";
                    validatedExactPrimary = true;
                }
                else if (recovery == FailedReplacementRecovery::BackupRestored) {
                    diagnostic.result = "restored";
                    validatedExactPrimary = true;
                    ERRORL("Cannot finish replacing database file " + pathToConsoleString(filePath)
                           + ": its previous version was restored; new data remains at "
                           + pathToConsoleString(tempPath));
                }
                else if (recovery == FailedReplacementRecovery::Failed)
                    ERRORL("Cannot recover database file " + pathToConsoleString(filePath)
                           + " from " + pathToConsoleString(replacementBackupPath(filePath))
                           + ": " + recoveryError.message());
            }
            if (!primaryPublish.canonicalValidated)
                canonicalFileValidated = validatedExactPrimary;

            publishCompactedSnapshot(false);
            ERRORL((primaryPublish.outcome == DurableFile::ReplaceOutcome::Published
                        ? "Cannot finish saving database file "
                        : "Cannot replace database file ")
                   << pathToConsoleString(filePath) << ": " << ec.message());
            return false;
        }

        diagnostic.stage = "sync-directory";
        if (!DurableFile::syncParentDirectory(filePath, ec)) {
            publishCompactedSnapshot(false);
            ERRORL("Cannot sync the directory containing database file "
                   + pathToConsoleString(filePath) + ": " + ec.message());
            return false;
        }
    }
    catch (...) {
        publishCompactedSnapshot(false);
        diagnostic.reportException("replace database file", filePath);
        return false;
    }

    publishCompactedSnapshot(true);
    MESSAGEL("DATABASE SAVE DONE");
    diagnostic.succeeded = true;
    return true;
}

size_t YXDBStorage::size() noexcept
{
    std::shared_lock<std::shared_mutex> readerLock(mutex);
    return sizeLocked();
}

std::vector<const YXDBStorage::OverlayMap *> YXDBStorage::overlayViewsLocked() const
{
    std::vector<const OverlayMap *> overlays;
    overlays.reserve(frozenOverlays.size() + 1);
    for (const auto &layer : frozenOverlays)
        overlays.push_back(layer.get());
    overlays.push_back(&overlay);
    return overlays;
}

YXDBStorage::Cursor YXDBStorage::scan(Cursor                                   cursor,
                                      size_t                                   count,
                                      std::vector<std::pair<DBKey, DBRecord>> &out) noexcept
{
    std::shared_lock<std::shared_mutex> readerLock(mutex);

    auto overlays = overlayViewsLocked();

    // Resume right after the last key of the previous batch (O(log n), and
    // insertions/deletions between batches can not shift the scan position)
    MergeIterator it = cursor ? MergeIterator(*base, baseDeletions.get(), overlays,
                                             cursor.lastKey, /*after=*/true)
                              : MergeIterator(*base, baseDeletions.get(), overlays);

    bool  readAny = false;
    DBKey lastKey;
    while (count > 0 && it.valid()) {
        lastKey = DBKey(it.keyView());
        out.emplace_back(lastKey, it.record());
        it.next();
        count--;
        readAny = true;
    }

    if (!it.valid())
        return Cursor {};
    return readAny ? Cursor {lastKey} : cursor;  // count == 0 call: position unchanged
}

void YXDBStorage::scanRange(
    const DBKey                                                    &startKey,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
{
    std::shared_lock<std::shared_mutex> readerLock(mutex);

    auto overlays = overlayViewsLocked();

    for (MergeIterator it(*base, baseDeletions.get(), overlays, startKey, /*after=*/false);
         it.valid();
         it.next()) {
        if (!visit(it.keyView(), it.record()))
            break;
    }
}

void YXDBStorage::scanRange(
    const DBKey                                                   &startKey,
    DBRecordMask                                                   mask,
    const std::function<ScanAction(const DBKeyView &)>             &select,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
{
    scanRange(ScanRange {startKey, std::nullopt, 0}, mask, select, visit);
}

std::vector<DBStorage::ScanRange>
YXDBStorage::partitionScanRange(const DBKey &startKey,
                               const DBKey *endKey,
                               size_t       maxRanges) noexcept
{
    if (endKey && databaseKeyCompare(startKey, *endKey) >= 0)
        return {};
    std::shared_lock<std::shared_mutex> readerLock(mutex);

    DBArena::Iterator bound;
    bound.seekLowerBound(*base, startKey);
    size_t begin = bound.valid() ? bound.index() : base->count();
    size_t end   = base->count();
    if (endKey) {
        bound.seekLowerBound(*base, *endKey);
        end = bound.valid() ? bound.index() : base->count();
    }
    size_t baseWork = end - begin;

    // std::map has no constant-time rank metadata. Count intersecting overlay
    // generations conservatively instead of walking them to produce a plan.
    // Their prefixes and tails remain covered by the owning comparator bounds.
    size_t overlayWork = 0;
    auto countOverlay = [&](const OverlayMap &layer) {
        if (!layer.empty() && databaseKeyCompare(layer.rbegin()->first, startKey) >= 0
            && (!endKey || databaseKeyCompare(layer.begin()->first, *endKey) < 0)) {
            size_t available = std::numeric_limits<size_t>::max() - overlayWork;
            overlayWork += std::min(available, layer.size());
        }
    };
    for (const auto &layer : frozenOverlays)
        countOverlay(*layer);
    countOverlay(overlay);

    // Only the arena provides direct rank seeks. Overlay-only views stay serial
    // rather than paying a complete prescan just to create parallel ranges.
    size_t rangeCount = baseWork ? std::min(std::max(size_t(1), maxRanges), baseWork) : 1;
    std::vector<ScanRange> ranges;
    ranges.reserve(rangeCount);
    DBKey lower(startKey);
    size_t offset = 0;
    for (size_t i = 0; i < rangeCount; i++) {
        size_t nextOffset = offset + baseWork / rangeCount + (i < baseWork % rangeCount);
        std::optional<DBKey> upper;
        if (i + 1 < rangeCount) {
            bound.seekIndex(*base, begin + nextOffset);
            upper = DBKey(bound.keyView());
        }
        else if (endKey)
            upper = *endKey;
        size_t work = nextOffset - offset;
        size_t overlayShare = overlayWork / rangeCount + (i < overlayWork % rangeCount);
        work += std::min(std::numeric_limits<size_t>::max() - work, overlayShare);
        ranges.push_back({lower, upper, work});
        if (upper)
            lower = *upper;
        offset = nextOffset;
    }
    return ranges;
}

void YXDBStorage::scanRange(
    const ScanRange                                               &range,
    DBRecordMask                                                   mask,
    const std::function<ScanAction(const DBKeyView &)>             &select,
    const std::function<bool(const DBKeyView &, const DBRecord &)> &visit) noexcept
{
    if (range.upper && databaseKeyCompare(range.lower, *range.upper) >= 0)
        return;
    std::shared_lock<std::shared_mutex> readerLock(mutex);

    auto overlays = overlayViewsLocked();

    const DBKey *endKey = range.upper ? &*range.upper : nullptr;
    for (MergeIterator it(*base, baseDeletions.get(), overlays, range.lower,
                          /*after=*/false, endKey);
         it.valid();
         it.next()) {
        DBKeyView  key    = it.keyView();
        ScanAction action = select(key);
        if (action == ScanAction::Stop)
            break;
        if (action == ScanAction::Visit) {
            DBRecord record {};
            it.readRecord(record, mask);
            if (!visit(key, record))
                break;
        }
    }
}

size_t YXDBStorage::delBatch(const DBKey *keys, size_t count) noexcept
{
    std::unique_lock<std::shared_mutex> writerLock(mutex);

    bool sorted = base->count() && count > 1;
    for (size_t i = 1; sorted && i < count; i++)
        sorted = databaseKeyCompare(keys[i - 1], keys[i]) <= 0;

    size_t numRemoved = 0;
    if (sorted) {
        // Resolve physical ordinals with one bounded cursor, then apply each
        // chunk in caller order against the current overlay and deletion bits.
        // The writer lock keeps every hint associated with this exact arena.
        constexpr size_t BatchSize        = 1024;
        constexpr size_t MaxCursorAdvance = 8;
        int64_t          arenaIndexes[BatchSize];
        DBArena::Iterator arenaIt;
        arenaIt.seekLowerBound(*base, keys[0]);

        for (size_t offset = 0; offset < count;) {
            const size_t chunkSize = std::min(BatchSize, count - offset);
            for (size_t i = 0; i < chunkSize; i++) {
                const DBKey &key = keys[offset + i];
                int cmp = arenaIt.valid() ? databaseKeyCompare(arenaIt.keyView(), key) : 1;
                for (size_t advanced = 0; cmp < 0 && advanced < MaxCursorAdvance; advanced++) {
                    arenaIt.next();
                    cmp = arenaIt.valid() ? databaseKeyCompare(arenaIt.keyView(), key) : 1;
                }
                if (cmp < 0) {
                    // Sparse sorted batches must not walk large arena gaps.
                    arenaIt.seekLowerBound(*base, key);
                    cmp = arenaIt.valid() ? databaseKeyCompare(arenaIt.keyView(), key) : 1;
                }
                arenaIndexes[i] = cmp == 0 ? (int64_t)arenaIt.index() : -1;
            }
            for (size_t i = 0; i < chunkSize; i++)
                if (delLocked(keys[offset + i], &arenaIndexes[i]))
                    numRemoved++;
            offset += chunkSize;
        }
    }
    else {
        for (size_t i = 0; i < count; i++)
            if (delLocked(keys[i]))
                numRemoved++;
    }

    if (numRemoved) {
        dirty = true;
        mutationGeneration++;
    }
    return numRemoved;
}

void YXDBStorage::setBatch(const std::pair<DBKey, DBRecord> *entries,
                           size_t                            count,
                           DBRecordMask                      mask) noexcept
{
    std::unique_lock<std::shared_mutex> writerLock(mutex);

    const bool overlayOnly = !base->count() && frozenOverlays.empty();
    bool       changed     = false;
    for (size_t i = 0; i < count; i++) {
        const auto &[key, record] = entries[i];
        // A sorted copy into an empty destination grows only this map. Keys
        // beyond its tail cannot exist, so use the constant-time insertion hint.
        if (overlayOnly
            && (overlay.empty() || databaseKeyCompare(key, overlay.rbegin()->first) > 0)) {
            overlay.emplace_hint(overlay.end(),
                                 std::piecewise_construct,
                                 std::forward_as_tuple(key, std::string_view(record.text)),
                                 std::forward_as_tuple(record, false, false));
            logicalSize++;
            changed = true;
        }
        else if (setLocked(key, record, mask))
            changed = true;
    }
    if (changed) {
        dirty = true;
        mutationGeneration++;
    }
}

std::optional<size_t> YXDBStorage::tryPopulateEmptySorted(const SortedRecordProducer &produce)
{
    {
        std::shared_lock<std::shared_mutex> readerLock(mutex);
        if (logicalSize != 0)
            return std::nullopt;
    }

    DBArena              arena;
    DBArenaBuilder       builder(arena);
    std::optional<DBKey> previous;
    std::exception_ptr   error;
    bool                 valid = true;
    size_t               count = 0;
    produce([&](const DBKeyView &key, const DBRecord &record) {
        if (!valid || error)
            return false;
        try {
            if (!admitsSortedSource(key, record, previous)) {
                valid = false;
                return false;
            }
            valid = builder.add(sortedSourceEntry(key, record));
            if (!valid)
                return false;
            previous.emplace(DBKey(key));
            count++;
            return true;
        }
        catch (...) {
            // A producer may call the sink from a noexcept source scan. Report
            // failure there and rethrow only after that scan has unwound.
            error = std::current_exception();
            return false;
        }
    });
    if (error)
        std::rethrow_exception(error);
    if (!valid)
        return std::nullopt;
    if (count == 0)
        return size_t(0);

    builder.finish();
    std::shared_ptr<const DBArena>                 prepared = std::make_shared<DBArena>(std::move(arena));
    std::vector<std::shared_ptr<const OverlayMap>> retiredOverlays;
    OverlayMap                                    retiredActive;
    {
        // Match flush() lock order so a snapshot cannot replace this new base
        // after publication. Concurrent writers may make the fast path decline.
        std::unique_lock<std::mutex>        flushLock(flushMutex);
        std::unique_lock<std::shared_mutex> writerLock(mutex);
        if (logicalSize != 0)
            return std::nullopt;
        base.swap(prepared);
        baseDeletions.reset();
        retiredOverlays.swap(frozenOverlays);
        retiredActive.swap(overlay);
        logicalSize = count;
        dirty       = true;
        mutationGeneration++;
    }
    // Destruction of the replaced arena and logically empty layers happens
    // after releasing the database lock.
    return count;
}

std::optional<size_t> YXDBStorage::tryMergeSorted(const SortedRecordProducer &produce)
{
    return tryMergeSortedImpl(produce, {}, {});
}

std::optional<size_t>
YXDBStorage::tryMergeSorted(const SortedRecordProducer &produce,
                            const SortedRecordConflictResolver &resolve,
                            const SortedMergeOptions &options)
{
    return tryMergeSortedImpl(produce, resolve, options);
}

std::optional<size_t>
YXDBStorage::tryMergeSortedImpl(const SortedRecordProducer &produce,
                                const SortedRecordConflictResolver &resolve,
                                const SortedMergeOptions &options)
{
    const auto sourceCount = options.exactSourceCount;
    const bool borrowSnapshot = options.snapshot == SortedMergeSnapshot::BorrowedReadOnly;
    constexpr size_t MaxDirectMergeTargetEntries = 65536;
    constexpr size_t MaxMergeProbeEntries        = size_t(1) << 23;
    constexpr size_t MergeSourceTargetRatio      = 16;
    constexpr size_t MaxSnapshotOverlayEntries   = 65536;
    constexpr size_t MaxSnapshotOverlayBytes     = size_t(8) << 20;
    constexpr size_t MaxSnapshotDeletionBytes    = size_t(32) << 20;
    constexpr size_t MaxSnapshotLayers           = 8;

    std::shared_ptr<const DBArena> originalBase;
    size_t                         originalSize;
    uint64_t                       originalGeneration;
    size_t                         minSourceEntries = 0;
    {
        std::shared_lock<std::shared_mutex> readerLock(mutex);
        // A known complete stream can establish admission without a probe.
        // Unknown streams retain the same bounded source/target policy.
        if (logicalSize > MaxDirectMergeTargetEntries) {
            const size_t requiredSourceEntries =
                logicalSize / MergeSourceTargetRatio + (logicalSize % MergeSourceTargetRatio != 0);
            if (sourceCount) {
                if (*sourceCount < requiredSourceEntries)
                    return std::nullopt;
            }
            else {
                minSourceEntries = requiredSourceEntries;
                if (minSourceEntries > MaxMergeProbeEntries)
                    return std::nullopt;
            }
        }
        if (frozenOverlays.size() > MaxSnapshotLayers
            || (!borrowSnapshot
                && (overlay.size() > MaxSnapshotOverlayEntries
                    || (baseDeletions
                        && baseDeletions->words.size() > MaxSnapshotDeletionBytes / sizeof(uint64_t)))))
            return std::nullopt;
        originalBase       = base;
        originalSize       = logicalSize;
        originalGeneration = mutationGeneration;
    }

    if (minSourceEntries) {
        size_t               observed = 0;
        std::optional<DBKey> previous;
        std::exception_ptr   error;
        bool                 valid = true;
        produce([&](const DBKeyView &key, const DBRecord &record) {
            if (!valid || error || observed >= minSourceEntries)
                return false;
            try {
                if (!admitsSortedSource(key, record, previous)) {
                    valid = false;
                    return false;
                }
                previous.emplace(DBKey(key));
                return ++observed < minSourceEntries;
            }
            catch (...) {
                error = std::current_exception();
                return false;
            }
        });
        if (error)
            std::rethrow_exception(error);
        if (!valid || observed < minSourceEntries)
            return std::nullopt;
    }

    std::shared_lock<std::shared_mutex>             borrowedLock;
    std::vector<std::shared_ptr<const OverlayMap>> overlaySnapshots;
    std::vector<const OverlayMap *>                overlayViews;
    std::shared_ptr<ArenaDeletions>                deletionSnapshot;
    OverlayMap                                     activeSnapshot;
    const OverlayMap                              *activeView = &activeSnapshot;
    {
        std::shared_lock<std::shared_mutex> readerLock(mutex);
        if (base != originalBase || logicalSize != originalSize
            || mutationGeneration != originalGeneration)
            return std::nullopt;

        overlaySnapshots = frozenOverlays;
        if (borrowSnapshot) {
            // Keep active records in place. Writers wait until construction ends.
            deletionSnapshot = baseDeletions;
            activeView = &overlay;
            borrowedLock = std::move(readerLock);
        }
        else {
            // Reentrant producers require bounded owning copies of mutable data.
            size_t activeBytes = 0;
            for (const auto &[key, value] : overlay) {
                size_t entryBytes = overlayEntryBytes(key);
                size_t available = MaxSnapshotOverlayBytes - activeBytes;
                if (entryBytes >= available || value.textSize >= available - entryBytes)
                    return std::nullopt;
                activeBytes += entryBytes + value.textSize + 1;
            }
            if (baseDeletions)
                deletionSnapshot = std::make_shared<ArenaDeletions>(*baseDeletions);
            for (const auto &[key, value] : overlay)
                activeSnapshot.emplace_hint(activeSnapshot.end(),
                                            std::piecewise_construct,
                                            std::forward_as_tuple(static_cast<DBKey>(key), value.text(key)),
                                            std::forward_as_tuple(value, value.inBase));
        }
    }
    overlayViews.reserve(overlaySnapshots.size() + 1);
    for (const auto &layer : overlaySnapshots)
        overlayViews.push_back(layer.get());
    if (!activeView->empty())
        overlayViews.push_back(activeView);

    std::shared_ptr<const DBArena>  prepared;
    std::shared_ptr<ArenaDeletions> preparedDeletions;
    size_t                          inserted       = 0;
    size_t                          changedRecords = 0;
    size_t                          writeCount     = 0;
    bool                            retainLayers   = false;
    enum class RangeAttempt { Shared, Rebuild, Invalid };
    if (!resolve && originalBase->canJoin()) {
        const RangeAttempt attempt = [&]() {
            constexpr size_t MaxCursorAdvance = 8;
            const uint64_t   maxPhysical = std::min<uint64_t>(std::numeric_limits<size_t>::max(),
                                                            std::numeric_limits<int64_t>::max());
            DBArena          incoming;
            std::optional<DBArenaBuilder>           incomingBuilder;
            std::optional<MergeIterator>            visible;
            std::optional<DBArena::Iterator>        physical;
            std::vector<OverlayMap::const_iterator> layerCursors;
            std::vector<DBArena::Range>             ranges;
            std::optional<DBKey>                    previous;
            std::exception_ptr                      error;
            RangeAttempt                            state    = RangeAttempt::Shared;
            size_t                                  added    = 0;
            size_t                                  observedSourceEntries = 0;
            uint64_t                                retained = 0;
            ranges.reserve(DBArena::MaxLeaves);

            auto addRange = [&](const std::shared_ptr<const DBArena> &owner,
                                uint64_t                              begin,
                                uint64_t                              end) {
                if (begin == end)
                    return true;
                if (!ranges.empty() && ranges.back().owner == owner && ranges.back().end == begin)
                    ranges.back().end = end;
                else {
                    if (ranges.size() == DBArena::MaxLeaves)
                        return false;
                    ranges.push_back(DBArena::Range {owner, begin, end});
                }
                return true;
            };
            produce([&](const DBKeyView &key, const DBRecord &record) {
                if (state != RangeAttempt::Shared || error)
                    return false;
                try {
                    if (!admitsSortedSource(key, record, previous)
                        || (sourceCount && observedSourceEntries >= *sourceCount)) {
                        state = RangeAttempt::Invalid;
                        return false;
                    }
                    if (sourceCount)
                        observedSourceEntries++;
                    previous.emplace(DBKey(key));
                    if (!visible)
                        visible.emplace(*originalBase,
                                        deletionSnapshot.get(),
                                        overlayViews,
                                        *previous,
                                        false);
                    int cmp = visible->valid() ? databaseKeyCompare(visible->keyView(), key) : 1;
                    // A source can contain only the target's first/last conflicts
                    // around a large missing middle block. Seek across that gap.
                    for (size_t advanced = 0; cmp < 0 && advanced < MaxCursorAdvance; advanced++) {
                        visible->next();
                        cmp = visible->valid() ? databaseKeyCompare(visible->keyView(), key) : 1;
                    }
                    if (cmp < 0) {
                        visible.emplace(*originalBase,
                                        deletionSnapshot.get(),
                                        overlayViews,
                                        *previous,
                                        false);
                        cmp = visible->valid() ? databaseKeyCompare(visible->keyView(), key) : 1;
                    }
                    if (cmp == 0)
                        return true;

                    // Resolve physical absence only for new visible keys.
                    // Long conflict stretches do not decode the arena twice.
                    if (!physical) {
                        physical.emplace();
                        physical->seekLowerBound(*originalBase, *previous);
                        layerCursors.reserve(overlayViews.size());
                        for (const OverlayMap *layer : overlayViews)
                            layerCursors.push_back(layer->lower_bound(*previous));
                    }
                    int physicalCmp =
                        physical->valid() ? databaseKeyCompare(physical->keyView(), key) : 1;
                    for (size_t advanced = 0; physicalCmp < 0 && advanced < MaxCursorAdvance;
                         advanced++) {
                        physical->next();
                        physicalCmp =
                            physical->valid() ? databaseKeyCompare(physical->keyView(), key) : 1;
                    }
                    if (physicalCmp < 0) {
                        physical->seekLowerBound(*originalBase, *previous);
                        physicalCmp =
                            physical->valid() ? databaseKeyCompare(physical->keyView(), key) : 1;
                    }
                    if (physicalCmp == 0) {
                        state = RangeAttempt::Rebuild;
                        return false;
                    }
                    for (size_t i = 0; i < layerCursors.size(); i++) {
                        const OverlayMap &layer  = *overlayViews[i];
                        auto             &cursor = layerCursors[i];
                        for (size_t advanced = 0;
                             cursor != layer.end() && databaseKeyCompare(cursor->first, key) < 0
                             && advanced < MaxCursorAdvance;
                             advanced++)
                            ++cursor;
                        if (cursor != layer.end() && databaseKeyCompare(cursor->first, key) < 0)
                            cursor = layer.lower_bound(*previous);
                        if (cursor != layer.end() && databaseKeyCompare(cursor->first, key) == 0) {
                            state = RangeAttempt::Rebuild;
                            return false;
                        }
                    }
                    if (added == std::numeric_limits<size_t>::max() - originalSize
                        || added >= maxPhysical - originalBase->count()) {
                        state = RangeAttempt::Invalid;
                        return false;
                    }
                    const uint64_t boundary =
                        physical->valid() ? physical->index() : originalBase->count();
                    if (!addRange(originalBase, retained, boundary)
                        || !addRange(nullptr, added, added + 1)
                        || (boundary < originalBase->count()
                            && ranges.size() == DBArena::MaxLeaves)) {
                        state = RangeAttempt::Rebuild;
                        return false;
                    }
                    retained = boundary;
                    if (!incomingBuilder) {
                        incomingBuilder.emplace(incoming);
                        incomingBuilder->reserve(
                            std::min(originalSize, MaxDirectMergeTargetEntries));
                    }
                    if (!incomingBuilder->add(sortedSourceEntry(key, record))) {
                        state = RangeAttempt::Invalid;
                        return false;
                    }
                    added++;
                    return true;
                }
                catch (...) {
                    error = std::current_exception();
                    return false;
                }
            });
            if (error)
                std::rethrow_exception(error);
            if (state != RangeAttempt::Shared)
                return state;
            if (sourceCount && observedSourceEntries != *sourceCount)
                return RangeAttempt::Invalid;
            if (!added)
                return RangeAttempt::Shared;
            if (!addRange(originalBase, retained, originalBase->count()))
                return RangeAttempt::Rebuild;
            incomingBuilder->finish();
            auto incomingOwner = std::make_shared<DBArena>(std::move(incoming));
            for (DBArena::Range &range : ranges)
                if (!range.owner)
                    range.owner = incomingOwner;
            auto candidate = DBArena::composeRanges(ranges);
            if (!candidate)
                return RangeAttempt::Rebuild;

            std::shared_ptr<ArenaDeletions> deletions;
            if (deletionSnapshot) {
                deletions        = std::make_shared<ArenaDeletions>();
                deletions->count = deletionSnapshot->count;
                deletions->words.resize(candidate->count() / 64 + (candidate->count() % 64 != 0));
                uint64_t output = 0;
                for (const DBArena::Range &range : ranges) {
                    if (range.owner == originalBase) {
                        uint64_t destination = output;
                        for (uint64_t source = range.begin; source < range.end;) {
                            const size_t bits =
                                static_cast<size_t>(std::min<uint64_t>(64, range.end - source));
                            const size_t sourceWord = source / 64, sourceShift = source % 64;
                            uint64_t     word = deletionSnapshot->words[sourceWord] >> sourceShift;
                            if (sourceShift && sourceWord + 1 < deletionSnapshot->words.size())
                                word |= deletionSnapshot->words[sourceWord + 1]
                                        << (64 - sourceShift);
                            if (bits < 64)
                                word &= (uint64_t(1) << bits) - 1;
                            const size_t destinationWord  = destination / 64;
                            const size_t destinationShift = destination % 64;
                            deletions->words[destinationWord] |= word << destinationShift;
                            if (destinationShift && bits > 64 - destinationShift)
                                deletions->words[destinationWord + 1] |=
                                    word >> (64 - destinationShift);
                            source += bits;
                            destination += bits;
                        }
                    }
                    output += range.end - range.begin;
                }
            }
            prepared          = std::move(candidate);
            preparedDeletions = std::move(deletions);
            inserted          = added;
            changedRecords    = added;
            writeCount        = added;
            return RangeAttempt::Shared;
        }();
        if (attempt == RangeAttempt::Invalid)
            return std::nullopt;
        retainLayers = attempt == RangeAttempt::Shared;
        if (!retainLayers) {
            // The producer has unwound and the inserted-only arena is released
            // before an ordinary rebuild replays the source from its beginning.
            std::shared_lock<std::shared_mutex> readerLock(mutex, std::defer_lock);
            if (!borrowedLock.owns_lock())
                readerLock.lock();
            if (base != originalBase || logicalSize != originalSize
                || mutationGeneration != originalGeneration)
                return std::nullopt;
        }
    }

    if (!retainLayers) {
        DBArena                       arena;
        std::optional<DBArenaBuilder> builder;
        std::optional<MergeIterator>  target;
        std::optional<DBKey>          firstIncoming, previous;
        std::exception_ptr            error;
        bool                          valid           = true;
        size_t                        consumedTargets = 0;
        size_t                        observedSourceEntries = 0;
        auto                          append = [&](const DBKeyView &key, const DBRecord &record) {
            if (record.text.size() > std::numeric_limits<uint32_t>::max())
                return false;
            return builder->add(sortedSourceEntry(key, record));
        };
        auto appendTarget = [&]() {
            if (builder) {
                auto entry = target->entryView();
                if (!entry || !builder->add(*entry))
                    return false;
            }
            target->next();
            consumedTargets++;
            return true;
        };
        auto startBuilder = [&]() {
            builder.emplace(arena);
            builder->reserve(originalSize);
            // Unchanged conflicts never construct a replacement. Preserve the
            // skipped prefix and targets consumed before the first actual change.
            MergeIterator prefix(*originalBase, deletionSnapshot.get(), overlayViews);
            while (prefix.valid() && databaseKeyCompare(prefix.keyView(), *firstIncoming) < 0) {
                auto entry = prefix.entryView();
                if (!entry || !builder->add(*entry))
                    return false;
                prefix.next();
            }
            for (size_t i = 0; i < consumedTargets; i++) {
                auto entry = prefix.entryView();
                if (!entry || !builder->add(*entry))
                    return false;
                prefix.next();
            }
            return true;
        };
        produce([&](const DBKeyView &key, const DBRecord &record) {
            if (!valid || error)
                return false;
            try {
                if (!admitsSortedSource(key, record, previous)
                    || (sourceCount && observedSourceEntries >= *sourceCount)) {
                    valid = false;
                    return false;
                }
                if (sourceCount)
                    observedSourceEntries++;
                if (!target) {
                    firstIncoming.emplace(DBKey(key));
                    target.emplace(*originalBase,
                                   deletionSnapshot.get(),
                                   overlayViews,
                                   *firstIncoming,
                                   false);
                }
                int cmp = target->valid() ? databaseKeyCompare(target->keyView(), key) : 1;
                while (cmp < 0) {
                    if (!appendTarget()) {
                        valid = false;
                        return false;
                    }
                    cmp = target->valid() ? databaseKeyCompare(target->keyView(), key) : 1;
                }
                if (cmp == 0) {
                    if (resolve) {
                        const DBRecord &existing = target->record();
                        DBRecord requested = existing;
                        std::optional<DBRecord> repairedSource;
                        const DBLabel sourceLabel = normalizedRecordLabel(
                            record.label, record.value, record.depthbound, record.text.size());
                        if ((int8_t)sourceLabel != (int8_t)record.label) {
                            repairedSource = record;
                            repairedSource->label = sourceLabel;
                        }
                        const bool overwrite =
                            resolve(repairedSource ? *repairedSource : record, requested);
                        writeCount += overwrite;
                        DBRecord updated = existing;
                        updated.update(requested, overwrite ? RECORD_MASK_ALL : RECORD_MASK_TEXT);
                        // DBLabel compares case-insensitively; publication must
                        // preserve the exact label byte as well as every payload.
                        const bool changed =
                            (int8_t)updated.label != (int8_t)existing.label
                            || updated.value != existing.value
                            || updated.depthbound != existing.depthbound
                            || updated.text != existing.text;
                        if (changed) {
                            valid = (builder || startBuilder())
                                    && append(target->keyView(), updated);
                            if (valid) {
                                target->next();
                                consumedTargets++;
                                changedRecords++;
                            }
                        }
                        else
                            valid = appendTarget();
                    }
                    else
                        valid = appendTarget();
                }
                else {
                    if (inserted == std::numeric_limits<size_t>::max() - originalSize) {
                        valid = false;
                        return false;
                    }
                    valid = (builder || startBuilder()) && append(key, record);
                    inserted += valid;
                    changedRecords += valid;
                    writeCount += valid;
                }
                if (!valid)
                    return false;
                previous.emplace(DBKey(key));
                return true;
            }
            catch (...) {
                // Sink failures must unwind through noexcept source scans first.
                error = std::current_exception();
                return false;
            }
        });
        if (error)
            std::rethrow_exception(error);
        if (!valid || (sourceCount && observedSourceEntries != *sourceCount))
            return std::nullopt;

        if (changedRecords) {
            while (target->valid())
                if (!appendTarget())
                    return std::nullopt;
            builder->finish();
            prepared = std::make_shared<DBArena>(std::move(arena));
        }
    }
    // Traversal objects above have unwound. End every mutable borrow before
    // taking flushMutex: a waiting flush may already hold it for a writer lock.
    overlayViews.clear();
    activeView = nullptr;
    if (borrowedLock.owns_lock()) {
        deletionSnapshot.reset();
        borrowedLock.unlock();
#if defined(RAPFI_YXDB_TEST_HOOKS)
        auto hook = std::move(MergePublicationHook);
        if (hook)
            hook();
#endif
    }
    std::vector<std::shared_ptr<const OverlayMap>> retiredOverlays;
    OverlayMap                                     retiredActive;
    std::shared_ptr<ArenaDeletions>                retiredDeletions;
    {
        // Match flush() lock order and reject every intervening mutation or
        // physical layer publication before replacing the owned snapshot.
        std::unique_lock<std::mutex>        flushLock(flushMutex);
        std::unique_lock<std::shared_mutex> writerLock(mutex);
        if (base != originalBase || logicalSize != originalSize
            || mutationGeneration != originalGeneration)
            return std::nullopt;
        if (changedRecords) {
            base.swap(prepared);
            retiredDeletions.swap(baseDeletions);
            if (!retainLayers) {
                retiredOverlays.swap(frozenOverlays);
                retiredActive.swap(overlay);
            }
            else
                baseDeletions.swap(preparedDeletions);
            logicalSize = originalSize + inserted;
            dirty       = true;
            mutationGeneration++;
        }
    }
    // Replaced owners are released after both publication locks.
    return writeCount;
}

std::shared_ptr<const DBArena>
YXDBStorage::buildMergedArena(const DBArena                         &base,
                              const std::vector<const OverlayMap *> &overlays,
                              size_t                                 expectedSize,
                              const ArenaDeletions                  *deletions)
{
    DBArena        merged;
    DBArenaBuilder builder(merged);
    builder.reserve(expectedSize);

    for (MergeIterator it(base, deletions, overlays); it.valid(); it.next()) {
        auto entry = it.entryView();
        // An overlay text larger than uint32_t cannot enter the arena without
        // truncation, and already exceeds the much smaller YXDB body limit.
        if (!entry)
            rejectOversizedText(it.keyView(), it.textSize());
        const DBKeyView key = entry->keyView();
        // Bound the builder's fixed key buffers before copying any stone bytes.
        if (key.numStones() > MAX_MOVES)
            rejectSaveEntry(key, "stone count exceeds the supported capacity");

        // A merged snapshot is already unique and ordered. Neither a rejected
        // key nor the builder's import-only deduplication may discard a record.
        const size_t previousCount = merged.count();
        if (!builder.add(*entry) || merged.count() != previousCount + 1)
            rejectSaveEntry(key, "the stored position cannot be preserved");
    }
    builder.finish();

    return std::make_shared<DBArena>(std::move(merged));
}

void YXDBStorage::load(std::istream &is, bool ignoreCorrupted)
{
    // Explicit frame checks remain necessary: a truncated LZ4 stream can end
    // before its checksum without the decompressor reporting a failure.
    auto throwTruncated = [this](size_t recordIdx) {
        throw DBStorageCorruptedRecordError(pathToConsoleString(filePath),
                                            "truncated stream at record index "
                                                + std::to_string(recordIdx));
    };
    auto invalidKey = [&](WireKeyError error, uint32_t recordIdx) {
        throw DBStorageCorruptedRecordError(
            pathToConsoleString(filePath),
            std::string(wireKeyErrorMessage(error)) + " at index " + std::to_string(recordIdx));
    };
    auto invalidDeclaration = [&](uint32_t recordIdx) {
        throw DBStorageCorruptedRecordError(
            pathToConsoleString(filePath),
            "with invalid, unsupported or misplaced format declaration at index "
                + std::to_string(recordIdx));
    };

    StreamReader reader(is);
    if (!reader.need(sizeof(uint32_t))) {
        if (ignoreCorrupted)
            return;
        throwTruncated(0);
    }
    const uint32_t numRecords = Binary::readU32(reader.ptr());
    reader.advance(sizeof(uint32_t));
    bool v2 = false, isUTF8 = false;

    // Decode into logical keys before testing order or deduplicating codecs.
    DBArena        newBase;
    DBArenaBuilder builder(newBase);
    builder.reserve(std::min<size_t>(numRecords, size_t(1) << 24));
    LoadSpool spool;
    bool      sortedInput = true;
    auto sinkEntry = [&](const DBArenaEntry &entry) {
        if (sortedInput) {
            if (builder.add(entry))
                return;
            sortedInput = false;
            builder.finish();
            spool.appendFromArena(newBase);
            newBase = DBArena();
        }
        spool.append(entry);
    };

    static_assert(std::is_standard_layout_v<StonePos>
                      && std::is_trivially_copyable_v<StonePos>
                      && sizeof(StonePos) == 2 && alignof(StonePos) == 1
                      && offsetof(StonePos, x) == 0 && offsetof(StonePos, y) == 1,
                  "YXDB stone bytes must match the StonePos representation");
    StonePos stonesBuffer[MAX_MOVES + 1];

    auto checkDeclaration = [&](const ParsedWireRecord &parsed, const uint8_t *keyBytes,
                                uint16_t keySize, const uint8_t *body, uint16_t bodySize,
                                uint32_t recordIdx, bool first) {
        if (!parsed.declaration.present)
            return;
        if (!first || !isMetadataKey(keyBytes, keySize) || !parsed.declaration.valid
            || bodySize < 5
            || !std::all_of(body, body + 5, [](uint8_t byte) { return byte == 0; }))
            invalidDeclaration(recordIdx);
        v2 = true;
    };
    auto consume = [&](const ParsedWireRecord &parsed, const uint8_t *stones,
                       const uint8_t *recordBytes, uint16_t numRecordBytes) {
        if (parsed.metadata) {
            if (parsed.utf8)
                isUTF8 = true;
            return;
        }
        const ParsedWireKey &key = parsed.key;
        DBArenaEntry entry {key.rule, key.boardWidth, key.boardHeight, key.sideToMove,
                            key.numBlackStones, key.numWhiteStones,
                            reinterpret_cast<const StonePos *>(stones),
                            parsed.label, parsed.value, parsed.depthbound, nullptr, 0};
        std::string convertedText;
        if (numRecordBytes > 5) {
            if (isUTF8) {
                entry.text = reinterpret_cast<const char *>(recordBytes + 5);
                entry.textLen = numRecordBytes - 5;
            }
            else {
                convertedText = LegacyFileCPToUTF8(
                    std::string {reinterpret_cast<const char *>(recordBytes + 5),
                                 static_cast<size_t>(numRecordBytes - 5)},
                    DatabaseCfg.legacyFileCodePage);
                entry.text = convertedText.data();
                entry.textLen = (uint32_t)convertedText.size();
            }
        }
        if ((int8_t)entry.label == (int8_t)LABEL_NULL) {
            const DBLabel label =
                normalizedRecordLabel(entry.label, entry.value, entry.depthbound, entry.textLen);
            if ((int8_t)label != (int8_t)entry.label) {
                entry.label = label;
                pendingLoadRepair = true;
            }
        }
        sinkEntry(entry);
    };

    auto readOne = [&](uint32_t recordIdx, bool first) {
        if (!reader.need(sizeof(uint16_t))) {
            if (ignoreCorrupted)
                return false;
            throwTruncated(recordIdx);
        }
        const uint16_t numKeyBytes = Binary::readU16(reader.ptr());
        reader.advance(sizeof(uint16_t));
        if (!reader.need(numKeyBytes)) {
            if (ignoreCorrupted)
                return false;
            throwTruncated(recordIdx);
        }
        ParsedWireRecord parsed;
        parsed.key = parseWireKey(reader.ptr(), numKeyBytes, v2);
        if (numKeyBytes && parsed.key.error != WireKeyError::None
            && (!ignoreCorrupted || isUnsupportedWireKey(parsed.key.error)))
            invalidKey(parsed.key.error, recordIdx);
        // A zero-key frame may declare mandatory semantics. Never recover a
        // truncated declaration as an empty/partial database under permissive load.
        const bool metadataKey = isMetadataKey(reader.ptr(), numKeyBytes);
        const size_t bodyOffset = size_t(numKeyBytes) + sizeof(uint16_t);
        if (!reader.need(bodyOffset)) {
            if (!ignoreCorrupted || metadataKey)
                throwTruncated(recordIdx);
            return false;
        }
        const uint16_t numRecordBytes = Binary::readU16(reader.ptr() + numKeyBytes);
        const size_t entryBytes = bodyOffset + numRecordBytes;
        if (!reader.need(entryBytes)) {
            if (!ignoreCorrupted || metadataKey)
                throwTruncated(recordIdx);
            return false;
        }
        if (parsed.key.error == WireKeyError::None) {
            const uint8_t *keyBytes = reader.ptr();
            const uint8_t *recordBytes = keyBytes + bodyOffset;
            parseWireRecord(parsed, recordBytes, numRecordBytes, v2);
            checkDeclaration(parsed, keyBytes, numKeyBytes, recordBytes,
                             numRecordBytes, recordIdx, first);
            const uint8_t *stones = keyBytes + parsed.key.stonesOffset;
            if (!parsed.metadata && parsed.key.sawPass) {
                compactWirePass(parsed.key, keyBytes, reinterpret_cast<uint8_t *>(stonesBuffer));
                stones = reinterpret_cast<const uint8_t *>(stonesBuffer);
            }
            consume(parsed, stones, recordBytes, numRecordBytes);
        }
        else if (!ignoreCorrupted)
            invalidKey(parsed.key.error, recordIdx);
        reader.advance(entryBytes);
        return true;
    };

    // The first complete frame fixes the format before any stream/parser worker
    // starts. It is consumed exactly once, including ordinary legacy data.
    uint32_t firstRecord = 0;
    if (numRecords)
        firstRecord = readOne(0, true) ? 1 : numRecords;
    const size_t workerBudget = databaseMaintenanceThreads();
    if (firstRecord < numRecords && numRecords >= 1000000 && workerBudget > 1)
        reader.enablePrefetch();

#if RAPFI_YXDB_PARALLEL_IO
    if (firstRecord < numRecords && numRecords >= 1000000 && workerBudget >= 3) {
        const size_t parserWorkers = std::min(size_t(1), workerBudget - 2);
        LoadPipeline pipeline(reader, numRecords, firstRecord, v2, parserWorkers);
        for (;;) {
            auto &slot = pipeline.next();
            for (size_t i = 0; i < slot.count; i++) {
                if (slot.parseError && i == slot.parsedCount)
                    std::rethrow_exception(slot.parseError);
                const auto &record = slot.records[i];
                const auto &parsed = record.parsed;
                const uint32_t recordIdx = slot.firstRecord + (uint32_t)i;
                const uint8_t *keyBytes = slot.raw.get() + record.rawOffset;
                if (record.keyComplete && parsed.key.error != WireKeyError::None
                    && !(parsed.key.error == WireKeyError::Empty && !record.bodyComplete)) {
                    if (!ignoreCorrupted || isUnsupportedWireKey(parsed.key.error))
                        invalidKey(parsed.key.error, recordIdx);
                    if (record.bodyComplete)
                        continue;
                }
                if (!record.bodyComplete) {
                    if (slot.readError)
                        std::rethrow_exception(slot.readError);
                    if (!ignoreCorrupted
                        || (record.keyComplete && isMetadataKey(keyBytes, record.keyBytes)))
                        throwTruncated(recordIdx);
                    continue;
                }
                const uint8_t *body = keyBytes + record.keyBytes + 2;
                checkDeclaration(parsed, keyBytes, record.keyBytes, body,
                                 record.recordBytes, recordIdx, false);
                const uint8_t *stones = nullptr;
                if (!parsed.metadata)
                    stones = parsed.key.sawPass ? slot.passes.get() + record.passOffset
                                               : keyBytes + parsed.key.stonesOffset;
                consume(parsed, stones, body, record.recordBytes);
            }
            if (slot.parseError)
                std::rethrow_exception(slot.parseError);
            if (slot.finishError)
                std::rethrow_exception(slot.finishError);
            const bool end = slot.end;
            pipeline.release(slot);
            if (end)
                break;
        }
    }
    else
#endif
        for (uint32_t recordIdx = firstRecord; recordIdx < numRecords; recordIdx++)
            if (!readOne(recordIdx, false))
                break;

    reader.finish();
    if (sortedInput)
        builder.finish();
    else {
        spool.sortEntries();
        DBArenaBuilder rebuilder(newBase);
        rebuilder.reserve(spool.count());
        spool.forEach([&](const DBArenaEntry &entry) { rebuilder.add(entry); });
        rebuilder.finish();
    }
    base = std::make_shared<DBArena>(std::move(newBase));
    baseDeletions.reset();
    logicalSize = base->count();
    mutationGeneration++;
}

void YXDBStorage::save(std::ostream                         &os,
                       const DBArena                       &base,
                       const std::vector<const OverlayMap *> &overlays,
                       size_t                                snapshotSize,
                       bool                                  overlap,
                       const ArenaDeletions                 *deletions,
                       [[maybe_unused]] size_t               workerCount)
{
    const uint32_t headerRecordCount = YXDBFormat::checkedHeaderRecordCount(
        compressedSave ? YXDBFormat::Container::LZ4Frame : YXDBFormat::Container::Raw, snapshotSize);
    // Each finite iterator visits materialized size_t-bounded records once.
    static_assert(sizeof(size_t) <= sizeof(uint64_t), "YXDB record counts require uint64_t");
    uint64_t actualCount = 0;
    auto writeCurrentEntry = [](auto &buffer, const MergeIterator &it) {
        auto entry = it.entryView();
        // entryView refuses only an overlay text length beyond uint32_t.
        if (!entry)
            rejectOversizedText(it.keyView(), it.textSize());
        validateSaveEntry(*entry);
        writeEntry(buffer, *entry);
    };
#if RAPFI_YXDB_PARALLEL_IO
    const size_t workers = base.count() >= 1000000
                               ? std::min(std::max(size_t(1), workerCount), size_t(4))
                               : 1;
    DBArena::Iterator bound;
    std::unique_ptr<BS::thread_pool> pool;
    if (workers > 1)
        pool = std::make_unique<BS::thread_pool>(static_cast<BS::concurrency_t>(workers));
    SaveBuffer out(os, 4 << 20, overlap && !pool);
#else
    SaveBuffer out(os, 4 << 20, overlap);
#endif

    writeU32LE(out, headerRecordCount);

    {
        const std::string_view metadata = V2Metadata;
        const uint8_t metaKeyData[3] = {0};
        const uint8_t metaRecordData[5] = {0};
        writeU16LE(out, sizeof(metaKeyData));
        out.write(metaKeyData, sizeof(metaKeyData));
        writeU16LE(out, uint16_t(sizeof(metaRecordData) + metadata.size()));
        out.write(metaRecordData, sizeof(metaRecordData));
        out.write(metadata.data(), metadata.size());
    }

#if RAPFI_YXDB_PARALLEL_IO
    if (pool) {
        // Worker chunks already batch complete records. Finish the metadata
        // prefix before feeding their ordered bytes directly to the stream.
        out.finish();
        struct Slot
        {
            std::optional<DBKey>       lower, upper;
            std::future<void>          pending;
            std::unique_ptr<uint8_t[]> bytes;
            size_t                     count = 0;
            uint64_t                   numRecords = 0;
            bool                       finished = false;
        };
        struct State
        {
            BS::thread_pool        &pool;
            std::vector<Slot>       slots;
            std::mutex              mutex;
            std::condition_variable ready, space;
            bool                    cancelled = false;
            std::exception_ptr      error;

            State(BS::thread_pool &pool, size_t count) : pool(pool), slots(count) {}
            ~State()
            {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    cancelled = true;
                }
                ready.notify_all();
                space.notify_all();
                // Every worker releases its snapshot views before state or
                // the enclosing save's immutable inputs can be destroyed.
                pool.wait();
            }
            void fail()
            {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!error)
                        error = std::current_exception();
                    cancelled = true;
                }
                ready.notify_all();
                space.notify_all();
            }
        } state(*pool, workers);
        struct Cancelled {};
        struct WorkerBuffer
        {
            State                      &state;
            Slot                       &slot;
            std::unique_ptr<uint8_t[]>   bytes;
            size_t                      used = 0;

            uint8_t *reserve(size_t count)
            {
                constexpr size_t Capacity = 1 << 20;
                if (count > Capacity)
                    return nullptr;
                if (count > Capacity - used)
                    flush();
                if (!bytes)
                    bytes.reset(new uint8_t[Capacity]);
                uint8_t *data = bytes.get() + used;
                used += count;
                return data;
            }
            void write(const void *data, size_t count)
            {
                // writeEntry's largest field is the bounded uint16 text body.
                constexpr size_t Capacity = 1 << 20;
                if (count > Capacity - used)
                    flush();
                if (!bytes)
                    bytes.reset(new uint8_t[Capacity]);
                std::memcpy(bytes.get() + used, data, count);
                used += count;
            }
            void flush()
            {
                if (!used)
                    return;
                std::unique_lock<std::mutex> lock(state.mutex);
                state.space.wait(lock, [&] { return state.cancelled || !slot.bytes; });
                if (state.cancelled)
                    throw Cancelled {};
                slot.bytes = std::move(bytes);
                slot.count = used;
                used = 0;
                lock.unlock();
                state.ready.notify_one();
            }
        };
        // Admit only one small range per worker. Reusing slots after ordered
        // consumption keeps later producers close to the active output range.
        constexpr size_t RangeEntries = 16384;
        const size_t numJobs = (base.count() - 1) / RangeEntries + 1;
        size_t nextIndex = 0;
        auto submit = [&](Slot &slot) {
            slot.lower.reset();
            if (nextIndex) {
                bound.seekIndex(base, nextIndex);
                slot.lower.emplace(bound.keyView());
            }
            nextIndex += std::min(RangeEntries, base.count() - nextIndex);
            slot.upper.reset();
            if (nextIndex < base.count()) {
                bound.seekIndex(base, nextIndex);
                slot.upper.emplace(bound.keyView());
            }
            slot.finished = false;
            slot.numRecords = 0;
            slot.pending = pool->submit_task([&, job = &slot] {
                try {
                    WorkerBuffer buffer {state, *job, nullptr, 0};
                    const DBKey *upper = job->upper ? &*job->upper : nullptr;
                    auto it = job->lower
                                  ? MergeIterator(base, deletions, overlays, *job->lower,
                                                  /*after=*/false, upper)
                                  : MergeIterator(base, deletions, overlays, upper);
                    uint64_t numRecords = 0;
                    for (; it.valid(); it.next()) {
                        writeCurrentEntry(buffer, it);
                        numRecords++;
                    }
                    buffer.flush();
                    {
                        std::lock_guard<std::mutex> lock(state.mutex);
                        job->numRecords = numRecords;
                        job->finished = true;
                    }
                    state.ready.notify_one();
                }
                catch (...) {
                    state.fail();
                }
            });
        };
        for (size_t i = 0; i < std::min(workers, numJobs); i++)
            submit(state.slots[i]);

        // N slots and N workers ensure the earliest job always runs. Each
        // retains one queued and one active 1 MiB batch; the caller holds
        // at most one drained batch, for at most (2N + 1) MiB of byte buffers.
        // Only the caller feeds the original compressor, preserving its
        // global block, job, frame and checksum boundaries.
        for (size_t i = 0; i < numJobs; i++) {
            Slot &slot = state.slots[i % workers];
            for (;;) {
                std::unique_lock<std::mutex> lock(state.mutex);
                state.ready.wait(lock, [&] {
                    return state.error || slot.bytes || slot.finished;
                });
                if (state.error)
                    std::rethrow_exception(state.error);
                if (!slot.bytes)
                    break;
                auto bytes = std::move(slot.bytes);
                const size_t count = slot.count;
                lock.unlock();
                state.space.notify_all();
                os.write(reinterpret_cast<const char *>(bytes.get()), count);
                if (!os)
                    throw std::ios_base::failure("the database output stream failed");
            }
            // The producer can publish finished just before its future is
            // ready. Join before resetting the bound keys or reusing the slot.
            slot.pending.get();
            if (slot.numRecords > uint64_t(snapshotSize) - actualCount)
                throw std::runtime_error("the written record count exceeds the expected count");
            actualCount += slot.numRecords;
            if (nextIndex < base.count())
                submit(slot);
        }
    }
    else
#endif
        for (MergeIterator it(base, deletions, overlays); it.valid(); it.next()) {
            writeCurrentEntry(out, it);
            actualCount++;
        }

    if (actualCount != snapshotSize)
        throw std::runtime_error("the written record count differs from the expected count");
    out.finish();
    if (!os)
        throw std::ios_base::failure("the database output stream failed");
}

}  // namespace Database
