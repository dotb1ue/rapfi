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

#include "yxdbcompressor.h"

#if RAPFI_YXDB_PARALLEL_IO

    #include "binaryutils.h"

    #include <BS_thread_pool.hpp>
    #include <algorithm>
    #include <array>
    #include <atomic>
    #include <cstdint>
    #include <cstring>
    #include <exception>
    #include <future>
    #include <lz4.h>
    #include <lz4frame.h>
    #include <lz4hc.h>
    #include <ostream>
    #include <stdexcept>
    #include <streambuf>
    #include <vector>
    #include <xxhash.h>

namespace Database {

namespace {

    constexpr size_t BlockSize    = 64 << 10;
    constexpr size_t JobSize      = 1 << 20;
    constexpr size_t BlocksPerJob = JobSize / BlockSize;

    struct FreeHC
    {
        void operator()(LZ4_streamHC_t *state) const noexcept { LZ4_freeStreamHC(state); }
    };

    struct FreeHash
    {
        void operator()(XXH32_state_t *state) const noexcept { XXH32_freeState(state); }
    };

    struct FreeFrame
    {
        void operator()(LZ4F_cctx *state) const noexcept { LZ4F_freeCompressionContext(state); }
    };

}  // namespace

class YXDBParallelCompressor::Data : public std::streambuf
{
public:
    Data(std::ostream &sink, size_t workerCount)
        : sink(sink)
        , output(this)
        , checksum(XXH32_createState())
    {
        if (!workerCount || workerCount > MaxWorkers)
            throw std::invalid_argument("YXDB compression worker count must be between 1 and 16");
        if (!checksum || XXH32_reset(checksum.get(), 0) != XXH_OK)
            throw std::runtime_error("Could not initialize YXDB compression checksum");

        output.exceptions(std::ios::badbit | std::ios::failbit);
        slots.resize(2 * workerCount);
        workers.resize(workerCount);
        for (Worker &worker : workers) {
            worker.context.reset(LZ4_createStreamHC());
            if (!worker.context)
                throw std::runtime_error("Could not initialize YXDB compression worker");
            worker.scratch.resize(LZ4_compressBound(BlockSize));
        }
        pool = std::make_unique<BS::thread_pool>(static_cast<BS::concurrency_t>(workerCount));

        // The ordinary compressor uses the default (64 KiB) linked block size.
        // Generate its standard frame header, then own the block/footer framing.
        LZ4F_cctx *context = nullptr;
        size_t     result  = LZ4F_createCompressionContext(&context, LZ4F_VERSION);
        std::unique_ptr<LZ4F_cctx, FreeFrame> frame(context);
        if (LZ4F_isError(result))
            throw std::runtime_error("Could not initialize YXDB compression frame");
        LZ4F_preferences_t preferences {};
        preferences.frameInfo.blockSizeID         = LZ4F_max64KB;
        preferences.frameInfo.blockMode           = LZ4F_blockLinked;
        preferences.frameInfo.contentChecksumFlag = LZ4F_contentChecksumEnabled;
        preferences.compressionLevel              = 3;
        std::array<char, LZ4F_HEADER_SIZE_MAX> header;
        result = LZ4F_compressBegin(frame.get(), header.data(), header.size(), &preferences);
        if (LZ4F_isError(result))
            throw std::runtime_error("Could not write YXDB compression frame header");
        writeSink(header.data(), result);
    }

    ~Data() noexcept override
    {
        cancelled.store(true, std::memory_order_relaxed);
        // Join before freeing slots, checksums, or worker compression contexts.
        pool.reset();
    }

    std::ostream &stream() { return output; }

    void finish()
    {
        if (failure)
            std::rethrow_exception(failure);
        if (finished)
            return;

        try {
            if (!output.good())
                throw std::runtime_error("YXDB compression input stream failed");
            if (used)
                submit();
            while (pending)
                drain();
            pool.reset();

            // Detect deferred block-write failures before emitting a success footer.
            flushSink();
            std::array<char, 8> footer {};
            Binary::writeU32(reinterpret_cast<uint8_t *>(footer.data() + 4),
                             XXH32_digest(checksum.get()));
            writeSink(footer.data(), footer.size());
            flushSink();
            finished = true;
        }
        catch (...) {
            failAndJoin();
            throw;
        }
    }

private:
    struct Slot
    {
        // The immutable previous dictionary immediately precedes this job's input.
        std::vector<char> input;
        std::vector<char> compressed;
        size_t            inputSize = 0;
        size_t            dictSize  = 0;
        std::future<void> ready;
    };

    struct Worker
    {
        std::unique_ptr<LZ4_streamHC_t, FreeHC> context;
        std::vector<char>                       scratch;
    };

    std::streamsize xsputn(const char *input, std::streamsize count) override
    {
        try {
            if (failure)
                std::rethrow_exception(failure);
            if (finished)
                throw std::runtime_error("YXDB compression frame is already finished");
            if (count < 0)
                throw std::invalid_argument("Negative YXDB compression input size");
            write(input, static_cast<size_t>(count));
            return count;
        }
        catch (...) {
            failAndJoin();
            throw;
        }
    }

    int_type overflow(int_type value) override
    {
        if (traits_type::eq_int_type(value, traits_type::eof()))
            return traits_type::not_eof(value);
        char byte = traits_type::to_char_type(value);
        xsputn(&byte, 1);
        return value;
    }

    void write(const char *input, size_t count)
    {
        while (count) {
            if (!used) {
                if (pending == slots.size())
                    drain();
                Slot &slot = slots[(head + pending) % slots.size()];
                slot.input.resize(BlockSize + JobSize);
                slot.dictSize = dictSize;
                if (dictSize)
                    std::memcpy(slot.input.data() + BlockSize - dictSize,
                                dictionary.data(),
                                dictSize);
            }
            Slot  &slot = slots[(head + pending) % slots.size()];
            size_t size = std::min(count, JobSize - used);
            std::memcpy(slot.input.data() + BlockSize + used, input, size);
            if (XXH32_update(checksum.get(), input, size) != XXH_OK)
                throw std::runtime_error("Could not update YXDB compression checksum");
            used += size;
            input += size;
            count -= size;
            if (used == JobSize)
                submit();
        }
    }

    void submit()
    {
        Slot &slot     = slots[(head + pending) % slots.size()];
        slot.inputSize = used;
        dictSize       = std::min(used, BlockSize);
        std::memcpy(dictionary.data(), slot.input.data() + BlockSize + used - dictSize, dictSize);
        slot.ready = pool->submit_task([this, &slot] {
            Worker &worker = workers[BS::this_thread::get_index().value()];
            compress(slot, worker);
        });
        ++pending;
        used = 0;
    }

    void compress(Slot &slot, Worker &worker)
    {
        LZ4_resetStreamHC_fast(worker.context.get(), 3);
        if (slot.dictSize
            && LZ4_loadDictHC(worker.context.get(),
                              slot.input.data() + BlockSize - slot.dictSize,
                              static_cast<int>(slot.dictSize))
                   != static_cast<int>(slot.dictSize))
            throw std::runtime_error("Could not load YXDB compression dictionary");

        slot.compressed.resize(JobSize + 4 * BlocksPerJob);
        size_t outputSize = 0;
        for (size_t pos = 0; pos < slot.inputSize; pos += BlockSize) {
            if (cancelled.load(std::memory_order_relaxed))
                return;
            const char *input     = slot.input.data() + BlockSize + pos;
            size_t      inputSize = std::min(BlockSize, slot.inputSize - pos);
            int         result    = LZ4_compress_HC_continue(worker.context.get(),
                                                  input,
                                                  worker.scratch.data(),
                                                  static_cast<int>(inputSize),
                                                  static_cast<int>(worker.scratch.size()));
            if (result <= 0)
                throw std::runtime_error("Could not compress YXDB block");

            bool     raw       = static_cast<size_t>(result) >= inputSize;
            size_t   blockSize = raw ? inputSize : static_cast<size_t>(result);
            uint32_t block     = static_cast<uint32_t>(blockSize) | (raw ? 0x80000000u : 0);
            Binary::writeU32(reinterpret_cast<uint8_t *>(slot.compressed.data() + outputSize),
                             block);
            outputSize += 4;
            std::memcpy(slot.compressed.data() + outputSize,
                        raw ? input : worker.scratch.data(),
                        blockSize);
            outputSize += blockSize;
        }
        slot.compressed.resize(outputSize);
    }

    void drain()
    {
        Slot &slot = slots[head];
        slot.ready.get();
        writeSink(slot.compressed.data(), slot.compressed.size());
        head = (head + 1) % slots.size();
        --pending;
    }

    void writeSink(const char *bytes, size_t count)
    {
        sink.write(bytes, static_cast<std::streamsize>(count));
        if (!sink.good())
            throw std::runtime_error("Could not write YXDB compression output");
    }

    void flushSink()
    {
        sink.flush();
        if (!sink.good())
            throw std::runtime_error("Could not flush YXDB compression output");
    }

    void failAndJoin() noexcept
    {
        if (!failure)
            failure = std::current_exception();
        cancelled.store(true, std::memory_order_relaxed);
        pool.reset();
    }

    std::ostream                            &sink;
    std::ostream                             output;
    std::unique_ptr<XXH32_state_t, FreeHash> checksum;
    std::vector<Slot>                        slots;
    std::vector<Worker>                      workers;
    std::array<char, BlockSize>              dictionary;
    size_t                                   dictSize = 0;
    size_t                                   used     = 0;
    size_t                                   head     = 0;
    size_t                                   pending  = 0;
    bool                                     finished = false;
    std::exception_ptr                       failure;
    std::atomic<bool>                        cancelled {false};
    // Last member: exceptional construction also joins before destroying buffers.
    std::unique_ptr<BS::thread_pool> pool;
};

YXDBParallelCompressor::YXDBParallelCompressor(std::ostream &sink, size_t workerCount)
    : data(std::make_unique<Data>(sink, workerCount))
{}

YXDBParallelCompressor::~YXDBParallelCompressor() noexcept = default;

std::ostream &YXDBParallelCompressor::stream()
{
    return data->stream();
}

void YXDBParallelCompressor::finish()
{
    data->finish();
}

}  // namespace Database

#endif
