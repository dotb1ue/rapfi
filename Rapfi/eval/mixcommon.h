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

#include "../config.h"
#include "../core/compressor.h"
#include "../core/iohelper.h"
#include "../core/platform.h"
#include "../core/types.h"
#include "../core/utils.h"
#include "../game/board.h"
#include "mixevaluator.h"
#include "simdops.h"
#include "weightloader.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <istream>
#include <vector>

/// Machinery shared by the mix-family NNUE implementations (mix9svq, mix10, ...).
/// All mix networks share the same board representation: per-cell line-shape codes in
/// four directions, mapped to int16 features, summed and depthwise-convolved, with a
/// version-stacked incremental state so that undo is O(1). Architectures differ in how
/// the mapping table is stored and in their value/policy heads, which stay per-arch.
namespace Evaluation::mixnet {

/// Number of distinct line-shape codes: base-3 codes of a length-11 line, plus the
/// extended codes that encode distance to the board boundary (see initIndexTable()).
inline constexpr int ShapeNum = 442503;

/// Power3[i] = 3^i, used to compose base-3 line-shape codes.
inline constexpr auto Power3 = []() {
    auto pow3 = std::array<int, 16> {};
    for (size_t i = 0; i < pow3.size(); i++)
        pow3[i] = power(3, i);
    return pow3;
}();

/// Direction steps of the four update lines (right, down, up-right, down-right).
inline constexpr int DX[4] = {1, 0, 1, 1};
inline constexpr int DY[4] = {0, 1, -1, 1};

/// Max total inner (board cell) and outer (board cell plus one-cell apron) point
/// changes over a whole game, indexed by board size. These bound the number of rows
/// ever appended to the mapSum/mapConv tables of MixAccumulatorState.
inline constexpr int MaxInnerChanges[23] = {1,    6,     33,    102,   233,   446,   761,  1166,
                                            1661, 2246,  2921,  3686,  4541,  5486,  6521, 7646,
                                            8861, 10166, 11561, 13046, 14621, 16286, 18041};
inline constexpr int MaxOuterChanges[23] = {5,     11,    33,    107,   293,   675,   1361,  2483,
                                            3945,  5747,  7889,  10371, 13193, 16355, 19857, 23699,
                                            27881, 32403, 37265, 42467, 48009, 53891, 60113};

/// Weights of one fully-connected layer (int8 weights + int32 biases).
template <int OutSize, int InSize>
struct FCWeight
{
    int8_t  weight[OutSize * InSize];
    int32_t bias[OutSize];
};

/// Each mapping row contains whole 64-bit packing words. Small batches keep reads
/// within this table, including its final partial batch.
template <size_t Rows, size_t Columns>
void readPackedMapping(std::istream &in, int16_t (&table)[Rows][Columns])
{
    static_assert(Columns % 32 == 0);
    constexpr size_t BatchRows = 64;
    uint8_t          packed[BatchRows][Columns * 10 / 8];
    auto signExtend10 = [](int value) { return static_cast<int16_t>((value ^ 512) - 512); };

    for (size_t first = 0; first < Rows; first += BatchRows) {
        const size_t count = std::min(BatchRows, Rows - first);
        if (!in.read(reinterpret_cast<char *>(&packed), count * sizeof(packed[0])))
            return;
        for (size_t row = 0; row < count; ++row) {
            for (size_t col = 0; col < Columns; col += 4) {
                const uint8_t *p = packed[row] + col / 4 * 5;
                int16_t       *v = table[first + row] + col;
                v[0] = signExtend10(p[0] | ((p[1] & 3) << 8));
                v[1] = signExtend10((p[1] >> 2) | ((p[2] & 15) << 6));
                v[2] = signExtend10((p[2] >> 4) | ((p[3] & 63) << 4));
                v[3] = signExtend10((p[3] >> 6) | (p[4] << 2));
            }
        }
    }
}

// SIMD shorthands shared by the mix implementations, fixed to the native instruction
// set and alignment this binary is compiled for.
inline constexpr int                   Alignment = simd::NativeAlignment;
inline constexpr simd::InstructionType IT        = simd::NativeInstType;
template <size_t Size, typename T>
using Batch = simd::detail::VecBatch<Size, T, IT>;
template <typename FT, typename TT>
using Convert = simd::detail::VecCvt<FT, TT, IT>;
using I8LS    = simd::detail::VecLoadStore<int8_t, Alignment, IT>;
using I16LS   = simd::detail::VecLoadStore<int16_t, Alignment, IT>;
using I32LS   = simd::detail::VecLoadStore<int32_t, Alignment, IT>;
using F32LS   = simd::detail::VecLoadStore<float, Alignment, IT>;
using I8Op    = simd::detail::VecOp<int8_t, IT>;
using I16Op   = simd::detail::VecOp<int16_t, IT>;
using I32Op   = simd::detail::VecOp<int32_t, IT>;
using F32Op   = simd::detail::VecOp<float, IT>;

// Half-open bounds in the padded convolution map. A valid box starts at x >= 1.
struct OutputBox
{
    int8_t x0, y0, x1, y1;
};

enum class PoolMode { Single, First, Second };

/// Version-stacked incremental accumulator state shared by all mix networks.
///
/// Features are never updated in place. Instead, move() appends the changed rows to
/// mapSum (per-cell feature sums) and mapConv (depthwise-convolved features) and
/// bumps the version. Each evaluated version keeps a copy-on-write snapshot of which row
/// every cell currently points to:
///   versionInnerIndexTable[v*H*W + cell]        -> row in mapSum/indexTable
///   versionOuterIndexTable[v*(H+2)*(W+2) + cell] -> row in mapConv
/// versionChangeNumTable[v] records how many inner/outer rows are in use after
/// reaching version v, i.e. where a move() from version v starts appending.
/// undo() is then just a version decrement.
template <typename Model, typename ValueSumT, int FeatureDim, int FeatDWConvDim>
struct MixAccumulatorState
{
    struct ChangeNum
    {
        uint16_t inner, outer;
    };

    /// Value feature sum of the full board
    ValueSumT *valueSumTable;             // [H*W+1] (aligned)
    ChangeNum *versionChangeNumTable;     // [H*W+1] (unaligned) num inner and outer changes
    uint16_t  *versionInnerIndexTable;    // [H*W+1, H*W] (unaligned)
    uint16_t  *versionOuterIndexTable;    // [H*W+1, (H+2)*(W+2)] (unaligned)
    /// Index table to convert line shape to map feature
    std::array<uint32_t, 4> *indexTable;  // [N_inner, 4] (unaligned)
    /// Summed map feature of four directions
    std::array<int16_t, FeatureDim> *mapSum;  // [N_inner, FeatureDim] (aligned)
    /// Map feature after depthwise conv
    std::array<int16_t, FeatDWConvDim> *mapConv;  // [N_outer, DWConvDim] (aligned)

    int    boardSize;
    int    outerBoardSize;  // (boardSize + 2)
    int    currentVersion;
    int8_t groupIndex[32];  // row/column -> 3x3 value group index
    int8_t groupEnd[3];     // exclusive padded coordinate at the end of each group

    using ValueBatch = Batch<FeatureDim, int32_t>;
    using GroupDelta = I32Op::R[ValueSumT::NGroup][ValueSumT::NGroup][ValueBatch::NumBatch];
    static constexpr int ConvSumBatches = Batch<FeatDWConvDim, int32_t>::NumBatch;
    OutputBox            deferred[MAX_BOARD_SIZE * MAX_BOARD_SIZE + 1] {};
    bool                 siblingUsed[MAX_BOARD_SIZE * MAX_BOARD_SIZE + 1] {};

    // Each model traverses convolution outputs in its own order.
    Model &model() { return static_cast<Model &>(*this); }

    explicit MixAccumulatorState(int boardSize)
        : boardSize(boardSize)
        , outerBoardSize(boardSize + 2)
        , currentVersion(-1)
    {
        assert(0 < boardSize && boardSize <= 22);
        int nCells        = boardSize * boardSize;
        int nInnerChanges = MaxInnerChanges[boardSize];
        int nOuterChanges = MaxOuterChanges[boardSize];

        constexpr size_t ValueSumAlignment = std::max<size_t>(Alignment, alignof(ValueSumT));
        valueSumTable = MemAlloc::alignedArrayAlloc<ValueSumT, ValueSumAlignment>(nCells + 1);
        versionChangeNumTable  = new ChangeNum[nCells + 1];
        versionInnerIndexTable = new uint16_t[(nCells + 1) * nCells];
        versionOuterIndexTable = new uint16_t[(nCells + 2) * outerBoardSize * outerBoardSize];
        indexTable             = new std::array<uint32_t, 4>[nInnerChanges];
        mapSum =
            MemAlloc::alignedArrayAlloc<std::array<int16_t, FeatureDim>, Alignment>(nInnerChanges);
        mapConv = MemAlloc::alignedArrayAlloc<std::array<int16_t, FeatDWConvDim>, Alignment>(
            nOuterChanges);

        // Compute group index based on board pos
        std::fill_n(groupIndex, arraySize(groupIndex), 0);
        int size1 = (boardSize / 3) + (boardSize % 3 == 2);
        int size2 = (boardSize / 3) * 2 + (boardSize % 3 > 0);
        groupEnd[0] = size1 + 1;
        groupEnd[1] = size2 + 1;
        groupEnd[2] = boardSize + 1;
        for (int i = 0; i < boardSize; i++)
            groupIndex[i] += (i >= size1) + (i >= size2);
        // Setup version change num of the first layer (version 0)
        versionChangeNumTable[0] = {uint16_t(boardSize * boardSize),
                                    uint16_t((boardSize + 2) * (boardSize + 2))};
        // Setup the first layer of version index table to be identity mapping
        for (int i = 0; i < nCells; i++)
            versionInnerIndexTable[i] = i;
        for (int i = 0; i < outerBoardSize * outerBoardSize; i++)
            versionOuterIndexTable[i] = i;

        // Init index table at the first layer (version 0)
        initIndexTable();
    }

    ~MixAccumulatorState()
    {
        MemAlloc::alignedFree(valueSumTable);
        delete[] versionChangeNumTable;
        delete[] versionInnerIndexTable;
        delete[] versionOuterIndexTable;
        delete[] indexTable;
        MemAlloc::alignedFree(mapSum);
        MemAlloc::alignedFree(mapConv);
    }

    // Owns raw arrays; copying is never needed.
    MixAccumulatorState(const MixAccumulatorState &)            = delete;
    MixAccumulatorState &operator=(const MixAccumulatorState &) = delete;

    /// Only the played cell changes its horizontal line by a center-trit increment.
    /// Reading consecutive versions here leaves move() and undo() untouched.
    bool matchesStone(int ply, Pos pos, Color color) const
    {
        const int cells = boardSize * boardSize;
        const int index = ply * cells + pos.y() * boardSize + pos.x();
        const auto before = indexTable[versionInnerIndexTable[index]][0];
        const auto after  = indexTable[versionInnerIndexTable[index + cells]][0];
        return after == before + (color + 1) * Power3[5];
    }

    /// The last evaluated leaf can differ from the worker board. Walk the queued undos
    /// against the materialized path, then check the retained prefix and pending forwards.
    bool
    matchesRoot(Color side, const std::vector<MoveCache> &queue, const std::vector<Pos> &root) const
    {
        int  depth = currentVersion;
        auto it    = queue.begin();
        for (; it != queue.end() && it->oldColor != EMPTY; ++it) {
            if (depth <= 0)
                return false;
            if (!matchesStone(--depth, Pos(it->x, it->y), Color(it->oldColor ^ side)))
                return false;
        }
        if (depth < 0 || depth + (queue.end() - it) != int(root.size()))
            return false;
        for (int ply = 0; ply < depth; ++ply)
            if (!matchesStone(ply, root[ply], Color((ply & 1) ^ side)))
                return false;
        for (; it != queue.end(); ++it, ++depth)
            if (it->oldColor != EMPTY || it->newColor != (depth & 1)
                || Pos(it->x, it->y) != root[depth])
                return false;
        return true;
    }

    /// Reverts the accumulator to the state before the last move().
    void undo() { currentVersion--; }

    struct MoveMaps
    {
        uint16_t *inner, *outer;  // Index tables for the next ply.
        OutputBox box;
        ChangeNum start;
        uint16_t  outerEnd;
    };

    using Kernel = int16_t[9][FeatDWConvDim];

    template <class Output>
    FORCE_INLINE void
    scatter(const Kernel &kernel, const I16Op::R *before, const I16Op::R *after, Output output)
    {
        using ConvB = Batch<FeatDWConvDim, int16_t>;
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                const auto *weights = kernel[8 - dy * 3 - dx];
                auto       *out     = output(dy, dx)->data();
                for (int b = 0; b < ConvB::NumBatch; ++b) {
                    const int  offset = b * ConvB::RegWidth;
                    const auto w      = I16LS::load(weights + offset);
                    // Round the two products independently before subtracting.
                    const auto change =
                        I16Op::sub(I16Op::mulhi(w, after[b]), I16Op::mulhi(w, before[b]));
                    I16LS::store(out + offset, I16Op::add(I16LS::load(out + offset), change));
                }
            }
        }
    }

    FORCE_INLINE void accumulatePoint(const Kernel   &kernel,
                                      const MoveMaps &maps,
                                      int             x,
                                      int             y,
                                      I16Op::R       *before,
                                      I16Op::R       *after,
                                      GroupDelta     &groups)
    {
        using FeatB = Batch<FeatureDim, int16_t>;
        using ConvB = Batch<FeatDWConvDim, int16_t>;
        for (int b = 0; b < ConvB::NumBatch; ++b) {
            before[b] = I16Op::slli<2>(before[b]);
            after[b]  = I16Op::slli<2>(after[b]);
        }

        auto *const conv = mapConv;
        if (x > 0 && x < boardSize - 1 && y > 0 && y < boardSize - 1) {
            // Each interior tap is a fixed stride from the first output in the rectangle.
            const int   width = maps.box.x1 - maps.box.x0;
            const int   first = maps.start.outer + (y - maps.box.y0) * width + (x - maps.box.x0);
            auto *const start = conv + first;
            scatter(kernel, before, after, [&](int dy, int dx) { return start + dy * width + dx; });
        }
        else {
            const auto *indices = maps.outer + y * outerBoardSize + x;
            scatter(kernel, before, after, [&](int dy, int dx) {
                return conv + indices[dy * outerBoardSize + dx];
            });
        }

        // The remaining channels bypass the convolution and feed their group directly.
        auto &group = groups[groupIndex[y]][groupIndex[x]];
        for (int b = ConvB::NumBatch; b < FeatB::NumBatch; ++b) {
            const auto delta    = I16Op::sub(after[b], before[b]);
            const auto [lo, hi] = Convert<int16_t, int32_t>::convert(delta);
            group[2 * b]        = I32Op::add(group[2 * b], lo);
            group[2 * b + 1]    = I32Op::add(group[2 * b + 1], hi);
        }
    }

    MoveMaps prepareMoveMaps(int x, int y, PoolMode mode)
    {
        const int innerSize = boardSize * boardSize;
        const int outerSize = outerBoardSize * outerBoardSize;
        auto *inner = versionInnerIndexTable + (currentVersion + 1) * innerSize;
        auto *outer = versionOuterIndexTable + (currentVersion + 1) * outerSize;
        std::copy_n(inner - innerSize, innerSize, inner);
        std::copy_n(outer - outerSize, outerSize, outer);

        const OutputBox box {int8_t(std::max(x - 5, 1)), int8_t(std::max(y - 5, 1)),
                             int8_t(std::min(x + 7, boardSize) + 1),
                             int8_t(std::min(y + 7, boardSize) + 1)};
        const ChangeNum start = versionChangeNumTable[currentVersion];
        uint16_t next = start.outer;
        for (int yi = box.y0; yi < box.y1; ++yi) {
            for (int xi = box.x0; xi < box.x1; ++xi) {
                const int index = yi * outerBoardSize + xi;
                // A single move stores deltas. A paired move inherits its parent's features.
                if (mode == PoolMode::Single)
                    simd::zero<FeatDWConvDim>(mapConv[next].data());
                else
                    simd::copy<FeatDWConvDim>(mapConv[next].data(), mapConv[outer[index]].data());
                outer[index] = next++;
            }
        }
        return {inner, outer, box, start, next};
    }

    /// Build the immutable empty-board maps once. Each model supplies its feature mapping.
    template <class Weight, class FeatureRow>
    void initializeEmptyMaps(const Weight &w, FeatureRow featureRow)
    {
        // Init mapConv to bias
        for (int i = 0; i < outerBoardSize * outerBoardSize; i++)
            simd::copy<FeatDWConvDim>(mapConv[i].data(), w.feature_dwconv_bias);
        // Init valueSum to zeros
        auto &valueSum = valueSumTable[0];
        for (int i = 0; i < ValueSumT::NGroup; i++)
            for (int j = 0; j < ValueSumT::NGroup; j++)
                simd::zero<FeatureDim>(valueSum.group[i][j].data());

        using FeatB = Batch<FeatureDim, int16_t>;
        using ConvB = Batch<FeatDWConvDim, int16_t>;

        auto addToAccumulator = [](std::array<int32_t, FeatureDim> &vSum, auto v0, auto v1, int b) {
            auto vSumPtr = vSum.data() + b * 2 * ValueBatch::RegWidth;
            auto vSum0   = I32LS::load(vSumPtr);
            auto vSum1   = I32LS::load(vSumPtr + ValueBatch::RegWidth);
            vSum0        = I32Op::add(vSum0, v0);
            vSum1        = I32Op::add(vSum1, v1);
            I32LS::store(vSumPtr, vSum0);
            I32LS::store(vSumPtr + ValueBatch::RegWidth, vSum1);
        };

        for (int y = 0, innerIdx = 0; y < boardSize; y++) {
            for (int x = 0; x < boardSize; x++, innerIdx++) {
                // Init mapSum from four directions
                simd::zero<FeatureDim>(mapSum[innerIdx].data());
                for (int dir = 0; dir < 4; dir++)
                    simd::add<FeatureDim>(mapSum[innerIdx].data(),
                                          mapSum[innerIdx].data(),
                                          featureRow(dir / 2, indexTable[innerIdx][dir]));

                // Init mapConv from mapSum
                for (int b = 0; b < ConvB::NumBatch; b++) {
                    auto feature = I16LS::load(mapSum[innerIdx].data() + b * FeatB::RegWidth);
                    feature      = I16Op::max(feature, I16Op::setzero());
                    feature      = I16Op::slli<2>(feature);  // mul 4
                    // Apply feature depthwise conv
                    for (int dy = 0; dy <= 2; dy++) {
                        int yi = y + dy;
                        for (int dx = 0; dx <= 2; dx++) {
                            int xi       = x + dx;
                            int outerIdx = xi + yi * outerBoardSize;

                            auto *convWeightBase = w.feature_dwconv_weight[8 - dy * 3 - dx];
                            auto  convW     = I16LS::load(convWeightBase + b * ConvB::RegWidth);
                            auto  deltaFeat = I16Op::mulhi(convW, feature);
                            auto  convPtr   = mapConv[outerIdx].data() + b * FeatB::RegWidth;
                            auto  convFeat  = I16LS::load(convPtr);
                            convFeat        = I16Op::add(convFeat, deltaFeat);
                            I16LS::store(convPtr, convFeat);
                        }
                    }
                }

                // Add map feature to map value sum
                for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
                    auto feature  = I16LS::load(mapSum[innerIdx].data() + b * FeatB::RegWidth);
                    feature       = I16Op::max(feature, I16Op::setzero());
                    auto [v0, v1] = Convert<int16_t, int32_t>::convert(feature);

                    addToAccumulator(valueSum.group[groupIndex[y]][groupIndex[x]], v0, v1, b);
                }
            }
        }

        // Init valueSum by adding all dwconv value features
        for (int y = 0, outerIdx = outerBoardSize + 1; y < boardSize; y++, outerIdx += 2) {
            for (int x = 0; x < boardSize; x++, outerIdx++) {
                for (int b = 0; b < ConvB::NumBatch; b++) {
                    auto feature  = I16LS::load(mapConv[outerIdx].data() + b * ConvB::RegWidth);
                    feature       = I16Op::max(feature, I16Op::setzero());  // relu
                    auto [v0, v1] = Convert<int16_t, int32_t>::convert(feature);

                    addToAccumulator(valueSum.group[groupIndex[y]][groupIndex[x]], v0, v1, b);
                }
            }
        }
        sumGroups(valueSum);
    }

    static void sumGroups(ValueSumT &sum)
    {
        for (int b = 0; b < ValueBatch::NumBatch; b++) {
            auto acc = I32Op::setzero();
            for (int i = 0; i < ValueSumT::NGroup; i++)
                for (int j = 0; j < ValueSumT::NGroup; j++)
                    acc =
                        I32Op::add(acc, I32LS::load(sum.group[i][j].data() + b * ValueBatch::RegWidth));
            I32LS::store(sum.global.data() + b * ValueBatch::RegWidth, acc);
        }
    }

    template <int Begin, int End>
    static void storeGroups(ValueSumT &result, const ValueSumT &base, const GroupDelta &delta)
    {
        for (int i = 0; i < ValueSumT::NGroup; ++i)
            for (int j = 0; j < ValueSumT::NGroup; ++j)
                for (int b = Begin; b < End; ++b) {
                    const int offset = b * ValueBatch::RegWidth;
                    auto      old    = I32LS::load(base.group[i][j].data() + offset);
                    I32LS::store(result.group[i][j].data() + offset,
                                 I32Op::add(old, delta[i][j][b]));
                }
    }

    bool reuseForSibling()
    {
        if (!deferred[currentVersion].x0 || siblingUsed[currentVersion])
            return false;
        siblingUsed[currentVersion] = true;
        return true;
    }

    void finishDeferred()
    {
        auto &box = deferred[currentVersion];
        if (!box.x0)
            return;

        GroupDelta delta {};
        const int  parent = currentVersion - 1;
        model().template poolBox<false>(box, versionChangeNumTable[parent].outer, parent, delta);
        auto &sum = valueSumTable[currentVersion];
        storeGroups<0, ConvSumBatches>(sum, valueSumTable[parent], delta);
        sumGroups(sum);
        box = {};
    }

    void poolMove(PoolMode mode, OutputBox box, GroupDelta &delta)
    {
        const int parent         = currentVersion - 1;
        const int firstRow       = versionChangeNumTable[parent].outer;
        auto     &sum            = valueSumTable[currentVersion];
        deferred[currentVersion] = {};
        if (mode == PoolMode::First) {
            // Direct channels are exact. Convolution channels can be recovered from the two maps.
            deferred[currentVersion]    = box;
            siblingUsed[currentVersion] = false;
            storeGroups<ConvSumBatches, ValueBatch::NumBatch>(sum, valueSumTable[parent], delta);
            return;
        }
        if (mode == PoolMode::Second) {
            const int       ancestor = parent - 1;
            const OutputBox first    = deferred[parent];
            assert(first.x0);
            // Outside the second box the first move already holds the final output. Inside it,
            // read the endpoint once, comparing both sets of cells with the same ancestor.
            model().template poolBox<false, true>(first,
                                                  versionChangeNumTable[ancestor].outer,
                                                  ancestor,
                                                  delta,
                                                  box);
            model().template poolBox<false>(box, firstRow, ancestor, delta);
            storeGroups<0, ConvSumBatches>(sum, valueSumTable[ancestor], delta);
            storeGroups<ConvSumBatches, ValueBatch::NumBatch>(sum, valueSumTable[parent], delta);
        }
        else {
            model().template poolBox<true>(box, firstRow, parent, delta);
            storeGroups<0, ValueBatch::NumBatch>(sum, valueSumTable[parent], delta);
        }
        sumGroups(sum);
    }

    /// Init the line-shape codes of all cells for an empty board (version 0).
    void initIndexTable()
    {
        constexpr int length = 11;  // length of line shape
        constexpr int half   = length / 2;

        // Clear shape table
        std::fill_n(&indexTable[0][0], 4 * boardSize * boardSize, 0);

        /// Get an empty line encoding with the given border distance.
        /// @param left The distance to the left border, in range [0, length/2].
        /// @param right The distance to the right border, in range [0, length/2].
        auto get_border_encoding = [=](int left, int right) -> uint32_t {
            assert(0 <= left && left <= half);
            assert(0 <= right && right <= half);

            if (left == half && right == half)
                return 0;
            else if (right == half)  // (left < half)
            {
                uint32_t code      = 2 * Power3[length];
                int      left_dist = half - left;
                for (int i = 1; i < left_dist; i++)
                    code += 1 * Power3[length - i];
                return code;
            }
            else  // (right < half && left <= half)
            {
                uint32_t code       = 1 * Power3[length];
                int      left_dist  = half - left;
                int      right_dist = half - right;
                int      right_twos = std::min(left_dist, right_dist);
                int      left_twos  = std::min(left_dist, right_dist - 1);

                for (int i = 0; i < right_twos; i++)
                    code += 2 * Power3[i];
                for (int i = 0; i < left_twos; i++)
                    code += 2 * Power3[length - 1 - i];

                for (int i = right_twos; i < right_dist - 1; i++)
                    code += 1 * Power3[i];
                for (int i = left_twos; i < left_dist - 1; i++)
                    code += 1 * Power3[length - 1 - i];

                return code;
            }
        };

        for (int y = 0; y < boardSize; y++)
            for (int x = 0; x < boardSize; x++) {
                auto &idxs   = indexTable[y * boardSize + x];
                int   distx0 = std::min(x - 0, half);
                int   distx1 = std::min(boardSize - 1 - x, half);
                int   disty0 = std::min(y - 0, half);
                int   disty1 = std::min(boardSize - 1 - y, half);

                // DX[0]=1, DY[0]=0
                idxs[0] = get_border_encoding(distx0, distx1);
                // DX[1]=0, DY[1]=1
                idxs[1] = get_border_encoding(disty0, disty1);
                // DX[2]=1, DY[2]=-1
                idxs[2] = get_border_encoding(std::min(distx0, disty1), std::min(distx1, disty0));
                // DX[3]=1, DY[3]=1
                idxs[3] = get_border_encoding(std::min(distx0, disty0), std::min(distx1, disty1));

                assert(idxs[0] < ShapeNum);
                assert(idxs[1] < ShapeNum);
                assert(idxs[2] < ShapeNum);
                assert(idxs[3] < ShapeNum);
            }
    }
};

/// Seed both empty queues with the same black-first history as a fresh board replay.
/// A pass advances the ply without placing a stone, even when the root side was overridden.
inline void seedMoveCaches(std::vector<MoveCache> (&moveCache)[2], const Board &board)
{
    auto &moves = moveCache[BLACK];
    moves.reserve(board.nonPassMoveCount());
    for (int ply = 0; ply < board.ply(); ++ply) {
        Pos pos = board.getHistoryMove(ply);
        if (pos != Pos::PASS)
            moves.push_back({EMPTY, ply % 2 ? WHITE : BLACK, int8_t(pos.x()), int8_t(pos.y())});
    }
    moveCache[WHITE] = moves;
}

/// Queue a new board change into both sides' move caches, cancelling out the last
/// pending change if the new one exactly reverts it.
inline void queueMoveCache(std::vector<MoveCache> (&moveCache)[2],
                           Color side,
                           int   x,
                           int   y,
                           bool  isUndo,
                           [[maybe_unused]] int numCells)
{
    Color oldColor = EMPTY;
    Color newColor = side;
    if (isUndo)
        std::swap(oldColor, newColor);

    MoveCache newCache {oldColor, newColor, (int8_t)x, (int8_t)y};

    for (Color c : {BLACK, WHITE}) {
        if (moveCache[c].empty() || !isContraryMove(newCache, moveCache[c].back()))
            moveCache[c].push_back(newCache);
        else
            moveCache[c].pop_back();  // cancel out the last move cache

        // A cache can span undoing a full board and replaying a different continuation.
        assert(moveCache[c].size() <= 2 * (size_t)numCells);
    }
}

/// Only ordinary black-first stone histories are eligible for cross-search reuse.
inline bool isCanonicalRoot(const Board &board)
{
    if (board.passMoveCount() || board.sideToMove() != (board.ply() & 1))
        return false;
    for (int i = 0; i < board.ply(); ++i)
        if (board.get(board.getHistoryMove(i)) != (i & 1))
            return false;
    return true;
}

template <class AccumulatorT>
bool continueMoveCaches(std::vector<Pos> &root,
                        std::unique_ptr<AccumulatorT> (&acc)[2],
                        std::vector<MoveCache> (&cache)[2],
                        const Board &previous,
                        const Board &next)
{
    const int ply = previous.ply();
    if (root.empty() || ply != int(root.size()) || next.ply() < ply || next.ply() - ply > 2
        || !isCanonicalRoot(previous) || !isCanonicalRoot(next))
        return false;
    for (int i = 0; i < ply; ++i)
        if (root[i] != previous.getHistoryMove(i) || root[i] != next.getHistoryMove(i))
            return false;
    for (Color side : {BLACK, WHITE})
        if (!acc[side]->matchesRoot(side, cache[side], root))
            return false;

    for (int i = ply; i < next.ply(); ++i) {
        Pos pos = next.getHistoryMove(i);
        queueMoveCache(cache, Color(i & 1), pos.x(), pos.y(), false, next.cellCount());
        root.push_back(pos);
    }
    return true;
}

/// Flush one perspective, pairing nearby stones from the end of the pending run.
template <typename Accumulator, typename Weight>
void applyPairedMoveCache(Color side, std::vector<MoveCache> &cache, Accumulator &acc, const Weight &weight)
{
    if (cache.empty())
        return;

    auto  it  = cache.begin();
    auto apply = [&](const MoveCache &stone, PoolMode mode) {
        assert(stone.oldColor == EMPTY);
        acc.move(weight,
                 side == WHITE ? ~stone.newColor : stone.newColor,
                 stone.x,
                 stone.y,
                 mode);
    };
    if (it->oldColor != EMPTY) {
        do {
            acc.undo();
        } while (++it != cache.end() && it->oldColor != EMPTY);
        // A sibling can pool its endpoint from the retained first ply and its parent.
        if (cache.end() - it == 1 && acc.reuseForSibling()) {
            apply(*it, PoolMode::Second);
            cache.clear();
            return;
        }
        acc.finishDeferred();
    }
    // Keep a complete checkpoint after every pair, including the run endpoint.
    if ((cache.end() - it) % 2) {
        apply(*it, PoolMode::Single);
        ++it;
    }
    for (; it != cache.end(); it += 2) {
        if (std::abs(it[0].x - it[1].x) <= 12 && std::abs(it[0].y - it[1].y) <= 12) {
            apply(it[0], PoolMode::First);
            apply(it[1], PoolMode::Second);
        }
        else {
            apply(it[0], PoolMode::Single);
            apply(it[1], PoolMode::Single);
        }
    }
    cache.clear();
}

/// Apply all queued board changes of one side to its accumulator, syncing it with the
/// current board state. The WHITE accumulator evaluates a color-flipped board, so
/// piece colors are flipped before being applied.
template <typename AccumulatorT, typename WeightT>
inline void applyMoveCache(Color                   side,
                           std::vector<MoveCache> &moveCache,
                           AccumulatorT           &accumulator,
                           const WeightT          &weight)
{
    constexpr Color opponentMap[4] = {WHITE, BLACK, WALL, EMPTY};

    for (MoveCache &mc : moveCache) {
        if (side == WHITE) {
            mc.oldColor = opponentMap[mc.oldColor];
            mc.newColor = opponentMap[mc.newColor];
        }

        if (mc.oldColor == EMPTY)
            accumulator.move(weight, mc.newColor, mc.x, mc.y);
        else
            accumulator.undo();
    }
    moveCache.clear();
}

// -------------------------------------------------
// Weight-loading scaffolding shared by the mix evaluator constructors.

/// Read only the standard header prefix for architecture dispatch. The selected
/// typed loader validates the full header, rule, board size and payload for each color.
inline uint32_t readMixArchHash(const std::filesystem::path &path)
{
    std::ifstream input(path, std::ios::binary);
    if (input) {
        Compressor compressor(input, detectWeightCompression(input));
        auto      *stream = compressor.openInputStream();
        uint32_t   prefix[2];
        if (stream && stream->read(reinterpret_cast<char *>(prefix), sizeof(prefix))
            && prefix[0] == StandardHeader::Magic)
            return prefix[1];
    }
    throw IncompatibleWeightFileError("failed to read nnue weight header from "
                                      + pathToConsoleString(path));
}

/// Load both colors through the typed registry. Each file can be raw or LZ4 and
/// must match the architecture hash, rule and board size. The references release
/// their acquisitions even if construction fails while loading the second color.
template <typename Loader, typename Registry>
void loadWeightPair(Registry &registry,
                    WeightReference<typename Registry::WeightType> (&weight)[SIDE_NB],
                    const char           *archName,
                    uint32_t              archHash,
                    int                   boardSize,
                    Rule                  rule,
                    Numa::NumaNodeId      numaNodeId,
                    std::filesystem::path blackWeightPath,
                    std::filesystem::path whiteWeightPath)
{
    if (boardSize > MAX_BOARD_SIZE)
        throw UnsupportedBoardSizeError(boardSize);

    Loader loader;
    Time   startTime     = now();
    bool   printLoadInfo = false;
    loader.setHeaderValidator([&, archName, archHash](StandardHeader header, auto &args) -> bool {
        if (header.archHash != archHash)
            throw IncompatibleWeightFileError("incompatible architecture in weight file.");

        if (!contains(header.supportedRules, args.rule))
            throw UnsupportedRuleError(args.rule);

        if (!contains(header.supportedBoardSizes, args.boardSize))
            throw UnsupportedBoardSizeError(args.boardSize);

        if (Config::GeneralCfg.messageMode != MsgMode::NONE) {
            MESSAGEL(archName << ": load weight from " << pathToConsoleString(args.weightPath));
            printLoadInfo = true;
        }
        return true;
    });

    for (const auto &[weightSide, weightPath] : {
             std::make_pair(BLACK, blackWeightPath),
             std::make_pair(WHITE, whiteWeightPath),
         }) {
        weight[weightSide].reset(
            registry.loadWeightFromFile(loader, weightPath, numaNodeId, {{}, boardSize, rule, weightPath}));
        if (!weight[weightSide])
            throw std::runtime_error("failed to load nnue weight from "
                                     + pathToConsoleString(weightPath));
    }

    if (printLoadInfo)
        MESSAGEL(archName << ": weight loaded in " << timeText(now() - startTime));
}

template <class Concrete, class Weight, class Accumulator>
void GroupedEvaluator<Concrete, Weight, Accumulator>::initializeAccumulators()
{
    for (Color side : {BLACK, WHITE}) {
        accumulator[side] = std::make_unique<Accumulator>(boardSize);
        moveCache[side].reserve(boardSize * boardSize);
    }
}

template <class Concrete, class Weight, class Accumulator>
void GroupedEvaluator<Concrete, Weight, Accumulator>::initEmptyBoard()
{
    rootHistory.clear();
    moveCache[BLACK].clear();
    moveCache[WHITE].clear();
    accumulator[BLACK]->clear(*weight[BLACK]);
    accumulator[WHITE]->clear(*weight[WHITE]);
}

template <class Concrete, class Weight, class Accumulator>
void GroupedEvaluator<Concrete, Weight, Accumulator>::syncWithBoard(const Board &board)
{
    // A derived evaluator may require the intermediate boards in its move hooks.
    if (typeid(*this) != typeid(Concrete))
        return Evaluation::Evaluator::syncWithBoard(board);

    initEmptyBoard();
    seedMoveCaches(moveCache, board);
    if (isCanonicalRoot(board))
        for (int i = 0; i < board.ply(); ++i)
            rootHistory.push_back(board.getHistoryMove(i));
}

template <class Concrete, class Weight, class Accumulator>
bool GroupedEvaluator<Concrete, Weight, Accumulator>::tryContinueRoot(const Board &previous, const Board &next)
{
    return typeid(*this) == typeid(Concrete)
           && continueMoveCaches(rootHistory, accumulator, moveCache, previous, next);
}

template <class Concrete, class Weight, class Accumulator>
void GroupedEvaluator<Concrete, Weight, Accumulator>::beforeMove(const Board &board, Pos pos)
{
    queueMoveCache(moveCache, board.sideToMove(), pos.x(), pos.y(), false, boardSize * boardSize);
}

template <class Concrete, class Weight, class Accumulator>
void GroupedEvaluator<Concrete, Weight, Accumulator>::afterUndo(const Board &board, Pos pos)
{
    queueMoveCache(moveCache, board.sideToMove(), pos.x(), pos.y(), true, boardSize * boardSize);
}

template <class Concrete, class Weight, class Accumulator>
void GroupedEvaluator<Concrete, Weight, Accumulator>::flushMoveCache(Color side)
{
    accumulator[side]->applyMoves(side, moveCache[side], *weight[side]);
}

}  // namespace Evaluation::mixnet
