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

#include "mix9svqnnue.h"

#include "mixcommon.h"

#include "../core/compressor.h"
#include "../core/iohelper.h"
#include "../core/platform.h"
#include "../core/utils.h"
#include "../game/board.h"
#include "simdops.h"
#include "weightloader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <typeinfo>


namespace Evaluation::mix9svq {

using namespace Evaluation;
using namespace Evaluation::mixnet;

constexpr int      FeatureDim      = 64;
constexpr int      PolicyDim       = 32;
constexpr int      ValueDim        = 64;
constexpr int      FeatDWConvDim   = 32;
constexpr int      PolicyPWConvDim = 16;
constexpr int      NumHeadBucket   = 1;

template <int OutSize, int InSize>
struct StarBlockWeight
{
    // Each tile owns all its input packets so the inner loop streams consecutive weights.
    static constexpr int UpTile = 32;

    FCWeight<OutSize * 2, InSize> value_corner_up1;
    FCWeight<OutSize * 2, InSize> value_corner_up2;
    FCWeight<OutSize, OutSize>    value_corner_down;
};

struct VQMapping
{
    using RowIndex = uint16_t;

    static constexpr uint32_t    ArchHashBase = 0x84a071fe;  // Mix9sVQNet, basicns
    static constexpr const char *Name         = "mix9svq nnue";

    int16_t  rows[2][65536][FeatureDim];
    RowIndex indices[2][ShapeNum];

    RowIndex rowIndex(int mapping, uint32_t shape) const { return indices[mapping][shape]; }

    void read(std::istream &in)
    {
        for (auto &codebook : rows)
            readPackedMapping(in, codebook);
        in.read(reinterpret_cast<char *>(indices), sizeof(indices));
    }
};

struct DenseMapping
{
    using RowIndex = uint32_t;

    static constexpr uint32_t    ArchHashBase = 0x0ceabe4a;  // Mix9sNet, basicns
    static constexpr const char *Name         = "mix9s nnue";

    int16_t rows[2][ShapeNum][FeatureDim];

    RowIndex rowIndex(int, uint32_t shape) const { return shape; }

    void read(std::istream &in)
    {
        for (auto &table : rows)
            readPackedMapping(in, table);
    }
};

struct alignas(64) Head
{
    // 2  Depthwise conv
    int16_t feature_dwconv_weight[9][FeatDWConvDim];
    int16_t feature_dwconv_bias[FeatDWConvDim];

    struct HeadBucket
    {
        // 3  Policy dynamic pointwise conv
        FCWeight<PolicyDim * 2, FeatureDim> policy_pwconv_layer_l1;
        FCWeight<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>
            policy_pwconv_layer_l2;

        // 4  Value Group MLP (layer 1,2)
        StarBlockWeight<ValueDim, FeatureDim> value_corner;
        StarBlockWeight<ValueDim, FeatureDim> value_edge;
        StarBlockWeight<ValueDim, FeatureDim> value_center;
        StarBlockWeight<ValueDim, ValueDim>   value_quad;

        // 5  Value MLP (layer 1,2,3)
        FCWeight<ValueDim, FeatureDim + ValueDim * 4> value_l1;
        FCWeight<ValueDim, ValueDim>                  value_l2;
        FCWeight<4, ValueDim>                         value_l3;

        // 6  Policy output linear
        float policy_output_weight[16];
        float policy_output_bias;
        char  __padding_to_64bytes_1[44];
    } buckets[NumHeadBucket];
};

template <class Mapping>
struct Weight
{
    Mapping mapping;
    Head    head;
};

// Both serializers write the same tail, including the final 44 padding bytes.
static_assert(sizeof(Head) == 153408);

// Make sure we have proper alignment for SIMD operations
static_assert(offsetof(Head, feature_dwconv_weight) % 64 == 0);
static_assert(offsetof(Head, buckets) % 64 == 0);
static_assert(offsetof(Head::HeadBucket, value_corner) % 64 == 0);
static_assert(offsetof(Head::HeadBucket, value_l1) % 64 == 0);
static_assert(offsetof(Head::HeadBucket, policy_output_weight) % 16 == 0);
static_assert(sizeof(Head::HeadBucket) % 64 == 0);

struct alignas(64) ValueSumType
{
    static constexpr int NGroup = 3;

    std::array<int32_t, FeatureDim> global;
    std::array<int32_t, FeatureDim> group[NGroup][NGroup];
};

// Make sure we have proper alignment for SIMD operations
static_assert(offsetof(ValueSumType, global) % 64 == 0);
static_assert(offsetof(ValueSumType, group) % 64 == 0);

class Accumulator : private MixAccumulatorState<Accumulator, ValueSumType, FeatureDim, FeatDWConvDim>
{
public:
    explicit Accumulator(int boardSize) : MixAccumulatorState(boardSize) {}

    /// Init accumulator state to empty board.
    template <class Mapping>
    void clear(const Weight<Mapping> &w);
    /// Incrementally update the network state for a stone of pieceColor placed at (x, y).
    template <class Mapping>
    void move(const Weight<Mapping> &w, Color pieceColor, int x, int y, PoolMode mode);
    using MixAccumulatorState::finishDeferred;
    using MixAccumulatorState::reuseForSibling;
    using MixAccumulatorState::matchesRoot;
    using MixAccumulatorState::undo;

    /// Calculate value (win/loss/draw tuple) of current network state.
    std::tuple<float, float, float> evaluateValue(const Head &head);
    /// Calculate policy value of current network state.
    void evaluatePolicy(const Head &head, PolicyBuffer &policyBuffer);

private:
    friend MixAccumulatorState;

    template <bool FinishConv, bool Exclude = false>
    void poolBox(OutputBox   box,
                 int         firstRow,
                 int         fromVersion,
                 GroupDelta &delta,
                 OutputBox   exclude = {});

    // Each perspective owns its accumulator. All nine slots are populated together.
    const Head::HeadBucket *cachedGroupBucket = nullptr;
    alignas(Alignment) int8_t groupInput[ValueSumType::NGroup][ValueSumType::NGroup][FeatureDim];
    alignas(Alignment) int8_t groupOutput[ValueSumType::NGroup][ValueSumType::NGroup][ValueDim];

    int getBucketIndex() { return 0; }
};

}  // namespace Evaluation::mix9svq

namespace {

using namespace Evaluation::mix9svq;

template <class Mapping>
struct MixWeightLoader : WeightLoader<Weight<Mapping>>
{
    LargePagePtr<Weight<Mapping>> load(std::istream &in, Evaluation::EmptyLoadArgs) override
    {
        auto w = make_unique_large_page<Weight<Mapping>>();
        w->mapping.read(in);
        in.read(reinterpret_cast<char *>(&w->head), sizeof(w->head));

        if (in && in.peek() == std::ios::traits_type::eof()) {
            preprocess(w->head);
            return w;
        }
        else
            return nullptr;
    }

    void preprocess(Head &head)
    {
        for (int bucketIdx = 0; bucketIdx < NumHeadBucket; bucketIdx++) {
            auto &b = head.buckets[bucketIdx];
            simd::preprocessCreluInputCols<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
            simd::preprocessLinear<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
            simd::preprocessCreluInputCols<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
                b.policy_pwconv_layer_l2.weight);
            simd::preprocessDynamicWeightLinear<PolicyPWConvDim,
                                                PolicyDim,
                                                int16_t,
                                                PolicyDim * 2,
                                                0>(b.policy_pwconv_layer_l2.weight,
                                                   b.policy_pwconv_layer_l2.bias);
            simd::preprocessDynamicPack32<PolicyPWConvDim * PolicyDim, PolicyDim * 2>(
                b.policy_pwconv_layer_l2.weight, b.policy_pwconv_layer_l2.bias);
            simd::preprocessLinear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
                b.policy_pwconv_layer_l2.weight);
            preprocess(b.value_corner);
            preprocess(b.value_edge);
            preprocess(b.value_center);
            preprocess(b.value_quad);
            simd::preprocessLinear<ValueDim, FeatureDim + ValueDim * 4>(b.value_l1.weight);
            simd::preprocessLinear<ValueDim, ValueDim>(b.value_l2.weight);
            simd::preprocessLinear<4, ValueDim>(b.value_l3.weight);
        }
    }

    template <int OutSize, int InSize>
    void preprocess(StarBlockWeight<OutSize, InSize> &b)
    {
        if constexpr (IT == simd::AVX2) {
            constexpr int Tile = StarBlockWeight<OutSize, InSize>::UpTile;
            static_assert(OutSize * 2 % Tile == 0);
            auto prepare = [&](FCWeight<OutSize * 2, InSize> &up) {
                for (int row = 0; row < OutSize * 2; row += Tile) {
                    FCWeight<Tile, InSize> block;
                    for (int r = 0; r < Tile; ++r) {
                        // AVX2 signed packs operate within each 128-bit lane. Place the four
                        // low dwords of each accumulator first in the final packed byte vector.
                        const int source = row + (r % 8 / 4) * 16 + (r / 8) * 4 + r % 4;
                        std::memcpy(block.weight + r * InSize, up.weight + source * InSize, InSize);
                        block.bias[r] = up.bias[source];
                    }
                    simd::preprocessLinear<Tile, InSize>(block.weight);
                    std::memcpy(up.weight + row * InSize, block.weight, sizeof(block.weight));
                    std::memcpy(up.bias + row, block.bias, sizeof(block.bias));
                }
            };
            prepare(b.value_corner_up1);
            prepare(b.value_corner_up2);
        }
        else {
            simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up1.weight);
            simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up2.weight);
        }
        simd::preprocessLinear<OutSize, OutSize>(b.value_corner_down.weight);
    }
};

template <class Mapping>
Evaluation::WeightRegistry<StandardHeaderLoader<MixWeightLoader<Mapping>>> WeightReg;

// We can only use alignment 16 here due to a bug in the weight layout:
// policy_output_weight is only aligned to a 16-byte boundary.
using F32LSAlign16 = simd::detail::VecLoadStore<float, 16, IT>;

template <int OutSize, int InSize>
inline void
starBlock(int8_t output[OutSize], int8_t input[InSize], const StarBlockWeight<OutSize, InSize> &w)
{
    alignas(Alignment) int8_t dotsum[OutSize];
    if constexpr (IT == simd::AVX2) {
        constexpr int Tile = StarBlockWeight<OutSize, InSize>::UpTile;
        using B            = Batch<Tile, int32_t>;
        using Pack32       = simd::detail::VecPack<int32_t, int16_t, IT>;
        using Pack16       = simd::detail::VecPack<int16_t, int8_t, IT>;
        auto dotTile       = [&](int row, auto grouped) {
            typename I32Op::R a[B::NumBatch], b[B::NumBatch];
            for (int j = 0; j < B::NumBatch; ++j) {
                a[j] = I32LS::load(w.value_corner_up1.bias + row + j * B::RegWidth);
                b[j] = I32LS::load(w.value_corner_up2.bias + row + j * B::RegWidth);
            }
            if constexpr (decltype(grouped)::value) {
                // In each int16 lane the eight unsigned inputs sum to at most 256.
                // Even eight weights of -128 therefore fit without saturation.
                for (int i = 0; i < 16; i += 4) {
                    typename I32Op::R packets[4];
                    for (int k = 0; k < 4; ++k) {
                        int32_t word;
                        std::memcpy(&word, input + i + k * 16, sizeof(word));
                        packets[k] = I32Op::set1(word);
                    }
                    auto accumulate = [&](typename I32Op::R &acc, const int8_t *weights) {
                        auto pair = [&](int k) {
                            return I8Op::dot2_u7i8(packets[k], I8LS::load(weights + k * 16 * Tile));
                        };
                        auto words =
                            I16Op::add(I16Op::add(pair(0), pair(1)), I16Op::add(pair(2), pair(3)));
                        acc = I32Op::add(acc, I16Op::dot2(words, I16Op::set1(1)));
                    };
                    for (int j = 0; j < B::NumBatch; ++j) {
                        const int offset = row * InSize + i * Tile + j * B::RegWidth * 4;
                        accumulate(a[j], w.value_corner_up1.weight + offset);
                        accumulate(b[j], w.value_corner_up2.weight + offset);
                    }
                }
            }
            else {
                for (int i = 0; i < InSize; i += 4) {
                    int32_t word;
                    std::memcpy(&word, input + i, sizeof(word));
                    auto in = I32Op::set1(word);
                    for (int j = 0; j < B::NumBatch; ++j) {
                        const int offset = row * InSize + i * Tile + j * B::RegWidth * 4;
                        I8Op::dot4_u7i8_accum(a[j],
                                              in,
                                              I8LS::load(w.value_corner_up1.weight + offset));
                        I8Op::dot4_u7i8_accum(b[j],
                                              in,
                                              I8LS::load(w.value_corner_up2.weight + offset));
                    }
                }
            }
            auto quantize = [](const typename I32Op::R(&acc)[B::NumBatch]) {
                auto lo = I16Op::template srai<7>(Pack32::packs(acc[0], acc[1]));
                auto hi = I16Op::template srai<7>(Pack32::packs(acc[2], acc[3]));
                return Pack16::packs(lo, hi);
            };
            auto unsignedUp = I8Op::max(quantize(a), I8Op::setzero());
            return I16Op::template srai<7>(I8Op::dot2_u7i8(unsignedUp, quantize(b)));
        };
        auto project = [&](auto grouped) {
            for (int row = 0; row < OutSize * 2; row += 2 * Tile) {
                auto lo = dotTile(row, grouped);
                auto hi = dotTile(row + Tile, grouped);
                I8LS::store(dotsum + row / 2, Pack16::packs_permuted(lo, hi));
            }
        };
#if defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
        static_assert(InSize == 64);
        auto pairSum = [&](int offset) {
            return I8Op::dot2_u7i8(I8LS::load(input + offset), I8Op::set1(1));
        };
        auto partial = I16Op::add(pairSum(0), pairSum(32));
        auto total   = simde_mm_add_epi16(simde_mm256_castsi256_si128(partial),
                                        simde_mm256_extracti128_si256(partial, 1));
        auto exceeds = simde_mm_cmpgt_epi16(total, simde_mm_set1_epi16(256));
        if (simde_mm_movemask_epi8(exceeds) == 0)
            project(std::true_type {});
        else
#endif
            project(std::false_type {});
    }
    else {
        alignas(Alignment) int32_t upi32[OutSize * 2];
        alignas(Alignment) int8_t  up1[OutSize * 2], up2[OutSize * 2];
        simd::linear<OutSize * 2, InSize>(upi32,
                                          input,
                                          w.value_corner_up1.weight,
                                          w.value_corner_up1.bias);
        simd::crelu<OutSize * 2, 128>(up1, upi32);

        simd::linear<OutSize * 2, InSize>(upi32,
                                          input,
                                          w.value_corner_up2.weight,
                                          w.value_corner_up2.bias);
        simd::crelu<OutSize * 2, 128, true>(up2, upi32);

        simd::dot2<OutSize, 128>(dotsum, up1, up2);
    }

    alignas(Alignment) int32_t outputi32[OutSize];
#if defined(_WIN64) && (defined(_M_X64) || defined(__x86_64__)) && !defined(_M_ARM64EC) && defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
    static_assert(OutSize == 64);
    const auto zero              = I8Op::setzero();
    auto       negativeMagnitude = [&](const int8_t *x) {
        auto negatives = I8Op::min(I8LS::load(x), zero);
        return simde_mm256_sad_epu8(I8Op::sub(zero, negatives), zero);
    };
    auto sums   = simde_mm256_add_epi64(negativeMagnitude(dotsum), negativeMagnitude(dotsum + 32));
    auto halves = simde_mm_add_epi64(simde_mm256_castsi256_si128(sums),
                                     simde_mm256_extracti128_si256(sums, 1));
    int  correction =
        simde_mm_cvtsi128_si32(simde_mm_add_epi64(halves, simde_mm_srli_si128(halves, 8)));

    // For x < 0, |x| * ~w + |x| equals x * w, including w == -128.
    // The correction is common to every output. Pair products fit in signed int16
    // even when the unsigned magnitude of an input is 128.
    using B = Batch<OutSize, int32_t>;
    typename I32Op::R acc[B::NumBatch];
    for (int j = 0; j < B::NumBatch; ++j)
        acc[j] = I32Op::add(I32LS::load(w.value_corner_down.bias + j * B::RegWidth),
                            I32Op::set1(correction));
    for (int i = 0; i < OutSize; i += 4) {
        int32_t word;
        std::memcpy(&word, dotsum + i, sizeof(word));
        auto in        = I32Op::set1(word);
        auto magnitude = simde_mm256_abs_epi8(in);
        auto sign      = simde_mm256_cmpgt_epi8(zero, in);
        for (int j = 0; j < B::NumBatch; ++j) {
            auto weights =
                I8LS::load(w.value_corner_down.weight + i * OutSize + j * B::RegWidth * 4);
            auto pairs = simde_mm256_maddubs_epi16(magnitude, simde_mm256_xor_si256(weights, sign));
            acc[j]     = I32Op::add(acc[j], I16Op::dot2(pairs, I16Op::set1(1)));
        }
    }
    for (int j = 0; j < B::NumBatch; ++j)
        I32LS::store(outputi32 + j * B::RegWidth, acc[j]);
#else
    simd::linear<OutSize, OutSize, true>(outputi32,
                                         dotsum,
                                         w.value_corner_down.weight,
                                         w.value_corner_down.bias);
#endif
    simd::crelu<OutSize, 128>(output, outputi32);
}

}  // namespace

namespace Evaluation::mix9svq {

template <class Mapping>
void Accumulator::clear(const Weight<Mapping> &w)
{
    if (currentVersion == -1) {
        initializeEmptyMaps(w.head, [&](int mapping, uint32_t shape) {
            return w.mapping.rows[mapping][w.mapping.rowIndex(mapping, shape)];
        });
    }
    currentVersion = 0;
}

// New rows form a dense rectangle. Only the ancestor row needs an index lookup.
template <bool FinishConv, bool Exclude>
void Accumulator::poolBox(OutputBox   box,
                          int         firstRow,
                          int         fromVersion,
                          GroupDelta &delta,
                          OutputBox   exclude)
{
    using ConvB            = Batch<FeatDWConvDim, int16_t>;
    const auto *oldIndices = versionOuterIndexTable + fromVersion * outerBoardSize * outerBoardSize;
    for (int y = box.y0; y < box.y1; ++y, firstRow += box.x1 - box.x0) {
        const auto *indices  = oldIndices + y * outerBoardSize;
        const int   gy       = groupIndex[y - 1];
        auto        poolSpan = [&](int begin, int end) {
            for (int x = begin; x < end; ++x) {
                const auto &oldRow = mapConv[indices[x]];
                auto       &newRow = mapConv[firstRow + x - box.x0];
                auto       &group  = delta[gy][groupIndex[x - 1]];
                for (int b = 0; b < ConvB::NumBatch; ++b) {
                    const int offset = b * ConvB::RegWidth;
                    auto      oldF   = I16LS::load(oldRow.data() + offset);
                    auto      newF   = I16LS::load(newRow.data() + offset);
                    if constexpr (FinishConv) {
                        newF = I16Op::add(oldF, newF);
                        I16LS::store(newRow.data() + offset, newF);
                    }
                    auto diff        = I16Op::sub(I16Op::max(newF, I16Op::setzero()),
                                           I16Op::max(oldF, I16Op::setzero()));
                    auto [lo, hi]    = Convert<int16_t, int32_t>::convert(diff);
                    group[2 * b]     = I32Op::add(group[2 * b], lo);
                    group[2 * b + 1] = I32Op::add(group[2 * b + 1], hi);
                }
            }
        };
        if constexpr (Exclude) {
            if (y >= exclude.y0 && y < exclude.y1) {
                poolSpan(box.x0, std::min(box.x1, exclude.x0));
                poolSpan(std::max(box.x0, exclude.x1), box.x1);
                continue;
            }
        }
        poolSpan(box.x0, box.x1);
    }
}

template <class Mapping>
void Accumulator::move(const Weight<Mapping> &w, Color pieceColor, int x, int y, PoolMode mode)
{
    assert(pieceColor == BLACK || pieceColor == WHITE);

    using FeatB = Batch<FeatureDim, int16_t>;
    using ConvB = Batch<FeatDWConvDim, int16_t>;
    const auto maps = prepareMoveMaps(x, y, mode);

    using RowIndex = typename Mapping::RowIndex;
    struct OnePointChange
    {
        int8_t   x;
        int8_t   y;
        int16_t  mappingIdx;
        int16_t  oldMapIdx;
        int16_t  newMapIdx;
        RowIndex oldRowIdx;
        RowIndex newRowIdx;
    } changeTable[4 * 10];
    int changeCount = 0;
    int dPower3     = pieceColor + 1;

    // Update shape table and record changes
    const int boardSizeSub1 = boardSize - 1;
    int       newMapIdx     = maps.start.inner;
    const int center = y * boardSize + x;
    const int oldCenter = maps.inner[center];
    const int newCenter = maps.inner[center] = newMapIdx++;
    RowIndex oldCenterRow[4], newCenterRow[4];
    for (int dir = 0; dir < 4; ++dir) {
        const uint32_t oldShape = indexTable[oldCenter][dir];
        const uint32_t newShape = oldShape + dPower3 * Power3[5];
        assert(newShape < ShapeNum);
        indexTable[newCenter][dir] = newShape;
        oldCenterRow[dir] = w.mapping.rowIndex(dir / 2, oldShape);
        newCenterRow[dir] = w.mapping.rowIndex(dir / 2, newShape);
    }
    auto updateLines = [&](auto interior) {
        for (int dir = 0; dir < 4; dir++) {
            for (int dist = -5; dist <= 5; dist++) {
                if (dist == 0)
                    continue;
                int xi = x + dist * DX[dir];
                int yi = y + dist * DY[dir];

                if constexpr (!decltype(interior)::value) {
                    if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
                        continue;
                }

                int             innerIdx = boardSize * yi + xi;
                OnePointChange &c        = changeTable[changeCount++];
                c.x                      = xi;
                c.y                      = yi;
                c.mappingIdx             = dir / 2;  // 0,1 -> 0; 2,3 -> 1
                c.oldMapIdx              = maps.inner[innerIdx];
                c.newMapIdx              = newMapIdx;

                uint32_t oldShape     = indexTable[c.oldMapIdx][dir];
                indexTable[newMapIdx] = indexTable[c.oldMapIdx];
                uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * Power3[dist + 5];
                assert(newShape < ShapeNum);

                c.oldRowIdx = w.mapping.rowIndex(c.mappingIdx, oldShape);
                c.newRowIdx = w.mapping.rowIndex(c.mappingIdx, newShape);

                maps.inner[innerIdx] = newMapIdx++;
            }
        }
    };
    if (x >= 5 && y >= 5 && x + 5 < boardSize && y + 5 < boardSize)
        updateLines(std::true_type {});
    else
        updateLines(std::false_type {});

    GroupDelta vSumGroup {};

    auto accumulatePoint = [&](int xi, int yi, auto &oldFeats, auto &newFeats) {
        // Update mapConv
        for (int b = 0; b < ConvB::NumBatch; b++) {
            oldFeats[b] = I16Op::slli<2>(oldFeats[b]);  // mul 4
            newFeats[b] = I16Op::slli<2>(newFeats[b]);  // mul 4
        }
        auto scatter = [&](auto index) {
            for (int dy = 0; dy <= 2; dy++) {
                for (int dx = 0; dx <= 2; dx++) {
                    auto *convWeightBase = w.head.feature_dwconv_weight[8 - dy * 3 - dx];
                    auto *convBase       = mapConv[index(dy, dx)].data();
                    for (int b = 0; b < ConvB::NumBatch; b++) {
                        auto convW      = I16LS::load(convWeightBase + b * ConvB::RegWidth);
                        auto deltaConvF = I16Op::sub(I16Op::mulhi(convW, newFeats[b]),
                                                     I16Op::mulhi(convW, oldFeats[b]));
                        auto convPtr    = convBase + b * ConvB::RegWidth;
                        I16LS::store(convPtr, I16Op::add(I16LS::load(convPtr), deltaConvF));
                    }
                }
            }
        };
        if (xi > 0 && xi < boardSizeSub1 && yi > 0 && yi < boardSizeSub1) {
            // All nine outputs are in this move's dense rectangle.
            const int width = maps.box.x1 - maps.box.x0;
            const int first = maps.start.outer + (yi - maps.box.y0) * width + (xi - maps.box.x0);
            scatter([&](int dy, int dx) { return first + dy * width + dx; });
        }
        else {
            const auto *indices =
                maps.outer + yi * outerBoardSize + xi;
            scatter([&](int dy, int dx) { return indices[dy * outerBoardSize + dx]; });
        }

        // Update valueSum
        for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
            auto deltaF             = I16Op::sub(newFeats[b], oldFeats[b]);
            auto [deltaF0, deltaF1] = Convert<int16_t, int32_t>::convert(deltaF);

            const int offset   = 2 * b;
            auto     &vGroup   = vSumGroup[groupIndex[yi]][groupIndex[xi]];
            vGroup[offset + 0] = I32Op::add(vGroup[offset + 0], deltaF0);
            vGroup[offset + 1] = I32Op::add(vGroup[offset + 1], deltaF1);
        }
    };

    // Visit the center once, then each off-center row, with a common convolution loop.
    for (int i = -1; i < changeCount; ++i) {
        I16Op::R oldFeats[FeatB::NumBatch], newFeats[FeatB::NumBatch];
        int xi = x, yi = y;
        if (i < 0) {
            for (int b = 0; b < FeatB::NumBatch; ++b) {
                const int offset = b * FeatB::RegWidth;
                auto oldSum = I16LS::load(mapSum[oldCenter].data() + offset);
                auto newSum = oldSum;
                for (int dir = 0; dir < 4; ++dir) {
                    const auto &rows = w.mapping.rows[dir / 2];
                    newSum = I16Op::sub(newSum, I16LS::load(rows[oldCenterRow[dir]] + offset));
                    newSum = I16Op::add(newSum, I16LS::load(rows[newCenterRow[dir]] + offset));
                }
                I16LS::store(mapSum[newCenter].data() + offset, newSum);
                oldFeats[b] = I16Op::max(oldSum, I16Op::setzero());
                newFeats[b] = I16Op::max(newSum, I16Op::setzero());
            }
        }
        else {
            const OnePointChange &c = changeTable[i];
            if (i + 1 < changeCount) {
                const OnePointChange &cnext = changeTable[i + 1];
                multiPrefetch<sizeof(int16_t) * FeatureDim>(
                    w.mapping.rows[cnext.mappingIdx][cnext.oldRowIdx]);
                multiPrefetch<sizeof(int16_t) * FeatureDim>(
                    w.mapping.rows[cnext.mappingIdx][cnext.newRowIdx]);
            }

            // Update mapSum
            for (int b = 0; b < FeatB::NumBatch; b++) {
                auto oldMapFeat =
                    I16LS::load(w.mapping.rows[c.mappingIdx][c.oldRowIdx] + b * FeatB::RegWidth);
                auto newMapFeat =
                    I16LS::load(w.mapping.rows[c.mappingIdx][c.newRowIdx] + b * FeatB::RegWidth);
                oldFeats[b] = I16LS::load(mapSum[c.oldMapIdx].data() + b * FeatB::RegWidth);
                newFeats[b] = I16Op::sub(oldFeats[b], oldMapFeat);
                newFeats[b] = I16Op::add(newFeats[b], newMapFeat);
                I16LS::store(mapSum[c.newMapIdx].data() + b * FeatB::RegWidth, newFeats[b]);
                oldFeats[b] = I16Op::max(oldFeats[b], I16Op::setzero());
                newFeats[b] = I16Op::max(newFeats[b], I16Op::setzero());
            }
            xi = c.x;
            yi = c.y;
        }
        accumulatePoint(xi, yi, oldFeats, newFeats);
    }

    ++currentVersion;
    versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), maps.outerEnd};
    poolMove(mode, maps.box, vSumGroup);
}

std::tuple<float, float, float> Accumulator::evaluateValue(const Head &head)
{
    const auto &valueSum = valueSumTable[currentVersion];
    const auto &bucket   = head.buckets[getBucketIndex()];

    // convert value sum from int32 to int8
    // global feature sum
    alignas(Alignment) int8_t layer0[FeatureDim + ValueDim * 4];
    simd::crelu<FeatureDim, 256, true>(layer0, valueSum.global.data());

    const bool sameBucket = cachedGroupBucket == &bucket;
    auto evaluateGroup = [&](int y, int x, const StarBlockWeight<ValueDim, FeatureDim> &weights) {
        alignas(Alignment) int8_t input[FeatureDim];
        simd::crelu<FeatureDim, 32, true>(input, valueSum.group[y][x].data());
        auto &previous = groupInput[y][x];
        if (sameBucket && std::memcmp(input, previous, sizeof(input)) == 0)
            return;

        std::memcpy(previous, input, sizeof(input));
        starBlock<ValueDim, FeatureDim>(groupOutput[y][x], input, weights);
    };
    evaluateGroup(0, 0, bucket.value_corner);
    evaluateGroup(0, 2, bucket.value_corner);
    evaluateGroup(2, 0, bucket.value_corner);
    evaluateGroup(2, 2, bucket.value_corner);
    evaluateGroup(0, 1, bucket.value_edge);
    evaluateGroup(1, 0, bucket.value_edge);
    evaluateGroup(1, 2, bucket.value_edge);
    evaluateGroup(2, 1, bucket.value_edge);
    evaluateGroup(1, 1, bucket.value_center);
    cachedGroupBucket = &bucket;

    // average pooling
    alignas(Alignment) int8_t group2[2][2][ValueDim];
    using I8B = Batch<ValueDim, int8_t>;
    for (int b = 0; b < I8B::NumBatch; b++) {
        auto v00 = I8LS::load(groupOutput[0][0] + b * I8B::RegWidth);
        auto v01 = I8LS::load(groupOutput[0][1] + b * I8B::RegWidth);
        auto v02 = I8LS::load(groupOutput[0][2] + b * I8B::RegWidth);
        auto v10 = I8LS::load(groupOutput[1][0] + b * I8B::RegWidth);
        auto v11 = I8LS::load(groupOutput[1][1] + b * I8B::RegWidth);
        auto v12 = I8LS::load(groupOutput[1][2] + b * I8B::RegWidth);
        auto v20 = I8LS::load(groupOutput[2][0] + b * I8B::RegWidth);
        auto v21 = I8LS::load(groupOutput[2][1] + b * I8B::RegWidth);
        auto v22 = I8LS::load(groupOutput[2][2] + b * I8B::RegWidth);

        auto q00 = I8Op::avg(I8Op::avg(v00, v01), I8Op::avg(v10, v11));
        auto q01 = I8Op::avg(I8Op::avg(v01, v02), I8Op::avg(v11, v12));
        auto q10 = I8Op::avg(I8Op::avg(v10, v11), I8Op::avg(v20, v21));
        auto q11 = I8Op::avg(I8Op::avg(v11, v12), I8Op::avg(v21, v22));

        I8LS::store(group2[0][0] + b * I8B::RegWidth, q00);
        I8LS::store(group2[0][1] + b * I8B::RegWidth, q01);
        I8LS::store(group2[1][0] + b * I8B::RegWidth, q10);
        I8LS::store(group2[1][1] + b * I8B::RegWidth, q11);
    }

    // quadrant linear layer
    starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim,
                                  group2[0][0],
                                  bucket.value_quad);
    starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 1 * ValueDim,
                                  group2[0][1],
                                  bucket.value_quad);
    starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 2 * ValueDim,
                                  group2[1][0],
                                  bucket.value_quad);
    starBlock<ValueDim, ValueDim>(layer0 + FeatureDim + 3 * ValueDim,
                                  group2[1][1],
                                  bucket.value_quad);

    // linear 1
    alignas(Alignment) int32_t layer1i32[ValueDim];
    alignas(Alignment) int8_t  layer1[ValueDim];
    simd::linear<ValueDim, FeatureDim + ValueDim * 4>(layer1i32,
                                                      layer0,
                                                      bucket.value_l1.weight,
                                                      bucket.value_l1.bias);
    simd::crelu<ValueDim, 128>(layer1, layer1i32);

    // linear 2
    alignas(Alignment) int32_t layer2i32[ValueDim];
    alignas(Alignment) int8_t  layer2[ValueDim];
    simd::linear<ValueDim, ValueDim>(layer2i32,
                                     layer1,
                                     bucket.value_l2.weight,
                                     bucket.value_l2.bias);
    simd::crelu<ValueDim, 128>(layer2, layer2i32);

    // linear 3 final
    alignas(Alignment) int32_t layer3i32[4];
    simd::linear<4, ValueDim>(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

    const float scale = 1.0f / (128 * 128);
    return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

void Accumulator::evaluatePolicy(const Head &head, PolicyBuffer &policyBuffer)
{
    const auto &valueSum = valueSumTable[currentVersion];
    const auto &bucket   = head.buckets[getBucketIndex()];

    alignas(Alignment) int8_t layer0[FeatureDim];
    simd::crelu<FeatureDim, 256, true, Alignment, IT, true>(layer0, valueSum.global.data());

    // policy pwconv weight layer
    alignas(Alignment) int32_t layer1i32[PolicyDim * 2];
    alignas(Alignment) int8_t  layer1[PolicyDim * 2];
    simd::linear<PolicyDim * 2, FeatureDim>(layer1i32,
                                            layer0,
                                            bucket.policy_pwconv_layer_l1.weight,
                                            bucket.policy_pwconv_layer_l1.bias);
    simd::crelu<PolicyDim * 2, 128, false, Alignment, IT, true>(layer1, layer1i32);

    alignas(Alignment) int32_t layer2i32[PolicyPWConvDim * PolicyDim + PolicyPWConvDim];
    alignas(Alignment) int16_t pwconvWeighti16[PolicyPWConvDim * PolicyDim];
    alignas(Alignment) int32_t pwconvBiasi32[PolicyPWConvDim];
    simd::linear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
        layer2i32,
        layer1,
        bucket.policy_pwconv_layer_l2.weight,
        bucket.policy_pwconv_layer_l2.bias);
    simd::crelu<PolicyPWConvDim * PolicyDim, 1, true, Alignment, IT, true>(pwconvWeighti16, layer2i32);
    // To get pwconv bias, we need to scale the output of layer2 by 128
    {
        typedef Batch<PolicyPWConvDim, int32_t> B;
        for (int i = 0; i < B::NumBatch; i++) {
            auto data = I32LS::load(layer2i32 + PolicyPWConvDim * PolicyDim + i * B::RegWidth);
            data      = I32Op::slli<7>(data);  // scale by 128
            I32LS::store(pwconvBiasi32 + i * B::RegWidth, data);
        }
    }

    const int outerVersionIdxBase = currentVersion * outerBoardSize * outerBoardSize;
    for (int y = 0, innerIdx = 0, outerIdx = outerBoardSize + 1; y < boardSize;
         y++, outerIdx += 2) {
        for (int x = 0; x < boardSize; x++, innerIdx++, outerIdx++) {
            if (!policyBuffer.getComputeFlag(innerIdx))
                continue;

            // Get mapConv index of current version at this point
            int mapConvIdx = versionOuterIndexTable[outerVersionIdxBase + outerIdx];

            // Compute dynamic point-wise policy conv
            static_assert(PolicyDim <= FeatDWConvDim,
                          "Assume PolicyDim <= FeatDWConvDim in evaluatePolicy()!");
            alignas(Alignment) int32_t policyLayer1i32[PolicyPWConvDim];
            simd::linear<PolicyPWConvDim, PolicyDim, false, true, true>(policyLayer1i32,
                                                                        mapConv[mapConvIdx].data(),
                                                                        pwconvWeighti16,
                                                                        pwconvBiasi32);

            // Apply relu, convert to float and accumulate all channels of pwconv feature
            typedef Batch<PolicyPWConvDim, float> PWConvB;
            auto                                  policyAccum = F32Op::setzero();
            for (int i = 0; i < PWConvB::NumBatch; i++) {
                auto featI32 = I32LS::load(policyLayer1i32 + i * PWConvB::RegWidth);
                featI32      = I32Op::max(featI32, I32Op::setzero());
                auto featF32 = Convert<int32_t, float>::convert1(featI32);
                auto outputW =
                    F32LSAlign16::load(bucket.policy_output_weight + i * PWConvB::RegWidth);
                policyAccum  = F32Op::fmadd(featF32, outputW, policyAccum);
            }

            float policy           = F32Op::reduceadd(policyAccum) + bucket.policy_output_bias;
            policyBuffer(innerIdx) = policy;
        }
    }
}

template <class Mapping>
MixEvaluator<Mapping>::MixEvaluator(int                          boardSize,
                                    Rule                         rule,
                                    Numa::NumaNodeId             numaNodeId,
                                    const std::filesystem::path &blackWeightPath,
                                    const std::filesystem::path &whiteWeightPath)
    : Base(boardSize, rule, [](Weight<Mapping> *w) { WeightReg<Mapping>.unloadWeight(w); })
{
    constexpr uint32_t ArchHash = Mapping::ArchHashBase
                                  ^ (((FeatDWConvDim / 8) << 20) | ((ValueDim / 8) << 14)
                                     | ((PolicyDim / 8) << 8) | (FeatureDim / 8));
    using Loader = CompressedWrapper<StandardHeaderLoader<MixWeightLoader<Mapping>>>;
    loadWeightPair<Loader>(WeightReg<Mapping>,
                           this->weight,
                           Mapping::Name,
                           ArchHash,
                           boardSize,
                           rule,
                           numaNodeId,
                           blackWeightPath,
                           whiteWeightPath);

    this->initializeAccumulators();
}

template <class Mapping>
MixEvaluator<Mapping>::~MixEvaluator() = default;

template <class Mapping>
ValueType MixEvaluator<Mapping>::evaluateValue(const Board &board, AccLevel level)
{
    Color self = board.sideToMove();

    // Flush the side-to-move perspective before reading its value head.
    this->flushMoveCache(self);
    auto [win, loss, draw] = this->accumulator[self]->evaluateValue(this->weight[self]->head);

    return ValueType(win, loss, draw, true);
}

template <class Mapping>
void MixEvaluator<Mapping>::evaluatePolicy(const Board &board, PolicyBuffer &policyBuffer,
                                          AccLevel level)
{
    Color self = board.sideToMove();

    this->flushMoveCache(self);
    this->accumulator[self]->evaluatePolicy(this->weight[self]->head, policyBuffer);
}

template class MixEvaluator<VQMapping>;

std::unique_ptr<Evaluation::Evaluator> makeDenseEvaluator(int                          boardSize,
                                                          Rule                         rule,
                                                          Numa::NumaNodeId             numaId,
                                                          const std::filesystem::path &black,
                                                          const std::filesystem::path &white)
{
    return std::make_unique<MixEvaluator<DenseMapping>>(boardSize, rule, numaId, black, white);
}

}  // namespace Evaluation::mix9svq
