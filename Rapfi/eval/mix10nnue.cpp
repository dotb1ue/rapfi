/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2024  Rapfi developers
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

#include "mix10nnue.h"

#include "../core/compressor.h"
#include "../core/iohelper.h"
#include "../core/platform.h"
#include "../core/utils.h"
#include "../game/board.h"
#include "mixcommon.h"
#include "simdops.h"
#include "weightloader.h"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace Evaluation::mix10 {

using namespace Evaluation;
using namespace Evaluation::mixnet;

constexpr uint32_t ArchHashBase  = 0xb53b0258;
constexpr int      NumHeadBucket = 1;

template <int ConvDim>
struct PolicyDimensions
{
    static constexpr int SmallIn  = std::max(ConvDim / 2, 16);
    static constexpr int SmallOut = std::max(ConvDim / 4, 16);
    static constexpr int LargeIn  = std::max(ConvDim, 16);
    static constexpr int LargeMid = std::max(ConvDim / 2, 16);
    static constexpr int LargeOut = std::max(ConvDim / 4, 16);

    // Each dynamic convolution generates one weight per input and one bias per output.
    static constexpr int SmallParams  = SmallOut * (SmallIn + 1);
    static constexpr int LargeParams1 = LargeMid * (LargeIn + 1);
    static constexpr int LargeParams2 = LargeOut * (LargeMid + 1);
};

// Consecutive byte rows are only 32-byte aligned at width 96 on AVX512.
template <int Width>
constexpr int ByteRowAlignment = std::gcd(Width, Alignment);
template <int Width>
constexpr auto ByteRowIT = simd::getInstTypeOfWidth(IT, ByteRowAlignment<Width> * 8);

template <int FeatureDim, bool VQ>
struct Mapping;

template <int FeatureDim>
struct Mapping<FeatureDim, false>
{
    using RowIndex = uint32_t;
    int16_t table[2][ShapeNum][FeatureDim];

    const int16_t *row(int family, uint32_t shape) const { return table[family][shape]; }
    RowIndex resolve(int, uint32_t shape) const { return shape; }
    const int16_t *resolvedRow(int family, RowIndex index) const { return table[family][index]; }

    void read(std::istream &in)
    {
        for (auto &family : table)
            readPackedMapping(in, family);
    }
};

template <>
struct Mapping<96, true>
{
    using RowIndex = uint16_t;
    int16_t  codebook[2][65536][96];
    uint16_t index[2][ShapeNum];

    RowIndex       resolve(int family, uint32_t shape) const { return index[family][shape]; }
    const int16_t *resolvedRow(int family, RowIndex code) const { return codebook[family][code]; }

    const int16_t *row(int family, uint32_t shape) const
    {
        return resolvedRow(family, resolve(family, shape));
    }

    void read(std::istream &in)
    {
        for (auto &family : codebook)
            readPackedMapping(in, family);
        in.read(reinterpret_cast<char *>(index), sizeof(index));
    }
};

template <int FeatureDim, int ConvDim = 32, int ValueDim = 64>
struct alignas(64) Head
{
    using Policy = PolicyDimensions<ConvDim>;

    // 2  Depthwise conv
    int16_t feature_dwconv_weight[9][ConvDim];
    int16_t feature_dwconv_bias[ConvDim];

    // The serializer pads the value readouts and the end of each bucket to 64 bytes.
    struct alignas(64) HeadBucket
    {
        // 3  Small Policy dynamic pointwise conv
        FCWeight<ValueDim, ValueDim>                          policy_small_pwconv_weight_1;
        FCWeight<Policy::SmallParams, ValueDim>               policy_small_pwconv_weight_2;

        // 4  Large Policy dynamic pointwise conv
        FCWeight<ValueDim, ValueDim>                           policy_large_pwconv_weight_0;
        FCWeight<Policy::LargeParams1, ValueDim>               policy_large_pwconv_weight_1;
        FCWeight<Policy::LargeParams2, ValueDim>               policy_large_pwconv_weight_2;

        // 5  Small Value Head MLP (layer 1,2,3)
        FCWeight<ValueDim, FeatureDim> value_small_l1;
        FCWeight<ValueDim, ValueDim>   value_small_l2;
        FCWeight<4, ValueDim>          value_small_l3;

        // 6  Large Value Gate & Group MLP
        alignas(64) FCWeight<FeatureDim * 2, ValueDim> value_gate;
        FCWeight<ValueDim, FeatureDim>     value_corner;
        FCWeight<ValueDim, FeatureDim>     value_edge;
        FCWeight<ValueDim, FeatureDim>     value_center;
        FCWeight<ValueDim, ValueDim>       value_quad;

        // 7  Large Value Head MLP (layer 1,2,3)
        FCWeight<ValueDim, ValueDim * 5> value_l1;
        FCWeight<ValueDim, ValueDim>     value_l2;
        FCWeight<4, ValueDim>            value_l3;

        // 8  Policy output linear
        alignas(64) float policy_small_output_weight[Policy::SmallOut];
        float policy_large_output_weight[Policy::LargeOut];
        float policy_small_output_bias;
        float policy_large_output_bias;
    } buckets[NumHeadBucket];

    void preprocess();
};

// Both mapping formats use the same serialized head, including its internal padding.
static_assert(sizeof(Head<64>) == 142976);
static_assert(sizeof(Head<96>) == 155520);
static_assert(sizeof(Head<128>) == 168064);
static_assert(sizeof(Head<96, 64, 96>) == 468032);
static_assert(sizeof(Head<128, 64, 64>) == 309056);
static_assert(sizeof(Head<128, 64, 96>) == 486720);

template <int FeatureDim, bool VQ, int ConvDim, int ValueDim>
struct alignas(64) Weight
{
    using ModelHead = Head<FeatureDim, ConvDim, ValueDim>;
    using Bucket    = typename ModelHead::HeadBucket;
    static_assert(!VQ || (FeatureDim == 96 && ConvDim == 32 && ValueDim == 64));
    static_assert(offsetof(ModelHead, buckets) == 10 * ConvDim * sizeof(int16_t));
    static_assert(offsetof(Bucket, value_gate)
                  == offsetof(Bucket, value_small_l3) + sizeof(Bucket::value_small_l3) + 48);
    static_assert(offsetof(Bucket, policy_small_output_weight)
                  == offsetof(Bucket, value_l3) + sizeof(Bucket::value_l3) + 48);
    static_assert(offsetof(Bucket, policy_large_output_weight) % 64 == 0);
    static_assert(sizeof(Bucket)
                  == offsetof(Bucket, policy_large_output_bias) + sizeof(float) + 56);

    static constexpr uint32_t ArchHash =
        VQ ? 0x86c0c579
           : ArchHashBase ^ (((ValueDim / 8) << 16) | ((ConvDim / 8) << 8) | (FeatureDim / 8));

    Mapping<FeatureDim, VQ> mapping;
    ModelHead               head;  // The compact mapping's alignment gap is absent on disk.
};

template <int FeatureDim, int ValueDim = 64>
struct alignas(Alignment) ValueSumType
{
    static constexpr int NGroup = 3;

    std::array<int32_t, FeatureDim> global;
    std::array<int32_t, FeatureDim> group[NGroup][NGroup];
    std::array<int8_t, ValueDim>    small_value_feature;
    std::array<int8_t, ValueDim>    large_value_feature;
    bool                            small_value_feature_valid;
    bool                            large_value_feature_valid;
};

template <int FeatureDim, int ConvDim, int ValueDim>
class Accumulator
    : private MixAccumulatorState<Accumulator<FeatureDim, ConvDim, ValueDim>,
                                  ValueSumType<FeatureDim, ValueDim>,
                                  FeatureDim,
                                  ConvDim>
{
    using State =
        MixAccumulatorState<Accumulator, ValueSumType<FeatureDim, ValueDim>, FeatureDim, ConvDim>;
    using typename State::GroupDelta;
    using ModelHead = Head<FeatureDim, ConvDim, ValueDim>;
    using Policy    = PolicyDimensions<ConvDim>;
    using Sum       = ValueSumType<FeatureDim, ValueDim>;

public:
    explicit Accumulator(int boardSize) : State(boardSize) {}

    /// Init accumulator state to empty board.
    template <bool VQ>
    void clear(const Weight<FeatureDim, VQ, ConvDim, ValueDim> &w);
    /// Incrementally update the network state for a stone of pieceColor placed at (x, y).
    template <bool VQ>
    void move(const Weight<FeatureDim, VQ, ConvDim, ValueDim> &w,
              Color                                            pieceColor,
              int                                              x,
              int                                              y,
              PoolMode                                         mode);
    using State::finishDeferred;
    using State::matchesRoot;
    using State::reuseForSibling;
    using State::undo;

    void updateSharedSmallHead(const ModelHead &w);
    void updateSharedLargeHead(const ModelHead &w);

    /// Calculate value (win/loss/draw) and (relative) uncertainty of current network state.
    std::tuple<float, float, float, float> evaluateValueSmall(const ModelHead &w);
    /// Calculate value (win/loss/draw) and (relative) uncertainty of current network state.
    std::tuple<float, float, float, float> evaluateValueLarge(const ModelHead &w);
    /// Calculate policy value of current network state.
    void evaluatePolicySmall(const ModelHead &w, PolicyBuffer &policyBuffer);
    /// Calculate policy value of current network state.
    void evaluatePolicyLarge(const ModelHead &w, PolicyBuffer &policyBuffer);

private:
    friend State;

    template <bool FinishConv, bool Exclude = false>
    void poolBox(OutputBox   box,
                 int         firstRow,
                 int         fromVersion,
                 GroupDelta &delta,
                 OutputBox   exclude = {});

    int getBucketIndex() { return 0; }
};

template <int FeatureDim, int ConvDim, int ValueDim>
void Head<FeatureDim, ConvDim, ValueDim>::preprocess()
{
    for (auto &b : buckets) {
        simd::preprocessLinear<ValueDim, ValueDim>(b.policy_small_pwconv_weight_1.weight);
        simd::
            preprocessDynamicWeightLinear<Policy::SmallOut, Policy::SmallIn, int16_t, ValueDim, 0>(
                b.policy_small_pwconv_weight_2.weight,
                b.policy_small_pwconv_weight_2.bias);
        simd::preprocessLinear<Policy::SmallParams, ValueDim>(
            b.policy_small_pwconv_weight_2.weight);

        simd::preprocessLinear<ValueDim, ValueDim>(b.policy_large_pwconv_weight_0.weight);
        simd::
            preprocessDynamicWeightLinear<Policy::LargeMid, Policy::LargeIn, int16_t, ValueDim, 0>(
                b.policy_large_pwconv_weight_1.weight,
                b.policy_large_pwconv_weight_1.bias);
        simd::preprocessLinear<Policy::LargeParams1, ValueDim>(
            b.policy_large_pwconv_weight_1.weight);
        simd::
            preprocessDynamicWeightLinear<Policy::LargeOut, Policy::LargeMid, int16_t, ValueDim, 0>(
                b.policy_large_pwconv_weight_2.weight,
                b.policy_large_pwconv_weight_2.bias);
        simd::preprocessLinear<Policy::LargeParams2, ValueDim>(
            b.policy_large_pwconv_weight_2.weight);

        simd::preprocessLinear<ValueDim, FeatureDim>(b.value_small_l1.weight);
        simd::preprocessLinear<ValueDim, ValueDim>(b.value_small_l2.weight);
        simd::preprocessLinear<4, ValueDim, ByteRowAlignment<ValueDim>, ByteRowIT<ValueDim>>(
            b.value_small_l3.weight);

        simd::preprocessLinear<FeatureDim * 2, ValueDim>(b.value_gate.weight);
        simd::preprocessLinear<ValueDim, FeatureDim>(b.value_corner.weight);
        simd::preprocessLinear<ValueDim, FeatureDim>(b.value_edge.weight);
        simd::preprocessLinear<ValueDim, FeatureDim>(b.value_center.weight);
        simd::preprocessLinear<ValueDim, ValueDim>(b.value_quad.weight);

        simd::preprocessLinear<ValueDim, ValueDim * 5>(b.value_l1.weight);
        simd::preprocessLinear<ValueDim, ValueDim>(b.value_l2.weight);
        simd::preprocessLinear<4, ValueDim, ByteRowAlignment<ValueDim>, ByteRowIT<ValueDim>>(
            b.value_l3.weight);
    }
}

template <int FeatureDim, bool VQ, int ConvDim = 32, int ValueDim = 64>
struct Mix10WeightLoader : WeightLoader<Weight<FeatureDim, VQ, ConvDim, ValueDim>>
{
    using ModelWeight = Weight<FeatureDim, VQ, ConvDim, ValueDim>;

    LargePagePtr<ModelWeight> load(std::istream &in, EmptyLoadArgs) override
    {
        auto w = make_unique_large_page<ModelWeight>();
        w->mapping.read(in);
        if (!in.read(reinterpret_cast<char *>(&w->head), sizeof(w->head))
            || in.peek() != std::istream::traits_type::eof())
            return nullptr;

        w->head.preprocess();
        return w;
    }
};

template <int FeatureDim, bool VQ, int ConvDim = 32, int ValueDim = 64>
static WeightRegistry<StandardHeaderLoader<Mix10WeightLoader<FeatureDim, VQ, ConvDim, ValueDim>>>
    WeightReg;

#if defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
static void signedRegionAffine(int32_t                *output,
                               const int8_t           *input,
                               const FCWeight<64, 96> &layer)
{
    const auto zero = simde_mm256_setzero_si256();
    auto       sad  = zero;
    for (int i = 0; i < 96; i += 32) {
        const auto x = simde_mm256_loadu_si256(input + i);
        const auto negativeMagnitude = simde_mm256_abs_epi8(simde_mm256_min_epi8(x, zero));
        sad = simde_mm256_add_epi64(sad, simde_mm256_sad_epu8(negativeMagnitude, zero));
    }
    alignas(32) uint64_t partial[4];
    simde_mm256_storeu_si256(partial, sad);
    const auto correction = simde_mm256_set1_epi32(
        static_cast<int32_t>(partial[0] + partial[1] + partial[2] + partial[3]));

    simde__m256i sum[8];
    for (int j = 0; j < 8; ++j)
        sum[j] = simde_mm256_add_epi32(simde_mm256_loadu_si256(layer.bias + 8 * j), correction);
    for (int i = 0; i < 96; i += 4) {
        int32_t word;
        std::memcpy(&word, input + i, sizeof(word));
        const auto x         = simde_mm256_set1_epi32(word);
        const auto magnitude = simde_mm256_abs_epi8(x);
        const auto signMask  = simde_mm256_cmpgt_epi8(zero, x);
        for (int j = 0; j < 8; ++j) {
            const auto w = simde_mm256_loadu_si256(layer.weight + i * 64 + 32 * j);
            // For a negative x, |x| * ~w + |x| equals x * w, including -128.
            const auto adjusted = simde_mm256_xor_si256(w, signMask);
            const auto pair     = simde_mm256_maddubs_epi16(magnitude, adjusted);
            const auto dot      = simde_mm256_madd_epi16(pair, simde_mm256_set1_epi16(1));
            sum[j]              = simde_mm256_add_epi32(sum[j], dot);
        }
    }
    for (int j = 0; j < 8; ++j)
        simde_mm256_storeu_si256(output + 8 * j, sum[j]);
}

static void signedRegionAffineD64(int32_t                  *output,
                                  const int8_t             *input,
                                  const FCWeight<96, 128> &layer)
{
    constexpr int InSize  = 128;
    constexpr int OutSize = 96;
    constexpr int Tile    = 6;
    constexpr int Lanes   = 8;
    constexpr int Chunk  = 4;
    static_assert(OutSize % (Tile * Lanes) == 0);
    static_assert(simd::detail::Affine<OutSize, InSize, int8_t, ByteRowAlignment<InSize>, IT>::ChunkSize
                  == Chunk);

    const auto zero = simde_mm256_setzero_si256();
    auto       sad  = zero;
    for (int i = 0; i < InSize; i += 32) {
        const auto x = simde_mm256_loadu_si256(input + i);
        const auto negativeMagnitude = simde_mm256_abs_epi8(simde_mm256_min_epi8(x, zero));
        sad = simde_mm256_add_epi64(sad, simde_mm256_sad_epu8(negativeMagnitude, zero));
    }
    alignas(32) uint64_t partial[4];
    simde_mm256_storeu_si256(partial, sad);
    const auto correction = simde_mm256_set1_epi32(
        static_cast<int32_t>(partial[0] + partial[1] + partial[2] + partial[3]));
    const auto ones = simde_mm256_set1_epi16(1);

    // Each tile keeps six accumulator vectors live through the whole input.
    for (int first = 0; first < OutSize; first += Tile * Lanes) {
        simde__m256i sum[Tile];
        for (int j = 0; j < Tile; ++j)
            sum[j] = simde_mm256_add_epi32(
                simde_mm256_loadu_si256(layer.bias + first + Lanes * j), correction);
        for (int i = 0; i < InSize; i += Chunk) {
            int32_t word;
            std::memcpy(&word, input + i, sizeof(word));
            const auto x         = simde_mm256_set1_epi32(word);
            const auto magnitude = simde_mm256_abs_epi8(x);
            const auto signMask  = simde_mm256_cmpgt_epi8(zero, x);
            const auto *weights = layer.weight + i * OutSize + first * Chunk;
            for (int j = 0; j < Tile; ++j) {
                const auto w = simde_mm256_loadu_si256(weights + Lanes * Chunk * j);
                // The negative-input complement is balanced by the shared correction.
                const auto adjusted = simde_mm256_xor_si256(w, signMask);
                const auto pair     = simde_mm256_maddubs_epi16(magnitude, adjusted);
                const auto dot      = simde_mm256_madd_epi16(pair, ones);
                sum[j]              = simde_mm256_add_epi32(sum[j], dot);
            }
        }
        for (int j = 0; j < Tile; ++j)
            simde_mm256_storeu_si256(output + first + Lanes * j, sum[j]);
    }
}
#endif

template <bool SignedInput = false,
          bool NoReLU      = false,
          int  Divisor     = 128,
          bool D64Region   = false,
          int  OutSize     = 0,
          int  InSize      = 0>
inline void
linearBlock(int8_t output[], const int8_t input[], const FCWeight<OutSize, InSize> &layerWeight)
{
    alignas(Alignment) int32_t outputi32[OutSize];
#if defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
    if constexpr (SignedInput && OutSize == 64 && InSize == 96)
        signedRegionAffine(outputi32, input, layerWeight);
    else if constexpr (D64Region && SignedInput && OutSize == 96 && InSize == 128)
        signedRegionAffineD64(outputi32, input, layerWeight);
    else
#endif
        simd::linear<OutSize, InSize, SignedInput, true, false, false, ByteRowAlignment<InSize>>(
            outputi32,
            input,
            layerWeight.weight,
            layerWeight.bias);
    simd::crelu<OutSize, Divisor, NoReLU, ByteRowAlignment<OutSize>, ByteRowIT<OutSize>>(output,
                                                                                         outputi32);
}

template <int FeatureDim, int ConvDim, int ValueDim>
template <bool VQ>
void Accumulator<FeatureDim, ConvDim, ValueDim>::clear(
    const Weight<FeatureDim, VQ, ConvDim, ValueDim> &w)
{
    if (this->currentVersion == -1) {
        this->initializeEmptyMaps(w.head, [&](int mapping, uint32_t shape) {
            return w.mapping.row(mapping, shape);
        });
        this->valueSumTable[0].small_value_feature_valid = false;
        this->valueSumTable[0].large_value_feature_valid = false;
    }
    this->currentVersion = 0;
}

// New rows form a dense rectangle. Only the ancestor row needs an index lookup.
template <int FeatureDim, int ConvDim, int ValueDim>
template <bool FinishConv, bool Exclude>
void Accumulator<FeatureDim, ConvDim, ValueDim>::poolBox(OutputBox   box,
                                                         int         firstRow,
                                                         int         fromVersion,
                                                         GroupDelta &delta,
                                                         OutputBox   exclude)
{
    using ConvB = Batch<ConvDim, int16_t>;
    const auto *oldIndices =
        this->versionOuterIndexTable + fromVersion * this->outerBoardSize * this->outerBoardSize;
    auto poolRect = [&](int x0, int x1, int y0, int y1) {
        if (x0 >= x1)
            return;
        for (int y = y0; y < y1;) {
            const int gy   = this->groupIndex[y - 1];
            const int yEnd = std::min<int>(y1, this->groupEnd[gy]);
            for (int xStart = x0; xStart < x1;) {
                const int gx    = this->groupIndex[xStart - 1];
                const int xEnd  = std::min<int>(x1, this->groupEnd[gx]);
                auto     &group = delta[gy][gx];
                I32Op::R  sum[State::ConvSumBatches];
                std::copy_n(group, State::ConvSumBatches, sum);
                for (int yy = y; yy < yEnd; ++yy) {
                    const auto *indices = oldIndices + yy * this->outerBoardSize;
                    const int   row     = firstRow + (yy - box.y0) * (box.x1 - box.x0);
                    for (int x = xStart; x < xEnd; ++x) {
                        const auto &oldRow = this->mapConv[indices[x]];
                        auto       &newRow = this->mapConv[row + x - box.x0];
                        for (int b = 0; b < ConvB::NumBatch; ++b) {
                            const int offset = b * ConvB::RegWidth;
                            auto      oldF   = I16LS::load(oldRow.data() + offset);
                            auto      newF   = I16LS::load(newRow.data() + offset);
                            if constexpr (FinishConv) {
                                newF = I16Op::add(oldF, newF);
                                I16LS::store(newRow.data() + offset, newF);
                            }
                            auto diff      = I16Op::sub(I16Op::max(newF, I16Op::setzero()),
                                                   I16Op::max(oldF, I16Op::setzero()));
                            auto [lo, hi]  = Convert<int16_t, int32_t>::convert(diff);
                            sum[2 * b]     = I32Op::add(sum[2 * b], lo);
                            sum[2 * b + 1] = I32Op::add(sum[2 * b + 1], hi);
                        }
                    }
                }
                std::copy_n(sum, State::ConvSumBatches, group);
                xStart = xEnd;
            }
            y = yEnd;
        }
    };
    if constexpr (Exclude) {
        const int y0 = std::max(box.y0, exclude.y0);
        const int y1 = std::min(box.y1, exclude.y1);
        if (y0 < y1 && box.x0 < exclude.x1 && exclude.x0 < box.x1) {
            poolRect(box.x0, box.x1, box.y0, y0);
            poolRect(box.x0, exclude.x0, y0, y1);
            poolRect(exclude.x1, box.x1, y0, y1);
            poolRect(box.x0, box.x1, y1, box.y1);
            return;
        }
    }
    poolRect(box.x0, box.x1, box.y0, box.y1);
}

template <int FeatureDim, int ConvDim, int ValueDim>
template <bool VQ>
void Accumulator<FeatureDim, ConvDim, ValueDim>::move(
    const Weight<FeatureDim, VQ, ConvDim, ValueDim> &w,
    Color                                            pieceColor,
    int                                              x,
    int                                              y,
    PoolMode                                         mode)
{
    assert(pieceColor == BLACK || pieceColor == WHITE);

    using FeatB     = Batch<FeatureDim, int16_t>;
    using ConvB     = Batch<ConvDim, int16_t>;
    const auto maps = this->prepareMoveMaps(x, y, mode);

    struct OnePointChange
    {
        using RowIndex = typename Mapping<FeatureDim, VQ>::RowIndex;

        int8_t   x;
        int8_t   y;
        int16_t  mappingIdx;
        int16_t  oldMapIdx;
        int16_t  newMapIdx;
        RowIndex oldRow;
        RowIndex newRow;
    } changeTable[4 * 11];
    int changeCount = 0;
    int dPower3     = pieceColor + 1;

    // Update shape table and record changes
    const int boardSizeSub1 = this->boardSize - 1;
    int       newMapIdx     = maps.start.inner;
    constexpr bool FuseCenter = FeatureDim == 96 && ConvDim == 32;
    int            oldCenter, newCenter;
    const int16_t *oldCenterRows[4], *newCenterRows[4];
    if constexpr (FuseCenter) {
        const int center   = y * this->boardSize + x;
        oldCenter          = maps.inner[center];
        maps.inner[center] = newCenter = newMapIdx++;
        for (int dir = 0; dir < 4; ++dir) {
            const auto oldShape = this->indexTable[oldCenter][dir];
            const auto newShape = oldShape + dPower3 * Power3[5];
            assert(newShape < ShapeNum);
            this->indexTable[newCenter][dir] = newShape;
            oldCenterRows[dir]               = w.mapping.row(dir / 2, oldShape);
            newCenterRows[dir]               = w.mapping.row(dir / 2, newShape);
        }
    }
    for (int dir = 0; dir < 4; dir++) {
        for (int dist = -5; dist <= 5; dist++) {
            if (FuseCenter && dist == 0)
                continue;
            int xi = x + dist * DX[dir];
            int yi = y + dist * DY[dir];

            // branchless test: xi < 0 || xi >= boardSize || yi < 0 || yi >= boardSize
            if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
                continue;

            int             innerIdx         = this->boardSize * yi + xi;
            OnePointChange &c                = changeTable[changeCount++];
            c.x                              = xi;
            c.y                              = yi;
            c.mappingIdx                     = dir / 2;  // 0,1 -> 0; 2,3 -> 1
            c.oldMapIdx                      = maps.inner[innerIdx];
            c.newMapIdx                      = newMapIdx;
            const auto oldShape              = this->indexTable[c.oldMapIdx][dir];
            const auto newShape              = oldShape + dPower3 * Power3[dist + 5];
            assert(newShape < ShapeNum);
            c.oldRow                         = w.mapping.resolve(c.mappingIdx, oldShape);
            c.newRow                         = w.mapping.resolve(c.mappingIdx, newShape);
            this->indexTable[newMapIdx]      = this->indexTable[c.oldMapIdx];
            this->indexTable[newMapIdx][dir] = newShape;

            maps.inner[innerIdx] = newMapIdx++;
        }
    }

    GroupDelta vSumGroup {};

    // Incremental update feature sum
    for (int i = FuseCenter ? -1 : 0; i < changeCount; i++) {
        if (i + 1 < changeCount) {
            const OnePointChange &cnext = changeTable[i + 1];
            multiPrefetch<FeatureDim * sizeof(int16_t)>(
                w.mapping.resolvedRow(cnext.mappingIdx, cnext.oldRow));
            multiPrefetch<FeatureDim * sizeof(int16_t)>(
                w.mapping.resolvedRow(cnext.mappingIdx, cnext.newRow));
        }

        // Update mapSum
        I16Op::R oldFeats[FeatB::NumBatch], newFeats[FeatB::NumBatch];
        int      xi = x, yi = y;
        if (FuseCenter && i < 0) {
            // At the center the four successive scatter deltas telescope at each tap.
            for (int b = 0; b < FeatB::NumBatch; ++b) {
                const int offset = b * FeatB::RegWidth;
                oldFeats[b]      = I16LS::load(this->mapSum[oldCenter].data() + offset);
                auto sum         = oldFeats[b];
                for (int dir = 0; dir < 4; ++dir) {
                    sum = I16Op::sub(sum, I16LS::load(oldCenterRows[dir] + offset));
                    sum = I16Op::add(sum, I16LS::load(newCenterRows[dir] + offset));
                }
                newFeats[b] = sum;
                I16LS::store(this->mapSum[newCenter].data() + offset, sum);
            }
        }
        else {
            const auto &c      = changeTable[i];
            const auto *oldRow = w.mapping.resolvedRow(c.mappingIdx, c.oldRow);
            const auto *newRow = w.mapping.resolvedRow(c.mappingIdx, c.newRow);
            xi                 = c.x;
            yi                 = c.y;
            for (int b = 0; b < FeatB::NumBatch; ++b) {
                const int offset = b * FeatB::RegWidth;
                oldFeats[b]      = I16LS::load(this->mapSum[c.oldMapIdx].data() + offset);
                newFeats[b]      = I16Op::sub(oldFeats[b], I16LS::load(oldRow + offset));
                newFeats[b]      = I16Op::add(newFeats[b], I16LS::load(newRow + offset));
                I16LS::store(this->mapSum[c.newMapIdx].data() + offset, newFeats[b]);
            }
        }
        for (int b = 0; b < FeatB::NumBatch; ++b) {
            oldFeats[b] = I16Op::max(oldFeats[b], I16Op::setzero());
            newFeats[b] = I16Op::max(newFeats[b], I16Op::setzero());
        }

        // Update mapConv
        for (int b = 0; b < ConvB::NumBatch; b++) {
            oldFeats[b] = I16Op::slli<2>(oldFeats[b]);  // mul 4
            newFeats[b] = I16Op::slli<2>(newFeats[b]);  // mul 4
        }
#if defined(__linux__) && defined(__clang__) && __clang_major__ == 14 && defined(NDEBUG) \
    && defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
        // Clang 14 supports the function attribute but not the statement form below.
        auto scatter = [&](auto index) __attribute__((always_inline)) {
#else
        auto scatter = [&](auto index) {
#endif
            for (int dy = 0; dy <= 2; dy++) {
                for (int dx = 0; dx <= 2; dx++) {
                    auto *convWeightBase = w.head.feature_dwconv_weight[8 - dy * 3 - dx];
                    auto *convBase       = this->mapConv[index(dy, dx)].data();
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
            const auto index = [&](int dy, int dx) { return first + dy * width + dx; };
#if defined(__linux__) && defined(__clang__) && __clang_major__ >= 20 && defined(NDEBUG) \
    && defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
            if constexpr (FeatureDim == 96 && ConvDim == 32 && ValueDim == 64) {
                [[clang::always_inline]] scatter(index);
            }
            else
#endif
                scatter(index);
        }
        else {
            const auto *indices = maps.outer + yi * this->outerBoardSize + xi;
            const auto index = [&](int dy, int dx) {
                return indices[dy * this->outerBoardSize + dx];
            };
#if defined(__linux__) && defined(__clang__) && __clang_major__ >= 20 && defined(NDEBUG) \
    && defined(USE_AVX2) && !defined(USE_AVX512) && !defined(USE_VNNI)
            if constexpr (FeatureDim == 96 && ConvDim == 32 && ValueDim == 64) {
                [[clang::always_inline]] scatter(index);
            }
            else
#endif
                scatter(index);
        }

        // Update valueSum
        for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
            auto deltaF             = I16Op::sub(newFeats[b], oldFeats[b]);
            auto [deltaF0, deltaF1] = Convert<int16_t, int32_t>::convert(deltaF);

            const int offset   = 2 * b;
            auto     &vGroup   = vSumGroup[this->groupIndex[yi]][this->groupIndex[xi]];
            vGroup[offset + 0] = I32Op::add(vGroup[offset + 0], deltaF0);
            vGroup[offset + 1] = I32Op::add(vGroup[offset + 1], deltaF1);
        }
    }

    ++this->currentVersion;
    this->versionChangeNumTable[this->currentVersion] = {uint16_t(newMapIdx), maps.outerEnd};
    // A sibling reuses this version slot with new features.
    this->valueSumTable[this->currentVersion].small_value_feature_valid = false;
    this->valueSumTable[this->currentVersion].large_value_feature_valid = false;
    this->poolMove(mode, maps.box, vSumGroup);
}

template <int FeatureDim, int ConvDim, int ValueDim>
void Accumulator<FeatureDim, ConvDim, ValueDim>::updateSharedSmallHead(const ModelHead &w)
{
    auto       &valueSum = this->valueSumTable[this->currentVersion];
    const auto &bucket   = w.buckets[getBucketIndex()];

    if (valueSum.small_value_feature_valid)
        return;

    // global feature sum
    alignas(Alignment) int8_t layer0[FeatureDim];
    simd::crelu<FeatureDim, 256, true, ByteRowAlignment<FeatureDim>, ByteRowIT<FeatureDim>>(
        layer0,
        valueSum.global.data());

    // small value head layer 1
    alignas(Alignment) int8_t layer1[ValueDim];
    linearBlock(layer1, layer0, bucket.value_small_l1);

    // small value head layer 2
    linearBlock(valueSum.small_value_feature.data(), layer1, bucket.value_small_l2);
    valueSum.small_value_feature_valid = true;
}

template <int FeatureDim, int ConvDim, int ValueDim>
void Accumulator<FeatureDim, ConvDim, ValueDim>::updateSharedLargeHead(const ModelHead &w)
{
    auto       &valueSum = this->valueSumTable[this->currentVersion];
    const auto &bucket   = w.buckets[getBucketIndex()];

    if (valueSum.large_value_feature_valid)
        return;

    updateSharedSmallHead(w);

    alignas(Alignment) int8_t gate[FeatureDim * 2];
    linearBlock<false, true>(gate, valueSum.small_value_feature.data(), bucket.value_gate);

    alignas(Alignment) int8_t group1[Sum::NGroup][Sum::NGroup][ValueDim];
    auto projectGroup = [&](int y, int x, const FCWeight<ValueDim, FeatureDim> &projection) {
        // Keep each affine input aligned even when a feature row occupies 96 bytes.
        alignas(Alignment) int8_t pooled[FeatureDim];
        alignas(Alignment) int8_t gated[FeatureDim];
        simd::crelu<FeatureDim, 32, true, ByteRowAlignment<FeatureDim>, ByteRowIT<FeatureDim>>(
            pooled,
            valueSum.group[y][x].data());

        // Both gate halves consume the same pooled row. The second F96 output starts at byte 48.
        constexpr int Half          = FeatureDim / 2;
        constexpr int HalfAlignment = std::gcd(Half, Alignment);
        simd::dot2<Half, 128, HalfAlignment>(gated, pooled, gate);
        simd::dot2<Half, 128, HalfAlignment>(gated + Half, pooled, gate + FeatureDim);
        constexpr bool D64Region = FeatureDim == 128 && ConvDim == 64 && ValueDim == 96;
        linearBlock<true, false, 128, D64Region>(group1[y][x], gated, projection);
    };
    projectGroup(0, 0, bucket.value_corner);
    projectGroup(0, 2, bucket.value_corner);
    projectGroup(2, 0, bucket.value_corner);
    projectGroup(2, 2, bucket.value_corner);
    projectGroup(0, 1, bucket.value_edge);
    projectGroup(1, 0, bucket.value_edge);
    projectGroup(1, 2, bucket.value_edge);
    projectGroup(2, 1, bucket.value_edge);
    projectGroup(1, 1, bucket.value_center);

    // average pooling
    alignas(Alignment) int8_t group2[2][2][ValueDim];
    using I8B = simd::detail::VecBatch<ValueDim, int8_t, ByteRowIT<ValueDim>>;
    using ValueLS =
        simd::detail::VecLoadStore<int8_t, ByteRowAlignment<ValueDim>, ByteRowIT<ValueDim>>;
    using ValueOp = simd::detail::VecOp<int8_t, ByteRowIT<ValueDim>>;
    for (int b = 0; b < I8B::NumBatch; b++) {
        auto v00 = ValueLS::load(group1[0][0] + b * I8B::RegWidth);
        auto v01 = ValueLS::load(group1[0][1] + b * I8B::RegWidth);
        auto v02 = ValueLS::load(group1[0][2] + b * I8B::RegWidth);
        auto v10 = ValueLS::load(group1[1][0] + b * I8B::RegWidth);
        auto v11 = ValueLS::load(group1[1][1] + b * I8B::RegWidth);
        auto v12 = ValueLS::load(group1[1][2] + b * I8B::RegWidth);
        auto v20 = ValueLS::load(group1[2][0] + b * I8B::RegWidth);
        auto v21 = ValueLS::load(group1[2][1] + b * I8B::RegWidth);
        auto v22 = ValueLS::load(group1[2][2] + b * I8B::RegWidth);

        auto q00 = ValueOp::avg(ValueOp::avg(v00, v01), ValueOp::avg(v10, v11));
        auto q01 = ValueOp::avg(ValueOp::avg(v01, v02), ValueOp::avg(v11, v12));
        auto q10 = ValueOp::avg(ValueOp::avg(v10, v11), ValueOp::avg(v20, v21));
        auto q11 = ValueOp::avg(ValueOp::avg(v11, v12), ValueOp::avg(v21, v22));

        ValueLS::store(group2[0][0] + b * I8B::RegWidth, q00);
        ValueLS::store(group2[0][1] + b * I8B::RegWidth, q01);
        ValueLS::store(group2[1][0] + b * I8B::RegWidth, q10);
        ValueLS::store(group2[1][1] + b * I8B::RegWidth, q11);
    }

    // quadrant linear layer
    alignas(Alignment) int8_t layer0[ValueDim * 5];
    simd::copy<ValueDim, int8_t, ByteRowAlignment<ValueDim>, ByteRowIT<ValueDim>>(
        layer0,
        valueSum.small_value_feature.data());
    linearBlock(layer0 + 1 * ValueDim, group2[0][0], bucket.value_quad);
    linearBlock(layer0 + 2 * ValueDim, group2[0][1], bucket.value_quad);
    linearBlock(layer0 + 3 * ValueDim, group2[1][0], bucket.value_quad);
    linearBlock(layer0 + 4 * ValueDim, group2[1][1], bucket.value_quad);

    // linear 1, 2
    alignas(Alignment) int8_t layer1[ValueDim];
    linearBlock(layer1, layer0, bucket.value_l1);
    linearBlock(valueSum.large_value_feature.data(), layer1, bucket.value_l2);
    valueSum.large_value_feature_valid = true;
}

template <int ValueDim>
std::tuple<float, float, float, float> valueOutput(const int8_t                *input,
                                                   const FCWeight<4, ValueDim> &layer)
{
    alignas(Alignment) int32_t logits[4];
    simd::linear<4,
                 ValueDim,
                 false,
                 true,
                 false,
                 false,
                 ByteRowAlignment<ValueDim>,
                 ByteRowIT<ValueDim>>(logits, input, layer.weight, layer.bias);

    constexpr float OutScale = 1.0f / (128 * 128);
    return {logits[0] * OutScale, logits[1] * OutScale, logits[2] * OutScale, logits[3] * OutScale};
}

template <int FeatureDim, int ConvDim, int ValueDim>
std::tuple<float, float, float, float>
Accumulator<FeatureDim, ConvDim, ValueDim>::evaluateValueSmall(const ModelHead &w)
{
    updateSharedSmallHead(w);
    const auto &sum = this->valueSumTable[this->currentVersion];
    return valueOutput(sum.small_value_feature.data(), w.buckets[getBucketIndex()].value_small_l3);
}

template <int FeatureDim, int ConvDim, int ValueDim>
std::tuple<float, float, float, float>
Accumulator<FeatureDim, ConvDim, ValueDim>::evaluateValueLarge(const ModelHead &w)
{
    updateSharedLargeHead(w);
    const auto &sum = this->valueSumTable[this->currentVersion];
    return valueOutput(sum.large_value_feature.data(), w.buckets[getBucketIndex()].value_l3);
}

template <int FeatureDim, int ConvDim, int ValueDim>
void Accumulator<FeatureDim, ConvDim, ValueDim>::evaluatePolicySmall(const ModelHead &w,
                                                                     PolicyBuffer    &policyBuffer)
{
    updateSharedSmallHead(w);

    const auto &valueSum = this->valueSumTable[this->currentVersion];
    const auto &bucket   = w.buckets[getBucketIndex()];

    // policy pwconv weight layer
    alignas(Alignment) int8_t layer1[ValueDim];
    linearBlock(layer1, valueSum.small_value_feature.data(), bucket.policy_small_pwconv_weight_1);

    alignas(Alignment) int32_t layer2i32[Policy::SmallParams];
    alignas(Alignment) int16_t pwconvWeighti16[Policy::SmallOut * Policy::SmallIn];
    alignas(Alignment) int32_t pwconvBiasi32[Policy::SmallOut];
    simd::linear<Policy::SmallParams, ValueDim>(layer2i32,
                                                layer1,
                                                bucket.policy_small_pwconv_weight_2.weight,
                                                bucket.policy_small_pwconv_weight_2.bias);
    simd::crelu<Policy::SmallOut * Policy::SmallIn, 1, true>(pwconvWeighti16, layer2i32);
    // To get pwconv bias, we need to scale the output of layer2 by 128
    {
        typedef Batch<Policy::SmallOut, int32_t> B;
        for (int i = 0; i < B::NumBatch; i++) {
            auto data =
                I32LS::load(layer2i32 + Policy::SmallOut * Policy::SmallIn + i * B::RegWidth);
            data      = I32Op::slli<7>(data);  // scale by 128
            I32LS::store(pwconvBiasi32 + i * B::RegWidth, data);
        }
    }

    const int outerVersionIdxBase =
        this->currentVersion * this->outerBoardSize * this->outerBoardSize;
    for (int y = 0, innerIdx = 0, outerIdx = this->outerBoardSize + 1; y < this->boardSize;
         y++, outerIdx += 2) {
        for (int x = 0; x < this->boardSize; x++, innerIdx++, outerIdx++) {
            if (!policyBuffer.getComputeFlag(innerIdx))
                continue;

            // Get mapConv index of current version at this point
            int mapConvIdx = this->versionOuterIndexTable[outerVersionIdxBase + outerIdx];

            // Compute dynamic point-wise policy conv
            alignas(Alignment) int32_t policyLayer1i32[Policy::SmallOut];
            simd::linear<Policy::SmallOut, Policy::SmallIn, false, true, true>(
                policyLayer1i32,
                this->mapConv[mapConvIdx].data(),
                pwconvWeighti16,
                pwconvBiasi32);

            // Apply relu, convert to float and accumulate all channels of pwconv feature
            typedef Batch<Policy::SmallOut, float> PWConvB;
            auto                                policyAccum = F32Op::setzero();
            for (int i = 0; i < PWConvB::NumBatch; i++) {
                auto featI32 = I32LS::load(policyLayer1i32 + i * PWConvB::RegWidth);
                featI32      = I32Op::max(featI32, I32Op::setzero());
                auto featF32 = Convert<int32_t, float>::convert1(featI32);
                auto outputW =
                    F32LS::load(bucket.policy_small_output_weight + i * PWConvB::RegWidth);
                policyAccum = F32Op::fmadd(featF32, outputW, policyAccum);
            }

            float policy = F32Op::reduceadd(policyAccum) + bucket.policy_small_output_bias;
            policyBuffer(innerIdx) = policy;
        }
    }
}

template <int FeatureDim, int ConvDim, int ValueDim>
void Accumulator<FeatureDim, ConvDim, ValueDim>::evaluatePolicyLarge(const ModelHead &w,
                                                                     PolicyBuffer    &policyBuffer)
{
    updateSharedLargeHead(w);

    const auto &valueSum = this->valueSumTable[this->currentVersion];
    const auto &bucket   = w.buckets[getBucketIndex()];

    // policy pwconv weight layer
    alignas(Alignment) int8_t layer1[ValueDim];
    linearBlock(layer1, valueSum.large_value_feature.data(), bucket.policy_large_pwconv_weight_0);

    alignas(Alignment) int32_t layer2i32[Policy::LargeParams1];
    alignas(Alignment) int16_t pwconv1Weighti16[Policy::LargeMid * Policy::LargeIn];
    alignas(Alignment) int32_t pwconv1Biasi32[Policy::LargeMid];
    simd::linear<Policy::LargeParams1, ValueDim>(layer2i32,
                                                 layer1,
                                                 bucket.policy_large_pwconv_weight_1.weight,
                                                 bucket.policy_large_pwconv_weight_1.bias);
    simd::crelu<Policy::LargeMid * Policy::LargeIn, 1, true>(pwconv1Weighti16, layer2i32);
    // To get pwconv bias, we need to scale the output of layer2 by 128
    {
        typedef Batch<Policy::LargeMid, int32_t> B;
        for (int i = 0; i < B::NumBatch; i++) {
            auto data =
                I32LS::load(layer2i32 + Policy::LargeMid * Policy::LargeIn + i * B::RegWidth);
            data      = I32Op::slli<7>(data);  // scale by 128
            I32LS::store(pwconv1Biasi32 + i * B::RegWidth, data);
        }
    }

    alignas(Alignment) int32_t layer3i32[Policy::LargeParams2];
    alignas(Alignment) int16_t pwconv2Weighti16[Policy::LargeOut * Policy::LargeMid];
    alignas(Alignment) int32_t pwconv2Biasi32[Policy::LargeOut];
    simd::linear<Policy::LargeParams2, ValueDim>(layer3i32,
                                                 layer1,
                                                 bucket.policy_large_pwconv_weight_2.weight,
                                                 bucket.policy_large_pwconv_weight_2.bias);
    simd::crelu<Policy::LargeOut * Policy::LargeMid, 1, true>(pwconv2Weighti16, layer3i32);
    // To get pwconv bias, we need to scale the output of layer3 by 128
    {
        typedef Batch<Policy::LargeOut, int32_t> B;
        for (int i = 0; i < B::NumBatch; i++) {
            auto data =
                I32LS::load(layer3i32 + Policy::LargeOut * Policy::LargeMid + i * B::RegWidth);
            data      = I32Op::slli<7>(data);  // scale by 128
            I32LS::store(pwconv2Biasi32 + i * B::RegWidth, data);
        }
    }

    const int outerVersionIdxBase =
        this->currentVersion * this->outerBoardSize * this->outerBoardSize;
    for (int y = 0, innerIdx = 0, outerIdx = this->outerBoardSize + 1; y < this->boardSize;
         y++, outerIdx += 2) {
        for (int x = 0; x < this->boardSize; x++, innerIdx++, outerIdx++) {
            if (!policyBuffer.getComputeFlag(innerIdx))
                continue;

            // Get mapConv index of current version at this point
            int mapConvIdx = this->versionOuterIndexTable[outerVersionIdxBase + outerIdx];

            // Compute dynamic point-wise policy conv
            alignas(Alignment) int32_t policyLayer1i32[Policy::LargeMid];
            alignas(Alignment) int16_t policyLayer1i16[Policy::LargeMid];
            simd::linear<Policy::LargeMid, Policy::LargeIn, false, true, true>(
                policyLayer1i32,
                this->mapConv[mapConvIdx].data(),
                pwconv1Weighti16,
                pwconv1Biasi32);
            // Size of policyLayer1i16 may be less than 512bit width when Policy::LargeMid is only
            // 16, so we choose the maximum available instruction here for AVX512 platforms.
            constexpr auto ITPolicyLMid =
                simd::getInstTypeOfWidth(IT, Policy::LargeMid * sizeof(int16_t) * 8);
            simd::crelu<Policy::LargeMid, 128 * 128, false, Alignment, ITPolicyLMid>(
                policyLayer1i16,
                policyLayer1i32);

            alignas(Alignment) int32_t policyLayer2i32[Policy::LargeOut];
            simd::linear<Policy::LargeOut, Policy::LargeMid>(policyLayer2i32,
                                                             policyLayer1i16,
                                                             pwconv2Weighti16,
                                                             pwconv2Biasi32);

            // Apply relu, convert to float and accumulate all channels of pwconv feature
            typedef Batch<Policy::LargeOut, float> PWConvB;
            auto                                policyAccum = F32Op::setzero();
            for (int i = 0; i < PWConvB::NumBatch; i++) {
                auto featI32 = I32LS::load(policyLayer2i32 + i * PWConvB::RegWidth);
                featI32      = I32Op::max(featI32, I32Op::setzero());
                auto featF32 = Convert<int32_t, float>::convert1(featI32);
                auto outputW =
                    F32LS::load(bucket.policy_large_output_weight + i * PWConvB::RegWidth);
                policyAccum = F32Op::fmadd(featF32, outputW, policyAccum);
            }

            float policy = F32Op::reduceadd(policyAccum) + bucket.policy_large_output_bias;
            policyBuffer(innerIdx) = policy;
        }
    }
}

template <int FeatureDim, bool VQ, int ConvDim, int ValueDim>
TypedEvaluator<FeatureDim, VQ, ConvDim, ValueDim>::TypedEvaluator(
    int                          boardSize,
    Rule                         rule,
    Numa::NumaNodeId             numaId,
    const std::filesystem::path &black,
    const std::filesystem::path &white)
    : Base(boardSize, rule, [](Weight<FeatureDim, VQ, ConvDim, ValueDim> *w) {
        WeightReg<FeatureDim, VQ, ConvDim, ValueDim>.unloadWeight(w);
    })
{
    using Loader = StandardHeaderLoader<Mix10WeightLoader<FeatureDim, VQ, ConvDim, ValueDim>>;
    loadWeightPair<CompressedWrapper<Loader>>(WeightReg<FeatureDim, VQ, ConvDim, ValueDim>,
                                              this->weight,
                                              VQ ? "mix10vq nnue" : "mix10 nnue",
                                              Weight<FeatureDim, VQ, ConvDim, ValueDim>::ArchHash,
                                              boardSize,
                                              rule,
                                              numaId,
                                              black,
                                              white);
    this->initializeAccumulators();
}

template <int FeatureDim, bool VQ, int ConvDim, int ValueDim>
TypedEvaluator<FeatureDim, VQ, ConvDim, ValueDim>::~TypedEvaluator() = default;

template <int FeatureDim, bool VQ, int ConvDim, int ValueDim>
ValueType TypedEvaluator<FeatureDim, VQ, ConvDim, ValueDim>::evaluateValue(const Board &board,
                                                                           AccLevel     level)
{
    Color self = board.sideToMove();
    this->flushMoveCache(self);
    auto [win, loss, draw, _] =
        this->accumulator[self]->evaluateValueLarge(this->weight[self]->head);
    return ValueType(win, loss, draw, true);
}

template <int FeatureDim, bool VQ, int ConvDim, int ValueDim>
void TypedEvaluator<FeatureDim, VQ, ConvDim, ValueDim>::evaluatePolicy(const Board  &board,
                                                                       PolicyBuffer &policyBuffer,
                                                                       AccLevel      level)
{
    Color self = board.sideToMove();
    this->flushMoveCache(self);
    auto       &acc  = *this->accumulator[self];
    const auto &head = this->weight[self]->head;
    if (level == ACC_LEVEL_BEST || getNumPolicyAccLevel() == 1)
        acc.evaluatePolicyLarge(head, policyBuffer);
    else
        acc.evaluatePolicySmall(head, policyBuffer);
}

// A cached weight can supply its layout without reopening the file for each worker.
struct DenseLayout
{
    using Path    = std::filesystem::path;
    using Factory = std::unique_ptr<Evaluation::Evaluator>(int,
                                                           Rule,
                                                           Numa::NumaNodeId,
                                                           const Path &,
                                                           const Path &);

    uint32_t hash;
    bool (*loaded)(const Path &, int, Rule);
    Factory *make;
};

template <int FeatureDim, int ConvDim = 32, int ValueDim = 64>
constexpr DenseLayout denseLayout = {
    Weight<FeatureDim, false, ConvDim, ValueDim>::ArchHash,
    [](const DenseLayout::Path &path, int boardSize, Rule rule) {
        return WeightReg<FeatureDim, false, ConvDim, ValueDim>.hasLoadedWeight(
            path,
            {{}, boardSize, rule, path});
    },
    [](int                      boardSize,
       Rule                     rule,
       Numa::NumaNodeId         numaId,
       const DenseLayout::Path &black,
       const DenseLayout::Path &white) -> std::unique_ptr<Evaluation::Evaluator> {
        using Model = TypedEvaluator<FeatureDim, false, ConvDim, ValueDim>;
        return std::make_unique<Model>(boardSize, rule, numaId, black, white);
    },
};

std::unique_ptr<Evaluation::Evaluator> makeEvaluator(int                          boardSize,
                                                     Rule                         rule,
                                                     Numa::NumaNodeId             numaId,
                                                     const std::filesystem::path &black,
                                                     const std::filesystem::path &white,
                                                     bool                         vq)
{
    if (vq)
        return std::make_unique<TypedEvaluator<96, true>>(boardSize, rule, numaId, black, white);

    static constexpr DenseLayout layouts[] = {denseLayout<64>,
                                              denseLayout<96>,
                                              denseLayout<128>,
                                              denseLayout<96, 64, 96>,
                                              denseLayout<128, 64, 64>,
                                              denseLayout<128, 64, 96>};
    for (const auto &layout : layouts)
        if (layout.loaded(black, boardSize, rule))
            return layout.make(boardSize, rule, numaId, black, white);

    const uint32_t hash = mixnet::readMixArchHash(black);
    for (const auto &layout : layouts)
        if (layout.hash == hash)
            return layout.make(boardSize, rule, numaId, black, white);
    throw IncompatibleWeightFileError("incompatible Mix10 architecture in weight file.");
}

}  // namespace Evaluation::mix10
