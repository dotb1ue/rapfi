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
    template <class Mapping>
    void applyMoves(Color side, std::vector<MoveCache> &cache, const Weight<Mapping> &w)
    {
        if (cache.empty())
            return;
        applyMoveCache(side, cache, *this, w);
        finish(w.head.feature_dwconv_weight);
    }
    template <class Mapping>
    void move(const Weight<Mapping> &w, Color pieceColor, int x, int y);
    using MixAccumulatorState::matchesRoot;
    using MixAccumulatorState::undo;

    /// Calculate value (win/loss/draw tuple) of current network state.
    std::tuple<float, float, float> evaluateValue(const Head &head);
    /// Calculate policy value of current network state.
    void evaluatePolicy(const Head &head, PolicyBuffer &policyBuffer);

private:
    // Every ply has line shapes and sums for undo. While deferred[v] has a box,
    // the convolution and pooled sums can be recovered from the last completed base.
    struct Pending
    {
        uint16_t base;
        int8_t   x, y;
    } pending[MAX_BOARD_SIZE * MAX_BOARD_SIZE + 1];

    void finish(const Kernel &kernel);
    void poolBox(OutputBox box, int firstRow, int fromVersion, GroupDelta &delta);

    // Each perspective owns its accumulator. All nine slots are populated together.
    const Head::HeadBucket *cachedGroupBucket = nullptr;
    alignas(Alignment) int8_t groupInput[ValueSumType::NGroup][ValueSumType::NGroup][FeatureDim];
    alignas(Alignment) int8_t groupOutput[ValueSumType::NGroup][ValueSumType::NGroup][ValueDim];

    int getBucketIndex() { return 0; }
};

}  // namespace Evaluation::mix9svq

namespace {

using namespace Evaluation::mix9svq;

#ifdef USE_VNNI
constexpr bool PrebiasStarDown = IT == simd::SSE || IT == simd::AVX2 || IT == simd::AVX512;
#else
constexpr bool PrebiasStarDown = false;
#endif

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
        auto &down = b.value_corner_down;
        if constexpr (PrebiasStarDown) {
            // VPDPBUSD consumes x + 128. Cancel 128 * sum(weights) in each
            // bias modulo 2^32 before interleaving the rows.
            for (int row = 0; row < OutSize; ++row) {
                int32_t sum = 0;
                for (int col = 0; col < OutSize; ++col)
                    sum += down.weight[row * OutSize + col];
                const uint32_t bias = static_cast<uint32_t>(down.bias[row]) - 128u * sum;
                std::memcpy(&down.bias[row], &bias, sizeof(bias));
            }
        }
        simd::preprocessLinear<OutSize, OutSize>(down.weight);
    }
};

template <class Mapping>
Evaluation::WeightRegistry<StandardHeaderLoader<MixWeightLoader<Mapping>>> WeightReg;

// A rounding difference can change the integer move score. Use four lanes and
// round each product before adding it so all SIMD tiers follow the same order.
inline float policyOutput(const int32_t *features, const Head::HeadBucket &bucket)
{
    constexpr auto OutputIT = simd::getInstTypeOfWidth(IT, 128);
    using I32               = simd::detail::VecOp<int32_t, OutputIT>;
    using F32               = simd::detail::VecOp<float, OutputIT>;
    using ToFloat           = simd::detail::VecCvt<int32_t, float, OutputIT>;
    using FeatureLoad       = simd::detail::VecLoadStore<int32_t, 16, OutputIT>;
    using WeightLoad        = simd::detail::VecLoadStore<float, 16, OutputIT>;

    auto sum = F32::setzero();
    for (int i = 0; i < PolicyPWConvDim; i += 4) {
        auto x = I32::max(FeatureLoad::load(features + i), I32::setzero());
        auto w = WeightLoad::load(bucket.policy_output_weight + i);
        sum    = F32::add(sum, F32::mul(ToFloat::convert1(x), w));
    }
    return F32::reduceadd(sum) + bucket.policy_output_bias;
}

#if defined(USE_AVX512) && defined(USE_VNNI)
// Each 64-byte weight vector contributes to four positions. Processing 64
// outputs per tile keeps the 16 independent VNNI accumulators in registers.
using StarInputs  = std::array<const int8_t *, 4>;
using StarOutputs = std::array<int8_t *, 4>;

template <int OutSize>
void linear4(int32_t (&result)[4][OutSize],
             const StarInputs                  &input,
             const FCWeight<OutSize, ValueDim> &w)
{
    constexpr int Width = Batch<OutSize, int32_t>::RegWidth;
    constexpr int Tile  = 4 * Width;
    static_assert(Tile == 64 && OutSize % Tile == 0);
    for (int row = 0; row < OutSize; row += Tile) {
        I32Op::R acc[4][4];
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                acc[k][j] = I32LS::load(w.bias + row + j * Width);

        for (int i = 0; i < ValueDim; i += 4) {
            I32Op::R x[4];
            for (int k = 0; k < 4; ++k) {
                int32_t word;
                std::memcpy(&word, input[k] + i, sizeof(word));
                x[k] = I32Op::set1(word);
            }
            for (int j = 0; j < 4; ++j) {
                auto weight = I8LS::load(w.weight + i * OutSize + (row + j * Width) * 4);
                for (int k = 0; k < 4; ++k)
                    I8Op::dot4_u7i8_accum(acc[k][j], x[k], weight);
            }
        }
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 4; ++j)
                I32LS::store(result[k] + row + j * Width, acc[k][j]);
    }
}

void starBlock4(const StarOutputs                         &output,
                const StarInputs                          &input,
                const StarBlockWeight<ValueDim, ValueDim> &w)
{
    constexpr int N = ValueDim;
    static_assert(N == 64 && PrebiasStarDown);
    StarInputs                 rows;
    alignas(Alignment) int32_t up[4][N * 2], down[4][N];
    alignas(Alignment) int8_t  a[4][N * 2], b[4][N * 2], dotsum[4][N];
    linear4(up, input, w.value_corner_up1);
    for (int q = 0; q < 4; ++q)
        simd::crelu<N * 2, 128>(a[q], up[q]);
    linear4(up, input, w.value_corner_up2);
    for (int q = 0; q < 4; ++q) {
        simd::crelu<N * 2, 128, true>(b[q], up[q]);
        simd::dot2<N, 128>(dotsum[q], a[q], b[q]);
        // The loader subtracted the matching offset from the down projection bias.
        auto *bytes = reinterpret_cast<uint8_t *>(dotsum[q]);
        for (int i = 0; i < N; ++i)
            bytes[i] ^= 0x80;
        rows[q] = dotsum[q];
    }
    linear4(down, rows, w.value_corner_down);
    for (int q = 0; q < 4; ++q)
        simd::crelu<N, 128>(output[q], down[q]);
}
#endif

template <int OutSize, int InSize>
inline void starBlock(int8_t                                  output[OutSize],
                      const int8_t                            input[InSize],
                      const StarBlockWeight<OutSize, InSize> &w)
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
    if constexpr (PrebiasStarDown) {
        // Flip the sign bit to map [-128, 127] to the full unsigned byte range.
        auto *bytes = reinterpret_cast<uint8_t *>(dotsum);
        for (int i = 0; i < OutSize; ++i)
            bytes[i] ^= 0x80;
    }
    simd::linear<OutSize, OutSize, !PrebiasStarDown>(outputi32,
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
void Accumulator::poolBox(OutputBox box, int firstRow, int fromVersion, GroupDelta &delta)
{
    using ConvB            = Batch<FeatDWConvDim, int16_t>;
    const auto *oldIndices = versionOuterIndexTable + fromVersion * outerBoardSize * outerBoardSize;
    auto *const conv       = mapConv;
    for (int y = box.y0; y < box.y1; ++y, firstRow += box.x1 - box.x0) {
        const auto *indices = oldIndices + y * outerBoardSize;
        const int   gy      = groupIndex[y - 1];
        auto       *nextRow = conv + firstRow;
        for (int x = box.x0; x < box.x1; ++x) {
            const auto &oldRow = conv[indices[x]];
            auto       &newRow = *nextRow++;
            auto       &group  = delta[gy][groupIndex[x - 1]];
            for (int b = 0; b < ConvB::NumBatch; ++b) {
                const int offset = b * ConvB::RegWidth;
                auto      oldF   = I16LS::load(oldRow.data() + offset);
                auto      newF   = I16LS::load(newRow.data() + offset);

                newF = I16Op::add(oldF, newF);
                I16LS::store(newRow.data() + offset, newF);
                auto diff        = I16Op::sub(I16Op::max(newF, I16Op::setzero()),
                                       I16Op::max(oldF, I16Op::setzero()));
                auto [lo, hi]    = Convert<int16_t, int32_t>::convert(diff);
                group[2 * b]     = I32Op::add(group[2 * b], lo);
                group[2 * b + 1] = I32Op::add(group[2 * b + 1], hi);
            }
        }
    }
}

template <class Mapping>
void Accumulator::move(const Weight<Mapping> &w, Color pieceColor, int x, int y)
{
    assert(pieceColor == BLACK || pieceColor == WHITE);
    assert(currentVersion >= 0 && currentVersion < boardSize * boardSize);

    using FeatB           = Batch<FeatureDim, int16_t>;
    const int       cells = boardSize * boardSize;
    const OutputBox box {int8_t(std::max(x - 5, 1)),
                         int8_t(std::max(y - 5, 1)),
                         int8_t(std::min(x + 7, boardSize) + 1),
                         int8_t(std::min(y + 7, boardSize) + 1)};
    auto            area = [](OutputBox b) { return (b.x1 - b.x0) * (b.y1 - b.y0); };

    // A deferred prefix can also be reached by undoing to a sibling. Merge nearby
    // moves while the bounding rectangle fits in their separate row reservations.
    int             base     = currentVersion;
    OutputBox       combined = box;
    const OutputBox prev     = deferred[currentVersion];
    if (prev.x0) {
        constexpr int   MaxBatch = 5;
        const OutputBox merged {std::min(prev.x0, box.x0),
                                std::min(prev.y0, box.y0),
                                std::max(prev.x1, box.x1),
                                std::max(prev.y1, box.y1)};
        const int       ancestor = pending[currentVersion].base;
        // Once an undo exposes a long prefix again, finish it before opening another
        // branch. Otherwise every sibling would repeat the whole prefix's convolution.
        const int  length = currentVersion - ancestor;
        const bool share  = siblingUsed[currentVersion] && length >= 2;
        if (!share && area(merged) <= area(prev) + area(box) && length < MaxBatch) {
            siblingUsed[currentVersion] = true;
            base                        = ancestor;
            combined                    = merged;
        }
        else
            finish(w.head.feature_dwconv_weight);
    }
    const auto start = versionChangeNumTable[currentVersion];
    auto      *inner = versionInnerIndexTable + (currentVersion + 1) * cells;
    std::copy_n(inner - cells, cells, inner);

    using RowIndex = typename Mapping::RowIndex;
    struct OnePointChange
    {
        uint16_t oldMapIdx;
        RowIndex oldRowIdx;
        RowIndex newRowIdx;
    } changeTable[4 * 10];
    int changeCount = 0;
    int dPower3     = pieceColor + 1;

    // The center owns the first new row. Ray rows follow in changeTable order.
    const int boardSizeSub1 = boardSize - 1;
    const int center        = y * boardSize + x;
    const int oldCenter     = inner[center];
    const int newCenter     = inner[center] = start.inner;
    const int firstRayRow   = newCenter + 1;
    RowIndex  centerRow[4];
    for (int dir = 0; dir < 4; ++dir) {
        const uint32_t oldShape = indexTable[oldCenter][dir];
        const uint32_t newShape = oldShape + dPower3 * Power3[5];
        assert(newShape < ShapeNum);
        indexTable[newCenter][dir] = newShape;
        centerRow[dir]             = w.mapping.rowIndex(dir / 2, newShape);
        multiPrefetch<sizeof(int16_t) * FeatureDim>(w.mapping.rows[dir / 2][centerRow[dir]]);
    }
    const int west       = std::min(5, x);
    const int north      = std::min(5, y);
    const int east       = std::min(5, boardSizeSub1 - x);
    const int south      = std::min(5, boardSizeSub1 - y);
    auto      updateLine = [&](int dir, int stride, int left, int right) {
        for (int dist = -left; dist <= right; ++dist) {
            if (!dist)
                continue;
            const int       innerIdx  = center + dist * stride;
            const int       newMapIdx = firstRayRow + changeCount;
            OnePointChange &c         = changeTable[changeCount++];
            c.oldMapIdx               = inner[innerIdx];

            uint32_t oldShape     = indexTable[c.oldMapIdx][dir];
            indexTable[newMapIdx] = indexTable[c.oldMapIdx];
            uint32_t newShape = indexTable[newMapIdx][dir] = oldShape + dPower3 * Power3[dist + 5];
            assert(newShape < ShapeNum);

            c.oldRowIdx = w.mapping.rowIndex(dir / 2, oldShape);
            c.newRowIdx = w.mapping.rowIndex(dir / 2, newShape);

            // The old row was used by the parent. Prefetch the new row while
            // computing the remaining line shapes.
            multiPrefetch<sizeof(int16_t) * FeatureDim>(w.mapping.rows[dir / 2][c.newRowIdx]);
            inner[innerIdx] = newMapIdx;
        }
    };
    updateLine(0, 1, west, east);
    updateLine(1, boardSize, north, south);
    // Clipping changes the length of the axial prefix, but never its order.
    const int firstDiagonal = changeCount;
    updateLine(2, 1 - boardSize, std::min(west, south), std::min(east, north));
    updateLine(3, 1 + boardSize, std::min(west, north), std::min(east, south));

    // All four directions change at the center.
    for (int b = 0; b < FeatB::NumBatch; ++b) {
        const int offset = b * FeatB::RegWidth;
        auto      sum    = I16LS::load(w.mapping.rows[0][centerRow[0]] + offset);
        for (int dir = 1; dir < 4; ++dir) {
            const auto &rows = w.mapping.rows[dir / 2];
            sum              = I16Op::add(sum, I16LS::load(rows[centerRow[dir]] + offset));
        }
        I16LS::store(mapSum[newCenter].data() + offset, sum);
    }
    for (int i = 0; i < changeCount; ++i) {
        const OnePointChange &c      = changeTable[i];
        const auto           &rows   = w.mapping.rows[i >= firstDiagonal];
        const auto           *oldSum = mapSum[c.oldMapIdx].data();
        auto                 *newSum = mapSum[firstRayRow + i].data();
        for (int b = 0; b < FeatB::NumBatch; b++) {
            const int offset     = b * FeatB::RegWidth;
            auto      oldMapFeat = I16LS::load(rows[c.oldRowIdx] + offset);
            auto      newMapFeat = I16LS::load(rows[c.newRowIdx] + offset);
            auto      sum        = I16LS::load(oldSum + offset);
            sum                  = I16Op::add(I16Op::sub(sum, oldMapFeat), newMapFeat);
            I16LS::store(newSum + offset, sum);
        }
    }

    ++currentVersion;
    siblingUsed[currentVersion]           = false;
    pending[currentVersion]               = {uint16_t(base), int8_t(x), int8_t(y)};
    deferred[currentVersion]              = combined;
    const int nextOuter                   = versionChangeNumTable[base].outer + area(combined);
    versionChangeNumTable[currentVersion] = {uint16_t(firstRayRow + changeCount), uint16_t(nextOuter)};
}

void Accumulator::finish(const Kernel &kernel)
{
    const OutputBox box = deferred[currentVersion];
    if (!box.x0)
        return;

    // Union of the four affected lines per stone. Pad the rows to avoid edge
    // branches when tracing the vertical and diagonal lines.
    static_assert(MAX_BOARD_SIZE + 10 <= 32);
    const int base = pending[currentVersion].base;
    uint32_t  changed[MAX_BOARD_SIZE + 10] {};
    for (int v = base + 1; v <= currentVersion; ++v) {
        const uint32_t bit = 1u << pending[v].x;
        auto          *row = changed + pending[v].y + 5;
        row[0] |= (bit * 0x7ffu) >> 5;
        for (int d = 1; d <= 5; ++d) {
            const auto mask = bit | (bit >> d) | (bit << d);
            row[-d] |= mask;
            row[d] |= mask;
        }
    }

    // Only completed endpoints own convolution rows. The intervening versions'
    // reserved rows can be reused after undo because all descendants are dead.
    const int   cells     = boardSize * boardSize;
    const int   outerSize = outerBoardSize * outerBoardSize;
    const auto *oldInner  = versionInnerIndexTable + base * cells;
    const auto *newInner  = versionInnerIndexTable + currentVersion * cells;
    auto       *outer     = versionOuterIndexTable + currentVersion * outerSize;
    std::copy_n(versionOuterIndexTable + base * outerSize, outerSize, outer);
    const auto start = versionChangeNumTable[base];
    int        next  = start.outer;
    for (int y = box.y0; y < box.y1; ++y)
        for (int x = box.x0; x < box.x1; ++x)
            outer[y * outerBoardSize + x] = next++;
    assert(next == versionChangeNumTable[currentVersion].outer);
    std::fill_n(mapConv + start.outer, next - start.outer, std::array<int16_t, FeatDWConvDim> {});

    // The difference of separately rounded products telescopes. Apply one
    // difference per changed input, even when several moves touch that cell.
    using FeatB = Batch<FeatureDim, int16_t>;
    const MoveMaps maps {nullptr, outer, box, start, uint16_t(next)};
    GroupDelta     delta {};
    for (int y = 0; y < boardSize; ++y) {
        uint64_t bits = changed[y + 5] & ((1u << boardSize) - 1);
        while (bits) {
            const int x  = pop_lsb(bits);
            const int ij = y * boardSize + x;
            I16Op::R  oldFeats[FeatB::NumBatch], newFeats[FeatB::NumBatch];
            for (int b = 0; b < FeatB::NumBatch; ++b) {
                const int  offset = b * FeatB::RegWidth;
                const auto before = I16LS::load(mapSum[oldInner[ij]].data() + offset);
                const auto after  = I16LS::load(mapSum[newInner[ij]].data() + offset);
                oldFeats[b]       = I16Op::max(before, I16Op::setzero());
                newFeats[b]       = I16Op::max(after, I16Op::setzero());
            }
            accumulatePoint(kernel, maps, x, y, oldFeats, newFeats, delta);
        }
    }
    poolBox(box, start.outer, base, delta);
    auto &sum = valueSumTable[currentVersion];
    storeGroups<0, ValueBatch::NumBatch>(sum, valueSumTable[base], delta);
    sumGroups(sum);
    deferred[currentVersion] = {};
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
    auto       changed    = [&](int y, int x) {
        alignas(Alignment) int8_t input[FeatureDim];
        simd::crelu<FeatureDim, 32, true>(input, valueSum.group[y][x].data());
        auto &previous = groupInput[y][x];
        if (sameBucket && std::memcmp(input, previous, sizeof(input)) == 0)
            return false;
        std::memcpy(previous, input, sizeof(input));
        return true;
    };
    auto evaluateGroup = [&](int y, int x, const StarBlockWeight<ValueDim, FeatureDim> &weights) {
        if (changed(y, x))
            starBlock<ValueDim, FeatureDim>(groupOutput[y][x], groupInput[y][x], weights);
    };
#if defined(USE_AVX512) && defined(USE_VNNI)
    // Only batch groups with the same weights. Preserve the group cache on
    // larger boards, where many moves leave some quantized inputs untouched.
    auto evaluateGroups = [&](const StarBlockWeight<ValueDim, FeatureDim> &weights,
                              std::array<int, 4>                           indices) {
        StarInputs  inputs;
        StarOutputs outputs;
        int         count = 0;
        for (int k : indices) {
            const int y = k / 3, x = k % 3;
            if (changed(y, x)) {
                inputs[count]    = groupInput[y][x];
                outputs[count++] = groupOutput[y][x];
            }
        }
        if (count == 4)
            starBlock4(outputs, inputs, weights);
        else
            for (int i = 0; i < count; ++i)
                starBlock<ValueDim, FeatureDim>(outputs[i], inputs[i], weights);
    };
    evaluateGroups(bucket.value_corner, {0, 2, 6, 8});
    evaluateGroups(bucket.value_edge, {1, 3, 5, 7});
#else
    evaluateGroup(0, 0, bucket.value_corner);
    evaluateGroup(0, 2, bucket.value_corner);
    evaluateGroup(2, 0, bucket.value_corner);
    evaluateGroup(2, 2, bucket.value_corner);
    evaluateGroup(0, 1, bucket.value_edge);
    evaluateGroup(1, 0, bucket.value_edge);
    evaluateGroup(1, 2, bucket.value_edge);
    evaluateGroup(2, 1, bucket.value_edge);
#endif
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
#if defined(USE_AVX512) && defined(USE_VNNI)
    StarInputs  inputs;
    StarOutputs outputs;
    for (int k = 0; k < 4; ++k) {
        inputs[k]  = group2[k / 2][k % 2];
        outputs[k] = layer0 + FeatureDim + k * ValueDim;
    }
    starBlock4(outputs, inputs, bucket.value_quad);
#else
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
#endif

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
    for (int y = 0; y < boardSize; ++y) {
        uint64_t bits = policyBuffer.computeRow(y);
        while (bits) {
            const int x        = pop_lsb(bits);
            const int innerIdx = y * boardSize + x;
            const int outerIdx = (y + 1) * outerBoardSize + x + 1;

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

            policyBuffer(innerIdx) = policyOutput(policyLayer1i32, bucket);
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
