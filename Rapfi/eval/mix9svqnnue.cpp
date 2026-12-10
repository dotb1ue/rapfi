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
#include <array>
#include <cmath>
#include <cstring>


namespace Evaluation::mix9svq {

using namespace Evaluation;
using namespace Evaluation::mixnet;

constexpr uint32_t ArchHashBase    = 0x84a071fe;
constexpr int      FeatureDim      = 64;
constexpr int      PolicyDim       = 32;
constexpr int      ValueDim        = 64;
constexpr int      FeatDWConvDim   = 32;
constexpr int      PolicyPWConvDim = 16;
constexpr int      NumHeadBucket   = 1;

template <int OutSize, int InSize>
struct StarBlockWeight
{
    FCWeight<OutSize * 2, InSize> value_corner_up1;
    FCWeight<OutSize * 2, InSize> value_corner_up2;
    FCWeight<OutSize, OutSize>    value_corner_down;
};

struct alignas(64) Weight
{
    // 1  mapping layer
    int16_t  codebook[2][65536][FeatureDim];
    uint16_t mapping_index[2][ShapeNum];
    char     __padding_to_64bytes_0[36];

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

// Make sure we have proper alignment for SIMD operations
static_assert(offsetof(Weight, feature_dwconv_weight) % 64 == 0);
static_assert(offsetof(Weight, buckets) % 64 == 0);
static_assert(offsetof(Weight::HeadBucket, value_corner) % 64 == 0);
static_assert(offsetof(Weight::HeadBucket, value_l1) % 64 == 0);
static_assert(offsetof(Weight::HeadBucket, policy_output_weight) % 16 == 0);
static_assert(sizeof(Weight::HeadBucket) % 64 == 0);

struct alignas(64) ValueSumType
{
    static constexpr int NGroup = 3;

    std::array<int32_t, FeatureDim> group[NGroup][NGroup];
};

// Make sure we have proper alignment for SIMD operations
static_assert(offsetof(ValueSumType, group) % 64 == 0);

class Accumulator : private MixAccumulatorState<ValueSumType, FeatureDim, FeatDWConvDim>
{
public:
    explicit Accumulator(int boardSize) : MixAccumulatorState(boardSize)
    {
        deltaConv = MemAlloc::alignedArrayAlloc<std::array<int16_t, FeatDWConvDim>, Alignment>(
            outerBoardSize * outerBoardSize);
        std::memset(deltaConv, 0, sizeof(deltaConv[0]) * outerBoardSize * outerBoardSize);

        // Precompute inclusive 1-based outer coordinate spans matching groupIndex[].
        int size1          = (boardSize / 3) + (boardSize % 3 == 2);
        int size2          = (boardSize / 3) * 2 + (boardSize % 3 > 0);
        groupOuterStart[0] = 1;
        groupOuterEnd[0]   = size1;
        groupOuterStart[1] = size1 + 1;
        groupOuterEnd[1]   = size2;
        groupOuterStart[2] = size2 + 1;
        groupOuterEnd[2]   = boardSize;
    }

    ~Accumulator() { MemAlloc::alignedFree(deltaConv); }

    /// Init accumulator state to empty board.
    void clear(const Weight &w);
    /// Incrementally update the network state for a stone of pieceColor placed at (x, y).
    void move(const Weight &w, Color pieceColor, int x, int y);
    using MixAccumulatorState::undo;

    /// Calculate value (win/loss/draw tuple) of current network state.
    std::tuple<float, float, float> evaluateValue(const Weight &w);
    /// Calculate policy value of current network state.
    void evaluatePolicy(const Weight &w, PolicyBuffer &policyBuffer);

private:
    /// Persistent scratchpad for per-move 3x3 depthwise-conv deltas. Interior cells
    /// [1..boardSize]^2 are guaranteed zero between moves because commit clears each
    /// touched interior cell immediately on read; border padding cells are write-only.
    std::array<int16_t, FeatDWConvDim> *deltaConv;
    int                                 groupOuterStart[ValueSumType::NGroup];
    int                                 groupOuterEnd[ValueSumType::NGroup];

    int getBucketIndex() { return 0; }
};

}  // namespace Evaluation::mix9svq

namespace {

using namespace Evaluation::mix9svq;

constexpr int RayRadius      = 5;
constexpr int ConvBoxRadius  = RayRadius + 1;
constexpr int ConvBoxSpan    = 2 * ConvBoxRadius + 1;
constexpr int FastBoardDim   = 15;
constexpr int FastOuterDim   = FastBoardDim + 2;
constexpr int ValueGroupGrid = ValueSumType::NGroup;
constexpr int FastGroupSpan  = FastBoardDim / ValueGroupGrid;
constexpr int NumValueGroups = ValueGroupGrid * ValueGroupGrid;
constexpr int FastGroupCells = FastGroupSpan * FastGroupSpan;
static_assert(FastBoardDim % ValueGroupGrid == 0);
static_assert(FastGroupCells <= 32);

// Cells in the 13x13 local delta box reachable by the 3x3 depthwise convolution
// of any cell along the 4 star rays of radius 5 around the move.
constexpr auto TouchedConvMask = []() {
    std::array<uint16_t, ConvBoxSpan> mask {};
    for (int ly = 0; ly < ConvBoxSpan; ++ly) {
        const int ry = ly - ConvBoxRadius;
        uint16_t  m  = 0;
        for (int lx = 0; lx < ConvBoxSpan; ++lx) {
            const int rx = lx - ConvBoxRadius;
            const int ax = rx < 0 ? -rx : rx;
            const int ay = ry < 0 ? -ry : ry;
            const int ad = (rx - ry) < 0 ? (ry - rx) : (rx - ry);
            const int as = (rx + ry) < 0 ? -(rx + ry) : (rx + ry);
            if (ax <= 1 || ay <= 1 || ad <= 2 || as <= 2)
                m |= uint16_t(1u << lx);
        }
        mask[ly] = m;
    }
    return mask;
}();

// Precomputed 25-bit reachability masks per 5x5 value-sum group for every 15x15 move square.
// Packing all 5 rows of a group into one uint32_t lets the 15x15 commit loop scan each group
// in a single tight bit-scan instead of nesting short row loops.
constexpr auto TouchedGroupMasks15 = []() {
    std::array<std::array<uint32_t, NumValueGroups>, FastBoardDim * FastBoardDim> tbl {};
    for (int y = 0; y < FastBoardDim; ++y) {
        for (int x = 0; x < FastBoardDim; ++x) {
            const int bx0 = x - RayRadius;
            const int by0 = y - RayRadius;
            for (int gi = 0; gi < ValueGroupGrid; ++gi) {
                for (int gj = 0; gj < ValueGroupGrid; ++gj) {
                    uint32_t mask = 0;
                    for (int dy = 0; dy < FastGroupSpan; ++dy) {
                        const int yi = gi * FastGroupSpan + 1 + dy;
                        const int ly = yi - by0;
                        if (ly < 0 || ly >= ConvBoxSpan)
                            continue;
                        for (int dx = 0; dx < FastGroupSpan; ++dx) {
                            const int xi = gj * FastGroupSpan + 1 + dx;
                            const int lx = xi - bx0;
                            if (lx < 0 || lx >= ConvBoxSpan)
                                continue;
                            if (TouchedConvMask[ly] & (1u << lx))
                                mask |= (1u << (dy * FastGroupSpan + dx));
                        }
                    }
                    tbl[y * FastBoardDim + x][gi * ValueGroupGrid + gj] = mask;
                }
            }
        }
    }
    return tbl;
}();

constexpr auto GroupBitToOuterOff15 = []() {
    std::array<uint8_t, FastGroupCells> off {};
    for (int dy = 0; dy < FastGroupSpan; ++dy)
        for (int dx = 0; dx < FastGroupSpan; ++dx)
            off[dy * FastGroupSpan + dx] = static_cast<uint8_t>(dy * FastOuterDim + dx);
    return off;
}();

constexpr auto GroupBaseOuter15 = []() {
    std::array<int, NumValueGroups> base {};
    for (int gi = 0; gi < ValueGroupGrid; ++gi)
        for (int gj = 0; gj < ValueGroupGrid; ++gj)
            base[gi * ValueGroupGrid + gj] =
                (gi * FastGroupSpan + 1) * FastOuterDim + (gj * FastGroupSpan + 1);
    return base;
}();

struct Mix9svqWeightLoader : WeightLoader<mix9svq::Weight>
{
    LargePagePtr<Weight> load(std::istream &in, Evaluation::EmptyLoadArgs args)
    {
        auto w = make_unique_large_page<Weight>();

        read_compressed_mapping(in, *w);
        in.read(reinterpret_cast<char *>(&w->feature_dwconv_weight[0][0]),
                sizeof(w->feature_dwconv_weight));
        in.read(reinterpret_cast<char *>(&w->feature_dwconv_bias[0]),
                sizeof(w->feature_dwconv_bias));
        for (int headIdx = 0; headIdx < NumHeadBucket; headIdx++)
            in.read(reinterpret_cast<char *>(&w->buckets[headIdx]), sizeof(w->buckets[headIdx]));

        if (in && in.peek() == std::ios::traits_type::eof()) {
            preprocess(*w);
            return w;
        }
        else
            return nullptr;
    }

    void read_compressed_mapping(std::istream &in, Weight &w)
    {
        // Read the feature codebook (each codebook is its own 10-bit packed stream)
        for (int mappingIdx = 0; mappingIdx < arraySize(w.codebook); mappingIdx++) {
            auto &codebook = w.codebook[mappingIdx];

            PackedSignedIntStream<10> stream;
            for (int i = 0; i < arraySize(codebook); i++)
                for (int j = 0; j < FeatureDim; j++)
                    codebook[i][j] = stream.next(in);
        }

        // Read the codebook index
        in.read(reinterpret_cast<char *>(&w.mapping_index[0][0]), sizeof(w.mapping_index));
    }

    void preprocess(Weight &w)
    {
        for (int bucketIdx = 0; bucketIdx < NumHeadBucket; bucketIdx++) {
            auto &b = w.buckets[bucketIdx];
            simd::preprocessCreluInputCols<PolicyDim * 2, FeatureDim>(
                b.policy_pwconv_layer_l1.weight);
            simd::preprocessLinear<PolicyDim * 2, FeatureDim>(b.policy_pwconv_layer_l1.weight);
            simd::preprocessCreluInputCols<PolicyPWConvDim * PolicyDim + PolicyPWConvDim,
                                           PolicyDim * 2>(b.policy_pwconv_layer_l2.weight);
            simd::preprocessDynamicWeightLinear<PolicyPWConvDim,
                                                PolicyDim,
                                                int16_t,
                                                PolicyDim * 2,
                                                0>(b.policy_pwconv_layer_l2.weight,
                                                   b.policy_pwconv_layer_l2.bias);
            simd::preprocessDynamicPack32<PolicyPWConvDim * PolicyDim, PolicyDim * 2>(
                b.policy_pwconv_layer_l2.weight,
                b.policy_pwconv_layer_l2.bias);
            simd::preprocessLinear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
                b.policy_pwconv_layer_l2.weight);
            preprocess(b.value_corner);
            preprocess(b.value_edge);
            preprocess(b.value_center);
            preprocess(b.value_quad);
            simd::preprocessCreluInputCols<ValueDim, FeatureDim + ValueDim * 4>(b.value_l1.weight);
            simd::preprocessCreluInputCols<ValueDim, ValueDim>(b.value_l2.weight);
            simd::preprocessCreluInputCols<4, ValueDim>(b.value_l3.weight);
            simd::preprocessLinear<ValueDim, FeatureDim + ValueDim * 4>(b.value_l1.weight);
            simd::preprocessLinear<ValueDim, ValueDim>(b.value_l2.weight);
            simd::preprocessLinear<4, ValueDim>(b.value_l3.weight);
        }
    }

    template <int OutSize, int InSize>
    void preprocess(StarBlockWeight<OutSize, InSize> &b)
    {
        simd::preprocessCreluInputCols<OutSize * 2, InSize>(b.value_corner_up1.weight);
        simd::preprocessCreluInputCols<OutSize * 2, InSize>(b.value_corner_up2.weight);
        simd::preprocessDot2InputCols<OutSize, OutSize>(b.value_corner_down.weight);
        simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up1.weight);
        simd::preprocessLinear<OutSize * 2, InSize>(b.value_corner_up2.weight);
        simd::preprocessLinearSigned<OutSize, OutSize>(b.value_corner_down.weight,
                                                       b.value_corner_down.bias);
    }
};

static Evaluation::WeightRegistry<StandardHeaderLoader<Mix9svqWeightLoader>> WeightReg;

// We can only use alignment 16 here due to a bug in the weight layout:
// policy_output_weight is only aligned to a 16-byte boundary.
using F32LSAlign16 = simd::detail::VecLoadStore<float, 16, IT>;

#ifdef USE_AVX512
FORCE_INLINE __m512i
pack4I32ToI8NoPerm(__m512i a0, __m512i a1, __m512i a2, __m512i a3, bool doRelu)
{
    __m512i p01 = _mm512_srai_epi16(_mm512_packs_epi32(a0, a1), 7);
    __m512i p23 = _mm512_srai_epi16(_mm512_packs_epi32(a2, a3), 7);
    __m512i res = _mm512_packs_epi16(p01, p23);
    if (doRelu)
        res = _mm512_max_epi8(res, _mm512_setzero_si512());
    return res;
}

FORCE_INLINE void scorePolicy4_avx512(float  *dst,
                                      __m512i a0,
                                      __m512i a1,
                                      __m512i a2,
                                      __m512i a3,
                                      __m512  outW,
                                      __m128  outBias4)
{
    const __m512i zero  = _mm512_setzero_si512();
    auto          to128 = [&](__m512i a) -> __m128 {
        __m512 f  = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_max_epi32(a, zero)), outW);
        __m256 f8 = _mm256_add_ps(_mm512_castps512_ps256(f), _mm512_extractf32x8_ps(f, 1));
        return _mm_add_ps(_mm256_castps256_ps128(f8), _mm256_extractf128_ps(f8, 1));
    };
    __m128 r0 = to128(a0);
    __m128 r1 = to128(a1);
    __m128 r2 = to128(a2);
    __m128 r3 = to128(a3);
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    // Exact IEEE-754 order matching _mm512_reduce_add_ps: (L0 + L2) + (L1 + L3).
    __m128 s = _mm_add_ps(_mm_add_ps(r0, r2), _mm_add_ps(r1, r3));
    _mm_storeu_ps(dst, _mm_add_ps(s, outBias4));
}
#endif

template <int OutSize, int InSize>
inline void
starBlock(int8_t output[OutSize], int8_t input[InSize], const StarBlockWeight<OutSize, InSize> &w)
{
#ifdef USE_AVX512
    if constexpr (IT == simd::AVX512 && OutSize == 64 && InSize == 64) {
        using AccOp             = simd::detail::LinearAcc<simd::AVX512>;
        constexpr int NumChunks = 16;

        // Fuse up1 (8 ZMMs) + up2 (8 ZMMs) into one 16-accumulator pass over input.
        AccOp::R u1[8], u2[8];
        for (int t = 0; t < 8; ++t) {
            u1[t] = AccOp::fromI32(_mm512_load_si512(w.value_corner_up1.bias + t * 16));
            u2[t] = AccOp::fromI32(_mm512_load_si512(w.value_corner_up2.bias + t * 16));
        }
        for (int i = 0; i < NumChunks; ++i) {
            int32_t packed;
            std::memcpy(&packed, input + i * 4, 4);
            __m512i       in0    = _mm512_set1_epi32(packed);
            const int8_t *w1Base = w.value_corner_up1.weight + i * 128 * 4;
            const int8_t *w2Base = w.value_corner_up2.weight + i * 128 * 4;
            for (int t = 0; t < 8; ++t) {
                AccOp::dot4_u7i8(u1[t], in0, _mm512_load_si512(w1Base + t * 64));
                AccOp::dot4_u7i8(u2[t], in0, _mm512_load_si512(w2Base + t * 64));
            }
        }
        __m512i up1Lo = pack4I32ToI8NoPerm(AccOp::toI32(u1[0]),
                                           AccOp::toI32(u1[1]),
                                           AccOp::toI32(u1[2]),
                                           AccOp::toI32(u1[3]),
                                           true);
        __m512i up1Hi = pack4I32ToI8NoPerm(AccOp::toI32(u1[4]),
                                           AccOp::toI32(u1[5]),
                                           AccOp::toI32(u1[6]),
                                           AccOp::toI32(u1[7]),
                                           true);
        __m512i up2Lo = pack4I32ToI8NoPerm(AccOp::toI32(u2[0]),
                                           AccOp::toI32(u2[1]),
                                           AccOp::toI32(u2[2]),
                                           AccOp::toI32(u2[3]),
                                           false);
        __m512i up2Hi = pack4I32ToI8NoPerm(AccOp::toI32(u2[4]),
                                           AccOp::toI32(u2[5]),
                                           AccOp::toI32(u2[6]),
                                           AccOp::toI32(u2[7]),
                                           false);

        __m512i            d0 = _mm512_srai_epi16(_mm512_maddubs_epi16(up1Lo, up2Lo), 7);
        __m512i            d1 = _mm512_srai_epi16(_mm512_maddubs_epi16(up1Hi, up2Hi), 7);
        alignas(64) int8_t dotsum[64];
        _mm512_store_si512(dotsum, _mm512_packs_epi16(d0, d1));

        [[maybe_unused]] const __m512i signFlip = _mm512_set1_epi8(static_cast<char>(0x80));
        AccOp::R da0 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 0));
        AccOp::R da1 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 16));
        AccOp::R da2 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 32));
        AccOp::R da3 = AccOp::fromI32(_mm512_load_si512(w.value_corner_down.bias + 48));
        const int8_t *dw = w.value_corner_down.weight;
        for (int i = 0; i < NumChunks; ++i) {
            int32_t packed;
            std::memcpy(&packed, dotsum + i * 4, 4);
            __m512i in0 = _mm512_set1_epi32(packed);
            if constexpr (simd::UsePrebiasedSigned<simd::AVX512>) {
                in0 = _mm512_xor_si512(in0, signFlip);
                AccOp::dot4_u7i8(da0, in0, _mm512_load_si512(dw + 0));
                AccOp::dot4_u7i8(da1, in0, _mm512_load_si512(dw + 64));
                AccOp::dot4_u7i8(da2, in0, _mm512_load_si512(dw + 128));
                AccOp::dot4_u7i8(da3, in0, _mm512_load_si512(dw + 192));
            }
            else {
                AccOp::dot4_i8i8(da0, in0, _mm512_load_si512(dw + 0));
                AccOp::dot4_i8i8(da1, in0, _mm512_load_si512(dw + 64));
                AccOp::dot4_i8i8(da2, in0, _mm512_load_si512(dw + 128));
                AccOp::dot4_i8i8(da3, in0, _mm512_load_si512(dw + 192));
            }
            dw += 64 * 4;
        }
        _mm512_store_si512(output,
                           pack4I32ToI8NoPerm(AccOp::toI32(da0),
                                              AccOp::toI32(da1),
                                              AccOp::toI32(da2),
                                              AccOp::toI32(da3),
                                              true));
        return;
    }
#endif
    alignas(Alignment) int32_t upi32[OutSize * 2];
    alignas(Alignment) int8_t  up1[OutSize * 2], up2[OutSize * 2];
    simd::linear<OutSize * 2, InSize>(upi32,
                                      input,
                                      w.value_corner_up1.weight,
                                      w.value_corner_up1.bias);
    simd::crelu<OutSize * 2, 128, false, Alignment, IT, true>(up1, upi32);

    simd::linear<OutSize * 2, InSize>(upi32,
                                      input,
                                      w.value_corner_up2.weight,
                                      w.value_corner_up2.bias);
    simd::crelu<OutSize * 2, 128, true, Alignment, IT, true>(up2, upi32);

    alignas(Alignment) int8_t dotsum[OutSize];
    simd::dot2<OutSize, 128, Alignment, IT, true>(dotsum, up1, up2);

    alignas(Alignment) int32_t outputi32[OutSize];
    simd::linear<OutSize,
                 OutSize,
                 true,
                 true,
                 false,
                 false,
                 Alignment,
                 IT,
                 int32_t,
                 int8_t,
                 simd::UsePrebiasedSigned<IT>>(outputi32,
                                               dotsum,
                                               w.value_corner_down.weight,
                                               w.value_corner_down.bias);
    simd::crelu<OutSize, 128, false, Alignment, IT, true>(output, outputi32);
}

template <int OutSize, int InSize>
inline void starBlock4(int8_t                                *out0,
                       int8_t                                *out1,
                       int8_t                                *out2,
                       int8_t                                *out3,
                       int8_t                                *in0,
                       int8_t                                *in1,
                       int8_t                                *in2,
                       int8_t                                *in3,
                       const StarBlockWeight<OutSize, InSize> &w)
{
    if constexpr (IT == simd::AVX512 || (IT == simd::AVX2 && simd::HasVnni)) {
        alignas(Alignment) int32_t upi32[4][OutSize * 2];
        alignas(Alignment) int8_t  up1[4][OutSize * 2];
        alignas(Alignment) int8_t  up2[4][OutSize * 2];

        int32_t *const      upOut[4] = {upi32[0], upi32[1], upi32[2], upi32[3]};
        const int8_t *const inAll[4] = {in0, in1, in2, in3};

        simd::linearBatch<4, OutSize * 2, InSize>(upOut,
                                                  inAll,
                                                  w.value_corner_up1.weight,
                                                  w.value_corner_up1.bias);
        for (int k = 0; k < 4; ++k)
            simd::crelu<OutSize * 2, 128, false, Alignment, IT, true>(up1[k], upi32[k]);

        simd::linearBatch<4, OutSize * 2, InSize>(upOut,
                                                  inAll,
                                                  w.value_corner_up2.weight,
                                                  w.value_corner_up2.bias);
        for (int k = 0; k < 4; ++k)
            simd::crelu<OutSize * 2, 128, true, Alignment, IT, true>(up2[k], upi32[k]);

        alignas(Alignment) int8_t dotsum[4][OutSize];
        for (int k = 0; k < 4; ++k)
            simd::dot2<OutSize, 128, Alignment, IT, true>(dotsum[k], up1[k], up2[k]);

        alignas(Alignment) int32_t outputi32[4][OutSize];
        int32_t *const      downOut[4] = {outputi32[0], outputi32[1], outputi32[2], outputi32[3]};
        const int8_t *const downIn[4]  = {dotsum[0], dotsum[1], dotsum[2], dotsum[3]};
        simd::linearBatch<4,
                          OutSize,
                          OutSize,
                          true,
                          true,
                          false,
                          false,
                          simd::UsePrebiasedSigned<IT>>(downOut,
                                                        downIn,
                                                        w.value_corner_down.weight,
                                                        w.value_corner_down.bias);

        simd::crelu<OutSize, 128, false, Alignment, IT, true>(out0, outputi32[0]);
        simd::crelu<OutSize, 128, false, Alignment, IT, true>(out1, outputi32[1]);
        simd::crelu<OutSize, 128, false, Alignment, IT, true>(out2, outputi32[2]);
        simd::crelu<OutSize, 128, false, Alignment, IT, true>(out3, outputi32[3]);
    }
    else if constexpr (IT == simd::AVX2) {
        alignas(Alignment) int32_t upi32[2][OutSize * 2];
        alignas(Alignment) int8_t  up1[4][OutSize * 2];
        alignas(Alignment) int8_t  up2[4][OutSize * 2];

        int32_t *const      upOut[2] = {upi32[0], upi32[1]};
        const int8_t *const inA[2]   = {in0, in1};
        const int8_t *const inB[2]   = {in2, in3};

        simd::linearBatch<2, OutSize * 2, InSize>(upOut,
                                                  inA,
                                                  w.value_corner_up1.weight,
                                                  w.value_corner_up1.bias);
        simd::crelu<OutSize * 2, 128, false, Alignment, IT, true>(up1[0], upi32[0]);
        simd::crelu<OutSize * 2, 128, false, Alignment, IT, true>(up1[1], upi32[1]);
        simd::linearBatch<2, OutSize * 2, InSize>(upOut,
                                                  inB,
                                                  w.value_corner_up1.weight,
                                                  w.value_corner_up1.bias);
        simd::crelu<OutSize * 2, 128, false, Alignment, IT, true>(up1[2], upi32[0]);
        simd::crelu<OutSize * 2, 128, false, Alignment, IT, true>(up1[3], upi32[1]);

        simd::linearBatch<2, OutSize * 2, InSize>(upOut,
                                                  inA,
                                                  w.value_corner_up2.weight,
                                                  w.value_corner_up2.bias);
        simd::crelu<OutSize * 2, 128, true, Alignment, IT, true>(up2[0], upi32[0]);
        simd::crelu<OutSize * 2, 128, true, Alignment, IT, true>(up2[1], upi32[1]);
        simd::linearBatch<2, OutSize * 2, InSize>(upOut,
                                                  inB,
                                                  w.value_corner_up2.weight,
                                                  w.value_corner_up2.bias);
        simd::crelu<OutSize * 2, 128, true, Alignment, IT, true>(up2[2], upi32[0]);
        simd::crelu<OutSize * 2, 128, true, Alignment, IT, true>(up2[3], upi32[1]);

        int8_t *const outs[4] = {out0, out1, out2, out3};
        for (int k = 0; k < 4; ++k) {
            alignas(Alignment) int8_t  dotsum[OutSize];
            alignas(Alignment) int32_t outputi32[OutSize];
            simd::dot2<OutSize, 128, Alignment, IT, true>(dotsum, up1[k], up2[k]);
            simd::linear<OutSize,
                         OutSize,
                         true,
                         true,
                         false,
                         false,
                         Alignment,
                         IT,
                         int32_t,
                         int8_t,
                         simd::UsePrebiasedSigned<IT>>(outputi32,
                                                       dotsum,
                                                       w.value_corner_down.weight,
                                                       w.value_corner_down.bias);
            simd::crelu<OutSize, 128, false, Alignment, IT, true>(outs[k], outputi32);
        }
    }
    else {
        starBlock<OutSize, InSize>(out0, in0, w);
        starBlock<OutSize, InSize>(out1, in1, w);
        starBlock<OutSize, InSize>(out2, in2, w);
        starBlock<OutSize, InSize>(out3, in3, w);
    }
}

inline void sumValueGroups(int32_t global[FeatureDim], const ValueSumType &valueSum)
{
    typedef Batch<FeatureDim, int32_t> VSumB;
    for (int b = 0; b < VSumB::NumBatch; b++) {
        const int off = b * VSumB::RegWidth;
        auto      acc = I32LS::load(valueSum.group[0][0].data() + off);
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[0][1].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[0][2].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[1][0].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[1][1].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[1][2].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[2][0].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[2][1].data() + off));
        acc           = I32Op::add(acc, I32LS::load(valueSum.group[2][2].data() + off));
        I32LS::store(global + off, acc);
    }
}

}  // namespace

namespace Evaluation::mix9svq {

void Accumulator::clear(const Weight &w)
{
    if (currentVersion == -1) {
        // Init mapConv to bias
        for (int i = 0; i < outerBoardSize * outerBoardSize; i++)
            simd::copy<FeatDWConvDim>(mapConv[i].data(), w.feature_dwconv_bias);
        // Init valueSum to zeros
        auto &valueSum = valueSumTable[0];
        for (int i = 0; i < ValueSumType::NGroup; i++)
            for (int j = 0; j < ValueSumType::NGroup; j++)
                simd::zero<FeatureDim>(valueSum.group[i][j].data());

        typedef Batch<FeatureDim, int16_t>    FeatB;
        typedef Batch<FeatDWConvDim, int16_t> ConvB;
        typedef Batch<FeatureDim, int32_t>    VSumB;

        for (int y = 0, innerIdx = 0; y < boardSize; y++) {
            for (int x = 0; x < boardSize; x++, innerIdx++) {
                // Init mapSum from four directions
                simd::zero<FeatureDim>(mapSum[innerIdx].data());
                for (int dir = 0; dir < 4; dir++) {
                    int mappingIdx  = dir / 2;
                    int shapeIdx    = indexTable[innerIdx][dir];
                    int codebookIdx = w.mapping_index[mappingIdx][shapeIdx];
                    simd::add<FeatureDim>(mapSum[innerIdx].data(),
                                          mapSum[innerIdx].data(),
                                          w.codebook[mappingIdx][codebookIdx]);
                }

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

                    auto &vSum    = valueSum.group[groupIndex[y]][groupIndex[x]];
                    auto  vSumPtr = vSum.data() + b * 2 * VSumB::RegWidth;
                    auto  vSum0   = I32LS::load(vSumPtr);
                    auto  vSum1   = I32LS::load(vSumPtr + VSumB::RegWidth);
                    I32LS::store(vSumPtr, I32Op::add(vSum0, v0));
                    I32LS::store(vSumPtr + VSumB::RegWidth, I32Op::add(vSum1, v1));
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

                    auto &vSum    = valueSum.group[groupIndex[y]][groupIndex[x]];
                    auto  vSumPtr = vSum.data() + b * 2 * VSumB::RegWidth;
                    auto  vSum0   = I32LS::load(vSumPtr);
                    auto  vSum1   = I32LS::load(vSumPtr + VSumB::RegWidth);
                    I32LS::store(vSumPtr, I32Op::add(vSum0, v0));
                    I32LS::store(vSumPtr + VSumB::RegWidth, I32Op::add(vSum1, v1));
                }
            }
        }
    }

    // Reset version and init version table to be zeros
    currentVersion = 0;
}

void Accumulator::move(const Weight &w, Color pieceColor, int x, int y)
{
    assert(pieceColor == BLACK || pieceColor == WHITE);

    // Copy version info to the next ply
    const int       innerBoardSizeSqr       = boardSize * boardSize;
    const int       outerBoardSizeSqr       = outerBoardSize * outerBoardSize;
    const int       innerVersionIdxBasePrev = currentVersion * innerBoardSizeSqr;
    const int       outerVersionIdxBasePrev = currentVersion * outerBoardSizeSqr;
    const int       innerVersionIdxBase     = innerVersionIdxBasePrev + innerBoardSizeSqr;
    const int       outerVersionIdxBase     = outerVersionIdxBasePrev + outerBoardSizeSqr;
    const ChangeNum changeNum               = versionChangeNumTable[currentVersion];
    std::copy_n(versionInnerIndexTable + innerVersionIdxBasePrev,
                innerBoardSizeSqr,
                versionInnerIndexTable + innerVersionIdxBase);
    std::copy_n(versionOuterIndexTable + outerVersionIdxBasePrev,
                outerBoardSizeSqr,
                versionOuterIndexTable + outerVersionIdxBase);

    typedef Batch<FeatureDim, int16_t>    FeatB;
    typedef Batch<FeatDWConvDim, int16_t> ConvB;
    typedef Batch<FeatureDim, int32_t>    VSumB;

    struct OnePointChange
    {
        int8_t   x;
        int8_t   y;
        int16_t  mappingIdx;
        int16_t  oldMapIdx;
        int16_t  newMapIdx;
        uint16_t oldCodebookIdx;
        uint16_t newCodebookIdx;
    } changeTable[4 * 10];
    int       changeCount = 0;
    const int dPower3     = pieceColor + 1;

    // Update shape table and record changes. Handle the center cell (x, y) once
    // across all 4 directions so its 3x3 conv patch is updated once instead of 4 times.
    const int boardSizeSub1 = boardSize - 1;
    int       newMapIdx     = changeNum.inner;

    const int centerInnerIdx = boardSize * y + x;
    const int centerOldIdx   = versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx];
    const int centerNewIdx   = newMapIdx++;
    uint16_t  centerOldCb[4];
    uint16_t  centerNewCb[4];
    indexTable[centerNewIdx] = indexTable[centerOldIdx];
    for (int dir = 0; dir < 4; dir++) {
        const uint32_t oldShape = indexTable[centerOldIdx][dir];
        const uint32_t newShape = oldShape + dPower3 * Power3[5];
        assert(newShape < ShapeNum);
        indexTable[centerNewIdx][dir] = newShape;
        const int mappingIdx          = dir / 2;
        centerOldCb[dir]              = w.mapping_index[mappingIdx][oldShape];
        centerNewCb[dir]              = w.mapping_index[mappingIdx][newShape];
    }
    versionInnerIndexTable[innerVersionIdxBase + centerInnerIdx] = centerNewIdx;

    struct RayShape
    {
        uint32_t oldShape;
        uint32_t newShape;
    } rayShapes[4 * 10];

    // Interleave the four ray directions by distance so consecutive updates reduce
    // overlapping 3x3 deltaConv patches and valueSum groups, breaking back-to-back
    // store-to-load forwarding chains along each ray.
    for (int dist = -RayRadius; dist <= RayRadius; dist++) {
        if (dist == 0)
            continue;
        for (int dir = 0; dir < 4; dir++) {
            const int mappingIdx = dir / 2;  // 0,1 -> 0; 2,3 -> 1

            const int xi = x + dist * DX[dir];
            const int yi = y + dist * DY[dir];

            // branchless test: xi < 0 || xi >= boardSize || yi < 0 || yi >= boardSize
            if ((xi | (boardSizeSub1 - xi) | yi | (boardSizeSub1 - yi)) < 0)
                continue;

            const int      innerIdx = boardSize * yi + xi;
            const int      oldIdx   = versionInnerIndexTable[innerVersionIdxBase + innerIdx];
            const uint32_t oldShape = indexTable[oldIdx][dir];
            indexTable[newMapIdx]   = indexTable[oldIdx];
            const uint32_t newShape = indexTable[newMapIdx][dir] =
                oldShape + dPower3 * Power3[dist + RayRadius];
            assert(newShape < ShapeNum);

            prefetch(&w.mapping_index[mappingIdx][oldShape]);
            prefetch(&w.mapping_index[mappingIdx][newShape]);

            versionInnerIndexTable[innerVersionIdxBase + innerIdx] = newMapIdx;
            rayShapes[changeCount]                                 = {oldShape, newShape};
            OnePointChange &c                                      = changeTable[changeCount++];
            c.x                                                    = xi;
            c.y                                                    = yi;
            c.mappingIdx                                           = mappingIdx;
            c.oldMapIdx                                            = oldIdx;
            c.newMapIdx                                            = newMapIdx++;
        }
    }
    for (int i = 0; i < changeCount; i++) {
        OnePointChange &c = changeTable[i];
        c.oldCodebookIdx  = w.mapping_index[c.mappingIdx][rayShapes[i].oldShape];
        c.newCodebookIdx  = w.mapping_index[c.mappingIdx][rayShapes[i].newShape];
    }

    // Copy previous ply's 9 group value sums into the next version so ray and conv updates can
    // accumulate directly without maintaining a 2.3 KB stack mirror or a final merge pass.
    auto &valueSumOld = valueSumTable[currentVersion];
    auto &valueSumNew = valueSumTable[currentVersion + 1];
    for (int gi = 0; gi < ValueSumType::NGroup; gi++)
        for (int gj = 0; gj < ValueSumType::NGroup; gj++)
            for (int b = 0; b < VSumB::NumBatch; b++) {
                const int off = b * VSumB::RegWidth;
                I32LS::store(valueSumNew.group[gi][gj].data() + off,
                             I32LS::load(valueSumOld.group[gi][gj].data() + off));
            }

    // On 512-bit SIMD (ConvB::NumBatch == 1), all 9 depthwise conv weights fit in registers.
    [[maybe_unused]] I16Op::R convWReg[9];
    if constexpr (ConvB::NumBatch == 1) {
        for (int k = 0; k < 9; ++k)
            convWReg[k] = I16LS::load(w.feature_dwconv_weight[k]);
    }

    auto accumulateConvAndValue = [&](int cx,
                                      int cy,
                                      I16Op::R oldFeats[FeatB::NumBatch],
                                      I16Op::R newFeats[FeatB::NumBatch]) {
        for (int b = 0; b < ConvB::NumBatch; b++) {
            oldFeats[b] = I16Op::slli<2>(oldFeats[b]);  // mul 4
            newFeats[b] = I16Op::slli<2>(newFeats[b]);  // mul 4
        }
        const int outerBase = cy * outerBoardSize + cx;
        for (int dy = 0, rowOff = outerBase; dy <= 2; dy++, rowOff += outerBoardSize) {
            for (int dx = 0; dx <= 2; dx++) {
                const int wIdx    = 8 - dy * 3 - dx;
                auto     *convPtr = deltaConv[rowOff + dx].data();
                if constexpr (ConvB::NumBatch == 1) {
                    auto deltaConvF = I16Op::sub(I16Op::mulhi(convWReg[wIdx], newFeats[0]),
                                                 I16Op::mulhi(convWReg[wIdx], oldFeats[0]));
                    auto oldConvF   = I16LS::load(convPtr);
                    I16LS::store(convPtr, I16Op::add(oldConvF, deltaConvF));
                }
                else {
                    auto *convWeightBase = w.feature_dwconv_weight[wIdx];
                    for (int b = 0; b < ConvB::NumBatch; b++) {
                        auto convW      = I16LS::load(convWeightBase + b * ConvB::RegWidth);
                        auto deltaConvF = I16Op::sub(I16Op::mulhi(convW, newFeats[b]),
                                                     I16Op::mulhi(convW, oldFeats[b]));
                        auto ptr        = convPtr + b * ConvB::RegWidth;
                        auto oldConvF   = I16LS::load(ptr);
                        I16LS::store(ptr, I16Op::add(oldConvF, deltaConvF));
                    }
                }
            }
        }

        // Update upper (non-dwconv) channels of valueSumNew directly
        auto *vGroup = valueSumNew.group[groupIndex[cy]][groupIndex[cx]].data();
        for (int b = ConvB::NumBatch; b < FeatB::NumBatch; b++) {
            auto deltaF             = I16Op::sub(newFeats[b], oldFeats[b]);
            auto [deltaF0, deltaF1] = Convert<int16_t, int32_t>::convert(deltaF);
            const int off0          = (2 * b + 0) * VSumB::RegWidth;
            const int off1          = (2 * b + 1) * VSumB::RegWidth;
            I32LS::store(vGroup + off0, I32Op::add(I32LS::load(vGroup + off0), deltaF0));
            I32LS::store(vGroup + off1, I32Op::add(I32LS::load(vGroup + off1), deltaF1));
        }
    };

    // Update merged center cell (x, y) once for all 4 directions
    {
        I16Op::R oldFeats[FeatB::NumBatch];
        I16Op::R newFeats[FeatB::NumBatch];
        for (int b = 0; b < FeatB::NumBatch; b++) {
            const int off = b * FeatB::RegWidth;
            oldFeats[b]   = I16LS::load(mapSum[centerOldIdx].data() + off);
            auto cur      = oldFeats[b];
            for (int dir = 0; dir < 4; dir++) {
                if (centerOldCb[dir] != centerNewCb[dir]) {
                    const int m = dir / 2;
                    auto oldM   = I16LS::load(w.codebook[m][centerOldCb[dir]] + off);
                    auto newM   = I16LS::load(w.codebook[m][centerNewCb[dir]] + off);
                    cur         = I16Op::add(I16Op::sub(cur, oldM), newM);
                }
            }
            I16LS::store(mapSum[centerNewIdx].data() + off, cur);
            oldFeats[b] = I16Op::max(oldFeats[b], I16Op::setzero());
            newFeats[b] = I16Op::max(cur, I16Op::setzero());
        }
        accumulateConvAndValue(x, y, oldFeats, newFeats);
    }

    // Prefetch first few codebook and mapSum entries before entering the ray loop
    constexpr int PrefetchAhead = 6;
    for (int p = 0; p < std::min(changeCount, PrefetchAhead); ++p) {
        const auto &c = changeTable[p];
        multiPrefetch<sizeof(int16_t) * FeatureDim>(w.codebook[c.mappingIdx][c.oldCodebookIdx]);
        multiPrefetch<sizeof(int16_t) * FeatureDim>(w.codebook[c.mappingIdx][c.newCodebookIdx]);
        multiPrefetch<sizeof(int16_t) * FeatureDim>(mapSum[c.oldMapIdx].data());
    }

    // Incremental update feature sum along the 4 rays
    for (int i = 0; i < changeCount; i++) {
        const OnePointChange &c = changeTable[i];
        if (i + PrefetchAhead < changeCount) {
            const auto &next = changeTable[i + PrefetchAhead];
            multiPrefetch<sizeof(int16_t) * FeatureDim>(
                w.codebook[next.mappingIdx][next.oldCodebookIdx]);
            multiPrefetch<sizeof(int16_t) * FeatureDim>(
                w.codebook[next.mappingIdx][next.newCodebookIdx]);
            multiPrefetch<sizeof(int16_t) * FeatureDim>(mapSum[next.oldMapIdx].data());
        }

        // Update mapSum
        I16Op::R oldFeats[FeatB::NumBatch];
        I16Op::R newFeats[FeatB::NumBatch];
        for (int b = 0; b < FeatB::NumBatch; b++) {
            auto oldMapFeat =
                I16LS::load(w.codebook[c.mappingIdx][c.oldCodebookIdx] + b * FeatB::RegWidth);
            auto newMapFeat =
                I16LS::load(w.codebook[c.mappingIdx][c.newCodebookIdx] + b * FeatB::RegWidth);
            oldFeats[b] = I16LS::load(mapSum[c.oldMapIdx].data() + b * FeatB::RegWidth);
            newFeats[b] = I16Op::sub(oldFeats[b], oldMapFeat);
            newFeats[b] = I16Op::add(newFeats[b], newMapFeat);
            I16LS::store(mapSum[c.newMapIdx].data() + b * FeatB::RegWidth, newFeats[b]);
            oldFeats[b] = I16Op::max(oldFeats[b], I16Op::setzero());
            newFeats[b] = I16Op::max(newFeats[b], I16Op::setzero());
        }
        accumulateConvAndValue(c.x, c.y, oldFeats, newFeats);
    }

    // Commit touched mapConv cells grouped by value-sum block so each group's lower-32
    // int32 accumulators stay in registers. 15x15 uses precomputed 25-bit per-group masks
    // with 2-way unrolling; other board sizes use the general per-group TouchedConvMask scan.
    int             newMapConvIdx = changeNum.outer;
    const uint16_t *prevOuterTbl  = versionOuterIndexTable + outerVersionIdxBasePrev;
    uint16_t       *curOuterTbl   = versionOuterIndexTable + outerVersionIdxBase;
    const auto      zero16        = I16Op::setzero();

    if (boardSize == FastBoardDim) {
        const auto &gMasks = TouchedGroupMasks15[centerInnerIdx];
        for (int g = 0; g < NumValueGroups; ++g) {
            uint32_t mask = gMasks[g];
            if (!mask)
                continue;

            auto    *vGroup = valueSumNew.group[g / ValueGroupGrid][g % ValueGroupGrid].data();
            I32Op::R acc[ConvB::NumBatch * 2];
            for (int b = 0; b < ConvB::NumBatch; b++) {
                acc[2 * b + 0] = I32LS::load(vGroup + (2 * b + 0) * VSumB::RegWidth);
                acc[2 * b + 1] = I32LS::load(vGroup + (2 * b + 1) * VSumB::RegWidth);
            }

            const int baseOuter    = GroupBaseOuter15[g];
            auto      commitSingle = [&](int bit) {
                const int outerIdx      = baseOuter + GroupBitToOuterOff15[bit];
                const int oldMapConvIdx = prevOuterTbl[outerIdx];
                curOuterTbl[outerIdx]   = static_cast<uint16_t>(newMapConvIdx);
                for (int b = 0; b < ConvB::NumBatch; b++) {
                    const int off        = b * ConvB::RegWidth;
                    auto      oldConvF   = I16LS::load(mapConv[oldMapConvIdx].data() + off);
                    auto      deltaConvF = I16LS::load(deltaConv[outerIdx].data() + off);
                    I16LS::store(deltaConv[outerIdx].data() + off, zero16);
                    auto newConvF = I16Op::add(oldConvF, deltaConvF);
                    I16LS::store(mapConv[newMapConvIdx].data() + off, newConvF);
                    auto deltaF =
                        I16Op::sub(I16Op::max(newConvF, zero16), I16Op::max(oldConvF, zero16));
                    auto [v0, v1]  = Convert<int16_t, int32_t>::convert(deltaF);
                    acc[2 * b + 0] = I32Op::add(acc[2 * b + 0], v0);
                    acc[2 * b + 1] = I32Op::add(acc[2 * b + 1], v1);
                }
                newMapConvIdx++;
            };

            while (mask & (mask - 1)) {
                const int b0 = lsb(mask);
                mask &= mask - 1;
                const int b1 = lsb(mask);
                mask &= mask - 1;
                const int o0    = baseOuter + GroupBitToOuterOff15[b0];
                const int o1    = baseOuter + GroupBitToOuterOff15[b1];
                const int old0  = prevOuterTbl[o0];
                const int old1  = prevOuterTbl[o1];
                curOuterTbl[o0] = static_cast<uint16_t>(newMapConvIdx);
                curOuterTbl[o1] = static_cast<uint16_t>(newMapConvIdx + 1);
                for (int b = 0; b < ConvB::NumBatch; b++) {
                    const int off   = b * ConvB::RegWidth;
                    auto      oldF0 = I16LS::load(mapConv[old0].data() + off);
                    auto      oldF1 = I16LS::load(mapConv[old1].data() + off);
                    auto      delF0 = I16LS::load(deltaConv[o0].data() + off);
                    auto      delF1 = I16LS::load(deltaConv[o1].data() + off);
                    I16LS::store(deltaConv[o0].data() + off, zero16);
                    I16LS::store(deltaConv[o1].data() + off, zero16);
                    auto newF0 = I16Op::add(oldF0, delF0);
                    auto newF1 = I16Op::add(oldF1, delF1);
                    I16LS::store(mapConv[newMapConvIdx].data() + off, newF0);
                    I16LS::store(mapConv[newMapConvIdx + 1].data() + off, newF1);
                    auto df0 = I16Op::sub(I16Op::max(newF0, zero16), I16Op::max(oldF0, zero16));
                    auto df1 = I16Op::sub(I16Op::max(newF1, zero16), I16Op::max(oldF1, zero16));
                    auto [v00, v01] = Convert<int16_t, int32_t>::convert(df0);
                    auto [v10, v11] = Convert<int16_t, int32_t>::convert(df1);
                    acc[2 * b + 0]  = I32Op::add(acc[2 * b + 0], I32Op::add(v00, v10));
                    acc[2 * b + 1]  = I32Op::add(acc[2 * b + 1], I32Op::add(v01, v11));
                }
                newMapConvIdx += 2;
            }
            if (mask)
                commitSingle(lsb(mask));

            for (int b = 0; b < ConvB::NumBatch; b++) {
                I32LS::store(vGroup + (2 * b + 0) * VSumB::RegWidth, acc[2 * b + 0]);
                I32LS::store(vGroup + (2 * b + 1) * VSumB::RegWidth, acc[2 * b + 1]);
            }
        }
    }
    else {
        const int bx0 = x - RayRadius;
        const int by0 = y - RayRadius;
        const int x0  = std::max(bx0, 1);
        const int y0  = std::max(by0, 1);
        const int x1  = std::min(x + ConvBoxRadius + 1, boardSize);
        const int y1  = std::min(y + ConvBoxRadius + 1, boardSize);

        for (int gi = 0; gi < ValueGroupGrid; ++gi) {
            const int gy0 = std::max(y0, groupOuterStart[gi]);
            const int gy1 = std::min(y1, groupOuterEnd[gi]);
            if (gy0 > gy1)
                continue;
            for (int gj = 0; gj < ValueGroupGrid; ++gj) {
                const int gx0 = std::max(x0, groupOuterStart[gj]);
                const int gx1 = std::min(x1, groupOuterEnd[gj]);
                if (gx0 > gx1)
                    continue;

                const uint32_t colMask = ((1u << (gx1 - gx0 + 1)) - 1u) << (gx0 - bx0);
                uint32_t       anyMask = 0;
                for (int yi = gy0; yi <= gy1; ++yi)
                    anyMask |= TouchedConvMask[yi - by0] & colMask;
                if (!anyMask)
                    continue;

                auto    *vGroup = valueSumNew.group[gi][gj].data();
                I32Op::R acc[ConvB::NumBatch * 2];
                for (int b = 0; b < ConvB::NumBatch; b++) {
                    acc[2 * b + 0] = I32LS::load(vGroup + (2 * b + 0) * VSumB::RegWidth);
                    acc[2 * b + 1] = I32LS::load(vGroup + (2 * b + 1) * VSumB::RegWidth);
                }

                for (int yi = gy0, rowOuter = gy0 * outerBoardSize; yi <= gy1;
                     ++yi, rowOuter += outerBoardSize) {
                    uint32_t rowMask = TouchedConvMask[yi - by0] & colMask;
                    while (rowMask) {
                        const int lx = lsb(rowMask);
                        rowMask &= rowMask - 1;
                        const int outerIdx      = rowOuter + bx0 + lx;
                        const int oldMapConvIdx = prevOuterTbl[outerIdx];
                        curOuterTbl[outerIdx]   = static_cast<uint16_t>(newMapConvIdx);
                        for (int b = 0; b < ConvB::NumBatch; b++) {
                            const int off        = b * ConvB::RegWidth;
                            auto      oldConvF   = I16LS::load(mapConv[oldMapConvIdx].data() + off);
                            auto      deltaConvF = I16LS::load(deltaConv[outerIdx].data() + off);
                            I16LS::store(deltaConv[outerIdx].data() + off, zero16);
                            auto newConvF = I16Op::add(oldConvF, deltaConvF);
                            I16LS::store(mapConv[newMapConvIdx].data() + off, newConvF);
                            auto deltaF = I16Op::sub(I16Op::max(newConvF, zero16),
                                                     I16Op::max(oldConvF, zero16));
                            auto [v0, v1]  = Convert<int16_t, int32_t>::convert(deltaF);
                            acc[2 * b + 0] = I32Op::add(acc[2 * b + 0], v0);
                            acc[2 * b + 1] = I32Op::add(acc[2 * b + 1], v1);
                        }
                        newMapConvIdx++;
                    }
                }

                for (int b = 0; b < ConvB::NumBatch; b++) {
                    I32LS::store(vGroup + (2 * b + 0) * VSumB::RegWidth, acc[2 * b + 0]);
                    I32LS::store(vGroup + (2 * b + 1) * VSumB::RegWidth, acc[2 * b + 1]);
                }
            }
        }
    }

    // Move to next version
    currentVersion++;
    versionChangeNumTable[currentVersion] = {uint16_t(newMapIdx), uint16_t(newMapConvIdx)};
}

std::tuple<float, float, float> Accumulator::evaluateValue(const Weight &w)
{
    const auto &valueSum = valueSumTable[currentVersion];
    const auto &bucket   = w.buckets[getBucketIndex()];

    // convert value sum from int32 to int8
    // global feature sum (derived on demand from the 9 group sums, which are read below)
    alignas(Alignment) int32_t globalSum[FeatureDim];
    sumValueGroups(globalSum, valueSum);
    alignas(Alignment) int8_t layer0[FeatureDim + ValueDim * 4];
    simd::crelu<FeatureDim, 256, true, Alignment, IT, true>(layer0, globalSum);
    // group feature sum
    alignas(Alignment) int8_t group0[ValueSumType::NGroup][ValueSumType::NGroup][FeatureDim];
    for (int i = 0; i < ValueSumType::NGroup; i++)
        for (int j = 0; j < ValueSumType::NGroup; j++)
            simd::crelu<FeatureDim, 32, true, Alignment, IT, true>(group0[i][j],
                                                                   valueSum.group[i][j].data());

    // group linear layer
    alignas(Alignment) int8_t group1[ValueSumType::NGroup][ValueSumType::NGroup][ValueDim];

    starBlock4<ValueDim, FeatureDim>(group1[0][0],
                                     group1[0][2],
                                     group1[2][0],
                                     group1[2][2],
                                     group0[0][0],
                                     group0[0][2],
                                     group0[2][0],
                                     group0[2][2],
                                     bucket.value_corner);

    starBlock4<ValueDim, FeatureDim>(group1[0][1],
                                     group1[1][0],
                                     group1[1][2],
                                     group1[2][1],
                                     group0[0][1],
                                     group0[1][0],
                                     group0[1][2],
                                     group0[2][1],
                                     bucket.value_edge);

    starBlock<ValueDim, FeatureDim>(group1[1][1], group0[1][1], bucket.value_center);

    // average pooling
    alignas(Alignment) int8_t group2[2][2][ValueDim];
    using I8B = Batch<ValueDim, int8_t>;
    for (int b = 0; b < I8B::NumBatch; b++) {
        auto v00 = I8LS::load(group1[0][0] + b * I8B::RegWidth);
        auto v01 = I8LS::load(group1[0][1] + b * I8B::RegWidth);
        auto v02 = I8LS::load(group1[0][2] + b * I8B::RegWidth);
        auto v10 = I8LS::load(group1[1][0] + b * I8B::RegWidth);
        auto v11 = I8LS::load(group1[1][1] + b * I8B::RegWidth);
        auto v12 = I8LS::load(group1[1][2] + b * I8B::RegWidth);
        auto v20 = I8LS::load(group1[2][0] + b * I8B::RegWidth);
        auto v21 = I8LS::load(group1[2][1] + b * I8B::RegWidth);
        auto v22 = I8LS::load(group1[2][2] + b * I8B::RegWidth);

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
    starBlock4<ValueDim, ValueDim>(layer0 + FeatureDim + 0 * ValueDim,
                                   layer0 + FeatureDim + 1 * ValueDim,
                                   layer0 + FeatureDim + 2 * ValueDim,
                                   layer0 + FeatureDim + 3 * ValueDim,
                                   group2[0][0],
                                   group2[0][1],
                                   group2[1][0],
                                   group2[1][1],
                                   bucket.value_quad);

    // linear 1
    alignas(Alignment) int32_t layer1i32[ValueDim];
    alignas(Alignment) int8_t  layer1[ValueDim];
    simd::linear<ValueDim, FeatureDim + ValueDim * 4>(layer1i32,
                                                      layer0,
                                                      bucket.value_l1.weight,
                                                      bucket.value_l1.bias);
    simd::crelu<ValueDim, 128, false, Alignment, IT, true>(layer1, layer1i32);

    // linear 2
    alignas(Alignment) int32_t layer2i32[ValueDim];
    alignas(Alignment) int8_t  layer2[ValueDim];
    simd::linear<ValueDim, ValueDim>(layer2i32,
                                     layer1,
                                     bucket.value_l2.weight,
                                     bucket.value_l2.bias);
    simd::crelu<ValueDim, 128, false, Alignment, IT, true>(layer2, layer2i32);

    // linear 3 final
    alignas(Alignment) int32_t layer3i32[4];
    simd::linear<4, ValueDim>(layer3i32, layer2, bucket.value_l3.weight, bucket.value_l3.bias);

    const float scale = 1.0f / (128 * 128);
    return {layer3i32[0] * scale, layer3i32[1] * scale, layer3i32[2] * scale};
}

void Accumulator::evaluatePolicy(const Weight &w, PolicyBuffer &policyBuffer)
{
    const auto &valueSum = valueSumTable[currentVersion];
    const auto &bucket   = w.buckets[getBucketIndex()];

    alignas(Alignment) int32_t globalSum[FeatureDim];
    sumValueGroups(globalSum, valueSum);
    alignas(Alignment) int8_t layer0[FeatureDim];
    simd::crelu<FeatureDim, 256, true, Alignment, IT, true>(layer0, globalSum);

    // policy pwconv weight layer
    alignas(Alignment) int32_t layer1i32[PolicyDim * 2];
    alignas(Alignment) int8_t  layer1[PolicyDim * 2];
    simd::linear<PolicyDim * 2, FeatureDim>(layer1i32,
                                            layer0,
                                            bucket.policy_pwconv_layer_l1.weight,
                                            bucket.policy_pwconv_layer_l1.bias);
    simd::crelu<PolicyDim * 2, 128, false, Alignment, IT, true>(layer1, layer1i32);

    const int       outerVersionIdxBase = currentVersion * outerBoardSize * outerBoardSize;
    const uint16_t *curOuterTbl         = versionOuterIndexTable + outerVersionIdxBase;
    static_assert(PolicyDim <= FeatDWConvDim,
                  "Assume PolicyDim <= FeatDWConvDim in evaluatePolicy()!");

#ifdef USE_AVX512
    if constexpr (IT == simd::AVX512 && PolicyPWConvDim == 16 && PolicyDim == 32) {
        using AccOp             = simd::detail::LinearAcc<simd::AVX512>;
        constexpr int OutSize   = PolicyPWConvDim * PolicyDim + PolicyPWConvDim;  // 528 = 33 * 16
        constexpr int NumChunks = (PolicyDim * 2) / 4;                            // 16

        const int8_t  *l2W = bucket.policy_pwconv_layer_l2.weight;
        const int32_t *l2B = bucket.policy_pwconv_layer_l2.bias;

        // Compute the 33 int32 output batches of hyper-layer 2 in 2 balanced tiles (16 + 17)
        // and pack directly into 16 register-resident int16 weight ZMMs + bias ZMM.
        __m512i w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
        {
            AccOp::R acc[16];
            for (int t = 0; t < 16; ++t)
                acc[t] = AccOp::fromI32(_mm512_load_si512(l2B + t * 16));
            for (int i = 0; i < NumChunks; ++i) {
                int32_t packed;
                std::memcpy(&packed, layer1 + i * 4, sizeof(packed));
                __m512i       in0   = _mm512_set1_epi32(packed);
                const int8_t *wBase = l2W + i * OutSize * 4;
                for (int t = 0; t < 16; ++t)
                    AccOp::dot4_u7i8(acc[t], in0, _mm512_load_si512(wBase + t * 64));
            }
            w0 = _mm512_packs_epi32(AccOp::toI32(acc[0]), AccOp::toI32(acc[1]));
            w1 = _mm512_packs_epi32(AccOp::toI32(acc[2]), AccOp::toI32(acc[3]));
            w2 = _mm512_packs_epi32(AccOp::toI32(acc[4]), AccOp::toI32(acc[5]));
            w3 = _mm512_packs_epi32(AccOp::toI32(acc[6]), AccOp::toI32(acc[7]));
            w4 = _mm512_packs_epi32(AccOp::toI32(acc[8]), AccOp::toI32(acc[9]));
            w5 = _mm512_packs_epi32(AccOp::toI32(acc[10]), AccOp::toI32(acc[11]));
            w6 = _mm512_packs_epi32(AccOp::toI32(acc[12]), AccOp::toI32(acc[13]));
            w7 = _mm512_packs_epi32(AccOp::toI32(acc[14]), AccOp::toI32(acc[15]));
        }

        __m512i pwBias;
        {
            AccOp::R acc[17];
            for (int t = 0; t < 17; ++t)
                acc[t] = AccOp::fromI32(_mm512_load_si512(l2B + (16 + t) * 16));
            for (int i = 0; i < NumChunks; ++i) {
                int32_t packed;
                std::memcpy(&packed, layer1 + i * 4, sizeof(packed));
                __m512i       in0   = _mm512_set1_epi32(packed);
                const int8_t *wBase = l2W + i * OutSize * 4 + 16 * 64;
                for (int t = 0; t < 17; ++t)
                    AccOp::dot4_u7i8(acc[t], in0, _mm512_load_si512(wBase + t * 64));
            }
            w8     = _mm512_packs_epi32(AccOp::toI32(acc[0]), AccOp::toI32(acc[1]));
            w9     = _mm512_packs_epi32(AccOp::toI32(acc[2]), AccOp::toI32(acc[3]));
            w10    = _mm512_packs_epi32(AccOp::toI32(acc[4]), AccOp::toI32(acc[5]));
            w11    = _mm512_packs_epi32(AccOp::toI32(acc[6]), AccOp::toI32(acc[7]));
            w12    = _mm512_packs_epi32(AccOp::toI32(acc[8]), AccOp::toI32(acc[9]));
            w13    = _mm512_packs_epi32(AccOp::toI32(acc[10]), AccOp::toI32(acc[11]));
            w14    = _mm512_packs_epi32(AccOp::toI32(acc[12]), AccOp::toI32(acc[13]));
            w15    = _mm512_packs_epi32(AccOp::toI32(acc[14]), AccOp::toI32(acc[15]));
            pwBias = _mm512_slli_epi32(AccOp::toI32(acc[16]), 7);
        }

        const __m512   outW     = _mm512_loadu_ps(bucket.policy_output_weight);
        const __m128   outBias4 = _mm_set1_ps(bucket.policy_output_bias);
        const __m512i  zero     = _mm512_setzero_si512();
        const AccOp::R biasAcc  = AccOp::fromI32(pwBias);

        int            batchInner[4];
        const int16_t *batchIn[4];
        int            batchCount = 0;

        auto flushBatch = [&](int count) {
            const int16_t *p0 = batchIn[0];
            const int16_t *p1 = (count > 1) ? batchIn[1] : p0;
            const int16_t *p2 = (count > 2) ? batchIn[2] : p0;
            const int16_t *p3 = (count > 3) ? batchIn[3] : p0;

            AccOp::R a0 = biasAcc, a1 = biasAcc, a2 = biasAcc, a3 = biasAcc;
            auto     step = [&](int c, __m512i wc) {
                int32_t v0, v1, v2, v3;
                std::memcpy(&v0, p0 + c * 2, 4);
                std::memcpy(&v1, p1 + c * 2, 4);
                std::memcpy(&v2, p2 + c * 2, 4);
                std::memcpy(&v3, p3 + c * 2, 4);
                AccOp::dot2_i16(a0, _mm512_max_epi16(_mm512_set1_epi32(v0), zero), wc);
                AccOp::dot2_i16(a1, _mm512_max_epi16(_mm512_set1_epi32(v1), zero), wc);
                AccOp::dot2_i16(a2, _mm512_max_epi16(_mm512_set1_epi32(v2), zero), wc);
                AccOp::dot2_i16(a3, _mm512_max_epi16(_mm512_set1_epi32(v3), zero), wc);
            };
            step(0, w0);
            step(1, w1);
            step(2, w2);
            step(3, w3);
            step(4, w4);
            step(5, w5);
            step(6, w6);
            step(7, w7);
            step(8, w8);
            step(9, w9);
            step(10, w10);
            step(11, w11);
            step(12, w12);
            step(13, w13);
            step(14, w14);
            step(15, w15);

            alignas(16) float tmp[4];
            scorePolicy4_avx512(tmp,
                                AccOp::toI32(a0),
                                AccOp::toI32(a1),
                                AccOp::toI32(a2),
                                AccOp::toI32(a3),
                                outW,
                                outBias4);
            for (int k = 0; k < count; ++k)
                policyBuffer(batchInner[k]) = tmp[k];
        };

        for (int y = 0, innerIdx = 0, outerIdx = outerBoardSize + 1; y < boardSize;
             y++, outerIdx += 2) {
            for (int x = 0; x < boardSize; x++, innerIdx++, outerIdx++) {
                if (!policyBuffer.getComputeFlag(innerIdx))
                    continue;
                batchInner[batchCount] = innerIdx;
                batchIn[batchCount]    = mapConv[curOuterTbl[outerIdx]].data();
                if (++batchCount == 4) {
                    flushBatch(4);
                    batchCount = 0;
                }
            }
        }
        if (batchCount > 0)
            flushBatch(batchCount);
        return;
    }
#endif

    alignas(Alignment) int32_t layer2i32[PolicyPWConvDim * PolicyDim + PolicyPWConvDim];
    alignas(Alignment) int16_t pwconvWeighti16[PolicyPWConvDim * PolicyDim];
    alignas(Alignment) int32_t pwconvBiasi32[PolicyPWConvDim];
    simd::linear<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>(
        layer2i32,
        layer1,
        bucket.policy_pwconv_layer_l2.weight,
        bucket.policy_pwconv_layer_l2.bias);
    if constexpr (IT == simd::AVX2) {
        typedef Batch<PolicyPWConvDim * PolicyDim, int32_t> InB;
        typedef Batch<PolicyPWConvDim * PolicyDim, int16_t> OutB;
        typedef simd::detail::VecPack<int32_t, int16_t, IT> I32Pack;
        for (int b = 0; b < OutB::NumBatch; ++b) {
            auto in0 = I32LS::load(layer2i32 + (b * 2 + 0) * InB::RegWidth);
            auto in1 = I32LS::load(layer2i32 + (b * 2 + 1) * InB::RegWidth);
            I16LS::store(pwconvWeighti16 + b * OutB::RegWidth, I32Pack::packs(in0, in1));
        }
    }
    else {
        simd::crelu<PolicyPWConvDim * PolicyDim, 1, true>(pwconvWeighti16, layer2i32);
    }
    // To get pwconv bias, we need to scale the output of layer2 by 128
    {
        typedef Batch<PolicyPWConvDim, int32_t> B;
        for (int i = 0; i < B::NumBatch; i++) {
            auto data = I32LS::load(layer2i32 + PolicyPWConvDim * PolicyDim + i * B::RegWidth);
            data      = I32Op::slli<7>(data);  // scale by 128
            I32LS::store(pwconvBiasi32 + i * B::RegWidth, data);
        }
    }

    typedef Batch<PolicyPWConvDim, float> PWConvB;
    F32Op::R                              outputWReg[PWConvB::NumBatch];
    for (int b = 0; b < PWConvB::NumBatch; b++)
        outputWReg[b] = F32LSAlign16::load(bucket.policy_output_weight + b * PWConvB::RegWidth);

    auto scorePolicyOutput = [&](const int32_t *policyLayer1i32) -> float {
        auto policyAccum = F32Op::setzero();
        for (int b = 0; b < PWConvB::NumBatch; b++) {
            auto featI32 = I32LS::load(policyLayer1i32 + b * PWConvB::RegWidth);
            featI32      = I32Op::max(featI32, I32Op::setzero());
            auto featF32 = Convert<int32_t, float>::convert1(featI32);
            policyAccum  = F32Op::fmadd(featF32, outputWReg[b], policyAccum);
        }
        return F32Op::reduceadd(policyAccum) + bucket.policy_output_bias;
    };

    if constexpr (IT == simd::AVX512 || IT == simd::AVX2) {
        alignas(Alignment) int32_t policyLayer1i32[4][PolicyPWConvDim];
        int32_t *const             batchOut[4] = {policyLayer1i32[0],
                                                  policyLayer1i32[1],
                                                  policyLayer1i32[2],
                                                  policyLayer1i32[3]};
        int                        batchInner[4];
        const int16_t             *batchIn[4];
        int                        batchCount = 0;

        auto flushBatch = [&](int count) {
            for (int k = count; k < 4; ++k)
                batchIn[k] = batchIn[0];
            simd::linearBatch16<4, PolicyPWConvDim, PolicyDim, true, true, false>(batchOut,
                                                                                  batchIn,
                                                                                  pwconvWeighti16,
                                                                                  pwconvBiasi32);
            for (int k = 0; k < count; ++k)
                policyBuffer(batchInner[k]) = scorePolicyOutput(policyLayer1i32[k]);
        };

        for (int y = 0, innerIdx = 0, outerIdx = outerBoardSize + 1; y < boardSize;
             y++, outerIdx += 2) {
            for (int x = 0; x < boardSize; x++, innerIdx++, outerIdx++) {
                if (!policyBuffer.getComputeFlag(innerIdx))
                    continue;
                batchInner[batchCount] = innerIdx;
                batchIn[batchCount]    = mapConv[curOuterTbl[outerIdx]].data();
                if (++batchCount == 4) {
                    flushBatch(4);
                    batchCount = 0;
                }
            }
        }
        if (batchCount > 0)
            flushBatch(batchCount);
        return;
    }

    for (int y = 0, innerIdx = 0, outerIdx = outerBoardSize + 1; y < boardSize;
         y++, outerIdx += 2) {
        for (int x = 0; x < boardSize; x++, innerIdx++, outerIdx++) {
            if (!policyBuffer.getComputeFlag(innerIdx))
                continue;

            int mapConvIdx = curOuterTbl[outerIdx];

            alignas(Alignment) int32_t policyLayer1i32[PolicyPWConvDim];
            simd::linear<PolicyPWConvDim, PolicyDim, false, true, true>(policyLayer1i32,
                                                                        mapConv[mapConvIdx].data(),
                                                                        pwconvWeighti16,
                                                                        pwconvBiasi32);
            policyBuffer(innerIdx) = scorePolicyOutput(policyLayer1i32);
        }
    }
}

Evaluator::Evaluator(int                   boardSize,
                     Rule                  rule,
                     Numa::NumaNodeId      numaNodeId,
                     std::filesystem::path blackWeightPath,
                     std::filesystem::path whiteWeightPath)
    : Evaluation::Evaluator(boardSize, rule)
    , weight {nullptr, nullptr}
{
    constexpr uint32_t ArchHash = ArchHashBase
                                  ^ (((FeatDWConvDim / 8) << 20) | ((ValueDim / 8) << 14)
                                     | ((PolicyDim / 8) << 8) | (FeatureDim / 8));
    loadWeightPair<CompressedWrapper<StandardHeaderLoader<Mix9svqWeightLoader>>>(WeightReg,
                                                                                 weight,
                                                                                 "mix9svq nnue",
                                                                                 ArchHash,
                                                                                 boardSize,
                                                                                 rule,
                                                                                 numaNodeId,
                                                                                 blackWeightPath,
                                                                                 whiteWeightPath);

    accumulator[BLACK] = std::make_unique<Accumulator>(boardSize);
    accumulator[WHITE] = std::make_unique<Accumulator>(boardSize);

    int numCells = boardSize * boardSize;
    moveCache[BLACK].reserve(numCells);
    moveCache[WHITE].reserve(numCells);
}

Evaluator::~Evaluator()
{
    if (weight[BLACK])
        WeightReg.unloadWeight(weight[BLACK]);
    if (weight[WHITE])
        WeightReg.unloadWeight(weight[WHITE]);
}

void Evaluator::initEmptyBoard()
{
    moveCache[BLACK].clear();
    moveCache[WHITE].clear();
    accumulator[BLACK]->clear(*weight[BLACK]);
    accumulator[WHITE]->clear(*weight[WHITE]);
}

void Evaluator::beforeMove(const Board &board, Pos pos)
{
    addCache(board.sideToMove(), pos.x(), pos.y(), false);
}

void Evaluator::afterUndo(const Board &board, Pos pos)
{
    addCache(board.sideToMove(), pos.x(), pos.y(), true);
}

ValueType Evaluator::evaluateValue(const Board &board, AccLevel level)
{
    Color self = board.sideToMove();

    // Apply all incremental update for both sides and calculate value
    flushMoveCache(self);
    auto [win, loss, draw] = accumulator[self]->evaluateValue(*weight[self]);

    return ValueType(win, loss, draw, true);
}

void Evaluator::evaluatePolicy(const Board &board, PolicyBuffer &policyBuffer, AccLevel level)
{
    Color self = board.sideToMove();

    // Apply all incremental update and calculate policy
    flushMoveCache(self);
    accumulator[self]->evaluatePolicy(*weight[self], policyBuffer);
}

void Evaluator::flushMoveCache(Color side)
{
    applyMoveCache(side, moveCache[side], *accumulator[side], *weight[side]);
}

void Evaluator::addCache(Color side, int x, int y, bool isUndo)
{
    queueMoveCache(moveCache, side, x, y, isUndo, boardSize * boardSize);
}

}  // namespace Evaluation::mix9svq
