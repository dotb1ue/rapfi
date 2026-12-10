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
#include "vec.h"

#include <array>
#include <cstring>

/// Linear (affine) layer kernels with int32 accumulation: the detail::Affine
/// specializations pick a strategy from the layer dimensions, and the one-off
/// preprocess functions permute weights on load into the order the chosen
/// strategy consumes at inference time.
namespace Evaluation::simd {

// On VNNI targets without signed-signed dpbs, signed int8 linear layers can
// shift input by +128 (XOR 0x80) and subtract 128 * row_sum(weight) from bias
// at load time so inference executes a single exact vpdpbusd instruction.
#if defined(USE_VNNI)
inline constexpr bool HasVnni                = true;
inline constexpr bool UsePrebiasedSignedVnni = true;
#else
inline constexpr bool HasVnni                = false;
inline constexpr bool UsePrebiasedSignedVnni = false;
#endif

constexpr bool supportsPrebiasedSignedFor(InstructionType inst)
{
    return UsePrebiasedSignedVnni && (inst == SSE || inst == AVX2 || inst == AVX512);
}

template <InstructionType Inst = NativeInstType>
inline constexpr bool UsePrebiasedSigned = supportsPrebiasedSignedFor(Inst);

namespace detail {

    // ------------------------------------------------------------------------
    // Affine transform operation (y = Ax + b) template
    template <int OutSize,
              int InSize,
              typename InType,
              int             Alignment,
              InstructionType I,
              typename Enabled = void>
    struct Affine
    {
        static_assert(always_false_v<std::integral_constant<int, OutSize>,
                                     std::integral_constant<int, InSize>,
                                     InType>,
                      "No valid implementation for this affine parameter");
    };

    template <int OutSize, int InSize, int Alignment, InstructionType I>
    struct Affine<
        OutSize,
        InSize,
        int8_t,
        Alignment,
        I,
        std::enable_if_t<(OutSize > 1 && VecBatch<OutSize, int32_t, I, true>::NumExtra == 0)>>
    {
        static constexpr int  ChunkSize               = 4;
        static constexpr int  NumChunks               = InSize / ChunkSize;
        static constexpr bool SupportsPrebiasedSigned = supportsPrebiasedSignedFor(I);
        static constexpr bool HasBatch                = true;
        static_assert(InSize % ChunkSize == 0, "InSize must be a multiple of ChunkSize=4");

        template <bool SignedInput, bool Bias, bool PreReLU, bool PostReLU, bool Prebiased = false>
        static void
        forward(int32_t *output, const int8_t *input, const int8_t *weight, const int32_t *bias)
        {
            typedef detail::VecLoadStore<int8_t, Alignment, I>  I8LS;
            typedef detail::VecLoadStore<int32_t, Alignment, I> I32LS;
            typedef detail::VecOp<int8_t, I>                    I8Op;
            typedef detail::VecOp<int32_t, I>                   I32Op;

            typedef VecBatch<OutSize, int32_t, I> OutB;
            constexpr int                         MaxAccRegs = (I == AVX512) ? 16 : 8;
            [[maybe_unused]] const auto           signFlip = I8Op::set1(static_cast<int8_t>(0x80));

            typedef detail::LinearAcc<I> AccOp;
            auto                         runTile = [&](int j0, auto tileTag) {
                constexpr int     TileN = decltype(tileTag)::value;
                typename AccOp::R acc[TileN];
                for (int t = 0; t < TileN; t++) {
                    if constexpr (Bias)
                        acc[t] = AccOp::fromI32(I32LS::load(bias + (j0 + t) * OutB::RegWidth));
                    else
                        acc[t] = AccOp::fromI32(I32Op::setzero());
                }

                for (int i = 0; i < NumChunks; i++) {
                    int32_t packed;
                    std::memcpy(&packed, input + i * ChunkSize, sizeof(packed));
                    auto        in0   = typename I8Op::R(I32Op::set1(packed));
                    const auto *wBase = weight + i * OutSize * ChunkSize;
                    if constexpr (PreReLU)
                        in0 = I8Op::max(in0, I8Op::setzero());
                    if constexpr (SignedInput && Prebiased)
                        in0 = I8Op::bitxor(in0, signFlip);

                    for (int t = 0; t < TileN; t++) {
                        auto wt = I8LS::load(wBase + (j0 + t) * (OutB::RegWidth * ChunkSize));
                        if constexpr (SignedInput && !Prebiased)
                            AccOp::dot4_i8i8(acc[t], in0, wt);
                        else
                            AccOp::dot4_u7i8(acc[t], in0, wt);
                    }
                }

                for (int t = 0; t < TileN; t++) {
                    auto out = AccOp::toI32(acc[t]);
                    if constexpr (PostReLU)
                        out = I32Op::max(out, I32Op::setzero());
                    I32LS::store(output + (j0 + t) * OutB::RegWidth, out);
                }
            };

            if constexpr (OutB::NumBatch <= MaxAccRegs) {
                runTile(0, std::integral_constant<int, OutB::NumBatch> {});
            }
            else {
                constexpr int FullTiles = OutB::NumBatch / MaxAccRegs;
                constexpr int Tail      = OutB::NumBatch % MaxAccRegs;
                for (int tile = 0; tile < FullTiles; ++tile)
                    runTile(tile * MaxAccRegs, std::integral_constant<int, MaxAccRegs> {});
                if constexpr (Tail > 0)
                    runTile(FullTiles * MaxAccRegs, std::integral_constant<int, Tail> {});
            }
        }

        template <int  BatchN,
                  bool SignedInput,
                  bool Bias,
                  bool PreReLU,
                  bool PostReLU,
                  bool Prebiased = false>
        static void forwardBatch(int32_t *const (&outputs)[BatchN],
                                 const int8_t *const (&inputs)[BatchN],
                                 const int8_t  *weight,
                                 const int32_t *bias)
        {
            typedef detail::VecLoadStore<int8_t, Alignment, I>  I8LS;
            typedef detail::VecLoadStore<int32_t, Alignment, I> I32LS;
            typedef detail::VecOp<int8_t, I>                    I8Op;
            typedef detail::VecOp<int32_t, I>                   I32Op;

            typedef VecBatch<OutSize, int32_t, I> OutB;
            constexpr int                         MaxAccRegs = (I == AVX512) ? 16 : 8;
            constexpr int TileJ = (MaxAccRegs / BatchN) > 0 ? (MaxAccRegs / BatchN) : 1;
            [[maybe_unused]] const auto signFlip = I8Op::set1(static_cast<int8_t>(0x80));

            typedef detail::LinearAcc<I> AccOp;
            auto                         runTile = [&](int j0, auto tileTag) {
                constexpr int     TileN = decltype(tileTag)::value;
                typename AccOp::R acc[BatchN][TileN];
                for (int t = 0; t < TileN; t++) {
                    auto b0 = AccOp::fromI32(
                        Bias ? I32LS::load(bias + (j0 + t) * OutB::RegWidth) : I32Op::setzero());
                    for (int k = 0; k < BatchN; k++)
                        acc[k][t] = b0;
                }

                for (int i = 0; i < NumChunks; i++) {
                    typename I8Op::R inVec[BatchN];
                    for (int k = 0; k < BatchN; k++) {
                        int32_t packed;
                        std::memcpy(&packed, inputs[k] + i * ChunkSize, sizeof(packed));
                        auto v = typename I8Op::R(I32Op::set1(packed));
                        if constexpr (PreReLU)
                            v = I8Op::max(v, I8Op::setzero());
                        if constexpr (SignedInput && Prebiased)
                            v = I8Op::bitxor(v, signFlip);
                        inVec[k] = v;
                    }
                    const auto *wBase = weight + i * OutSize * ChunkSize;

                    for (int t = 0; t < TileN; t++) {
                        auto wj = I8LS::load(wBase + (j0 + t) * (OutB::RegWidth * ChunkSize));
                        for (int k = 0; k < BatchN; k++) {
                            if constexpr (SignedInput && !Prebiased)
                                AccOp::dot4_i8i8(acc[k][t], inVec[k], wj);
                            else
                                AccOp::dot4_u7i8(acc[k][t], inVec[k], wj);
                        }
                    }
                }

                for (int k = 0; k < BatchN; k++) {
                    for (int t = 0; t < TileN; t++) {
                        auto out = AccOp::toI32(acc[k][t]);
                        if constexpr (PostReLU)
                            out = I32Op::max(out, I32Op::setzero());
                        I32LS::store(outputs[k] + (j0 + t) * OutB::RegWidth, out);
                    }
                }
            };

            if constexpr (OutB::NumBatch <= TileJ) {
                runTile(0, std::integral_constant<int, OutB::NumBatch> {});
            }
            else {
                constexpr int FullTiles = OutB::NumBatch / TileJ;
                constexpr int Tail      = OutB::NumBatch % TileJ;
                for (int tile = 0; tile < FullTiles; ++tile)
                    runTile(tile * TileJ, std::integral_constant<int, TileJ> {});
                if constexpr (Tail > 0)
                    runTile(FullTiles * TileJ, std::integral_constant<int, Tail> {});
            }
        }
    };

    template <int OutSize, int InSize, int Alignment, InstructionType I>
    struct Affine<
        OutSize,
        InSize,
        int8_t,
        Alignment,
        I,
        std::enable_if_t<!(OutSize > 1 && VecBatch<OutSize, int32_t, I, true>::NumExtra == 0)
                         && (OutSize >= 4 && OutSize % 4 == 0)
                         && (detail::VecBatch<InSize, int8_t, I, true>::NumExtra == 0)>>
    {
        static constexpr bool SupportsPrebiasedSigned = supportsPrebiasedSignedFor(I);
        static constexpr bool HasBatch                = false;

        template <bool SignedInput, bool Bias, bool PreReLU, bool PostReLU, bool Prebiased = false>
        static void
        forward(int32_t *output, const int8_t *input, const int8_t *weight, const int32_t *bias)
        {
            constexpr InstructionType I128 = getInstTypeOfWidth(I, 128);

            typedef detail::VecBatch<InSize, int8_t, I>            B;
            typedef detail::VecLoadStore<int8_t, Alignment, I>     I8LS;
            typedef detail::VecLoadStore<int32_t, Alignment, I128> I32LS128;
            typedef detail::VecOp<int8_t, I>                       I8Op;
            typedef detail::VecOp<int32_t, I>                      I32Op;
            typedef detail::VecOp<int32_t, I128>                   I32Op128;

            constexpr int               OutNumBatches = OutSize / 4;
            [[maybe_unused]] const auto signFlip      = I8Op::set1(static_cast<int8_t>(0x80));
            for (int i = 0; i < OutNumBatches; i++) {
                // Prepare weight offsets. One offset for one row of weights.
                // This is a simple index into a 2d array.
                const int offset0 = (i * 4 + 0) * InSize;
                const int offset1 = (i * 4 + 1) * InSize;
                const int offset2 = (i * 4 + 2) * InSize;
                const int offset3 = (i * 4 + 3) * InSize;

                // Accumulation starts from 0, we add the bias only at the end.
                auto sum0 = I32Op::setzero();
                auto sum1 = I32Op::setzero();
                auto sum2 = I32Op::setzero();
                auto sum3 = I32Op::setzero();

                // Each innermost loop processes a 32x4 chunk of weights, so 128 weights at a time!
                for (int j = 0; j < B::NumBatch; j++) {
                    // We unroll by 4 so that we can reuse this value, reducing the number of
                    // memory operations required.
                    auto in = I8LS::load(input + j * B::RegWidth);
                    if constexpr (PreReLU)
                        in = I8Op::max(in, I8Op::setzero());
                    if constexpr (SignedInput && Prebiased)
                        in = I8Op::bitxor(in, signFlip);

                    // Processes a 4Lx1 chunk of int8 and produces a Lx1 chunk of int32.
                    const auto w0 = I8LS::load(weight + offset0 + j * B::RegWidth);
                    const auto w1 = I8LS::load(weight + offset1 + j * B::RegWidth);
                    const auto w2 = I8LS::load(weight + offset2 + j * B::RegWidth);
                    const auto w3 = I8LS::load(weight + offset3 + j * B::RegWidth);
                    if constexpr (SignedInput && !Prebiased) {
                        I8Op::dot4_i8i8_accum(sum0, in, w0);
                        I8Op::dot4_i8i8_accum(sum1, in, w1);
                        I8Op::dot4_i8i8_accum(sum2, in, w2);
                        I8Op::dot4_i8i8_accum(sum3, in, w3);
                    }
                    else {
                        I8Op::dot4_u7i8_accum(sum0, in, w0);
                        I8Op::dot4_u7i8_accum(sum1, in, w1);
                        I8Op::dot4_u7i8_accum(sum2, in, w2);
                        I8Op::dot4_u7i8_accum(sum3, in, w3);
                    }
                }

                // Adds horizontally L values from each sum together, producing 4 int32 values.
                auto outval = I32Op::hsum4(sum0, sum1, sum2, sum3);
                if constexpr (Bias)
                    outval = I32Op128::add(outval, I32LS128::load(bias + i * 4));
                if constexpr (PostReLU)
                    outval = I32Op128::max(outval, I32Op128::setzero());
                I32LS128::store(output + i * 4, outval);
            }
        }
    };

    template <int OutSize, int InSize, int Alignment, InstructionType I>
    struct Affine<
        OutSize,
        InSize,
        int8_t,
        Alignment,
        I,
        std::enable_if_t<!(OutSize > 1 && VecBatch<OutSize, int32_t, I, true>::NumExtra == 0)
                         && (OutSize >= 4 && OutSize % 4 == 0)
                         && (detail::VecBatch<InSize, int8_t, I, true>::NumExtra > 0)
                         && (detail::VecBatch<InSize, int8_t, I, true>::NumBatch == 0)>>
    {
        static constexpr InstructionType I256   = getInstTypeOfWidth(I, 256);
        static constexpr InstructionType I128   = getInstTypeOfWidth(I, 128);
        static constexpr bool            Use256 = !detail::VecBatch<InSize, int8_t, I256, true>::NumExtra;
        static constexpr bool Use128 = !Use256 && !detail::VecBatch<InSize, int8_t, I128, true>::NumExtra;
        static_assert(Use256 || Use128, "No valid implementation for this affine parameter");

        using DelegateAffine = std::conditional_t<
            Use256,
            Affine<OutSize, InSize, int8_t, std::min(Alignment, 32), I256>,
            Affine<OutSize, InSize, int8_t, std::min(Alignment, 16), I128>>;

        static constexpr bool SupportsPrebiasedSigned = DelegateAffine::SupportsPrebiasedSigned;
        static constexpr bool HasBatch                = DelegateAffine::HasBatch;

        template <bool SignedInput, bool Bias, bool PreReLU, bool PostReLU, bool Prebiased = false>
        static void
        forward(int32_t *output, const int8_t *input, const int8_t *weight, const int32_t *bias)
        {
            DelegateAffine::template forward<SignedInput, Bias, PreReLU, PostReLU, Prebiased>(
                output,
                input,
                weight,
                bias);
        }
    };

    template <int OutSize, int InSize, int Alignment, InstructionType I>
    struct Affine<
        OutSize,
        InSize,
        int16_t,
        Alignment,
        I,
        std::enable_if_t<(OutSize > 1 && VecBatch<OutSize, int32_t, I, true>::NumExtra == 0)>>
    {
        static constexpr int  ChunkSize               = 2;
        static constexpr int  NumChunks               = InSize / ChunkSize;
        static constexpr bool SupportsPrebiasedSigned = false;
        static constexpr bool HasBatch                = true;
        static_assert(InSize % ChunkSize == 0, "InSize must be a multiple of ChunkSize=2");

        template <bool SignedInput, bool Bias, bool PreReLU, bool PostReLU, bool Prebiased = false>
        static void
        forward(int32_t *output, const int16_t *input, const int16_t *weight, const int32_t *bias)
        {
            typedef detail::VecLoadStore<int16_t, Alignment, I> I16LS;
            typedef detail::VecLoadStore<int32_t, Alignment, I> I32LS;
            typedef detail::VecOp<int16_t, I>                   I16Op;
            typedef detail::VecOp<int32_t, I>                   I32Op;

            typedef VecBatch<OutSize, int32_t, I> OutB;
            typename I32Op::R                     acc[OutB::NumBatch];
            for (int j = 0; j < OutB::NumBatch; j++) {
                if constexpr (Bias)
                    acc[j] = I32LS::load(bias + j * OutB::RegWidth);
                else
                    acc[j] = I32Op::setzero();
            }

            for (int i = 0; i < NumChunks; i++) {
                int32_t packed;
                std::memcpy(&packed, input + i * ChunkSize, sizeof(packed));
                auto        in0   = typename I16Op::R(I32Op::set1(packed));
                const auto *wBase = weight + i * OutSize * ChunkSize;
                if constexpr (PreReLU)
                    in0 = I16Op::max(in0, I16Op::setzero());

                for (int j = 0; j < OutB::NumBatch; j++)
                    I16Op::dot2_accum(acc[j],
                                      in0,
                                      I16LS::load(wBase + j * (OutB::RegWidth * ChunkSize)));
            }

            for (int j = 0; j < OutB::NumBatch; j++) {
                if constexpr (PostReLU)
                    acc[j] = I32Op::max(acc[j], I32Op::setzero());
                I32LS::store(output + j * OutB::RegWidth, acc[j]);
            }
        }

        template <int BatchN, bool Bias, bool PreReLU, bool PostReLU>
        static void forwardBatch(int32_t *const (&outputs)[BatchN],
                                 const int16_t *const (&inputs)[BatchN],
                                 const int16_t *weight,
                                 const int32_t *bias)
        {
            typedef detail::VecLoadStore<int16_t, Alignment, I> I16LS;
            typedef detail::VecLoadStore<int32_t, Alignment, I> I32LS;
            typedef detail::VecOp<int16_t, I>                   I16Op;
            typedef detail::VecOp<int32_t, I>                   I32Op;

            typedef VecBatch<OutSize, int32_t, I> OutB;
            typedef detail::LinearAcc<I>          AccOp;
            typename AccOp::R                     acc[BatchN][OutB::NumBatch];
            for (int j = 0; j < OutB::NumBatch; j++) {
                auto b0 = AccOp::fromI32(
                    Bias ? I32LS::load(bias + j * OutB::RegWidth) : I32Op::setzero());
                for (int k = 0; k < BatchN; k++)
                    acc[k][j] = b0;
            }

            for (int i = 0; i < NumChunks; i++) {
                typename I16Op::R inVec[BatchN];
                for (int k = 0; k < BatchN; k++) {
                    int32_t packed;
                    std::memcpy(&packed, inputs[k] + i * ChunkSize, sizeof(packed));
                    auto v = typename I16Op::R(I32Op::set1(packed));
                    if constexpr (PreReLU)
                        v = I16Op::max(v, I16Op::setzero());
                    inVec[k] = v;
                }
                const auto *wBase = weight + i * OutSize * ChunkSize;

                for (int j = 0; j < OutB::NumBatch; j++) {
                    auto wj = I16LS::load(wBase + j * (OutB::RegWidth * ChunkSize));
                    for (int k = 0; k < BatchN; k++)
                        AccOp::dot2_i16(acc[k][j], inVec[k], wj);
                }
            }

            for (int k = 0; k < BatchN; k++) {
                for (int j = 0; j < OutB::NumBatch; j++) {
                    auto out = AccOp::toI32(acc[k][j]);
                    if constexpr (PostReLU)
                        out = I32Op::max(out, I32Op::setzero());
                    I32LS::store(outputs[k] + j * OutB::RegWidth, out);
                }
            }
        }
    };

    template <class T, class = void>
    struct HasChunkSize : std::false_type
    {};

    template <class T>
    struct HasChunkSize<T, std::void_t<decltype(T::ChunkSize)>> : std::true_type
    {};

    template <class T, class = void>
    struct ResolveAffine
    {
        using type = T;
    };

    template <class T>
    struct ResolveAffine<T, std::void_t<typename T::DelegateAffine>>
    {
        using type = typename ResolveAffine<typename T::DelegateAffine>::type;
    };

}  // namespace detail

/// Preprocess int8/int16 linear layer with int32 accumulation.
template <int             OutSize,
          int             InSize,
          int             Alignment = NativeAlignment,
          InstructionType Inst      = NativeInstType,
          typename InputType        = int8_t>
void preprocessLinear(InputType weight[OutSize * InSize])
{
    static_assert(std::is_same_v<InputType, int8_t> || std::is_same_v<InputType, int16_t>,
                  "Only int8_t or int16_t weight is supported");

    using Affine = typename detail::ResolveAffine<
        detail::Affine<OutSize, InSize, InputType, Alignment, Inst>>::type;
    if constexpr (detail::HasChunkSize<Affine>::value) {
        constexpr int ChunkSize = Affine::ChunkSize;

        InputType weightScrambled[OutSize * InSize];
        for (int i = 0; i < OutSize * InSize; i++) {
            int offset             = i % ChunkSize;
            int idxChunk           = i / ChunkSize;
            int colChunk           = idxChunk % (InSize / ChunkSize);
            int rowChunk           = i / InSize;
            int transposedIdxChunk = colChunk * OutSize + rowChunk;

            weightScrambled[transposedIdxChunk * ChunkSize + offset] = weight[i];
        }

        std::memcpy(weight, weightScrambled, sizeof(InputType) * OutSize * InSize);
    }
}

/// Preprocess int8/int16 hyper linear layer used for computing dynamic linear weight.
template <int DynamicOutSize,
          int DynamicInSize,
          typename DynamicWeightType,
          int             HyperInSize,
          int             DynamicWeightOffset,
          int             Alignment = NativeAlignment,
          InstructionType Inst      = NativeInstType,
          typename WeightType       = int8_t,
          typename BiasType         = int32_t>
void preprocessDynamicWeightLinear(WeightType *weight, BiasType *bias)
{
    using DynamicAffine = typename detail::ResolveAffine<
        detail::Affine<DynamicOutSize, DynamicInSize, DynamicWeightType, Alignment, Inst>>::type;
    if constexpr (detail::HasChunkSize<DynamicAffine>::value) {
        typedef std::array<WeightType, HyperInSize> Row;

        constexpr int ChunkSize = DynamicAffine::ChunkSize;
        Row           rowScrambled[DynamicOutSize * DynamicInSize];
        for (int i = 0; i < DynamicOutSize * DynamicInSize; i++) {
            int offset             = i % ChunkSize;
            int idxChunk           = i / ChunkSize;
            int colChunk           = idxChunk % (DynamicInSize / ChunkSize);
            int rowChunk           = i / DynamicInSize;
            int transposedIdxChunk = colChunk * DynamicOutSize + rowChunk;

            rowScrambled[transposedIdxChunk * ChunkSize + offset] =
                *reinterpret_cast<Row *>(weight + (i + DynamicWeightOffset) * HyperInSize);
        }

        for (int i = 0; i < DynamicOutSize * DynamicInSize; i++)
            *reinterpret_cast<Row *>(weight + (i + DynamicWeightOffset) * HyperInSize) =
                rowScrambled[i];

        if (bias) {
            BiasType biasScrambled[DynamicOutSize * DynamicInSize];
            for (int i = 0; i < DynamicOutSize * DynamicInSize; i++) {
                int offset             = i % ChunkSize;
                int idxChunk           = i / ChunkSize;
                int colChunk           = idxChunk % (DynamicInSize / ChunkSize);
                int rowChunk           = i / DynamicInSize;
                int transposedIdxChunk = colChunk * DynamicOutSize + rowChunk;

                biasScrambled[transposedIdxChunk * ChunkSize + offset] =
                    bias[i + DynamicWeightOffset];
            }

            for (int i = 0; i < DynamicOutSize * DynamicInSize; i++)
                bias[i + DynamicWeightOffset] = biasScrambled[i];
        }
    }
}

/// Preprocess a signed-input int8 linear layer, folding the +128 input bias
/// offset into bias[] in wrapping uint32 arithmetic when supported by the
/// matching Affine specialization.
template <int             OutSize,
          int             InSize,
          int             Alignment = NativeAlignment,
          InstructionType Inst      = NativeInstType>
void preprocessLinearSigned(int8_t weight[OutSize * InSize], int32_t bias[OutSize])
{
    using Affine = typename detail::ResolveAffine<
        detail::Affine<OutSize, InSize, int8_t, Alignment, Inst>>::type;
    if constexpr (Affine::SupportsPrebiasedSigned) {
        for (int o = 0; o < OutSize; ++o) {
            uint32_t rowSum = 0;
            for (int k = 0; k < InSize; ++k)
                rowSum += static_cast<uint32_t>(static_cast<int32_t>(weight[o * InSize + k]));
            const uint32_t offset = rowSum * 128u;
            bias[o]               = static_cast<int32_t>(static_cast<uint32_t>(bias[o]) - offset);
        }
    }
    preprocessLinear<OutSize, InSize, Alignment, Inst, int8_t>(weight);
}

/// Permute input columns of an int8 linear layer to match unpermuted int32->int8 crelu
/// output (packs_epi32 followed by packs_epi16 without cross-lane permute).
/// Operates one SIMD block at a time (each row is a multiple of Block), avoiding
/// multi-block row-loop SLP vectorization issues on GCC 15.
template <int OutSize, int InSize, InstructionType Inst = NativeInstType>
void preprocessCreluInputCols(int8_t weight[OutSize * InSize])
{
    if constexpr (Inst == AVX512 || Inst == AVX2) {
        constexpr int Block = (Inst == AVX512) ? 64 : 32;
        static_assert(InSize % Block == 0);
        int8_t buf[Block];
        for (int base = 0; base < OutSize * InSize; base += Block) {
            int8_t *blk = weight + base;
            for (int dst = 0; dst < Block; ++dst) {
                const int lane = dst >> 4;
                const int grp  = (dst >> 2) & 3;
                const int elem = dst & 3;
                const int src  = (Inst == AVX512) ? (grp * 16 + lane * 4 + elem)
                                                  : (grp * 8 + lane * 4 + elem);
                buf[dst]       = blk[src];
            }
            std::memcpy(blk, buf, Block);
        }
    }
}

/// Permute input columns of a star-block down layer to match unpermuted crelu + dot2
/// output (vpmaddubsw on unpermuted crelu pairs followed by packs_epi16 without lane fixup).
template <int OutSize, int InSize, InstructionType Inst = NativeInstType>
void preprocessDot2InputCols(int8_t weight[OutSize * InSize])
{
    if constexpr (Inst == AVX512 || Inst == AVX2) {
        constexpr int Block = (Inst == AVX512) ? 64 : 32;
        static_assert(InSize % Block == 0);
        int8_t buf[Block];
        for (int base = 0; base < OutSize * InSize; base += Block) {
            int8_t       *blk   = weight + base;
            constexpr int Words = Block / 2;
            for (int wIdx = 0; wIdx < Words; ++wIdx) {
                const int lane    = wIdx >> 3;
                const int half    = (wIdx >> 2) & 1;
                const int grp     = wIdx & 3;
                const int p       = (Inst == AVX512) ? (half * 16 + grp * 4 + lane)
                                                     : (half * 8 + grp * 2 + lane);
                buf[2 * wIdx + 0] = blk[2 * p + 0];
                buf[2 * wIdx + 1] = blk[2 * p + 1];
            }
            std::memcpy(blk, buf, Block);
        }
    }
}

/// Permute output rows and bias of a hyper-network linear layer so packs_epi32(a, b)
/// produces linear int16 dynamic weights without a follow-up lane permute.
template <int DynamicSize, int HyperInSize, InstructionType Inst = NativeInstType>
void preprocessDynamicPack32(int8_t *weight, int32_t *bias)
{
    if constexpr (Inst == AVX512 || Inst == AVX2) {
        constexpr int Block = (Inst == AVX512) ? 32 : 16;
        static_assert(DynamicSize % Block == 0);
        using Row = std::array<int8_t, HyperInSize>;
        Row     rowBuf[Block];
        int32_t biasBuf[Block];
        for (int base = 0; base < DynamicSize; base += Block) {
            for (int i = 0; i < Block; ++i) {
                const int src = base + [&]() {
                    if constexpr (Inst == AVX512) {
                        const int half = i >> 4;
                        const int lane = (i >> 2) & 3;
                        const int elem = i & 3;
                        return lane * 8 + half * 4 + elem;
                    }
                    else {
                        const int half = i >> 3;
                        const int lane = (i >> 2) & 1;
                        const int elem = i & 3;
                        return lane * 8 + half * 4 + elem;
                    }
                }();
                rowBuf[i]  = *reinterpret_cast<const Row *>(weight + src * HyperInSize);
                biasBuf[i] = bias[src];
            }
            for (int i = 0; i < Block; ++i) {
                *reinterpret_cast<Row *>(weight + (base + i) * HyperInSize) = rowBuf[i];
                bias[base + i]                                              = biasBuf[i];
            }
        }
    }
}

/// Apply int8/int16 linear layer with int32 accumulation.
template <int             OutSize,
          int             InSize,
          bool            SignedInput = false,
          bool            Bias        = true,
          bool            PreReLU     = false,
          bool            PostReLU    = false,
          int             Alignment   = NativeAlignment,
          InstructionType Inst        = NativeInstType,
          typename AccType            = int32_t,
          typename InputType          = int8_t,
          bool            Prebiased   = false>
FORCE_INLINE AccType *linear(AccType         *output,
                             const InputType *input,
                             const InputType  weight[OutSize * InSize],
                             const AccType    bias[OutSize])
{
    static_assert(std::is_same_v<AccType, int32_t>, "Only int32_t accumulator is supported");
    static_assert(std::is_same_v<InputType, int8_t> || std::is_same_v<InputType, int16_t>,
                  "Only int8_t or int16_t input is supported");
    static_assert(isAlignSizeOK(Alignment));
    assert(isPtrAligned<Alignment>(output));
    assert(isPtrAligned<Alignment>(input));
    assert(isPtrAligned<Alignment>(weight));
    if constexpr (Bias)
        assert(isPtrAligned<Alignment>(bias));

    using Affine = typename detail::ResolveAffine<
        detail::Affine<OutSize, InSize, InputType, Alignment, Inst>>::type;
    static_assert(!Prebiased || (SignedInput && Bias && Affine::SupportsPrebiasedSigned),
                  "Prebiased signed linear requires SignedInput, Bias, and a prebias-capable Affine specialization");
    Affine::template forward<SignedInput, Bias, PreReLU, PostReLU, Prebiased>(output,
                                                                              input,
                                                                              weight,
                                                                              bias);

    return output + OutSize;
}

/// Apply a shared-weight int8 linear layer to BatchN inputs simultaneously.
template <int             BatchN,
          int             OutSize,
          int             InSize,
          bool            SignedInput = false,
          bool            Bias        = true,
          bool            PreReLU     = false,
          bool            PostReLU    = false,
          bool            Prebiased   = false,
          int             Alignment   = NativeAlignment,
          InstructionType Inst        = NativeInstType>
FORCE_INLINE void linearBatch(int32_t *const (&outputs)[BatchN],
                              const int8_t *const (&inputs)[BatchN],
                              const int8_t  weight[OutSize * InSize],
                              const int32_t bias[OutSize])
{
    using Affine = typename detail::ResolveAffine<
        detail::Affine<OutSize, InSize, int8_t, Alignment, Inst>>::type;
    static_assert(isAlignSizeOK(Alignment));
    static_assert(!Prebiased || (SignedInput && Bias && Affine::SupportsPrebiasedSigned),
                  "Prebiased signed linearBatch requires SignedInput, Bias, and a prebias-capable Affine specialization");
    if constexpr (Affine::HasBatch) {
        Affine::template forwardBatch<BatchN, SignedInput, Bias, PreReLU, PostReLU, Prebiased>(
            outputs,
            inputs,
            weight,
            bias);
    }
    else {
        for (int k = 0; k < BatchN; ++k)
            Affine::template forward<SignedInput, Bias, PreReLU, PostReLU, Prebiased>(outputs[k],
                                                                                      inputs[k],
                                                                                      weight,
                                                                                      bias);
    }
}

/// Apply a shared-weight int16 linear layer to BatchN inputs simultaneously.
template <int             BatchN,
          int             OutSize,
          int             InSize,
          bool            Bias      = true,
          bool            PreReLU   = false,
          bool            PostReLU  = false,
          int             Alignment = NativeAlignment,
          InstructionType Inst      = NativeInstType>
FORCE_INLINE void linearBatch16(int32_t *const (&outputs)[BatchN],
                                const int16_t *const (&inputs)[BatchN],
                                const int16_t weight[OutSize * InSize],
                                const int32_t bias[OutSize])
{
    using Affine = typename detail::ResolveAffine<
        detail::Affine<OutSize, InSize, int16_t, Alignment, Inst>>::type;
    static_assert(isAlignSizeOK(Alignment));
    if constexpr (Affine::HasBatch) {
        Affine::template forwardBatch<BatchN, Bias, PreReLU, PostReLU>(outputs,
                                                                       inputs,
                                                                       weight,
                                                                       bias);
    }
    else {
        for (int k = 0; k < BatchN; ++k)
            Affine::template forward<false, Bias, PreReLU, PostReLU, false>(outputs[k],
                                                                            inputs[k],
                                                                            weight,
                                                                            bias);
    }
}

}  // namespace Evaluation::simd
